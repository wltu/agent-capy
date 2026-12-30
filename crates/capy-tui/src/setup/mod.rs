mod render;
pub use render::render_setup;

use crate::event_loop::handle_line_edit_key;
use crate::protocol::{ProbeApiKey, UiCommand};
use crate::state::{ModelSwitchModalState, format_model_meta, sanitize_single_line};
use capy_core::catalog::ModelCatalog;
use capy_core::config::{
    AppConfig, McpServerConfig, ModelPrice, ModelProfile, ProviderKind, RoleKind, ThemeName,
    WorkUnitSize, is_valid_color_spec, parse_duration_human,
};
use capy_core::context::ContextStrategy;
use capy_core::credentials::{Credentials, KeyStatus, api_key_status_from, env_var_for};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::collections::BTreeMap;
use std::fmt;

/// Live model metadata returned by provider discovery for `/setup` and `/model`.
#[derive(Debug, Clone, PartialEq)]
pub struct SetupDiscoveredModel {
    pub id: String,
    pub context_window: Option<u32>,
    pub price: Option<ModelPrice>,
}

/// Snapshot passed from the driver when opening the first-run wizard or `/setup`.
#[derive(Debug, Clone)]
pub struct SetupSnapshot {
    pub first_run: bool,
    pub config_path: String,
    pub credentials_path: String,
    pub config: AppConfig,
    pub credentials: Credentials,
    /// Which providers currently have an API key exported via environment variable,
    /// indexed by `ProviderKind::ALL` order `[Ollama, Anthropic, OpenAi, Gemini, CapyInfer]`.
    pub env_keys: [bool; 5],
    pub catalog: ModelCatalog,
    pub sandbox_backend: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupTab {
    Providers,
    Pricing,
    General,
    Profiles,
    Roles,
    Run,
    Sandbox,
    Permissions,
    Mcp,
}

impl SetupTab {
    pub const ALL: [Self; 9] = [
        Self::Providers,
        Self::Pricing,
        Self::General,
        Self::Profiles,
        Self::Roles,
        Self::Run,
        Self::Sandbox,
        Self::Permissions,
        Self::Mcp,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Providers => "1:Providers",
            Self::Pricing => "2:Pricing",
            Self::General => "3:General",
            Self::Profiles => "4:Profiles",
            Self::Roles => "5:Roles",
            Self::Run => "6:Run",
            Self::Sandbox => "7:Sandbox",
            Self::Permissions => "8:Perms",
            Self::Mcp => "9:MCP",
        }
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&t| t == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub fn prev(self) -> Self {
        let idx = Self::ALL.iter().position(|&t| t == self).unwrap_or(0);
        Self::ALL[(idx + Self::ALL.len() - 1) % Self::ALL.len()]
    }
}

#[derive(Clone)]
pub struct FieldEditor {
    pub title: String,
    pub hint: String,
    pub value: String,
    pub secret: bool,
    pub target: EditTarget,
}

impl fmt::Debug for FieldEditor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FieldEditor")
            .field("title", &self.title)
            .field("secret", &self.secret)
            .field(
                "value",
                if self.secret {
                    &"[REDACTED]" as &dyn fmt::Debug
                } else {
                    &self.value as &dyn fmt::Debug
                },
            )
            .field("target", &self.target)
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditTarget {
    ProviderModel(ProviderKind),
    ProviderEndpoint(ProviderKind),
    ProviderMaxTokens(ProviderKind),
    ProviderApiKey(ProviderKind),
    AddOrEditPricing(Option<String>),
    GeneralMaxTurns,
    GeneralTimeoutSecs,
    GeneralContextWindow,
    GeneralReserveOutput,
    GeneralCompactPct,
    GeneralMaxResets,
    AddOrEditProfile(Option<String>),
    V2MaxContractRounds,
    V2MaxEvalRounds,
    RoleModel(RoleKind),
    RoleProfile(RoleKind),
    RoleMaxTurns(RoleKind),
    RoleTemperature(RoleKind),
    RunMaxDuration,
    RunMaxFeatureDuration,
    RunMaxTokens,
    RunMaxFeatureTokens,
    RunMaxCostUsd,
    RunMaxFeatureAttempts,
    RunMaxConsecutiveSkips,
    ListItem { index: Option<usize> },
    McpFieldName,
    McpFieldCommand,
    McpFieldArgs,
    McpFieldEnv,
    CustomThemeColor(CustomColorSlot),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CustomColorSlot {
    Accent,
    Secondary,
    Highlight,
    Danger,
    Muted,
    Text,
    Border,
}

impl CustomColorSlot {
    pub const ALL: [Self; 7] = [
        Self::Accent,
        Self::Secondary,
        Self::Highlight,
        Self::Danger,
        Self::Muted,
        Self::Text,
        Self::Border,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Accent => "accent",
            Self::Secondary => "secondary",
            Self::Highlight => "highlight",
            Self::Danger => "danger",
            Self::Muted => "muted",
            Self::Text => "text",
            Self::Border => "border",
        }
    }

    fn desc(self) -> &'static str {
        match self {
            Self::Accent => "borders, user prompt, selection bar",
            Self::Secondary => "assistant prompt, success badges",
            Self::Highlight => "warnings, selected values, warm meter",
            Self::Danger => "errors, diff removals, high bath meter",
            Self::Muted => "hints, dim metadata, reasoning text",
            Self::Text => "primary foreground text",
            Self::Border => "inactive pane borders",
        }
    }
}

/// Popout modal inside `/setup` -> General for picking any theme (including Custom).
#[derive(Debug, Clone)]
pub struct SetupThemeModalState {
    pub selected: usize,
}

/// Popout modal inside `/setup` for editing `[theme_colors]` entries when `custom` is chosen.
#[derive(Debug, Clone)]
pub struct CustomColorsModalState {
    pub row: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListField {
    PermAllowRun,
    PermDenyRun,
    PermAllowBash,
    PermDenyBash,
    PermDenyTools,
    PermDenyPaths,
    SandboxAllowNetworkFor,
    SandboxExtraWritable,
    SandboxExtraReadable,
}

impl ListField {
    fn title(self) -> &'static str {
        match self {
            Self::PermAllowRun => "permissions.allow_run",
            Self::PermDenyRun => "permissions.deny_run",
            Self::PermAllowBash => "permissions.allow_bash",
            Self::PermDenyBash => "permissions.deny_bash",
            Self::PermDenyTools => "permissions.deny_tools",
            Self::PermDenyPaths => "permissions.deny_paths",
            Self::SandboxAllowNetworkFor => "sandbox.allow_network_for",
            Self::SandboxExtraWritable => "sandbox.extra_writable_paths",
            Self::SandboxExtraReadable => "sandbox.extra_readable_paths",
        }
    }

    fn item_hint(self) -> &'static str {
        match self {
            Self::PermAllowRun => {
                "Single argv rule separated by spaces, e.g. `cargo test` or `git status` (optional trailing `*`)"
            }
            Self::PermDenyRun => "Single denied argv rule separated by spaces, e.g. `git push *`",
            Self::PermAllowBash => {
                "Single exact bash command (no shell metacharacters), e.g. `echo hi`"
            }
            Self::PermDenyBash => "Single denied bash substring, e.g. `rm -rf`",
            Self::PermDenyTools => {
                "Single tool name to deny outright, e.g. `bash` or `mcp__docs__delete`"
            }
            Self::PermDenyPaths => {
                "Single glob pattern to deny file access, e.g. `secrets/**` or `**/*.p12`"
            }
            Self::SandboxAllowNetworkFor => {
                "Single argv rule allowed network access, e.g. `cargo fetch`"
            }
            Self::SandboxExtraWritable => "Single extra writable directory or file path",
            Self::SandboxExtraReadable => "Single extra readable directory or file path",
        }
    }

    fn add_label(self) -> &'static str {
        match self {
            Self::PermDenyTools => "[ + Add Tool Name ]",
            Self::PermDenyPaths | Self::SandboxExtraWritable | Self::SandboxExtraReadable => {
                "[ + Add Path / Glob ]"
            }
            _ => "[ + Add Rule ]",
        }
    }
}

/// Popout menu for managing a list of individual rules/paths without comma or semicolon encoding.
#[derive(Debug, Clone)]
pub struct ListModalState {
    pub field: ListField,
    pub row: usize,
}

#[derive(Debug, Clone)]
pub struct ModelPickerState {
    pub provider: ProviderKind,
    pub options: Vec<ModelPickerOption>,
    pub selected: usize,
    pub filter: String,
}

#[derive(Debug, Clone)]
pub struct ModelPickerOption {
    pub id: String,
    pub label: String,
    pub is_custom: bool,
}

/// Popup selector showing all 4 providers and their readiness state.
#[derive(Debug, Clone)]
pub struct ProviderPickerState {
    pub selected: usize,
}

/// Popout menu for configuring one individual provider (`ollama`, `anthropic`, `openai`, `gemini`).
#[derive(Debug, Clone)]
pub struct ProviderModalState {
    pub provider: ProviderKind,
    pub row: usize,
}

/// Popout menu for adding or editing one `[mcp_servers.<name>]` entry.
#[derive(Debug, Clone)]
pub struct McpModalState {
    pub original_name: Option<String>,
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub row: usize,
}

#[derive(Debug, Clone)]
pub struct SetupState {
    pub first_run: bool,
    pub quick_mode: bool,
    pub config_path: String,
    pub credentials_path: String,
    pub config: AppConfig,
    pub credentials: Credentials,
    pub env_keys: [bool; 5],
    pub catalog: ModelCatalog,
    pub sandbox_backend: String,

    pub tab: SetupTab,
    pub edit_role: RoleKind,
    pub row: usize,
    pub dirty: bool,
    pub saving: bool,

    pub discovered: [Vec<SetupDiscoveredModel>; 5],
    pub provider_status: [Option<String>; 5],
    pub status_message: Option<String>,
    pub error_message: Option<String>,

    pub editor: Option<FieldEditor>,
    pub model_picker: Option<ModelPickerState>,
    pub provider_picker: Option<ProviderPickerState>,
    pub provider_modal: Option<ProviderModalState>,
    pub mcp_modal: Option<McpModalState>,
    pub list_modal: Option<ListModalState>,
    pub theme_modal: Option<SetupThemeModalState>,
    pub custom_colors_modal: Option<CustomColorsModalState>,
}

pub(crate) fn provider_index(kind: ProviderKind) -> usize {
    ModelSwitchModalState::provider_idx(kind)
}

impl SetupState {
    pub fn from_snapshot(snap: SetupSnapshot) -> Self {
        Self {
            first_run: snap.first_run,
            quick_mode: snap.first_run,
            config_path: sanitize_single_line(&snap.config_path),
            credentials_path: sanitize_single_line(&snap.credentials_path),
            config: snap.config,
            credentials: snap.credentials,
            env_keys: snap.env_keys,
            catalog: snap.catalog,
            sandbox_backend: sanitize_single_line(&snap.sandbox_backend),
            tab: SetupTab::Providers,
            edit_role: RoleKind::Evaluator,
            row: 0,
            dirty: false,
            saving: false,
            discovered: Default::default(),
            provider_status: Default::default(),
            status_message: None,
            error_message: None,
            editor: None,
            model_picker: None,
            provider_picker: None,
            provider_modal: None,
            mcp_modal: None,
            list_modal: None,
            theme_modal: None,
            custom_colors_modal: None,
        }
    }

    pub fn key_status_for(&self, kind: ProviderKind) -> KeyStatus {
        let env_present = self.env_keys[provider_index(kind)];
        let env_val = env_present.then(|| "set".to_string());
        api_key_status_from(kind, env_val, &self.credentials)
    }

    pub fn api_key_hint(&self, kind: ProviderKind) -> String {
        match self.key_status_for(kind) {
            KeyStatus::NotRequired => "local — no API key needed".into(),
            KeyStatus::FromEnv(var) => format!("set via ${var} (env takes priority)"),
            KeyStatus::FromFile => {
                let var = env_var_for(kind).unwrap_or("API_KEY");
                format!("saved in 0600 credentials.toml (or export {var}=...)")
            }
            KeyStatus::Missing(var) => {
                format!("NOT SET — run `export {var}=\"...\"` in shell or press Enter to save")
            }
        }
    }

    pub fn provider_readiness_summary(&self, kind: ProviderKind) -> String {
        let model = self
            .config
            .providers
            .get(kind)
            .model
            .as_deref()
            .or_else(|| {
                (kind == self.config.provider)
                    .then_some(self.config.model.as_deref())
                    .flatten()
            });
        let model_part = match model {
            Some(m) => format!("model: {m}"),
            None => "model: unset".into(),
        };
        let state_part = match kind {
            k if k.is_local() => self.provider_status[provider_index(kind)]
                .clone()
                .unwrap_or_else(|| "local (no key needed)".into()),
            _ => match self.key_status_for(kind) {
                KeyStatus::FromEnv(var) => format!("ready (${var})"),
                KeyStatus::FromFile => "ready (credentials.toml)".into(),
                KeyStatus::Missing(var) => format!("needs {var}"),
                KeyStatus::NotRequired => "ready".into(),
            },
        };
        format!("{model_part} · {state_part}")
    }

    pub fn effective_api_key_override(&self, kind: ProviderKind) -> ProbeApiKey {
        ProbeApiKey::Draft(self.credentials.get(kind).map(ToString::to_string))
    }

    pub fn apply_discovered_models(
        &mut self,
        provider: ProviderKind,
        result: Result<Vec<SetupDiscoveredModel>, String>,
    ) {
        let idx = provider_index(provider);
        match result {
            Ok(models) => {
                let models: Vec<SetupDiscoveredModel> = models
                    .into_iter()
                    .map(|mut m| {
                        m.id = sanitize_single_line(&m.id);
                        m
                    })
                    .collect();
                let count = models.len();
                self.provider_status[idx] = Some(format!(
                    "{count} live {} found",
                    if count == 1 { "model" } else { "models" }
                ));
                if self.first_run
                    && provider == self.config.provider
                    && self.config.providers.get(provider).model.is_none()
                    && self.config.model.is_none()
                    && let Some(first) = models.first()
                {
                    self.config.providers.get_mut(provider).model = Some(first.id.clone());
                }
                self.discovered[idx] = models;
                let needs_rebuild = self
                    .model_picker
                    .as_ref()
                    .is_some_and(|p| p.provider == provider);
                if needs_rebuild {
                    let rebuilt = self.build_model_picker_options(provider);
                    if let Some(picker) = self.model_picker.as_mut() {
                        picker.options = rebuilt;
                        picker.selected =
                            picker.selected.min(picker.options.len().saturating_sub(1));
                    }
                }
            }
            Err(err) => {
                self.provider_status[idx] = Some(sanitize_single_line(&err));
            }
        }
    }

    pub fn apply_provider_test(&mut self, provider: ProviderKind, status: String) {
        let safe = sanitize_single_line(&status);
        self.provider_status[provider_index(provider)] = Some(safe.clone());
        self.status_message = Some(format!("{}: {safe}", provider.as_str()));
        self.error_message = None;
    }

    pub fn apply_catalog_refresh(&mut self, catalog: Option<ModelCatalog>, msg: String) {
        let safe = sanitize_single_line(&msg);
        if let Some(cat) = catalog {
            self.catalog = cat;
            self.status_message = Some(safe);
            self.error_message = None;
        } else {
            self.error_message = Some(safe);
        }
    }

    pub fn apply_save_failed(&mut self, err: String) {
        self.saving = false;
        self.error_message = Some(sanitize_single_line(&err));
    }

    fn row_count(&self) -> usize {
        if self.quick_mode {
            // Provider (picker), Model (picker), Endpoint/API Key, Save & Start, Open All 9 Settings Tabs
            return 5;
        }
        match self.tab {
            // Row 0: Active Default Provider (opens provider picker)
            // Rows 1..=N: All providers (opens per-provider popout menu)
            SetupTab::Providers => 1 + ProviderKind::ALL.len(),
            // Row 0: Catalog refresh · existing pricing rules · [ + Add Pricing Rule ]
            SetupTab::Pricing => 2 + self.config.pricing.len(),
            SetupTab::General => 10,
            // Existing profiles · [ + Add Model Profile ]
            SetupTab::Profiles => 1 + self.config.profiles.len(),
            SetupTab::Roles => 12,
            SetupTab::Run => 8,
            SetupTab::Sandbox => 6,
            SetupTab::Permissions => 6,
            // Existing MCP servers · [ + Add MCP Server ]
            SetupTab::Mcp => 1 + self.config.mcp_servers.len(),
        }
    }

    fn clamp_row(&mut self) {
        let max = self.row_count().saturating_sub(1);
        self.row = self.row.min(max);
    }

    fn open_provider_picker(&mut self) {
        let selected = provider_index(self.config.provider);
        self.provider_picker = Some(ProviderPickerState { selected });
    }

    fn open_provider_modal(&mut self, provider: ProviderKind) -> UiCommand {
        self.provider_modal = Some(ProviderModalState { provider, row: 0 });
        self.error_message = None;
        UiCommand::DiscoverModels {
            provider,
            endpoint: self.config.resolved_endpoint_for(provider).to_string(),
            api_key: self.effective_api_key_override(provider),
        }
    }

    fn open_mcp_modal(&mut self, existing_name: Option<String>) {
        if let Some(name) = existing_name
            && let Some(srv) = self.config.mcp_servers.get(&name)
        {
            if srv.trimmed_url().is_some() {
                self.error_message = None;
                self.status_message = Some(format!(
                    "URL MCP server `{name}` cannot be edited in the stdio modal; edit it in config.toml (or press d to delete)"
                ));
                return;
            }
            self.mcp_modal = Some(McpModalState {
                original_name: Some(name.clone()),
                name,
                command: srv.command.clone(),
                args: srv.args.clone(),
                env: srv.env.clone(),
                row: 0,
            });
        } else {
            self.mcp_modal = Some(McpModalState {
                original_name: None,
                name: String::new(),
                command: String::new(),
                args: Vec::new(),
                env: BTreeMap::new(),
                row: 0,
            });
        }
        self.error_message = None;
    }

    fn open_theme_modal(&mut self) {
        let selected = ThemeName::ALL
            .iter()
            .position(|&t| t == self.config.theme)
            .unwrap_or(0);
        self.theme_modal = Some(SetupThemeModalState { selected });
        self.error_message = None;
    }

    fn handle_theme_modal_key(&mut self, key: KeyEvent) {
        let Some(mut modal) = self.theme_modal.take() else {
            return;
        };
        let all = ThemeName::ALL;
        match key.code {
            KeyCode::Esc => {}
            KeyCode::Up | KeyCode::Char('k') => {
                modal.selected = if modal.selected == 0 {
                    all.len() - 1
                } else {
                    modal.selected - 1
                };
                self.theme_modal = Some(modal);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                modal.selected = (modal.selected + 1) % all.len();
                self.theme_modal = Some(modal);
            }
            KeyCode::Enter | KeyCode::Char(' ') => {
                let chosen = all[modal.selected];
                self.config.theme = chosen;
                self.dirty = true;
                self.error_message = None;
                if chosen == ThemeName::Custom {
                    self.custom_colors_modal = Some(CustomColorsModalState { row: 0 });
                }
            }
            _ => {
                self.theme_modal = Some(modal);
            }
        }
    }

    fn handle_custom_colors_modal_key(&mut self, key: KeyEvent) {
        let Some(mut modal) = self.custom_colors_modal.take() else {
            return;
        };
        let max_row = CustomColorSlot::ALL.len(); // last row = [ Done / Back ]
        match key.code {
            KeyCode::Esc => {}
            KeyCode::Up | KeyCode::Char('k') => {
                modal.row = modal.row.saturating_sub(1);
                self.custom_colors_modal = Some(modal);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                modal.row = (modal.row + 1).min(max_row);
                self.custom_colors_modal = Some(modal);
            }
            KeyCode::Enter | KeyCode::Char(' ') => {
                if let Some(&slot) = CustomColorSlot::ALL.get(modal.row) {
                    let current = self.custom_color_value(slot).unwrap_or("").to_string();
                    self.custom_colors_modal = Some(modal);
                    self.open_text_editor(
                        format!("Custom Theme Color: {}", slot.label()),
                        "Enter #RRGGBB (e.g. #ff9e64) or color name (cyan, green, yellow, red, blue, magenta, white, gray); blank resets to default",
                        current,
                        false,
                        EditTarget::CustomThemeColor(slot),
                    );
                }
            }
            _ => {
                self.custom_colors_modal = Some(modal);
            }
        }
    }

    pub(super) fn custom_color_value(&self, slot: CustomColorSlot) -> Option<&str> {
        match slot {
            CustomColorSlot::Accent => self.config.theme_colors.accent.as_deref(),
            CustomColorSlot::Secondary => self.config.theme_colors.secondary.as_deref(),
            CustomColorSlot::Highlight => self.config.theme_colors.highlight.as_deref(),
            CustomColorSlot::Danger => self.config.theme_colors.danger.as_deref(),
            CustomColorSlot::Muted => self.config.theme_colors.muted.as_deref(),
            CustomColorSlot::Text => self.config.theme_colors.text.as_deref(),
            CustomColorSlot::Border => self.config.theme_colors.border.as_deref(),
        }
    }

    fn set_custom_color_value(&mut self, slot: CustomColorSlot, value: Option<String>) {
        match slot {
            CustomColorSlot::Accent => self.config.theme_colors.accent = value,
            CustomColorSlot::Secondary => self.config.theme_colors.secondary = value,
            CustomColorSlot::Highlight => self.config.theme_colors.highlight = value,
            CustomColorSlot::Danger => self.config.theme_colors.danger = value,
            CustomColorSlot::Muted => self.config.theme_colors.muted = value,
            CustomColorSlot::Text => self.config.theme_colors.text = value,
            CustomColorSlot::Border => self.config.theme_colors.border = value,
        }
    }

    fn open_list_modal(&mut self, field: ListField) {
        self.list_modal = Some(ListModalState { field, row: 0 });
        self.error_message = None;
    }

    pub(super) fn list_items(&self, field: ListField) -> Vec<String> {
        match field {
            ListField::PermAllowRun => self
                .config
                .permissions
                .allow_run
                .iter()
                .map(|r| r.join(" "))
                .collect(),
            ListField::PermDenyRun => self
                .config
                .permissions
                .deny_run
                .iter()
                .map(|r| r.join(" "))
                .collect(),
            ListField::PermAllowBash => self.config.permissions.allow_bash.clone(),
            ListField::PermDenyBash => self.config.permissions.deny_bash.clone(),
            ListField::PermDenyTools => self.config.permissions.deny_tools.clone(),
            ListField::PermDenyPaths => self.config.permissions.deny_paths.clone(),
            ListField::SandboxAllowNetworkFor => self
                .config
                .sandbox
                .allow_network_for
                .iter()
                .map(|r| r.join(" "))
                .collect(),
            ListField::SandboxExtraWritable => self.config.sandbox.extra_writable_paths.clone(),
            ListField::SandboxExtraReadable => self.config.sandbox.extra_readable_paths.clone(),
        }
    }

    fn delete_list_item(&mut self, field: ListField, idx: usize) {
        let removed = match field {
            ListField::PermAllowRun => {
                remove_if_in_bounds(&mut self.config.permissions.allow_run, idx)
            }
            ListField::PermDenyRun => {
                remove_if_in_bounds(&mut self.config.permissions.deny_run, idx)
            }
            ListField::PermAllowBash => {
                remove_if_in_bounds(&mut self.config.permissions.allow_bash, idx)
            }
            ListField::PermDenyBash => {
                remove_if_in_bounds(&mut self.config.permissions.deny_bash, idx)
            }
            ListField::PermDenyTools => {
                remove_if_in_bounds(&mut self.config.permissions.deny_tools, idx)
            }
            ListField::PermDenyPaths => {
                remove_if_in_bounds(&mut self.config.permissions.deny_paths, idx)
            }
            ListField::SandboxAllowNetworkFor => {
                remove_if_in_bounds(&mut self.config.sandbox.allow_network_for, idx)
            }
            ListField::SandboxExtraWritable => {
                remove_if_in_bounds(&mut self.config.sandbox.extra_writable_paths, idx)
            }
            ListField::SandboxExtraReadable => {
                remove_if_in_bounds(&mut self.config.sandbox.extra_readable_paths, idx)
            }
        };
        if removed {
            self.dirty = true;
        }
    }

    fn handle_list_modal_key(&mut self, key: KeyEvent) {
        let Some(mut modal) = self.list_modal.take() else {
            return;
        };
        let items = self.list_items(modal.field);
        let add_row = items.len();
        let done_row = items.len() + 1;
        modal.row = modal.row.min(done_row);

        match key.code {
            KeyCode::Esc => {
                self.error_message = None;
            }
            KeyCode::Up | KeyCode::Char('k') => {
                modal.row = modal.row.saturating_sub(1);
                self.list_modal = Some(modal);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                modal.row = (modal.row + 1).min(done_row);
                self.list_modal = Some(modal);
            }
            KeyCode::Char('a' | 'A') => {
                let field = modal.field;
                self.list_modal = Some(modal);
                self.open_text_editor(
                    format!("Add to {}", field.title()),
                    field.item_hint(),
                    "",
                    false,
                    EditTarget::ListItem { index: None },
                );
            }
            KeyCode::Char('d' | 'D') | KeyCode::Backspace | KeyCode::Delete
                if modal.row < items.len() =>
            {
                let idx = modal.row;
                self.delete_list_item(modal.field, idx);
                let new_len = self.list_items(modal.field).len();
                modal.row = modal.row.min(new_len);
                self.list_modal = Some(modal);
            }
            KeyCode::Enter | KeyCode::Char(' ') => {
                if modal.row < items.len() {
                    let idx = modal.row;
                    let field = modal.field;
                    let existing = items[idx].clone();
                    self.list_modal = Some(modal);
                    self.open_text_editor(
                        format!("Edit {} #{}", field.title(), idx + 1),
                        field.item_hint(),
                        existing,
                        false,
                        EditTarget::ListItem { index: Some(idx) },
                    );
                } else if modal.row == add_row {
                    let field = modal.field;
                    self.list_modal = Some(modal);
                    self.open_text_editor(
                        format!("Add to {}", field.title()),
                        field.item_hint(),
                        "",
                        false,
                        EditTarget::ListItem { index: None },
                    );
                } else {
                    self.error_message = None;
                }
            }
            _ => {
                self.list_modal = Some(modal);
            }
        }
    }

    fn build_model_picker_options(&self, provider: ProviderKind) -> Vec<ModelPickerOption> {
        let mut seen = std::collections::HashSet::new();
        let mut opts = Vec::new();

        for m in &self.discovered[provider_index(provider)] {
            if seen.insert(m.id.clone()) {
                opts.push(ModelPickerOption {
                    id: m.id.clone(),
                    label: format_model_option(&m.id, m.context_window, m.price, true),
                    is_custom: false,
                });
            }
        }
        for m in self.catalog.models_for(provider) {
            if seen.insert(m.id.clone()) {
                opts.push(ModelPickerOption {
                    id: m.id.clone(),
                    label: format_model_option(&m.id, m.context_window, m.price, false),
                    is_custom: false,
                });
            }
        }
        opts.push(ModelPickerOption {
            id: String::new(),
            label: "Custom model ID... (type manually)".into(),
            is_custom: true,
        });
        opts
    }

    fn open_model_picker(&mut self, provider: ProviderKind) {
        let options = self.build_model_picker_options(provider);
        let current = self.config.providers.get(provider).model.as_deref();
        let selected = current
            .and_then(|cur| options.iter().position(|o| !o.is_custom && o.id == cur))
            .unwrap_or(0);
        self.model_picker = Some(ModelPickerState {
            provider,
            options,
            selected,
            filter: String::new(),
        });
    }

    fn open_text_editor(
        &mut self,
        title: impl Into<String>,
        hint: impl Into<String>,
        value: impl Into<String>,
        secret: bool,
        target: EditTarget,
    ) {
        self.editor = Some(FieldEditor {
            title: title.into(),
            hint: hint.into(),
            value: value.into(),
            secret,
            target,
        });
    }

    fn open_api_key_editor(&mut self, kind: ProviderKind) {
        let var = env_var_for(kind).unwrap_or("API_KEY");
        let existing_note = if self.credentials.get(kind).is_some() {
            "Type new key to replace, leave blank + Enter to clear, or Esc to keep existing."
        } else {
            "Or enter masked key here to save in mode-0600 credentials.toml (leave blank to clear)."
        };
        self.open_text_editor(
            format!("{} API Key", kind.as_str()),
            format!("Recommended: `export {var}=\"...\"` in your shell. {existing_note}"),
            "",
            true,
            EditTarget::ProviderApiKey(kind),
        );
    }

    fn trigger_save(&mut self) -> Option<UiCommand> {
        if self.saving {
            return None;
        }
        if let Err(err) = self.config.validate() {
            self.error_message = Some(err.to_string());
            return None;
        }
        self.saving = true;
        self.error_message = None;
        self.status_message = Some("Saving configuration...".into());
        Some(UiCommand::SaveSetup {
            config: Box::new(self.config.clone()),
            credentials: self.credentials.clone(),
        })
    }

    /// Pure key handler for the setup screen. Returns `(Option<UiCommand>, should_close)`.
    pub fn handle_key(&mut self, key: KeyEvent) -> (Option<UiCommand>, bool) {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);

        // 1. Inline text editor captures all keys while open.
        if self.editor.is_some() {
            self.handle_editor_key(key);
            return (None, false);
        }

        // 2. Model picker popup captures all keys while open.
        if self.model_picker.is_some() {
            return (self.handle_model_picker_key(key), false);
        }

        // 3. Default Provider picker popup captures all keys while open.
        if self.provider_picker.is_some() {
            return (self.handle_provider_picker_key(key), false);
        }

        // 4. Individual Provider configuration popout captures all keys while open.
        if self.provider_modal.is_some() {
            return (self.handle_provider_modal_key(key), false);
        }

        // 5. MCP server popout captures all keys while open.
        if self.mcp_modal.is_some() {
            self.handle_mcp_modal_key(key);
            return (None, false);
        }

        // 6. Rule/path list editor popout captures all keys while open.
        if self.list_modal.is_some() {
            self.handle_list_modal_key(key);
            return (None, false);
        }

        // 6b. Custom colors popout captures all keys while open.
        if self.custom_colors_modal.is_some() {
            self.handle_custom_colors_modal_key(key);
            return (None, false);
        }

        // 6c. Theme selector popout captures all keys while open.
        if self.theme_modal.is_some() {
            self.handle_theme_modal_key(key);
            return (None, false);
        }

        // 7. Global setup shortcuts.
        if ctrl {
            return match key.code {
                KeyCode::Char('s' | 'S') => (self.trigger_save(), false),
                KeyCode::Char('c' | 'C') => {
                    if self.first_run {
                        (Some(UiCommand::Quit), true)
                    } else {
                        (None, true)
                    }
                }
                _ => (None, false),
            };
        }

        match key.code {
            KeyCode::Esc => {
                if self.first_run {
                    return (Some(UiCommand::Quit), true);
                }
                return (None, true);
            }
            KeyCode::Tab => {
                if self.quick_mode {
                    self.quick_mode = false;
                    self.tab = SetupTab::Providers;
                    self.row = 0;
                } else {
                    self.tab = self.tab.next();
                    self.row = 0;
                }
                self.error_message = None;
                return (None, false);
            }
            KeyCode::BackTab => {
                if !self.quick_mode {
                    self.tab = self.tab.prev();
                    self.row = 0;
                }
                self.error_message = None;
                return (None, false);
            }
            KeyCode::Char(c @ '1'..='9') if !self.quick_mode => {
                let idx = (c as usize) - ('1' as usize);
                if let Some(&tab) = SetupTab::ALL.get(idx) {
                    self.tab = tab;
                    self.row = 0;
                    self.error_message = None;
                }
                return (None, false);
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.row = self.row.saturating_sub(1);
                return (None, false);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                let max = self.row_count().saturating_sub(1);
                self.row = (self.row + 1).min(max);
                return (None, false);
            }
            KeyCode::Char('f' | 'F') if self.quick_mode || self.tab == SetupTab::Providers => {
                let kind = self.selected_provider_for_action();
                let endpoint = self.config.resolved_endpoint_for(kind).to_string();
                let api_key = self.effective_api_key_override(kind);
                self.status_message = Some(format!("Fetching live {} models...", kind.as_str()));
                return (
                    Some(UiCommand::DiscoverModels {
                        provider: kind,
                        endpoint,
                        api_key,
                    }),
                    false,
                );
            }
            KeyCode::Char('t' | 'T') if self.quick_mode || self.tab == SetupTab::Providers => {
                let kind = self.selected_provider_for_action();
                let endpoint = self.config.resolved_endpoint_for(kind).to_string();
                let api_key = self.effective_api_key_override(kind);
                self.status_message = Some(format!("Testing {} connection...", kind.as_str()));
                return (
                    Some(UiCommand::TestProvider {
                        provider: kind,
                        endpoint,
                        api_key,
                    }),
                    false,
                );
            }
            KeyCode::Char('r' | 'R') if !self.quick_mode && self.tab == SetupTab::Pricing => {
                self.status_message = Some("Refreshing catalog from models.dev...".into());
                self.error_message = None;
                return (Some(UiCommand::RefreshCatalog), false);
            }
            KeyCode::Char('a' | 'A') if !self.quick_mode => {
                self.handle_add_key();
                return (None, false);
            }
            KeyCode::Char('d' | 'D') if !self.quick_mode => {
                self.handle_delete_key();
                return (None, false);
            }
            KeyCode::Left if !self.quick_mode => {
                self.tab = self.tab.prev();
                self.row = 0;
                self.error_message = None;
                return (None, false);
            }
            KeyCode::Right if !self.quick_mode => {
                self.tab = self.tab.next();
                self.row = 0;
                self.error_message = None;
                return (None, false);
            }
            KeyCode::Enter | KeyCode::Char(' ') => {
                return (self.handle_activate_or_cycle(), false);
            }
            _ => {}
        }
        (None, false)
    }

    pub(super) fn selected_provider_for_action(&self) -> ProviderKind {
        if self.quick_mode {
            return self.config.provider;
        }
        if self.tab == SetupTab::Providers && self.row >= 1 && self.row <= ProviderKind::ALL.len() {
            return ProviderKind::ALL[self.row - 1];
        }
        self.config.provider
    }

    fn handle_provider_picker_key(&mut self, key: KeyEvent) -> Option<UiCommand> {
        let mut picker = self.provider_picker.take()?;
        match key.code {
            KeyCode::Esc => None,
            KeyCode::Up | KeyCode::Char('k') => {
                picker.selected = picker.selected.saturating_sub(1);
                self.provider_picker = Some(picker);
                None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                picker.selected = (picker.selected + 1).min(ProviderKind::ALL.len() - 1);
                self.provider_picker = Some(picker);
                None
            }
            KeyCode::Enter | KeyCode::Char(' ') => {
                let chosen = ProviderKind::ALL[picker.selected];
                self.config.provider = chosen;
                self.dirty = true;
                self.error_message = None;
                Some(UiCommand::DiscoverModels {
                    provider: chosen,
                    endpoint: self.config.resolved_endpoint_for(chosen).to_string(),
                    api_key: self.effective_api_key_override(chosen),
                })
            }
            _ => {
                self.provider_picker = Some(picker);
                None
            }
        }
    }

    fn handle_provider_modal_key(&mut self, key: KeyEvent) -> Option<UiCommand> {
        let mut modal = self.provider_modal.take()?;
        let kind = modal.provider;
        let max_row = if kind.is_local() { 4 } else { 5 };

        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('s' | 'S'))
        {
            self.provider_modal = Some(modal);
            return self.trigger_save();
        }

        match key.code {
            KeyCode::Esc => None,
            KeyCode::Up | KeyCode::Char('k') => {
                modal.row = modal.row.saturating_sub(1);
                self.provider_modal = Some(modal);
                None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                modal.row = (modal.row + 1).min(max_row);
                self.provider_modal = Some(modal);
                None
            }
            KeyCode::Char('f' | 'F') => {
                self.provider_modal = Some(modal);
                self.status_message = Some(format!("Fetching live {} models...", kind.as_str()));
                Some(UiCommand::DiscoverModels {
                    provider: kind,
                    endpoint: self.config.resolved_endpoint_for(kind).to_string(),
                    api_key: self.effective_api_key_override(kind),
                })
            }
            KeyCode::Char('t' | 'T') => {
                self.provider_modal = Some(modal);
                self.status_message = Some(format!("Testing {} connection...", kind.as_str()));
                Some(UiCommand::TestProvider {
                    provider: kind,
                    endpoint: self.config.resolved_endpoint_for(kind).to_string(),
                    api_key: self.effective_api_key_override(kind),
                })
            }
            KeyCode::Enter | KeyCode::Char(' ') => {
                self.provider_modal = Some(modal.clone());
                match modal.row {
                    0 => {
                        self.open_model_picker(kind);
                        None
                    }
                    1 => {
                        let current = self
                            .config
                            .providers
                            .get(kind)
                            .endpoint
                            .clone()
                            .unwrap_or_default();
                        self.open_text_editor(
                            format!("{} Endpoint", kind.as_str()),
                            format!("Leave empty for default ({})", kind.default_endpoint()),
                            current,
                            false,
                            EditTarget::ProviderEndpoint(kind),
                        );
                        None
                    }
                    2 => {
                        let current = self
                            .config
                            .providers
                            .get(kind)
                            .max_tokens
                            .map(|v| v.to_string())
                            .unwrap_or_default();
                        self.open_text_editor(
                            format!("{} Max Output Tokens", kind.as_str()),
                            "Positive integer, or blank to use reserve_output_tokens default",
                            current,
                            false,
                            EditTarget::ProviderMaxTokens(kind),
                        );
                        None
                    }
                    3 if !kind.is_local() => {
                        self.open_api_key_editor(kind);
                        None
                    }
                    row if (kind.is_local() && row == 3) || (!kind.is_local() && row == 4) => {
                        self.config.provider = kind;
                        self.dirty = true;
                        self.status_message =
                            Some(format!("Active default provider set to {}", kind.as_str()));
                        None
                    }
                    _ => {
                        // Done / Back
                        self.provider_modal = None;
                        None
                    }
                }
            }
            _ => {
                self.provider_modal = Some(modal);
                None
            }
        }
    }

    fn handle_mcp_modal_key(&mut self, key: KeyEvent) {
        let Some(mut modal) = self.mcp_modal.take() else {
            return;
        };
        match key.code {
            KeyCode::Esc => {
                self.error_message = None;
            }
            KeyCode::Up | KeyCode::Char('k') => {
                modal.row = modal.row.saturating_sub(1);
                self.mcp_modal = Some(modal);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                modal.row = (modal.row + 1).min(5);
                self.mcp_modal = Some(modal);
            }
            KeyCode::Enter | KeyCode::Char(' ') => match modal.row {
                0 => {
                    let val = modal.name.clone();
                    self.mcp_modal = Some(modal);
                    self.open_text_editor(
                        "MCP Server Name",
                        "ASCII [a-zA-Z0-9_-] without `__` (e.g. docs, filesystem, github)",
                        val,
                        false,
                        EditTarget::McpFieldName,
                    );
                }
                1 => {
                    let val = modal.command.clone();
                    self.mcp_modal = Some(modal);
                    self.open_text_editor(
                        "MCP Server Command",
                        "Executable to spawn via stdio (e.g. npx, uvx, node, /path/to/server)",
                        val,
                        false,
                        EditTarget::McpFieldCommand,
                    );
                }
                2 => {
                    let val = modal.args.join(" ");
                    self.mcp_modal = Some(modal);
                    self.open_text_editor(
                        "MCP Server Args",
                        "Space-separated arguments (e.g. -y @modelcontextprotocol/server-everything)",
                        val,
                        false,
                        EditTarget::McpFieldArgs,
                    );
                }
                3 => {
                    let val = format_env_map(&modal.env);
                    self.mcp_modal = Some(modal);
                    self.open_text_editor(
                        "MCP Server Env Vars",
                        "Comma-separated KEY=VALUE pairs (e.g. LOG_LEVEL=warn, MODE=read)",
                        val,
                        false,
                        EditTarget::McpFieldEnv,
                    );
                }
                4 => {
                    // Save MCP server entry into AppConfig
                    let name = modal.name.trim().to_string();
                    let command = modal.command.trim().to_string();
                    if name.is_empty() || command.is_empty() {
                        self.error_message =
                            Some("MCP server requires both a name and a command".into());
                        self.mcp_modal = Some(modal);
                        return;
                    }
                    if let Some(old) = modal.original_name.as_deref()
                        && old != name
                    {
                        self.config.mcp_servers.remove(old);
                    }
                    self.config.mcp_servers.insert(
                        name.clone(),
                        McpServerConfig {
                            command,
                            args: modal.args,
                            env: modal.env,
                            ..McpServerConfig::default()
                        },
                    );
                    self.dirty = true;
                    self.error_message = None;
                    self.status_message = Some(format!(
                        "updated MCP server `{name}` (press Ctrl+S to save config.toml)"
                    ));
                }
                _ => {
                    self.error_message = None;
                }
            },
            _ => {
                self.mcp_modal = Some(modal);
            }
        }
    }

    fn handle_editor_key(&mut self, key: KeyEvent) {
        let Some(mut ed) = self.editor.take() else {
            return;
        };
        match key.code {
            KeyCode::Esc => {
                self.error_message = None;
            }
            KeyCode::Enter => {
                let is_mcp_draft = matches!(
                    ed.target,
                    EditTarget::McpFieldName
                        | EditTarget::McpFieldCommand
                        | EditTarget::McpFieldArgs
                        | EditTarget::McpFieldEnv
                );
                if let Err(err) = self.commit_editor(&ed) {
                    self.error_message = Some(err);
                    self.editor = Some(ed);
                } else {
                    if !is_mcp_draft {
                        self.dirty = true;
                    }
                    self.error_message = None;
                }
            }
            _ => {
                let _ = handle_line_edit_key(&mut ed.value, key, ed.secret);
                self.editor = Some(ed);
            }
        }
    }

    fn handle_model_picker_key(&mut self, key: KeyEvent) -> Option<UiCommand> {
        let mut picker = self.model_picker.take()?;
        let q = picker.filter.to_ascii_lowercase();
        let filtered: Vec<&ModelPickerOption> = picker
            .options
            .iter()
            .filter(|o| {
                o.is_custom
                    || q.is_empty()
                    || o.id.to_ascii_lowercase().contains(&q)
                    || o.label.to_ascii_lowercase().contains(&q)
            })
            .collect();
        let count = filtered.len();
        if count > 0 {
            picker.selected = picker.selected.min(count - 1);
        }

        match key.code {
            KeyCode::Esc => None,
            KeyCode::Up => {
                picker.selected = picker.selected.saturating_sub(1);
                self.model_picker = Some(picker);
                None
            }
            KeyCode::Down => {
                if count > 0 {
                    picker.selected = (picker.selected + 1).min(count - 1);
                }
                self.model_picker = Some(picker);
                None
            }
            KeyCode::Enter => {
                if let Some(choice) = filtered.get(picker.selected) {
                    let provider = picker.provider;
                    if choice.is_custom {
                        let existing = self
                            .config
                            .providers
                            .get(provider)
                            .model
                            .clone()
                            .unwrap_or_default();
                        self.open_text_editor(
                            format!("{} Model ID", provider.as_str()),
                            "Enter exact model ID (e.g. qwen3.8-27b, claude-sonnet-4-6, gpt-4o)",
                            existing,
                            false,
                            EditTarget::ProviderModel(provider),
                        );
                    } else {
                        self.config.providers.get_mut(provider).model = Some(choice.id.clone());
                        self.dirty = true;
                        self.error_message = None;
                    }
                }
                None
            }
            _ => {
                if handle_line_edit_key(&mut picker.filter, key, false) {
                    picker.selected = 0;
                }
                self.model_picker = Some(picker);
                None
            }
        }
    }

    fn handle_add_key(&mut self) {
        match self.tab {
            SetupTab::Pricing => {
                self.open_text_editor(
                    "Add Pricing Rule",
                    "Format: <model> <input_$/1M> <output_$/1M>  (e.g. claude-sonnet-4-6 3.0 15.0)",
                    "",
                    false,
                    EditTarget::AddOrEditPricing(None),
                );
            }
            SetupTab::Profiles => {
                self.open_text_editor(
                    "Add Model Profile",
                    "Format: <pattern> <window> <compact|reset> <small|medium|large>  (e.g. qwen* 32768 reset small)",
                    "",
                    false,
                    EditTarget::AddOrEditProfile(None),
                );
            }
            SetupTab::Mcp => {
                self.open_mcp_modal(None);
            }
            _ => {}
        }
    }

    fn handle_delete_key(&mut self) {
        match self.tab {
            SetupTab::Pricing if self.row >= 1 => {
                let keys: Vec<String> = self.config.pricing.keys().cloned().collect();
                if let Some(key) = keys.get(self.row - 1) {
                    self.config.pricing.remove(key);
                    self.dirty = true;
                    self.clamp_row();
                }
            }
            SetupTab::Profiles => {
                let keys: Vec<String> = self.config.profiles.keys().cloned().collect();
                if let Some(key) = keys.get(self.row) {
                    self.config.profiles.remove(key);
                    self.dirty = true;
                    self.clamp_row();
                }
            }
            SetupTab::Mcp => {
                let keys: Vec<String> = self.config.mcp_servers.keys().cloned().collect();
                if let Some(key) = keys.get(self.row) {
                    self.config.mcp_servers.remove(key);
                    self.dirty = true;
                    self.clamp_row();
                }
            }
            _ => {}
        }
    }

    fn handle_activate_or_cycle(&mut self) -> Option<UiCommand> {
        if self.quick_mode {
            return self.handle_quick_row();
        }
        match self.tab {
            SetupTab::Providers => self.handle_providers_row(),
            SetupTab::Pricing => self.handle_pricing_row(),
            SetupTab::General => {
                self.handle_general_row();
                None
            }
            SetupTab::Profiles => {
                self.handle_profiles_row();
                None
            }
            SetupTab::Roles => {
                self.handle_roles_row();
                None
            }
            SetupTab::Run => {
                self.handle_run_row();
                None
            }
            SetupTab::Sandbox => {
                self.handle_sandbox_row();
                None
            }
            SetupTab::Permissions => {
                self.handle_permissions_row();
                None
            }
            SetupTab::Mcp => {
                self.handle_mcp_row();
                None
            }
        }
    }

    fn handle_quick_row(&mut self) -> Option<UiCommand> {
        let kind = self.config.provider;
        match self.row {
            0 => {
                self.open_provider_picker();
                None
            }
            1 => {
                self.open_model_picker(kind);
                None
            }
            2 => {
                if kind.is_local() {
                    let current = self.config.resolved_endpoint_for(kind).to_string();
                    self.open_text_editor(
                        format!("{} Endpoint", kind.display_name()),
                        format!("Leave empty for default ({})", kind.default_endpoint()),
                        current,
                        false,
                        EditTarget::ProviderEndpoint(kind),
                    );
                } else {
                    self.open_api_key_editor(kind);
                }
                None
            }
            3 => self.trigger_save(),
            4 => {
                self.quick_mode = false;
                self.tab = SetupTab::Providers;
                self.row = 0;
                None
            }
            _ => None,
        }
    }

    fn handle_providers_row(&mut self) -> Option<UiCommand> {
        match self.row {
            0 => {
                self.open_provider_picker();
                None
            }
            1..=5 => {
                let kind = ProviderKind::ALL[self.row - 1];
                Some(self.open_provider_modal(kind))
            }
            _ => None,
        }
    }

    fn handle_pricing_row(&mut self) -> Option<UiCommand> {
        if self.row == 0 {
            self.status_message = Some("Refreshing catalog from models.dev...".into());
            self.error_message = None;
            return Some(UiCommand::RefreshCatalog);
        }
        let entries: Vec<(String, ModelPrice)> = self
            .config
            .pricing
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        if let Some((model, price)) = entries.get(self.row - 1) {
            self.open_text_editor(
                format!("Edit Pricing: {model}"),
                "Format: <model> <input_$/1M> <output_$/1M>",
                format!(
                    "{model} {} {}",
                    price.input_per_million, price.output_per_million
                ),
                false,
                EditTarget::AddOrEditPricing(Some(model.clone())),
            );
        } else {
            self.handle_add_key();
        }
        None
    }

    fn handle_general_row(&mut self) {
        match self.row {
            0 => self.open_text_editor(
                "Max Turns",
                "Model calls per turn loop (>= 1, default 20)",
                self.config.max_turns.to_string(),
                false,
                EditTarget::GeneralMaxTurns,
            ),
            1 => self.open_text_editor(
                "Command Timeout (seconds)",
                "Shell & MCP tool timeout (>= 1, default 30)",
                self.config.timeout_secs.to_string(),
                false,
                EditTarget::GeneralTimeoutSecs,
            ),
            2 => {
                self.config.show_reasoning = !self.config.show_reasoning;
                self.dirty = true;
            }
            3 => {
                self.config.load_agents_md = !self.config.load_agents_md;
                self.dirty = true;
            }
            4 => self.open_text_editor(
                "Context Window (tokens)",
                "Default context window (>= 1024, default 32768)",
                self.config.context_window.to_string(),
                false,
                EditTarget::GeneralContextWindow,
            ),
            5 => self.open_text_editor(
                "Reserve Output Tokens",
                "Optional u32 (blank = min(4096, window/4))",
                self.config
                    .reserve_output_tokens
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
                false,
                EditTarget::GeneralReserveOutput,
            ),
            6 => self.open_text_editor(
                "Compaction Threshold (%)",
                "Percentage of usable input window (10..=95, default 80)",
                self.config.compact_threshold_pct.to_string(),
                false,
                EditTarget::GeneralCompactPct,
            ),
            7 => {
                self.config.context_strategy = match self.config.context_strategy {
                    None => Some(ContextStrategy::Compact),
                    Some(ContextStrategy::Compact) => Some(ContextStrategy::Reset),
                    Some(ContextStrategy::Reset) => None,
                };
                self.dirty = true;
            }
            8 => self.open_text_editor(
                "Max Context Resets",
                "Maximum in-process resets per feature (default 5)",
                self.config.max_resets.to_string(),
                false,
                EditTarget::GeneralMaxResets,
            ),
            9 => {
                self.open_theme_modal();
            }
            _ => {}
        }
    }

    fn handle_profiles_row(&mut self) {
        let entries: Vec<(String, ModelProfile)> = self
            .config
            .profiles
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        if let Some((pat, prof)) = entries.get(self.row) {
            let win = prof
                .context_window
                .map(|w| w.to_string())
                .unwrap_or_else(|| "-".into());
            let strat = match prof.strategy {
                Some(ContextStrategy::Compact) => "compact",
                Some(ContextStrategy::Reset) => "reset",
                None => "-",
            };
            let unit = prof.unit_size.map(WorkUnitSize::as_str).unwrap_or("-");
            self.open_text_editor(
                format!("Edit Profile: {pat}"),
                "Format: <pattern> <window|-> <compact|reset|-> <small|medium|large|->",
                format!("{pat} {win} {strat} {unit}"),
                false,
                EditTarget::AddOrEditProfile(Some(pat.clone())),
            );
        } else {
            self.handle_add_key();
        }
    }

    fn handle_roles_row(&mut self) {
        match self.row {
            0 => {
                self.config.v2.use_planner = !self.config.v2.use_planner;
                self.dirty = true;
            }
            1 => {
                self.config.v2.use_evaluator = !self.config.v2.use_evaluator;
                self.dirty = true;
            }
            2 => {
                self.config.v2.use_sprint_contracts = !self.config.v2.use_sprint_contracts;
                self.dirty = true;
            }
            3 => {
                self.config.v2.use_resets = !self.config.v2.use_resets;
                self.dirty = true;
            }
            4 => self.open_text_editor(
                "Max Sprint Contract Rounds",
                "Positive integer (default 3)",
                self.config.v2.max_contract_rounds.to_string(),
                false,
                EditTarget::V2MaxContractRounds,
            ),
            5 => self.open_text_editor(
                "Max Evaluator Rounds",
                "Positive integer (default 3)",
                self.config.v2.max_eval_rounds.to_string(),
                false,
                EditTarget::V2MaxEvalRounds,
            ),
            6 => {
                self.edit_role = match self.edit_role {
                    RoleKind::Planner => RoleKind::Generator,
                    RoleKind::Generator => RoleKind::Evaluator,
                    RoleKind::Evaluator => RoleKind::Planner,
                };
            }
            7 => {
                let role_cfg = self.config.roles.get_mut(self.edit_role);
                role_cfg.provider = cycle_opt_provider(role_cfg.provider);
                self.dirty = true;
            }
            8 => {
                let role = self.edit_role;
                let cur = self
                    .config
                    .roles
                    .get(role)
                    .model
                    .clone()
                    .unwrap_or_default();
                self.open_text_editor(
                    format!("{} Role Model", role.as_str()),
                    "Model override (blank = inherit default model)",
                    cur,
                    false,
                    EditTarget::RoleModel(role),
                );
            }
            9 => {
                let role = self.edit_role;
                let cur = self
                    .config
                    .roles
                    .get(role)
                    .profile
                    .clone()
                    .unwrap_or_default();
                self.open_text_editor(
                    format!("{} Role Profile", role.as_str()),
                    "Profile key from [profiles.*] (blank = auto match)",
                    cur,
                    false,
                    EditTarget::RoleProfile(role),
                );
            }
            10 => {
                let role = self.edit_role;
                let cur = self
                    .config
                    .roles
                    .get(role)
                    .max_turns
                    .map(|v| v.to_string())
                    .unwrap_or_default();
                self.open_text_editor(
                    format!("{} Role Max Turns", role.as_str()),
                    "Positive integer (blank = inherit global max_turns)",
                    cur,
                    false,
                    EditTarget::RoleMaxTurns(role),
                );
            }
            11 => {
                let role = self.edit_role;
                let cur = self
                    .config
                    .roles
                    .get(role)
                    .temperature
                    .map(|v| v.to_string())
                    .unwrap_or_default();
                self.open_text_editor(
                    format!("{} Role Temperature", role.as_str()),
                    "0.0..=2.0 (blank = provider default)",
                    cur,
                    false,
                    EditTarget::RoleTemperature(role),
                );
            }
            _ => {}
        }
    }

    fn handle_run_row(&mut self) {
        match self.row {
            0 => self.open_text_editor(
                "Run Max Duration",
                "Human duration e.g. 30m, 1h, 2h30m (default 1h)",
                format_secs_human(self.config.run.max_duration_secs),
                false,
                EditTarget::RunMaxDuration,
            ),
            1 => self.open_text_editor(
                "Per-Feature Max Duration",
                "Human duration e.g. 15m, 30m (default 15m)",
                format_secs_human(self.config.run.max_feature_duration_secs),
                false,
                EditTarget::RunMaxFeatureDuration,
            ),
            2 => self.open_text_editor(
                "Run Max Tokens",
                "Optional total token cap (blank = unlimited)",
                self.config
                    .run
                    .max_tokens
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
                false,
                EditTarget::RunMaxTokens,
            ),
            3 => self.open_text_editor(
                "Per-Feature Max Tokens",
                "Optional per-feature token cap (blank = unlimited)",
                self.config
                    .run
                    .max_feature_tokens
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
                false,
                EditTarget::RunMaxFeatureTokens,
            ),
            4 => self.open_text_editor(
                "Run Max Cost (USD)",
                "Optional USD cap e.g. 5.0 (blank = unlimited)",
                self.config
                    .run
                    .max_cost_usd
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
                false,
                EditTarget::RunMaxCostUsd,
            ),
            5 => self.open_text_editor(
                "Max Feature Attempts",
                "Attempts before skipping a stalled feature (default 3)",
                self.config.run.max_feature_attempts.to_string(),
                false,
                EditTarget::RunMaxFeatureAttempts,
            ),
            6 => self.open_text_editor(
                "Max Consecutive Skips",
                "Consecutive skipped features before stopping run (default 3)",
                self.config.run.max_consecutive_skips.to_string(),
                false,
                EditTarget::RunMaxConsecutiveSkips,
            ),
            7 => {
                self.config.run.notify = !self.config.run.notify;
                self.dirty = true;
            }
            _ => {}
        }
    }

    fn handle_sandbox_row(&mut self) {
        match self.row {
            0 => {}
            1 => {
                self.config.sandbox.enabled = !self.config.sandbox.enabled;
                self.dirty = true;
            }
            2 => {
                self.config.sandbox.network = !self.config.sandbox.network;
                self.dirty = true;
            }
            3 => self.open_list_modal(ListField::SandboxAllowNetworkFor),
            4 => self.open_list_modal(ListField::SandboxExtraWritable),
            5 => self.open_list_modal(ListField::SandboxExtraReadable),
            _ => {}
        }
    }

    fn handle_permissions_row(&mut self) {
        match self.row {
            0 => self.open_list_modal(ListField::PermAllowRun),
            1 => self.open_list_modal(ListField::PermDenyRun),
            2 => self.open_list_modal(ListField::PermAllowBash),
            3 => self.open_list_modal(ListField::PermDenyBash),
            4 => self.open_list_modal(ListField::PermDenyTools),
            5 => self.open_list_modal(ListField::PermDenyPaths),
            _ => {}
        }
    }

    fn handle_mcp_row(&mut self) {
        let keys: Vec<String> = self.config.mcp_servers.keys().cloned().collect();
        if let Some(name) = keys.get(self.row) {
            self.open_mcp_modal(Some(name.clone()));
        } else {
            self.open_mcp_modal(None);
        }
    }

    fn commit_editor(&mut self, ed: &FieldEditor) -> Result<(), String> {
        let trimmed = ed.value.trim();
        match &ed.target {
            EditTarget::ProviderModel(kind) => {
                self.config.providers.get_mut(*kind).model =
                    (!trimmed.is_empty()).then(|| trimmed.to_string());
            }
            EditTarget::ProviderEndpoint(kind) => {
                self.config.providers.get_mut(*kind).endpoint =
                    (!trimmed.is_empty()).then(|| trimmed.to_string());
            }
            EditTarget::ProviderMaxTokens(kind) => {
                self.config.providers.get_mut(*kind).max_tokens = parse_opt_u32(trimmed, 1)?;
            }
            EditTarget::ProviderApiKey(kind) => {
                self.credentials
                    .set(*kind, (!trimmed.is_empty()).then(|| trimmed.to_string()));
            }
            EditTarget::AddOrEditPricing(prev_key) => {
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                if parts.len() != 3 {
                    return Err("expected: <model> <input_$/1M> <output_$/1M>".into());
                }
                let model = parts[0].to_string();
                let input: f64 = parts[1]
                    .parse()
                    .map_err(|_| format!("invalid input rate `{}`", parts[1]))?;
                let output: f64 = parts[2]
                    .parse()
                    .map_err(|_| format!("invalid output rate `{}`", parts[2]))?;
                if !input.is_finite() || input < 0.0 || !output.is_finite() || output < 0.0 {
                    return Err("pricing rates must be non-negative numbers".into());
                }
                if let Some(old) = prev_key
                    && old != &model
                {
                    self.config.pricing.remove(old);
                }
                self.config.pricing.insert(
                    model,
                    ModelPrice {
                        input_per_million: input,
                        output_per_million: output,
                    },
                );
            }
            EditTarget::GeneralMaxTurns => {
                self.config.max_turns = parse_req_u32(trimmed, 1, "max_turns")?;
            }
            EditTarget::GeneralTimeoutSecs => {
                let v: u64 = trimmed
                    .parse()
                    .map_err(|_| "timeout_secs must be a positive integer".to_string())?;
                if v == 0 {
                    return Err("timeout_secs must be at least 1".into());
                }
                self.config.timeout_secs = v;
            }
            EditTarget::GeneralContextWindow => {
                self.config.context_window = parse_req_u32(trimmed, 1024, "context_window")?;
            }
            EditTarget::GeneralReserveOutput => {
                self.config.reserve_output_tokens = parse_opt_u32(trimmed, 1)?;
            }
            EditTarget::GeneralCompactPct => {
                let v: u8 = trimmed
                    .parse()
                    .map_err(|_| "compact_threshold_pct must be 10..=95".to_string())?;
                if !(10..=95).contains(&v) {
                    return Err("compact_threshold_pct must be between 10 and 95".into());
                }
                self.config.compact_threshold_pct = v;
            }
            EditTarget::GeneralMaxResets => {
                self.config.max_resets = parse_req_u32(trimmed, 0, "max_resets")?;
            }
            EditTarget::AddOrEditProfile(prev_key) => {
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                if parts.len() != 4 {
                    return Err(
                        "expected: <pattern> <window|-> <compact|reset|-> <small|medium|large|->"
                            .into(),
                    );
                }
                let pat = parts[0].to_string();
                let context_window = if parts[1] == "-" {
                    None
                } else {
                    Some(parse_req_u32(parts[1], 1024, "context_window")?)
                };
                let strategy = match parts[2] {
                    "-" => None,
                    "compact" => Some(ContextStrategy::Compact),
                    "reset" => Some(ContextStrategy::Reset),
                    other => {
                        return Err(format!(
                            "unknown strategy `{other}` (expected compact, reset, or -)"
                        ));
                    }
                };
                let unit_size = match parts[3] {
                    "-" => None,
                    "small" => Some(WorkUnitSize::Small),
                    "medium" => Some(WorkUnitSize::Medium),
                    "large" => Some(WorkUnitSize::Large),
                    other => {
                        return Err(format!(
                            "unknown unit_size `{other}` (expected small, medium, large, or -)"
                        ));
                    }
                };
                let mut profile = prev_key
                    .as_ref()
                    .and_then(|k| self.config.profiles.get(k))
                    .cloned()
                    .unwrap_or_default();
                profile.context_window = context_window;
                profile.strategy = strategy;
                profile.unit_size = unit_size;
                if let Some(old) = prev_key
                    && old != &pat
                {
                    self.config.profiles.remove(old);
                }
                self.config.profiles.insert(pat, profile);
            }
            EditTarget::V2MaxContractRounds => {
                self.config.v2.max_contract_rounds =
                    parse_req_u32(trimmed, 1, "max_contract_rounds")?;
            }
            EditTarget::V2MaxEvalRounds => {
                self.config.v2.max_eval_rounds = parse_req_u32(trimmed, 1, "max_eval_rounds")?;
            }
            EditTarget::RoleModel(role) => {
                self.config.roles.get_mut(*role).model =
                    (!trimmed.is_empty()).then(|| trimmed.to_string());
            }
            EditTarget::RoleProfile(role) => {
                self.config.roles.get_mut(*role).profile =
                    (!trimmed.is_empty()).then(|| trimmed.to_string());
            }
            EditTarget::RoleMaxTurns(role) => {
                self.config.roles.get_mut(*role).max_turns = parse_opt_u32(trimmed, 1)?;
            }
            EditTarget::RoleTemperature(role) => {
                if trimmed.is_empty() {
                    self.config.roles.get_mut(*role).temperature = None;
                } else {
                    let v: f32 = trimmed
                        .parse()
                        .map_err(|_| "temperature must be a number in 0.0..=2.0".to_string())?;
                    if !v.is_finite() || !(0.0..=2.0).contains(&v) {
                        return Err("temperature must be between 0.0 and 2.0".into());
                    }
                    self.config.roles.get_mut(*role).temperature = Some(v);
                }
            }
            EditTarget::RunMaxDuration => {
                let d = parse_duration_human(trimmed)?;
                self.config.run.max_duration_secs = d.as_secs();
            }
            EditTarget::RunMaxFeatureDuration => {
                let d = parse_duration_human(trimmed)?;
                self.config.run.max_feature_duration_secs = d.as_secs();
            }
            EditTarget::RunMaxTokens => {
                self.config.run.max_tokens = parse_opt_u64(trimmed, 1)?;
            }
            EditTarget::RunMaxFeatureTokens => {
                self.config.run.max_feature_tokens = parse_opt_u64(trimmed, 1)?;
            }
            EditTarget::RunMaxCostUsd => {
                if trimmed.is_empty() {
                    self.config.run.max_cost_usd = None;
                } else {
                    let v: f64 = trimmed
                        .parse()
                        .map_err(|_| "max_cost_usd must be a positive number".to_string())?;
                    if !v.is_finite() || v <= 0.0 {
                        return Err("max_cost_usd must be greater than 0".into());
                    }
                    self.config.run.max_cost_usd = Some(v);
                }
            }
            EditTarget::RunMaxFeatureAttempts => {
                self.config.run.max_feature_attempts =
                    parse_req_u32(trimmed, 1, "max_feature_attempts")?;
            }
            EditTarget::RunMaxConsecutiveSkips => {
                self.config.run.max_consecutive_skips =
                    parse_req_u32(trimmed, 1, "max_consecutive_skips")?;
            }
            EditTarget::ListItem { index } => {
                let Some(field) = self.list_modal.as_ref().map(|m| m.field) else {
                    return Ok(());
                };
                if trimmed.is_empty() {
                    return Err("value must not be empty".into());
                }
                match field {
                    ListField::PermAllowRun
                    | ListField::PermDenyRun
                    | ListField::SandboxAllowNetworkFor => {
                        let argv: Vec<String> = trimmed
                            .split_whitespace()
                            .map(ToString::to_string)
                            .collect();
                        if argv.is_empty() {
                            return Err("rule must start with a program name".into());
                        }
                        if matches!(
                            field,
                            ListField::PermAllowRun | ListField::SandboxAllowNetworkFor
                        ) && argv[0] == "*"
                        {
                            return Err("rule must name a specific program, not `*`".into());
                        }
                        let target = match field {
                            ListField::PermAllowRun => &mut self.config.permissions.allow_run,
                            ListField::PermDenyRun => &mut self.config.permissions.deny_run,
                            ListField::SandboxAllowNetworkFor => {
                                &mut self.config.sandbox.allow_network_for
                            }
                            _ => unreachable!(),
                        };
                        upsert_vec(target, *index, argv);
                    }
                    ListField::PermAllowBash => {
                        upsert_vec(
                            &mut self.config.permissions.allow_bash,
                            *index,
                            trimmed.to_string(),
                        );
                    }
                    ListField::PermDenyBash => {
                        upsert_vec(
                            &mut self.config.permissions.deny_bash,
                            *index,
                            trimmed.to_string(),
                        );
                    }
                    ListField::PermDenyTools => {
                        upsert_vec(
                            &mut self.config.permissions.deny_tools,
                            *index,
                            trimmed.to_string(),
                        );
                    }
                    ListField::PermDenyPaths => {
                        upsert_vec(
                            &mut self.config.permissions.deny_paths,
                            *index,
                            trimmed.to_string(),
                        );
                    }
                    ListField::SandboxExtraWritable => {
                        upsert_vec(
                            &mut self.config.sandbox.extra_writable_paths,
                            *index,
                            trimmed.to_string(),
                        );
                    }
                    ListField::SandboxExtraReadable => {
                        upsert_vec(
                            &mut self.config.sandbox.extra_readable_paths,
                            *index,
                            trimmed.to_string(),
                        );
                    }
                }
            }
            EditTarget::McpFieldName => {
                if let Some(modal) = self.mcp_modal.as_mut() {
                    modal.name = trimmed.to_string();
                }
            }
            EditTarget::McpFieldCommand => {
                if let Some(modal) = self.mcp_modal.as_mut() {
                    modal.command = trimmed.to_string();
                }
            }
            EditTarget::McpFieldArgs => {
                if let Some(modal) = self.mcp_modal.as_mut() {
                    modal.args = trimmed
                        .split_whitespace()
                        .map(ToString::to_string)
                        .collect();
                }
            }
            EditTarget::McpFieldEnv => {
                let parsed = parse_env_map(trimmed)?;
                if let Some(modal) = self.mcp_modal.as_mut() {
                    modal.env = parsed;
                }
            }
            EditTarget::CustomThemeColor(slot) => {
                if trimmed.is_empty() {
                    self.set_custom_color_value(*slot, None);
                } else if is_valid_color_spec(trimmed) {
                    self.set_custom_color_value(*slot, Some(trimmed.to_string()));
                } else {
                    return Err(format!(
                        "invalid color `{trimmed}` (use #RRGGBB or cyan, green, yellow, red, blue, magenta, white, gray)"
                    ));
                }
            }
        }
        Ok(())
    }
}

fn cycle_opt_provider(cur: Option<ProviderKind>) -> Option<ProviderKind> {
    let seq = [
        None,
        Some(ProviderKind::Ollama),
        Some(ProviderKind::Anthropic),
        Some(ProviderKind::OpenAi),
        Some(ProviderKind::Gemini),
        Some(ProviderKind::CapyInfer),
    ];
    let idx = seq.iter().position(|&p| p == cur).unwrap_or(0);
    seq[(idx + 1) % seq.len()]
}

fn parse_req_u32(s: &str, min: u32, name: &str) -> Result<u32, String> {
    let v: u32 = s
        .parse()
        .map_err(|_| format!("{name} must be an integer >= {min}"))?;
    if v < min {
        return Err(format!("{name} must be at least {min}"));
    }
    Ok(v)
}

fn parse_opt_u32(s: &str, min: u32) -> Result<Option<u32>, String> {
    if s.is_empty() {
        return Ok(None);
    }
    parse_req_u32(s, min, "value").map(Some)
}

fn parse_opt_u64(s: &str, min: u64) -> Result<Option<u64>, String> {
    if s.is_empty() {
        return Ok(None);
    }
    let v: u64 = s
        .parse()
        .map_err(|_| format!("value must be an integer >= {min}"))?;
    if v < min {
        return Err(format!("value must be at least {min}"));
    }
    Ok(Some(v))
}

fn upsert_vec<T>(vec: &mut Vec<T>, idx: Option<usize>, val: T) {
    match idx {
        Some(i) if i < vec.len() => vec[i] = val,
        _ => vec.push(val),
    }
}

fn remove_if_in_bounds<T>(vec: &mut Vec<T>, idx: usize) -> bool {
    if idx < vec.len() {
        vec.remove(idx);
        true
    } else {
        false
    }
}

pub(super) fn summarize_list(items: &[String]) -> String {
    if items.is_empty() {
        return "(none)".into();
    }
    let count = items.len();
    let noun = if count == 1 { "rule" } else { "rules" };
    let preview: Vec<&str> = items.iter().take(2).map(String::as_str).collect();
    let suffix = if count > 2 { ", …" } else { "" };
    format!("{count} {noun}: {}{suffix}", preview.join(", "))
}

pub(super) fn summarize_argv_list(rules: &[Vec<String>]) -> String {
    let flat: Vec<String> = rules.iter().map(|r| r.join(" ")).collect();
    summarize_list(&flat)
}

fn parse_env_map(s: &str) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    if s.trim().is_empty() {
        return Ok(map);
    }
    for entry in s.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let Some((k, v)) = entry.split_once('=') else {
            return Err(format!("invalid env entry `{entry}` (expected KEY=VALUE)"));
        };
        let key = k.trim();
        if key.is_empty() {
            return Err("env var key must not be empty".into());
        }
        map.insert(key.to_string(), v.trim().to_string());
    }
    Ok(map)
}

pub(crate) fn format_env_map(env: &BTreeMap<String, String>) -> String {
    env.iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

pub(crate) fn format_secs_human(secs: u64) -> String {
    if secs.is_multiple_of(3_600) && secs > 0 {
        format!("{}h", secs / 3_600)
    } else if secs.is_multiple_of(60) && secs > 0 {
        format!("{}m", secs / 60)
    } else {
        format!("{secs}s")
    }
}

fn format_model_option(
    id: &str,
    context_window: Option<u32>,
    price: Option<ModelPrice>,
    is_live: bool,
) -> String {
    let meta = format_model_meta(context_window, price, false, is_live, true);
    format!("{id}{meta}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_snapshot(first_run: bool) -> SetupSnapshot {
        SetupSnapshot {
            first_run,
            config_path: "~/.config/capy/config.toml".into(),
            credentials_path: "~/.config/capy/credentials.toml".into(),
            config: AppConfig::default(),
            credentials: Credentials::default(),
            env_keys: [false; 5],
            catalog: ModelCatalog::bundled(),
            sandbox_backend: "macOS Seatbelt".into(),
        }
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn quick_start_opens_provider_picker_shows_key_hints_and_saves() {
        let mut setup = SetupState::from_snapshot(sample_snapshot(true));
        assert!(setup.quick_mode);

        // Missing key hint explicitly tells user how to set ANTHROPIC_API_KEY.
        let hint = setup.api_key_hint(ProviderKind::Anthropic);
        assert!(hint.contains("export ANTHROPIC_API_KEY="), "{hint}");

        // Enter on Default Provider opens the 4-provider picker popup.
        setup.handle_key(key(KeyCode::Enter));
        assert!(setup.provider_picker.is_some());

        // Move down to Anthropic and select it.
        setup.handle_key(key(KeyCode::Down));
        let (cmd, _) = setup.handle_key(key(KeyCode::Enter));
        assert!(setup.provider_picker.is_none());
        assert_eq!(setup.config.provider, ProviderKind::Anthropic);
        assert!(matches!(cmd, Some(UiCommand::DiscoverModels { .. })));

        // Move to Model row, open picker, pick first bundled Anthropic model.
        setup.handle_key(key(KeyCode::Down));
        setup.handle_key(key(KeyCode::Enter));
        assert!(setup.model_picker.is_some());
        setup.handle_key(key(KeyCode::Enter));
        assert!(setup.config.providers.anthropic.model.is_some());

        // Move to API Key row, enter key (masked).
        setup.handle_key(key(KeyCode::Down));
        setup.handle_key(key(KeyCode::Enter));
        assert!(setup.editor.as_ref().is_some_and(|e| e.secret));
        for ch in "sk-ant-test-key".chars() {
            setup.handle_key(key(KeyCode::Char(ch)));
        }
        setup.handle_key(key(KeyCode::Enter));
        assert_eq!(
            setup.credentials.get(ProviderKind::Anthropic),
            Some("sk-ant-test-key")
        );

        // Save emits UiCommand::SaveSetup.
        let (cmd, _) = setup.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
        assert!(matches!(cmd, Some(UiCommand::SaveSetup { .. })));
    }

    #[test]
    fn providers_tab_lists_all_four_and_opens_individual_provider_popout() {
        let mut setup = SetupState::from_snapshot(sample_snapshot(false));
        assert_eq!(setup.tab, SetupTab::Providers);

        // Row 0 = Active Default Provider picker; Rows 1..=4 = Ollama, Anthropic, OpenAI, Gemini.
        setup.handle_key(key(KeyCode::Down)); // Row 1: Ollama
        setup.handle_key(key(KeyCode::Down)); // Row 2: Anthropic
        let (cmd, _) = setup.handle_key(key(KeyCode::Enter));
        assert!(matches!(
            cmd,
            Some(UiCommand::DiscoverModels {
                provider: ProviderKind::Anthropic,
                ..
            })
        ));
        assert_eq!(
            setup.provider_modal.as_ref().map(|m| m.provider),
            Some(ProviderKind::Anthropic)
        );

        // Inside Anthropic popout: row 0 = Model picker -> pick first model.
        setup.handle_key(key(KeyCode::Enter));
        assert!(setup.model_picker.is_some());
        setup.handle_key(key(KeyCode::Enter));
        assert!(setup.config.providers.anthropic.model.is_some());

        // Esc closes popout cleanly back to Providers tab.
        setup.handle_key(key(KeyCode::Esc));
        assert!(setup.provider_modal.is_none());
    }

    #[test]
    fn general_permissions_and_mcp_popout_tabs_work() {
        let mut setup = SetupState::from_snapshot(sample_snapshot(false));

        // Left/Right arrows switch between config tabs cleanly.
        assert_eq!(setup.tab, SetupTab::Providers);
        setup.handle_key(key(KeyCode::Right));
        assert_eq!(setup.tab, SetupTab::Pricing);
        setup.handle_key(key(KeyCode::Right));
        assert_eq!(setup.tab, SetupTab::General);
        setup.handle_key(key(KeyCode::Left));
        assert_eq!(setup.tab, SetupTab::Pricing);
        setup.handle_key(key(KeyCode::Left));
        assert_eq!(setup.tab, SetupTab::Providers);
        setup.handle_key(key(KeyCode::Left));
        assert_eq!(setup.tab, SetupTab::Mcp);

        // Tab 3: General -> edit max_turns (row 0) & toggle show_reasoning (row 2).
        setup.handle_key(key(KeyCode::Char('3')));
        assert_eq!(setup.tab, SetupTab::General);
        setup.handle_key(key(KeyCode::Enter));
        setup.handle_key(key(KeyCode::Backspace));
        setup.handle_key(key(KeyCode::Backspace));
        for ch in "35".chars() {
            setup.handle_key(key(KeyCode::Char(ch)));
        }
        setup.handle_key(key(KeyCode::Enter));
        assert_eq!(setup.config.max_turns, 35);

        setup.handle_key(key(KeyCode::Down));
        setup.handle_key(key(KeyCode::Down));
        let prev_reasoning = setup.config.show_reasoning;
        setup.handle_key(key(KeyCode::Enter));
        assert_eq!(setup.config.show_reasoning, !prev_reasoning);

        // Tab 8: Permissions -> opens structured List Editor Popout (no commas/semicolons).
        setup.handle_key(key(KeyCode::Char('8')));
        assert_eq!(setup.tab, SetupTab::Permissions);
        setup.handle_key(key(KeyCode::Enter));
        assert!(setup.list_modal.is_some());

        // Row 0 is `[ + Add Rule ]` when empty -> add first rule `cargo test`.
        setup.handle_key(key(KeyCode::Enter));
        for ch in "cargo test".chars() {
            setup.handle_key(key(KeyCode::Char(ch)));
        }
        setup.handle_key(key(KeyCode::Enter));

        // Move to `[ + Add Rule ]` (row 1) -> add second rule `git status`.
        setup.handle_key(key(KeyCode::Down));
        setup.handle_key(key(KeyCode::Enter));
        for ch in "git status".chars() {
            setup.handle_key(key(KeyCode::Char(ch)));
        }
        setup.handle_key(key(KeyCode::Enter));
        assert_eq!(
            setup.config.permissions.allow_run,
            vec![vec!["cargo", "test"], vec!["git", "status"]]
        );

        // Delete rule #2 via `d`, then close modal via Esc.
        setup.handle_key(key(KeyCode::Char('d')));
        assert_eq!(
            setup.config.permissions.allow_run,
            vec![vec!["cargo", "test"]]
        );
        setup.handle_key(key(KeyCode::Esc));
        assert!(setup.list_modal.is_none());

        // Tab 9: MCP -> press Enter directly on `[ + Add MCP Server ]` row.
        setup.handle_key(key(KeyCode::Char('9')));
        assert_eq!(setup.tab, SetupTab::Mcp);
        setup.handle_key(key(KeyCode::Enter));
        assert!(setup.mcp_modal.is_some());

        // Row 0: Name = docs
        setup.handle_key(key(KeyCode::Enter));
        for ch in "docs".chars() {
            setup.handle_key(key(KeyCode::Char(ch)));
        }
        setup.handle_key(key(KeyCode::Enter));

        // Row 1: Command = npx
        setup.handle_key(key(KeyCode::Down));
        setup.handle_key(key(KeyCode::Enter));
        for ch in "npx".chars() {
            setup.handle_key(key(KeyCode::Char(ch)));
        }
        setup.handle_key(key(KeyCode::Enter));

        // Row 2: Args = -y server
        setup.handle_key(key(KeyCode::Down));
        setup.handle_key(key(KeyCode::Enter));
        for ch in "-y server".chars() {
            setup.handle_key(key(KeyCode::Char(ch)));
        }
        setup.handle_key(key(KeyCode::Enter));

        // Row 3: Env = LOG_LEVEL=warn
        setup.handle_key(key(KeyCode::Down));
        setup.handle_key(key(KeyCode::Enter));
        for ch in "LOG_LEVEL=warn".chars() {
            setup.handle_key(key(KeyCode::Char(ch)));
        }
        setup.handle_key(key(KeyCode::Enter));

        // Row 4: [ Save Server ]
        setup.handle_key(key(KeyCode::Down));
        setup.handle_key(key(KeyCode::Enter));
        assert!(setup.mcp_modal.is_none());
        assert_eq!(setup.config.mcp_servers["docs"].command, "npx");
        assert_eq!(setup.config.mcp_servers["docs"].args, vec!["-y", "server"]);
        assert_eq!(setup.config.mcp_servers["docs"].env["LOG_LEVEL"], "warn");
    }

    #[test]
    fn setup_theme_selector_supports_selecting_custom_and_editing_colors() {
        let mut setup = SetupState::from_snapshot(sample_snapshot(false));
        setup.handle_key(key(KeyCode::Char('3'))); // General tab
        for _ in 0..9 {
            setup.handle_key(key(KeyCode::Down));
        }
        // Row 9 = theme -> opens theme selector popout modal instead of rotating.
        setup.handle_key(key(KeyCode::Enter));
        assert!(setup.theme_modal.is_some());

        // Move up once wraps from Capy (0) to Custom (last item).
        setup.handle_key(key(KeyCode::Up));
        setup.handle_key(key(KeyCode::Enter));
        assert!(setup.theme_modal.is_none());
        assert_eq!(setup.config.theme, ThemeName::Custom);
        assert!(setup.custom_colors_modal.is_some());

        // Edit row 0 (`accent`) to `#ff9e64`.
        setup.handle_key(key(KeyCode::Enter));
        for ch in "#ff9e64".chars() {
            setup.handle_key(key(KeyCode::Char(ch)));
        }
        setup.handle_key(key(KeyCode::Enter));
        assert_eq!(setup.config.theme_colors.accent.as_deref(), Some("#ff9e64"));
    }

    #[test]
    fn debug_redacts_secrets_and_double_save_and_editor_errors_behave_safely() {
        let mut setup = SetupState::from_snapshot(sample_snapshot(false));
        setup.open_api_key_editor(ProviderKind::Anthropic);
        for ch in "sk-secret-value-123".chars() {
            setup.handle_key(key(KeyCode::Char(ch)));
        }
        let dbg = format!("{:?}", setup.editor.as_ref().unwrap());
        assert!(!dbg.contains("sk-secret-value-123"), "{dbg}");
        assert!(dbg.contains("[REDACTED]"), "{dbg}");
        setup.handle_key(key(KeyCode::Enter));

        // UiCommand Debug also redacts API keys.
        let cmd = UiCommand::TestProvider {
            provider: ProviderKind::Anthropic,
            endpoint: "https://api.anthropic.com/v1".into(),
            api_key: setup.effective_api_key_override(ProviderKind::Anthropic),
        };
        let cmd_dbg = format!("{cmd:?}");
        assert!(!cmd_dbg.contains("sk-secret-value-123"), "{cmd_dbg}");
        assert!(cmd_dbg.contains("[REDACTED]"), "{cmd_dbg}");

        // Invalid pricing input sets error_message; Esc clears it cleanly.
        setup.handle_key(key(KeyCode::Char('2'))); // Pricing tab
        setup.handle_key(key(KeyCode::Char('a')));
        for ch in "bad-model -1.0 NaN".chars() {
            setup.handle_key(key(KeyCode::Char(ch)));
        }
        setup.handle_key(key(KeyCode::Enter));
        assert!(setup.error_message.is_some());
        assert!(setup.editor.is_some());
        setup.handle_key(key(KeyCode::Esc));
        assert!(setup.editor.is_none());
        assert!(setup.error_message.is_none());

        // Second Ctrl+S while saving is a no-op.
        setup.config.providers.ollama.model = Some("qwen3:8b".into());
        let (first, _) = setup.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
        assert!(matches!(first, Some(UiCommand::SaveSetup { .. })));
        let (second, _) =
            setup.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
        assert!(second.is_none());
    }

    #[test]
    fn providers_tab_reaches_capy_infer_and_role_cycler_includes_it() {
        let mut setup = SetupState::from_snapshot(sample_snapshot(false));
        assert_eq!(setup.row_count(), 1 + ProviderKind::ALL.len());
        // Navigate down to row 5 (CapyInfer) and open its provider modal.
        for _ in 0..5 {
            setup.handle_key(key(KeyCode::Down));
        }
        assert_eq!(setup.row, 5);
        setup.handle_key(key(KeyCode::Enter));
        assert_eq!(
            setup.provider_modal.as_ref().map(|m| m.provider),
            Some(ProviderKind::CapyInfer)
        );

        // `cycle_opt_provider` cycles through CapyInfer cleanly.
        assert_eq!(
            cycle_opt_provider(Some(ProviderKind::Gemini)),
            Some(ProviderKind::CapyInfer)
        );
        assert_eq!(cycle_opt_provider(Some(ProviderKind::CapyInfer)), None);
    }
}
