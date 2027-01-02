use crate::config::{
    AppConfig, ConfigError, McpServerConfig, ModelPrice, ModelProfile, PartialConfig,
    PermissionsConfig, ProviderKind, ProviderSettings, RoleConfig, RoleKind, RunConfig,
    SandboxConfig, ThemeColorsConfig, V2Config, WorkUnitSize, user_config_dir,
};
use crate::context::ContextStrategy;
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use toml_edit::{Array, DocumentMut, InlineTable, Item, Table, Value, value};

const STARTER_CONFIG_HEADER: &str = "\
# capy user configuration (~/.config/capy/config.toml)
# Managed by `/setup` (comments and custom formatting are preserved on save).
# API keys are never stored here — set env vars or use `/setup` (saved in credentials.toml, mode 0600).
";

/// Comment-preserving editor for `~/.config/capy/config.toml` backed by `toml_edit`.
#[derive(Debug, Clone)]
pub struct ConfigEditor {
    doc: DocumentMut,
    existed: bool,
}

impl ConfigEditor {
    /// Opens an existing `config.toml` preserving all comments/formatting, or creates
    /// a starter document if the file does not exist yet.
    pub fn open_or_default(path: &Path) -> Result<Self, ConfigError> {
        match fs::read_to_string(path) {
            Ok(raw) => {
                let doc = raw.parse::<DocumentMut>().map_err(|e| ConfigError::Parse {
                    path: path.to_path_buf(),
                    line: None,
                    col: None,
                    message: e.to_string(),
                })?;
                Ok(Self { doc, existed: true })
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let doc = STARTER_CONFIG_HEADER
                    .parse::<DocumentMut>()
                    .expect("starter config header must parse");
                Ok(Self {
                    doc,
                    existed: false,
                })
            }
            Err(source) => Err(ConfigError::Io {
                path: path.to_path_buf(),
                source,
            }),
        }
    }

    /// Applies only changed fields between `baseline` and `updated` into the
    /// `toml_edit` document, preserving comments and untouched keys/sections.
    /// When creating a brand-new file (`!existed`), also writes the active
    /// `provider` and active `[providers.<kind>].model` cleanly.
    pub fn apply_changes(&mut self, baseline: &AppConfig, updated: &AppConfig) {
        let is_new = !self.existed;

        if is_new || updated.provider != baseline.provider {
            self.doc["provider"] = value(updated.provider.as_str());
        }
        if updated.theme != baseline.theme {
            self.doc["theme"] = value(updated.theme.as_str());
        }
        if updated.theme_colors != baseline.theme_colors {
            apply_theme_colors(
                self.doc.as_table_mut(),
                &baseline.theme_colors,
                &updated.theme_colors,
            );
        }

        if updated.endpoint != baseline.endpoint {
            self.doc["endpoint"] = value(updated.endpoint.clone());
        }
        if updated.model != baseline.model {
            set_or_remove_opt_str(self.doc.as_table_mut(), "model", updated.model.as_deref());
        }
        if updated.max_turns != baseline.max_turns {
            self.doc["max_turns"] = value(i64::from(updated.max_turns));
        }
        if updated.max_resets != baseline.max_resets {
            self.doc["max_resets"] = value(i64::from(updated.max_resets));
        }
        if updated.timeout_secs != baseline.timeout_secs {
            self.doc["timeout_secs"] = value(u64_to_toml_i64(updated.timeout_secs));
        }
        if updated.show_reasoning != baseline.show_reasoning {
            self.doc["show_reasoning"] = value(updated.show_reasoning);
        }
        if updated.load_agents_md != baseline.load_agents_md {
            self.doc["load_agents_md"] = value(updated.load_agents_md);
        }
        if updated.context_window != baseline.context_window {
            self.doc["context_window"] = value(i64::from(updated.context_window));
        }
        if updated.reserve_output_tokens != baseline.reserve_output_tokens {
            set_or_remove_opt_i64(
                self.doc.as_table_mut(),
                "reserve_output_tokens",
                updated.reserve_output_tokens.map(i64::from),
            );
        }
        if updated.compact_threshold_pct != baseline.compact_threshold_pct {
            self.doc["compact_threshold_pct"] = value(i64::from(updated.compact_threshold_pct));
        }
        if updated.context_strategy != baseline.context_strategy {
            set_or_remove_opt_str(
                self.doc.as_table_mut(),
                "context_strategy",
                updated.context_strategy.map(strategy_str),
            );
        }

        // [providers.<kind>]
        for kind in ProviderKind::ALL {
            let base_p = baseline.providers.get(kind);
            let upd_p = updated.providers.get(kind);
            let force_active = is_new && kind == updated.provider && upd_p.model.is_some();
            if force_active || upd_p != base_p {
                apply_provider_settings(self.doc.as_table_mut(), kind, base_p, upd_p, force_active);
            }
        }

        // [pricing."<model>"]
        if updated.pricing != baseline.pricing {
            apply_pricing(self.doc.as_table_mut(), &baseline.pricing, &updated.pricing);
        }

        // [profiles."<pattern>"]
        if updated.profiles != baseline.profiles {
            apply_profiles(
                self.doc.as_table_mut(),
                &baseline.profiles,
                &updated.profiles,
            );
        }

        // [v2]
        if updated.v2 != baseline.v2 {
            apply_v2(self.doc.as_table_mut(), &baseline.v2, &updated.v2);
        }

        // [roles.<role>]
        for role in [RoleKind::Planner, RoleKind::Generator, RoleKind::Evaluator] {
            let base_r = baseline.roles.get(role);
            let upd_r = updated.roles.get(role);
            if upd_r != base_r {
                apply_role(self.doc.as_table_mut(), role, base_r, upd_r);
            }
        }

        // [run]
        if updated.run != baseline.run {
            apply_run(self.doc.as_table_mut(), &baseline.run, &updated.run);
        }

        // [sandbox]
        if updated.sandbox != baseline.sandbox {
            apply_sandbox(self.doc.as_table_mut(), &baseline.sandbox, &updated.sandbox);
        }

        // [permissions]
        if updated.permissions != baseline.permissions {
            apply_permissions(
                self.doc.as_table_mut(),
                &baseline.permissions,
                &updated.permissions,
            );
        }

        // [mcp_servers.<name>]
        if updated.mcp_servers != baseline.mcp_servers {
            apply_mcp_servers(
                self.doc.as_table_mut(),
                &baseline.mcp_servers,
                &updated.mcp_servers,
            );
        }
    }

    pub fn render(&self) -> String {
        let mut s = self.doc.to_string();
        if !s.ends_with('\n') {
            s.push('\n');
        }
        s
    }

    /// Parses the rendered TOML through `PartialConfig` and validates the resulting
    /// `AppConfig` before anything is written to disk.
    pub fn validate_rendered(&self, path: &Path) -> Result<AppConfig, ConfigError> {
        let rendered = self.render();
        let partial: PartialConfig = toml::from_str(&rendered).map_err(|e| ConfigError::Parse {
            path: path.to_path_buf(),
            line: None,
            col: None,
            message: e.message().to_string(),
        })?;
        let mut cfg = AppConfig::default();
        cfg.apply(partial);
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates and atomically saves the edited document to `path`.
    pub fn save_atomic(&self, path: &Path) -> Result<AppConfig, ConfigError> {
        let validated = self.validate_rendered(path)?;
        let rendered = self.render();
        crate::write_file_atomic(path, rendered.as_bytes(), false).map_err(|source| {
            ConfigError::Io {
                path: path.to_path_buf(),
                source,
            }
        })?;
        Ok(validated)
    }
}

pub fn user_config_path() -> Option<PathBuf> {
    user_config_dir().map(|dir| dir.join("config.toml"))
}

/// Convenience helper: opens `~/.config/capy/config.toml` (or `explicit_path`),
/// applies changes between `baseline` and `updated`, validates, and saves atomically.
pub fn save_user_config(
    explicit_path: Option<&Path>,
    baseline: &AppConfig,
    updated: &AppConfig,
) -> Result<(PathBuf, AppConfig), ConfigError> {
    let path = match explicit_path {
        Some(p) => p.to_path_buf(),
        None => user_config_path().ok_or_else(|| {
            ConfigError::Invalid("could not determine user config directory".into())
        })?,
    };
    let mut editor = ConfigEditor::open_or_default(&path)?;
    editor.apply_changes(baseline, updated);
    let validated = editor.save_atomic(&path)?;
    Ok((path, validated))
}

fn u64_to_toml_i64(v: u64) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

fn strategy_str(s: ContextStrategy) -> &'static str {
    match s {
        ContextStrategy::Compact => "compact",
        ContextStrategy::Reset => "reset",
    }
}

fn get_table_mut_promoting_inline<'a>(parent: &'a mut Table, key: &str) -> Option<&'a mut Table> {
    if parent.get(key).is_some_and(|item| item.is_inline_table())
        && let Some(Item::Value(Value::InlineTable(inline))) = parent.remove(key)
    {
        let mut t = inline.into_table();
        t.set_implicit(false);
        parent[key] = Item::Table(t);
    }
    parent.get_mut(key).and_then(Item::as_table_mut)
}

fn ensure_table<'a>(parent: &'a mut Table, key: &str) -> &'a mut Table {
    if get_table_mut_promoting_inline(parent, key).is_none() {
        let mut t = Table::new();
        t.set_implicit(false);
        parent[key] = Item::Table(t);
    }
    parent[key].as_table_mut().expect("just inserted table")
}

fn ensure_implicit_parent_table<'a>(parent: &'a mut Table, key: &str) -> &'a mut Table {
    if get_table_mut_promoting_inline(parent, key).is_none() {
        let mut t = Table::new();
        t.set_implicit(true);
        parent[key] = Item::Table(t);
    }
    parent[key].as_table_mut().expect("just inserted table")
}

fn set_or_remove_opt_str(tbl: &mut Table, key: &str, val: Option<&str>) {
    match val.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => tbl[key] = value(v),
        None => {
            tbl.remove(key);
        }
    }
}

fn set_or_remove_opt_i64(tbl: &mut Table, key: &str, val: Option<i64>) {
    match val {
        Some(v) => tbl[key] = value(v),
        None => {
            tbl.remove(key);
        }
    }
}

fn set_or_remove_opt_f64(tbl: &mut Table, key: &str, val: Option<f64>) {
    match val {
        Some(v) => tbl[key] = value(v),
        None => {
            tbl.remove(key);
        }
    }
}

fn string_array(items: &[String]) -> Item {
    let mut arr = Array::new();
    for s in items {
        arr.push(s.as_str());
    }
    Item::Value(Value::Array(arr))
}

fn nested_string_array(items: &[Vec<String>]) -> Item {
    let mut outer = Array::new();
    for inner_vec in items {
        let mut inner = Array::new();
        for s in inner_vec {
            inner.push(s.as_str());
        }
        outer.push(Value::Array(inner));
    }
    Item::Value(Value::Array(outer))
}

fn apply_provider_settings(
    root: &mut Table,
    kind: ProviderKind,
    base: &ProviderSettings,
    upd: &ProviderSettings,
    force_active: bool,
) {
    let empty = upd.model.is_none() && upd.endpoint.is_none() && upd.max_tokens.is_none();
    let p_key = kind.as_str();
    let alias_key = (kind == ProviderKind::CapyInfer).then_some("capy_infer");
    if empty {
        if let Some(providers) = get_table_mut_promoting_inline(root, "providers") {
            providers.remove(p_key);
            if let Some(alias) = alias_key {
                providers.remove(alias);
            }
            if providers.is_empty() {
                root.remove("providers");
            }
        }
        return;
    }

    let providers = ensure_implicit_parent_table(root, "providers");
    let target_key = if let Some(alias) = alias_key
        && providers.contains_key(alias)
        && !providers.contains_key(p_key)
    {
        alias
    } else {
        if let Some(alias) = alias_key {
            providers.remove(alias);
        }
        p_key
    };
    let tbl = ensure_table(providers, target_key);
    if force_active || upd.model != base.model {
        set_or_remove_opt_str(tbl, "model", upd.model.as_deref());
    }
    if upd.endpoint != base.endpoint {
        set_or_remove_opt_str(tbl, "endpoint", upd.endpoint.as_deref());
    }
    if upd.max_tokens != base.max_tokens {
        set_or_remove_opt_i64(tbl, "max_tokens", upd.max_tokens.map(i64::from));
    }
}

fn apply_pricing(
    root: &mut Table,
    base: &BTreeMap<String, ModelPrice>,
    upd: &BTreeMap<String, ModelPrice>,
) {
    for removed in base.keys().filter(|k| !upd.contains_key(*k)) {
        if let Some(pricing) = get_table_mut_promoting_inline(root, "pricing") {
            pricing.remove(removed);
        }
    }
    for (model, price) in upd {
        if base.get(model) == Some(price) {
            continue;
        }
        let pricing = ensure_implicit_parent_table(root, "pricing");
        let tbl = ensure_table(pricing, model);
        tbl["input_per_million"] = value(price.input_per_million);
        tbl["output_per_million"] = value(price.output_per_million);
    }
    if upd.is_empty() {
        root.remove("pricing");
    }
}

fn apply_profiles(
    root: &mut Table,
    base: &BTreeMap<String, ModelProfile>,
    upd: &BTreeMap<String, ModelProfile>,
) {
    for removed in base.keys().filter(|k| !upd.contains_key(*k)) {
        if let Some(profiles) = get_table_mut_promoting_inline(root, "profiles") {
            profiles.remove(removed);
        }
    }
    for (pat, prof) in upd {
        if base.get(pat) == Some(prof) {
            continue;
        }
        let profiles = ensure_implicit_parent_table(root, "profiles");
        let tbl = ensure_table(profiles, pat);
        set_or_remove_opt_i64(tbl, "context_window", prof.context_window.map(i64::from));
        set_or_remove_opt_str(tbl, "strategy", prof.strategy.map(strategy_str));
        set_or_remove_opt_i64(
            tbl,
            "reset_threshold_pct",
            prof.reset_threshold_pct.map(i64::from),
        );
        set_or_remove_opt_i64(tbl, "reset_max_turns", prof.reset_max_turns.map(i64::from));
        set_or_remove_opt_str(tbl, "unit_size", prof.unit_size.map(WorkUnitSize::as_str));
    }
    if upd.is_empty() {
        root.remove("profiles");
    }
}

fn apply_theme_colors(root: &mut Table, base: &ThemeColorsConfig, upd: &ThemeColorsConfig) {
    if upd.is_empty() {
        root.remove("theme_colors");
        return;
    }
    let tbl = ensure_table(root, "theme_colors");
    if upd.accent != base.accent {
        set_or_remove_opt_str(tbl, "accent", upd.accent.as_deref());
    }
    if upd.secondary != base.secondary {
        set_or_remove_opt_str(tbl, "secondary", upd.secondary.as_deref());
    }
    if upd.highlight != base.highlight {
        set_or_remove_opt_str(tbl, "highlight", upd.highlight.as_deref());
    }
    if upd.danger != base.danger {
        set_or_remove_opt_str(tbl, "danger", upd.danger.as_deref());
    }
    if upd.muted != base.muted {
        set_or_remove_opt_str(tbl, "muted", upd.muted.as_deref());
    }
    if upd.text != base.text {
        set_or_remove_opt_str(tbl, "text", upd.text.as_deref());
    }
    if upd.border != base.border {
        set_or_remove_opt_str(tbl, "border", upd.border.as_deref());
    }
    if tbl.is_empty() {
        root.remove("theme_colors");
    }
}

fn apply_v2(root: &mut Table, base: &V2Config, upd: &V2Config) {
    let tbl = ensure_table(root, "v2");
    if upd.use_resets != base.use_resets {
        tbl["use_resets"] = value(upd.use_resets);
    }
    if upd.use_planner != base.use_planner {
        tbl["use_planner"] = value(upd.use_planner);
    }
    if upd.use_evaluator != base.use_evaluator {
        tbl["use_evaluator"] = value(upd.use_evaluator);
    }
    if upd.use_sprint_contracts != base.use_sprint_contracts {
        tbl["use_sprint_contracts"] = value(upd.use_sprint_contracts);
    }
    if upd.max_contract_rounds != base.max_contract_rounds {
        tbl["max_contract_rounds"] = value(i64::from(upd.max_contract_rounds));
    }
    if upd.max_eval_rounds != base.max_eval_rounds {
        tbl["max_eval_rounds"] = value(i64::from(upd.max_eval_rounds));
    }
}

fn apply_role(root: &mut Table, role: RoleKind, base: &RoleConfig, upd: &RoleConfig) {
    let empty = upd.provider.is_none()
        && upd.model.is_none()
        && upd.profile.is_none()
        && upd.max_turns.is_none()
        && upd.temperature.is_none();
    let r_key = role.as_str();
    if empty {
        if let Some(roles) = get_table_mut_promoting_inline(root, "roles") {
            roles.remove(r_key);
            if roles.is_empty() {
                root.remove("roles");
            }
        }
        return;
    }

    let roles = ensure_implicit_parent_table(root, "roles");
    let tbl = ensure_table(roles, r_key);
    if upd.provider != base.provider {
        set_or_remove_opt_str(tbl, "provider", upd.provider.map(ProviderKind::as_str));
    }
    if upd.model != base.model {
        set_or_remove_opt_str(tbl, "model", upd.model.as_deref());
    }
    if upd.profile != base.profile {
        set_or_remove_opt_str(tbl, "profile", upd.profile.as_deref());
    }
    if upd.max_turns != base.max_turns {
        set_or_remove_opt_i64(tbl, "max_turns", upd.max_turns.map(i64::from));
    }
    if upd.temperature != base.temperature {
        set_or_remove_opt_f64(tbl, "temperature", upd.temperature.map(f64::from));
    }
}

fn apply_run(root: &mut Table, base: &RunConfig, upd: &RunConfig) {
    let tbl = ensure_table(root, "run");
    if upd.max_duration_secs != base.max_duration_secs {
        tbl["max_duration_secs"] = value(u64_to_toml_i64(upd.max_duration_secs));
    }
    if upd.max_feature_duration_secs != base.max_feature_duration_secs {
        tbl["max_feature_duration_secs"] = value(u64_to_toml_i64(upd.max_feature_duration_secs));
    }
    if upd.max_tokens != base.max_tokens {
        set_or_remove_opt_i64(tbl, "max_tokens", upd.max_tokens.map(u64_to_toml_i64));
    }
    if upd.max_feature_tokens != base.max_feature_tokens {
        set_or_remove_opt_i64(
            tbl,
            "max_feature_tokens",
            upd.max_feature_tokens.map(u64_to_toml_i64),
        );
    }
    if upd.max_cost_usd != base.max_cost_usd {
        set_or_remove_opt_f64(tbl, "max_cost_usd", upd.max_cost_usd);
    }
    if upd.max_feature_attempts != base.max_feature_attempts {
        tbl["max_feature_attempts"] = value(i64::from(upd.max_feature_attempts));
    }
    if upd.max_consecutive_skips != base.max_consecutive_skips {
        tbl["max_consecutive_skips"] = value(i64::from(upd.max_consecutive_skips));
    }
    if upd.notify != base.notify {
        tbl["notify"] = value(upd.notify);
    }
}

fn apply_sandbox(root: &mut Table, base: &SandboxConfig, upd: &SandboxConfig) {
    let tbl = ensure_table(root, "sandbox");
    if upd.enabled != base.enabled {
        tbl["enabled"] = value(upd.enabled);
    }
    if upd.network != base.network {
        tbl["network"] = value(upd.network);
    }
    if upd.allow_network_for != base.allow_network_for {
        if upd.allow_network_for.is_empty() {
            tbl.remove("allow_network_for");
        } else {
            tbl["allow_network_for"] = nested_string_array(&upd.allow_network_for);
        }
    }
    if upd.allowed_hosts != base.allowed_hosts {
        if upd.allowed_hosts.is_empty() {
            tbl.remove("allowed_hosts");
        } else {
            tbl["allowed_hosts"] = string_array(&upd.allowed_hosts);
        }
    }
    if upd.allowed_ports != base.allowed_ports {
        let mut arr = Array::new();
        for &port in &upd.allowed_ports {
            arr.push(i64::from(port));
        }
        tbl["allowed_ports"] = Item::Value(Value::Array(arr));
    }
    if upd.memory_mb != base.memory_mb {
        match upd.memory_mb {
            Some(v) => tbl["memory_mb"] = value(u64_to_toml_i64(v)),
            None => {
                tbl.remove("memory_mb");
            }
        }
    }
    if upd.max_pids != base.max_pids {
        match upd.max_pids {
            Some(v) => tbl["max_pids"] = value(i64::from(v)),
            None => {
                tbl.remove("max_pids");
            }
        }
    }
    if upd.cpu_quota_pct != base.cpu_quota_pct {
        match upd.cpu_quota_pct {
            Some(v) => tbl["cpu_quota_pct"] = value(i64::from(v)),
            None => {
                tbl.remove("cpu_quota_pct");
            }
        }
    }
    if upd.max_file_size_mb != base.max_file_size_mb {
        match upd.max_file_size_mb {
            Some(v) => tbl["max_file_size_mb"] = value(u64_to_toml_i64(v)),
            None => {
                tbl.remove("max_file_size_mb");
            }
        }
    }
    if upd.isolation_mode != base.isolation_mode {
        tbl["isolation_mode"] = value(upd.isolation_mode.as_str());
    }
    if upd.microvm != base.microvm {
        if upd.microvm.is_empty() {
            tbl.remove("microvm");
        } else {
            let vm = ensure_table(tbl, "microvm");
            if upd.microvm.kernel_path != base.microvm.kernel_path {
                set_or_remove_opt_str(vm, "kernel_path", upd.microvm.kernel_path.as_deref());
            }
            if upd.microvm.rootfs_path != base.microvm.rootfs_path {
                set_or_remove_opt_str(vm, "rootfs_path", upd.microvm.rootfs_path.as_deref());
            }
            if upd.microvm.firecracker_bin != base.microvm.firecracker_bin {
                set_or_remove_opt_str(
                    vm,
                    "firecracker_bin",
                    upd.microvm.firecracker_bin.as_deref(),
                );
            }
            if upd.microvm.vcpus != base.microvm.vcpus {
                match upd.microvm.vcpus {
                    Some(v) => vm["vcpus"] = value(i64::from(v)),
                    None => {
                        vm.remove("vcpus");
                    }
                }
            }
            if upd.microvm.memory_mb != base.microvm.memory_mb {
                match upd.microvm.memory_mb {
                    Some(v) => vm["memory_mb"] = value(u64_to_toml_i64(v)),
                    None => {
                        vm.remove("memory_mb");
                    }
                }
            }
            if vm.is_empty() {
                tbl.remove("microvm");
            }
        }
    }
    if upd.extra_writable_paths != base.extra_writable_paths {
        if upd.extra_writable_paths.is_empty() {
            tbl.remove("extra_writable_paths");
        } else {
            tbl["extra_writable_paths"] = string_array(&upd.extra_writable_paths);
        }
    }
    if upd.extra_readable_paths != base.extra_readable_paths {
        if upd.extra_readable_paths.is_empty() {
            tbl.remove("extra_readable_paths");
        } else {
            tbl["extra_readable_paths"] = string_array(&upd.extra_readable_paths);
        }
    }
    if tbl.is_empty() {
        root.remove("sandbox");
    }
}

fn apply_permissions(root: &mut Table, base: &PermissionsConfig, upd: &PermissionsConfig) {
    let tbl = ensure_table(root, "permissions");
    if upd.allow_run != base.allow_run {
        if upd.allow_run.is_empty() {
            tbl.remove("allow_run");
        } else {
            tbl["allow_run"] = nested_string_array(&upd.allow_run);
        }
    }
    if upd.deny_run != base.deny_run {
        if upd.deny_run.is_empty() {
            tbl.remove("deny_run");
        } else {
            tbl["deny_run"] = nested_string_array(&upd.deny_run);
        }
    }
    if upd.allow_bash != base.allow_bash {
        if upd.allow_bash.is_empty() {
            tbl.remove("allow_bash");
        } else {
            tbl["allow_bash"] = string_array(&upd.allow_bash);
        }
    }
    if upd.deny_bash != base.deny_bash {
        if upd.deny_bash.is_empty() {
            tbl.remove("deny_bash");
        } else {
            tbl["deny_bash"] = string_array(&upd.deny_bash);
        }
    }
    if upd.deny_tools != base.deny_tools {
        if upd.deny_tools.is_empty() {
            tbl.remove("deny_tools");
        } else {
            tbl["deny_tools"] = string_array(&upd.deny_tools);
        }
    }
    if upd.deny_paths != base.deny_paths {
        if upd.deny_paths.is_empty() {
            tbl.remove("deny_paths");
        } else {
            tbl["deny_paths"] = string_array(&upd.deny_paths);
        }
    }
    if tbl.is_empty() {
        root.remove("permissions");
    }
}

fn apply_mcp_servers(
    root: &mut Table,
    base: &BTreeMap<String, McpServerConfig>,
    upd: &BTreeMap<String, McpServerConfig>,
) {
    for removed in base.keys().filter(|k| !upd.contains_key(*k)) {
        if let Some(mcp) = get_table_mut_promoting_inline(root, "mcp_servers") {
            mcp.remove(removed);
        }
    }
    for (name, srv) in upd {
        if base.get(name) == Some(srv) {
            continue;
        }
        let mcp = ensure_implicit_parent_table(root, "mcp_servers");
        let tbl = ensure_table(mcp, name);
        if let Some(url) = srv.trimmed_url() {
            tbl["url"] = value(url.to_string());
            tbl.remove("command");
        } else {
            tbl["command"] = value(srv.command.clone());
            tbl.remove("url");
        }
        if let Some(tr) = &srv.transport {
            tbl["transport"] = value(tr.clone());
        } else {
            tbl.remove("transport");
        }
        if srv.args.is_empty() {
            tbl.remove("args");
        } else {
            tbl["args"] = string_array(&srv.args);
        }
        if srv.env.is_empty() {
            tbl.remove("env");
        } else {
            let mut inline = InlineTable::new();
            for (k, v) in &srv.env {
                inline.insert(k, Value::from(v.as_str()));
            }
            tbl["env"] = Item::Value(Value::InlineTable(inline));
        }
        if srv.headers.is_empty() {
            tbl.remove("headers");
        } else {
            let mut inline = InlineTable::new();
            for (k, v) in &srv.headers {
                inline.insert(k, Value::from(v.as_str()));
            }
            tbl["headers"] = Item::Value(Value::InlineTable(inline));
        }
    }
    if upd.is_empty() {
        root.remove("mcp_servers");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::load_from;
    use tempfile::TempDir;

    #[test]
    fn preserves_comments_and_untouched_sections_on_edit() {
        let raw = "\
# Top-level user comment
provider = \"ollama\" # inline comment

# Keep this blank line and section comment
[providers.ollama]
model = \"qwen3.8-27b\"
endpoint = \"http://localhost:11434/v1\"

# Hand-tuned permissions comment
[permissions]
allow_run = [[\"cargo\", \"test\"]]
";
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, raw).unwrap();

        let baseline = load_from(Some(&path), None).unwrap().config;
        let mut updated = baseline.clone();
        updated.provider = ProviderKind::Anthropic;
        updated.providers.anthropic.model = Some("claude-sonnet-4-6".into());
        updated.max_turns = 30;
        updated.pricing.insert(
            "claude-sonnet-4-6".into(),
            ModelPrice {
                input_per_million: 3.0,
                output_per_million: 15.0,
            },
        );

        let mut editor = ConfigEditor::open_or_default(&path).unwrap();
        editor.apply_changes(&baseline, &updated);
        let saved = editor.save_atomic(&path).unwrap();

        let on_disk = fs::read_to_string(&path).unwrap();
        assert!(on_disk.contains("# Top-level user comment"), "{on_disk}");
        assert!(
            on_disk.contains("# Keep this blank line and section comment"),
            "{on_disk}"
        );
        assert!(
            on_disk.contains("# Hand-tuned permissions comment"),
            "{on_disk}"
        );
        assert!(
            on_disk.contains("allow_run = [[\"cargo\", \"test\"]]"),
            "{on_disk}"
        );
        assert_eq!(saved.provider, ProviderKind::Anthropic);
        assert_eq!(saved.resolved_model(), Some("claude-sonnet-4-6"));
        assert_eq!(saved.max_turns, 30);
        assert_eq!(
            saved.price_for("claude-sonnet-4-6"),
            Some(ModelPrice {
                input_per_million: 3.0,
                output_per_million: 15.0,
            })
        );
    }

    #[test]
    fn creates_new_file_with_starter_header_and_validates() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("capy").join("config.toml");
        let baseline = AppConfig::default();
        let mut updated = baseline.clone();
        updated.provider = ProviderKind::Ollama;
        updated.providers.ollama.model = Some("qwen3.8-27b".into());

        let (written, cfg) = save_user_config(Some(&path), &baseline, &updated).unwrap();
        assert_eq!(written, path);
        assert_eq!(cfg.resolved_model(), Some("qwen3.8-27b"));

        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("Managed by `/setup`"), "{text}");
        assert!(text.contains("[providers.ollama]"), "{text}");
    }

    #[test]
    fn invalid_config_fails_validation_without_clobbering_disk() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let original = "provider = \"ollama\"\nmodel = \"qwen3.8-27b\"\n";
        fs::write(&path, original).unwrap();

        let baseline = load_from(Some(&path), None).unwrap().config;
        let mut bad = baseline.clone();
        bad.max_turns = 0; // invalid

        let mut editor = ConfigEditor::open_or_default(&path).unwrap();
        editor.apply_changes(&baseline, &bad);
        assert!(editor.save_atomic(&path).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), original);
    }

    #[test]
    fn roundtrips_all_v2_roles_run_sandbox_permissions_and_mcp_sections() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let baseline = AppConfig::default();
        let mut updated = baseline.clone();
        updated.provider = ProviderKind::OpenAi;
        updated.providers.openai.model = Some("gpt-4o".into());
        updated.v2.use_evaluator = false;
        updated.roles.evaluator.model = Some("claude-sonnet-4-6".into());
        updated.roles.evaluator.provider = Some(ProviderKind::Anthropic);
        updated.run.max_cost_usd = Some(5.0);
        updated.run.notify = true;
        updated.sandbox.network = true;
        updated.sandbox.allowed_hosts = vec!["crates.io".into(), "*.pypi.org".into()];
        updated.sandbox.allowed_ports = vec![443];
        updated.sandbox.memory_mb = Some(4096);
        updated.sandbox.max_pids = Some(256);
        updated.sandbox.cpu_quota_pct = Some(400);
        updated.sandbox.max_file_size_mb = Some(512);
        updated.sandbox.isolation_mode = crate::config::IsolationMode::Cow;
        updated.sandbox.microvm.vcpus = Some(4);
        updated.permissions.deny_paths = vec!["secrets/**".into()];
        updated.mcp_servers.insert(
            "docs".into(),
            McpServerConfig {
                command: "npx".into(),
                args: vec!["-y".into(), "server".into()],
                env: BTreeMap::from([("LOG".into(), "warn".into())]),
                url: Some("   ".into()),
                ..McpServerConfig::default()
            },
        );
        updated.mcp_servers.insert(
            "remote".into(),
            McpServerConfig {
                url: Some("https://mcp.example.com/sse".into()),
                transport: Some("streamable-http".into()),
                headers: BTreeMap::from([("Authorization".into(), "Bearer tok".into())]),
                ..McpServerConfig::default()
            },
        );
        updated.profiles.insert(
            "qwen*".into(),
            ModelProfile {
                context_window: Some(65_536),
                strategy: Some(ContextStrategy::Reset),
                reset_threshold_pct: Some(70),
                reset_max_turns: Some(15),
                unit_size: Some(WorkUnitSize::Small),
            },
        );

        let (_, cfg) = save_user_config(Some(&path), &baseline, &updated).unwrap();
        assert!(!cfg.v2.use_evaluator);
        assert_eq!(cfg.roles.evaluator.provider, Some(ProviderKind::Anthropic));
        assert_eq!(cfg.run.max_cost_usd, Some(5.0));
        assert!(cfg.run.notify);
        assert!(cfg.sandbox.network);
        assert_eq!(cfg.sandbox.allowed_hosts, vec!["crates.io", "*.pypi.org"]);
        assert_eq!(cfg.sandbox.allowed_ports, vec![443]);
        assert_eq!(cfg.sandbox.memory_mb, Some(4096));
        assert_eq!(cfg.sandbox.max_pids, Some(256));
        assert_eq!(cfg.sandbox.cpu_quota_pct, Some(400));
        assert_eq!(cfg.sandbox.max_file_size_mb, Some(512));
        assert_eq!(
            cfg.sandbox.isolation_mode,
            crate::config::IsolationMode::Cow
        );
        assert_eq!(cfg.sandbox.microvm.vcpus, Some(4));
        assert_eq!(cfg.permissions.deny_paths, vec!["secrets/**"]);
        assert_eq!(cfg.mcp_servers["docs"].command, "npx");
        assert!(cfg.mcp_servers["docs"].trimmed_url().is_none());
        assert_eq!(
            cfg.mcp_servers["remote"].trimmed_url(),
            Some("https://mcp.example.com/sse")
        );
        assert_eq!(
            cfg.mcp_servers["remote"].transport.as_deref(),
            Some("streamable-http")
        );
        assert_eq!(
            cfg.mcp_servers["remote"]
                .headers
                .get("Authorization")
                .map(String::as_str),
            Some("Bearer tok")
        );
        assert_eq!(cfg.profiles["qwen*"].context_window, Some(65_536));
    }

    #[test]
    fn preserves_unchanged_keys_inside_inline_tables_and_file_mode() {
        let raw = r#"
provider = "ollama"
providers = { ollama = { model = "qwen3:8b", endpoint = "http://gpu:11434/v1" } }
permissions = { deny_bash = ["rm -rf"], deny_paths = [".env"] }
"#;
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, raw).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        }

        let baseline = load_from(Some(&path), None).unwrap().config;
        let mut updated = baseline.clone();
        updated.providers.ollama.model = Some("qwen3:14b".into());
        updated.permissions.allow_run = vec![vec!["cargo".into(), "test".into()]];

        let (_, saved) = save_user_config(Some(&path), &baseline, &updated).unwrap();
        assert_eq!(
            saved.providers.ollama.endpoint.as_deref(),
            Some("http://gpu:11434/v1")
        );
        assert_eq!(saved.providers.ollama.model.as_deref(), Some("qwen3:14b"));
        assert_eq!(saved.permissions.deny_bash, vec!["rm -rf"]);
        assert_eq!(saved.permissions.deny_paths, vec![".env"]);
        assert_eq!(saved.permissions.allow_run, vec![vec!["cargo", "test"]]);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "save_atomic must preserve 0600 permissions");
        }
    }

    #[test]
    fn save_user_config_updates_and_clears_underscore_capy_infer_table_without_duplicate() {
        let raw = r#"
provider = "capy-infer"
[providers.capy_infer]
model = "muse-v1"
endpoint = "/tmp/old.sock"
"#;
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, raw).unwrap();

        let baseline = load_from(Some(&path), None).unwrap().config;
        let mut updated = baseline.clone();
        updated.providers.capy_infer.model = Some("muse-v2".into());
        let (_, saved) = save_user_config(Some(&path), &baseline, &updated).unwrap();
        assert_eq!(saved.providers.capy_infer.model.as_deref(), Some("muse-v2"));
        assert_eq!(
            saved.providers.capy_infer.endpoint.as_deref(),
            Some("/tmp/old.sock")
        );

        let mut cleared = saved.clone();
        cleared.provider = ProviderKind::Ollama;
        cleared.providers.ollama.model = Some("qwen3:8b".into());
        cleared.providers.capy_infer = ProviderSettings::default();
        let (_, saved2) = save_user_config(Some(&path), &saved, &cleared).unwrap();
        assert_eq!(saved2.providers.capy_infer.model, None);
        assert_eq!(saved2.providers.capy_infer.endpoint, None);
    }

    #[test]
    fn save_user_config_preserves_codeintel_section_untouched() {
        let raw = r#"
provider = "ollama"
[providers.ollama]
model = "qwen3:8b"

[codeintel]
enabled = true
lsp = false
repo_map_tokens = 2048
"#;
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, raw).unwrap();

        let baseline = load_from(Some(&path), None).unwrap().config;
        let mut updated = baseline.clone();
        updated.providers.ollama.model = Some("qwen3:14b".into());
        let (_, saved) = save_user_config(Some(&path), &baseline, &updated).unwrap();
        assert!(saved.codeintel.enabled);
        assert!(!saved.codeintel.lsp);
        assert_eq!(saved.codeintel.repo_map_tokens, 2048);
    }
}
