use capy_core::agent::AgentEvent;
use capy_core::config::RoleKind;
use capy_harness::features::FeatureId;
use capy_harness::runner::{RunBudgets, RunEvent, RunStage, StopReason};
use capy_tui::{
    AppState, ContextMeter, DriverEvent, HistorySeed, LayoutBreakpoint, TuiConfig, UiMode,
    breakpoint_for, render,
};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use std::path::PathBuf;
use std::time::Duration;
use tokio::sync::oneshot;

fn render_to_string(state: &mut AppState, width: u16, height: u16) -> String {
    let backend = TestBackend::new(width, height);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal
        .draw(|frame| render(frame, state))
        .expect("render must not panic");
    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..height {
        let mut line = String::new();
        for x in 0..width {
            line.push_str(buf[(x, y)].symbol());
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

fn base_repl_config(ascii_only: bool) -> TuiConfig {
    TuiConfig {
        mode: UiMode::Repl,
        model: "qwen3:8b".into(),
        endpoint: "http://localhost:11434".into(),
        cwd_label: "agent-capy".into(),
        session_short_id: Some("019abc12".into()),
        session_name: None,
        show_reasoning: true,
        price: None,
        ascii_only,
        mouse_capture: false,
        theme: capy_core::config::ThemeName::Capy,
        theme_colors: capy_core::config::ThemeColorsConfig::default(),
        initial_notices: vec!["→ config: .capy/config.toml".into()],
        initial_history: vec![],
        initial_context: Some(ContextMeter {
            estimated_tokens: 10_240,
            threshold_tokens: 24_000,
            context_window: 32_768,
        }),
        initial_setup: None,
    }
}

fn populated_run_state(ascii_only: bool, finished: bool) -> AppState {
    let budgets = RunBudgets {
        max_duration: Duration::from_secs(3600),
        max_tokens: Some(120_000),
        max_cost_usd: Some(2.50),
        max_feature_duration: Duration::from_secs(900),
        max_feature_tokens: None,
        max_feature_attempts: 3,
        max_consecutive_skips: 3,
        use_evaluator: true,
        use_sprint_contracts: true,
    };
    let mut cfg = base_repl_config(ascii_only);
    cfg.mode = UiMode::Run {
        goal: "Build a CSV summary CLI".into(),
        budgets,
    };
    cfg.initial_notices.clear();
    let mut state = AppState::new(cfg);

    state.apply_run_event(RunEvent::RunStarted {
        run_id: "run-019abc".into(),
        goal: "Build a CSV summary CLI".into(),
        total_features: 10,
    });
    state.apply_run_event(RunEvent::FeaturePicked {
        id: FeatureId::new("F004").unwrap(),
        description: "Support --group-by column aggregation".into(),
        attempt: 1,
    });
    state.apply_run_event(RunEvent::StageChanged {
        stage: RunStage::Contracting,
    });
    state.apply_run_event(RunEvent::StageChanged {
        stage: RunStage::Building,
    });
    state.apply_run_event(RunEvent::RoleStarted {
        role: RoleKind::Generator,
        model: "qwen3:8b".into(),
        session_id: "019def34".into(),
    });
    state.apply_run_event(RunEvent::ResetTriggered {
        count: 1,
        reason: "context threshold".into(),
    });
    state.apply_run_event(RunEvent::FeaturePassed {
        id: FeatureId::new("F003").unwrap(),
        passing_count: 4,
        total_count: 10,
    });
    state.apply_run_event(RunEvent::EvaluatorVerdict {
        feature_id: FeatureId::new("F003").unwrap(),
        sprint: 1,
        passed: true,
        summary: "All CLI checks passed".into(),
    });
    state.apply_run_event(RunEvent::BudgetUpdated {
        elapsed_secs: 420,
        max_secs: 3600,
        tokens_used: 48_500,
        max_tokens: Some(120_000),
        cost_usd: Some(0.42),
    });
    state.apply_agent_event(AgentEvent::TextDelta(
        "Implementing --group-by aggregation in src/agg.rs.".into(),
    ));
    state.apply_agent_event(AgentEvent::ToolCallStarted {
        id: "t1".into(),
        name: "read_file".into(),
    });
    state.apply_agent_event(AgentEvent::ToolResult {
        id: "t1".into(),
        name: "read_file".into(),
        content: "fn main() {}".into(),
        is_error: false,
        malformed_kind: None,
    });
    state.apply_agent_event(AgentEvent::ToolCallStarted {
        id: "t2".into(),
        name: "edit_file".into(),
    });

    if finished {
        state.apply_agent_event(AgentEvent::ToolResult {
            id: "t2".into(),
            name: "edit_file".into(),
            content: "edited".into(),
            is_error: false,
            malformed_kind: None,
        });
        state.apply_run_event(RunEvent::RunFinished {
            stop_reason: StopReason::AllFeaturesPassed,
            report_path: Some(PathBuf::from(".capy/reports/run-019abc.md")),
        });
    }

    state
}

#[test]
fn repl_wide_streaming_and_parallel_tools_render_cleanly() {
    let mut cfg = base_repl_config(false);
    cfg.initial_history = vec![
        HistorySeed::User("What crate is this?".into()),
        HistorySeed::Assistant("This is agent-capy.".into()),
    ];
    let mut state = AppState::new(cfg);
    state.push_user_message("Inspect Cargo.toml and src/main.rs".into());
    state.apply_agent_event(AgentEvent::ReasoningDelta(
        "I should read both files in parallel.".into(),
    ));
    state.apply_agent_event(AgentEvent::TextDelta(
        "Checking Cargo.toml and src/main.rs now.".into(),
    ));
    state.apply_agent_event(AgentEvent::ToolCallStarted {
        id: "c1".into(),
        name: "read_file".into(),
    });
    state.apply_agent_event(AgentEvent::ToolCallArguments {
        id: "c1".into(),
        arguments: r#"{"path":"Cargo.toml"}"#.into(),
    });
    state.apply_agent_event(AgentEvent::ToolCallStarted {
        id: "c2".into(),
        name: "read_file".into(),
    });
    state.apply_agent_event(AgentEvent::ToolCallArguments {
        id: "c2".into(),
        arguments: r#"{"path":"src/main.rs"}"#.into(),
    });

    let rendered = render_to_string(&mut state, 110, 30);
    assert!(rendered.contains("Capybara"));
    assert!(rendered.contains("tools x2+"));
    assert!(rendered.contains("_(o)>"));
    assert!(rendered.contains("Tools (2 active)"));
    assert!(rendered.contains("Bath "));
    assert!(rendered.contains("31%"));
    assert!(rendered.contains("thinking:"));
    assert!(rendered.contains("This is agent-capy."));
    insta::assert_snapshot!("repl_wide_streaming_and_tools", rendered);
}

#[test]
fn repl_done_state_renders_yuzu_on_capybara_head() {
    let mut state = AppState::new(base_repl_config(false));
    state.push_user_message("hello".into());
    state.apply_agent_event(AgentEvent::TextDelta("Hi there!".into()));
    state.apply_driver_event(DriverEvent::TurnFinished {
        cancelled: false,
        summary: None,
    });

    let rendered = render_to_string(&mut state, 110, 28);
    assert!(rendered.contains("done (yuzu!)"));
    assert!(rendered.contains("( o )"));
    assert!(rendered.contains("\\|/"));
    insta::assert_snapshot!("repl_done_yuzu", rendered);
}

#[test]
fn approval_modal_sanitizes_control_chars_and_scrolls_long_diffs() {
    let mut state = AppState::new(base_repl_config(false));
    let mut diff = String::from("--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,3 +1,50 @@\n");
    diff.push_str("-old \x1b[31m\u{202e}spoof\n");
    for i in 0..60 {
        diff.push_str(&format!("+added line {i}\n"));
    }
    let (tx, _rx) = oneshot::channel();
    state.apply_agent_event(AgentEvent::ApprovalNeeded {
        tool: "edit_file".into(),
        preview: diff,
        allow_session: true,
        respond: tx,
    });

    let rendered = render_to_string(&mut state, 104, 28);
    assert!(rendered.contains("Approval needed: edit_file"));
    assert!(rendered.contains("[y] Approve"));
    assert!(rendered.contains("[a] Always (session)"));
    assert!(rendered.contains("\\u{1b}"));
    assert!(rendered.contains("\\u{202e}"));
    assert!(state.pending_approval.as_ref().unwrap().max_scroll > 0);
    insta::assert_snapshot!("approval_modal_diff", rendered);

    state.scroll_modal_down(10);
    let scrolled = render_to_string(&mut state, 104, 28);
    assert!(scrolled.contains("added line 15"));
}

#[test]
fn run_dashboard_renders_across_wide_medium_and_tiny_breakpoints() {
    let mut wide_state = populated_run_state(false, false);
    let wide = render_to_string(&mut wide_state, 120, 36);
    assert_eq!(
        breakpoint_for(ratatui::layout::Rect::new(0, 0, 120, 36)),
        LayoutBreakpoint::Wide
    );
    assert!(wide.contains("Run Dashboard"));
    assert!(wide.contains("4/10"));
    assert!(wide.contains("F004"));
    assert!(wide.contains("building"));
    assert!(wide.contains("generator"));
    assert!(wide.contains("$0.42"));
    assert!(wide.contains("PASS"));
    insta::assert_snapshot!("run_dashboard_wide", wide);

    let mut med_state = populated_run_state(false, false);
    let med = render_to_string(&mut med_state, 80, 24);
    assert_eq!(
        breakpoint_for(ratatui::layout::Rect::new(0, 0, 80, 24)),
        LayoutBreakpoint::Medium
    );
    assert!(med.contains("Run Dashboard"));
    assert!(med.contains("Feat 4/10"));
    assert!(med.contains("F004"));
    insta::assert_snapshot!("run_dashboard_medium_80x24", med);

    let mut tiny_state = populated_run_state(false, true);
    let tiny = render_to_string(&mut tiny_state, 50, 12);
    assert_eq!(
        breakpoint_for(ratatui::layout::Rect::new(0, 0, 50, 12)),
        LayoutBreakpoint::Tiny
    );
    assert!(tiny.contains("4/10"));
    insta::assert_snapshot!("run_dashboard_tiny_50x12", tiny);
}

#[test]
fn ascii_mode_emits_only_7bit_ascii_characters() {
    let mut state = populated_run_state(true, false);
    let out = render_to_string(&mut state, 120, 36);
    assert!(
        out.is_ascii(),
        "expected pure 7-bit ASCII output in --ascii mode, found non-ASCII chars:\n{out}"
    );
}

#[test]
fn resize_storm_never_panics_across_all_sizes_and_states() {
    // Representative dense grid covering (20, 8) through (240, 80), including
    // exact breakpoint edges and ultra-narrow/ultra-short terminals.
    let widths = [20, 21, 30, 45, 69, 70, 79, 80, 99, 100, 120, 160, 240];
    let heights = [8, 9, 10, 15, 16, 20, 24, 31, 32, 45, 80];

    // 1. Idle REPL
    let mut idle = AppState::new(base_repl_config(false));
    // 2. Streaming REPL with modal open
    let mut modal = AppState::new(base_repl_config(false));
    modal.push_user_message("edit main.rs".into());
    modal.apply_agent_event(AgentEvent::TextDelta("Proposing change...".into()));
    let (tx, _rx) = oneshot::channel();
    modal.apply_agent_event(AgentEvent::ApprovalNeeded {
        tool: "edit_file".into(),
        preview: "--- a/m\n+++ b/m\n@@ -1 +1 @@\n-old\n+new".into(),
        allow_session: true,
        respond: tx,
    });
    // 3. Active `capy run` dashboard
    let mut run_active = populated_run_state(false, false);
    // 4. Finished `capy run` dashboard in ASCII mode
    let mut run_done = populated_run_state(true, true);

    for w in widths {
        for h in heights {
            for state in [&mut idle, &mut modal, &mut run_active, &mut run_done] {
                state.clamp_scrolls_on_resize();
                let _ = render_to_string(state, w, h);
            }
        }
    }
}

#[test]
fn input_box_scrolls_horizontally_and_vertically_for_long_prompts() {
    let mut state = AppState::new(base_repl_config(false));
    let long_prompt = format!("{}TAIL_VISIBLE", "a".repeat(95));
    for ch in long_prompt.chars() {
        state.input.insert_char(ch);
    }
    let rendered = render_to_string(&mut state, 80, 24);
    assert!(
        rendered.contains("TAIL_VISIBLE"),
        "long single-line prompt must scroll horizontally to keep tail visible:\n{rendered}"
    );

    state.input.clear();
    for line_no in 1..=7 {
        if line_no > 1 {
            state.input.insert_newline();
        }
        for ch in format!("line {line_no}").chars() {
            state.input.insert_char(ch);
        }
    }
    let multi = render_to_string(&mut state, 80, 24);
    assert!(
        multi.contains("line 7"),
        "7-line prompt must scroll vertically so active line 7 is visible:\n{multi}"
    );
}

#[test]
fn word_wrapped_conversation_and_approval_modal_reach_final_line() {
    let mut state = AppState::new(base_repl_config(false));
    let long_prose = format!("{}FINAL_SENTINEL", "abcdefghij ".repeat(40));
    state.push_user_message("explain".into());
    state.apply_agent_event(AgentEvent::TextDelta(long_prose.clone()));

    let rendered = render_to_string(&mut state, 40, 12);
    assert!(
        rendered.contains("FINAL_SENTINEL"),
        "auto-follow on word-wrapped conversation must show final token:\n{rendered}"
    );

    let (tx, _rx) = oneshot::channel();
    state.apply_agent_event(AgentEvent::ApprovalNeeded {
        tool: "bash".into(),
        preview: long_prose,
        allow_session: false,
        respond: tx,
    });
    let _ = render_to_string(&mut state, 40, 14);
    let max_scroll = state.pending_approval.as_ref().unwrap().max_scroll;
    state.scroll_modal_down(max_scroll);
    let modal_bottom = render_to_string(&mut state, 40, 14);
    assert!(
        modal_bottom.contains("FINAL_SENTINEL"),
        "scrolling word-wrapped approval modal to max_scroll must reveal end:\n{modal_bottom}"
    );
}

#[test]
fn multiline_notices_render_separate_lines_and_new_modals_honor_ascii_and_small_sizes() {
    use capy_core::catalog::ModelCatalog;
    use capy_core::config::{AppConfig, ProviderKind};
    use capy_core::credentials::Credentials;
    use capy_tui::{
        DriverEvent, FeatureBoardItem, ModelSwitchSnapshot, SessionListItem, SetupSnapshot,
    };

    // 1. Multi-line Notice renders distinct lines and reaches the final line on auto-follow.
    let mut state = AppState::new(base_repl_config(true));
    let help = (1..=16)
        .map(|i| format!("line-{i:02}: /cmd{i}"))
        .collect::<Vec<_>>()
        .join("\n");
    state.push_notice(help);
    let rendered = render_to_string(&mut state, 80, 14);
    assert!(
        rendered.contains("line-16: /cmd16"),
        "multi-line notice must reach last line:\n{rendered}"
    );
    assert!(
        !rendered.contains("line-15: /cmd15line-16"),
        "multi-line notice must not collapse newlines:\n{rendered}"
    );
    assert!(
        rendered.is_ascii(),
        "ascii mode must stay pure 7-bit ASCII:\n{rendered}"
    );

    // 2. Features, Sessions, Model switcher, and Setup modals stay 7-bit ASCII and never panic at tiny sizes.
    state.messages.clear();
    state.apply_driver_event(DriverEvent::FeaturesBoardOpened {
        project: "proj\x1b]52;c;abc\x07".into(),
        items: vec![FeatureBoardItem {
            id: "F001".into(),
            category: "core".into(),
            description: "desc\nsecond".into(),
            priority: 1,
            passes: false,
        }],
    });
    let out = render_to_string(&mut state, 80, 24);
    assert!(out.is_ascii(), "features modal non-ASCII:\n{out}");
    assert!(!out.contains('\x1b'));
    state.features_modal = None;

    state.apply_driver_event(DriverEvent::SessionsPickerOpened(vec![SessionListItem {
        id: "019abc".into(),
        short_id: "019abc".into(),
        name: Some("Demo".into()),
        first_prompt: Some("hi\nthere".into()),
        model: Some("gpt-4o".into()),
        turns: 1,
        chain_badge: None,
    }]));
    let out = render_to_string(&mut state, 80, 24);
    assert!(out.is_ascii(), "sessions modal non-ASCII:\n{out}");
    state.sessions_modal = None;

    state.apply_driver_event(DriverEvent::ModelPickerOpened(Box::new(
        ModelSwitchSnapshot {
            active_provider: ProviderKind::OpenAi,
            active_model: "gpt-4o".into(),
            catalog: ModelCatalog::bundled(),
            configured_models: [None, None, Some("gpt-4o".into()), None, None],
        },
    )));
    let out = render_to_string(&mut state, 80, 24);
    assert!(out.is_ascii(), "model switcher non-ASCII:\n{out}");
    state.model_switcher = None;

    state.apply_driver_event(DriverEvent::SetupOpened(Box::new(SetupSnapshot {
        first_run: false,
        config_path: "~/.config/capy/config.toml".into(),
        credentials_path: "~/.config/capy/credentials.toml".into(),
        config: AppConfig::default(),
        credentials: Credentials::default(),
        env_keys: [false; 5],
        catalog: ModelCatalog::bundled(),
        sandbox_backend: "macOS Seatbelt".into(),
    })));
    let out = render_to_string(&mut state, 80, 24);
    assert!(out.is_ascii(), "setup screen non-ASCII:\n{out}");

    for (w, h) in [(0, 0), (1, 1), (20, 8), (80, 14)] {
        let _ = render_to_string(&mut state, w, h);
    }
}

#[test]
fn context_chips_bar_shows_overflow_and_honors_ascii_mode() {
    use capy_tui::ContextAttachment;

    let cfg = base_repl_config(true);
    let mut state = AppState::new(cfg);
    state.messages.clear();

    for i in 1..=4 {
        state.apply_driver_event(DriverEvent::SelectionPinned(ContextAttachment {
            path: format!("/repo/crates/capy-tui/src/module_{i}.rs"),
            display_path: format!("crates/capy-tui/src/module_{i}.rs"),
            start_line: Some(i * 10),
            end_line: Some(i * 10 + 5),
            text: "fn demo() {}".into(),
            truncated: false,
        }));
    }
    state.apply_driver_event(DriverEvent::LiveSelectionChanged(Some(ContextAttachment {
        path: "/repo/src/main.rs".into(),
        display_path: "src/main.rs".into(),
        start_line: Some(1),
        end_line: Some(3),
        text: "fn main() {}".into(),
        truncated: false,
    })));

    let narrow = render_to_string(&mut state, 80, 18);
    assert!(narrow.is_ascii(), "ascii mode must stay 7-bit:\n{narrow}");
    assert!(
        narrow.contains("(+") && narrow.contains("more)"),
        "overflow badge must appear when chips exceed bar width:\n{narrow}"
    );

    // Unicode mode shows live chip prefix cleanly when width fits.
    state.ascii_only = false;
    state.clear_pinned_context();
    let unicode = render_to_string(&mut state, 100, 18);
    assert!(
        unicode.contains("✦ @src/main.rs:L1-L3 (selected)"),
        "{unicode}"
    );
}

#[test]
fn assistant_markdown_renders_prettily_and_conversation_rows_never_include_tools_or_side_borders() {
    let mut cfg = base_repl_config(false);
    cfg.initial_notices.clear();
    let mut state = AppState::new(cfg);

    state.push_user_message("How does logging work?".into());
    state.apply_agent_event(AgentEvent::ToolCallStarted {
        id: "t1".into(),
        name: "read_file".into(),
    });
    state.apply_agent_event(AgentEvent::ToolCallArguments {
        id: "t1".into(),
        arguments: r#"{"path":"src/logging.rs"}"#.into(),
    });
    state.apply_agent_event(AgentEvent::ToolResult {
        id: "t1".into(),
        name: "read_file".into(),
        content: "ok".into(),
        is_error: false,
        malformed_kind: None,
    });
    state.apply_agent_event(AgentEvent::TextDelta(
        "## Logging Behavior\n\n\
         **The inputs aren\u{2019}t logged, only the outcomes.**\n\n\
         - Uses `tracing` for structured output\n\
         - [x] Redacts sensitive arguments\n\n\
         ```rust\n\
         fn log_outcome(ok: bool) {\n\
             tracing::info!(ok);\n\
         }\n\
         ```"
        .into(),
    ));
    state.apply_driver_event(DriverEvent::TurnFinished {
        cancelled: false,
        summary: None,
    });

    let rendered = render_to_string(&mut state, 110, 34);

    // Markdown syntax markers and redundant `capy> ` prefix must not appear.
    assert!(
        rendered.contains("The inputs aren\u{2019}t logged, only the outcomes."),
        "bold text missing:\n{rendered}"
    );
    assert!(
        !rendered.contains("capy> "),
        "assistant replies must not prefix lines with capy> :\n{rendered}"
    );
    assert!(
        !rendered.contains("**The inputs"),
        "raw ** markers must not leak:\n{rendered}"
    );
    assert!(
        !rendered.contains("## Logging"),
        "raw ## heading markers must not leak:\n{rendered}"
    );
    assert!(
        !rendered.contains("```"),
        "raw code fences must not leak:\n{rendered}"
    );
    assert!(rendered.contains("• Uses tracing for structured output"));
    assert!(rendered.contains("✓ Redacts sensitive arguments"));
    assert!(rendered.contains("─── rust ───"));

    // Copy-friendly layout invariant: no row containing conversation prose or
    // code may share its line with Tools panel text or vertical box walls.
    for target in [
        "Logging Behavior",
        "The inputs aren\u{2019}t logged, only the outcomes.",
        "Uses tracing for structured output",
        "fn log_outcome(ok: bool) {",
    ] {
        let row = rendered
            .lines()
            .find(|l| l.contains(target))
            .unwrap_or_else(|| panic!("expected row containing `{target}` in:\n{rendered}"));
        assert!(
            !row.contains("read_file") && !row.contains("Tools ("),
            "conversation row must not share horizontal line with Tools:\n{row}"
        );
        assert!(
            !row.contains('│') && !row.contains('▎'),
            "conversation prose/code row must have no vertical border chars for clean copy:\n{row}"
        );
    }

    // Tools strip still appears cleanly below conversation and toggles off with F2.
    assert!(rendered.contains("Tools (1)"));
    assert!(rendered.contains("read_file"));
    state.show_activity = false;
    let hidden = render_to_string(&mut state, 110, 34);
    assert!(
        !hidden.contains("Tools (1)"),
        "F2 toggle must hide stacked Tools strip:\n{hidden}"
    );

    // Pure 7-bit ASCII mode stays 100% ASCII even with rich Markdown.
    state.ascii_only = true;
    state.show_activity = true;
    // Replace curly apostrophe for pure-ASCII verification of UI chrome & markdown glyphs.
    state.messages.clear();
    state.push_user_message("show summary".into());
    state.apply_agent_event(AgentEvent::TextDelta(
        "## Title\n- **Bold** `code`\n- [x] Done\n> Quote\n---\n| A | B |\n|---|---|\n| 1 | 2 |\n```rust\nlet x = 1;\n```"
            .into(),
    ));
    let ascii = render_to_string(&mut state, 110, 34);
    assert!(
        ascii.is_ascii(),
        "rich markdown in --ascii mode must emit pure 7-bit ASCII:\n{ascii}"
    );
}
