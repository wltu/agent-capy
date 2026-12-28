use crossterm::cursor::{MoveTo, Show};
use crossterm::event::{
    DisableFocusChange, DisableMouseCapture, EnableFocusChange, EnableMouseCapture,
};
use crossterm::execute;
use crossterm::terminal::{
    Clear, ClearType, EnterAlternateScreen, LeaveAlternateScreen, SetTitle, disable_raw_mode,
    enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use std::fs::{self, OpenOptions};
use std::io::{self, Stdout, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, Once};

const MAX_LOG_BYTES: u64 = 2 * 1024 * 1024;

static TERMINAL_ACTIVE: AtomicBool = AtomicBool::new(false);
static MOUSE_ACTIVE: AtomicBool = AtomicBool::new(false);
static FOCUS_ACTIVE: AtomicBool = AtomicBool::new(false);
static TITLE_ACTIVE: AtomicBool = AtomicBool::new(false);
static PANIC_HOOK_ONCE: Once = Once::new();
static LOG_INIT_ONCE: Once = Once::new();

pub type TuiTerminal = Terminal<CrosstermBackend<Stdout>>;

/// Installs a process-wide panic hook that restores cooked terminal mode and
/// leaves the alternate screen *before* the panic backtrace prints.
pub fn install_panic_hook() {
    PANIC_HOOK_ONCE.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal();
            prev(info);
        }));
    });
}

/// Restores cooked mode, cursor visibility, mouse capture, and the primary
/// terminal screen. Safe and idempotent to call from both `Drop` and the panic
/// hook.
pub fn restore_terminal() {
    if !TERMINAL_ACTIVE.swap(false, Ordering::SeqCst) {
        return;
    }
    let mouse = MOUSE_ACTIVE.swap(false, Ordering::SeqCst);
    let focus = FOCUS_ACTIVE.swap(false, Ordering::SeqCst);
    let title = TITLE_ACTIVE.swap(false, Ordering::SeqCst);
    let mut stdout = io::stdout();
    if title {
        let _ = execute!(stdout, SetTitle(""));
    }
    if focus {
        let _ = execute!(stdout, DisableFocusChange);
    }
    if mouse {
        let _ = execute!(stdout, DisableMouseCapture);
    }
    let _ = execute!(stdout, LeaveAlternateScreen, Show);
    let _ = stdout.flush();
    let _ = disable_raw_mode();
}

/// RAII guard that enters raw mode and the alternate screen on creation and
/// guarantees terminal restoration on drop (including early returns or panics).
pub struct TerminalGuard {
    terminal: TuiTerminal,
}

impl TerminalGuard {
    pub fn enter(mouse_capture: bool) -> io::Result<Self> {
        install_panic_hook();
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(err) = execute!(
            stdout,
            EnterAlternateScreen,
            Clear(ClearType::All),
            MoveTo(0, 0)
        ) {
            let _ = disable_raw_mode();
            return Err(err);
        }
        if mouse_capture && let Err(err) = execute!(stdout, EnableMouseCapture) {
            let _ = execute!(stdout, LeaveAlternateScreen, Show);
            let _ = disable_raw_mode();
            return Err(err);
        }
        let focus_ok = execute!(stdout, EnableFocusChange).is_ok();
        TERMINAL_ACTIVE.store(true, Ordering::SeqCst);
        MOUSE_ACTIVE.store(mouse_capture, Ordering::SeqCst);
        FOCUS_ACTIVE.store(focus_ok, Ordering::SeqCst);

        let backend = CrosstermBackend::new(io::stdout());
        match Terminal::new(backend) {
            Ok(terminal) => Ok(Self { terminal }),
            Err(err) => {
                restore_terminal();
                Err(err)
            }
        }
    }

    pub fn set_title(&mut self, title: &str) {
        let safe: String = title.chars().filter(|c| !c.is_control()).take(80).collect();
        let mut stdout = io::stdout();
        if execute!(stdout, SetTitle(&safe)).is_ok() {
            TITLE_ACTIVE.store(true, Ordering::SeqCst);
        }
    }

    pub fn terminal_mut(&mut self) -> &mut TuiTerminal {
        &mut self.terminal
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal();
    }
}

/// Returns `true` when the UI should stick to pure 7-bit ASCII characters
/// (explicit `--ascii` flag or `TERM=dumb` / unset `TERM`).
pub fn should_use_ascii(cli_ascii: bool) -> bool {
    if cli_ascii {
        return true;
    }
    match std::env::var("TERM") {
        Ok(term) => {
            let t = term.trim().to_ascii_lowercase();
            t.is_empty() || t == "dumb"
        }
        Err(_) => false,
    }
}

/// Initializes file-backed `tracing` logging at `<log_dir>/tui.log`, truncating
/// the log file on startup if it already exceeds 2 MiB. Never writes to stdout
/// or stderr.
pub fn init_file_logging(log_dir: &Path) -> io::Result<PathBuf> {
    fs::create_dir_all(log_dir)?;
    let log_path = log_dir.join("tui.log");
    prepare_log_file(&log_path, MAX_LOG_BYTES)?;

    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)?;

    LOG_INIT_ONCE.call_once(|| {
        let writer = Mutex::new(file);
        let filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("capy_tui=info,warn"));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_ansi(false)
            .with_writer(writer)
            .try_init();
    });

    Ok(log_path)
}

fn prepare_log_file(path: &Path, max_bytes: u64) -> io::Result<()> {
    if let Ok(meta) = fs::metadata(path)
        && meta.len() > max_bytes
    {
        fs::write(path, b"")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_log_file_truncates_oversized_log_and_keeps_small_log() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tui.log");

        fs::write(&path, "small log\n").unwrap();
        prepare_log_file(&path, 64).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "small log\n");

        fs::write(&path, "x".repeat(128)).unwrap();
        prepare_log_file(&path, 64).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "");
    }

    #[test]
    fn panic_hook_restores_active_terminal_flag_before_unwinding() {
        install_panic_hook();
        TERMINAL_ACTIVE.store(true, Ordering::SeqCst);
        MOUSE_ACTIVE.store(false, Ordering::SeqCst);

        let result = std::panic::catch_unwind(|| {
            panic!("deliberate test panic for terminal restore");
        });
        assert!(result.is_err());
        assert!(
            !TERMINAL_ACTIVE.load(Ordering::SeqCst),
            "panic hook must clear TERMINAL_ACTIVE and restore cooked mode"
        );
    }

    #[test]
    fn restore_terminal_is_idempotent_when_inactive() {
        TERMINAL_ACTIVE.store(false, Ordering::SeqCst);
        restore_terminal();
        restore_terminal();
        assert!(!TERMINAL_ACTIVE.load(Ordering::SeqCst));
    }
}
