use crate::PathGuard;
use std::io::{self, Read};

const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";

pub const MAX_AGENTS_MD_BYTES: usize = 16_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedAgentsMd {
    pub text: String,
    pub total_bytes: usize,
    pub truncated: bool,
}

/// Loads `<project_root>/AGENTS.md` if it is a regular UTF-8 file allowed by
/// `PathGuard` (blocking symlink escapes and secret-path denies). Missing or empty
/// files silently return `None`; oversized files are read with a cap and safely
/// UTF-8 truncated.
pub fn load_agents_md(guard: &PathGuard) -> Option<LoadedAgentsMd> {
    let candidate = guard.root().join("AGENTS.md");
    if let Err(err) = std::fs::symlink_metadata(&candidate) {
        if err.kind() != io::ErrorKind::NotFound {
            eprintln!("{DIM}warning: skipping AGENTS.md ({err}){RESET}");
        }
        return None;
    }

    let canonical_file = match guard.resolve_existing("AGENTS.md") {
        Ok(p) => p,
        Err(err) => {
            eprintln!("{DIM}warning: ignoring AGENTS.md ({err}){RESET}");
            return None;
        }
    };
    let file = match std::fs::File::open(&canonical_file) {
        Ok(f) => f,
        Err(err) => {
            eprintln!("{DIM}warning: skipping AGENTS.md ({err}){RESET}");
            return None;
        }
    };
    let file_len = match file.metadata() {
        Ok(meta) if meta.is_file() => meta.len(),
        _ => {
            eprintln!("{DIM}warning: ignoring AGENTS.md (not a regular file){RESET}");
            return None;
        }
    };

    let read_cap = (MAX_AGENTS_MD_BYTES + 4) as u64;
    let mut raw = Vec::with_capacity(file_len.min(read_cap) as usize);
    if let Err(err) = file.take(read_cap).read_to_end(&mut raw) {
        eprintln!("{DIM}warning: skipping AGENTS.md ({err}){RESET}");
        return None;
    }
    let read_capped = (raw.len() as u64) < file_len;
    let text = match std::str::from_utf8(&raw) {
        Ok(s) => s,
        Err(err) if read_capped && err.error_len().is_none() => {
            std::str::from_utf8(&raw[..err.valid_up_to()]).unwrap()
        }
        Err(_) => {
            eprintln!("{DIM}warning: ignoring AGENTS.md (not valid UTF-8){RESET}");
            return None;
        }
    };
    let trimmed = if read_capped {
        text.trim_start()
    } else {
        text.trim()
    };
    if trimmed.is_empty() {
        return None;
    }

    if !read_capped && trimmed.len() <= MAX_AGENTS_MD_BYTES {
        return Some(LoadedAgentsMd {
            text: trimmed.to_string(),
            total_bytes: trimmed.len(),
            truncated: false,
        });
    }

    let total_bytes = if read_capped {
        usize::try_from(file_len).unwrap_or(usize::MAX)
    } else {
        trimmed.len()
    };
    let cut = trimmed.floor_char_boundary(MAX_AGENTS_MD_BYTES);
    let truncated_text = format!(
        "{}\n[truncated: showing first {cut} of {total_bytes} bytes]",
        &trimmed[..cut]
    );
    Some(LoadedAgentsMd {
        text: truncated_text,
        total_bytes,
        truncated: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::TempTree;

    #[test]
    fn agents_md_missing_empty_binary_and_present() {
        let dir = TempTree::new("agents_basic");
        let guard = PathGuard::default_for(&dir.root).unwrap();

        assert_eq!(load_agents_md(&guard), None);

        dir.write("AGENTS.md", "  \n\t \n");
        assert_eq!(load_agents_md(&guard), None);

        dir.write("AGENTS.md", [0xff, 0xfe, 0x00]);
        assert_eq!(load_agents_md(&guard), None);

        dir.write("AGENTS.md", "Run `cargo test` before commits.\n");
        let loaded = load_agents_md(&guard).expect("should load AGENTS.md");
        assert!(!loaded.truncated);
        assert_eq!(loaded.text, "Run `cargo test` before commits.");
    }

    #[test]
    fn agents_md_truncates_safely_on_multibyte_boundary() {
        let dir = TempTree::new("agents_big");
        let guard = PathGuard::default_for(&dir.root).unwrap();
        let content = format!("a{}", "é".repeat(9_000));
        dir.write("AGENTS.md", &content);

        let loaded = load_agents_md(&guard).expect("should load truncated AGENTS.md");
        assert!(loaded.truncated);
        assert_eq!(loaded.total_bytes, content.len());
        assert!(loaded.text.contains("[truncated: showing first"));
        assert!(loaded.text.len() < content.len());
    }

    #[cfg(unix)]
    #[test]
    fn agents_md_refuses_symlinks_escaping_root_or_pointing_to_denied_secrets() {
        let dir = TempTree::new("agents_symlink");
        dir.write("secret.txt", "TOP SECRET");
        dir.mkdir("repo");
        let repo = dir.root.join("repo");
        let outside = dir.root.join("secret.txt");
        let guard = PathGuard::default_for(&repo).unwrap();
        std::os::unix::fs::symlink(&outside, repo.join("AGENTS.md")).unwrap();

        assert_eq!(load_agents_md(&guard), None);

        std::fs::remove_file(repo.join("AGENTS.md")).unwrap();
        let env_file = repo.join(".env");
        std::fs::write(&env_file, "API_KEY=supersecret\n").unwrap();
        std::os::unix::fs::symlink(&env_file, repo.join("AGENTS.md")).unwrap();

        assert_eq!(load_agents_md(&guard), None);
    }
}
