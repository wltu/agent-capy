pub mod agent;
pub mod catalog;
pub mod config;
pub mod config_store;
pub mod context;
pub mod credentials;
pub mod media;
pub mod message;
pub mod policy;
pub mod project_prefs;
pub mod prompts;
pub mod provider;
pub mod sandbox;
pub mod session;
pub mod sse;
pub mod text;
pub mod tool;

#[cfg(test)]
pub(crate) mod testutil;

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use uuid::Uuid;

/// Atomically writes `bytes` to `path` via a unique sibling temp file + `sync_all` + `rename`.
/// When `mode_0600` is true, creates the temp file with `0o600` on Unix before writing bytes;
/// otherwise preserves existing file permissions (unaffected by `umask`) or lets new files
/// inherit the process `umask`.
pub fn write_file_atomic(path: &Path, bytes: &[u8], mode_0600: bool) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
    let tmp_path = parent.join(format!(".{stem}.{}.tmp", Uuid::now_v7()));

    #[cfg(unix)]
    let target_mode: Option<u32> = if mode_0600 {
        Some(0o600)
    } else {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .ok()
            .map(|m| m.permissions().mode() & 0o777)
    };

    let write_res = (|| -> io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        if let Some(mode) = target_mode {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(mode);
        }
        let mut file = opts.open(&tmp_path)?;
        #[cfg(unix)]
        if let Some(mode) = target_mode {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(mode))?;
        }
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}
