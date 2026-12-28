#[cfg(unix)]
#[tokio::test]
async fn headless_attach_zed_sends_selection_over_unix_socket() {
    use serde_json::Value;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::process::Stdio;
    use tempfile::TempDir;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixListener;
    use tokio::process::Command;

    let work = TempDir::new().unwrap();
    let xdg_data = TempDir::new().unwrap();
    let ide_dir = xdg_data.path().join("capy").join("ide");
    fs::create_dir_all(&ide_dir).unwrap();
    fs::set_permissions(&ide_dir, fs::Permissions::from_mode(0o700)).unwrap();

    let canonical_work = work.path().canonicalize().unwrap();
    let src_file = canonical_work.join("src").join("demo.rs");
    fs::create_dir_all(src_file.parent().unwrap()).unwrap();
    fs::write(&src_file, "fn one() {}\nfn two() {\n    let x = 42;\n}\n").unwrap();

    let pid = std::process::id();
    let sock_path = ide_dir.join(format!("capy-{pid}.sock"));
    let rec_path = ide_dir.join(format!("capy-{pid}.json"));
    let listener = UnixListener::bind(&sock_path).unwrap();
    fs::write(
        &rec_path,
        serde_json::json!({
            "pid": pid,
            "cwd": canonical_work.display().to_string(),
            "socket": sock_path.display().to_string(),
            "started_at": "2026-12-27T02:00:00Z"
        })
        .to_string(),
    )
    .unwrap();

    let server_task = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let (read_half, mut write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        let msg: Value = serde_json::from_str(line.trim()).unwrap();
        write_half
            .write_all(b"{\"ok\":true,\"message\":\"attached @src/demo.rs:L2-L4\"}\n")
            .await
            .unwrap();
        msg
    });

    let out = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args(["-p", "/attach-zed"])
        .current_dir(&canonical_work)
        .env("XDG_DATA_HOME", xdg_data.path())
        .env("ZED_FILE", src_file.to_str().unwrap())
        .env("ZED_ROW", "4")
        .env("ZED_SELECTED_TEXT", "fn two() {\n    let x = 42;\n}")
        .stdin(Stdio::null())
        .output()
        .await
        .unwrap();

    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("@src/demo.rs:L2-L4"), "{stdout}");

    let received = server_task.await.unwrap();
    assert_eq!(received["type"], "pin_selection");
    assert_eq!(received["path"], src_file.to_str().unwrap());
    assert_eq!(received["start_line"], 4);
    assert_eq!(received["text"], "fn two() {\n    let x = 42;\n}");
}
