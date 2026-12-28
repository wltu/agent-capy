use std::fs;
use std::process::{Command, Stdio};
use tempfile::TempDir;

#[test]
fn headless_without_config_exits_2_without_hanging_on_wizard() {
    let dir = TempDir::new().unwrap();
    let cfg_home = dir.path().join("cfg");
    let data_home = dir.path().join("data");
    fs::create_dir_all(&cfg_home).unwrap();
    fs::create_dir_all(&data_home).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_capy"))
        .arg("-p")
        .arg("hello")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .stdin(Stdio::null())
        .output()
        .unwrap();

    assert_eq!(out.status.code(), Some(2));
    assert!(
        !cfg_home.join("capy").join("config.toml").exists(),
        "headless failure must never create config.toml"
    );
}

#[test]
fn cli_provider_and_model_override_bypass_wizard_without_writing_config() {
    let dir = TempDir::new().unwrap();
    let cfg_home = dir.path().join("cfg");
    let data_home = dir.path().join("data");
    fs::create_dir_all(&cfg_home).unwrap();
    fs::create_dir_all(&data_home).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args([
            "-p",
            "--provider",
            "ollama",
            "--model",
            "qwen3.8-27b",
            "--dry-run",
            "hello",
        ])
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .stdin(Stdio::null())
        .output()
        .unwrap();

    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("qwen3.8-27b"), "{stdout}");
    assert!(
        !cfg_home.join("capy").join("config.toml").exists(),
        "CLI override must not create config.toml"
    );
}

#[test]
fn cli_flags_override_saved_config_and_credentials_file_works() {
    let dir = TempDir::new().unwrap();
    let cfg_home = dir.path().join("cfg");
    let data_home = dir.path().join("data");
    let capy_cfg_dir = cfg_home.join("capy");
    fs::create_dir_all(&capy_cfg_dir).unwrap();
    fs::create_dir_all(&data_home).unwrap();

    fs::write(
        capy_cfg_dir.join("config.toml"),
        "provider = \"ollama\"\n[providers.ollama]\nmodel = \"saved-model\"\n",
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args(["-p", "--model", "override-model", "--dry-run", "ping"])
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .stdin(Stdio::null())
        .output()
        .unwrap();

    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("override-model"), "{stdout}");
    assert!(!stdout.contains("saved-model"), "{stdout}");

    // Verify saved API keys in `credentials.toml` resolve when the env var is absent.
    #[cfg(feature = "openai")]
    {
        fs::write(
            capy_cfg_dir.join("credentials.toml"),
            "openai = \"sk-from-credentials-file\"\n",
        )
        .unwrap();
        let cred_out = Command::new(env!("CARGO_BIN_EXE_capy"))
            .args([
                "-p",
                "--provider",
                "openai",
                "--model",
                "gpt-4o",
                "--dry-run",
                "ping",
            ])
            .current_dir(dir.path())
            .env("XDG_CONFIG_HOME", &cfg_home)
            .env("XDG_DATA_HOME", &data_home)
            .env_remove("OPENAI_API_KEY")
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_eq!(
            cred_out.status.code(),
            Some(0),
            "stderr: {}",
            String::from_utf8_lossy(&cred_out.stderr)
        );
        let cred_stdout = String::from_utf8_lossy(&cred_out.stdout);
        assert!(cred_stdout.contains("gpt-4o"), "{cred_stdout}");
    }
}

#[test]
fn headless_slash_commands_dispatch_workflows_while_paths_stay_normal_prompts() {
    let dir = TempDir::new().unwrap();
    let cfg_home = dir.path().join("cfg");
    let data_home = dir.path().join("data");
    fs::create_dir_all(&cfg_home).unwrap();
    fs::create_dir_all(&data_home).unwrap();

    let capy_dir = dir.path().join(".capy");
    fs::create_dir_all(&capy_dir).unwrap();
    fs::write(
        capy_dir.join("features.json"),
        r#"{
  "schema_version": 1,
  "project": "demo-app",
  "features": [
    {
      "id": "F001",
      "category": "core",
      "priority": 1,
      "description": "Add health endpoint",
      "verification_steps": ["GET /health returns 200"],
      "check": ["cargo", "test"],
      "passes": false
    },
    {
      "id": "F002",
      "category": "core",
      "priority": 2,
      "description": "Add metrics endpoint",
      "verification_steps": ["GET /metrics returns 200"],
      "check": ["cargo", "test"],
      "passes": false
    }
  ]
}"#,
    )
    .unwrap();

    // `capy -p "/features"` lists features cleanly without needing a provider call.
    let out = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args(["-p", "/features"])
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("demo-app"), "{stdout}");
    assert!(stdout.contains("0/2 features passing"), "{stdout}");
    assert!(stdout.contains("F001"), "{stdout}");
    assert!(stdout.contains("F002"), "{stdout}");

    // `capy -p "/src/main.rs"` is NOT a workflow command and passes through as a normal prompt.
    let out = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args(["-p", "--model", "qwen3", "--dry-run", "/src/main.rs"])
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("/src/main.rs"), "{stdout}");
}

#[test]
fn positional_prompt_without_print_flag_exits_2_with_hint() {
    let dir = TempDir::new().unwrap();
    let cfg_home = dir.path().join("cfg");
    let data_home = dir.path().join("data");
    fs::create_dir_all(&cfg_home).unwrap();
    fs::create_dir_all(&data_home).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args(["--model", "qwen3", "explain main.rs"])
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .stdin(Stdio::null())
        .output()
        .unwrap();

    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("-p"), "{stderr}");
}
