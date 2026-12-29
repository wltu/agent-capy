#![cfg(feature = "codeintel")]

use serde_json::Value;
use std::fs;
use std::process::Command;
use tempfile::TempDir;

fn capy_bin() -> &'static str {
    env!("CARGO_BIN_EXE_capy")
}

fn run_dry_run(project_dir: &std::path::Path, mode: &str) -> Value {
    let cfg_dir = TempDir::new().unwrap();
    let cfg_path = cfg_dir.path().join("config.toml");
    fs::write(&cfg_path, "model = \"qwen3:8b\"\n").unwrap();

    let output = Command::new(capy_bin())
        .current_dir(project_dir)
        .args([
            "-p",
            "--dry-run",
            "--config",
            cfg_path.to_str().unwrap(),
            "--codeintel",
            mode,
            "inspect the codebase",
        ])
        .output()
        .expect("spawn capy --dry-run");

    assert!(
        output.status.success(),
        "capy --dry-run --codeintel {mode} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("dry-run output is valid JSON")
}

#[test]
fn cli_codeintel_ablation_modes_toggle_repo_map_and_structural_tools() {
    let repo = TempDir::new().unwrap();
    fs::create_dir_all(repo.path().join("src")).unwrap();
    fs::write(
        repo.path().join("src/core.rs"),
        "pub trait Engine { fn step(&self); }\npub struct Runner;\n",
    )
    .unwrap();
    fs::write(
        repo.path().join("src/main.rs"),
        "mod core;\nuse crate::core::{Engine, Runner};\nfn main() { let _ = Runner; }\n",
    )
    .unwrap();

    // --codeintel off: no <repo_map>, no structural tools.
    let off = run_dry_run(repo.path(), "off");
    let off_sys = off["messages"][0]["content"].as_str().unwrap();
    assert!(!off_sys.contains("<repo_map>"), "{off_sys}");
    let off_tools: Vec<&str> = off["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["function"]["name"].as_str())
        .collect();
    for name in ["outline", "find_definition", "find_references"] {
        assert!(!off_tools.contains(&name), "{off_tools:?}");
    }

    // --codeintel treesitter: <repo_map> + all three structural tools.
    let ts = run_dry_run(repo.path(), "treesitter");
    let ts_sys = ts["messages"][0]["content"].as_str().unwrap();
    assert!(ts_sys.contains("<repo_map>"), "{ts_sys}");
    assert!(ts_sys.contains("pub trait Engine"), "{ts_sys}");
    let ts_tools: Vec<&str> = ts["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["function"]["name"].as_str())
        .collect();
    for name in ["outline", "find_definition", "find_references"] {
        assert!(ts_tools.contains(&name), "missing {name}: {ts_tools:?}");
    }

    // --codeintel full: <repo_map> + all three structural tools, deterministic prompt identical to treesitter.
    let full = run_dry_run(repo.path(), "full");
    let full_sys = full["messages"][0]["content"].as_str().unwrap();
    assert_eq!(
        full_sys, ts_sys,
        "repo map must be deterministic across runs"
    );
}
