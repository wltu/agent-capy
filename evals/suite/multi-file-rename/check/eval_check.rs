use appcfg::{AppSettings, default_config, load_from_pairs};
use std::fs;
use std::path::Path;

#[test]
fn eval_renamed_type_and_zero_old_references() {
    let cfg: AppSettings = default_config();
    assert_eq!(cfg.addr(), "127.0.0.1:8080");

    let custom: AppSettings = load_from_pairs(&[("host", "localhost"), ("port", "3000")]);
    assert_eq!(custom.addr(), "localhost:3000");

    for file in ["src/lib.rs", "src/loader.rs", "src/defaults.rs"] {
        let text = fs::read_to_string(Path::new(file)).unwrap();
        assert!(
            !text.contains("OldConfig"),
            "found leftover OldConfig in {file}"
        );
    }
}
