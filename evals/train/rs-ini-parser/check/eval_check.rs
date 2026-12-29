use ini_parser::parse_ini;

#[test]
fn preserves_hashes_semicolons_spaces_and_escapes_in_quotes() {
    let src = r##"
[app]
color = "#ff00aa;bold" # trailing comment
greeting = "  hello \"world\"\nline2\\end  " ; semi comment
plain = value with spaces   # inline comment
"##;
    let doc = parse_ini(src).unwrap();
    assert_eq!(doc.get("app", "color"), Some("#ff00aa;bold"));
    assert_eq!(
        doc.get("app", "greeting"),
        Some("  hello \"world\"\nline2\\end  ")
    );
    assert_eq!(doc.get("app", "plain"), Some("value with spaces"));
}

#[test]
fn merges_repeated_sections_without_wiping_keys() {
    let src = "[s]\na = 1\nb = 2\n[other]\nx = 9\n[s]\nb = 20\nc = 3\n";
    let doc = parse_ini(src).unwrap();
    assert_eq!(doc.get("s", "a"), Some("1"));
    assert_eq!(doc.get("s", "b"), Some("20"));
    assert_eq!(doc.get("s", "c"), Some("3"));
    assert_eq!(doc.get("other", "x"), Some("9"));
}

#[test]
fn rejects_unterminated_quotes_trailing_junk_and_empty_keys() {
    assert!(parse_ini("[s]\nk = \"unterminated\n").is_err());
    assert!(parse_ini("[s]\nk = \"ok\" junk\n").is_err());
    assert!(parse_ini("[s]\n = value\n").is_err());
    assert!(parse_ini("[s]\nnot_a_kv_line\n").is_err());
}
