use validator::{normalize_identifier, validate_slug, validate_username};

#[test]
fn eval_shared_helper_and_wrappers() {
    assert_eq!(
        normalize_identifier(" Foo.Bar_9 ", '.'),
        None,
        "unexpected separator should be rejected"
    );
    assert_eq!(normalize_identifier(" Foo.Bar ", '.'), Some("foo.bar".into()));
    assert_eq!(normalize_identifier(".foo", '.'), None);
    assert_eq!(normalize_identifier("foo..bar", '.'), None);
    assert_eq!(normalize_identifier("foo.", '.'), None);
    assert_eq!(normalize_identifier("   ", '.'), None);

    assert_eq!(validate_username("Alice_01"), Some("alice_01".into()));
    assert_eq!(validate_username("alice-01"), None);
    assert_eq!(validate_slug("My-Post"), Some("my-post".into()));
    assert_eq!(validate_slug("my_post"), None);
}
