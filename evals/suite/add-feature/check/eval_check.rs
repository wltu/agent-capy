use slugger::{slugify, slugify_with_limit};

#[test]
fn eval_slugify_with_limit_cases() {
    assert_eq!(slugify("Hello, World!"), "hello-world");
    assert_eq!(slugify_with_limit("Hello, World!", 0), "");
    assert_eq!(slugify_with_limit("Hello, World!", 20), "hello-world");
    assert_eq!(slugify_with_limit("Hello, World!", 11), "hello-world");
    assert_eq!(slugify_with_limit("Hello, World!", 6), "hello");
    assert_eq!(slugify_with_limit("Hello, World!", 5), "hello");
    assert_eq!(slugify_with_limit("Hello, World!", 8), "hello-wo");
    assert_eq!(slugify_with_limit("---", 5), "");
}
