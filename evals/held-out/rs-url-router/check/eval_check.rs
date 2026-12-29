use std::collections::BTreeMap;
use url_router::{RouteOutcome, Router};

#[test]
fn static_beats_param_beats_wildcard_regardless_of_registration_order() {
    let mut r = Router::new();
    r.add("GET", "/files/*rest", "wild");
    r.add("GET", "/files/:id", "param");
    r.add("GET", "/files/latest", "static");

    assert_eq!(
        r.resolve("GET", "/files/latest/"),
        RouteOutcome::Matched {
            handler: "static".into(),
            params: BTreeMap::new(),
        }
    );
    assert_eq!(
        r.resolve("GET", "/files/hello%20world"),
        RouteOutcome::Matched {
            handler: "param".into(),
            params: BTreeMap::from([("id".into(), "hello world".into())]),
        }
    );
    assert_eq!(
        r.resolve("GET", "/files/a/b/c.txt"),
        RouteOutcome::Matched {
            handler: "wild".into(),
            params: BTreeMap::from([("rest".into(), "a/b/c.txt".into())]),
        }
    );
}

#[test]
fn reports_405_method_not_allowed_with_sorted_methods() {
    let mut r = Router::new();
    r.add("POST", "/items/:id", "create");
    r.add("GET", "/items/:id", "get");
    r.add("DELETE", "/items/:id", "del");

    assert_eq!(
        r.resolve("PATCH", "/items/42"),
        RouteOutcome::MethodNotAllowed {
            allowed: vec!["DELETE".into(), "GET".into(), "POST".into()],
        }
    );
    assert_eq!(r.resolve("GET", "/missing"), RouteOutcome::NotFound);
}
