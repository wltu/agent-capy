use router_demo::handlers::{
    auth::AuthHandler, fallback::FallbackHandler, logging::LoggingHandler, metrics::MetricsHandler,
};
use router_demo::{Handler, Router};

struct CustomHigh;

impl Handler for CustomHigh {
    fn name(&self) -> &'static str {
        "alpha"
    }

    fn priority(&self) -> u8 {
        10
    }

    fn handle(&self, input: &str) -> String {
        input.to_string()
    }
}

#[test]
fn handler_priorities_and_router_order_match_spec() {
    assert_eq!(AuthHandler.priority(), 10);
    assert_eq!(MetricsHandler.priority(), 5);
    assert_eq!(LoggingHandler.priority(), 1);
    assert_eq!(FallbackHandler.priority(), 0);

    let mut router = Router::new();
    router.register(Box::new(FallbackHandler));
    router.register(Box::new(LoggingHandler));
    router.register(Box::new(AuthHandler));
    router.register(Box::new(MetricsHandler));
    router.register(Box::new(CustomHigh));

    assert_eq!(
        router.dispatch_order(),
        vec!["alpha", "auth", "metrics", "logging", "fallback"]
    );
}

#[test]
fn priority_is_required_on_trait_and_explicitly_implemented_on_fallback() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let traits_src = std::fs::read_to_string(manifest_dir.join("src/traits.rs"))
        .expect("read src/traits.rs");
    assert!(
        traits_src.contains("fn priority(&self) -> u8;"),
        "Handler::priority must be a required method (no default body) in src/traits.rs"
    );

    let fallback_src = std::fs::read_to_string(manifest_dir.join("src/handlers/fallback.rs"))
        .expect("read src/handlers/fallback.rs");
    assert!(
        fallback_src.contains("fn priority"),
        "FallbackHandler must explicitly implement priority() in src/handlers/fallback.rs"
    );
}
