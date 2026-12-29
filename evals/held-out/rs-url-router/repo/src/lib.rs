pub mod pattern;
pub mod router;

pub use router::{RouteOutcome, Router};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_static_route() {
        let mut r = Router::new();
        r.add("GET", "/health", "health");
        assert_eq!(
            r.resolve("GET", "/health"),
            RouteOutcome::Matched {
                handler: "health".into(),
                params: Default::default(),
            }
        );
    }
}
