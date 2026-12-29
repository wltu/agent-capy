use crate::traits::Handler;

pub struct FallbackHandler;

impl Handler for FallbackHandler {
    fn name(&self) -> &'static str {
        "fallback"
    }

    fn handle(&self, input: &str) -> String {
        format!("fallback:{input}")
    }
}
