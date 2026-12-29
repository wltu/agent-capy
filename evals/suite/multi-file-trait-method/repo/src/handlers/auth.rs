use crate::traits::Handler;

pub struct AuthHandler;

impl Handler for AuthHandler {
    fn name(&self) -> &'static str {
        "auth"
    }

    fn handle(&self, input: &str) -> String {
        format!("auth:{input}")
    }
}
