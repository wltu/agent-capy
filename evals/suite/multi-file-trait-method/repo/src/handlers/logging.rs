use crate::traits::Handler;

pub struct LoggingHandler;

impl Handler for LoggingHandler {
    fn name(&self) -> &'static str {
        "logging"
    }

    fn handle(&self, input: &str) -> String {
        format!("logging:{input}")
    }
}
