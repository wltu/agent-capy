use crate::traits::Handler;

pub struct MetricsHandler;

impl Handler for MetricsHandler {
    fn name(&self) -> &'static str {
        "metrics"
    }

    fn handle(&self, input: &str) -> String {
        format!("metrics:{input}")
    }
}
