pub trait Handler: Send + Sync {
    fn name(&self) -> &'static str;
    fn handle(&self, input: &str) -> String;
}
