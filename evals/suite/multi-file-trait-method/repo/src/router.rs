use crate::traits::Handler;

pub struct Router {
    handlers: Vec<Box<dyn Handler>>,
}

impl Router {
    pub fn new() -> Self {
        Self {
            handlers: Vec::new(),
        }
    }

    pub fn register(&mut self, handler: Box<dyn Handler>) {
        self.handlers.push(handler);
    }

    pub fn dispatch_order(&self) -> Vec<&'static str> {
        self.handlers.iter().map(|h| h.name()).collect()
    }
}

impl Default for Router {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handlers::{
        auth::AuthHandler, fallback::FallbackHandler, logging::LoggingHandler,
        metrics::MetricsHandler,
    };

    #[test]
    fn registers_all_handlers() {
        let mut router = Router::new();
        router.register(Box::new(FallbackHandler));
        router.register(Box::new(LoggingHandler));
        router.register(Box::new(MetricsHandler));
        router.register(Box::new(AuthHandler));
        assert_eq!(router.dispatch_order().len(), 4);
    }
}
