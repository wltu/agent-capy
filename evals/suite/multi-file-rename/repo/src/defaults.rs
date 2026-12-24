use crate::loader::OldConfig;

pub fn default_config() -> OldConfig {
    OldConfig {
        host: "127.0.0.1".into(),
        port: 8080,
    }
}
