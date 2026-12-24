pub mod defaults;
pub mod loader;

pub use defaults::default_config;
pub use loader::{OldConfig, load_from_pairs};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_defaults_and_overrides() {
        let base = default_config();
        assert_eq!(base.host, "127.0.0.1");
        assert_eq!(base.port, 8080);

        let loaded = load_from_pairs(&[("host", "0.0.0.0"), ("port", "9000")]);
        assert_eq!(loaded.host, "0.0.0.0");
        assert_eq!(loaded.port, 9000);
    }
}
