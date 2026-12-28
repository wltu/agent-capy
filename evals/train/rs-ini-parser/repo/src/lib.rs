pub mod lexer;
pub mod parser;

pub use parser::{IniDoc, parse_ini};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_simple_section() {
        let doc = parse_ini("[db]
host = localhost
").unwrap();
        assert_eq!(doc.get("db", "host"), Some("localhost"));
    }
}
