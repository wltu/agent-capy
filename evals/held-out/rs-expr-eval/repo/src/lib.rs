pub mod eval;
pub mod parser;
pub mod tokens;

pub use eval::{Env, Value, evaluate};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_basic_arithmetic() {
        let env = Env::default();
        assert_eq!(evaluate("2 + 3 * 4", &env).unwrap(), Value::Num(14.0));
    }
}
