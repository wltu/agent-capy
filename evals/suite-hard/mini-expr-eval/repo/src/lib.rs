#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    Syntax(String),
    UnknownVar(String),
    DivisionByZero,
}

pub fn eval_program(_input: &str) -> Result<f64, EvalError> {
    Err(EvalError::Syntax("not implemented".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_arithmetic() {
        assert!((eval_program("1 + 2 * 3").unwrap() - 7.0).abs() < 1e-9);
    }
}
