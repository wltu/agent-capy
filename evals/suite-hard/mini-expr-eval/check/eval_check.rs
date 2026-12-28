use mini_expr_eval::{EvalError, eval_program};

fn approx(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn exponentiation_is_right_associative_and_binds_tighter_than_unary_minus() {
    approx(eval_program("2^3^2").unwrap(), 512.0);
    approx(eval_program("-2^2").unwrap(), -4.0);
    approx(eval_program("(-2)^2").unwrap(), 4.0);
    approx(eval_program("2^-3").unwrap(), 0.125);
    approx(eval_program("--5 + +3").unwrap(), 8.0);
}

#[test]
fn let_bindings_and_shadowing_work_across_statements() {
    approx(
        eval_program("let x = 2 + 3; let y = x * 4; let x = y - 1; x + y").unwrap(),
        39.0,
    );
    approx(eval_program("let a = 3; a^2 + 1;").unwrap(), 10.0);
}

#[test]
fn errors_are_reported_precisely() {
    assert_eq!(eval_program("10 / (2 - 2)"), Err(EvalError::DivisionByZero));
    assert!(matches!(
        eval_program("foo + 1"),
        Err(EvalError::UnknownVar(ref name)) if name == "foo"
    ));
    assert!(matches!(eval_program(""), Err(EvalError::Syntax(_))));
    assert!(matches!(eval_program("(1 + 2"), Err(EvalError::Syntax(_))));
    assert!(matches!(eval_program("1 + 2 )"), Err(EvalError::Syntax(_))));
    assert!(matches!(eval_program("1 2"), Err(EvalError::Syntax(_))));
}
