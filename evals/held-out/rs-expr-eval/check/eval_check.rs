use expr_eval::{Env, Value, evaluate};

#[test]
fn power_right_associative_and_unary_precedence() {
    let env = Env::default();
    assert_eq!(evaluate("2 ^ 3 ^ 2", &env).unwrap(), Value::Num(512.0));
    assert_eq!(evaluate("-2 ^ 2", &env).unwrap(), Value::Num(-4.0));
    assert_eq!(evaluate("(-2) ^ 2", &env).unwrap(), Value::Num(4.0));
    assert_eq!(evaluate("2 ^ -1", &env).unwrap(), Value::Num(0.5));
}

#[test]
fn comparisons_logic_and_short_circuit_prevent_div_by_zero() {
    let mut env = Env::default();
    env.insert("x".into(), Value::Num(0.0));
    env.insert("y".into(), Value::Num(10.0));

    assert_eq!(
        evaluate("x != 0 && (y / x > 2)", &env).unwrap(),
        Value::Bool(false)
    );
    assert_eq!(
        evaluate("x == 0 || (y / x > 2)", &env).unwrap(),
        Value::Bool(true)
    );
    assert_eq!(evaluate("!(y <= 5) && y >= 10", &env).unwrap(), Value::Bool(true));
    assert!(evaluate("10 / 0", &env).is_err());
    assert!(evaluate("missing_var + 1", &env).is_err());
}
