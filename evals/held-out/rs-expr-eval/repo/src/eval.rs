use crate::parser::{BinOp, Expr, parse};
use crate::tokens::tokenize;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Num(f64),
    Bool(bool),
}

pub type Env = HashMap<String, Value>;

pub fn evaluate(input: &str, env: &Env) -> Result<Value, String> {
    let tokens = tokenize(input)?;
    let expr = parse(&tokens)?;
    eval_expr(&expr, env)
}

fn eval_expr(expr: &Expr, env: &Env) -> Result<Value, String> {
    match expr {
        Expr::Num(n) => Ok(Value::Num(*n)),
        Expr::Bool(b) => Ok(Value::Bool(*b)),
        Expr::Var(name) => env.get(name).cloned().ok_or_else(|| format!("unknown var `{name}`")),
        Expr::Neg(inner) => match eval_expr(inner, env)? {
            Value::Num(n) => Ok(Value::Num(-n)),
            _ => Err("unary '-' requires number".into()),
        },
        Expr::Not(inner) => match eval_expr(inner, env)? {
            Value::Bool(b) => Ok(Value::Bool(!b)),
            _ => Err("unary '!' requires bool".into()),
        },
        Expr::Bin { op, left, right } => {
            let l = eval_expr(left, env)?;
            let r = eval_expr(right, env)?;
            match (op, l, r) {
                (BinOp::Add, Value::Num(a), Value::Num(b)) => Ok(Value::Num(a + b)),
                (BinOp::Sub, Value::Num(a), Value::Num(b)) => Ok(Value::Num(a - b)),
                (BinOp::Mul, Value::Num(a), Value::Num(b)) => Ok(Value::Num(a * b)),
                (BinOp::Div, Value::Num(a), Value::Num(b)) => Ok(Value::Num(a / b)),
                (BinOp::Pow, Value::Num(a), Value::Num(b)) => Ok(Value::Num(a.powf(b))),
                _ => Err("unsupported operation".into()),
            }
        }
    }
}
