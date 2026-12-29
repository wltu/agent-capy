use crate::tokens::Token;

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(f64),
    Bool(bool),
    Var(String),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Bin { op: BinOp, left: Box<Expr>, right: Box<Expr> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add, Sub, Mul, Div, Pow,
    Eq, Ne, Lt, Le, Gt, Ge,
    And, Or,
}

pub fn parse(tokens: &[Token]) -> Result<Expr, String> {
    let mut p = Parser { tokens, pos: 0 };
    let expr = p.parse_add()?;
    if p.pos != p.tokens.len() {
        return Err(format!("unexpected trailing token {:?}", p.tokens[p.pos]));
    }
    Ok(expr)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_mul()?;
        while let Some(op) = match self.peek() {
            Some(Token::Plus) => Some(BinOp::Add),
            Some(Token::Minus) => Some(BinOp::Sub),
            _ => None,
        } {
            self.pos += 1;
            let right = self.parse_mul()?;
            left = Expr::Bin { op, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_pow()?;
        while let Some(op) = match self.peek() {
            Some(Token::Star) => Some(BinOp::Mul),
            Some(Token::Slash) => Some(BinOp::Div),
            _ => None,
        } {
            self.pos += 1;
            let right = self.parse_pow()?;
            left = Expr::Bin { op, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_pow(&mut self) -> Result<Expr, String> {
        // BUG: left-associative and wrong unary precedence
        let mut left = self.parse_primary()?;
        while matches!(self.peek(), Some(Token::Caret)) {
            self.pos += 1;
            let right = self.parse_primary()?;
            left = Expr::Bin { op: BinOp::Pow, left: Box::new(left), right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.peek().cloned() {
            Some(Token::Num(n)) => { self.pos += 1; Ok(Expr::Num(n)) }
            Some(Token::Bool(b)) => { self.pos += 1; Ok(Expr::Bool(b)) }
            Some(Token::Ident(s)) => { self.pos += 1; Ok(Expr::Var(s)) }
            Some(Token::Minus) => { self.pos += 1; Ok(Expr::Neg(Box::new(self.parse_primary()?))) }
            Some(Token::LParen) => {
                self.pos += 1;
                let e = self.parse_add()?;
                if !matches!(self.peek(), Some(Token::RParen)) {
                    return Err("expected ')'".into());
                }
                self.pos += 1;
                Ok(e)
            }
            other => Err(format!("unexpected token {other:?}")),
        }
    }
}
