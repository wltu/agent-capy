#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    Num(f64),
    Bool(bool),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Bang,
    AndAnd,
    OrOr,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    LParen,
    RParen,
}

pub fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_digit() || ch == '.' {
            let start = i;
            while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            let num: f64 = input[start..i]
                .parse()
                .map_err(|_| format!("bad number `{}`", &input[start..i]))?;
            out.push(Token::Num(num));
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            while i < bytes.len() && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            match &input[start..i] {
                "true" => out.push(Token::Bool(true)),
                "false" => out.push(Token::Bool(false)),
                ident => out.push(Token::Ident(ident.to_string())),
            }
            continue;
        }
        let two = input.get(i..i + 2);
        match two {
            Some("&&") => { out.push(Token::AndAnd); i += 2; continue; }
            Some("||") => { out.push(Token::OrOr); i += 2; continue; }
            Some("==") => { out.push(Token::EqEq); i += 2; continue; }
            Some("!=") => { out.push(Token::BangEq); i += 2; continue; }
            Some("<=") => { out.push(Token::LtEq); i += 2; continue; }
            Some(">=") => { out.push(Token::GtEq); i += 2; continue; }
            _ => {}
        }
        match ch {
            '+' => out.push(Token::Plus),
            '-' => out.push(Token::Minus),
            '*' => out.push(Token::Star),
            '/' => out.push(Token::Slash),
            '^' => out.push(Token::Caret),
            '!' => out.push(Token::Bang),
            '<' => out.push(Token::Lt),
            '>' => out.push(Token::Gt),
            '(' => out.push(Token::LParen),
            ')' => out.push(Token::RParen),
            _ => return Err(format!("unexpected char `{ch}`")),
        }
        i += 1;
    }
    Ok(out)
}
