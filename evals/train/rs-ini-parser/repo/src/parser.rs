use crate::lexer::{parse_value, strip_comment};
use std::collections::BTreeMap;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct IniDoc {
    pub sections: BTreeMap<String, BTreeMap<String, String>>,
}

impl IniDoc {
    pub fn get(&self, section: &str, key: &str) -> Option<&str> {
        self.sections.get(section)?.get(key).map(String::as_str)
    }
}

pub fn parse_ini(input: &str) -> Result<IniDoc, String> {
    let mut doc = IniDoc::default();
    let mut current = String::new();

    for (idx, raw_line) in input.lines().enumerate() {
        let line = strip_comment(raw_line);
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            current = line[1..line.len() - 1].trim().to_string();
            doc.sections.insert(current.clone(), BTreeMap::new());
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            return Err(format!("line {}: missing '='", idx + 1));
        };
        let key = k.trim().to_string();
        let val = parse_value(v)?;
        doc.sections.entry(current.clone()).or_default().insert(key, val);
    }
    Ok(doc)
}
