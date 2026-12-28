use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Field {
    pub values: BTreeSet<u32>,
    pub wildcard: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronExpr {
    pub minute: Field,
    pub hour: Field,
    pub day: Field,
    pub month: Field,
    pub dow: Field,
}

pub fn parse_cron(raw: &str) -> Result<CronExpr, String> {
    let parts: Vec<&str> = raw.split_whitespace().collect();
    if parts.len() != 5 {
        return Err(format!("expected 5 fields, got {}", parts.len()));
    }
    Ok(CronExpr {
        minute: parse_field(parts[0], 0, 59, false)?,
        hour: parse_field(parts[1], 0, 23, false)?,
        day: parse_field(parts[2], 1, 31, false)?,
        month: parse_field(parts[3], 1, 12, false)?,
        dow: parse_field(parts[4], 0, 6, true)?,
    })
}

fn parse_field(raw: &str, min: u32, max: u32, _allow_sunday_7: bool) -> Result<Field, String> {
    let wildcard = raw == "*";
    let mut values = BTreeSet::new();
    for item in raw.split(',') {
        if item == "*" {
            for v in min..=max {
                values.insert(v);
            }
        } else if let Some((a, b)) = item.split_once('-') {
            let start: u32 = a.parse().map_err(|_| format!("bad number `{a}`"))?;
            let end: u32 = b.parse().map_err(|_| format!("bad number `{b}`"))?;
            for v in start..=end {
                values.insert(v);
            }
        } else {
            let v: u32 = item.parse().map_err(|_| format!("bad number `{item}`"))?;
            if v < min || v > max {
                return Err(format!("value {v} out of range {min}..={max}"));
            }
            values.insert(v);
        }
    }
    Ok(Field { values, wildcard })
}
