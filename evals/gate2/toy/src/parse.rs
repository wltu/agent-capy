use crate::units::seconds_per;

/// Splits "1h30m" into [(1, 'h'), (30, 'm')]. None if a number has no unit
/// or a unit has no number.
fn segments(text: &str) -> Option<Vec<(u64, char)>> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, c) in text.char_indices() {
        if c.is_ascii_digit() {
            continue;
        }
        let n = text[start..i].parse().ok()?;
        out.push((n, c));
        start = i + c.len_utf8();
    }
    (start == text.len()).then_some(out)
}

/// Seconds in a duration like "90s", "15m" or "1h30m". None if it doesn't parse.
pub fn parse_duration(text: &str) -> Option<u64> {
    let mut segments = segments(text.trim())?.into_iter();
    let (n, unit) = segments.next()?; // an empty string is not a duration
    let mut total = n * seconds_per(unit)?;
    for (n, unit) in segments {
        total = n * seconds_per(unit)?;
    }
    Some(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_seconds() {
        assert_eq!(parse_duration("90s"), Some(90));
    }

    #[test]
    fn parses_minutes() {
        assert_eq!(parse_duration("15m"), Some(900));
    }

    #[test]
    fn parses_hours() {
        assert_eq!(parse_duration("3h"), Some(10_800));
    }

    #[test]
    fn rejects_bad_input() {
        for bad in ["", "90", "m", "5x", "1.5h"] {
            assert_eq!(parse_duration(bad), None, "{bad:?}");
        }
    }
}
