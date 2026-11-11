/// Formats seconds as "1h30m15s", leaving out zero parts. Zero is "0s".
pub fn format_duration(secs: u64) -> String {
    let (h, m, s) = (secs / 3_600, secs % 3_600 / 60, secs % 60);
    let mut out = String::new();
    if h > 0 {
        out += &format!("{h}h");
    }
    if m > 0 {
        out += &format!("{m}m");
    }
    if s > 0 || out.is_empty() {
        out += &format!("{s}s");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_zero() {
        assert_eq!(format_duration(0), "0s");
    }

    #[test]
    fn formats_minutes_and_seconds() {
        assert_eq!(format_duration(125), "2m5s");
    }

    #[test]
    fn skips_zero_parts() {
        assert_eq!(format_duration(3_605), "1h5s");
    }
}
