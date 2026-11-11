//! tally: parse durations like "1h30m" and add them up.

mod format;
mod parse;
mod units;

pub use format::format_duration;
pub use parse::parse_duration;

/// Total seconds across all inputs. Inputs that don't parse are skipped.
pub fn total_seconds(inputs: &[&str]) -> u64 {
    inputs.iter().filter_map(|s| parse_duration(s)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn total_adds_up_a_list() {
        assert_eq!(total_seconds(&["1h30m", "15m", "45s"]), 6_345);
    }

    #[test]
    fn total_skips_bad_input() {
        assert_eq!(total_seconds(&["10m", "oops", "5s"]), 605);
    }
}
