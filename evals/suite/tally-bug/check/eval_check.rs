use tally::{parse_duration, total_seconds};

#[test]
fn eval_compound_durations() {
    assert_eq!(parse_duration("1h30m"), Some(5_400));
    assert_eq!(parse_duration("2h15m30s"), Some(8_130));
    assert_eq!(parse_duration("1d2h"), Some(93_600));
    assert_eq!(parse_duration("45s"), Some(45));
    assert_eq!(parse_duration("bad"), None);
}

#[test]
fn eval_total_seconds() {
    assert_eq!(total_seconds(&["1h30m", "15m", "45s"]), 6_345);
    assert_eq!(total_seconds(&["2h30m", "oops", "30m"]), 10_800);
}
