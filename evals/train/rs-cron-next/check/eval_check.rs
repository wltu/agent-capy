use cron_next::{DateTime, next_occurrence, parse_cron};

#[test]
fn parses_steps_ranges_lists_and_sunday_7() {
    let expr = parse_cron("*/15 9-17/2 1,15 * 7").unwrap();
    assert!(expr.minute.values.contains(&0));
    assert!(expr.minute.values.contains(&45));
    assert_eq!(expr.minute.values.len(), 4);
    assert_eq!(expr.hour.values.iter().copied().collect::<Vec<_>>(), vec![9, 11, 13, 15, 17]);
    assert!(expr.dow.values.contains(&0));

    // Reject invalid forms
    assert!(parse_cron("*/0 * * * *").is_err());
    assert!(parse_cron("10-5 * * * *").is_err());
    assert!(parse_cron("60 * * * *").is_err());
    assert!(parse_cron("* * 0 * *").is_err());
}

#[test]
fn dom_and_dow_use_or_when_both_restricted() {
    // 15th of month OR Monday (dow=1). 2025-01-13 is Monday; 2025-01-15 is Wednesday.
    let expr = parse_cron("0 9 15 * 1").unwrap();
    let first = next_occurrence(&expr, DateTime::new(2025, 1, 12, 10, 0)).unwrap();
    assert_eq!(first, DateTime::new(2025, 1, 13, 9, 0));
    let second = next_occurrence(&expr, first).unwrap();
    assert_eq!(second, DateTime::new(2025, 1, 15, 9, 0));
}

#[test]
fn handles_century_non_leap_year_feb_29() {
    // 2100 is NOT a leap year; next Feb 29 after 2096-03-01 is 2104-02-29
    let expr = parse_cron("0 0 29 2 *").unwrap();
    let got = next_occurrence(&expr, DateTime::new(2096, 3, 1, 0, 0)).unwrap();
    assert_eq!(got, DateTime::new(2104, 2, 29, 0, 0));
}
