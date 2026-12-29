pub mod matcher;
pub mod parser;

pub use matcher::{DateTime, next_occurrence};
pub use parser::{CronExpr, parse_cron};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_every_minute() {
        let expr = parse_cron("* * * * *").unwrap();
        let dt = DateTime::new(2025, 1, 1, 0, 0);
        assert_eq!(next_occurrence(&expr, dt), Some(DateTime::new(2025, 1, 1, 0, 1)));
    }
}
