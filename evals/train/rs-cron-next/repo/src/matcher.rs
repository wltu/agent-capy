use crate::parser::CronExpr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct DateTime {
    pub year: i32,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
}

impl DateTime {
    pub fn new(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> Self {
        Self {
            year,
            month,
            day,
            hour,
            minute,
        }
    }
}

pub fn is_leap_year(year: i32) -> bool {
    year % 4 == 0
}

pub fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

/// Sakamoto's algorithm: 0 = Sunday .. 6 = Saturday
pub fn day_of_week(year: i32, month: u32, day: u32) -> u32 {
    const T: [i32; 12] = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
    let y = if month < 3 { year - 1 } else { year };
    ((y + y / 4 - y / 100 + y / 400 + T[(month - 1) as usize] + day as i32) % 7) as u32
}

pub fn next_occurrence(expr: &CronExpr, after: DateTime) -> Option<DateTime> {
    let mut cur = add_one_minute(after);
    for _ in 0..(4 * 366 * 24 * 60) {
        if matches_expr(expr, cur) {
            return Some(cur);
        }
        cur = add_one_minute(cur);
    }
    None
}

fn matches_expr(expr: &CronExpr, dt: DateTime) -> bool {
    if !expr.minute.values.contains(&dt.minute)
        || !expr.hour.values.contains(&dt.hour)
        || !expr.month.values.contains(&dt.month)
    {
        return false;
    }
    let dow = day_of_week(dt.year, dt.month, dt.day);
    expr.day.values.contains(&dt.day) && expr.dow.values.contains(&dow)
}

fn add_one_minute(mut dt: DateTime) -> DateTime {
    dt.minute += 1;
    if dt.minute >= 60 {
        dt.minute = 0;
        dt.hour += 1;
        if dt.hour >= 24 {
            dt.hour = 0;
            dt.day += 1;
            if dt.day > days_in_month(dt.year, dt.month) {
                dt.day = 1;
                dt.month += 1;
                if dt.month > 12 {
                    dt.month = 1;
                    dt.year += 1;
                }
            }
        }
    }
    dt
}
