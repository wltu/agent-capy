use ring_log::{RingLog, read_since};

#[test]
fn reports_dropped_on_wraparound_and_paginates_accurately() {
    let mut log = RingLog::new(3);
    for i in 0..7 {
        log.push(format!("ev-{i}"));
    }
    // Retained: 4, 5, 6; earliest=4, next=7
    assert_eq!(log.earliest_seq(), 4);
    assert_eq!(log.next_seq(), 7);

    let p1 = read_since(&log, 1, 2);
    assert_eq!(p1.dropped, 3); // 1, 2, 3 dropped
    assert_eq!(p1.events.len(), 2);
    assert_eq!(p1.events[0].seq, 4);
    assert_eq!(p1.events[1].seq, 5);
    assert_eq!(p1.next_cursor, 6);

    let p2 = read_since(&log, p1.next_cursor, 10);
    assert_eq!(p2.dropped, 0);
    assert_eq!(p2.events.len(), 1);
    assert_eq!(p2.events[0].seq, 6);
    assert_eq!(p2.next_cursor, 7);

    // Caught up or ahead cursor
    let p3 = read_since(&log, 99, 5);
    assert!(p3.events.is_empty());
    assert_eq!(p3.dropped, 0);
    assert_eq!(p3.next_cursor, 7);
}

#[test]
fn zero_capacity_and_zero_limit_behave_safely() {
    let mut zero = RingLog::new(0);
    assert_eq!(zero.push("x"), 0);
    assert_eq!(zero.push("y"), 1);
    assert_eq!(zero.earliest_seq(), 2);
    let p = read_since(&zero, 0, 5);
    assert!(p.events.is_empty());
    assert_eq!(p.dropped, 2);
    assert_eq!(p.next_cursor, 2);

    let mut log = RingLog::new(3);
    log.push("a");
    log.push("b");
    let p0 = read_since(&log, 0, 0);
    assert!(p0.events.is_empty());
    assert_eq!(p0.next_cursor, 0);
}
