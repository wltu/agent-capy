use ledger_reconcile::{Entry, Journal, Posting, allocate, is_balanced, trial_balance};
use std::collections::BTreeMap;

#[test]
fn allocate_preserves_exact_pennies_positive_and_negative() {
    assert_eq!(allocate(100, &[1, 1, 1]).unwrap(), vec![34, 33, 33]);
    assert_eq!(allocate(-100, &[1, 1, 1]).unwrap(), vec![-34, -33, -33]);
    assert_eq!(allocate(10, &[1, 2, 3]).unwrap(), vec![2, 3, 5]);
    assert_eq!(allocate(5, &[0, 1, 1]).unwrap(), vec![0, 3, 2]);
    assert!(allocate(100, &[]).is_err());
    assert!(allocate(100, &[0, 0]).is_err());
}

#[test]
fn journal_rejects_empty_and_mixed_currency_entries() {
    let mut j = Journal::new();
    assert!(j.post(Entry { memo: "empty".into(), postings: vec![] }).is_err());
    assert!(
        j.post(Entry {
            memo: "mixed".into(),
            postings: vec![
                Posting { account: "cash".into(), currency: "USD".into(), cents: 100 },
                Posting { account: "cash".into(), currency: "EUR".into(), cents: -100 },
            ],
        })
        .is_err()
    );
    assert!(j.entries.is_empty());
}

#[test]
fn trial_balance_omits_zero_and_is_balanced_checks_per_currency() {
    let mut j = Journal::new();
    j.post(Entry {
        memo: "open".into(),
        postings: vec![
            Posting { account: "cash".into(), currency: "USD".into(), cents: 100 },
            Posting { account: "rev".into(), currency: "USD".into(), cents: -100 },
        ],
    }).unwrap();
    j.post(Entry {
        memo: "close".into(),
        postings: vec![
            Posting { account: "cash".into(), currency: "USD".into(), cents: -100 },
            Posting { account: "rev".into(), currency: "USD".into(), cents: 100 },
        ],
    }).unwrap();
    assert!(trial_balance(&j).is_empty());

    // Unbalanced per currency even though cross-currency sum is 0!
    let bad = BTreeMap::from([
        (("a".into(), "USD".into()), 100),
        (("b".into(), "EUR".into()), -100),
    ]);
    assert!(!is_balanced(&bad));
}
