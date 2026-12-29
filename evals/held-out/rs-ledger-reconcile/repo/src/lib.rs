pub mod journal;
pub mod money;
pub mod reconcile;

pub use journal::{Entry, Journal, Posting};
pub use money::allocate;
pub use reconcile::{is_balanced, trial_balance};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posts_balanced_entry() {
        let mut j = Journal::new();
        j.post(Entry {
            memo: "seed".into(),
            postings: vec![
                Posting { account: "cash".into(), currency: "USD".into(), cents: 500 },
                Posting { account: "equity".into(), currency: "USD".into(), cents: -500 },
            ],
        })
        .unwrap();
        let bal = trial_balance(&j);
        assert_eq!(bal.get(&("cash".into(), "USD".into())), Some(&500));
    }
}
