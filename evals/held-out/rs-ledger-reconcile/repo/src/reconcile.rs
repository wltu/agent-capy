use crate::journal::Journal;
use std::collections::BTreeMap;

pub fn trial_balance(journal: &Journal) -> BTreeMap<(String, String), i64> {
    let mut map = BTreeMap::new();
    for entry in &journal.entries {
        for p in &entry.postings {
            *map.entry((p.account.clone(), p.currency.clone())).or_insert(0) += p.cents;
        }
    }
    map
}

pub fn is_balanced(balances: &BTreeMap<(String, String), i64>) -> bool {
    let total: i64 = balances.values().sum();
    total == 0
}
