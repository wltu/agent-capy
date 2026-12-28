#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Posting {
    pub account: String,
    pub currency: String,
    pub cents: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub memo: String,
    pub postings: Vec<Posting>,
}

#[derive(Debug, Default, Clone)]
pub struct Journal {
    pub entries: Vec<Entry>,
}

impl Journal {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn post(&mut self, entry: Entry) -> Result<(), String> {
        let net: i64 = entry.postings.iter().map(|p| p.cents).sum();
        if net != 0 {
            return Err("unbalanced entry".into());
        }
        self.entries.push(entry);
        Ok(())
    }
}
