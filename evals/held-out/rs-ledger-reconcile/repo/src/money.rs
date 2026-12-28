pub fn allocate(total_cents: i64, weights: &[u64]) -> Result<Vec<i64>, String> {
    let sum: u64 = weights.iter().sum();
    if weights.is_empty() || sum == 0 {
        return Err("weights must be non-empty with positive sum".into());
    }
    // BUG: loses remainder pennies due to integer truncation
    Ok(weights
        .iter()
        .map(|&w| (total_cents * (w as i64)) / (sum as i64))
        .collect())
}
