/// Applies a percentage discount (e.g. `20` means 20% off) to `subtotal_cents`.
pub fn apply_discount(subtotal_cents: u64, discount_pct: u64) -> u64 {
    let clamped = discount_pct.min(100);
    subtotal_cents + (subtotal_cents * clamped) / 100
}
