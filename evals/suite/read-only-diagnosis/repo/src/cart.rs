use crate::pricing::apply_discount;

pub struct CartItem {
    pub price_cents: u64,
    pub qty: u64,
}

/// Computes the total cart price in cents after applying a percentage discount (0..=100).
pub fn checkout_total(items: &[CartItem], discount_pct: u64) -> u64 {
    let subtotal: u64 = items.iter().map(|i| i.price_cents * i.qty).sum();
    apply_discount(subtotal, discount_pct)
}
