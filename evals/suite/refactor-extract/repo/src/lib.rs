//! validator: normalize and validate simple ASCII identifiers.

/// Validates a lowercase username allowing ASCII alphanumerics and `_` (not leading/trailing/repeated).
pub fn validate_username(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut prev_sep = false;
    for (i, ch) in trimmed.chars().enumerate() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if ch == '_' {
            if i == 0 || prev_sep {
                return None;
            }
            out.push('_');
            prev_sep = true;
        } else {
            return None;
        }
    }
    if out.ends_with('_') {
        return None;
    }
    Some(out)
}

/// Validates a lowercase slug allowing ASCII alphanumerics and `-` (not leading/trailing/repeated).
pub fn validate_slug(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut prev_sep = false;
    for (i, ch) in trimmed.chars().enumerate() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if ch == '-' {
            if i == 0 || prev_sep {
                return None;
            }
            out.push('-');
            prev_sep = true;
        } else {
            return None;
        }
    }
    if out.ends_with('-') {
        return None;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_usernames() {
        assert_eq!(validate_username(" Alice_01 "), Some("alice_01".into()));
        assert_eq!(validate_username("_alice"), None);
        assert_eq!(validate_username("alice__bob"), None);
        assert_eq!(validate_username("alice_"), None);
    }

    #[test]
    fn validates_slugs() {
        assert_eq!(validate_slug(" My-Post-2 "), Some("my-post-2".into()));
        assert_eq!(validate_slug("-post"), None);
        assert_eq!(validate_slug("my--post"), None);
        assert_eq!(validate_slug("post-"), None);
    }
}
