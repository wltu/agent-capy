use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Serde adapter for `BTreeMap<u32, f64>` that works reliably inside `#[serde(tag = "...")]`
/// internally-tagged enums (where `serde`'s buffered `Content` stores JSON object keys as strings).
pub mod u32_map_serde {
    use serde::de::{MapAccess, Visitor};
    use serde::ser::SerializeMap;
    use serde::{Deserializer, Serializer};
    use std::collections::BTreeMap;
    use std::fmt;

    pub fn serialize<S>(map: &BTreeMap<u32, f64>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut s = serializer.serialize_map(Some(map.len()))?;
        for (k, v) in map {
            s.serialize_entry(&k.to_string(), v)?;
        }
        s.end()
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<BTreeMap<u32, f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct MapVisitor;
        impl<'de> Visitor<'de> for MapVisitor {
            type Value = BTreeMap<u32, f64>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map of u32 keys (as strings or integers) to f64 values")
            }

            fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut map = BTreeMap::new();
                while let Some((raw_key, val)) = access.next_entry::<String, f64>()? {
                    let k: u32 = raw_key.parse().map_err(|_| {
                        serde::de::Error::custom(format!("invalid u32 key `{raw_key}`"))
                    })?;
                    map.insert(k, val);
                }
                Ok(map)
            }
        }
        deserializer.deserialize_map(MapVisitor)
    }
}

/// Errors returned by combinatorial eval estimators.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StatsError {
    #[error("k must be at least 1, got {k}")]
    InvalidK { k: u32 },
    #[error("k ({k}) cannot exceed trial count n ({n})")]
    KExceedsN { k: u32, n: u32 },
    #[error("pass count c ({c}) cannot exceed trial count n ({n})")]
    CExceedsN { c: u32, n: u32 },
}

/// Unbiased Chen et al. (Codex) estimator for `pass@k`:
/// the probability that at least 1 of `k` independent draws from `n` trials
/// with `c` passes succeeds.
///
/// Formula: `1 - C(n - c, k) / C(n, k)` (equals `1.0` when `n - c < k`).
/// Computed as a multiplicative ratio loop so large `n` (e.g. `10_000`) never
/// overflows integer binomial coefficients.
pub fn pass_at_k(n: u32, c: u32, k: u32) -> Result<f64, StatsError> {
    validate_nck(n, c, k)?;
    if n - c < k {
        return Ok(1.0);
    }
    let mut prob_all_fail = 1.0_f64;
    for i in 0..k {
        prob_all_fail *= f64::from(n - c - i) / f64::from(n - i);
    }
    Ok((1.0 - prob_all_fail).clamp(0.0, 1.0))
}

/// Unbiased estimator for `all@k` (`pass^k`):
/// the probability that all `k` independent draws from `n` trials with `c`
/// passes succeed.
///
/// Formula: `C(c, k) / C(n, k)` (equals `0.0` when `c < k`).
pub fn all_at_k(n: u32, c: u32, k: u32) -> Result<f64, StatsError> {
    validate_nck(n, c, k)?;
    if c < k {
        return Ok(0.0);
    }
    let mut prob_all_pass = 1.0_f64;
    for i in 0..k {
        prob_all_pass *= f64::from(c - i) / f64::from(n - i);
    }
    Ok(prob_all_pass.clamp(0.0, 1.0))
}

fn validate_nck(n: u32, c: u32, k: u32) -> Result<(), StatsError> {
    if k == 0 {
        return Err(StatsError::InvalidK { k });
    }
    if k > n {
        return Err(StatsError::KExceedsN { k, n });
    }
    if c > n {
        return Err(StatsError::CExceedsN { c, n });
    }
    Ok(())
}

/// Returns the default set of `k` values to report for a run with `runs` trials per task:
/// always includes `1`, plus any of `{3, 5}` `<= runs`, plus `runs` itself.
pub fn default_k_values(runs: u32) -> Vec<u32> {
    if runs == 0 {
        return Vec::new();
    }
    let mut ks = vec![1];
    for candidate in [3, 5] {
        if candidate <= runs {
            ks.push(candidate);
        }
    }
    if runs > 1 {
        ks.push(runs);
    }
    ks.sort_unstable();
    ks.dedup();
    ks
}

/// Parses a comma-separated list of positive `k` values (e.g. `"1,3,5"`).
pub fn parse_k_values(raw: &str) -> Result<Vec<u32>, String> {
    let mut ks = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let k: u32 = trimmed
            .parse()
            .map_err(|_| format!("invalid k value `{trimmed}` (expected positive integer)"))?;
        if k == 0 {
            return Err("k values must be >= 1".into());
        }
        ks.push(k);
    }
    if ks.is_empty() {
        return Err("expected at least one k value (e.g. --k 1,3,5)".into());
    }
    ks.sort_unstable();
    ks.dedup();
    Ok(ks)
}

/// Per-task or macro-averaged suite `pass@k` and `all@k` probabilities in `[0.0, 1.0]`.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskPassMetrics {
    pub pass_at_k: BTreeMap<u32, f64>,
    pub all_at_k: BTreeMap<u32, f64>,
}

/// Computes `pass@k` and `all@k` for every `k` in `ks` with `1 <= k <= n`.
pub fn compute_task_pass_metrics(n: u32, c: u32, ks: &[u32]) -> TaskPassMetrics {
    let mut pass_map = BTreeMap::new();
    let mut all_map = BTreeMap::new();
    for &k in ks {
        if k >= 1 && k <= n && c <= n {
            if let Ok(p) = pass_at_k(n, c, k) {
                pass_map.insert(k, p);
            }
            if let Ok(a) = all_at_k(n, c, k) {
                all_map.insert(k, a);
            }
        }
    }
    TaskPassMetrics {
        pass_at_k: pass_map,
        all_at_k: all_map,
    }
}

/// Macro-averages `pass@k` and `all@k` across tasks `(n, c)` that have `n >= k`.
pub fn macro_average_pass_metrics(tasks: &[(u32, u32)], ks: &[u32]) -> TaskPassMetrics {
    let mut pass_map = BTreeMap::new();
    let mut all_map = BTreeMap::new();
    for &k in ks {
        if k == 0 {
            continue;
        }
        let mut p_sum = 0.0_f64;
        let mut a_sum = 0.0_f64;
        let mut count = 0u32;
        for &(n, c) in tasks {
            if k <= n && c <= n {
                p_sum += pass_at_k(n, c, k).expect("validated bounds");
                a_sum += all_at_k(n, c, k).expect("validated bounds");
                count += 1;
            }
        }
        if count > 0 {
            pass_map.insert(k, p_sum / f64::from(count));
            all_map.insert(k, a_sum / f64::from(count));
        }
    }
    TaskPassMetrics {
        pass_at_k: pass_map,
        all_at_k: all_map,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected:.12}, got {actual:.12} (diff {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn exact_hand_calculated_fractions() {
        // n=5, c=2, k=2:
        // pass@2 = 1 - C(3,2)/C(5,2) = 1 - 3/10 = 0.7
        // all@2  = C(2,2)/C(5,2)     = 1/10     = 0.1
        assert_close(pass_at_k(5, 2, 2).unwrap(), 0.7, 1e-12);
        assert_close(all_at_k(5, 2, 2).unwrap(), 0.1, 1e-12);

        // n=5, c=3, k=2:
        // pass@2 = 1 - C(2,2)/C(5,2) = 1 - 1/10 = 0.9
        // all@2  = C(3,2)/C(5,2)     = 3/10     = 0.3
        assert_close(pass_at_k(5, 3, 2).unwrap(), 0.9, 1e-12);
        assert_close(all_at_k(5, 3, 2).unwrap(), 0.3, 1e-12);

        // n=5, c=2, k=3:
        // pass@3 = 1 - C(3,3)/C(5,3) = 1 - 1/10 = 0.9
        // all@3  = 0.0 (c < k)
        assert_close(pass_at_k(5, 2, 3).unwrap(), 0.9, 1e-12);
        assert_close(all_at_k(5, 2, 3).unwrap(), 0.0, 1e-12);

        // n=4, c=2, k=3: n - c = 2 < 3 => pass@3 = 1.0, all@3 = 0.0
        assert_close(pass_at_k(4, 2, 3).unwrap(), 1.0, 1e-12);
        assert_close(all_at_k(4, 2, 3).unwrap(), 0.0, 1e-12);

        // n=6, c=4, k=3:
        // pass@3 = 1.0 (n - c = 2 < 3)
        // all@3  = C(4,3)/C(6,3) = 4/20 = 0.2
        assert_close(pass_at_k(6, 4, 3).unwrap(), 1.0, 1e-12);
        assert_close(all_at_k(6, 4, 3).unwrap(), 0.2, 1e-12);
    }

    #[test]
    fn edge_cases_zero_full_and_k_bounds() {
        for n in [1, 3, 5, 10] {
            for k in 1..=n {
                assert_close(pass_at_k(n, 0, k).unwrap(), 0.0, 1e-12);
                assert_close(all_at_k(n, 0, k).unwrap(), 0.0, 1e-12);
                assert_close(pass_at_k(n, n, k).unwrap(), 1.0, 1e-12);
                assert_close(all_at_k(n, n, k).unwrap(), 1.0, 1e-12);
            }
            for c in 0..=n {
                let p1 = f64::from(c) / f64::from(n);
                assert_close(pass_at_k(n, c, 1).unwrap(), p1, 1e-12);
                assert_close(all_at_k(n, c, 1).unwrap(), p1, 1e-12);
                for k in 1..=n {
                    let pk = pass_at_k(n, c, k).unwrap();
                    let ak = all_at_k(n, c, k).unwrap();
                    assert!(pk + 1e-12 >= p1, "pass@{k} ({pk}) < pass@1 ({p1})");
                    assert!(p1 + 1e-12 >= ak, "pass@1 ({p1}) < all@{k} ({ak})");
                }
            }
        }
    }

    #[test]
    fn validates_invalid_arguments() {
        assert_eq!(pass_at_k(5, 2, 0), Err(StatsError::InvalidK { k: 0 }));
        assert_eq!(all_at_k(5, 2, 0), Err(StatsError::InvalidK { k: 0 }));
        assert_eq!(
            pass_at_k(5, 2, 6),
            Err(StatsError::KExceedsN { k: 6, n: 5 })
        );
        assert_eq!(all_at_k(5, 2, 6), Err(StatsError::KExceedsN { k: 6, n: 5 }));
        assert_eq!(
            pass_at_k(5, 6, 1),
            Err(StatsError::CExceedsN { c: 6, n: 5 })
        );
        assert_eq!(all_at_k(5, 6, 1), Err(StatsError::CExceedsN { c: 6, n: 5 }));
    }

    #[test]
    fn large_n_is_overflow_safe_and_accurate() {
        // n=500, c=250, k=5: unbiased is very close to 1 - 0.5^5 = 0.96875
        let p = pass_at_k(500, 250, 5).unwrap();
        let a = all_at_k(500, 250, 5).unwrap();
        assert!(p.is_finite() && (0.96..0.98).contains(&p), "p={p}");
        assert!(a.is_finite() && (0.025..0.035).contains(&a), "a={a}");

        // n=10_000, c=5_000, k=100: must not overflow or produce NaN
        let p_big = pass_at_k(10_000, 5_000, 100).unwrap();
        let a_big = all_at_k(10_000, 5_000, 100).unwrap();
        assert!(p_big.is_finite() && (0.0..=1.0).contains(&p_big));
        assert!(a_big.is_finite() && (0.0..=1.0).contains(&a_big));
        assert_close(p_big, 1.0, 1e-12);
        assert_close(a_big, 0.0, 1e-12);
    }

    #[test]
    fn unbiased_differs_from_naive_plug_in_on_small_n() {
        // n=3, c=1, k=2:
        // unbiased pass@2 = 1 - C(2,2)/C(3,2) = 1 - 1/3 = 2/3
        // naive    pass@2 = 1 - (2/3)^2 = 5/9
        assert_close(pass_at_k(3, 1, 2).unwrap(), 2.0 / 3.0, 1e-12);
        // unbiased all@2 = C(1,2)/C(3,2) = 0.0 (impossible to draw 2 passes from 1)
        assert_close(all_at_k(3, 1, 2).unwrap(), 0.0, 1e-12);
    }

    #[test]
    fn default_k_values_and_parser() {
        assert_eq!(default_k_values(0), Vec::<u32>::new());
        assert_eq!(default_k_values(1), vec![1]);
        assert_eq!(default_k_values(2), vec![1, 2]);
        assert_eq!(default_k_values(3), vec![1, 3]);
        assert_eq!(default_k_values(4), vec![1, 3, 4]);
        assert_eq!(default_k_values(5), vec![1, 3, 5]);
        assert_eq!(default_k_values(10), vec![1, 3, 5, 10]);

        assert_eq!(parse_k_values("5, 1, 3, 3").unwrap(), vec![1, 3, 5]);
        assert!(parse_k_values("0").is_err());
        assert!(parse_k_values("").is_err());
        assert!(parse_k_values("abc").is_err());
    }

    #[test]
    fn macro_average_skips_tasks_with_fewer_than_k_runs() {
        // Task 1: n=5, c=5 => pass@1=1, pass@3=1, pass@5=1, all@5=1
        // Task 2: n=5, c=0 => pass@1=0, pass@3=0, pass@5=0, all@5=0
        // Task 3: n=3, c=3 => pass@1=1, pass@3=1 (excluded from k=5)
        let metrics = macro_average_pass_metrics(&[(5, 5), (5, 0), (3, 3)], &[1, 3, 5]);
        assert_close(metrics.pass_at_k[&1], 2.0 / 3.0, 1e-12);
        assert_close(metrics.pass_at_k[&3], 2.0 / 3.0, 1e-12);
        assert_close(metrics.pass_at_k[&5], 0.5, 1e-12);
        assert_close(metrics.all_at_k[&5], 0.5, 1e-12);
    }
}
