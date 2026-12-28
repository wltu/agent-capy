use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};

/// Default number of task-cluster bootstrap resamples.
pub const DEFAULT_BOOTSTRAP_ITERATIONS: usize = 10_000;
/// Fixed seed for 100% reproducible bootstrap confidence intervals.
pub const DEFAULT_BOOTSTRAP_SEED: u64 = 42;

/// 95% two-sided standard normal quantile (`Phi^-1(0.975)`).
const Z_95: f64 = 1.959_963_984_540_054;
/// Tolerance around zero when classifying paired bootstrap verdicts.
const ZERO_EPS: f64 = 1e-12;

/// Point estimate with a 95% confidence interval.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConfidenceInterval {
    pub estimate: f64,
    pub low: f64,
    pub high: f64,
}

impl ConfidenceInterval {
    pub fn half_width(self) -> f64 {
        (self.high - self.low) * 0.5
    }

    pub fn excludes_zero_positive(self) -> bool {
        self.low > ZERO_EPS
    }

    pub fn excludes_zero_negative(self) -> bool {
        self.high < -ZERO_EPS
    }
}

/// Statistical verdict for a paired comparison across shared tasks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum Verdict {
    Win {
        delta: f64,
        ci_low: f64,
        ci_high: f64,
    },
    Regression {
        delta: f64,
        ci_low: f64,
        ci_high: f64,
    },
    Inconclusive {
        delta: f64,
        ci_low: f64,
        ci_high: f64,
        min_detectable_hint: String,
    },
}

impl Verdict {
    pub fn is_win(&self) -> bool {
        matches!(self, Self::Win { .. })
    }

    pub fn is_regression(&self) -> bool {
        matches!(self, Self::Regression { .. })
    }

    pub fn is_inconclusive(&self) -> bool {
        matches!(self, Self::Inconclusive { .. })
    }

    pub fn delta(&self) -> f64 {
        match self {
            Self::Win { delta, .. }
            | Self::Regression { delta, .. }
            | Self::Inconclusive { delta, .. } => *delta,
        }
    }

    pub fn ci(&self) -> (f64, f64) {
        match self {
            Self::Win {
                ci_low, ci_high, ..
            }
            | Self::Regression {
                ci_low, ci_high, ..
            }
            | Self::Inconclusive {
                ci_low, ci_high, ..
            } => (*ci_low, *ci_high),
        }
    }
}

/// Metric selector for paired comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareMetric {
    PassAt1,
    /// `Some(k)` selects an explicit `k`; `None` selects the largest common `k`.
    PassAtK(Option<u32>),
    /// `Some(k)` selects an explicit `k`; `None` selects the largest common `k`.
    AllAtK(Option<u32>),
}

impl CompareMetric {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim().to_ascii_lowercase();
        if s == "pass@1" || s == "pass1" || s == "pass_rate" {
            return Ok(Self::PassAt1);
        }
        if s == "pass@k" {
            return Ok(Self::PassAtK(None));
        }
        if s == "all@k" || s == "pass^k" {
            return Ok(Self::AllAtK(None));
        }
        if let Some(rest) = s.strip_prefix("pass@") {
            let k: u32 = rest
                .parse()
                .map_err(|_| format!("invalid metric `{raw}` (expected pass@1, pass@k, all@k)"))?;
            if k == 0 {
                return Err("metric k must be >= 1".into());
            }
            return Ok(if k == 1 {
                Self::PassAt1
            } else {
                Self::PassAtK(Some(k))
            });
        }
        if let Some(rest) = s.strip_prefix("all@").or_else(|| s.strip_prefix("pass^")) {
            let k: u32 = rest
                .parse()
                .map_err(|_| format!("invalid metric `{raw}` (expected pass@1, pass@k, all@k)"))?;
            if k == 0 {
                return Err("metric k must be >= 1".into());
            }
            return Ok(Self::AllAtK(Some(k)));
        }
        Err(format!(
            "invalid metric `{raw}` (expected pass@1, pass@k, pass@<N>, all@k, or all@<N>)"
        ))
    }

    pub fn display_name(self, resolved_k: Option<u32>) -> String {
        match self {
            Self::PassAt1 => "pass@1".into(),
            Self::PassAtK(k) => format!("pass@{}", k.or(resolved_k).unwrap_or(1)),
            Self::AllAtK(k) => format!("all@{}", k.or(resolved_k).unwrap_or(1)),
        }
    }
}

/// 95% Wilson score confidence interval for a single binomial proportion (`passed / total`).
/// Far better calibrated than the normal approximation near `0%` or `100%`.
pub fn wilson_ci(passed: u32, total: u32) -> ConfidenceInterval {
    if total == 0 {
        return ConfidenceInterval {
            estimate: 0.0,
            low: 0.0,
            high: 0.0,
        };
    }
    let n = f64::from(total);
    let p = (f64::from(passed.min(total)) / n).clamp(0.0, 1.0);
    let z2 = Z_95 * Z_95;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let margin = (Z_95 / denom) * ((p * (1.0 - p) / n) + (z2 / (4.0 * n * n))).sqrt();
    ConfidenceInterval {
        estimate: p,
        low: (center - margin).clamp(0.0, 1.0),
        high: (center + margin).clamp(0.0, 1.0),
    }
}

/// Seeded task-cluster bootstrap 95% CI for the mean of per-task values.
///
/// Resamples *tasks* (clusters) with replacement `iterations` times using a fixed seed so
/// within-task trial correlation is respected and results are 100% deterministic.
pub fn cluster_bootstrap_mean(
    task_values: &[f64],
    iterations: usize,
    seed: u64,
) -> ConfidenceInterval {
    if task_values.is_empty() {
        return ConfidenceInterval {
            estimate: 0.0,
            low: 0.0,
            high: 0.0,
        };
    }
    let m = task_values.len();
    let estimate = task_values.iter().sum::<f64>() / (m as f64);
    if m == 1 || iterations == 0 {
        return ConfidenceInterval {
            estimate,
            low: estimate,
            high: estimate,
        };
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let mut means = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let mut sum = 0.0_f64;
        for _ in 0..m {
            let idx = rng.random_range(0..m);
            sum += task_values[idx];
        }
        means.push(sum / (m as f64));
    }
    means.sort_by(|a, b| a.total_cmp(b));

    // Symmetric index pair guarantees that negating every sample negates [low, high] exactly.
    let low_idx = ((0.025 * ((iterations - 1) as f64)).round() as usize).min(iterations - 1);
    let high_idx = (iterations - 1) - low_idx;
    ConfidenceInterval {
        estimate,
        low: means[low_idx],
        high: means[high_idx],
    }
}

/// Seeded task-cluster bootstrap 95% CI for paired differences `current_i - baseline_i`
/// across shared tasks.
///
/// Swapping `(baseline, current)` negates `estimate` and swaps/negates `[low, high]`
/// symmetrically.
pub fn paired_bootstrap_diff(
    pairs: &[(f64, f64)],
    iterations: usize,
    seed: u64,
) -> ConfidenceInterval {
    let diffs: Vec<f64> = pairs.iter().map(|(base, curr)| curr - base).collect();
    cluster_bootstrap_mean(&diffs, iterations, seed)
}

/// Minimum number of shared tasks required before a paired cluster bootstrap
/// can declare a two-sided 95% `Win` or `Regression` (`2 * 2^-6 = 0.03125 < 0.05`,
/// whereas `m <= 5` has minimum two-sided cluster p-value `>= 0.0625`).
pub const MIN_TASKS_FOR_CLUSTER_VERDICT: usize = 6;

/// Classifies a paired difference 95% CI into `Win`, `Regression`, or `Inconclusive`.
/// Never declares a win or regression when `0.0` falls inside `[ci_low, ci_high]` or
/// when fewer than `MIN_TASKS_FOR_CLUSTER_VERDICT` shared tasks are available.
pub fn classify_paired_verdict(ci: ConfidenceInterval, shared_tasks: usize) -> Verdict {
    if shared_tasks == 0 {
        return Verdict::Inconclusive {
            delta: 0.0,
            ci_low: 0.0,
            ci_high: 0.0,
            min_detectable_hint: "no shared tasks between baseline and current runs".into(),
        };
    }
    if shared_tasks < MIN_TASKS_FOR_CLUSTER_VERDICT
        && (ci.excludes_zero_positive() || ci.excludes_zero_negative())
    {
        return Verdict::Inconclusive {
            delta: ci.estimate,
            ci_low: ci.low,
            ci_high: ci.high,
            min_detectable_hint: format!(
                "only {shared_tasks} shared task(s); need >= {MIN_TASKS_FOR_CLUSTER_VERDICT} shared tasks for a two-sided 95% paired cluster verdict"
            ),
        };
    }
    if ci.excludes_zero_positive() {
        Verdict::Win {
            delta: ci.estimate,
            ci_low: ci.low,
            ci_high: ci.high,
        }
    } else if ci.excludes_zero_negative() {
        Verdict::Regression {
            delta: ci.estimate,
            ci_low: ci.low,
            ci_high: ci.high,
        }
    } else {
        let half_pp = ci.half_width() * 100.0;
        let hint = if half_pp < 1e-6 {
            format!(
                "zero observed difference across {shared_tasks} shared task(s) (paired 95% CI includes 0)"
            )
        } else if shared_tasks < 8 {
            format!(
                "95% CI half-width is ±{half_pp:.1}pp on only {shared_tasks} shared task(s); expand suite (>= 10 tasks) or runs to detect smaller lifts"
            )
        } else {
            format!(
                "95% CI crosses 0 (half-width ±{half_pp:.1}pp across {shared_tasks} shared tasks); need >{half_pp:.1}pp lift or more trials to separate from noise"
            )
        };
        Verdict::Inconclusive {
            delta: ci.estimate,
            ci_low: ci.low,
            ci_high: ci.high,
            min_detectable_hint: hint,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {b:.12}, got {a:.12} (diff {})",
            (a - b).abs()
        );
    }

    #[test]
    fn wilson_ci_handles_extremes_and_known_values() {
        let empty = wilson_ci(0, 0);
        assert_eq!(empty.estimate, 0.0);
        assert_eq!(empty.low, 0.0);
        assert_eq!(empty.high, 0.0);

        // 5/5 passed: Wilson lower bound is strictly < 1.0 (~0.5655), upper is 1.0
        let full = wilson_ci(5, 5);
        assert_close(full.estimate, 1.0, 1e-12);
        assert!(full.low > 0.55 && full.low < 0.58, "full={full:?}");
        assert_close(full.high, 1.0, 1e-12);

        // 0/5 passed: lower is 0.0, upper is ~0.4345
        let zero = wilson_ci(0, 5);
        assert_close(zero.estimate, 0.0, 1e-12);
        assert_close(zero.low, 0.0, 1e-12);
        assert!(zero.high > 0.42 && zero.high < 0.45, "zero={zero:?}");

        // 50/100 passed: symmetric around 0.5 (~[0.4038, 0.5962])
        let mid = wilson_ci(50, 100);
        assert_close(mid.estimate, 0.5, 1e-12);
        assert_close(mid.low, 1.0 - mid.high, 1e-12);
        assert!(mid.low > 0.40 && mid.low < 0.41, "mid={mid:?}");
    }

    #[test]
    fn identical_runs_yield_inconclusive_with_zero_delta() {
        let pairs: Vec<(f64, f64)> = (0..10)
            .map(|i| (i as f64 / 10.0, i as f64 / 10.0))
            .collect();
        let ci =
            paired_bootstrap_diff(&pairs, DEFAULT_BOOTSTRAP_ITERATIONS, DEFAULT_BOOTSTRAP_SEED);
        assert_close(ci.estimate, 0.0, 1e-12);
        assert_close(ci.low, 0.0, 1e-12);
        assert_close(ci.high, 0.0, 1e-12);

        let verdict = classify_paired_verdict(ci, pairs.len());
        assert!(verdict.is_inconclusive(), "{verdict:?}");
        assert_close(verdict.delta(), 0.0, 1e-12);
    }

    #[test]
    fn noisy_single_task_flip_on_six_tasks_is_inconclusive() {
        // 5 unchanged tasks + 1 task jumping 0.0 -> 1.0
        let pairs = vec![
            (0.6, 0.6),
            (0.8, 0.8),
            (0.4, 0.4),
            (1.0, 1.0),
            (0.2, 0.2),
            (0.0, 1.0),
        ];
        let ci =
            paired_bootstrap_diff(&pairs, DEFAULT_BOOTSTRAP_ITERATIONS, DEFAULT_BOOTSTRAP_SEED);
        assert!(ci.low <= 0.0, "expected CI to touch/cross 0: {ci:?}");
        let verdict = classify_paired_verdict(ci, pairs.len());
        assert!(verdict.is_inconclusive(), "{verdict:?}");
    }

    #[test]
    fn consistent_lift_across_twelve_tasks_is_a_win() {
        // +30% consistent lift across 12 tasks
        let pairs: Vec<(f64, f64)> = vec![
            (0.4, 0.8),
            (0.5, 0.8),
            (0.6, 0.9),
            (0.2, 0.6),
            (0.3, 0.6),
            (0.5, 0.7),
            (0.4, 0.8),
            (0.6, 0.8),
            (0.3, 0.7),
            (0.5, 0.8),
            (0.4, 0.7),
            (0.5, 0.8),
        ];
        let ci =
            paired_bootstrap_diff(&pairs, DEFAULT_BOOTSTRAP_ITERATIONS, DEFAULT_BOOTSTRAP_SEED);
        assert!(ci.low > 0.0, "expected ci_low > 0, got {ci:?}");
        let verdict = classify_paired_verdict(ci, pairs.len());
        assert!(verdict.is_win(), "{verdict:?}");
    }

    #[test]
    fn swapping_a_and_b_negates_interval_symmetrically() {
        let pairs_ab = vec![
            (0.2, 0.6),
            (0.4, 0.8),
            (0.6, 0.4),
            (0.5, 0.9),
            (0.3, 0.7),
            (0.8, 1.0),
            (0.1, 0.5),
            (0.7, 0.7),
        ];
        let pairs_ba: Vec<(f64, f64)> = pairs_ab.iter().map(|&(a, b)| (b, a)).collect();

        let ci_ab = paired_bootstrap_diff(
            &pairs_ab,
            DEFAULT_BOOTSTRAP_ITERATIONS,
            DEFAULT_BOOTSTRAP_SEED,
        );
        let ci_ba = paired_bootstrap_diff(
            &pairs_ba,
            DEFAULT_BOOTSTRAP_ITERATIONS,
            DEFAULT_BOOTSTRAP_SEED,
        );

        assert_close(ci_ab.estimate, -ci_ba.estimate, 1e-12);
        assert_close(ci_ab.low, -ci_ba.high, 1e-12);
        assert_close(ci_ab.high, -ci_ba.low, 1e-12);

        let v_ab = classify_paired_verdict(ci_ab, pairs_ab.len());
        let v_ba = classify_paired_verdict(ci_ba, pairs_ba.len());
        assert!(v_ab.is_win(), "{v_ab:?}");
        assert!(v_ba.is_regression(), "{v_ba:?}");
    }

    #[test]
    fn bootstrap_is_deterministic_for_fixed_seed() {
        let pairs = vec![(0.2, 0.5), (0.4, 0.8), (0.6, 0.5), (0.3, 0.7), (0.5, 0.9)];
        let ci1 = paired_bootstrap_diff(&pairs, 2_000, DEFAULT_BOOTSTRAP_SEED);
        let ci2 = paired_bootstrap_diff(&pairs, 2_000, DEFAULT_BOOTSTRAP_SEED);
        assert_eq!(ci1, ci2);
    }

    #[test]
    fn compare_metric_parser_handles_all_variants() {
        assert_eq!(
            CompareMetric::parse("pass@1").unwrap(),
            CompareMetric::PassAt1
        );
        assert_eq!(
            CompareMetric::parse("pass@k").unwrap(),
            CompareMetric::PassAtK(None)
        );
        assert_eq!(
            CompareMetric::parse("pass@3").unwrap(),
            CompareMetric::PassAtK(Some(3))
        );
        assert_eq!(
            CompareMetric::parse("all@k").unwrap(),
            CompareMetric::AllAtK(None)
        );
        assert_eq!(
            CompareMetric::parse("pass^5").unwrap(),
            CompareMetric::AllAtK(Some(5))
        );
        assert!(CompareMetric::parse("pass@0").is_err());
        assert!(CompareMetric::parse("nope").is_err());
    }

    #[test]
    fn small_task_counts_never_declare_false_win_or_regression() {
        for pairs in [vec![(0.0, 1.0)], vec![(0.2, 0.8), (0.2, 0.8)]] {
            let ci =
                paired_bootstrap_diff(&pairs, DEFAULT_BOOTSTRAP_ITERATIONS, DEFAULT_BOOTSTRAP_SEED);
            let verdict = classify_paired_verdict(ci, pairs.len());
            assert!(verdict.is_inconclusive(), "pairs={pairs:?} -> {verdict:?}");

            let rev: Vec<(f64, f64)> = pairs.iter().map(|&(a, b)| (b, a)).collect();
            let rev_ci =
                paired_bootstrap_diff(&rev, DEFAULT_BOOTSTRAP_ITERATIONS, DEFAULT_BOOTSTRAP_SEED);
            let rev_verdict = classify_paired_verdict(rev_ci, rev.len());
            assert!(
                rev_verdict.is_inconclusive(),
                "rev={rev:?} -> {rev_verdict:?}"
            );
        }
    }
}
