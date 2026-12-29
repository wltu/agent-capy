use crate::overlay::TuningOverlay;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LedgerError {
    #[error("ledger I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid ledger JSON at {path}:{line}: {message}")]
    Json {
        path: PathBuf,
        line: usize,
        message: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateStage {
    Baseline,
    ScreenedOut,
    Evaluated,
    RejectedInvalid,
}

/// One append-only record in `evals/tune/<run_id>/ledger.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LedgerRecord {
    pub candidate_id: String,
    pub parent_id: Option<String>,
    pub iteration: u32,
    pub timestamp: String,
    pub hypothesis: String,
    pub stage: CandidateStage,
    pub accepted: bool,
    pub decision_reason: String,
    pub overlay_diff: String,
    pub overlay: TuningOverlay,
    pub train_pass_at_1: f64,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::stats::u32_map_serde"
    )]
    pub train_pass_at_k: BTreeMap<u32, f64>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "crate::stats::u32_map_serde"
    )]
    pub train_all_at_k: BTreeMap<u32, f64>,
    pub multi_objective_score: f64,
    pub total_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub proposer_tokens: u64,
    pub avg_tokens_per_trial: f64,
    pub wall_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub failure_buckets: BTreeMap<String, usize>,
}

/// Appends a single `LedgerRecord` as one flushed JSONL line, creating parent directories.
pub fn append_ledger_record(path: &Path, record: &LedgerRecord) -> Result<(), LedgerError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| LedgerError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|source| LedgerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let line = serde_json::to_string(record).map_err(|e| LedgerError::Json {
        path: path.to_path_buf(),
        line: 0,
        message: e.to_string(),
    })?;
    writeln!(file, "{line}").map_err(|source| LedgerError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    file.flush().map_err(|source| LedgerError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

/// Reads all records from an append-only `ledger.jsonl`.
pub fn load_ledger(path: &Path) -> Result<Vec<LedgerRecord>, LedgerError> {
    let file = fs::File::open(path).map_err(|source| LedgerError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|source| LedgerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: LedgerRecord = serde_json::from_str(trimmed).map_err(|e| LedgerError::Json {
            path: path.to_path_buf(),
            line: idx + 1,
            message: e.to_string(),
        })?;
        out.push(rec);
    }
    Ok(out)
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

/// Computes the multi-objective tuning score on `train`:
/// primary `pass@1`, penalized if average tokens per trial exceed `1.25x` baseline.
pub fn multi_objective_score(
    pass_at_1: f64,
    avg_tokens: f64,
    baseline_avg_tokens: f64,
    token_penalty_weight: f64,
) -> f64 {
    if !pass_at_1.is_finite() {
        return 0.0;
    }
    if !avg_tokens.is_finite()
        || !baseline_avg_tokens.is_finite()
        || !token_penalty_weight.is_finite()
        || baseline_avg_tokens <= 0.0
        || token_penalty_weight <= 0.0
    {
        return pass_at_1;
    }
    let ratio = avg_tokens / baseline_avg_tokens;
    let excess = (ratio - 1.25).max(0.0);
    pass_at_1 - token_penalty_weight * excess
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn appends_and_loads_ledger_records() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("tune/run1/ledger.jsonl");

        let r0 = LedgerRecord {
            candidate_id: "candidate-0".into(),
            parent_id: None,
            iteration: 0,
            timestamp: "2026-12-28T00:00:00Z".into(),
            hypothesis: "baseline".into(),
            stage: CandidateStage::Baseline,
            accepted: true,
            decision_reason: "baseline incumbent".into(),
            overlay_diff: "no changes".into(),
            overlay: TuningOverlay::default(),
            train_pass_at_1: 0.5,
            train_pass_at_k: BTreeMap::from([(1, 0.5), (3, 0.8)]),
            train_all_at_k: BTreeMap::from([(1, 0.5), (3, 0.2)]),
            multi_objective_score: 0.5,
            total_tokens: 10_000,
            proposer_tokens: 500,
            avg_tokens_per_trial: 1_000.0,
            wall_ms: 5_000,
            cost_usd: None,
            failure_buckets: BTreeMap::from([("test_assertion_failed".into(), 5)]),
        };
        append_ledger_record(&path, &r0).unwrap();

        let mut r1 = r0.clone();
        r1.candidate_id = "candidate-1".into();
        r1.parent_id = Some("candidate-0".into());
        r1.iteration = 1;
        r1.stage = CandidateStage::Evaluated;
        r1.train_pass_at_1 = 0.65;
        r1.multi_objective_score = 0.65;
        append_ledger_record(&path, &r1).unwrap();

        let loaded = load_ledger(&path).unwrap();
        assert_eq!(loaded, vec![r0, r1]);
    }

    #[test]
    fn multi_objective_penalizes_token_explosion_and_guards_non_finite_inputs() {
        // Within 1.25x baseline tokens => zero penalty
        assert!((multi_objective_score(0.70, 1200.0, 1000.0, 0.1) - 0.70).abs() < 1e-12);
        // At 2.25x baseline tokens => penalized by 0.1 * 1.0 = 0.10
        assert!((multi_objective_score(0.70, 2250.0, 1000.0, 0.1) - 0.60).abs() < 1e-12);
        // Zero baseline or non-finite inputs never produce NaN/Inf.
        assert!((multi_objective_score(0.70, 1000.0, 0.0, 0.1) - 0.70).abs() < 1e-12);
        assert!((multi_objective_score(0.70, 1000.0, 1000.0, f64::NAN) - 0.70).abs() < 1e-12);
        assert!((multi_objective_score(0.70, 1000.0, 1000.0, f64::INFINITY) - 0.70).abs() < 1e-12);
        assert!((multi_objective_score(0.70, f64::NAN, 1000.0, 0.1) - 0.70).abs() < 1e-12);
        assert_eq!(multi_objective_score(f64::NAN, 1000.0, 1000.0, 0.1), 0.0);
    }

    #[test]
    fn load_ledger_reports_line_number_on_corrupt_jsonl() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("corrupt.jsonl");
        fs::write(&path, "\n{not valid json\n").unwrap();
        let err = load_ledger(&path).unwrap_err();
        assert!(
            matches!(err, LedgerError::Json { line: 2, .. }),
            "expected line 2 Json error, got {err:?}"
        );
    }
}
