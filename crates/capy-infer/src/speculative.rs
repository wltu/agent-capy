//! Lossless speculative decoding primitives (Lever 4: N-gram prompt lookup,
//! and shared verification/rollback machinery reused by Lever 5: DFlash-2).

use anyhow::Result;
use mlx_rs::{
    Array, Dtype,
    ops::{self, indexing::IndexOp},
};

#[derive(Debug, Clone)]
pub struct StochasticDraft {
    /// Per-position top-K candidate token IDs `[P][K]`.
    pub candidates: Vec<Vec<u32>>,
    /// Per-position draft sampling probabilities `q(cand)` `[P][K]` summing to 1.0.
    pub probs: Vec<Vec<f32>>,
    /// Probability `q(tokens[i])` of each chosen draft token `[P]`.
    pub chosen_probs: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DraftProposal {
    pub tokens: Vec<u32>,
    pub stochastic: Option<StochasticDraft>,
}

#[derive(Debug, Clone)]
pub struct VerifyOutcome {
    /// Number of draft tokens accepted (`0..=draft.len()`).
    pub accepted: usize,
    /// All newly committed tokens: `draft[0..accepted]` followed by 1 bonus/resampled token
    /// (`len == accepted + 1`).
    pub emitted: Vec<u32>,
}

/// Prompt-lookup (N-gram) speculative drafter: searches backwards through `prompt_ids ++ generated_ids`
/// for the most recent occurrence of the trailing `n`-gram (`n = 4` then `n = 3`) and proposes up to
/// `max_draft` continuation tokens. Zero extra model weights, zero extra GPU memory, <5 µs CPU.
pub fn propose_ngram(prompt_ids: &[u32], generated_ids: &[u32], max_draft: usize) -> Vec<u32> {
    if max_draft == 0 {
        return Vec::new();
    }
    let total_len = prompt_ids.len() + generated_ids.len();
    if total_len < 4 {
        return Vec::new();
    }

    // Helper closure to index the virtual concatenated slice `prompt_ids ++ generated_ids`.
    let at = |idx: usize| -> u32 {
        if idx < prompt_ids.len() {
            prompt_ids[idx]
        } else {
            generated_ids[idx - prompt_ids.len()]
        }
    };

    // Try 4-gram first (higher precision), then 3-gram (higher recall on short identifiers/phrases).
    for n in [4usize, 3usize] {
        if total_len <= n {
            continue;
        }
        let suffix_start = total_len - n;
        let last_tok = at(total_len - 1);
        // Search backwards from `suffix_start - 1` down to `0` so the most recent match wins.
        // We require `pos + n < total_len` so at least 1 continuation token exists.
        let mut pos = suffix_start;
        while pos > 0 {
            pos -= 1;
            if at(pos + n - 1) != last_tok {
                continue;
            }
            let mut matched = true;
            for j in 0..(n - 1) {
                if at(pos + j) != at(suffix_start + j) {
                    matched = false;
                    break;
                }
            }
            if matched {
                let avail = (total_len - (pos + n)).min(max_draft);
                if avail > 0 {
                    let mut out = Vec::with_capacity(avail);
                    for k in 0..avail {
                        out.push(at(pos + n + k));
                    }
                    return out;
                }
            }
        }
    }
    Vec::new()
}

/// Lossless speculative verification of `draft[0..k]` against target `logits` of shape `[1, k+1, vocab]`.
///
/// - When `temperature <= 0.0` (greedy): exact GPU `argmax_axis`, mathematically 100% identical to
///   standard autoregressive greedy decoding.
/// - When `temperature > 0.0`: exact Leviathan et al. (2023) speculative rejection sampling for a
///   deterministic draft (`q(d) = 1`): accept `draft[i]` with probability `p_i(draft[i])`; on first
///   rejection at index `a`, resample from the residual `p'_a(x) ∝ p_a(x) * 1[x != draft[a]]` on GPU.
pub fn verify_draft_logits(
    logits: &Array,
    draft: &[u32],
    temperature: f32,
) -> Result<VerifyOutcome> {
    let k = draft.len();
    anyhow::ensure!(k > 0, "draft must not be empty");
    let shape = logits.shape();
    anyhow::ensure!(
        shape.len() == 3 && shape[0] == 1 && shape[1] as usize == k + 1 && shape[2] > 0,
        "verify_draft_logits expected shape [1, {}, V>0], got {:?}",
        k + 1,
        shape
    );
    let vocab_size = shape[2] as u32;
    for &tok in draft {
        anyhow::ensure!(
            tok < vocab_size,
            "draft token id {tok} out of range for vocab_size {vocab_size}"
        );
    }

    let rows = logits.index((0, .., ..)); // [k + 1, vocab]

    if !temperature.is_finite() || temperature <= 0.0 {
        let preds = ops::indexing::argmax_axis(&rows, -1, None)?.as_dtype(Dtype::Uint32)?;
        preds.eval()?;
        let pred_ids = preds.as_slice::<u32>();

        let mut accepted = 0usize;
        while accepted < k && pred_ids[accepted] == draft[accepted] {
            accepted += 1;
        }
        let mut emitted = Vec::with_capacity(accepted + 1);
        emitted.extend_from_slice(&draft[..accepted]);
        emitted.push(pred_ids[accepted]);
        return Ok(VerifyOutcome { accepted, emitted });
    }

    // Stochastic lossless rejection sampling (`temperature > 0.0`):
    // 1. Compute scaled logits and softmax probabilities on GPU.
    let inv_t = Array::from_f32(1.0 / temperature).as_dtype(Dtype::Float32)?;
    let scaled = rows.as_dtype(Dtype::Float32)?.multiply(&inv_t)?;
    let probs = ops::softmax_axis(&scaled, -1, None)?;

    // 2. Gather ONLY the `k` scalar target probabilities `p_i(draft[i])` on GPU (no 202K copy!).
    let mut p_parts = Vec::with_capacity(k);
    for (i, &tok) in draft.iter().enumerate() {
        p_parts.push(probs.index((i as i32, tok as i32)).reshape(&[1])?);
    }
    let p_refs: Vec<&Array> = p_parts.iter().collect();
    let p_draft_gpu = ops::concatenate(&p_refs, 0)?;
    let uniforms_gpu = mlx_rs::random::uniform::<_, f32>(0.0, 1.0, &[k as i32], None)?;
    mlx_rs::transforms::eval([&p_draft_gpu, &uniforms_gpu])?;
    let p_draft = p_draft_gpu.as_slice::<f32>();
    let u_vals = uniforms_gpu.as_slice::<f32>();

    let mut accepted = 0usize;
    while accepted < k && u_vals[accepted] < p_draft[accepted] {
        accepted += 1;
    }

    let mut emitted = Vec::with_capacity(accepted + 1);
    emitted.extend_from_slice(&draft[..accepted]);

    if accepted == k {
        // All `k` draft tokens accepted -> sample bonus token from `scaled[k]`.
        let bonus_row = scaled.index((k as i32, ..));
        let bonus_arr =
            mlx_rs::random::categorical(&bonus_row, None, None, None)?.as_dtype(Dtype::Uint32)?;
        bonus_arr.eval()?;
        emitted.push(bonus_arr.item_cast());
    } else {
        // Rejected at index `accepted`: sample from residual distribution `p(x) * 1[x != draft[a]]`
        // by masking out `draft[accepted]` on GPU (`-inf` in log-space) and calling `categorical`!
        let rej_tok = draft[accepted] as i32;
        let vocab_size = scaled.shape()[1];
        let row = scaled.index((accepted as i32, ..));
        let idx = ops::arange::<_, i32>(0, vocab_size, None)?;
        let is_rej = idx.eq(Array::from_int(rej_tok))?;
        let neg_inf = Array::from_f32(f32::NEG_INFINITY);
        let masked = ops::select(&is_rej, &neg_inf, &row)?;
        let resampled =
            mlx_rs::random::categorical(&masked, None, None, None)?.as_dtype(Dtype::Uint32)?;
        resampled.eval()?;
        emitted.push(resampled.item_cast());
    }

    Ok(VerifyOutcome { accepted, emitted })
}

/// Exact Leviathan et al. (2023) Theorem 1 lossless speculative verification for a stochastic
/// draft distribution `q(x)` (from DFlash-2's `CandidateSelector` at `temperature > 0.0`).
///
/// Accepts `draft[i]` with probability `min(1, p_i(draft[i]) / q_i(draft[i]))`; on first
/// rejection at index `a`, samples from the exact residual `r(x) ∝ max(0, p_a(x) - q_a(x))`.
/// Falls back to `verify_draft_logits` when `temperature <= 0.0` or `proposal.stochastic` is `None`.
pub fn verify_proposal_logits(
    logits: &Array,
    proposal: &DraftProposal,
    temperature: f32,
) -> Result<VerifyOutcome> {
    let Some(stoch) = proposal
        .stochastic
        .as_ref()
        .filter(|_| temperature.is_finite() && temperature > 0.0)
    else {
        return verify_draft_logits(logits, &proposal.tokens, temperature);
    };

    let draft = &proposal.tokens;
    let k = draft.len();
    anyhow::ensure!(k > 0, "draft proposal must not be empty");
    anyhow::ensure!(
        stoch.candidates.len() == k && stoch.probs.len() == k && stoch.chosen_probs.len() == k,
        "stochastic draft metadata length mismatch"
    );
    let shape = logits.shape();
    anyhow::ensure!(
        shape.len() == 3 && shape[0] == 1 && shape[1] as usize == k + 1 && shape[2] > 0,
        "verify_proposal_logits expected shape [1, {}, V>0], got {:?}",
        k + 1,
        shape
    );
    let vocab_size = shape[2] as u32;
    for &tok in draft {
        anyhow::ensure!(
            tok < vocab_size,
            "draft token id {tok} out of range for vocab_size {vocab_size}"
        );
    }

    let rows = logits.index((0, .., ..)); // [k + 1, vocab]
    let inv_t = Array::from_f32(1.0 / temperature).as_dtype(Dtype::Float32)?;
    let scaled = rows.as_dtype(Dtype::Float32)?.multiply(&inv_t)?;
    let probs = ops::softmax_axis(&scaled, -1, None)?;

    let mut p_parts = Vec::with_capacity(k);
    for (i, &tok) in draft.iter().enumerate() {
        p_parts.push(probs.index((i as i32, tok as i32)).reshape(&[1])?);
    }
    let p_refs: Vec<&Array> = p_parts.iter().collect();
    let p_draft_gpu = ops::concatenate(&p_refs, 0)?;
    let uniforms_gpu = mlx_rs::random::uniform::<_, f32>(0.0, 1.0, &[(k + 1) as i32], None)?;
    // Eagerly evaluate the all-accepted bonus token inside the same GPU sync so full-block
    // acceptance avoids a separate Sync #3 round-trip.
    let bonus_row = scaled.index((k as i32, ..));
    let bonus_arr =
        mlx_rs::random::categorical(&bonus_row, None, None, None)?.as_dtype(Dtype::Uint32)?;
    mlx_rs::transforms::eval([&p_draft_gpu, &uniforms_gpu, &bonus_arr])?;
    let p_draft = p_draft_gpu.as_slice::<f32>();
    let u_vals = uniforms_gpu.as_slice::<f32>();

    let mut accepted = 0usize;
    while accepted < k {
        let q_p = stoch.chosen_probs[accepted].max(1e-12);
        let ratio = (p_draft[accepted] / q_p).min(1.0);
        if u_vals[accepted] < ratio {
            accepted += 1;
        } else {
            break;
        }
    }

    let mut emitted = Vec::with_capacity(accepted + 1);
    emitted.extend_from_slice(&draft[..accepted]);

    if accepted == k {
        emitted.push(bonus_arr.item_cast());
    } else {
        // Sample from exact residual `max(0, p_a(x) - q_a(x))` without cloning the 202K vocab
        // slice: since `sum(p_a) == 1.0` and `q_a` is supported on only the top-K (~16) candidates,
        // `total = 1.0 - sum_{i in supp(q_a)} min(p_a(i), q_a(i))` is O(K) (~16 flops), eliminating
        // the entire first 202K CPU pass! Splitting the single scan at the ~16 override indices
        // removes all branches from the inner loop so LLVM auto-vectorizes it with NEON SIMD.
        let p_row_gpu = probs.index((accepted as i32, ..)).reshape(&[-1])?;
        p_row_gpu.eval()?;
        let p_slice = p_row_gpu.as_slice::<f32>();

        let mut q_sparse: Vec<(usize, f32)> = stoch.candidates[accepted]
            .iter()
            .zip(stoch.probs[accepted].iter())
            .filter_map(|(&cand_id, &q_val)| {
                let idx = cand_id as usize;
                (idx < p_slice.len() && q_val > 0.0).then_some((idx, q_val))
            })
            .collect();
        q_sparse.sort_unstable_by_key(|&(idx, _)| idx);
        let mut overrides: Vec<(usize, f32)> = Vec::with_capacity(q_sparse.len());
        for (idx, q_val) in q_sparse {
            if let Some(last) = overrides.last_mut().filter(|l| l.0 == idx) {
                last.1 += q_val;
            } else {
                overrides.push((idx, q_val));
            }
        }

        // Compute exact residual mass over the ~K+1 non-override segments and K overrides
        // (avoiding `1.0 - overlap`, which drifts from `sum(p_slice)` in f32 over 202K vocab
        // and could otherwise pick a zero-probability fallback token).
        let mut segs: Vec<(usize, usize, f64)> = Vec::with_capacity(overrides.len() + 1);
        let mut override_res: Vec<(usize, f64)> = Vec::with_capacity(overrides.len());
        let mut total = 0.0f64;
        let mut cursor = 0usize;
        for &(o_idx, q_val) in &overrides {
            if cursor < o_idx {
                let seg_sum: f64 = p_slice[cursor..o_idx]
                    .iter()
                    .map(|&v| v.max(0.0) as f64)
                    .sum();
                if seg_sum > 0.0 {
                    segs.push((cursor, o_idx, seg_sum));
                    total += seg_sum;
                }
            }
            let r = (p_slice[o_idx] - q_val).max(0.0) as f64;
            if r > 0.0 {
                override_res.push((o_idx, r));
                total += r;
            }
            cursor = o_idx + 1;
        }
        if cursor < p_slice.len() {
            let seg_sum: f64 = p_slice[cursor..].iter().map(|&v| v.max(0.0) as f64).sum();
            if seg_sum > 0.0 {
                segs.push((cursor, p_slice.len(), seg_sum));
                total += seg_sum;
            }
        }

        let next_tok = if total > 1e-12 {
            let target = (u_vals[k] as f64) * total;
            let mut acc_mass = 0.0f64;
            let mut picked: Option<u32> = None;

            for &(start, end, seg_sum) in &segs {
                if acc_mass + seg_sum >= target {
                    for (off, &p_val) in p_slice[start..end].iter().enumerate() {
                        if p_val > 0.0 {
                            acc_mass += p_val as f64;
                            if acc_mass >= target {
                                picked = Some((start + off) as u32);
                                break;
                            }
                        }
                    }
                    if picked.is_some() {
                        break;
                    }
                } else {
                    acc_mass += seg_sum;
                }
            }
            if picked.is_none() {
                for &(o_idx, r) in &override_res {
                    acc_mass += r;
                    if acc_mass >= target {
                        picked = Some(o_idx as u32);
                        break;
                    }
                }
            }
            if let Some(tok) = picked {
                tok
            } else {
                // Rare f64 boundary rounding when `u ≈ 1.0`: fall back to exact categorical
                // sampling from target logits rather than an unverified index.
                let row = scaled.index((accepted as i32, ..));
                let arr =
                    mlx_rs::random::categorical(&row, None, None, None)?.as_dtype(Dtype::Uint32)?;
                arr.eval()?;
                arr.item_cast()
            }
        } else {
            // Degenerate case where `p == q` everywhere: sample directly from `scaled[accepted]`.
            let row = scaled.index((accepted as i32, ..));
            let arr =
                mlx_rs::random::categorical(&row, None, None, None)?.as_dtype(Dtype::Uint32)?;
            arr.eval()?;
            arr.item_cast()
        };
        emitted.push(next_tok);
    }

    Ok(VerifyOutcome { accepted, emitted })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MuseGlimmer;

    #[test]
    fn ngram_lookup_prefers_most_recent_and_longest_match() {
        let prompt = vec![10, 20, 30, 40, 99, 98, 10, 20, 30, 40, 77, 78, 79];
        let generated = vec![10, 20, 30, 40];
        let draft = propose_ngram(&prompt, &generated, 4);
        // Should pick the MOST RECENT occurrence (`[77, 78, 79]`, then wraps into generated `[10]`)
        assert_eq!(draft, vec![77, 78, 79, 10]);

        // 3-gram fallback when 4-gram does not exist
        let prompt2 = vec![1, 2, 3, 4, 5, 6];
        let gen2 = vec![99, 2, 3, 4];
        assert_eq!(propose_ngram(&prompt2, &gen2, 3), vec![5, 6, 99]);

        // No match -> empty
        assert!(propose_ngram(&[1, 2, 3, 4], &[5, 6, 7, 8], 4).is_empty());
    }

    #[test]
    fn speculative_greedy_matches_standard_decode_exact_past_sliding_window() -> Result<()> {
        let model = MuseGlimmer::random_tiny_for_tests(Dtype::Float32)?;

        // Prompt longer than `sliding_window = 16` so rotating sliding caches are actively wrapping!
        let prompt: Vec<u32> = (1..=24).collect();
        let gen_len = 28usize;

        // 1. Reference standard 1-token greedy decode
        let mut ref_cache = model.make_cache();
        let p_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let x_p = Array::from_slice(&p_i32, &[1, p_i32.len() as i32]);
        let logits0 = model.forward(&x_p, &mut ref_cache)?;
        let first_arr =
            ops::indexing::argmax(logits0.index((0, (p_i32.len() - 1) as i32, ..)), None)?;
        first_arr.eval()?;
        let first_tok: u32 = first_arr.item_cast();

        let mut ref_gen = vec![first_tok];
        while ref_gen.len() < gen_len {
            let last = *ref_gen.last().unwrap() as i32;
            let x = Array::from_slice(&[last], &[1, 1]);
            let l = model.forward(&x, &mut ref_cache)?;
            let next = ops::indexing::argmax(l.index((0, 0, ..)), None)?;
            next.eval()?;
            ref_gen.push(next.item_cast());
        }

        // 2. Speculative decode deliberately testing:
        //    - partial acceptance (2 right + 2 wrong -> rollback past sliding_window!)
        //    - zero acceptance (all wrong -> rollback to a=0 past sliding_window!)
        //    - full acceptance (all k=4 right -> zero rollback!)
        let mut spec_cache = model.make_cache();
        let logits_s0 = model.forward(&x_p, &mut spec_cache)?;
        let first_s =
            ops::indexing::argmax(logits_s0.index((0, (p_i32.len() - 1) as i32, ..)), None)?;
        first_s.eval()?;
        let mut spec_gen = vec![first_s.item_cast::<u32>()];
        let mut step_kind = 0usize;

        while spec_gen.len() < gen_len {
            let pos = spec_gen.len();
            let rem = gen_len - pos;
            let k = rem.min(4);
            // Craft drafts exercising full accept, partial accept, and 0 accept
            let draft: Vec<u32> = match step_kind % 3 {
                0 => ref_gen[pos..pos + k].to_vec(), // all accept
                1 => {
                    let mut d = ref_gen[pos..pos + k].to_vec();
                    if d.len() >= 2 {
                        let mid = d.len() / 2;
                        d[mid] ^= 1; // partial accept -> rollback!
                    }
                    d
                }
                _ => ref_gen[pos..pos + k].iter().map(|t| t ^ 7).collect(), // 0 accept -> full rollback!
            };
            step_kind += 1;

            let prev_cache = spec_cache.clone();
            let mut x_in = Vec::with_capacity(k + 1);
            x_in.push(*spec_gen.last().unwrap() as i32);
            for &t in &draft {
                x_in.push(t as i32);
            }
            let x_v = Array::from_slice(&x_in, &[1, x_in.len() as i32]);
            let logits_v = model.forward(&x_v, &mut spec_cache)?;
            let outcome = verify_draft_logits(&logits_v, &draft, 0.0)?;
            spec_cache.rollback_speculative(
                prev_cache,
                (k + 1) as i32,
                (outcome.accepted + 1) as i32,
            )?;

            for tok in outcome.emitted {
                spec_gen.push(tok);
                if spec_gen.len() >= gen_len {
                    break;
                }
            }
        }

        assert_eq!(
            spec_gen, ref_gen,
            "speculative decode diverged from reference greedy decode past sliding_window!"
        );
        Ok(())
    }

    #[test]
    fn leviathan_stochastic_verification_preserves_exact_target_distribution() -> Result<()> {
        // Target distribution over 4 tokens: logits [1.2, 0.5, -0.3, -1.0] at T=1.0
        let target_logits = [1.2f32, 0.5, -0.3, -1.0];
        let exps: Vec<f64> = target_logits.iter().map(|&x| (x as f64).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let p_true: Vec<f64> = exps.iter().map(|&e| e / sum_e).collect();

        // Intentionally skewed draft distribution `q` over top-3 candidates [0, 1, 2]
        let q_cands = vec![0u32, 1, 2];
        let q_probs = vec![0.25f32, 0.55, 0.20];

        // Logits tensor of shape [1, 2, 4] (1 draft position + 1 bonus position)
        let flat = [
            target_logits[0],
            target_logits[1],
            target_logits[2],
            target_logits[3],
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let logits_arr = Array::from_slice(&flat, &[1, 2, 4]);

        let trials = 2500usize;
        let mut counts = [0usize; 4];
        let mut seed = 0x1234_5678_9abc_def0u64;
        for _ in 0..trials {
            // Simple LCG to sample draft token from `q`
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((seed >> 33) as f32) / ((1u32 << 31) as f32);
            let sel = if u < q_probs[0] {
                0
            } else if u < q_probs[0] + q_probs[1] {
                1
            } else {
                2
            };
            let proposal = DraftProposal {
                tokens: vec![q_cands[sel]],
                stochastic: Some(StochasticDraft {
                    candidates: vec![q_cands.clone()],
                    probs: vec![q_probs.clone()],
                    chosen_probs: vec![q_probs[sel]],
                }),
            };
            let out = verify_proposal_logits(&logits_arr, &proposal, 1.0)?;
            counts[out.emitted[0] as usize] += 1;
        }
        for i in 0..4 {
            let emp = counts[i] as f64 / trials as f64;
            let err = (emp - p_true[i]).abs();
            assert!(
                err < 0.04,
                "token {i} empirical={emp:.3} vs true={:.3} (err={err:.3})",
                p_true[i]
            );
        }
        Ok(())
    }

    #[test]
    fn verify_draft_logits_stochastic_preserves_target_and_validates_inputs() -> Result<()> {
        let target_logits = [1.0f32, 0.2, -0.5, -1.2];
        let exps: Vec<f64> = target_logits.iter().map(|&x| (x as f64).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let p_true: Vec<f64> = exps.iter().map(|&e| e / sum_e).collect();
        let flat = [
            target_logits[0],
            target_logits[1],
            target_logits[2],
            target_logits[3],
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let logits_arr = Array::from_slice(&flat, &[1, 2, 4]);

        // Input validation guards
        assert!(verify_draft_logits(&logits_arr, &[], 0.0).is_err());
        assert!(verify_draft_logits(&logits_arr, &[4], 0.0).is_err());
        // NaN temperature falls back cleanly to greedy (token 0)
        assert_eq!(
            verify_draft_logits(&logits_arr, &[1], f32::NAN)?.emitted[0],
            0
        );

        // Deterministic draft `q(1) = 1` verified at temperature = 1.0 must still yield exact `p_true`.
        let trials = 2500usize;
        let mut counts = [0usize; 4];
        for _ in 0..trials {
            let out = verify_draft_logits(&logits_arr, &[1], 1.0)?;
            counts[out.emitted[0] as usize] += 1;
        }
        for i in 0..4 {
            let emp = counts[i] as f64 / trials as f64;
            let err = (emp - p_true[i]).abs();
            assert!(
                err < 0.04,
                "token {i} empirical={emp:.3} vs true={:.3} (err={err:.3})",
                p_true[i]
            );
        }
        Ok(())
    }

    #[test]
    fn verify_proposal_logits_never_emits_zero_prob_tokens_with_gap_before_override() -> Result<()>
    {
        // Token 0 has tiny mass, tokens 1..99 have -inf (exact 0 probability), token 100 has
        // almost all mass and is proposed with q=1.0. Residual sampling must NEVER emit 1..=99.
        let mut row0 = vec![f32::NEG_INFINITY; 128];
        row0[0] = -9.0;
        row0[100] = 0.0;
        let row1 = vec![0.0f32; 128];
        let mut flat = Vec::with_capacity(256);
        flat.extend_from_slice(&row0);
        flat.extend_from_slice(&row1);
        let logits_arr = Array::from_slice(&flat, &[1, 2, 128]);

        let proposal = DraftProposal {
            tokens: vec![100],
            stochastic: Some(StochasticDraft {
                candidates: vec![vec![100]],
                probs: vec![vec![1.0]],
                chosen_probs: vec![1.0],
            }),
        };
        for _ in 0..500 {
            let out = verify_proposal_logits(&logits_arr, &proposal, 1.0)?;
            let tok = out.emitted[0];
            assert!(
                tok == 0 || tok == 100,
                "emitted impossible zero-probability token {tok}"
            );
        }
        Ok(())
    }
}
