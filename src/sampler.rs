//! Reproducible token sampling with greedy decoding, temperature scaling, top-K,
//! top-P nucleus filtering, and llama.cpp-compatible repetition penalty.

use std::cmp::Ordering;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::error::{GgufError, Result};

/// Configuration for [`Sampler`].
#[derive(Debug, Clone, PartialEq)]
pub struct SamplerConfig {
    /// Sampling temperature. Any finite value `<= 0.0` selects deterministic greedy argmax.
    pub temp: f32,
    /// Top-K truncation cutoff (`0` disables top-K filtering).
    pub top_k: usize,
    /// Top-P nucleus probability threshold in `(0.0, 1.0]` (`1.0` disables nucleus filtering).
    pub top_p: f32,
    /// Repetition penalty factor (`1.0` disables penalty; `> 1.0` penalizes repeated tokens).
    pub repeat_penalty: f32,
    /// Trailing window length of recent tokens penalized (`0` disables penalty).
    pub repeat_last_n: usize,
    /// Deterministic RNG seed for [`ChaCha8Rng`].
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temp: 0.0,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            seed: 42,
        }
    }
}

impl SamplerConfig {
    /// Pure greedy decoding configuration with repetition penalty disabled.
    pub const fn greedy() -> Self {
        Self {
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 42,
        }
    }

    /// Validates all sampling hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if !self.temp.is_finite() {
            return Err(GgufError::InvalidArgument(format!(
                "sampler temp must be finite, got {}",
                self.temp
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(GgufError::InvalidArgument(format!(
                "sampler top_p must be finite and in (0.0, 1.0], got {}",
                self.top_p
            )));
        }
        if !self.repeat_penalty.is_finite() || self.repeat_penalty <= 0.0 {
            return Err(GgufError::InvalidArgument(format!(
                "sampler repeat_penalty must be finite and positive, got {}",
                self.repeat_penalty
            )));
        }
        Ok(())
    }
}

/// Applies llama.cpp-compatible repetition penalty in-place over the trailing `repeat_last_n`
/// unique tokens in `recent_tokens`.
///
/// For each unique token present in the recent window:
/// - Positive logits (`> 0.0`) are divided by `repeat_penalty`.
/// - Non-positive logits (`<= 0.0`) are multiplied by `repeat_penalty`.
///
/// Out-of-range token IDs in `recent_tokens` are safely ignored.
pub fn apply_repeat_penalty(
    logits: &mut [f32],
    recent_tokens: &[usize],
    repeat_penalty: f32,
    repeat_last_n: usize,
) -> Result<()> {
    if !repeat_penalty.is_finite() || repeat_penalty <= 0.0 {
        return Err(GgufError::InvalidArgument(format!(
            "repeat_penalty must be finite and positive, got {repeat_penalty}"
        )));
    }
    if repeat_last_n == 0 || repeat_penalty == 1.0 || recent_tokens.is_empty() || logits.is_empty()
    {
        return Ok(());
    }

    let start = recent_tokens.len().saturating_sub(repeat_last_n);
    let mut unique: Vec<usize> = recent_tokens[start..]
        .iter()
        .copied()
        .filter(|&id| id < logits.len())
        .collect();
    unique.sort_unstable();
    unique.dedup();

    for id in unique {
        penalize_logit(&mut logits[id], repeat_penalty);
    }
    Ok(())
}

/// Deterministic greedy argmax with lowest-index tie-breaking.
///
/// Ignores `NaN` entries; returns an error if `logits` is empty or every entry is `NaN`.
pub fn argmax_greedy(logits: &[f32]) -> Result<usize> {
    if logits.is_empty() {
        return Err(GgufError::InvalidArgument(
            "cannot sample from empty logits".to_string(),
        ));
    }

    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_nan() {
            continue;
        }
        if best_idx.is_none() || val > best_val {
            best_idx = Some(idx);
            best_val = val;
        }
    }

    best_idx.ok_or_else(|| GgufError::Inference("cannot sample: all logits are NaN".to_string()))
}

#[inline]
fn penalize_logit(logit: &mut f32, repeat_penalty: f32) {
    if *logit > 0.0 {
        *logit /= repeat_penalty;
    } else {
        *logit *= repeat_penalty;
    }
}

fn try_vec_with_capacity<T>(label: &str, cap: usize) -> Result<Vec<T>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(cap).map_err(|err| {
        GgufError::BoundsOverflow(format!(
            "sampler buffer '{label}' allocation failed (capacity {cap}): {err}"
        ))
    })?;
    Ok(buf)
}

/// Stateful, reproducible token sampler powered by [`ChaCha8Rng`].
///
/// Reuses internal scratch buffers across calls to avoid steady-state per-token allocations.
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplerConfig,
    rng: ChaCha8Rng,
    work_logits: Vec<f32>,
    penalty_tokens: Vec<usize>,
    candidates: Vec<(usize, f32)>,
    probs: Vec<(usize, f64)>,
}

impl Sampler {
    /// Creates a new validated sampler seeded from `config.seed`.
    pub fn new(config: SamplerConfig) -> Result<Self> {
        config.validate()?;
        let rng = ChaCha8Rng::seed_from_u64(config.seed);
        Ok(Self {
            config,
            rng,
            work_logits: Vec::new(),
            penalty_tokens: Vec::new(),
            candidates: Vec::new(),
            probs: Vec::new(),
        })
    }

    /// Creates a new validated sampler with pre-allocated scratch buffers sized for `vocab_size`
    /// so even the very first [`Self::sample`] call performs zero heap allocations (when
    /// `repeat_last_n <= 4096`).
    pub fn with_capacity(config: SamplerConfig, vocab_size: usize) -> Result<Self> {
        config.validate()?;
        let rng = ChaCha8Rng::seed_from_u64(config.seed);
        let (candidates_cap, probs_cap) = if config.temp <= 0.0 {
            (0, 0)
        } else {
            let probs_cap = if config.top_k > 0 {
                config.top_k.min(vocab_size)
            } else {
                vocab_size
            };
            (vocab_size, probs_cap)
        };
        let penalty_cap = if config.repeat_penalty != 1.0 {
            config.repeat_last_n.min(4096)
        } else {
            0
        };
        Ok(Self {
            config,
            rng,
            work_logits: try_vec_with_capacity("work_logits", vocab_size)?,
            penalty_tokens: try_vec_with_capacity("penalty_tokens", penalty_cap)?,
            candidates: try_vec_with_capacity("candidates", candidates_cap)?,
            probs: try_vec_with_capacity("probs", probs_cap)?,
        })
    }

    /// Returns the sampler configuration.
    pub const fn config(&self) -> &SamplerConfig {
        &self.config
    }

    /// Resets the internal RNG stream to a deterministic `seed`.
    pub fn reseed(&mut self, seed: u64) {
        self.config.seed = seed;
        self.rng = ChaCha8Rng::seed_from_u64(seed);
    }

    /// Samples the next token ID from `logits` given previously seen `recent_tokens`.
    ///
    /// Does not mutate the caller's `logits` slice. Pipeline order:
    /// 1. Repetition penalty over the trailing `repeat_last_n` unique tokens.
    /// 2. If `temp <= 0.0`, deterministic argmax with lowest-index tie-breaking.
    /// 3. Top-K truncation (`top_k > 0`) with lowest-index tie-breaking.
    /// 4. Numerically stable temperature-scaled softmax in `f64`.
    /// 5. Top-P nucleus truncation (`top_p < 1.0`) and re-normalization.
    /// 6. Deterministic categorical draw from [`ChaCha8Rng`].
    pub fn sample(&mut self, logits: &[f32], recent_tokens: &[usize]) -> Result<usize> {
        if logits.is_empty() {
            return Err(GgufError::InvalidArgument(
                "cannot sample from empty logits".to_string(),
            ));
        }

        // 1. Copy logits into reusable buffer and apply deduplicated repeat penalty.
        self.work_logits.clear();
        self.work_logits.extend_from_slice(logits);
        self.apply_penalty_in_work_buf(recent_tokens);

        // 2. Greedy decoding path.
        if self.config.temp <= 0.0 {
            return argmax_greedy(&self.work_logits);
        }

        // 3. Gather finite/infinite (non-NaN) candidates and rank descending.
        self.candidates.clear();
        for (idx, &val) in self.work_logits.iter().enumerate() {
            if !val.is_nan() {
                self.candidates.push((idx, val));
            }
        }
        if self.candidates.is_empty() {
            return Err(GgufError::Inference(
                "cannot sample: all logits are NaN".to_string(),
            ));
        }

        // All NaN values were filtered out above, so `partial_cmp` treats `-0.0` and `+0.0`
        // as equal (matching `argmax_greedy`) and breaks ties deterministically by lowest index.
        let cmp = |a: &(usize, f32), b: &(usize, f32)| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        };
        if self.config.top_k > 0 && self.config.top_k < self.candidates.len() {
            let k = self.config.top_k;
            self.candidates.select_nth_unstable_by(k - 1, cmp);
            self.candidates.truncate(k);
            // `cmp` defines a strict total order (unique token indices), so unstable sort is
            // 100% deterministic and avoids heap allocations.
            self.candidates.sort_unstable_by(cmp);
        } else {
            self.candidates.sort_unstable_by(cmp);
        }

        // 4. Temperature-scaled unnormalized softmax weights in f64 (subtract max before dividing
        //    by temp). Keeping weights unnormalized until after Top-P avoids `1 / sum` rounding
        //    bias at exact dyadic nucleus cutoffs and eliminates a redundant normalization pass.
        self.probs.clear();
        let max_logit = self.candidates[0].1;
        let mut weight_sum = if max_logit == f32::INFINITY {
            let inf_count = self
                .candidates
                .iter()
                .take_while(|(_, v)| *v == f32::INFINITY)
                .count();
            for &(idx, _) in &self.candidates[..inf_count] {
                self.probs.push((idx, 1.0_f64));
            }
            inf_count as f64
        } else if max_logit == f32::NEG_INFINITY {
            for &(idx, _) in &self.candidates {
                self.probs.push((idx, 1.0_f64));
            }
            self.candidates.len() as f64
        } else {
            let max_f64 = f64::from(max_logit);
            let temp_f64 = f64::from(self.config.temp);
            for &(idx, logit) in &self.candidates {
                let w = ((f64::from(logit) - max_f64) / temp_f64).exp();
                if w == 0.0 {
                    // `candidates` is sorted descending, so all remaining entries also underflow
                    // (or are `-inf`) and must never enter the sampling support.
                    break;
                }
                self.probs.push((idx, w));
            }
            // Sum smallest-to-largest to avoid absorbing long-tail probabilities into the top token.
            self.probs.iter().rev().map(|&(_, w)| w).sum()
        };

        // 5. Top-P nucleus filtering (always retain at least the highest-probability token).
        if self.config.top_p < 1.0 && self.probs.len() > 1 {
            let threshold = f64::from(self.config.top_p) * weight_sum;
            let mut cumsum = 0.0_f64;
            let mut keep = 0usize;
            for &(_, w) in &self.probs {
                cumsum += w;
                keep += 1;
                if cumsum >= threshold {
                    break;
                }
            }
            let keep = keep.max(1);
            if keep < self.probs.len() {
                self.probs.truncate(keep);
                weight_sum = self.probs.iter().rev().map(|&(_, w)| w).sum();
            }
        }

        // Normalize retained probabilities once and strip any post-division underflows.
        let inv_sum = 1.0_f64 / weight_sum;
        for (_, p) in &mut self.probs {
            *p *= inv_sum;
        }
        while self.probs.len() > 1 && self.probs.last().is_some_and(|&(_, p)| p == 0.0) {
            self.probs.pop();
        }

        // 6. Categorical draw from ChaCha8Rng.
        // Scale `r in [0, 1)` by the exact forward-order sum so CDF rounding drift cannot fall
        // through to a zero-probability tail token.
        let total_p: f64 = self.probs.iter().map(|&(_, p)| p).sum();
        let target = self.rng.gen::<f64>() * total_p;
        let mut cdf = 0.0_f64;
        for &(idx, p) in &self.probs {
            cdf += p;
            if target < cdf {
                return Ok(idx);
            }
        }

        Ok(self.probs.last().map_or(0, |&(idx, _)| idx))
    }

    fn apply_penalty_in_work_buf(&mut self, recent_tokens: &[usize]) {
        if self.config.repeat_last_n == 0
            || self.config.repeat_penalty == 1.0
            || recent_tokens.is_empty()
        {
            return;
        }
        let start = recent_tokens
            .len()
            .saturating_sub(self.config.repeat_last_n);
        let vocab_len = self.work_logits.len();
        self.penalty_tokens.clear();
        for &id in &recent_tokens[start..] {
            if id < vocab_len {
                self.penalty_tokens.push(id);
            }
        }
        self.penalty_tokens.sort_unstable();
        self.penalty_tokens.dedup();
        let penalty = self.config.repeat_penalty;
        for &id in &self.penalty_tokens {
            penalize_logit(&mut self.work_logits[id], penalty);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_decoding_picks_argmax_with_lowest_index_tie_breaking() {
        let mut sampler = Sampler::new(SamplerConfig::greedy()).unwrap();
        assert_eq!(sampler.sample(&[1.0, 3.0, 2.0, 3.0], &[]).unwrap(), 1);
        assert_eq!(sampler.sample(&[-5.0, -5.0, -5.0], &[]).unwrap(), 0);
        assert_eq!(
            sampler
                .sample(&[f32::NEG_INFINITY, f32::NEG_INFINITY], &[])
                .unwrap(),
            0
        );
        assert_eq!(
            sampler
                .sample(&[f32::NAN, 1.0, f32::NAN, 1.0], &[])
                .unwrap(),
            1
        );

        // Negative temperature also selects greedy mode.
        let mut neg_temp = Sampler::new(SamplerConfig {
            temp: -0.5,
            ..SamplerConfig::greedy()
        })
        .unwrap();
        assert_eq!(neg_temp.sample(&[0.2, 0.9, 0.9], &[]).unwrap(), 1);
    }

    #[test]
    fn repeat_penalty_divides_positive_and_multiplies_negative_once_per_unique_token() {
        let mut logits = [4.0_f32, -2.0, 0.0, 3.0, -1.0];
        // Token 0 appears twice in window, token 1 once, token 3 is outside window (last_n=3),
        // token 99 is out of range.
        let history = [3, 0, 1, 0, 99];
        apply_repeat_penalty(&mut logits, &history, 2.0, 4).unwrap();

        assert_eq!(logits[0], 2.0); // 4.0 / 2.0 (applied once, not twice)
        assert_eq!(logits[1], -4.0); // -2.0 * 2.0
        assert_eq!(logits[2], 0.0); // untouched
        assert_eq!(logits[3], 3.0); // outside trailing window of 4 -> untouched
        assert_eq!(logits[4], -1.0); // untouched
    }

    #[test]
    fn seeded_sampling_is_reproducible_and_respects_top_k_and_top_p() {
        let logits = [0.1_f32, 5.0, 4.5, 4.0, -10.0, -10.0, -10.0, -10.0];

        // Same seed -> identical sequence.
        let cfg = SamplerConfig {
            temp: 0.8,
            top_k: 3,
            top_p: 0.95,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 1337,
        };
        let mut s1 = Sampler::new(cfg.clone()).unwrap();
        let mut s2 = Sampler::new(cfg).unwrap();
        let seq1: Vec<usize> = (0..64).map(|_| s1.sample(&logits, &[]).unwrap()).collect();
        let seq2: Vec<usize> = (0..64).map(|_| s2.sample(&logits, &[]).unwrap()).collect();
        assert_eq!(seq1, seq2);

        // Top-K = 3 only permits {1, 2, 3}.
        assert!(seq1.iter().all(|&tok| matches!(tok, 1..=3)));

        // Top-P = 0.5 with dominant logit [10.0, 0.0, 0.0] keeps only token 0.
        let mut nucleus = Sampler::new(SamplerConfig {
            temp: 1.0,
            top_k: 0,
            top_p: 0.5,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 7,
        })
        .unwrap();
        for _ in 0..32 {
            assert_eq!(nucleus.sample(&[10.0, 0.0, 0.0], &[]).unwrap(), 0);
        }

        // Tiny positive temp does not overflow to NaN.
        let mut tiny_t = Sampler::new(SamplerConfig {
            temp: 1e-30,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 99,
        })
        .unwrap();
        assert_eq!(tiny_t.sample(&[1.0, 2.0, 1.5], &[]).unwrap(), 1);
    }

    #[test]
    fn rejects_invalid_configs_empty_logits_and_all_nan() {
        for bad_cfg in [
            SamplerConfig {
                temp: f32::NAN,
                ..Default::default()
            },
            SamplerConfig {
                temp: f32::INFINITY,
                ..Default::default()
            },
            SamplerConfig {
                top_p: 0.0,
                ..Default::default()
            },
            SamplerConfig {
                top_p: 1.1,
                ..Default::default()
            },
            SamplerConfig {
                top_p: f32::NAN,
                ..Default::default()
            },
            SamplerConfig {
                repeat_penalty: 0.0,
                ..Default::default()
            },
            SamplerConfig {
                repeat_penalty: -1.0,
                ..Default::default()
            },
            SamplerConfig {
                repeat_penalty: f32::INFINITY,
                ..Default::default()
            },
        ] {
            assert!(matches!(
                Sampler::new(bad_cfg),
                Err(GgufError::InvalidArgument(_))
            ));
        }

        let mut sampler = Sampler::new(SamplerConfig {
            temp: 0.8,
            ..Default::default()
        })
        .unwrap();
        assert!(matches!(
            sampler.sample(&[], &[]),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            sampler.sample(&[f32::NAN, f32::NAN], &[]),
            Err(GgufError::Inference(_))
        ));
    }

    #[test]
    fn signed_zero_ties_zero_prob_exclusion_topk_ties_and_extreme_penalties() {
        // -0.0 and +0.0 must compare equal and pick lowest index 0 in BOTH greedy and top_k=1.
        assert_eq!(argmax_greedy(&[-0.0_f32, 0.0_f32]).unwrap(), 0);
        let mut topk1 = Sampler::with_capacity(
            SamplerConfig {
                temp: 1.0,
                top_k: 1,
                top_p: 1.0,
                repeat_penalty: 1.0,
                repeat_last_n: 0,
                seed: 1,
            },
            4,
        )
        .unwrap();
        assert_eq!(topk1.sample(&[-0.0_f32, 0.0_f32], &[]).unwrap(), 0);
        assert_eq!(topk1.sample(&[0.0_f32, -0.0_f32], &[]).unwrap(), 0);

        // Top-K boundary ties must deterministically keep the lowest indices.
        // Indices 1, 2, 3, 4 tie at 5.0; top_k=2 must keep ONLY {1, 2}.
        let mut topk_tie = Sampler::new(SamplerConfig {
            temp: 1.0,
            top_k: 2,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 42,
        })
        .unwrap();
        for _ in 0..64 {
            let tok = topk_tie
                .sample(&[1.0, 5.0, 5.0, 5.0, 5.0, 0.0], &[])
                .unwrap();
            assert!(
                tok == 1 || tok == 2,
                "top_k=2 tie boundary must keep only {{1, 2}}, got {tok}"
            );
        }

        // -inf and underflowed zero-prob tokens must be completely excluded from `self.probs`.
        let mut full = Sampler::new(SamplerConfig {
            temp: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 7,
        })
        .unwrap();
        let logits = [
            0.0_f32,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            f32::NEG_INFINITY,
            -1000.0,
            f32::NAN,
        ];
        let tok = full.sample(&logits, &[]).unwrap();
        assert!(tok < 6);
        assert_eq!(full.probs.len(), 6);
        assert!(full.probs.iter().all(|&(idx, p)| idx < 6 && p > 0.0));

        // repeat_penalty < 1.0 with f32::MAX overflows cleanly to +inf (no NaN or panic).
        let mut boost = Sampler::new(SamplerConfig {
            temp: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 0.5,
            repeat_last_n: 4,
            seed: 9,
        })
        .unwrap();
        assert_eq!(boost.sample(&[f32::MAX, 1.0], &[0]).unwrap(), 0);

        // repeat_penalty > 1.0 with -f32::MAX overflows cleanly to -inf and leaves finite token.
        let mut pen = Sampler::new(SamplerConfig {
            temp: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 2.0,
            repeat_last_n: 4,
            seed: 9,
        })
        .unwrap();
        assert_eq!(pen.sample(&[-f32::MAX, -1.0], &[0]).unwrap(), 1);
        assert_eq!(pen.sample(&[-f32::MAX], &[0]).unwrap(), 0);
    }

    #[test]
    fn top_p_exact_dyadic_cutoffs_do_not_leak_extra_tokens_on_non_power_of_two_uniforms() {
        // On uniform logits of non-power-of-two lengths (e.g. 12, 14, 20, 24, 30, 48, 60),
        // `1.0 / n` rounds down in IEEE 754 f64 so summing normalized `p` can fall 1 ULP
        // short of exact dyadic `top_p` (0.25, 0.5, 0.75) and leak an extra token.
        let cases: &[(usize, f32, usize)] = &[
            (12, 0.5, 6),
            (14, 0.5, 7),
            (20, 0.5, 10),
            (24, 0.25, 6),
            (24, 0.75, 18),
            (30, 0.5, 15),
            (48, 0.5, 24),
            (60, 0.25, 15),
            (60, 0.5, 30),
        ];

        for &(n, top_p, expected_keep) in cases {
            for &fill in &[0.0_f32, f32::INFINITY, f32::NEG_INFINITY] {
                let logits = vec![fill; n];
                let mut s = Sampler::new(SamplerConfig {
                    temp: 1.0,
                    top_k: 0,
                    top_p,
                    repeat_penalty: 1.0,
                    repeat_last_n: 0,
                    seed: 42,
                })
                .unwrap();
                for _ in 0..64 {
                    let tok = s.sample(&logits, &[]).unwrap();
                    assert!(
                        tok < expected_keep,
                        "n={n} fill={fill} top_p={top_p}: expected support 0..{expected_keep}, got tok={tok} (probs.len()={})",
                        s.probs.len()
                    );
                }
                assert_eq!(
                    s.probs.len(),
                    expected_keep,
                    "n={n} fill={fill} top_p={top_p}: expected exactly {expected_keep} retained tokens"
                );
            }
        }
    }
}
