//! Automatic Hard-Negative / Background Class Mining & Deterministic Time-Shift Jitter.
//!
//! Enables zero-leakage negative sampling (train negatives mined strictly from the train time
//! region, val negatives strictly from the val time region) with an enforced `>= 0.5 s` guard
//! buffer around every positive annotation so no call tails leak into the Background class.

use serde::{Deserialize, Serialize};

/// Strategy for mining `Background` / negative class windows from unannotated gaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum NegativeMiningMode {
    /// Do not mine background windows automatically.
    #[default]
    Off,
    /// Sample valid non-call windows uniformly across unannotated regions.
    Uniform,
    /// Score candidate non-call windows with `energy_fn` and select the highest-energy
    /// non-call distractors (e.g., snapping shrimp, boats, surf) as hard negatives.
    HardNegative,
}

impl NegativeMiningMode {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "uniform" | "random" | "bg" => Self::Uniform,
            "hard" | "hard_negative" | "hardnegative" | "hard-negative" => Self::HardNegative,
            _ => Self::Off,
        }
    }
}

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    // SplitMix64 deterministic PRNG
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_f64_unit(state: &mut u64) -> f64 {
    // Uniform in [0.0, 1.0)
    ((next_u64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Mine non-overlapping background windows strictly inside `[region_start_sec, region_end_sec]`
/// that NEVER overlap `[ann_start - guard, ann_end + guard]` for any annotation, where
/// `guard = guard_sec.max(0.5)`.
///
/// For zero-leakage temporal splitting, call once for the train region and separately for the
/// validation region using all annotations as the exclusion set.
#[allow(clippy::too_many_arguments)]
pub fn mine_background_windows(
    region_start_sec: f64,
    region_end_sec: f64,
    annotations: &[(f64, f64)],
    window_sec: f64,
    guard_sec: f64,
    target_count: usize,
    mode: NegativeMiningMode,
    seed: u64,
    energy_fn: impl Fn(f64, f64) -> f64,
) -> Vec<(f64, f64)> {
    if mode == NegativeMiningMode::Off
        || target_count == 0
        || !region_start_sec.is_finite()
        || !region_end_sec.is_finite()
        || !window_sec.is_finite()
        || window_sec <= 0.0
        || region_end_sec <= region_start_sec + window_sec
    {
        return Vec::new();
    }

    let guard = if guard_sec.is_finite() {
        guard_sec.max(0.5)
    } else {
        0.5
    };

    // Merge guarded exclusion intervals clipped to [region_start_sec, region_end_sec]
    let mut blocked: Vec<(f64, f64)> = annotations
        .iter()
        .filter(|&&(a, b)| a.is_finite() && b.is_finite())
        .map(|&(a, b)| {
            let lo = a.min(b) - guard;
            let hi = a.max(b) + guard;
            (lo.max(region_start_sec), hi.min(region_end_sec))
        })
        .filter(|&(lo, hi)| hi > lo)
        .collect();
    blocked.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(blocked.len());
    for (lo, hi) in blocked {
        if let Some(last) = merged.last_mut() {
            if lo <= last.1 {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        merged.push((lo, hi));
    }

    // Compute valid unannotated free intervals inside [region_start_sec, region_end_sec]
    let mut free_gaps: Vec<(f64, f64)> = Vec::new();
    let mut cursor = region_start_sec;
    for (blo, bhi) in merged {
        if blo > cursor + window_sec {
            free_gaps.push((cursor, blo));
        }
        cursor = cursor.max(bhi);
    }
    if region_end_sec >= cursor + window_sec {
        free_gaps.push((cursor, region_end_sec));
    }

    if free_gaps.is_empty() {
        return Vec::new();
    }

    match mode {
        NegativeMiningMode::Off => Vec::new(),
        NegativeMiningMode::Uniform => {
            // Enumerate non-overlapping tile candidates across all valid gaps
            let mut candidates: Vec<(f64, f64)> = Vec::new();
            for &(glo, ghi) in &free_gaps {
                let mut t = glo;
                while t + window_sec <= ghi + 1e-9 {
                    let end = (t + window_sec).min(ghi);
                    if end - t >= window_sec * 0.99 {
                        candidates.push((t, end));
                    }
                    t += window_sec;
                    if candidates.len() >= 10_000 {
                        break;
                    }
                }
            }
            if candidates.len() <= target_count {
                return candidates;
            }
            // Deterministic Fisher-Yates shuffle & take `target_count`
            let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
            for i in (1..candidates.len()).rev() {
                let j = (next_u64(&mut rng) as usize) % (i + 1);
                candidates.swap(i, j);
            }
            let mut chosen = candidates[..target_count].to_vec();
            chosen.sort_by(|a, b| a.0.total_cmp(&b.0));
            chosen
        }
        NegativeMiningMode::HardNegative => {
            // Enumerate half-window-strided candidates across free gaps and score with energy_fn
            let step = (window_sec * 0.5).max(0.05);
            let mut scored: Vec<(f64, f64, f64)> = Vec::new();
            for &(glo, ghi) in &free_gaps {
                let mut t = glo;
                while t + window_sec <= ghi + 1e-9 {
                    let end = (t + window_sec).min(ghi);
                    if end - t >= window_sec * 0.99 {
                        let score = energy_fn(t, end);
                        let clean_score = if score.is_finite() {
                            score
                        } else {
                            f64::NEG_INFINITY
                        };
                        scored.push((t, end, clean_score));
                    }
                    t += step;
                    if scored.len() >= 20_000 {
                        break;
                    }
                }
            }
            // Sort descending by energy score (deterministic tie-break by start time)
            scored.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.total_cmp(&b.0)));

            // Greedily pick up to `target_count` non-overlapping highest-energy windows
            let mut chosen: Vec<(f64, f64)> = Vec::with_capacity(target_count);
            for (w0, w1, _) in scored {
                if chosen.len() >= target_count {
                    break;
                }
                let overlaps = chosen
                    .iter()
                    .any(|&(c0, c1)| w0 < c1 - 1e-9 && w1 > c0 + 1e-9);
                if !overlaps {
                    chosen.push((w0, w1));
                }
            }
            chosen.sort_by(|a, b| a.0.total_cmp(&b.0));
            chosen
        }
    }
}

/// Apply deterministic random time-shift jitter up to `±max_jitter_pct` (clamped to `[0.0, 0.25]`)
/// of the selection duration while keeping `[start, end]` strictly inside `[0.0, total_duration_sec]`.
pub fn apply_time_shift_jitter(
    start_sec: f64,
    end_sec: f64,
    total_duration_sec: f64,
    max_jitter_pct: f64,
    seed: u64,
) -> (f64, f64) {
    if !start_sec.is_finite()
        || !end_sec.is_finite()
        || !total_duration_sec.is_finite()
        || total_duration_sec <= 0.0
    {
        return (0.0, 0.0);
    }
    let lo = start_sec.min(end_sec).clamp(0.0, total_duration_sec);
    let hi = start_sec.max(end_sec).clamp(lo, total_duration_sec);
    let dur = hi - lo;
    let pct = if max_jitter_pct.is_finite() {
        max_jitter_pct.clamp(0.0, 0.25)
    } else {
        0.0
    };
    if dur <= 0.0 || pct <= 0.0 || dur >= total_duration_sec {
        return (lo, hi);
    }

    let mut rng = seed ^ 0x517C_C1B7_2722_0A95;
    let u = next_f64_unit(&mut rng) * 2.0 - 1.0; // [-1.0, +1.0)
    let shift = u * dur * pct;
    let new_lo = (lo + shift).clamp(0.0, (total_duration_sec - dur).max(0.0));
    let new_hi = (new_lo + dur).min(total_duration_sec);
    (new_lo, new_hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hard_negative_mining_enforces_guard_and_picks_loudest_non_call_windows() {
        // Positive calls at [5.0, 6.0] and [15.0, 16.0] in a 30s recording.
        // Loud boat/shrimp distractor at [20.0, 24.0].
        let anns = vec![(5.0, 6.0), (15.0, 16.0)];
        let energy_fn = |a: f64, b: f64| -> f64 {
            let mid = 0.5 * (a + b);
            if (20.0..=24.0).contains(&mid) {
                100.0 // loud distractor
            } else if (10.0..=12.0).contains(&mid) {
                50.0 // moderate distractor
            } else {
                1.0 // quiet ocean
            }
        };

        let mined = mine_background_windows(
            0.0,
            30.0,
            &anns,
            1.0,
            0.2, // below minimum -> MUST enforce >= 0.5s guard!
            3,
            NegativeMiningMode::HardNegative,
            42,
            energy_fn,
        );
        assert_eq!(mined.len(), 3);
        for &(w0, w1) in &mined {
            assert!(w0 >= 0.0 && w1 <= 30.0);
            for &(a0, a1) in &anns {
                assert!(
                    w1 <= a0 - 0.5 + 1e-9 || w0 >= a1 + 0.5 - 1e-9,
                    "Mined window [{w0}, {w1}] violated 0.5s guard around [{a0}, {a1}]"
                );
            }
        }
        // All 3 top hard negatives must come from the loudest [20..24] distractor zone!
        assert!(
            mined
                .iter()
                .all(|&(w0, w1)| 0.5 * (w0 + w1) >= 19.9 && 0.5 * (w0 + w1) <= 24.1),
            "Expected hard negatives from loud [20..24] zone, got {:?}",
            mined
        );
    }

    #[test]
    fn temporal_split_mining_has_zero_leakage() {
        let anns = vec![(2.0, 3.0), (18.0, 19.0)];
        let split_t = 15.0;
        let tr = mine_background_windows(
            0.0,
            split_t,
            &anns,
            1.0,
            0.5,
            5,
            NegativeMiningMode::Uniform,
            7,
            |_, _| 1.0,
        );
        let va = mine_background_windows(
            split_t,
            30.0,
            &anns,
            1.0,
            0.5,
            5,
            NegativeMiningMode::Uniform,
            7,
            |_, _| 1.0,
        );
        assert!(!tr.is_empty() && !va.is_empty());
        assert!(tr.iter().all(|&(_, e)| e <= split_t + 1e-9));
        assert!(va.iter().all(|&(s, _)| s >= split_t - 1e-9));
    }

    #[test]
    fn time_shift_jitter_is_deterministic_bounded_and_preserves_duration() {
        let a = apply_time_shift_jitter(10.0, 12.0, 30.0, 0.25, 123);
        let b = apply_time_shift_jitter(10.0, 12.0, 30.0, 0.25, 123);
        assert_eq!(a, b);
        assert!((a.1 - a.0 - 2.0).abs() < 1e-9);
        assert!((a.0 - 10.0).abs() <= 0.5 + 1e-9);

        // Near edge clamping (never < 0 or > total_duration)
        let edge = apply_time_shift_jitter(0.05, 2.05, 2.5, 0.50, 999);
        assert!(edge.0 >= 0.0 && edge.1 <= 2.5);
        assert!((edge.1 - edge.0 - 2.0).abs() < 1e-9);
    }
}
