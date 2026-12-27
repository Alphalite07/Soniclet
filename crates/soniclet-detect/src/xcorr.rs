use crate::types::DetectionEvent;
use soniclet_dsp::SpectrogramResult;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Raven Pro / Bioacoustics-Suite 2D Spectrogram Cross-Correlation (Template Matching) config.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateMatchConfig {
    /// Minimum normalized correlation score in `(0.0, 1.0]` (typically 0.55–0.85).
    pub min_score: f64,
    /// Minimum separation between non-maximum suppressed hits (seconds).
    pub min_separation_sec: f64,
    pub label: String,
}

impl Default for TemplateMatchConfig {
    fn default() -> Self {
        Self {
            min_score: 0.65,
            min_separation_sec: 0.25,
            label: "Template_Match".into(),
        }
    }
}

/// Slide a 2D dB spectrogram template (`tpl_cols x tpl_bins`, column-major) over `target`
/// within frequency bin slice `[k_lo .. k_lo + tpl_bins)` using exact Zero-Mean Normalized Cross-Correlation (`ZNCC`).
pub fn run_template_match(
    target: &SpectrogramResult,
    k_lo: usize,
    tpl_cols: usize,
    tpl_bins: usize,
    template_db: &[f32],
    cfg: &TemplateMatchConfig,
) -> Vec<DetectionEvent> {
    if tpl_cols == 0
        || tpl_bins == 0
        || tpl_cols.checked_mul(tpl_bins) != Some(template_db.len())
        || target.ntime < tpl_cols
        || k_lo
            .checked_add(tpl_bins)
            .is_none_or(|end| end > target.nfreq)
        || target.freqs_hz.len() < target.nfreq
        || target.times_sec.len() < target.ntime
        || target.psd_db_f32.len() < target.ntime.saturating_mul(target.nfreq)
        || !cfg.min_score.is_finite()
        || cfg.min_score <= 0.0
        || cfg.min_score > 1.0
        || !cfg.min_separation_sec.is_finite()
        || cfg.min_separation_sec < 0.0
        || template_db.iter().any(|v| !v.is_finite())
    {
        return Vec::new();
    }

    let n_elem = template_db.len() as f64;
    let tpl_mean: f64 = template_db.iter().map(|&v| v as f64).sum::<f64>() / n_elem;
    let tpl_zm: Vec<f64> = template_db.iter().map(|&v| v as f64 - tpl_mean).collect();
    let tpl_norm = tpl_zm.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if tpl_norm < 1e-12 {
        return Vec::new();
    }

    let max_pos = target.ntime - tpl_cols + 1;
    #[cfg(not(target_arch = "wasm32"))]
    let pos_iter = (0..max_pos).into_par_iter();
    #[cfg(target_arch = "wasm32")]
    let pos_iter = 0..max_pos;
    let scores: Vec<f64> = pos_iter
        .map(|t0| {
            let mut patch_vals = Vec::with_capacity(template_db.len());
            let mut patch_sum = 0.0;
            let mut patch_max = f64::NEG_INFINITY;
            for c in 0..tpl_cols {
                let base = (t0 + c) * target.nfreq + k_lo;
                for b in 0..tpl_bins {
                    let v = target.psd_db_f32[base + b] as f64;
                    patch_vals.push(v);
                    patch_sum += v;
                    if v > patch_max {
                        patch_max = v;
                    }
                }
            }
            let patch_mean = patch_sum / n_elem;

            let mut dot = 0.0;
            let mut patch_sq = 0.0;
            for (idx, &raw_v) in patch_vals.iter().enumerate() {
                let v = raw_v - patch_mean;
                dot += v * tpl_zm[idx];
                patch_sq += v * v;
            }
            let patch_std = (patch_sq / n_elem).sqrt();
            if patch_std < 2.5 {
                return 0.0;
            }
            patch_vals.sort_by(|a, b| a.total_cmp(b));
            let patch_median = patch_vals[patch_vals.len() / 2];
            if (patch_max - patch_median) < 5.0 {
                return 0.0;
            }
            let denom = tpl_norm * patch_sq.sqrt();
            if denom > 1e-12 {
                (dot / denom).clamp(-1.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();

    // Non-maximum suppression over local correlation peaks (greedy descending score)
    let mut candidates: Vec<(usize, f64)> = scores
        .iter()
        .enumerate()
        .filter(|&(i, &s)| {
            s >= cfg.min_score
                && (i == 0 || s >= scores[i - 1])
                && (i + 1 >= scores.len() || s >= scores[i + 1])
        })
        .map(|(i, &s)| (i, s))
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let dt = if target.times_sec.len() > 1 {
        target.times_sec[1] - target.times_sec[0]
    } else {
        0.01
    };
    if !dt.is_finite() || dt <= 0.0 {
        return Vec::new();
    }
    // Peak frequency from the template's loudest bin, not the band midpoint.
    let peak_bin = template_db
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i % tpl_bins)
        .unwrap_or(0);
    let peak_hz = target.freqs_hz[k_lo + peak_bin];
    let dur = (tpl_cols as f64) * dt;
    let low_hz = target.freqs_hz[k_lo];
    let high_hz = target.freqs_hz[k_lo + tpl_bins - 1];

    let mut accepted: Vec<(f64, f64)> = Vec::new(); // (start_sec, score)
    for (idx, score) in candidates {
        let start = target.times_sec[idx];
        let too_close = accepted
            .iter()
            .any(|&(prev, _)| (start - prev).abs() < cfg.min_separation_sec);
        if !too_close {
            accepted.push((start, score));
        }
    }
    accepted.sort_by(|a, b| a.0.total_cmp(&b.0));

    accepted
        .into_iter()
        .map(|(start_sec, score)| DetectionEvent {
            start_sec,
            end_sec: start_sec + dur,
            low_freq_hz: low_hz,
            high_freq_hz: high_hz,
            peak_freq_hz: Some(peak_hz),
            snr_db: score * 20.0,
            confidence: score,
            label: cfg.label.clone(),
            detector: "SpectrogramXCorr".into(),
            notes: format!("ZNCC={:.3}", score),
        })
        .collect()
}

#[cfg(test)]
mod xcorr_tests {
    use super::*;
    use crate::pamguard::generate_fish_chorus_template;
    use soniclet_core::{CalibrationMode, SampleRepresentation};
    use soniclet_dsp::{compute_spectrogram, SpectrogramConfig, WindowKind};
    use std::f64::consts::PI;

    #[test]
    fn template_match_rejects_flat_noise_and_out_of_band_tone_while_matching_fish_grunts() {
        let sr = 4_000.0;
        let n = (sr * 6.0) as usize;
        let cfg = SpectrogramConfig {
            nfft: 256,
            overlap_pct: 50.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        };

        // 1. Flat/low-contrast out-of-band tone (1500 Hz, outside 100-450 Hz fish band)
        let mut oob = vec![0.0f64; n];
        let mut rng: u64 = 777;
        for (i, s) in oob.iter_mut().enumerate() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.002;
            *s = noise + 0.5 * (2.0 * PI * 1500.0 * i as f64 / sr).sin();
        }
        let spec_oob = compute_spectrogram(
            &oob,
            sr,
            &cfg,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .unwrap();
        let dt = spec_oob.times_sec[1] - spec_oob.times_sec[0];
        let (k_lo, cols, bins, tpl) =
            generate_fish_chorus_template(&spec_oob.freqs_hz, dt).unwrap();
        let oob_hits = run_template_match(
            &spec_oob,
            k_lo,
            cols,
            bins,
            &tpl,
            &TemplateMatchConfig {
                min_score: 0.45,
                min_separation_sec: 0.25,
                label: "Fish_Chorus_XCorr".into(),
            },
        );
        assert!(
            oob_hits.is_empty(),
            "Out-of-band 1500 Hz tone must produce 0 fish XCorr FPs, got {}",
            oob_hits.len()
        );

        // 2. 4 clean 250 Hz fish grunts
        let mut fish = vec![0.0f64; n];
        for (i, s) in fish.iter_mut().enumerate() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.01;
            let t = i as f64 / sr;
            let mut g = 0.0;
            for &tc in &[1.0, 2.2, 3.4, 4.6] {
                let u = (t - tc) / 0.12;
                let env = (-0.5 * u * u).exp();
                g += 0.5 * env * (2.0 * PI * 250.0 * t).sin();
            }
            *s = noise + g;
        }
        let spec_fish = compute_spectrogram(
            &fish,
            sr,
            &cfg,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .unwrap();
        let fish_hits = run_template_match(
            &spec_fish,
            k_lo,
            cols,
            bins,
            &tpl,
            &TemplateMatchConfig {
                min_score: 0.45,
                min_separation_sec: 0.5,
                label: "Fish_Chorus_XCorr".into(),
            },
        );
        assert_eq!(
            fish_hits.len(),
            4,
            "Expected 4 matched 250 Hz fish grunts, got {}",
            fish_hits.len()
        );
    }
}
