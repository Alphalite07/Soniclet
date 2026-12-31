//! Sperm Whale Cepstral Inter-Pulse Interval (IPI) & Acoustic Body-Length Estimator.
//!
//! References:
//! - Gordon, J. C. D. (1991). *Journal of Zoology*, 224(2), 301-314.
//! - Growcott, A., Miller, B., Sirguey, P., Slooten, E., & Dawson, S. (2011). *JASA*, 130(1), 568-574.
//! - Miller, B. S., Growcott, A., Slooten, E., & Dawson, S. M. (2013). *JASA*, 134(3), 2438-2447.

use serde::{Deserialize, Serialize};
use soniclet_core::{CalibrationMode, SampleRepresentation};
use soniclet_dsp::{compute_power_cepstrum, compute_welch_psd, SpectrogramConfig, WindowKind};

/// Result of Sperm Whale cepstral IPI & acoustic body-length estimation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpermIpiResult {
    /// Estimated Inter-Pulse Interval in milliseconds (`[1.5, 10.0]` ms, covering calves through adult bulls).
    pub ipi_ms: f64,
    /// Estimated whale body length in meters (`L = 1.258 * ipi_ms + 5.736`, Growcott et al. 2011).
    pub body_length_m: f64,
    /// Alternative Gordon (1991) quadratic body-length estimate (`4.833 + 1.453*IPI - 0.001*IPI^2`).
    #[serde(default)]
    pub gordon_body_length_m: f64,
    /// Peak-to-background prominence confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Cross-click peak consistency score in `[0.0, 1.0]` (fraction of clicks exhibiting a stable peak at `ipi_ms`).
    #[serde(default)]
    pub consistency_score: f64,
    /// Number of clicks averaged into the ensemble cepstrum.
    pub click_count: usize,
    /// Quefrency axis in milliseconds over the biological search window `[1.5, 10.0] ms`.
    pub cepstrum_quefrency_ms: Vec<f64>,
    /// Ensemble-averaged power cepstrum values over `cepstrum_quefrency_ms`.
    pub cepstrum_values: Vec<f64>,
}

/// Apply a gentle Tukey (cosine-tapered) window (`alpha = 0.2`) so early `p0` pulses are preserved
/// while edge discontinuities do not inject spurious cepstral ripples.
fn tukey_window(x: &[f64], alpha: f64) -> Vec<f64> {
    let n = x.len();
    if n <= 2 {
        return x.to_vec();
    }
    let edge = ((alpha * (n - 1) as f64) * 0.5).floor() as usize;
    let mut out = Vec::with_capacity(n);
    for (i, &v) in x.iter().enumerate() {
        let w = if edge > 0 && i < edge {
            0.5 * (1.0 - (std::f64::consts::PI * i as f64 / edge as f64).cos())
        } else if edge > 0 && i >= n - edge {
            let k = n - 1 - i;
            0.5 * (1.0 - (std::f64::consts::PI * k as f64 / edge as f64).cos())
        } else {
            1.0
        };
        out.push(v * w);
    }
    out
}

/// Estimate Sperm Whale Inter-Pulse Interval (IPI) and body length from a collection of click waveforms.
///
/// Computes Tukey-windowed power cepstra `IFFT(ln(|FFT(x)|^2 + eps))` per click, combines ensemble
/// averaging with cross-click peak consistency weighting and `2*q` harmonic support to reject
/// drifting surface-reflection echoes, locates the peak in `[1.5, 10.0] ms` with parabolic
/// sub-sample refinement, and computes both Growcott (2011) and Gordon (1991) body lengths.
pub fn estimate_sperm_whale_ipi(clicks: &[Vec<f64>], sr: f64) -> Option<SpermIpiResult> {
    if clicks.is_empty() || !sr.is_finite() || sr < 4_000.0 {
        return None;
    }
    let valid_clicks: Vec<Vec<f64>> = clicks
        .iter()
        .filter(|c| c.len() >= 16)
        .map(|c| {
            c.iter()
                .map(|&v| if v.is_finite() { v } else { 0.0 })
                .collect()
        })
        .collect();
    if valid_clicks.len() < 3 {
        return None;
    }

    // Verify snippets are impulsive clicks (crest factor >= 2.2), rejecting continuous pure tones (crest ~ 1.414)
    let mut crest_sum = 0.0_f64;
    for clk in &valid_clicks {
        let mean = clk.iter().sum::<f64>() / clk.len() as f64;
        let mut peak = 0.0_f64;
        let mut sq = 0.0_f64;
        for &v in clk {
            let dv = v - mean;
            peak = peak.max(dv.abs());
            sq += dv * dv;
        }
        let rms = (sq / clk.len() as f64).sqrt();
        if rms > 1e-12 {
            crest_sum += peak / rms;
        }
    }
    if (crest_sum / valid_clicks.len() as f64) < 2.2 {
        return None;
    }

    // Verify ensemble click spectrum is dominated by < 18 kHz sperm whale energy
    // (rejects broadband 20-45 kHz snapping shrimp cavitation spikes).
    if sr > 42_000.0 {
        let spec_nfft = 256usize;
        let mut lf_sum = 0.0_f64;
        let mut hf_sum = 0.0_f64;
        let mut counted = 0usize;
        let hf_hi = (sr * 0.48).min(45_000.0);
        for clk in &valid_clicks {
            let mut padded = vec![0.0_f64; spec_nfft];
            let take = clk.len().min(spec_nfft);
            let pk_idx = clk
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let w0 = pk_idx
                .saturating_sub(spec_nfft / 4)
                .min(clk.len().saturating_sub(take));
            padded[..take].copy_from_slice(&clk[w0..w0 + take]);
            if let Ok(w) = compute_welch_psd(
                &padded,
                sr,
                &SpectrogramConfig {
                    nfft: spec_nfft,
                    overlap_pct: 0.0,
                    window: WindowKind::HannSymmetric,
                    detrend_mean: true,
                    window_len: None,
                },
                &CalibrationMode::Uncalibrated,
                SampleRepresentation::NormalizedFullScale,
            ) {
                let mut lf_e = 0.0;
                let mut lf_c = 0usize;
                let mut hf_e = 0.0;
                let mut hf_c = 0usize;
                for (k, &f) in w.freqs_hz.iter().enumerate() {
                    if (1_500.0..=18_000.0).contains(&f) {
                        lf_e += w.psd_linear[k];
                        lf_c += 1;
                    } else if f >= 20_000.0 && f <= hf_hi {
                        hf_e += w.psd_linear[k];
                        hf_c += 1;
                    }
                }
                if lf_c > 0 && hf_c > 0 {
                    lf_sum += lf_e / lf_c as f64;
                    hf_sum += hf_e / hf_c as f64;
                    counted += 1;
                }
            }
        }
        if counted > 0 {
            let lf_hf_db = 10.0 * (lf_sum.max(1e-300) / hf_sum.max(1e-300)).log10();
            if lf_hf_db < 4.0 {
                return None;
            }
        }
    }

    // Ensure FFT is long enough to resolve up to >= 12 ms quefrency without wrap-around aliasing
    let min_samples_for_q = ((0.025 * sr).ceil() as usize).max(256);
    let max_click_len = valid_clicks.iter().map(|c| c.len()).max().unwrap_or(256);
    let nfft = max_click_len
        .max(min_samples_for_q)
        .next_power_of_two()
        .clamp(256, 32_768);

    let half_len = nfft / 2 + 1;
    let q_min = ((0.0015 * sr).floor() as usize).clamp(1, half_len.saturating_sub(2));
    let q_max = ((0.010 * sr).ceil() as usize).clamp(q_min + 1, half_len - 1);

    let mut per_click_ceps: Vec<Vec<f64>> = Vec::with_capacity(valid_clicks.len());
    let mut avg_cep = vec![0.0_f64; half_len];
    for clk in &valid_clicks {
        let win_clk = tukey_window(clk, 0.2);
        let cep = compute_power_cepstrum(&win_clk, nfft);
        for (dst, &src) in avg_cep.iter_mut().zip(cep.iter()) {
            *dst += src;
        }
        per_click_ceps.push(cep);
    }
    let inv_n = 1.0 / valid_clicks.len() as f64;
    for v in &mut avg_cep {
        *v *= inv_n;
    }

    // Per-click robust noise floor (median + MAD in [q_min..=q_max]) for cross-click consistency
    let mut click_stats: Vec<(f64, f64)> = Vec::with_capacity(per_click_ceps.len());
    for cep in &per_click_ceps {
        let mut s = cep[q_min..=q_max].to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let med = s[s.len() / 2];
        let mut adev: Vec<f64> = s.iter().map(|&v| (v - med).abs()).collect();
        adev.sort_by(|a, b| a.total_cmp(b));
        let mad = (adev[adev.len() / 2] * 1.4826).max(1e-9);
        click_stats.push((med, mad));
    }

    let tol_bins = ((0.00025 * sr).round() as usize).max(1);
    let band_len = q_max - q_min + 1;
    let mut consistency = vec![0.0_f64; band_len];
    let mut score = vec![f64::NEG_INFINITY; band_len];

    for rel in 0..band_len {
        let q = q_min + rel;
        let lo = q.saturating_sub(tol_bins).max(q_min);
        let hi = (q + tol_bins).min(q_max);
        let mut support = 0usize;
        for (cep, &(med, mad)) in per_click_ceps.iter().zip(click_stats.iter()) {
            let local_max = cep[lo..=hi]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            if (local_max - med) / mad >= 1.8 {
                support += 1;
            }
        }
        let cons = support as f64 * inv_n;
        consistency[rel] = cons;
        let harm_2q = if 2 * q < half_len {
            avg_cep[2 * q].max(0.0)
        } else {
            0.0
        };
        let base_val = avg_cep[q];
        score[rel] = base_val * (0.25 + 0.75 * cons) + 0.20 * harm_2q * cons;
    }

    let (rel_best, _) = score
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    let best_q = q_min + rel_best;
    let peak_val = avg_cep[best_q];
    let consistency_score = consistency[rel_best];

    // Parabolic sub-sample interpolation around peak quefrency bin in ensemble cepstrum
    let sub_offset = if best_q > q_min && best_q < q_max {
        let y_l = avg_cep[best_q - 1];
        let y_c = avg_cep[best_q];
        let y_r = avg_cep[best_q + 1];
        let denom = 2.0 * (y_l - 2.0 * y_c + y_r);
        if denom.abs() > 1e-12 {
            ((y_l - y_r) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let ipi_ms = ((best_q as f64 + sub_offset) / sr) * 1000.0;
    let body_length_m = 1.258 * ipi_ms + 5.736;
    let gordon_body_length_m = 4.833 + 1.453 * ipi_ms - 0.001 * ipi_ms * ipi_ms;

    // Compute peak prominence above median/MAD of search band as confidence
    let slice = &avg_cep[q_min..=q_max];
    let mut sorted = slice.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = sorted[sorted.len() / 2];
    let mut abs_dev: Vec<f64> = sorted.iter().map(|&v| (v - med).abs()).collect();
    abs_dev.sort_by(|a, b| a.total_cmp(b));
    let mad = (abs_dev[abs_dev.len() / 2] * 1.4826).max(1e-9);
    let z_score = ((peak_val - med) / mad).max(0.0);
    let confidence = (z_score / (z_score + 4.0)).clamp(0.0, 1.0);
    if z_score < 5.0 || confidence < 0.55 {
        return None;
    }

    let cepstrum_quefrency_ms: Vec<f64> = (q_min..=q_max)
        .map(|q| (q as f64 / sr) * 1000.0)
        .collect();

    Some(SpermIpiResult {
        ipi_ms,
        body_length_m,
        gordon_body_length_m,
        confidence,
        consistency_score,
        click_count: valid_clicks.len(),
        cepstrum_quefrency_ms,
        cepstrum_values: slice.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn sperm_whale_cepstral_ipi_recovers_5ms_and_body_length_accurately() {
        let sr: f64 = 96_000.0;
        let ipi_sec: f64 = 0.005; // 5.0 ms exact IPI -> L = 1.258 * 5.0 + 5.736 = 12.026 m
        let delay = (ipi_sec * sr).round() as usize; // 480 samples
        let click_len = 2048usize;

        let mut clicks = Vec::new();
        let mut rng: u64 = 999;
        for c in 0..8usize {
            let mut w = vec![0.0_f64; click_len];
            // Add slight ambient noise
            for slot in &mut w {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *slot = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.02;
            }
            // Synthesize multi-pulsed sperm whale click (p0 + p1 @ +5ms + p2 @ +10ms)
            let t0 = 200 + (c % 3) * 15;
            for (pulse_idx, &amp) in [1.0, 0.65, 0.35].iter().enumerate() {
                let p_start = t0 + pulse_idx * delay;
                for d in 0..64 {
                    if p_start + d < click_len {
                        let t = d as f64 / sr;
                        let env = (-t / 0.00018).exp();
                        w[p_start + d] += amp * env * (2.0 * PI * 8500.0 * t).sin();
                    }
                }
            }
            clicks.push(w);
        }

        let res = estimate_sperm_whale_ipi(&clicks, sr).expect("IPI estimation failed");
        let expected_l = 1.258 * 5.0 + 5.736;
        assert!(
            (res.ipi_ms - 5.0).abs() < 0.08,
            "Expected IPI ~5.0 ms, got {:.4} ms",
            res.ipi_ms
        );
        assert!(
            (res.body_length_m - expected_l).abs() < 0.1,
            "Expected body length {:.3} m, got {:.3} m",
            expected_l,
            res.body_length_m
        );
        assert_eq!(res.click_count, 8);
        assert!(res.confidence > 0.5);
    }

    #[test]
    fn sperm_whale_ipi_rejects_broadband_shrimp_and_pure_sine() {
        let sr: f64 = 96_000.0;
        let click_len = 2048usize;

        // 1. Broadband 20-45 kHz snapping-shrimp-like impulsive snaps
        let mut shrimp_clicks = Vec::new();
        let mut rng: u64 = 4242;
        for _ in 0..8usize {
            let mut w = vec![0.0_f64; click_len];
            for d in 0..16 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((rng >> 33) as f64) / (u32::MAX as f64) - 0.5;
                let t = d as f64 / sr;
                w[200 + d] = 1.0 * (-t / 0.00004).exp() * (2.0 * PI * 30_000.0 * t).sin() + 0.3 * u;
            }
            shrimp_clicks.push(w);
        }
        assert!(
            estimate_sperm_whale_ipi(&shrimp_clicks, sr).is_none(),
            "Broadband/HF snapping shrimp clicks must not yield a Sperm Whale IPI"
        );

        // 2. Pure 2 kHz continuous sine snippets (no multi-pulse echo)
        let mut sine_clicks = Vec::new();
        for _ in 0..6usize {
            let w: Vec<f64> = (0..click_len)
                .map(|i| 0.7 * (2.0 * PI * 2_000.0 * i as f64 / sr).sin())
                .collect();
            sine_clicks.push(w);
        }
        assert!(
            estimate_sperm_whale_ipi(&sine_clicks, sr).is_none(),
            "Pure 2 kHz sine wave must not yield a Sperm Whale IPI"
        );

        // 3. Stationary white noise snippets (no coherent multi-pulse echo)
        let mut noise_clicks = Vec::new();
        let mut nrng: u64 = 77777;
        for _ in 0..8usize {
            let w: Vec<f64> = (0..click_len)
                .map(|_| {
                    nrng = nrng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((nrng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.1
                })
                .collect();
            noise_clicks.push(w);
        }
        assert!(
            estimate_sperm_whale_ipi(&noise_clicks, sr).is_none(),
            "Stationary white noise must not yield a Sperm Whale IPI"
        );
    }

    #[test]
    fn sperm_whale_ipi_recovers_4_5ms_from_offset_96khz_snippets() {
        let sr: f64 = 96_000.0;
        let ipi_sec: f64 = 0.0045;
        let delay = (ipi_sec * sr).round() as usize;
        let click_len = 2400usize; // 25 ms snippet matching engine.rs
        let mut clicks = Vec::new();
        let mut rng: u64 = 1234567;
        for _ in 0..7usize {
            let mut w = vec![0.0_f64; click_len];
            for slot in &mut w {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *slot = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.03;
            }
            // Offset p0 at sample 600 (win_samps / 4) so samples 0..256 are pure background noise
            let t0 = 600usize;
            for (pulse_idx, &amp) in [1.0, 0.65, 0.35].iter().enumerate() {
                let p_start = t0 + pulse_idx * delay;
                for d in 0..80 {
                    if p_start + d < click_len {
                        let t = d as f64 / sr;
                        w[p_start + d] += amp * (-t / 0.00022).exp() * (2.0 * PI * 7500.0 * t).sin();
                    }
                }
            }
            clicks.push(w);
        }
        let res = estimate_sperm_whale_ipi(&clicks, sr)
            .expect("Offset 96 kHz sperm whale clicks must recover 4.50 ms IPI");
        assert!(
            (res.ipi_ms - 4.5).abs() < 0.15,
            "Expected IPI ~4.50 ms, got {:.4} ms",
            res.ipi_ms
        );

        // Offset broadband shrimp snap at sample 600 must STILL be rejected
        let mut shrimp = Vec::new();
        for _ in 0..7usize {
            let mut w = vec![0.0_f64; click_len];
            for d in 0..24 {
                let t = d as f64 / sr;
                w[600 + d] = (-t / 0.00004).exp() * (2.0 * PI * 32_000.0 * t).sin();
            }
            shrimp.push(w);
        }
        assert!(
            estimate_sperm_whale_ipi(&shrimp, sr).is_none(),
            "Offset broadband HF shrimp snaps must still be rejected"
        );
    }
}
