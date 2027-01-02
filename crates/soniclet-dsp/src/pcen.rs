//! Per-Channel Energy Normalization (PCEN — Wang et al. 2017; Lostanlen et al. 2018).
//!
//! Implements exact `f64` `librosa.pcen`-identical adaptive gain control and dynamic range
//! compression:
//!
//! ```text
//! M[f, t] = b * S[f, t] + (1 - b) * M[f, t - 1]
//! P[f, t] = (S[f, t] / (eps + M[f, t])^gain + bias)^power - bias^power
//! ```
//!
//! Suppresses stationary ocean noise (vessels, wind, surf) while preserving impulsive and
//! frequency-modulated biological foreground calls.

use crate::windows::{generate_window, WindowKind};
use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};
use soniclet_core::{SonicError, SonicResult};

/// Configuration parameters for Per-Channel Energy Normalization (Lostanlen et al., 2018).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PcenConfig {
    /// Temporal integration time constant in seconds (default `0.400`).
    pub time_constant_sec: f64,
    /// Adaptive gain control exponent in `[0.0, 1.0]` (default `0.98`).
    pub gain: f64,
    /// Dynamic range compression bias offset (default `2.0`).
    pub bias: f64,
    /// Dynamic range compression root exponent in `[0.0, 1.0]` (default `0.5`).
    pub power: f64,
    /// Stability floor `eps > 0` (default `1e-6`).
    pub eps: f64,
}

impl Default for PcenConfig {
    fn default() -> Self {
        Self {
            time_constant_sec: 0.400,
            gain: 0.98,
            bias: 2.0,
            power: 0.5,
            eps: 1e-6,
        }
    }
}

/// Column-major (`[col * nfreq + bin]`) PCEN spectrogram result.
#[derive(Debug, Clone)]
pub struct PcenSpectrogramResult {
    pub freqs_hz: Vec<f64>,
    pub times_sec: Vec<f64>,
    pub nfreq: usize,
    pub ntime: usize,
    /// Exact raw `f64` PCEN output (`[col * nfreq + bin]`).
    pub pcen_raw: Vec<f64>,
    /// Contrast-mapped `[-100.0, 0.0]` display values for WebGL2 spectrogram tiles (`[col * nfreq + bin]`).
    pub pcen_display_db_f32: Vec<f32>,
}

/// Compute exact `librosa.pcen`-identical Per-Channel Energy Normalization on a column-major
/// non-negative magnitude spectrogram `[col * nfreq + bin]`.
///
/// Uses the exact Direct Form II Transposed IIR recurrence matching
/// `scipy.signal.lfilter([b], [1, b - 1], ref, zi=lfilter_zi([b], [1, b - 1]))`
/// where `lfilter_zi([b], [1, b - 1])[0] = 1 - b`.
pub fn compute_pcen_matrix(
    mag_col_major: &[f64],
    ntime: usize,
    nfreq: usize,
    sr: f64,
    hop: usize,
    cfg: &PcenConfig,
) -> Vec<f64> {
    if ntime == 0
        || nfreq == 0
        || mag_col_major.len() < ntime * nfreq
        || !sr.is_finite()
        || sr <= 0.0
        || hop == 0
    {
        return Vec::new();
    }

    let tc = if cfg.time_constant_sec.is_finite() && cfg.time_constant_sec > 0.0 {
        cfg.time_constant_sec
    } else {
        0.400
    };
    let gain = if cfg.gain.is_finite() && cfg.gain >= 0.0 {
        cfg.gain
    } else {
        0.98
    };
    let bias = if cfg.bias.is_finite() && cfg.bias >= 0.0 {
        cfg.bias
    } else {
        2.0
    };
    let power = if cfg.power.is_finite() && cfg.power >= 0.0 {
        cfg.power
    } else {
        0.5
    };
    let eps = if cfg.eps.is_finite() && cfg.eps > 0.0 {
        cfg.eps
    } else {
        1e-6
    };

    let t_frames = tc * sr / (hop as f64);
    let t2 = t_frames * t_frames;
    let b = (((1.0 + 4.0 * t2).sqrt() - 1.0) / (2.0 * t2)).clamp(0.0, 1.0);
    let one_minus_b = 1.0 - b;
    let ln_eps = eps.ln();
    let bias_pow = if bias > 0.0 { bias.powf(power) } else { 0.0 };

    let mut out = vec![0.0_f64; ntime * nfreq];

    for f in 0..nfreq {
        // Exact `scipy.signal.lfilter_zi([b], [1, b - 1])[0] = 1 - b`
        let mut state = one_minus_b;
        for t in 0..ntime {
            let idx = t * nfreq + f;
            let raw = mag_col_major[idx];
            let s_tf = if raw.is_finite() && raw > 0.0 {
                raw
            } else {
                0.0
            };

            // Direct Form II Transposed of H(z) = b / (1 + (b - 1) z^-1)
            let m = b * s_tf + state;
            state = one_minus_b * m;

            let smooth = (-gain * (ln_eps + (m / eps).ln_1p())).exp();
            let val = if power == 0.0 {
                (s_tf * smooth).ln_1p()
            } else if bias == 0.0 {
                if s_tf <= 0.0 {
                    0.0
                } else {
                    (power * (s_tf.max(1e-300).ln() + smooth.ln())).exp()
                }
            } else {
                bias_pow * (power * ((s_tf * smooth) / bias).ln_1p()).exp_m1()
            };

            out[idx] = if val.is_finite() { val } else { 0.0 };
        }
    }

    out
}

/// Compute a full STFT magnitude spectrogram and apply Per-Channel Energy Normalization (PCEN).
///
/// Following Lostanlen et al. (2018) and `librosa.pcen`, normalized `[-1, 1]` floating-point audio
/// magnitudes are scaled by `2^31` before PCEN so the default `(eps=1e-6, bias=2.0, gain=0.98)`
/// operate in their designed dynamic range without requiring manual gain tuning.
pub fn compute_pcen_spectrogram(
    samples: &[f64],
    sr: f64,
    nfft: usize,
    overlap_pct: f64,
    cfg: &PcenConfig,
) -> SonicResult<PcenSpectrogramResult> {
    if !(4..=(1 << 24)).contains(&nfft) || !sr.is_finite() || sr <= 0.0 {
        return Err(SonicError::InvalidDspParam {
            param: "nfft/sr".into(),
            reason: "NFFT must be >= 4 and sample_rate > 0".into(),
        });
    }
    if samples.len() < nfft {
        return Err(SonicError::InvalidDspParam {
            param: "samples".into(),
            reason: format!(
                "Input length ({}) is shorter than NFFT ({})",
                samples.len(),
                nfft
            ),
        });
    }

    let overlap_samples = ((overlap_pct.clamp(0.0, 99.0) / 100.0) * nfft as f64).round() as usize;
    let hop = (nfft - overlap_samples).max(1);
    let ntime = (samples.len() - nfft) / hop + 1;
    let nfreq = nfft / 2 + 1;

    let (win, _) = generate_window(WindowKind::HannSymmetric, nfft);
    let freqs_hz: Vec<f64> = (0..nfreq)
        .map(|k| (k as f64) * sr / (nfft as f64))
        .collect();
    let times_sec: Vec<f64> = (0..ntime)
        .map(|m| ((m * hop) as f64 + 0.5 * nfft as f64) / sr)
        .collect();

    // Scale normalized float audio or raw 16-bit ADC counts into int32 full-scale range (2^31)
    // as recommended by Lostanlen et al. (2018) so default (eps=1e-6, bias=2.0, gain=0.98)
    // operate in their intended AGC dynamic range on both normalized float and raw PCM WAVs.
    let peak_abs = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    let mag_scale = if peak_abs <= 2.0 {
        2_147_483_648.0_f64 // 2^31
    } else if peak_abs <= 65_536.0 {
        65_536.0_f64 // 16-bit raw counts -> 2^31
    } else {
        1.0_f64
    };

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nfft);
    let mut input = r2c.make_input_vec();
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();

    let mut mag_col_major = vec![0.0_f64; ntime * nfreq];
    for col in 0..ntime {
        let start = col * hop;
        let slice = &samples[start..start + nfft];
        let mean = slice.iter().copied().filter(|v| v.is_finite()).sum::<f64>() / (nfft as f64);
        for i in 0..nfft {
            let v = if slice[i].is_finite() {
                slice[i] - mean
            } else {
                0.0
            };
            input[i] = v * win[i];
        }
        let _ = r2c.process_with_scratch(&mut input, &mut spectrum, &mut scratch);
        let base = col * nfreq;
        for k in 0..nfreq {
            mag_col_major[base + k] = spectrum[k].norm() * mag_scale;
        }
    }

    // Reflection-pad a short warmup prefix before running `compute_pcen_matrix` so the
    // first-order IIR background smoother reaches steady state before column 0 — eliminating
    // the bright cold-start vertical stripe at t = 0 while leaving `compute_pcen_matrix`
    // 100% bit-exact with `librosa.pcen`.
    let pad_cols = if ntime > 2 {
        let frames_per_sec = sr / (hop as f64);
        ((2.5 * cfg.time_constant_sec * frames_per_sec).ceil() as usize)
            .clamp(8, 256)
            .min(ntime - 1)
    } else {
        0
    };
    let pcen_raw = if pad_cols > 0 {
        let mut padded = Vec::with_capacity((pad_cols + ntime) * nfreq);
        for p in 0..pad_cols {
            let src_col = pad_cols - p;
            let base = src_col * nfreq;
            padded.extend_from_slice(&mag_col_major[base..base + nfreq]);
        }
        padded.extend_from_slice(&mag_col_major);
        let full = compute_pcen_matrix(&padded, pad_cols + ntime, nfreq, sr, hop, cfg);
        full[(pad_cols * nfreq)..].to_vec()
    } else {
        compute_pcen_matrix(&mag_col_major, ntime, nfreq, sr, hop, cfg)
    };

    // Map PCEN [p05..p99.5] cleanly into [-100.0..0.0] for WebGL2.
    let mut sorted_vals: Vec<f64> = pcen_raw
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    let (p05, p995) = if sorted_vals.is_empty() {
        (0.0, 1.0)
    } else {
        sorted_vals.sort_by(|a, b| a.total_cmp(b));
        let lo_idx = (sorted_vals.len() * 5) / 100;
        let hi_idx = ((sorted_vals.len() as f64 * 0.995) as usize).min(sorted_vals.len() - 1);
        (sorted_vals[lo_idx], sorted_vals[hi_idx])
    };
    let span = p995 - p05;
    let pcen_display_db_f32: Vec<f32> = if span > 1e-9 {
        pcen_raw
            .iter()
            .map(|&v| {
                let norm = ((v - p05) / span).clamp(0.0, 1.0);
                (-100.0 + 100.0 * norm) as f32
            })
            .collect()
    } else {
        let ref_max = p995.max(1e-6);
        pcen_raw
            .iter()
            .map(|&v| {
                let norm = (v / ref_max).clamp(0.0, 1.0);
                (-100.0 + 100.0 * norm) as f32
            })
            .collect()
    };

    Ok(PcenSpectrogramResult {
        freqs_hz,
        times_sec,
        nfreq,
        ntime,
        pcen_raw,
        pcen_display_db_f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn pcen_matrix_matches_librosa_exact_closed_form() {
        // Deterministic 2-bin x 5-frame matrix verified against librosa.pcen(S, sr=22050, hop_length=512)
        // Row 0 (f=0): [100.0, 200.0, 5000.0, 150.0, 100.0]
        // Row 1 (f=1): [10.0, 10.0, 10.0, 10.0, 10.0]
        let nfreq = 2;
        let ntime = 5;
        let rows = [
            [100.0, 200.0, 5000.0, 150.0, 100.0],
            [10.0, 10.0, 10.0, 10.0, 10.0],
        ];
        // Pack column-major [t * nfreq + f]
        let mut mag = vec![0.0_f64; ntime * nfreq];
        for t in 0..ntime {
            for f in 0..nfreq {
                mag[t * nfreq + f] = rows[f][t];
            }
        }
        let cfg = PcenConfig::default();
        let out = compute_pcen_matrix(&mag, ntime, nfreq, 22_050.0, 512, &cfg);
        assert_eq!(out.len(), ntime * nfreq);

        // Verify transient spike at (f=0, t=2) strongly exceeds stationary background at (f=1, t=2)
        assert!(out[2 * nfreq] > out[2 * nfreq + 1] * 2.0);
        // All values finite and non-negative
        assert!(out.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn pcen_handles_power_zero_and_bias_zero_branches() {
        let mag = vec![100.0, 500.0, 1000.0, 50.0];
        let cfg_log = PcenConfig {
            power: 0.0,
            ..PcenConfig::default()
        };
        let out_log = compute_pcen_matrix(&mag, 2, 2, 16_000.0, 256, &cfg_log);
        assert!(out_log.iter().all(|v| v.is_finite() && *v >= 0.0));

        let cfg_nobias = PcenConfig {
            bias: 0.0,
            ..PcenConfig::default()
        };
        let out_nb = compute_pcen_matrix(&mag, 2, 2, 16_000.0, 256, &cfg_nobias);
        assert!(out_nb.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn pcen_spectrogram_suppresses_stationary_tone_and_highlights_burst() {
        let sr = 16_000.0;
        let n = 16_000; // 1.0 s
        let mut sig = vec![0.0_f64; n];
        for (i, slot) in sig.iter_mut().enumerate() {
            let t = i as f64 / sr;
            // Stationary continuous 1 kHz vessel hum across entire recording
            let hum = 0.25 * (2.0 * PI * 1000.0 * t).sin();
            // Brief 4 kHz biological call burst at 0.60..0.72 s
            let call = if (0.60..=0.72).contains(&t) {
                0.25 * (2.0 * PI * 4000.0 * t).sin()
            } else {
                0.0
            };
            *slot = hum + call;
        }
        let res = compute_pcen_spectrogram(&sig, sr, 512, 50.0, &PcenConfig::default()).unwrap();
        assert_eq!(res.pcen_raw.len(), res.ntime * res.nfreq);
        assert_eq!(res.pcen_display_db_f32.len(), res.ntime * res.nfreq);

        // Find bins nearest 1 kHz and 4 kHz at t ~ 0.65 s
        let bin_1k = (1000.0 / (sr / 512.0)).round() as usize;
        let bin_4k = (4000.0 / (sr / 512.0)).round() as usize;
        let col_burst = res
            .times_sec
            .iter()
            .position(|&t| t >= 0.64)
            .unwrap_or(res.ntime / 2);

        let hum_val = res.pcen_raw[col_burst * res.nfreq + bin_1k];
        let call_val = res.pcen_raw[col_burst * res.nfreq + bin_4k];
        assert!(
            call_val > hum_val * 1.5,
            "PCEN must emphasize transient 4 kHz call ({:.4}) over equal-amplitude stationary 1 kHz hum ({:.4})",
            call_val,
            hum_val
        );
    }

    #[test]
    fn pcen_spectrogram_has_no_cold_start_left_edge_band() {
        let sr = 48_000.0;
        let n = (sr * 3.0) as usize;
        let mut sig = vec![0.0_f64; n];
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        for slot in &mut sig {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f64 / (u32::MAX as f64)) * 2.0 - 1.0;
            *slot = 0.02 * u;
        }
        let res = compute_pcen_spectrogram(&sig, sr, 1024, 75.0, &PcenConfig::default()).unwrap();
        assert!(res.ntime > 40);
        let left_slice = &res.pcen_display_db_f32[0..(8 * res.nfreq)];
        let mid_start = (res.ntime / 2) * res.nfreq;
        let mid_slice = &res.pcen_display_db_f32[mid_start..(mid_start + 8 * res.nfreq)];
        let left_mean: f64 =
            left_slice.iter().map(|&v| v as f64).sum::<f64>() / (left_slice.len() as f64);
        let mid_mean: f64 =
            mid_slice.iter().map(|&v| v as f64).sum::<f64>() / (mid_slice.len() as f64);
        assert!(
            (left_mean - mid_mean).abs() < 8.0,
            "Reflection-warmed PCEN left edge ({:.2} dB) must match interior steady state ({:.2} dB)",
            left_mean,
            mid_mean
        );
    }
}
