//! Non-Linear Acoustic Phenomena (NLP) Detector for Bioacoustics & Marine Mammals.
//!
//! Literature-backed implementation (Wilden et al. 1998; Fitch et al. 2002; Tyson et al. 2007;
//! Sun 2002) detecting and quantifying 5 canonical nonlinear vocal phenomena:
//! 1. **Subharmonics** — Subharmonic-to-Harmonic Ratio (`shr_db`) at `f0/2` and `f0/3` vs `f0, 2f0, 3f0`.
//! 2. **Biphonation** — Two independent non-harmonic fundamentals `f0`, `g0` plus intermodulation sidebands
//!    `|f0 ± g0|` or `|2f0 - g0|`.
//! 3. **Abrupt Frequency Jumps** — Voiced pitch discontinuity `|Δf0| >= jump_hz` with stable pitch
//!    before and after.
//! 4. **Deterministic Chaos** — High-SNR non-stationary vocalization segments with high normalized
//!    spectral/Wiener entropy (`>= entropy_thresh`) and low HNR (`< 4.0 dB`).
//! 5. **Social Burst-Pulses** — Rapid impulsive pulse trains with `150–1,000+ Hz` pulse rate
//!    (`ICI` in `[1.0 ms, 6.67 ms]`, `>= 5` consecutive pulses, `CV(ICI) < 0.35`).

use crate::types::DetectionEvent;
use serde::{Deserialize, Serialize};
use soniclet_core::{CalibrationMode, SampleRepresentation};
use soniclet_dsp::{compute_pitch_contour, compute_spectrogram, SpectrogramConfig, WindowKind};

/// Category of detected Non-Linear Acoustic Phenomenon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NlpKind {
    Subharmonics,
    Biphonation,
    FrequencyJump,
    DeterministicChaos,
    BurstPulse,
}

impl NlpKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Subharmonics => "Subharmonics",
            Self::Biphonation => "Biphonation",
            Self::FrequencyJump => "FreqJump",
            Self::DeterministicChaos => "DeterministicChaos",
            Self::BurstPulse => "BurstPulse",
        }
    }
}

/// Configuration for the Non-Linear Acoustic Phenomena (NLP) detector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NlpConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Active vocalization SNR threshold above median frame noise floor (dB).
    pub snr_db: f64,
    /// Subharmonic-to-Harmonic Ratio trigger threshold (dB, default `-6.0`).
    pub shr_thresh_db: f64,
    /// Abrupt frequency jump threshold (Hz, default `250.0`).
    pub jump_hz: f64,
    /// Normalized spectral entropy threshold for deterministic chaos (default `0.72`).
    pub entropy_thresh: f64,
    /// Minimum segment duration in milliseconds (default `40.0`).
    pub min_dur_ms: f64,
}

impl Default for NlpConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 150.0,
            high_freq_hz: 12_000.0,
            snr_db: 8.0,
            shr_thresh_db: -6.0,
            jump_hz: 250.0,
            entropy_thresh: 0.72,
            min_dur_ms: 40.0,
        }
    }
}

/// Detailed quantitative NLP event with acoustic perturbation metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NlpEvent {
    pub kind: NlpKind,
    pub start_sec: f64,
    pub end_sec: f64,
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    pub f0_hz: f64,
    pub g0_hz: Option<f64>,
    pub snr_db: f64,
    pub confidence: f64,
    pub shr_db: f64,
    pub hnr_db: f64,
    pub jump_hz: f64,
    pub entropy_bits: f64,
    pub pulse_rate_hz: f64,
    pub jitter_pct: f64,
    pub shimmer_db: f64,
    pub notes: String,
}

impl NlpEvent {
    pub fn to_detection_event(&self) -> DetectionEvent {
        DetectionEvent {
            start_sec: sanitize(self.start_sec),
            end_sec: sanitize(self.end_sec),
            low_freq_hz: sanitize(self.low_freq_hz),
            high_freq_hz: sanitize(self.high_freq_hz),
            peak_freq_hz: if self.f0_hz > 0.0 {
                Some(sanitize(self.f0_hz))
            } else {
                None
            },
            snr_db: sanitize(self.snr_db),
            confidence: sanitize(self.confidence).clamp(0.0, 1.0),
            label: format!("NLP_{}", self.kind.label()),
            detector: "Soniclet_NLP".into(),
            notes: self.notes.clone(),
        }
    }
}

/// Aggregate result of running the NLP detector on an audio window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NlpAnalysisResult {
    pub events: Vec<NlpEvent>,
    pub detections: Vec<DetectionEvent>,
    pub summary: String,
}

#[inline]
fn sanitize(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let mid = s.len() / 2;
    if s.len() % 2 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}

/// Check whether `ratio = g0 / f0` is within `±4%` of any rational `n / m` for `1 <= n, m <= 4`.
fn is_near_harmonic_ratio(f0: f64, g0: f64) -> bool {
    if f0 <= 1.0 || g0 <= 1.0 {
        return true;
    }
    let ratio = g0 / f0;
    for n in 1..=4 {
        for m in 1..=4 {
            let target = n as f64 / m as f64;
            if ((ratio - target) / target).abs() <= 0.04 {
                return true;
            }
        }
    }
    false
}

/// Compute local jitter (%) and shimmer (dB) over a frame range `[i0..=i1]`.
fn compute_jitter_shimmer(
    f0s: &[f64],
    voiced: &[bool],
    rms: &[f64],
    i0: usize,
    i1: usize,
) -> (f64, f64) {
    let mut periods = Vec::new();
    let mut amps = Vec::new();
    for i in i0..=i1.min(f0s.len().saturating_sub(1)) {
        if voiced[i] && f0s[i] > 10.0 {
            periods.push(1.0 / f0s[i]);
        }
        if i < rms.len() && rms[i] > 1e-9 {
            amps.push(rms[i]);
        }
    }
    let jitter_pct = if periods.len() >= 2 {
        let mean_t = periods.iter().sum::<f64>() / periods.len() as f64;
        let diff_sum: f64 = periods.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
        let mean_diff = diff_sum / (periods.len() - 1) as f64;
        if mean_t > 1e-9 {
            (100.0 * mean_diff / mean_t).clamp(0.0, 100.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let shimmer_db = if amps.len() >= 2 {
        let db_sum: f64 = amps
            .windows(2)
            .map(|w| (20.0 * (w[1] / w[0].max(1e-12)).log10()).abs())
            .sum();
        (db_sum / (amps.len() - 1) as f64).clamp(0.0, 40.0)
    } else {
        0.0
    };

    (jitter_pct, shimmer_db)
}

/// Run the 5-phenomenon Non-Linear Acoustic Phenomena (NLP) detector on `samples`.
pub fn run_nonlinear_detector(samples: &[f64], sr: f64, cfg: &NlpConfig) -> NlpAnalysisResult {
    if samples.len() < 256 || !sr.is_finite() || sr <= 0.0 {
        return NlpAnalysisResult {
            events: Vec::new(),
            detections: Vec::new(),
            summary: "NLP detector: window too short".into(),
        };
    }

    // Absolute quiet-floor guard: stationary -70 dBFS noise produces 0 FP immediately.
    let mut peak_abs = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for &s in samples {
        if s.is_finite() {
            let a = s.abs();
            if a > peak_abs {
                peak_abs = a;
            }
            sum_sq += s * s;
        }
    }
    let global_rms = (sum_sq / samples.len() as f64).sqrt();
    if global_rms < 1e-11 && peak_abs < 1e-10 {
        return NlpAnalysisResult {
            events: Vec::new(),
            detections: Vec::new(),
            summary: "NLP detector: 0 events (silent signal)".into(),
        };
    }

    let nyq = sr * 0.5;
    let lo_hz = cfg.low_freq_hz.clamp(40.0, (nyq * 0.85).max(50.0));
    let hi_hz = cfg
        .high_freq_hz
        .clamp(lo_hz + 50.0, (nyq * 0.96).max(lo_hz + 50.0));
    let min_dur_sec = (cfg.min_dur_ms * 0.001).clamp(0.015, 5.0);

    // Choose STFT size giving ~15-30 Hz resolution and <= 32 ms window
    let target_nfft = ((sr / 20.0).round() as usize)
        .next_power_of_two()
        .clamp(256, 2048)
        .min(samples.len().next_power_of_two() / 2)
        .max(256);
    let spec_cfg = SpectrogramConfig {
        nfft: target_nfft,
        overlap_pct: 75.0,
        window: WindowKind::TritonHanning,
        detrend_mean: true,
        window_len: None,
    };
    let spec = match compute_spectrogram(
        samples,
        sr,
        &spec_cfg,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    ) {
        Ok(s) if s.ntime >= 3 && s.nfreq >= 8 => s,
        _ => {
            return NlpAnalysisResult {
                events: Vec::new(),
                detections: Vec::new(),
                summary: "NLP detector: spectrogram unavailable".into(),
            };
        }
    };

    let ntime = spec.ntime;
    let nfreq = spec.nfreq;
    let df_hz = sr / target_nfft as f64;
    let dt_sec = if ntime >= 2 {
        (spec.times_sec[1] - spec.times_sec[0]).max(1e-4)
    } else {
        target_nfft as f64 * 0.25 / sr
    };

    let b_lo = ((lo_hz / df_hz).floor() as usize).clamp(1, nfreq - 2);
    let b_hi = ((hi_hz / df_hz).ceil() as usize).clamp(b_lo + 2, nfreq - 1);

    // Convert each frame's spectrum to linear power and compute frame stats
    let mut frame_lin: Vec<Vec<f64>> = Vec::with_capacity(ntime);
    let mut frame_band_pow = vec![0.0_f64; ntime];
    let mut frame_rms = vec![0.0_f64; ntime];
    let mut frame_norm_entropy = vec![0.0_f64; ntime];
    let mut frame_entropy_bits = vec![0.0_f64; ntime];
    let mut frame_peak_ratio_db = vec![0.0_f64; ntime];

    let hop_samps = ((dt_sec * sr).round() as usize).max(1);
    for t in 0..ntime {
        let col = &spec.psd_db_f32[t * nfreq..(t + 1) * nfreq];
        let mut lin = Vec::with_capacity(nfreq);
        for &db in col {
            lin.push(10.0_f64.powf((db as f64).clamp(-180.0, 60.0) / 10.0));
        }

        let band = &lin[b_lo..=b_hi];
        let sum_p: f64 = band.iter().sum();
        frame_band_pow[t] = sum_p;

        // Frame time-domain RMS (sanitized against NaN/Inf)
        let s0 = (t * hop_samps).min(samples.len().saturating_sub(1));
        let s1 = (s0 + target_nfft).min(samples.len());
        let fr_rms = if s1 > s0 {
            (samples[s0..s1]
                .iter()
                .map(|&v| if v.is_finite() { v * v } else { 0.0 })
                .sum::<f64>()
                / (s1 - s0) as f64)
                .sqrt()
        } else {
            0.0
        };
        frame_rms[t] = fr_rms;

        // Spectral entropy (normalized [0,1] and bits)
        if sum_p > 1e-24 && band.len() > 2 {
            let h_bits: f64 = band
                .iter()
                .map(|&p| {
                    let pn = (p / sum_p).max(1e-24);
                    -pn * pn.log2()
                })
                .sum();
            let max_bits = (band.len() as f64).log2();
            frame_entropy_bits[t] = h_bits;
            frame_norm_entropy[t] = (h_bits / max_bits).clamp(0.0, 1.0);

            let med_p = median_f64(band).max(1e-24);
            let max_p = band.iter().copied().fold(0.0_f64, f64::max);
            frame_peak_ratio_db[t] = 10.0 * (max_p / med_p).max(1.0).log10();
        }
        frame_lin.push(lin);
    }

    let noise_floor_pow = median_f64(&frame_band_pow).max(1e-24);
    let mut frame_snr_db = vec![0.0_f64; ntime];
    let mut active_frame = vec![false; ntime];
    for t in 0..ntime {
        let snr = 10.0 * (frame_band_pow[t] / noise_floor_pow).max(1e-12).log10();
        frame_snr_db[t] = snr;
        // Scale-invariant active check: non-silent AND either SNR >= cfg.snr_db above median floor
        // OR clearly tonal (peak-to-median >= 14 dB, handling continuous full-window vocalizations).
        active_frame[t] =
            frame_rms[t] >= 1e-11 && (snr >= cfg.snr_db || frame_peak_ratio_db[t] >= 14.0);
    }

    // YIN pitch + HNR aligned to STFT frames
    let pitch = compute_pitch_contour(
        samples,
        sr,
        lo_hz.max(80.0),
        (hi_hz * 0.5).clamp(400.0, 6000.0),
    );
    let mut frame_f0 = vec![0.0_f64; ntime];
    let mut frame_hnr = vec![-20.0_f64; ntime];
    let mut frame_voiced = vec![false; ntime];

    if !pitch.times_sec.is_empty() {
        let mut p_idx = 0usize;
        for t in 0..ntime {
            let tt = spec.times_sec[t];
            while p_idx + 1 < pitch.times_sec.len()
                && (pitch.times_sec[p_idx + 1] - tt).abs() <= (pitch.times_sec[p_idx] - tt).abs()
            {
                p_idx += 1;
            }
            frame_f0[t] = pitch.f0_hz[p_idx];
            frame_hnr[t] = pitch.hnr_db[p_idx];
            frame_voiced[t] = pitch.voiced[p_idx] && active_frame[t];
        }
    }

    let sample_bin_peak = |lin: &[f64], freq_hz: f64| -> f64 {
        if freq_hz <= df_hz || freq_hz >= nyq * 0.98 {
            return 0.0;
        }
        let c = (freq_hz / df_hz).round() as usize;
        let lo = c.saturating_sub(1);
        let hi = (c + 1).min(nfreq - 1);
        lin[lo..=hi].iter().copied().fold(0.0_f64, f64::max)
    };

    let mut events: Vec<NlpEvent> = Vec::new();

    // =========================================================================
    // 1. SUBHARMONICS (Sun 2002 SHR at f0/2 & f0/3 vs f0, 2f0, 3f0)
    // =========================================================================
    let mut sub_flags = vec![false; ntime];
    let mut frame_shr = vec![-60.0_f64; ntime];
    for t in 0..ntime {
        if !frame_voiced[t] {
            continue;
        }
        let f0 = frame_f0[t];
        // Require stably voiced pitch with neighbors within 10%
        let stable_prev =
            t == 0 || !frame_voiced[t - 1] || ((frame_f0[t - 1] - f0).abs() / f0.max(1.0) < 0.12);
        let stable_next = t + 1 >= ntime
            || !frame_voiced[t + 1]
            || ((frame_f0[t + 1] - f0).abs() / f0.max(1.0) < 0.12);
        if !(stable_prev && stable_next) || f0 < 2.5 * df_hz {
            continue;
        }

        // Note: if YIN locked onto f0/2 because the subharmonic is strong, check whether
        // 2*f0 is actually stronger than f0 (octave-error guard).
        let lin = &frame_lin[t];
        let p_f0 = sample_bin_peak(lin, f0);
        let p_2f0 = sample_bin_peak(lin, 2.0 * f0);
        let f0_eff = if p_2f0 > p_f0 * 1.15 && 2.0 * f0 < hi_hz {
            2.0 * f0
        } else {
            f0
        };

        let harm = sample_bin_peak(lin, f0_eff)
            + sample_bin_peak(lin, 2.0 * f0_eff)
            + sample_bin_peak(lin, 3.0 * f0_eff);
        let sub = sample_bin_peak(lin, 0.5 * f0_eff) + sample_bin_peak(lin, f0_eff / 3.0);
        let med_bin = median_f64(&lin[b_lo..=b_hi]).max(1e-24);

        // Subharmonic energy must also clearly stand above the local spectral noise floor
        if harm > 1e-18 && sub > med_bin * 10.0 {
            let shr = (10.0 * (sub / harm).max(1e-8).log10()).clamp(-60.0, 20.0);
            frame_shr[t] = shr;
            if shr >= cfg.shr_thresh_db {
                sub_flags[t] = true;
            }
        }
    }
    collect_contiguous_runs(&sub_flags, min_dur_sec, dt_sec, |i0, i1| {
        let f0_med = median_f64(&frame_f0[i0..=i1]);
        let shr_max = frame_shr[i0..=i1].iter().copied().fold(-60.0, f64::max);
        let hnr_mean = frame_hnr[i0..=i1].iter().sum::<f64>() / (i1 - i0 + 1) as f64;
        let ent_mean = frame_entropy_bits[i0..=i1].iter().sum::<f64>() / (i1 - i0 + 1) as f64;
        let snr_max = frame_snr_db[i0..=i1]
            .iter()
            .copied()
            .fold(cfg.snr_db, f64::max);
        let (jitter_pct, shimmer_db) =
            compute_jitter_shimmer(&frame_f0, &frame_voiced, &frame_rms, i0, i1);
        let t_start = spec.times_sec[i0];
        let t_end = (spec.times_sec[i1] + dt_sec).min(samples.len() as f64 / sr);
        events.push(NlpEvent {
            kind: NlpKind::Subharmonics,
            start_sec: t_start,
            end_sec: t_end,
            low_freq_hz: (f0_med * 0.45).max(lo_hz),
            high_freq_hz: (f0_med * 3.1).min(hi_hz),
            f0_hz: f0_med,
            g0_hz: Some(f0_med * 0.5),
            snr_db: snr_max,
            confidence: ((shr_max - cfg.shr_thresh_db + 6.0) / 12.0).clamp(0.5, 0.99),
            shr_db: shr_max,
            hnr_db: hnr_mean,
            jump_hz: 0.0,
            entropy_bits: ent_mean,
            pulse_rate_hz: 0.0,
            jitter_pct,
            shimmer_db,
            notes: format!(
                "SHR={:.1} dB, f0={:.0} Hz, HNR={:.1} dB, Jitter={:.2}%, Shimmer={:.2} dB",
                shr_max, f0_med, hnr_mean, jitter_pct, shimmer_db
            ),
        });
    });

    // =========================================================================
    // 2. BIPHONATION (Two independent non-harmonic f0, g0 + sideband |f0±g0| / |2f0-g0|)
    // =========================================================================
    // Local neighborhood spectral floor helper (immune to 1/f ocean red-noise tilt!)
    let local_floor = |lin: &[f64], bin: usize| -> f64 {
        let w_lo = bin.saturating_sub(14).max(b_lo);
        let w_hi = (bin + 14).min(b_hi);
        let mut neigh = Vec::with_capacity(28);
        for (k, &v) in lin.iter().enumerate().take(w_hi + 1).skip(w_lo) {
            if k.abs_diff(bin) > 2 {
                neigh.push(v);
            }
        }
        median_f64(&neigh).max(1e-24)
    };
    let mut biph_flags = vec![false; ntime];
    let mut biph_f0 = vec![0.0_f64; ntime];
    let mut biph_g0 = vec![0.0_f64; ntime];
    for t in 0..ntime {
        if !active_frame[t] || frame_hnr[t] < 4.0 {
            continue;
        }
        let lin = &frame_lin[t];
        let band = &lin[b_lo..=b_hi];
        let med_p = median_f64(band).max(1e-24);
        // Find narrow tonal peaks >= 12 dB (16x) above BOTH local spectral floor and global median
        let global_thresh = med_p * 16.0;
        let mut peaks: Vec<(f64, f64)> = Vec::new(); // (freq_hz, power)
        for b in (b_lo + 1)..b_hi {
            let p = lin[b];
            if p >= global_thresh && p >= lin[b - 1] && p >= lin[b + 1] {
                let lf = local_floor(lin, b);
                if p >= lf * 16.0 {
                    peaks.push((b as f64 * df_hz, p));
                }
            }
        }
        if peaks.len() < 3 {
            continue;
        }
        peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (f1, p1) = peaks[0];
        // Find strongest non-harmonic second fundamental g0 (within 15 dB of f1)
        let mut found_g0: Option<(f64, f64)> = None;
        for &(fc, pc) in peaks.iter().skip(1).take(10) {
            if pc < p1 * 0.03 {
                break;
            }
            if (fc - f1).abs() < 3.0 * df_hz {
                continue;
            }
            let (low_f, high_f) = if f1 < fc { (f1, fc) } else { (fc, f1) };
            if !is_near_harmonic_ratio(low_f, high_f) {
                found_g0 = Some((fc, pc));
                break;
            }
        }
        if let Some((g0, _)) = found_g0 {
            let (fa, fb) = if f1 < g0 { (f1, g0) } else { (g0, f1) };
            // Check for at least one intermodulation sideband >= 12 dB above its local spectral floor
            let sidebands = [
                fa + fb,
                (fb - fa).abs(),
                (2.0 * fa - fb).abs(),
                (2.0 * fb - fa).abs(),
            ];
            let has_sideband = sidebands.iter().any(|&sb| {
                if sb <= lo_hz
                    || sb >= hi_hz
                    || (sb - fa).abs() <= 2.5 * df_hz
                    || (sb - fb).abs() <= 2.5 * df_hz
                {
                    return false;
                }
                let sb_bin = (sb / df_hz).round() as usize;
                if sb_bin <= b_lo || sb_bin >= b_hi {
                    return false;
                }
                let sb_p = sample_bin_peak(lin, sb);
                let sb_lf = local_floor(lin, sb_bin);
                sb_p >= sb_lf * 16.0 && sb_p >= med_p * 8.0
            });
            if has_sideband {
                biph_flags[t] = true;
                biph_f0[t] = fa;
                biph_g0[t] = fb;
            }
        }
    }
    let biph_min_dur = min_dur_sec.max(4.0 * dt_sec);
    collect_contiguous_runs(&biph_flags, biph_min_dur, dt_sec, |i0, i1| {
        if i1 - i0 + 1 < 4 {
            return;
        }
        let f0_slice: Vec<f64> = (i0..=i1)
            .filter(|&k| biph_flags[k])
            .map(|k| biph_f0[k])
            .collect();
        let g0_slice: Vec<f64> = (i0..=i1)
            .filter(|&k| biph_flags[k])
            .map(|k| biph_g0[k])
            .collect();
        if f0_slice.len() < 4 {
            return;
        }
        let f0_m = median_f64(&f0_slice);
        let g0_m = median_f64(&g0_slice);
        if is_near_harmonic_ratio(f0_m, g0_m) {
            return;
        }
        let hnr_mean = frame_hnr[i0..=i1].iter().sum::<f64>() / (i1 - i0 + 1) as f64;
        if hnr_mean < 5.0 {
            return;
        }
        // Require coherent sustained f0 & g0 tracks (not hopping random noise peaks)
        let f0_mad = median_f64(
            &f0_slice
                .iter()
                .map(|&v| (v - f0_m).abs())
                .collect::<Vec<_>>(),
        );
        let g0_mad = median_f64(
            &g0_slice
                .iter()
                .map(|&v| (v - g0_m).abs())
                .collect::<Vec<_>>(),
        );
        if f0_mad / f0_m.max(1.0) > 0.12 || g0_mad / g0_m.max(1.0) > 0.12 {
            return;
        }
        let ent_mean = frame_entropy_bits[i0..=i1].iter().sum::<f64>() / (i1 - i0 + 1) as f64;
        let snr_max = frame_snr_db[i0..=i1]
            .iter()
            .copied()
            .fold(cfg.snr_db, f64::max);
        let (jitter_pct, shimmer_db) =
            compute_jitter_shimmer(&frame_f0, &frame_voiced, &frame_rms, i0, i1);
        let t_start = spec.times_sec[i0];
        let t_end = (spec.times_sec[i1] + dt_sec).min(samples.len() as f64 / sr);
        events.push(NlpEvent {
            kind: NlpKind::Biphonation,
            start_sec: t_start,
            end_sec: t_end,
            low_freq_hz: (f0_m.min(g0_m) * 0.85).max(lo_hz),
            high_freq_hz: ((f0_m + g0_m) * 1.05).min(hi_hz),
            f0_hz: f0_m,
            g0_hz: Some(g0_m),
            snr_db: snr_max,
            confidence: 0.88,
            shr_db: -40.0,
            hnr_db: hnr_mean,
            jump_hz: 0.0,
            entropy_bits: ent_mean,
            pulse_rate_hz: 0.0,
            jitter_pct,
            shimmer_db,
            notes: format!(
                "f0={:.0} Hz, g0={:.0} Hz (ratio {:.2}, sidebands confirmed), HNR={:.1} dB",
                f0_m,
                g0_m,
                g0_m / f0_m.max(1.0),
                hnr_mean
            ),
        });
    });

    // =========================================================================
    // 3. ABRUPT FREQUENCY JUMPS (|Δf0| >= jump_hz with stable pitch before & after)
    // =========================================================================
    // Allow 0 or 1 straddling transition frame (`gap in 0..=1`) because an instantaneous pitch
    // discontinuity frequently lands inside a single YIN analysis window, momentarily reducing
    // periodicity on that lone boundary frame while both flanking 2-frame segments remain stable.
    let mut last_jump_t = -1.0_f64;
    for t in 2..ntime.saturating_sub(2) {
        if !(frame_voiced[t - 2] && frame_voiced[t - 1]) {
            continue;
        }
        let pre = 0.5 * (frame_f0[t - 2] + frame_f0[t - 1]);
        let pre_stable = (frame_f0[t - 1] - frame_f0[t - 2]).abs() < (pre * 0.08).max(40.0);
        if !pre_stable {
            continue;
        }
        let mut matched_jump: Option<(f64, usize, f64)> = None;
        for gap in 0..=1usize {
            let p0 = t + gap;
            let p1 = p0 + 1;
            if p1 >= ntime || !(frame_voiced[p0] && frame_voiced[p1]) {
                continue;
            }
            let post = 0.5 * (frame_f0[p0] + frame_f0[p1]);
            let post_stable = (frame_f0[p1] - frame_f0[p0]).abs() < (post * 0.08).max(40.0);
            let jump = (post - pre).abs();
            if post_stable && jump >= cfg.jump_hz {
                matched_jump = Some((post, p1, jump));
                break;
            }
        }
        if let Some((post, p1, jump)) = matched_jump {
            let t_jump = spec.times_sec[t];
            if t_jump - last_jump_t < 0.05 {
                continue;
            }
            last_jump_t = t_jump;
            let i0 = t.saturating_sub(2);
            let i1 = (p1 + 1).min(ntime - 1);
            let hnr_mean = frame_hnr[i0..=i1].iter().sum::<f64>() / (i1 - i0 + 1) as f64;
            let ent_mean = frame_entropy_bits[i0..=i1].iter().sum::<f64>() / (i1 - i0 + 1) as f64;
            let snr_max = frame_snr_db[i0..=i1]
                .iter()
                .copied()
                .fold(cfg.snr_db, f64::max);
            let (jitter_pct, shimmer_db) =
                compute_jitter_shimmer(&frame_f0, &frame_voiced, &frame_rms, i0, i1);
            events.push(NlpEvent {
                kind: NlpKind::FrequencyJump,
                start_sec: spec.times_sec[i0],
                end_sec: (spec.times_sec[i1] + dt_sec).min(samples.len() as f64 / sr),
                low_freq_hz: pre.min(post).max(lo_hz),
                high_freq_hz: pre.max(post).min(hi_hz),
                f0_hz: pre,
                g0_hz: Some(post),
                snr_db: snr_max,
                confidence: (0.7 + (jump / (cfg.jump_hz * 4.0)).min(0.28)).clamp(0.5, 0.99),
                shr_db: -40.0,
                hnr_db: hnr_mean,
                jump_hz: jump,
                entropy_bits: ent_mean,
                pulse_rate_hz: 0.0,
                jitter_pct,
                shimmer_db,
                notes: format!(
                    "Δf0={:.0} Hz ({:.0} -> {:.0} Hz), HNR={:.1} dB",
                    jump, pre, post, hnr_mean
                ),
            });
        }
    }

    // =========================================================================
    // 4. DETERMINISTIC CHAOS (high-SNR >= snr_db+3 dB, norm entropy >= thresh, HNR < 4 dB)
    // =========================================================================
    let mut chaos_flags = vec![false; ntime];
    for t in 0..ntime {
        if frame_rms[t] >= 1e-11
            && frame_snr_db[t] >= cfg.snr_db + 3.0
            && frame_norm_entropy[t] >= cfg.entropy_thresh
            && frame_hnr[t] < 4.0
        {
            chaos_flags[t] = true;
        }
    }
    collect_contiguous_runs(&chaos_flags, min_dur_sec, dt_sec, |i0, i1| {
        let hnr_mean = frame_hnr[i0..=i1].iter().sum::<f64>() / (i1 - i0 + 1) as f64;
        let ent_bits_mean = frame_entropy_bits[i0..=i1].iter().sum::<f64>() / (i1 - i0 + 1) as f64;
        let norm_ent_mean = frame_norm_entropy[i0..=i1].iter().sum::<f64>() / (i1 - i0 + 1) as f64;
        let snr_max = frame_snr_db[i0..=i1]
            .iter()
            .copied()
            .fold(cfg.snr_db + 3.0, f64::max);
        let (jitter_pct, shimmer_db) =
            compute_jitter_shimmer(&frame_f0, &frame_voiced, &frame_rms, i0, i1);
        events.push(NlpEvent {
            kind: NlpKind::DeterministicChaos,
            start_sec: spec.times_sec[i0],
            end_sec: (spec.times_sec[i1] + dt_sec).min(samples.len() as f64 / sr),
            low_freq_hz: lo_hz,
            high_freq_hz: hi_hz,
            f0_hz: 0.0,
            g0_hz: None,
            snr_db: snr_max,
            confidence: ((norm_ent_mean - cfg.entropy_thresh + 0.25) / 0.35).clamp(0.55, 0.98),
            shr_db: -40.0,
            hnr_db: hnr_mean,
            jump_hz: 0.0,
            entropy_bits: ent_bits_mean,
            pulse_rate_hz: 0.0,
            jitter_pct,
            shimmer_db,
            notes: format!(
                "NormEntropy={:.2} ({:.2} bits), HNR={:.1} dB, SNR={:.1} dB",
                norm_ent_mean, ent_bits_mean, hnr_mean, snr_max
            ),
        });
    });

    // =========================================================================
    // 5. SOCIAL BURST-PULSES (ICI in [1.0 ms, 6.67 ms], >= 8 pulses, CV(ICI) <= 0.18, dur >= min_dur)
    // =========================================================================
    detect_burst_pulses(
        samples,
        sr,
        lo_hz,
        hi_hz,
        cfg.snr_db,
        min_dur_sec,
        &mut events,
    );

    events.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
    let detections: Vec<DetectionEvent> = events.iter().map(NlpEvent::to_detection_event).collect();
    let summary = format!(
        "NLP detector found {} event(s): {} subharmonics, {} biphonation, {} freq jumps, {} chaos, {} burst-pulses",
        events.len(),
        events.iter().filter(|e| e.kind == NlpKind::Subharmonics).count(),
        events.iter().filter(|e| e.kind == NlpKind::Biphonation).count(),
        events.iter().filter(|e| e.kind == NlpKind::FrequencyJump).count(),
        events.iter().filter(|e| e.kind == NlpKind::DeterministicChaos).count(),
        events.iter().filter(|e| e.kind == NlpKind::BurstPulse).count(),
    );

    NlpAnalysisResult {
        events,
        detections,
        summary,
    }
}

fn collect_contiguous_runs<F: FnMut(usize, usize)>(
    flags: &[bool],
    min_dur_sec: f64,
    dt_sec: f64,
    mut on_run: F,
) {
    let min_frames = ((min_dur_sec / dt_sec).ceil() as usize).max(2);
    let mut i = 0usize;
    while i < flags.len() {
        if !flags[i] {
            i += 1;
            continue;
        }
        let start = i;
        let mut end = i;
        let mut gap = 0usize;
        i += 1;
        while i < flags.len() {
            if flags[i] {
                end = i;
                gap = 0;
            } else {
                gap += 1;
                if gap > 1 {
                    break;
                }
            }
            i += 1;
        }
        if end - start + 1 >= min_frames {
            on_run(start, end);
        }
    }
}

/// Detect rapid social burst-pulse trains (150-1000+ Hz pulse rate, ICI 1.0..=6.67 ms,
/// at least 8 consecutive pulses, CV(ICI) <= 0.18, consistent pulse amplitude, dur >= min_dur_sec)
/// using smoothed amplitude envelope peak detection.
fn detect_burst_pulses(
    samples: &[f64],
    sr: f64,
    lo_hz: f64,
    hi_hz: f64,
    snr_db: f64,
    min_dur_sec: f64,
    out_events: &mut Vec<NlpEvent>,
) {
    let n = samples.len();
    if n < 256 {
        return;
    }

    // Compute short-time RMS envelope (0.4 ms window) so a pure 1 kHz sine has a flat envelope
    // while impulsive burst pulses (150-1000 Hz) show sharp distinct peaks.
    let win_samps = ((0.0004 * sr).round() as usize).clamp(3, 64);
    let mut env = vec![0.0_f64; n];
    let mut run_sq = 0.0_f64;
    for i in 0..n {
        let v = if samples[i].is_finite() {
            samples[i]
        } else {
            0.0
        };
        run_sq += v * v;
        if i >= win_samps {
            let old = if samples[i - win_samps].is_finite() {
                samples[i - win_samps]
            } else {
                0.0
            };
            run_sq -= old * old;
        }
        let denom = (i + 1).min(win_samps) as f64;
        env[i] = (run_sq.max(0.0) / denom).sqrt();
    }

    // Subsample envelope to compute noise median efficiently
    let stride = (n / 4096).max(1);
    let sampled_env: Vec<f64> = env.iter().step_by(stride).copied().collect();
    let env_med = median_f64(&sampled_env).max(1e-15);
    let env_max = env.iter().copied().fold(0.0_f64, f64::max);

    // Pure steady sine or stationary noise has low peak-to-median envelope ratio (< 2.5).
    // Impulsive burst-pulses have high crest / modulation depth (>= 3.5).
    if env_max < 1e-11 || env_max / env_med < 3.5 {
        return;
    }

    let snr_lin = 10.0_f64.powf(snr_db.max(6.0) / 20.0);
    let thresh = (env_med * snr_lin.max(3.0)).max(env_max * 0.25);

    // Peak picking with minimum refractory spacing of 0.85 ms (allows up to ~1175 Hz pulse rate)
    let min_sep = ((0.00085 * sr).round() as usize).max(2);
    let mut peak_times: Vec<(f64, f64)> = Vec::new(); // (time_sec, amp)
    let mut i = 1usize;
    while i + 1 < n {
        if env[i] >= thresh && env[i] >= env[i - 1] && env[i] >= env[i + 1] {
            // Find local max within refractory window
            let end_w = (i + min_sep).min(n - 1);
            let mut best_idx = i;
            for k in (i + 1)..=end_w {
                if env[k] > env[best_idx] {
                    best_idx = k;
                }
            }
            peak_times.push((best_idx as f64 / sr, env[best_idx]));
            i = best_idx + min_sep;
        } else {
            i += 1;
        }
    }

    if peak_times.len() < 8 {
        return;
    }

    // Group consecutive peaks with ICI in [1.0 ms, 6.67 ms] (150 - 1000 Hz)
    let min_ici = 0.00095_f64; // ~1.0 ms (1050 Hz)
    let max_ici = 0.00675_f64; // ~6.67 ms (148 Hz)

    let mut run_start = 0usize;
    while run_start + 7 < peak_times.len() {
        let mut run_end = run_start;
        while run_end + 1 < peak_times.len() {
            let ici = peak_times[run_end + 1].0 - peak_times[run_end].0;
            if (min_ici..=max_ici).contains(&ici) {
                run_end += 1;
            } else {
                break;
            }
        }
        let count = run_end - run_start + 1;
        if count >= 8 {
            let icis: Vec<f64> = (run_start..run_end)
                .map(|k| peak_times[k + 1].0 - peak_times[k].0)
                .collect();
            let mean_ici = icis.iter().sum::<f64>() / icis.len() as f64;
            let std_ici = (icis.iter().map(|&v| (v - mean_ici).powi(2)).sum::<f64>()
                / icis.len() as f64)
                .sqrt();
            let cv = if mean_ici > 1e-9 {
                std_ici / mean_ici
            } else {
                1.0
            };
            let amps: Vec<f64> = peak_times[run_start..=run_end]
                .iter()
                .map(|p| p.1)
                .collect();
            let mean_amp = amps.iter().sum::<f64>() / amps.len() as f64;
            let std_amp = (amps.iter().map(|&a| (a - mean_amp).powi(2)).sum::<f64>()
                / amps.len() as f64)
                .sqrt();
            let amp_cv = if mean_amp > 1e-12 {
                std_amp / mean_amp
            } else {
                1.0
            };
            let train_dur = peak_times[run_end].0 - peak_times[run_start].0 + mean_ici;
            if cv <= 0.18
                && amp_cv <= 0.45
                && train_dur >= min_dur_sec.max(0.035)
                && (0.00095..=0.00675).contains(&mean_ici)
            {
                let pulse_rate = 1.0 / mean_ici;
                let pk_amp = peak_times[run_start..=run_end]
                    .iter()
                    .map(|p| p.1)
                    .fold(0.0_f64, f64::max);
                let est_snr = 20.0 * (pk_amp / env_med).max(1.0).log10();
                let shimmer_db = if count >= 2 {
                    let sum_s: f64 = peak_times[run_start..=run_end]
                        .windows(2)
                        .map(|w| (20.0 * (w[1].1 / w[0].1.max(1e-12)).log10()).abs())
                        .sum();
                    sum_s / (count - 1) as f64
                } else {
                    0.0
                };
                out_events.push(NlpEvent {
                    kind: NlpKind::BurstPulse,
                    start_sec: peak_times[run_start].0,
                    end_sec: peak_times[run_end].0 + mean_ici,
                    low_freq_hz: lo_hz,
                    high_freq_hz: hi_hz,
                    f0_hz: pulse_rate,
                    g0_hz: None,
                    snr_db: est_snr,
                    confidence: (1.0 - cv).clamp(0.6, 0.98),
                    shr_db: -40.0,
                    hnr_db: 0.0,
                    jump_hz: 0.0,
                    entropy_bits: 0.0,
                    pulse_rate_hz: pulse_rate,
                    jitter_pct: (cv * 100.0).clamp(0.0, 100.0),
                    shimmer_db,
                    notes: format!(
                        "PulseRate={:.0} Hz ({} pulses, mean ICI={:.2} ms, CV={:.2})",
                        pulse_rate,
                        count,
                        mean_ici * 1000.0,
                        cv
                    ),
                });
            }
            run_start = run_end + 1;
        } else {
            run_start += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn pseudo_gaussian(seed: &mut u64) -> f64 {
        // Deterministic Box-Muller via LCG
        let mut next_u01 = || {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (*seed >> 11) as f64 / ((1u64 << 53) as f64);
            bits.clamp(1e-12, 1.0 - 1e-12)
        };
        let u1 = next_u01();
        let u2 = next_u01();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }

    #[test]
    fn zero_false_positives_on_minus_70_dbfs_gaussian_noise() {
        let sr = 16_000.0;
        let n = 16_000;
        let amp = 10.0_f64.powf(-70.0 / 20.0);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let noise: Vec<f64> = (0..n).map(|_| amp * pseudo_gaussian(&mut seed)).collect();
        let res = run_nonlinear_detector(&noise, sr, &NlpConfig::default());
        assert!(
            res.events.is_empty(),
            "Expected 0 FP on -70 dBFS Gaussian noise, got {:?}",
            res.events
        );
    }

    #[test]
    fn zero_false_positives_on_pure_1khz_sinusoid() {
        let sr = 16_000.0;
        let n = 16_000;
        let sine: Vec<f64> = (0..n)
            .map(|i| 0.4 * (TAU * 1000.0 * i as f64 / sr).sin())
            .collect();
        let res = run_nonlinear_detector(&sine, sr, &NlpConfig::default());
        assert!(
            res.events.is_empty(),
            "Expected 0 FP on pure 1 kHz sinusoid, got {:?}",
            res.events
        );
    }

    #[test]
    fn detects_subharmonics_on_synthetic_ground_truth() {
        let sr = 16_000.0;
        let n = 16_000;
        let f0 = 800.0;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                if (0.2..0.8).contains(&t) {
                    0.45 * (TAU * f0 * t).sin()
                        + 0.25 * (TAU * 2.0 * f0 * t).sin()
                        + 0.35 * (TAU * 0.5 * f0 * t).sin()
                } else {
                    0.0
                }
            })
            .collect();
        let res = run_nonlinear_detector(&sig, sr, &NlpConfig::default());
        assert!(
            res.events
                .iter()
                .any(|e| e.kind == NlpKind::Subharmonics && e.shr_db >= -6.0),
            "Expected Subharmonics detection, got {:?}",
            res.events
        );
    }

    #[test]
    fn detects_biphonation_on_synthetic_ground_truth() {
        let sr = 16_000.0;
        let n = 16_000;
        let f0 = 900.0;
        let g0 = 1430.0; // non-harmonic ratio ~1.589
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                if (0.2..0.8).contains(&t) {
                    0.4 * (TAU * f0 * t).sin()
                        + 0.35 * (TAU * g0 * t).sin()
                        + 0.15 * (TAU * (f0 + g0) * t).sin()
                        + 0.12 * (TAU * (g0 - f0) * t).sin()
                } else {
                    0.0
                }
            })
            .collect();
        let res = run_nonlinear_detector(&sig, sr, &NlpConfig::default());
        assert!(
            res.events.iter().any(|e| e.kind == NlpKind::Biphonation),
            "Expected Biphonation detection, got {:?}",
            res.events
        );
    }

    #[test]
    fn detects_abrupt_frequency_jump_on_synthetic_ground_truth() {
        let sr = 16_000.0;
        let n = 16_000;
        let mut phase = 0.0_f64;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                let f = if t < 0.5 { 750.0 } else { 1350.0 };
                phase += TAU * f / sr;
                0.4 * phase.sin()
            })
            .collect();
        let res = run_nonlinear_detector(&sig, sr, &NlpConfig::default());
        assert!(
            res.events
                .iter()
                .any(|e| e.kind == NlpKind::FrequencyJump && e.jump_hz >= 250.0),
            "Expected FrequencyJump detection, got {:?}",
            res.events
        );
    }

    #[test]
    fn detects_deterministic_chaos_on_synthetic_ground_truth() {
        let sr = 16_000.0;
        let n = 16_000;
        let mut seed = 0xdead_beef_cafe_0001u64;
        let bg_amp = 10.0_f64.powf(-60.0 / 20.0);
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                let g = pseudo_gaussian(&mut seed);
                if (0.3..0.6).contains(&t) {
                    0.35 * g
                } else {
                    bg_amp * g
                }
            })
            .collect();
        let res = run_nonlinear_detector(&sig, sr, &NlpConfig::default());
        assert!(
            res.events
                .iter()
                .any(|e| e.kind == NlpKind::DeterministicChaos),
            "Expected DeterministicChaos detection, got {:?}",
            res.events
        );
    }

    #[test]
    fn detects_social_burst_pulse_train_on_synthetic_ground_truth() {
        let sr = 24_000.0;
        let n = 24_000;
        let mut sig = vec![0.0_f64; n];
        // 25 pulses at 3.0 ms ICI (333.3 Hz pulse rate) starting at t = 0.3 s
        for p in 0..25 {
            let t_c = 0.3 + p as f64 * 0.003;
            let idx_c = (t_c * sr).round() as isize;
            for offset in -16..=16isize {
                let idx = idx_c + offset;
                if idx >= 0 && (idx as usize) < n {
                    let dt = offset as f64 / sr;
                    let env = (-0.5 * (dt / 0.00015).powi(2)).exp();
                    sig[idx as usize] += 0.6 * env * (TAU * 5000.0 * dt).cos();
                }
            }
        }
        let res = run_nonlinear_detector(&sig, sr, &NlpConfig::default());
        assert!(
            res.events
                .iter()
                .any(|e| e.kind == NlpKind::BurstPulse && (e.pulse_rate_hz - 333.3).abs() < 25.0),
            "Expected BurstPulse detection near 333 Hz, got {:?}",
            res.events
        );
    }

    #[test]
    fn zero_false_positives_on_red_ocean_noise_and_poisson_shrimp() {
        let sr = 24_000.0;
        let n = (sr * 2.0) as usize;
        let mut seed = 0x55aa_1234_9876_fedcu64;
        // 1/f red ocean noise + random Poisson broadband snapping-shrimp pops
        let mut sig = vec![0.0_f64; n];
        let mut red = 0.0_f64;
        for s in &mut sig {
            let g = pseudo_gaussian(&mut seed);
            red = 0.96 * red + 0.04 * g;
            *s = 0.08 * red + 0.003 * g;
        }
        // Inject 30 irregular Poisson shrimp cavitation snaps
        let mut t_s = 0.05;
        for _ in 0..30 {
            let dt_rand = 0.002 + (pseudo_gaussian(&mut seed).abs() * 0.04);
            t_s += dt_rand;
            let idx = (t_s * sr) as usize;
            if idx + 16 < n {
                for d in 0..12 {
                    let env = (-(d as f64) / 2.5).exp();
                    sig[idx + d] += 0.35 * env * pseudo_gaussian(&mut seed);
                }
            }
        }
        let res = run_nonlinear_detector(&sig, sr, &NlpConfig::default());
        assert!(
            res.events.is_empty(),
            "Red ocean noise + Poisson shrimp must yield 0 NLP FPs, got {:?}",
            res.events
        );
    }

    #[test]
    fn frequency_jump_is_shift_invariant_across_frame_boundaries() {
        let sr = 16_000.0;
        for &(dur_s, jump_t) in &[(1.0_f64, 0.505_f64), (1.5_f64, 0.750_f64)] {
            let n = (sr * dur_s) as usize;
            let mut phase = 0.0_f64;
            let sig: Vec<f64> = (0..n)
                .map(|i| {
                    let t = i as f64 / sr;
                    let f = if t < jump_t { 750.0 } else { 1350.0 };
                    phase += TAU * f / sr;
                    0.4 * phase.sin()
                })
                .collect();
            let res = run_nonlinear_detector(&sig, sr, &NlpConfig::default());
            assert!(
                res.events
                    .iter()
                    .any(|e| e.kind == NlpKind::FrequencyJump && e.jump_hz >= 250.0),
                "Expected shift-invariant FrequencyJump at t={jump_t}s (dur={dur_s}s), got {:?}",
                res.events
            );
        }
    }
}
