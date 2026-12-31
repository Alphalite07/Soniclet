use crate::types::DetectionEvent;
use serde::{Deserialize, Serialize};
use soniclet_core::{CalibrationMode, SampleRepresentation, SonicResult};
use soniclet_dsp::{
    compute_welch_psd, design_butterworth_sos, sosfiltfilt, FilterBand, SpectrogramConfig,
    WindowKind,
};

/// Scripps Triton `Airgun-Detector` config: low-frequency broadband pulses + regular IPI cadence check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirgunConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Envelope SNR multiplier above rolling MAD ambient floor.
    pub mad_multiplier: f64,
    /// Expected seismic airgun Inter-Pulse Interval (IPI) range in seconds (typically 5–20 s).
    pub min_ipi_sec: f64,
    pub max_ipi_sec: f64,
    /// Relative IPI regularity tolerance (e.g., 0.25 = ±25% around median shot interval).
    pub ipi_tolerance_frac: f64,
    /// Minimum consecutive regular shots required to confirm an airgun survey line.
    pub min_consecutive_shots: usize,
}

impl Default for AirgunConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 10.0,
            high_freq_hz: 500.0,
            mad_multiplier: 6.0,
            min_ipi_sec: 4.0,
            max_ipi_sec: 25.0,
            ipi_tolerance_frac: 0.15,
            min_consecutive_shots: 3,
        }
    }
}

/// Detect seismic survey airgun shots by combining 10–500 Hz broadband impulsive energy
/// with regular Inter-Pulse Interval (IPI) cadence verification.
pub fn run_airgun_detector(
    samples: &[f64],
    sample_rate: f64,
    cfg: &AirgunConfig,
) -> SonicResult<Vec<DetectionEvent>> {
    if samples.len() < 256 || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Ok(Vec::new());
    }
    let nyq = sample_rate * 0.5;
    if !cfg.low_freq_hz.is_finite()
        || !cfg.high_freq_hz.is_finite()
        || cfg.low_freq_hz >= nyq * 0.96
    {
        return Ok(Vec::new());
    }
    let clean: Vec<f64> = samples
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let hi = cfg.high_freq_hz.min(nyq * 0.95);
    let lo = cfg.low_freq_hz.clamp(1.0, hi * 0.8);

    let sos = design_butterworth_sos(
        FilterBand::Bandpass {
            low_hz: lo,
            high_hz: hi,
        },
        sample_rate,
        4,
    )?;
    let filt = sosfiltfilt(&sos, &clean);

    // 100 ms short-term RMS envelope (50 ms hop)
    let win = (0.10 * sample_rate).round().max(8.0) as usize;
    let hop = (0.05 * sample_rate).round().max(4.0) as usize;
    if filt.len() < win {
        return Ok(Vec::new());
    }
    let nf = (filt.len() - win) / hop + 1;
    let mut env = Vec::with_capacity(nf);
    for f in 0..nf {
        let s0 = f * hop;
        let sq = filt[s0..s0 + win].iter().map(|&v| v * v).sum::<f64>() / win as f64;
        env.push(sq.sqrt());
    }

    // Rolling split-window OS-CFAR Median + MAD background floor (±30 s window, ±0.5 s guard)
    let frame_dt = hop as f64 / sample_rate;
    let half_bg = ((30.0 / frame_dt).round() as usize).clamp(8, nf);
    let guard_bg = ((0.5 / frame_dt).round() as usize).min(half_bg / 4);
    let mut local_med = Vec::with_capacity(nf);
    let mut local_mad = Vec::with_capacity(nf);
    let mut scratch = Vec::with_capacity((2 * half_bg + 1).min(nf));
    let mut devs = Vec::with_capacity((2 * half_bg + 1).min(nf));
    for f in 0..nf {
        let a = f.saturating_sub(half_bg);
        let b = (f + half_bg + 1).min(nf);
        let ga = f.saturating_sub(guard_bg);
        let gb = (f + guard_bg + 1).min(nf);
        scratch.clear();
        if ga > a {
            scratch.extend_from_slice(&env[a..ga]);
        }
        if b > gb {
            scratch.extend_from_slice(&env[gb..b]);
        }
        if scratch.len() < 6 {
            scratch.clear();
            scratch.extend_from_slice(&env[a..b]);
        }
        scratch.sort_by(|x, y| x.total_cmp(y));
        let med = scratch[scratch.len() / 2];
        devs.clear();
        devs.extend(scratch.iter().map(|&v| (v - med).abs()));
        devs.sort_by(|x, y| x.total_cmp(y));
        let mad = (devs[devs.len() / 2] * 1.4826).max(1e-12);
        local_med.push(med);
        local_mad.push(mad);
    }

    // Pick pulse peaks spaced at least `min_ipi_sec * 0.5` apart, rejecting broad non-impulsive swells
    let min_sep_frames = ((cfg.min_ipi_sec * 0.5) / frame_dt).round().max(2.0) as usize;
    let flank_frames = ((0.50 / frame_dt).round() as usize).max(2);
    let kurt_half_samps = ((0.50 * sample_rate).round() as usize).max(32);
    let mut peaks: Vec<(f64, f64, usize)> = Vec::new(); // (time_sec, snr_db, center_samp)
    let mut i = 0usize;
    while i < nf {
        if env[i] >= local_med[i] + cfg.mad_multiplier * local_mad[i] {
            let end = (i + min_sep_frames).min(nf);
            let mut best_i = i;
            let mut best_v = env[i];
            for (j, &v) in env.iter().enumerate().take(end).skip(i + 1) {
                if v > best_v {
                    best_v = v;
                    best_i = j;
                }
            }
            // Verify sharp impulsive airgun envelope (not a broad ocean swell or recording edge surge)
            let lo_f = best_i.saturating_sub(flank_frames);
            let hi_f = (best_i + flank_frames).min(nf - 1);
            let flank = 0.5 * (env[lo_f] + env[hi_f]);
            let sharpness = best_v / flank.max(1e-12);

            let center_samp = best_i * hop + win / 2;
            let k0 = center_samp.saturating_sub(kurt_half_samps);
            let k1 = (center_samp + kurt_half_samps).min(filt.len());
            let slice = &filt[k0..k1];
            let excess_kurt = if slice.len() >= 16 {
                let m = slice.iter().sum::<f64>() / slice.len() as f64;
                let mut m2 = 0.0_f64;
                let mut m4 = 0.0_f64;
                for &v in slice {
                    let d = v - m;
                    let d2 = d * d;
                    m2 += d2;
                    m4 += d2 * d2;
                }
                let v2 = m2 / slice.len() as f64;
                if v2 > 1e-24 {
                    (m4 / slice.len() as f64) / (v2 * v2) - 3.0
                } else {
                    0.0
                }
            } else {
                0.0
            };

            if sharpness >= 3.5 && excess_kurt >= 4.0 {
                let t = center_samp as f64 / sample_rate;
                let snr_db = 20.0
                    * (best_v / (local_med[best_i] + local_mad[best_i]))
                        .max(1.0)
                        .log10();
                peaks.push((t, snr_db, center_samp));
            }
            i = best_i + min_sep_frames;
        } else {
            i += 1;
        }
    }

    if peaks.len() < cfg.min_consecutive_shots {
        return Ok(Vec::new());
    }

    // Validate regular Inter-Pulse Interval (IPI) trains
    let mut confirmed_indices = vec![false; peaks.len()];
    let mut shot_ipis: Vec<Option<f64>> = vec![None; peaks.len()];

    for k in 1..peaks.len() {
        let ipi = peaks[k].0 - peaks[k - 1].0;
        if ipi >= cfg.min_ipi_sec && ipi <= cfg.max_ipi_sec {
            shot_ipis[k] = Some(ipi);
        }
    }

    // Find runs of regular consecutive IPIs and enforce seismic shot-cadence CV <= 0.12
    let mut run_start = 0usize;
    while run_start + 1 < peaks.len() {
        if let Some(ref_ipi) = shot_ipis[run_start + 1] {
            let mut run_end = run_start + 1;
            while run_end + 1 < peaks.len() {
                if let Some(next_ipi) = shot_ipis[run_end + 1] {
                    if (next_ipi - ref_ipi).abs() / ref_ipi <= cfg.ipi_tolerance_frac {
                        run_end += 1;
                        continue;
                    }
                }
                break;
            }
            let count = run_end - run_start + 1;
            if count >= cfg.min_consecutive_shots {
                let run_ipis: Vec<f64> = ((run_start + 1)..=run_end)
                    .filter_map(|idx| shot_ipis[idx])
                    .collect();
                let mean_ipi = run_ipis.iter().sum::<f64>() / run_ipis.len().max(1) as f64;
                let std_ipi = (run_ipis
                    .iter()
                    .map(|&v| (v - mean_ipi).powi(2))
                    .sum::<f64>()
                    / run_ipis.len().max(1) as f64)
                    .sqrt();
                let cv = if mean_ipi > 1e-9 {
                    std_ipi / mean_ipi
                } else {
                    1.0
                };
                if cv <= 0.12 {
                    confirmed_indices[run_start..=run_end].fill(true);
                }
            }
            run_start = run_end;
        } else {
            run_start += 1;
        }
    }

    let mut events = Vec::new();
    let spec_half = ((0.25 * sample_rate).round() as usize).max(64);
    for (idx, &(t, snr_db, center_samp)) in peaks.iter().enumerate() {
        if !confirmed_indices[idx] {
            continue;
        }
        let s0 = center_samp.saturating_sub(spec_half);
        let s1 = (center_samp + spec_half).min(filt.len());
        let snip = &filt[s0..s1];
        let nfft = snip.len().next_power_of_two().clamp(64, 4096);
        let mut padded = vec![0.0_f64; nfft];
        let take = snip.len().min(nfft);
        padded[..take].copy_from_slice(&snip[..take]);
        let peak_freq_hz = compute_welch_psd(
            &padded,
            sample_rate,
            &SpectrogramConfig {
                nfft,
                overlap_pct: 0.0,
                window: WindowKind::HannSymmetric,
                detrend_mean: true,
                window_len: Some(take),
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .ok()
        .and_then(|w| {
            w.freqs_hz
                .iter()
                .zip(w.psd_linear.iter())
                .filter(|(&f, _)| f >= lo && f <= hi)
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(&f, _)| f)
        })
        .unwrap_or(0.5 * (lo + hi));

        let ipi_note = shot_ipis[idx]
            .map(|d| format!("IPI={:.2} s", d))
            .unwrap_or_else(|| "Airgun train start".into());
        events.push(DetectionEvent {
            start_sec: (t - 0.15).max(0.0),
            end_sec: t + 0.35,
            low_freq_hz: lo,
            high_freq_hz: hi,
            peak_freq_hz: Some(peak_freq_hz),
            snr_db,
            confidence: (snr_db / 24.0).clamp(0.0, 1.0),
            label: "Airgun_Pulse".into(),
            detector: "AirgunDetector".into(),
            notes: ipi_note,
        });
    }
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn airgun_detects_regular_5shot_train_and_rejects_broad_surf_swells() {
        let sr = 2_000.0;
        let n = (sr * 45.0) as usize;
        let mut sig = vec![0.0_f64; n];
        // Background noise
        let mut rng: u64 = 12345;
        for s in &mut sig {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *s = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.005;
        }
        // 5 sharp broadband seismic shots at 4, 12, 20, 28, 36 s (IPI = 8.0 s)
        for &t_shot in &[4.0_f64, 12.0, 20.0, 28.0, 36.0] {
            let c = (t_shot * sr).round() as usize;
            for d in 0..300 {
                if c + d < n {
                    let dt = d as f64 / sr;
                    let env = (-dt / 0.035).exp();
                    sig[c + d] +=
                        0.8 * env * ((TAU * 60.0 * dt).sin() + 0.5 * (TAU * 140.0 * dt).sin());
                }
            }
        }
        let dets = run_airgun_detector(&sig, sr, &AirgunConfig::default()).unwrap();
        assert_eq!(dets.len(), 5, "Expected 5 airgun shots, got {}", dets.len());

        // Broad low-kurtosis ocean swells (1.5 s duration) spaced at 5, 13, 21 s -> 0 FP!
        let mut swells = vec![0.0_f64; n];
        for &t_sw in &[5.0_f64, 13.0, 21.0] {
            let c = (t_sw * sr).round() as usize;
            for d in -2000isize..=2000 {
                let idx = c as isize + d;
                if idx >= 0 && (idx as usize) < n {
                    let dt = d as f64 / sr;
                    let env = (-0.5 * (dt / 0.75).powi(2)).exp();
                    swells[idx as usize] += 0.25 * env * (TAU * 30.0 * dt).sin();
                }
            }
        }
        let fp = run_airgun_detector(&swells, sr, &AirgunConfig::default()).unwrap();
        assert!(
            fp.is_empty(),
            "Broad ocean swells must yield 0 airgun FPs, got {}",
            fp.len()
        );
    }
}
