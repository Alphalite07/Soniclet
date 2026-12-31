//! Snapping-Shrimp & Seismic Impulse Veto pre-detector for tropical coastal PAM soundscapes.
//!
//! Incorporates full `2–200 kHz` cavitation physics (Au & Banks 1998; Versluis et al. 2000) with
//! a `2–10 kHz` low-frequency cavitation anchor to preserve narrowband high-frequency (NBHF)
//! odontocete clicks (e.g. 120–145 kHz finless porpoise, 30–80 kHz dolphin clicks), optional
//! `150–400 µs` claw-closure precursor doublet detection, `2–20 kHz` excess kurtosis, and
//! diel reef snap ecology metrics (Everest et al. 1948; Lillis et al. 2017).

use serde::{Deserialize, Serialize};
use soniclet_dsp::{design_butterworth_sos, sosfiltfilt, FilterBand};
use std::f64::consts::PI;

/// Configuration for irregular broadband reef snapping-shrimp & seismic impulse blanking.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct VetoConfig {
    /// Short analysis window duration in milliseconds (default `2.0` ms, matches snapping-shrimp snaps).
    pub window_ms: f64,
    /// MAD threshold multiplier on short-window high-frequency energy (default `6.0`).
    pub mad_multiplier: f64,
    /// Additional crest-factor threshold (peak / RMS) confirming impulsive transient (default `3.2`).
    pub crest_threshold: f64,
    /// Raised-cosine taper duration on each side of a blanked window in milliseconds (default `0.5` ms).
    pub taper_ms: f64,
    /// Attenuation applied inside blanked impulse windows in dB (default `-40.0` dB).
    pub attenuation_db: f64,
    /// Impulse rate (Hz) above which `recommended_shrimp_veto` is flagged `true` (default `5.0` Hz).
    pub shrimp_rate_threshold_hz: f64,
    /// Require simultaneous `2–10 kHz` low-frequency cavitation energy anchor when `sample_rate >= 48 kHz`
    /// so broadband shrimp snaps (`2–200 kHz`) are vetoed while narrowband odontocete clicks
    /// (`120–145 kHz` NBHF porpoise, `30–80 kHz` dolphin) are preserved (default `true`).
    pub lf_anchor_enabled: bool,
    /// Minimum `2–10 kHz` to `>= 2 kHz` RMS amplitude ratio required to confirm broadband cavitation
    /// collapse when `lf_anchor_enabled` is active (default `0.08`).
    pub lf_anchor_min_ratio: f64,
    /// Detect `150–400 µs` claw-closure precursor lead pulse preceding cavitation bubble collapse
    /// (Au & Banks 1998) to boost shrimp classification confidence (default `true`).
    pub check_precursor_doublet: bool,
}

impl Default for VetoConfig {
    fn default() -> Self {
        Self {
            window_ms: 2.0,
            mad_multiplier: 6.0,
            crest_threshold: 3.2,
            taper_ms: 0.5,
            attenuation_db: -40.0,
            shrimp_rate_threshold_hz: 5.0,
            lf_anchor_enabled: true,
            lf_anchor_min_ratio: 0.16,
            check_precursor_doublet: true,
        }
    }
}

/// Result of running the Snapping-Shrimp & Seismic Impulse Veto stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VetoResult {
    pub cleaned_samples: Vec<f64>,
    pub impulses_blanked: usize,
    pub impulse_rate_hz: f64,
    pub blanked_fraction: f64,
    pub vessel_floor_db: f64,
    pub recommended_shrimp_veto: bool,
    /// Time-domain excess kurtosis in the `2–20 kHz` reef cavitation band (Gaussian = 0, reef > 5).
    #[serde(default)]
    pub excess_kurtosis_2_20khz: f64,
    /// Snapping-shrimp impulse rate in snaps per minute (`impulse_rate_hz * 60.0`).
    #[serde(default)]
    pub snaps_per_min: f64,
    /// Number of blanked snaps exhibiting a `150–400 µs` claw-closure precursor doublet (Au & Banks 1998).
    #[serde(default)]
    pub precursor_doublets_detected: usize,
    /// Number of impulsive high-frequency candidates preserved because they lacked `2–10 kHz`
    /// cavitation anchor energy (e.g., NBHF porpoise or ultrasonic dolphin clicks).
    #[serde(default)]
    pub preserved_nbhf_clicks: usize,
    /// Explicit warning when the recording sample rate is too low to observe the full cavitation tail.
    #[serde(default)]
    pub nyquist_warning: Option<String>,
    /// Sorted `[start_sec, end_sec]` time intervals of confirmed broadband cavitation snaps,
    /// enabling monotonic timestamp-interval vetoing on click detectors without depressing
    /// downstream adaptive noise floors.
    #[serde(default)]
    pub blanked_intervals_sec: Vec<(f64, f64)>,
}

/// Return `true` if `t_sec` falls within `pad_sec` of any sorted `[start_sec, end_sec]` veto interval.
pub fn time_overlaps_veto_intervals(t_sec: f64, intervals: &[(f64, f64)], pad_sec: f64) -> bool {
    if intervals.is_empty() || !t_sec.is_finite() {
        return false;
    }
    let idx = intervals.partition_point(|&(s, _)| s <= t_sec + pad_sec);
    let lo = idx.saturating_sub(4);
    let hi = (idx + 1).min(intervals.len());
    for &(s, e) in &intervals[lo..hi] {
        if t_sec >= s - pad_sec && t_sec <= e + pad_sec {
            return true;
        }
    }
    false
}

/// Quantitative reef snapping-shrimp ecology time series and diel acoustic summary
/// (Everest et al. 1948; Lillis et al. 2017).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReefSnapEcology {
    pub timestamps_sec: Vec<f64>,
    pub snaps_per_min_series: Vec<f64>,
    pub mean_snaps_per_min: f64,
    pub reef_spl_2_20khz_db: f64,
    pub excess_kurtosis_2_20khz: f64,
    pub day_db: Option<f64>,
    pub night_db: Option<f64>,
    pub day_night_shift_db: f64,
    pub crepuscular_index: f64,
}

/// Apply DC-detrended 4th-order zero-phase Butterworth bandpass (`sosfiltfilt`, -48 dB/oct effective)
/// when Nyquist allows, eliminating causal group-delay distortion and stopband leakage.
fn bandpass_biquad(samples: &[f64], sample_rate: f64, low_hz: f64, high_hz: f64) -> Vec<f64> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let detrended: Vec<f64> = samples.iter().map(|&v| v - mean).collect();
    let nyq = 0.5 * sample_rate;
    let use_hp = low_hz < 0.42 * sample_rate;
    let lp_cut = high_hz.min(0.45 * sample_rate);
    let use_lp = lp_cut < 0.48 * sample_rate && (!use_hp || lp_cut > low_hz * 1.15);

    if use_hp && use_lp && nyq > low_hz {
        if let Ok(sos) = design_butterworth_sos(
            FilterBand::Bandpass {
                low_hz,
                high_hz: lp_cut,
            },
            sample_rate,
            4,
        ) {
            return sosfiltfilt(&sos, &detrended);
        }
    } else if use_hp {
        if let Ok(sos) =
            design_butterworth_sos(FilterBand::Highpass { cutoff_hz: low_hz }, sample_rate, 4)
        {
            return sosfiltfilt(&sos, &detrended);
        }
    } else if use_lp {
        if let Ok(sos) =
            design_butterworth_sos(FilterBand::Lowpass { cutoff_hz: lp_cut }, sample_rate, 4)
        {
            return sosfiltfilt(&sos, &detrended);
        }
    }
    detrended
}

/// Apply DC-detrended 4th-order zero-phase Butterworth highpass (`sosfiltfilt`) at `cutoff_hz`.
fn highpass_biquad(samples: &[f64], sample_rate: f64, cutoff_hz: f64) -> Vec<f64> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let detrended: Vec<f64> = samples.iter().map(|&v| v - mean).collect();
    if cutoff_hz >= 0.45 * sample_rate {
        return detrended;
    }
    if let Ok(sos) = design_butterworth_sos(FilterBand::Highpass { cutoff_hz }, sample_rate, 4) {
        return sosfiltfilt(&sos, &detrended);
    }
    detrended
}

/// Compute time-domain excess kurtosis `kappa = (mu_4 / mu_2^2) - 3.0` (Gaussian = 0.0).
fn excess_kurtosis(x: &[f64]) -> f64 {
    if x.len() < 8 {
        return 0.0;
    }
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let mut m2 = 0.0_f64;
    let mut m4 = 0.0_f64;
    for &v in x {
        let d = v - mean;
        let d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    let var = m2 / n;
    if var <= 1e-30 {
        return 0.0;
    }
    let kurt = (m4 / n) / (var * var) - 3.0;
    if kurt.is_finite() {
        kurt
    } else {
        0.0
    }
}

/// Detect irregular broadband snapping-shrimp snaps (2–200 kHz) and seismic blasts via short-window
/// crest/kurtosis/MAD energy spikes, `2–10 kHz` cavitation LF anchor (preserving NBHF odontocete
/// clicks), and `150–400 µs` claw-closure precursor doublet detection, smoothly blanking confirmed
/// snaps with raised-cosine tapers.
pub fn detect_and_mask_impulses(samples: &[f64], sample_rate: f64, cfg: &VetoConfig) -> VetoResult {
    let clean_in: Vec<f64> = samples
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    if clean_in.len() < 32 || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return VetoResult {
            cleaned_samples: clean_in,
            impulses_blanked: 0,
            impulse_rate_hz: 0.0,
            blanked_fraction: 0.0,
            vessel_floor_db: -120.0,
            recommended_shrimp_veto: false,
            excess_kurtosis_2_20khz: 0.0,
            snaps_per_min: 0.0,
            precursor_doublets_detected: 0,
            preserved_nbhf_clicks: 0,
            nyquist_warning: None,
            blanked_intervals_sec: Vec::new(),
        };
    }

    let nyquist_warning = if sample_rate < 100_000.0 {
        Some(format!(
            "Sample rate {:.0} Hz (Nyquist {:.1} kHz) is below 50 kHz; ultrasonic cavitation tail above Nyquist is unobserved.",
            sample_rate,
            sample_rate * 0.5 / 1000.0
        ))
    } else {
        None
    };

    let n = clean_in.len();
    let dur_sec = (n as f64 / sample_rate).max(1e-6);
    // Use sub-millisecond (<= 0.40 ms) resolution on >= 48 kHz recordings so dense 200+ snaps/s
    // coastal shrimp choruses stay well below 20% block occupancy and never mask nearby dolphin clicks.
    let eff_win_ms = if sample_rate >= 48_000.0 {
        cfg.window_ms.clamp(0.18, 0.20)
    } else {
        cfg.window_ms.clamp(0.25, 25.0)
    };
    let eff_taper_ms = if sample_rate >= 48_000.0 {
        cfg.taper_ms.clamp(0.04, 0.08)
    } else {
        cfg.taper_ms.clamp(0.1, 10.0)
    };
    let win = ((eff_win_ms / 1000.0) * sample_rate).round() as usize;
    let win = win.clamp(8, (n / 4).max(8));
    let n_blocks = n.div_ceil(win);

    // 2–20 kHz excess kurtosis (standard reef impulsiveness metric, Versluis et al. 2000)
    let bp_2_20 = bandpass_biquad(&clean_in, sample_rate, 2_000.0, 20_000.0);
    let excess_kurtosis_2_20khz = excess_kurtosis(&bp_2_20);

    // Precompute LF anchor (2–10 kHz) and HF (>= 2 kHz) channels when sample_rate >= 48 kHz
    let use_lf_anchor = cfg.lf_anchor_enabled && sample_rate >= 48_000.0;
    let lf_band = if use_lf_anchor {
        bandpass_biquad(&clean_in, sample_rate, 2_000.0, 10_000.0)
    } else {
        Vec::new()
    };
    let hp_2k = if use_lf_anchor || cfg.check_precursor_doublet {
        highpass_biquad(&clean_in, sample_rate, 2_000.0)
    } else {
        Vec::new()
    };

    // Compute per-block high-frequency derivative RMS, broadband RMS/peak, crest factor, and kurtosis
    let mut hf_rms = Vec::with_capacity(n_blocks);
    let mut block_rms = Vec::with_capacity(n_blocks);
    let mut block_peak = Vec::with_capacity(n_blocks);
    let mut crest = Vec::with_capacity(n_blocks);
    let mut kurtosis = Vec::with_capacity(n_blocks);

    for b in 0..n_blocks {
        let s0 = b * win;
        let s1 = (s0 + win).min(n);
        let slice = &clean_in[s0..s1];
        let m = slice.len() as f64;
        let mean = slice.iter().sum::<f64>() / m;
        let mut m2 = 0.0_f64;
        let mut m4 = 0.0_f64;
        let mut peak = 0.0_f64;
        for &v in slice {
            let d = v - mean;
            let d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
            peak = peak.max(d.abs());
        }
        let rms = (m2 / m).sqrt().max(1e-18);
        let kurt = (m4 / m) / ((m2 / m).powi(2).max(1e-36));
        block_rms.push(rms);
        block_peak.push(peak);
        crest.push(peak / rms);
        kurtosis.push(kurt);

        let mut hf_sum = 0.0_f64;
        for w in slice.windows(2) {
            let diff = w[1] - w[0];
            hf_sum += diff * diff;
        }
        hf_rms.push((hf_sum / (slice.len().saturating_sub(1).max(1)) as f64).sqrt());
    }

    // Bimodal-safe lower-quantile HF noise floor (q05..q25): immune to median/MAD self-masking
    // even under dense 200-400 snaps/s coastal snapping-shrimp choruses.
    let mut sorted_hf = hf_rms.clone();
    sorted_hf.sort_by(|a, b| a.total_cmp(b));
    let q05 = sorted_hf[sorted_hf.len() / 20];
    let q25 = sorted_hf[sorted_hf.len() / 4];
    let med = sorted_hf[sorted_hf.len() / 2];
    let sigma_lo = ((q25 - q05) / 0.9704).max(1e-12);
    let center_lo = q25 + 0.6745 * sigma_lo;
    let hf_thresh =
        (center_lo + (cfg.mad_multiplier * 0.65).max(1.0) * sigma_lo).max(center_lo * 1.50);

    let mut sorted_rms = block_rms.clone();
    sorted_rms.sort_by(|a, b| a.total_cmp(b));
    let amb_rms = sorted_rms[sorted_rms.len() / 4].max(1e-12);

    // HF-band (>= 2 kHz) ambient floor for attenuation scaling so < 2 kHz swell/flow noise
    // does not pin shrimp-blanking gain too high on real ocean recordings.
    let amb_hf_rms = if !hp_2k.is_empty() {
        let mut hf_blk_rms = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let s0 = b * win;
            let s1 = (s0 + win).min(n);
            let ms = hp_2k[s0..s1].iter().map(|v| v * v).sum::<f64>() / (s1 - s0).max(1) as f64;
            hf_blk_rms.push(ms.sqrt().max(1e-12));
        }
        hf_blk_rms.sort_by(|a, b| a.total_cmp(b));
        hf_blk_rms[hf_blk_rms.len() / 4].max(1e-12)
    } else {
        amb_rms
    };

    // Flag candidate impulsive blocks (high HF spike AND impulsive crest/kurtosis OR peak >> ambient)
    let mut flagged = vec![false; n_blocks];
    for b in 0..n_blocks {
        if hf_rms[b] > hf_thresh
            && (crest[b] >= cfg.crest_threshold
                || kurtosis[b] >= 5.0
                || block_peak[b] >= 3.2 * amb_rms)
        {
            flagged[b] = true;
        }
    }

    // Bridge 1-block (~0.4 ms) gaps between LF-anchored shrimp precursor and main cavitation collapse
    // so a precursor doublet is masked and counted as 1 unified snap without touching nearby HF clicks.
    if use_lf_anchor && n_blocks >= 3 {
        let mut to_bridge = Vec::new();
        for b in 1..(n_blocks - 1) {
            if !flagged[b] && flagged[b - 1] && flagged[b + 1] {
                let s0 = b * win;
                let s1 = (s0 + win).min(n);
                let lf_ms =
                    lf_band[s0..s1].iter().map(|v| v * v).sum::<f64>() / (s1 - s0).max(1) as f64;
                let hf_ms =
                    hp_2k[s0..s1].iter().map(|v| v * v).sum::<f64>() / (s1 - s0).max(1) as f64;
                let lf_ratio = lf_ms.sqrt() / hf_ms.sqrt().max(1e-18);
                if lf_ratio >= cfg.lf_anchor_min_ratio * 0.5 {
                    to_bridge.push(b);
                }
            }
        }
        for b in to_bridge {
            flagged[b] = true;
        }
    }

    // Evaluate contiguous impulsive events with cavitation LF anchor & precursor doublet physics
    let min_gain = 10.0_f64.powf(cfg.attenuation_db.clamp(-80.0, -3.0) / 20.0);
    let taper_samps = ((eff_taper_ms / 1000.0) * sample_rate).round() as usize;
    let taper_samps = taper_samps.clamp(2, win);
    let pre_min_off = ((150e-6) * sample_rate).round() as usize;
    let pre_max_off = ((400e-6) * sample_rate).round() as usize;
    let base_off_hi = ((1000e-6) * sample_rate).round() as usize;
    let base_off_lo = ((500e-6) * sample_rate).round() as usize;

    let mut gain = vec![1.0_f64; n];
    let mut impulses_blanked = 0usize;
    let mut blanked_samples = 0usize;
    let mut precursor_doublets_detected = 0usize;
    let mut preserved_nbhf_clicks = 0usize;
    let mut blanked_intervals_sec: Vec<(f64, f64)> = Vec::new();

    let mut b = 0usize;
    while b < n_blocks {
        if flagged[b] {
            let b_start = b;
            while b < n_blocks && flagged[b] {
                b += 1;
            }
            let b_end = b;
            let s0 = b_start * win;
            let s1 = (b_end * win).min(n);

            // Locate the exact impulse peak inside [s0..s1] for precursor & tight peak-core LF anchor check
            let mut peak_idx = s0;
            let mut main_peak = 0.0_f64;
            if !hp_2k.is_empty() {
                for (offset, &val) in hp_2k[s0..s1].iter().enumerate() {
                    let av = val.abs();
                    if av > main_peak {
                        main_peak = av;
                        peak_idx = s0 + offset;
                    }
                }
            }

            // Check for 150–400 µs claw-closure precursor doublet before the main collapse peak
            let has_precursor =
                if cfg.check_precursor_doublet && !hp_2k.is_empty() && pre_max_off > pre_min_off {
                    if peak_idx >= pre_max_off && main_peak > 1e-12 {
                        let p0 = peak_idx - pre_max_off;
                        let p1 = peak_idx - pre_min_off;
                        let pre_peak = hp_2k[p0..p1]
                            .iter()
                            .map(|v| v.abs())
                            .fold(0.0_f64, f64::max);
                        // Estimate quiet local baseline prior to precursor window
                        let baseline_rms = if peak_idx >= base_off_hi {
                            let q0 = peak_idx - base_off_hi;
                            let q1 = peak_idx - base_off_lo;
                            let ms = hp_2k[q0..q1].iter().map(|v| v * v).sum::<f64>()
                                / (q1 - q0).max(1) as f64;
                            ms.sqrt().max(1e-12)
                        } else {
                            (med * 0.5).max(1e-12)
                        };
                        pre_peak >= 0.08 * main_peak
                            && pre_peak <= 0.75 * main_peak
                            && pre_peak > 3.0 * baseline_rms
                    } else {
                        false
                    }
                } else {
                    false
                };

            // Verify 2–10 kHz low-frequency cavitation anchor on the ±100 µs peak core
            // (clamped to [0..n] so boundary peaks still capture a clean 2–10 kHz cycle without
            // pulling in distant neighboring clicks).
            if use_lf_anchor {
                let core_half = ((100e-6) * sample_rate).round().max(4.0) as usize;
                let c0 = peak_idx.saturating_sub(core_half);
                let c1 = (peak_idx + core_half + 1).min(n).max(c0 + 1);
                let lf_ms =
                    lf_band[c0..c1].iter().map(|v| v * v).sum::<f64>() / (c1 - c0).max(1) as f64;
                let hf_ms =
                    hp_2k[c0..c1].iter().map(|v| v * v).sum::<f64>() / (c1 - c0).max(1) as f64;
                let lf_ratio = (lf_ms.sqrt()) / (hf_ms.sqrt().max(1e-18));
                let effective_min = if has_precursor {
                    cfg.lf_anchor_min_ratio.max(0.22)
                } else {
                    cfg.lf_anchor_min_ratio.max(0.28)
                };
                if lf_ratio < effective_min {
                    preserved_nbhf_clicks += 1;
                    continue;
                }
            }

            if has_precursor {
                precursor_doublets_detected += 1;
            }
            impulses_blanked += 1;
            blanked_samples += s1 - s0;
            blanked_intervals_sec.push((s0 as f64 / sample_rate, s1 as f64 / sample_rate));

            // Attenuate flagged shrimp snap smoothly down to HF ambient floor rather than
            // punching a -40 dB dead-silence crater that collapses downstream median noise floors.
            let span_hf_rms = if !hp_2k.is_empty() {
                (hp_2k[s0..s1].iter().map(|v| v * v).sum::<f64>() / (s1 - s0).max(1) as f64)
                    .sqrt()
                    .max(1e-12)
            } else {
                (clean_in[s0..s1].iter().map(|v| v * v).sum::<f64>() / (s1 - s0).max(1) as f64)
                    .sqrt()
                    .max(1e-12)
            };
            let eff_gain = min_gain.max((amb_hf_rms * 0.70 / span_hf_rms).min(0.18));

            for slot in &mut gain[s0..s1] {
                *slot = (*slot).min(eff_gain);
            }
            // Smooth raised-cosine fade-out before s0
            let fade_in_start = s0.saturating_sub(taper_samps);
            let len_l = s0 - fade_in_start;
            for i in 0..len_l {
                let frac = (i as f64 + 1.0) / (len_l as f64 + 1.0);
                let w = 0.5 * (1.0 + (PI * frac).cos()); // 1 -> 0
                let g = eff_gain + (1.0 - eff_gain) * w;
                gain[fade_in_start + i] = gain[fade_in_start + i].min(g);
            }
            // Smooth raised-cosine fade-in after s1
            let fade_out_end = (s1 + taper_samps).min(n);
            let len_r = fade_out_end - s1;
            for i in 0..len_r {
                let frac = (i as f64 + 1.0) / (len_r as f64 + 1.0);
                let w = 0.5 * (1.0 - (PI * frac).cos()); // 0 -> 1
                let g = eff_gain + (1.0 - eff_gain) * w;
                gain[s1 + i] = gain[s1 + i].min(g);
            }
        } else {
            b += 1;
        }
    }

    let cleaned_samples: Vec<f64> = clean_in
        .iter()
        .zip(gain.iter())
        .map(|(&s, &g)| s * g)
        .collect();

    // Estimate vessel / ambient quiet floor (10th percentile of 100 ms RMS windows)
    let floor_win = ((0.10 * sample_rate).round() as usize).clamp(32, n);
    let mut rms_dbs = Vec::new();
    for chunk in cleaned_samples.chunks_exact(floor_win) {
        let mean = chunk.iter().sum::<f64>() / chunk.len() as f64;
        let ms = chunk.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / chunk.len() as f64;
        rms_dbs.push(10.0 * ms.max(1e-30).log10());
    }
    let vessel_floor_db = if !rms_dbs.is_empty() {
        rms_dbs.sort_by(|a, b| a.total_cmp(b));
        rms_dbs[rms_dbs.len() / 10]
    } else {
        -120.0
    };

    let impulse_rate_hz = impulses_blanked as f64 / dur_sec;
    let snaps_per_min = impulse_rate_hz * 60.0;
    let blanked_fraction = blanked_samples as f64 / n as f64;
    let recommended_shrimp_veto =
        impulse_rate_hz >= cfg.shrimp_rate_threshold_hz || excess_kurtosis_2_20khz > 5.0;

    VetoResult {
        cleaned_samples,
        impulses_blanked,
        impulse_rate_hz,
        blanked_fraction,
        vessel_floor_db,
        recommended_shrimp_veto,
        excess_kurtosis_2_20khz,
        snaps_per_min,
        precursor_doublets_detected,
        preserved_nbhf_clicks,
        nyquist_warning,
        blanked_intervals_sec,
    }
}

/// Compute reef snapping-shrimp ecology time series, `2–20 kHz` SPL & excess kurtosis,
/// and diel / crepuscular metrics (Everest et al. 1948; Lillis et al. 2017).
pub fn compute_reef_snap_ecology(
    samples: &[f64],
    sample_rate: f64,
    start_utc_hour: Option<f64>,
    window_sec: f64,
    cfg: &VetoConfig,
) -> ReefSnapEcology {
    if samples.len() < 32 || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return ReefSnapEcology {
            timestamps_sec: Vec::new(),
            snaps_per_min_series: Vec::new(),
            mean_snaps_per_min: 0.0,
            reef_spl_2_20khz_db: -120.0,
            excess_kurtosis_2_20khz: 0.0,
            day_db: None,
            night_db: None,
            day_night_shift_db: 0.0,
            crepuscular_index: 0.0,
        };
    }

    let bp_2_20 = bandpass_biquad(samples, sample_rate, 2_000.0, 20_000.0);
    let excess_kurtosis_2_20khz = excess_kurtosis(&bp_2_20);
    let total_ms = bp_2_20.iter().map(|v| v * v).sum::<f64>() / bp_2_20.len().max(1) as f64;
    let reef_spl_2_20khz_db = 10.0 * total_ms.max(1e-30).log10();

    let win_sec = if window_sec.is_finite() && window_sec > 0.0 {
        window_sec.clamp(0.5, 3600.0)
    } else {
        10.0
    };
    let win_samps = ((win_sec * sample_rate).round() as usize).clamp(64, samples.len());
    let n_windows = (samples.len() / win_samps).max(1);

    let mut timestamps_sec = Vec::with_capacity(n_windows);
    let mut snaps_per_min_series = Vec::with_capacity(n_windows);
    let mut day_pows = Vec::new();
    let mut night_pows = Vec::new();
    let mut crep_spms = Vec::new();
    let mut non_crep_spms = Vec::new();

    for w in 0..n_windows {
        let s0 = w * win_samps;
        let s1 = if w + 1 == n_windows {
            samples.len()
        } else {
            (s0 + win_samps).min(samples.len())
        };
        let slice = &samples[s0..s1];
        let bp_slice = &bp_2_20[s0..s1];
        let t_mid = (s0 as f64 + 0.5 * slice.len() as f64) / sample_rate;

        let veto = detect_and_mask_impulses(slice, sample_rate, cfg);
        let win_pow = bp_slice.iter().map(|v| v * v).sum::<f64>() / bp_slice.len().max(1) as f64;

        timestamps_sec.push(t_mid);
        snaps_per_min_series.push(veto.snaps_per_min);

        if let Some(h0) = start_utc_hour {
            let utc_hr = (h0 + t_mid / 3600.0).rem_euclid(24.0);
            if (6.0..18.0).contains(&utc_hr) {
                day_pows.push(win_pow);
            } else {
                night_pows.push(win_pow);
            }
            if (5.0..7.0).contains(&utc_hr) || (17.0..19.0).contains(&utc_hr) {
                crep_spms.push(veto.snaps_per_min);
            } else {
                non_crep_spms.push(veto.snaps_per_min);
            }
        }
    }

    let mean_snaps_per_min = if snaps_per_min_series.is_empty() {
        0.0
    } else {
        snaps_per_min_series.iter().sum::<f64>() / snaps_per_min_series.len() as f64
    };

    let day_db = if !day_pows.is_empty() {
        let m = day_pows.iter().sum::<f64>() / day_pows.len() as f64;
        Some(10.0 * m.max(1e-30).log10())
    } else {
        None
    };
    let night_db = if !night_pows.is_empty() {
        let m = night_pows.iter().sum::<f64>() / night_pows.len() as f64;
        Some(10.0 * m.max(1e-30).log10())
    } else {
        None
    };
    let day_night_shift_db = match (day_db, night_db) {
        (Some(d), Some(n)) => n - d,
        _ => 0.0,
    };
    let crepuscular_index = if !crep_spms.is_empty() && !non_crep_spms.is_empty() {
        let c = crep_spms.iter().sum::<f64>() / crep_spms.len() as f64;
        let nc = non_crep_spms.iter().sum::<f64>() / non_crep_spms.len() as f64;
        c / nc.max(1e-9)
    } else if !crep_spms.is_empty() {
        1.0
    } else {
        0.0
    };

    ReefSnapEcology {
        timestamps_sec,
        snaps_per_min_series,
        mean_snaps_per_min,
        reef_spl_2_20khz_db,
        excess_kurtosis_2_20khz,
        day_db,
        night_db,
        day_night_shift_db,
        crepuscular_index,
    }
}

/// Export a `ReefSnapEcology` time series and summary metrics to CSV.
pub fn reef_ecology_to_csv(eco: &ReefSnapEcology) -> String {
    let mut out = String::from(
        "timestamp_sec,snaps_per_min,mean_snaps_per_min,reef_spl_2_20khz_db,excess_kurtosis_2_20khz,day_night_shift_db,crepuscular_index\n",
    );
    for (t, spm) in eco
        .timestamps_sec
        .iter()
        .zip(eco.snaps_per_min_series.iter())
    {
        out.push_str(&format!(
            "{:.3},{:.2},{:.2},{:.2},{:.3},{:.2},{:.3}\n",
            t,
            spm,
            eco.mean_snaps_per_min,
            eco.reef_spl_2_20khz_db,
            eco.excess_kurtosis_2_20khz,
            eco.day_night_shift_db,
            eco.crepuscular_index
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapping_shrimp_veto_rejects_at_least_85_pct_of_impulses_and_preserves_tone() {
        let fs = 48_000.0;
        let n = 48_000; // 1.0 s
        let mut rng: u64 = 42;
        let mut sig: Vec<f64> = (0..n)
            .map(|i| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let noise = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.05;
                let t = i as f64 / fs;
                // Continuous 4 kHz dolphin whistle tone
                0.2 * (2.0 * PI * 4000.0 * t).sin() + noise
            })
            .collect();

        // Inject 20 broadband tropical snapping-shrimp cavitation snaps (2–20 kHz, Au & Banks 1998)
        let n_pops = 20usize;
        for k in 0..n_pops {
            let center = 1500 + k * 2200;
            for d in -10isize..=10 {
                let idx = (center as isize + d) as usize;
                let dt = d as f64 / fs;
                let env = (-0.5 * (dt / 55e-6).powi(2)).exp();
                sig[idx] += 6.0 * env * (2.0 * PI * 5_500.0 * dt).cos()
                    + 3.0 * env * (2.0 * PI * 16_000.0 * dt).cos();
            }
        }

        let res = detect_and_mask_impulses(&sig, fs, &VetoConfig::default());
        let detection_frac = res.impulses_blanked as f64 / n_pops as f64;
        assert!(
            detection_frac >= 0.85,
            "Expected >= 85% shrimp pops blanked, got {}/{} ({:.1}%)",
            res.impulses_blanked,
            n_pops,
            detection_frac * 100.0
        );
        assert!(res.recommended_shrimp_veto);
        assert!(res.blanked_fraction < 0.25);

        // Peak amplitude of impulses should drop dramatically
        let peak_before = sig.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let peak_after = res
            .cleaned_samples
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            peak_after < peak_before * 0.25,
            "Expected strong peak attenuation: before={:.2}, after={:.2}",
            peak_before,
            peak_after
        );
    }

    #[test]
    fn cavitation_2_200khz_vetoes_shrimp_with_precursor_and_preserves_130khz_nbhf_clicks() {
        let fs = 300_000.0_f64;
        let n = 300_000; // 1.0 s at 300 kHz (Nyquist = 150 kHz, covers 130 kHz NBHF cleanly)
        let mut rng: u64 = 987_654;
        let mut sig: Vec<f64> = (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.02
            })
            .collect();

        // 1. Inject 20 broadband 2–150 kHz snapping-shrimp snaps with 2–10 kHz LF anchor + 250 µs precursor
        let n_shrimp = 20usize;
        let pre_shift = (250e-6 * fs).round() as isize; // 75 samples
        for k in 0..n_shrimp {
            let center = 6_000 + k * 14_000;
            // Claw-closure precursor lead pulse (250 µs earlier, ~25% amplitude)
            let pre_center = (center as isize - pre_shift) as usize;
            for d in -20isize..=20 {
                let idx = (pre_center as isize + d) as usize;
                let t = d as f64 / fs;
                let env = (-0.5 * (t / 25e-6).powi(2)).exp();
                sig[idx] += 1.8 * env * (2.0 * PI * 6_000.0 * t).cos();
            }
            // Main cavitation bubble collapse (broadband 5 kHz + 40 kHz + 110 kHz)
            for d in -40isize..=40 {
                let idx = (center as isize + d) as usize;
                let t = d as f64 / fs;
                let env = (-0.5 * (t / 30e-6).powi(2)).exp();
                sig[idx] += 6.0 * env * (2.0 * PI * 5_500.0 * t).cos()
                    + 3.0 * env * (2.0 * PI * 45_000.0 * t).cos()
                    + 2.0 * env * (2.0 * PI * 110_000.0 * t).cos();
            }
        }

        // 2. Inject 10 narrowband 130 kHz Indo-Pacific Finless Porpoise NBHF clicks (zero 2–10 kHz energy)
        let n_nbhf = 10usize;
        let mut nbhf_centers = Vec::with_capacity(n_nbhf);
        for k in 0..n_nbhf {
            let center = 13_000 + k * 28_000;
            nbhf_centers.push(center);
            for d in -60isize..=60 {
                let idx = (center as isize + d) as usize;
                let t = d as f64 / fs;
                let env = (-0.5 * (t / 45e-6).powi(2)).exp();
                sig[idx] += 5.0 * env * (2.0 * PI * 130_000.0 * t).cos();
            }
        }

        let res = detect_and_mask_impulses(&sig, fs, &VetoConfig::default());
        let shrimp_rej = res.impulses_blanked as f64 / n_shrimp as f64;
        assert!(
            shrimp_rej >= 0.85,
            "Expected >= 85% shrimp snaps rejected, got {}/{} ({:.1}%)",
            res.impulses_blanked,
            n_shrimp,
            shrimp_rej * 100.0
        );
        assert!(
            res.precursor_doublets_detected >= 15,
            "Expected >= 15 precursor doublets detected, got {}",
            res.precursor_doublets_detected
        );
        assert!(
            res.excess_kurtosis_2_20khz > 5.0,
            "Expected 2-20 kHz excess kurtosis > 5.0, got {:.2}",
            res.excess_kurtosis_2_20khz
        );

        // Verify >= 90% of 130 kHz NBHF porpoise clicks were PRESERVED unattenuated!
        let mut preserved = 0usize;
        for &c in &nbhf_centers {
            let orig_pk = sig[c - 40..=c + 40]
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            let clean_pk = res.cleaned_samples[c - 40..=c + 40]
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            if clean_pk >= 0.90 * orig_pk {
                preserved += 1;
            }
        }
        let nbhf_pres = preserved as f64 / n_nbhf as f64;
        assert!(
            nbhf_pres >= 0.90,
            "Expected >= 90% 130 kHz NBHF clicks preserved, got {}/{} ({:.1}%), preserved_nbhf_clicks={}",
            preserved,
            n_nbhf,
            nbhf_pres * 100.0,
            res.preserved_nbhf_clicks
        );
    }

    #[test]
    fn reef_snap_ecology_measures_snaps_per_min_and_kurtosis() {
        let fs = 48_000.0;
        let dur_sec = 4usize;
        let n = fs as usize * dur_sec;
        let mut rng: u64 = 13579;
        let mut sig: Vec<f64> = (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.02
            })
            .collect();

        // Inject 10 snaps/sec (= 600 snaps/min) of 5 kHz cavitation snaps
        for s in 0..40usize {
            let center = 2_400 + s * 4_700;
            if center + 40 >= n {
                break;
            }
            for d in -25isize..=25 {
                let idx = (center as isize + d) as usize;
                let t = d as f64 / fs;
                let env = (-0.5 * (t / 120e-6).powi(2)).exp();
                sig[idx] += 4.5 * env * (2.0 * PI * 5_000.0 * t).cos();
            }
        }

        let eco = compute_reef_snap_ecology(&sig, fs, Some(18.0), 2.0, &VetoConfig::default());
        assert_eq!(eco.timestamps_sec.len(), 2);
        assert!(
            eco.mean_snaps_per_min >= 480.0 && eco.mean_snaps_per_min <= 720.0,
            "Expected ~600 snaps/min, got {:.1}",
            eco.mean_snaps_per_min
        );
        assert!(
            eco.excess_kurtosis_2_20khz > 5.0,
            "Expected kurtosis > 5.0, got {:.2}",
            eco.excess_kurtosis_2_20khz
        );
        assert!(eco.night_db.is_some());
        let csv = reef_ecology_to_csv(&eco);
        assert!(csv.starts_with("timestamp_sec,snaps_per_min,"));
        assert_eq!(csv.lines().count(), 3);
    }
}
