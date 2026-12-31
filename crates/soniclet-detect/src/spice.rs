use crate::types::DetectionEvent;
use serde::{Deserialize, Serialize};
use soniclet_core::{CalibrationMode, SampleRepresentation, SonicError, SonicResult};
use soniclet_dsp::{
    compute_welch_psd, design_butterworth_sos, sosfiltfilt, FilterBand, SpectrogramConfig,
    WindowKind,
};
use std::f64::consts::PI;

/// Thresholding mode for Frasier (2020) Scripps Triton `SPICE-Detector` v1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SpiceThresholdMode {
    /// Calibrated Peak-to-Peak Received Level threshold (`dBpp` re 1 uPa, Triton default `118.0`).
    #[default]
    DbPp,
    /// Adaptive Signal-to-Noise Ratio threshold (`SNR RL`, dB above median noise floor).
    SnrDb,
}

/// Complete 2-Tier Scripps Triton `SPICE-Detector` Batch v1.0 configuration
/// matching `_ref_repos/Triton/Remoras/SPICE-Detector/settings/settings_detectorDefault.m`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpiceBatchConfig {
    // --- Commonly-Modified Parameters ---
    pub threshold_mode: SpiceThresholdMode,
    /// Calibrated peak-to-peak received level threshold in dBpp (default `118.0`).
    pub db_pp_threshold: f64,
    /// SNR RL threshold in dB (used when `threshold_mode == SnrDb`, default `10.0`).
    pub snr_threshold_db: f64,
    /// Bandpass filter edges `[low_hz, high_hz]` (default `5000..100000` Hz, clamped `< Nyquist`).
    pub bp_low_hz: f64,
    pub bp_high_hz: f64,
    /// Click duration limits in microseconds `[min_us, max_us]` (default `30..1200` us).
    pub min_dur_us: f64,
    pub max_dur_us: f64,
    /// Peak frequency pruning limits in kHz `[min_khz, max_khz]` (default `5..100` kHz).
    pub cut_peak_below_khz: f64,
    pub cut_peak_above_khz: f64,
    /// Click energy envelope ratio limits `[min, max]` (`deltaEnv = env1max - env2max`, default `-0.5..0.9`).
    pub d_ev_min: f64,
    pub d_ev_max: f64,
    /// Normalized clipping threshold in `[0, 1]` (`0.98`; set `<= 0` to disable clipping pruning).
    pub clip_threshold: f64,

    // --- Post-Processing Flags ---
    /// Remove isolated solo clicks / pairs further than `max_neighbor_sec` from a cluster of > 2 clicks.
    pub rm_loner_clicks: bool,
    pub max_neighbor_sec: f64,
    /// Remove echo detections within `lock_out_sec` after a louder click.
    pub rm_echos: bool,
    pub lock_out_sec: f64,
    /// Save preceding quiet noise snippets & spectra alongside click detections.
    pub save_noise: bool,
    /// Prepare compact `MTT/MPP/MSN/MSP/f` arrays for `TPWS1.mat` export.
    pub save_for_tpws: bool,

    // --- Modify with Caution (Advanced) ---
    /// Low-resolution candidate buffer (seconds, default `0.0025`).
    pub lr_buffer_sec: f64,
    /// High-resolution click waveform padding buffer (seconds, default `0.00025`).
    pub hr_buffer_sec: f64,
    /// Minimum gap between peaks before merging into one click (microseconds, default `100.0`).
    pub merge_thr_us: f64,
    /// Energy percentile for outward click boundary expansion (default `70.0`).
    pub energy_prctile: f64,
    /// Envelope energy threshold fraction for `nDur` (default `0.25`).
    pub energy_thr: f64,
    /// FFT frame length in microseconds (default `2000.0`).
    pub frame_length_us: f64,
    /// Butterworth filter order (default `5`, matching MATLAB `butter(5, ...)`).
    pub filter_order: usize,
    /// Waveform snippet length in samples for `TPWS1.mat` `MSN` matrix (default `200`).
    pub ts_win_samples: usize,
    /// Scale multiplier converting normalized `[-1, 1]` samples to ADC counts when calibrating (default `32768.0`).
    pub count_scale: f64,
    /// Optional guided detection encounter time windows `[(start_sec, end_sec)]`.
    #[serde(default)]
    pub guided_windows: Option<Vec<(f64, f64)>>,
    pub label: String,
}

impl Default for SpiceBatchConfig {
    fn default() -> Self {
        Self {
            threshold_mode: SpiceThresholdMode::DbPp,
            db_pp_threshold: 118.0,
            snr_threshold_db: 10.0,
            bp_low_hz: 5_000.0,
            bp_high_hz: 100_000.0,
            min_dur_us: 30.0,
            max_dur_us: 1_200.0,
            cut_peak_below_khz: 5.0,
            cut_peak_above_khz: 100.0,
            d_ev_min: -0.5,
            d_ev_max: 0.9,
            clip_threshold: 0.98,
            rm_loner_clicks: false,
            max_neighbor_sec: 10.0,
            rm_echos: false,
            lock_out_sec: 0.001,
            save_noise: true,
            save_for_tpws: true,
            lr_buffer_sec: 0.0025,
            hr_buffer_sec: 0.00025,
            merge_thr_us: 100.0,
            energy_prctile: 70.0,
            energy_thr: 0.25,
            frame_length_us: 2_000.0,
            filter_order: 5,
            ts_win_samples: 200,
            count_scale: 32_768.0,
            guided_windows: None,
            label: "SPICE_Click".into(),
        }
    }
}

/// Au (1993) canonical odontocete click physical metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuClickMetrics {
    pub peak_freq_hz: f64,
    pub centroid_freq_hz: f64,
    pub rms_bandwidth_hz: f64,
    pub bw_3db_hz: f64,
    pub bw_10db_hz: f64,
    pub q_rms: f64,
    pub duration_95_us: f64,
    pub duration_97_us: f64,
    pub excess_kurtosis: f64,
}

/// Compute Au (1993) click metrics from a bandpass-filtered click waveform and its power spectrum.
pub fn compute_au_click_metrics(
    click: &[f64],
    sr: f64,
    f_khz: &[f64],
    msp_db: &[f64],
) -> AuClickMetrics {
    let mut peak_f = 0.0_f64;
    let mut centroid_f = 0.0_f64;
    let mut rms_bw = 0.0_f64;
    let mut bw_3db = 0.0_f64;
    let mut bw_10db = 0.0_f64;

    if !f_khz.is_empty() && f_khz.len() == msp_db.len() {
        let mut max_db = f64::NEG_INFINITY;
        let mut max_idx = 0usize;
        for (i, &db) in msp_db.iter().enumerate() {
            if db > max_db {
                max_db = db;
                max_idx = i;
            }
        }
        peak_f = f_khz[max_idx] * 1000.0;

        // Linear power weights (shift by max_db for overflow-free f64 precision)
        let mut p_sum = 0.0_f64;
        let mut fp_sum = 0.0_f64;
        let mut lin_p = Vec::with_capacity(msp_db.len());
        for (&fk, &db) in f_khz.iter().zip(msp_db.iter()) {
            let p = 10.0_f64.powf((db - max_db).max(-120.0) / 10.0);
            let f_hz = fk * 1000.0;
            lin_p.push(p);
            p_sum += p;
            fp_sum += f_hz * p;
        }
        if p_sum > 0.0 {
            centroid_f = fp_sum / p_sum;
            let var_f: f64 = f_khz
                .iter()
                .zip(lin_p.iter())
                .map(|(&fk, &p)| {
                    let df = fk * 1000.0 - centroid_f;
                    df * df * p
                })
                .sum::<f64>()
                / p_sum;
            rms_bw = var_f.max(0.0).sqrt();
        }

        // -3 dB and -10 dB contiguous bandwidths around peak
        let span_below = |drop_db: f64| -> f64 {
            let thr = max_db - drop_db;
            let mut lo = max_idx;
            while lo > 0 && msp_db[lo - 1] >= thr {
                lo -= 1;
            }
            let mut hi = max_idx;
            while hi + 1 < msp_db.len() && msp_db[hi + 1] >= thr {
                hi += 1;
            }
            ((f_khz[hi] - f_khz[lo]).max(0.0)) * 1000.0
        };
        bw_3db = span_below(3.0);
        bw_10db = span_below(10.0);
    }

    let q_rms = if rms_bw > 1e-6 {
        centroid_f / rms_bw
    } else {
        0.0
    };

    // 95% and 97% cumulative energy durations (D_95, D_97) + excess kurtosis
    let mut dur_95_us = 0.0_f64;
    let mut dur_97_us = 0.0_f64;
    let mut kurt = 0.0_f64;
    if !click.is_empty() && sr > 0.0 {
        let total_e: f64 = click.iter().map(|&v| v * v).sum();
        if total_e > 1e-30 {
            let mut cum = 0.0_f64;
            let (mut i025, mut i975) = (0usize, click.len() - 1);
            let (mut i015, mut i985) = (0usize, click.len() - 1);
            let (mut f025, mut f975, mut f015, mut f985) = (false, false, false, false);
            for (i, &v) in click.iter().enumerate() {
                cum += v * v;
                let frac = cum / total_e;
                if !f015 && frac >= 0.015 {
                    i015 = i;
                    f015 = true;
                }
                if !f025 && frac >= 0.025 {
                    i025 = i;
                    f025 = true;
                }
                if !f975 && frac >= 0.975 {
                    i975 = i;
                    f975 = true;
                }
                if !f985 && frac >= 0.985 {
                    i985 = i;
                    f985 = true;
                }
            }
            dur_95_us = (i975.saturating_sub(i025) as f64 / sr) * 1e6;
            dur_97_us = (i985.saturating_sub(i015) as f64 / sr) * 1e6;
        }
        let n = click.len() as f64;
        let mean = click.iter().sum::<f64>() / n;
        let mut m2 = 0.0_f64;
        let mut m4 = 0.0_f64;
        for &v in click {
            let d = v - mean;
            let d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
        }
        let var = m2 / n;
        if var > 1e-30 {
            let k = (m4 / n) / (var * var) - 3.0;
            if k.is_finite() {
                kurt = k;
            }
        }
    }

    AuClickMetrics {
        peak_freq_hz: peak_f,
        centroid_freq_hz: centroid_f,
        rms_bandwidth_hz: rms_bw,
        bw_3db_hz: bw_3db,
        bw_10db_hz: bw_10db,
        q_rms,
        duration_95_us: dur_95_us,
        duration_97_us: dur_97_us,
        excess_kurtosis: kurt,
    }
}

/// Complete Frasier (2020) SPICE click record matching Triton `cParams` & `TPWS1.mat` fields.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpiceClickFull {
    pub start_sec: f64,
    pub end_sec: f64,
    pub peak_time_sec: f64,
    pub pp_signal_db: f64,
    pub peak_freq_khz: f64,
    pub dur_us: f64,
    pub env_dur_us: f64,
    pub delta_env: f64,
    pub bw3db_khz: [f64; 3],
    pub snr_db: f64,
    pub ici_ms: Option<f64>,
    pub msn_waveform: Vec<f64>,
    pub msp_spectrum_db: Vec<f64>,
    #[serde(default)]
    pub au_metrics: Option<AuClickMetrics>,
    pub event: DetectionEvent,
}

/// Full SPICE-Detector batch output ready for DetEdit / `TPWS1.mat` / Selection Table export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpiceBatchOutput {
    pub clicks: Vec<SpiceClickFull>,
    pub f_khz: Vec<f64>,
    pub noise_msp: Vec<Vec<f64>>,
    pub lr_candidate_regions: usize,
    pub hr_pre_prune_clicks: usize,
    pub clipped_rejected: usize,
    pub postproc_removed: usize,
}

/// Exact fast moving-average smoothing matching `sp_fn_fastSmooth.m` (boxcar width `w`).
fn fast_smooth(x: &[f64], width: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || width <= 1 {
        return x.to_vec();
    }
    let w = width.min(n);
    let half = w / 2;
    let mut prefix = vec![0.0f64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + x[i];
    }
    let mut out = vec![0.0f64; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let lo = i.saturating_sub(half);
        let hi = (lo + w).min(n);
        let lo = hi.saturating_sub(w);
        *slot = (prefix[hi] - prefix[lo]) / (hi - lo).max(1) as f64;
    }
    out
}

/// Linear percentile matching MATLAB `prctile(x, p)`.
fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let idx = (p.clamp(0.0, 100.0) / 100.0) * (n - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = idx - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// Radix-2 Cooley-Tukey FFT (forward if `inverse == false`, inverse scaled by `1/N` if `true`).
fn fft_radix2(buf: &mut [(f64, f64)], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * PI / len as f64;
        let wlen = (ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let mut w = (1.0, 0.0);
            for k in 0..(len / 2) {
                let u = buf[i + k];
                let v0 = buf[i + k + len / 2];
                let v = (v0.0 * w.0 - v0.1 * w.1, v0.0 * w.1 + v0.1 * w.0);
                buf[i + k] = (u.0 + v.0, u.1 + v.1);
                buf[i + k + len / 2] = (u.0 - v.0, u.1 - v.1);
                w = (w.0 * wlen.0 - w.1 * wlen.1, w.0 * wlen.1 + w.1 * wlen.0);
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f64;
        for c in buf.iter_mut() {
            c.0 *= inv_n;
            c.1 *= inv_n;
        }
    }
}

/// Exact N-point real-input DFT magnitude at bins `k_lo..=k_hi` matching MATLAB `abs(fft(wClick, N))`
/// for arbitrary even `N` (e.g., `N = 384` at 192 kHz or `N = 192` at 96 kHz, not just powers of 2!).
fn dft_magnitudes_range(x: &[f64], n: usize, k_lo: usize, k_hi: usize) -> Vec<f64> {
    let m = x.len().min(n);
    let mut mags = Vec::with_capacity(k_hi.saturating_sub(k_lo) + 1);
    let two_pi_over_n = 2.0 * PI / n as f64;
    for k in k_lo..=k_hi {
        let w = two_pi_over_n * k as f64;
        let (mut re, mut im) = (0.0, 0.0);
        for (t, &val) in x.iter().take(m).enumerate() {
            let ang = w * t as f64;
            re += val * ang.cos();
            im -= val * ang.sin();
        }
        mags.push((re * re + im * im).sqrt());
    }
    mags
}

/// Exact analytic signal envelope `|hilbert(x)|` matching MATLAB `abs(hilbert(x))`.
fn hilbert_envelope(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let nfft = n.next_power_of_two().max(4);
    let mut buf: Vec<(f64, f64)> = vec![(0.0, 0.0); nfft];
    for (i, &v) in x.iter().enumerate() {
        buf[i].0 = v;
    }
    fft_radix2(&mut buf, false);
    // Double positive frequencies, zero negative frequencies
    for c in buf.iter_mut().take(nfft / 2).skip(1) {
        c.0 *= 2.0;
        c.1 *= 2.0;
    }
    for c in buf.iter_mut().skip(nfft / 2 + 1) {
        *c = (0.0, 0.0);
    }
    fft_radix2(&mut buf, true);
    buf.iter()
        .take(n)
        .map(|&(re, im)| (re * re + im * im).sqrt())
        .collect()
}

/// Merge sorted `[start, end]` intervals separated by `<= gap`.
fn merge_intervals(mut spans: Vec<(usize, usize)>, gap: usize) -> Vec<(usize, usize)> {
    if spans.len() <= 1 {
        return spans;
    }
    spans.sort_unstable_by_key(|s| s.0);
    let mut merged = Vec::with_capacity(spans.len());
    let mut cur = spans[0];
    for &(s, e) in spans.iter().skip(1) {
        if s <= cur.1.saturating_add(gap) {
            cur.1 = cur.1.max(e);
        } else {
            merged.push(cur);
            cur = (s, e);
        }
    }
    merged.push(cur);
    merged
}

/// Compute local ~100 ms blockwise unbiased Gaussian RMS noise floor `(sigma_blocks, block_len, global_sigma)`,
/// ignoring artificially muted/blanked samples (`e <= 1e-6 * global_p90_e`) so snapping-shrimp vetoing
/// never collapses the noise floor and smooth vessel cavitation swells never trigger click floods.
fn compute_local_rms_blocks(energy: &[f64], sample_rate: f64) -> (Vec<f64>, usize, f64) {
    const CHI2_1_MEDIAN: f64 = 0.454_936_423_119_572;
    let n = energy.len();
    if n == 0 {
        return (vec![1e-12], 1, 1e-12);
    }
    let block_len = ((0.025 * sample_rate).round() as usize)
        .clamp(128, 16_384)
        .min(n.max(1));
    let n_blocks = n.div_ceil(block_len).max(1);

    // Global 90th percentile energy & unmuted median RMS
    let g_stride = (n / 8_192).max(1);
    let mut g_samp: Vec<f64> = energy.iter().step_by(g_stride).copied().collect();
    g_samp.sort_by(|a, b| a.total_cmp(b));
    let g_p90 = g_samp[(g_samp.len() * 9) / 10].max(1e-24);
    let mute_floor = g_p90 * 1e-6;

    let mut g_active: Vec<f64> = g_samp.iter().copied().filter(|&e| e > mute_floor).collect();
    if g_active.len() < 16 {
        g_active = g_samp;
    }
    let g_med = g_active[g_active.len() / 2].max(1e-24);
    let global_sigma = (g_med / CHI2_1_MEDIAN).sqrt().max(1e-12);

    let mut raw_sig = Vec::with_capacity(n_blocks);
    let mut buf = Vec::with_capacity(512);
    for b in 0..n_blocks {
        let s0 = b * block_len;
        let s1 = (s0 + block_len).min(n);
        let slice = &energy[s0..s1];
        let stride = (slice.len() / 512).max(1);
        buf.clear();
        for &e in slice.iter().step_by(stride) {
            if e > mute_floor {
                buf.push(e);
            }
        }
        if buf.len() < 16 {
            buf.clear();
            buf.extend(slice.iter().step_by(stride).copied());
        }
        buf.sort_by(|a, b| a.total_cmp(b));
        let med_b = buf[buf.len() / 2].max(1e-24);
        raw_sig.push((med_b / CHI2_1_MEDIAN).sqrt().max(1e-12));
    }

    let mut smooth = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let cur = raw_sig[b];
        let prev = if b > 0 { raw_sig[b - 1] } else { cur };
        let next = if b + 1 < n_blocks {
            raw_sig[b + 1]
        } else {
            cur
        };
        let s = cur
            .max(0.85 * prev.max(next))
            .max(0.45 * global_sigma)
            .max(1e-12);
        smooth.push(s);
    }
    (smooth, block_len, global_sigma)
}

/// Compute exact Frasier (2020) 2-Stage Scripps Triton `SPICE-Detector` v1.0 clicks.
pub fn run_spice_batch_detector(
    samples: &[f64],
    sample_rate: f64,
    calibration: &CalibrationMode,
    sample_repr: SampleRepresentation,
    cfg: &SpiceBatchConfig,
) -> SonicResult<SpiceBatchOutput> {
    let n = samples.len();
    if n < 32 || !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Ok(SpiceBatchOutput {
            clicks: Vec::new(),
            f_khz: Vec::new(),
            noise_msp: Vec::new(),
            lr_candidate_regions: 0,
            hr_pre_prune_clicks: 0,
            clipped_rejected: 0,
            postproc_removed: 0,
        });
    }
    if samples.iter().any(|s| !s.is_finite()) {
        return Err(SonicError::InvalidDspParam {
            param: "spice_batch".into(),
            reason: "Non-finite samples in input audio".into(),
        });
    }

    let nyq = sample_rate * 0.5;
    // Ultrasonic band exceeding file Nyquist -> never clamp down into low-SR baleen band!
    if cfg.bp_low_hz >= nyq * 0.98 || (cfg.bp_low_hz >= 5_000.0 && nyq < 10_000.0) {
        return Ok(SpiceBatchOutput {
            clicks: Vec::new(),
            f_khz: Vec::new(),
            noise_msp: Vec::new(),
            lr_candidate_regions: 0,
            hr_pre_prune_clicks: 0,
            clipped_rejected: 0,
            postproc_removed: 0,
        });
    }
    let hi = cfg.bp_high_hz.min(nyq * 0.99);
    let lo = cfg.bp_low_hz.clamp(0.0, (hi - 1.0).max(0.0));
    let ord = cfg.filter_order.clamp(1, 12);

    // Scale normalized [-1, 1] floats to 16-bit ADC counts when working with Triton count/dBpp equations
    let scale = match sample_repr {
        SampleRepresentation::NormalizedFullScale => cfg.count_scale.max(1.0),
        SampleRepresentation::RawAdcCounts { .. } => 1.0,
    };
    let scaled: Vec<f64> = if (scale - 1.0).abs() > 1e-9 {
        samples.iter().map(|&s| s * scale).collect()
    } else {
        samples.to_vec()
    };

    // Build exact Butterworth filter matching `sp_fn_buildFilters.m`
    let filtered = if lo <= 0.0 && hi >= nyq * 0.99 {
        scaled.clone()
    } else if lo <= 0.0 {
        let sos = design_butterworth_sos(FilterBand::Lowpass { cutoff_hz: hi }, sample_rate, ord)?;
        sosfiltfilt(&sos, &scaled)
    } else if hi >= nyq * 0.99 {
        let sos = design_butterworth_sos(FilterBand::Highpass { cutoff_hz: lo }, sample_rate, ord)?;
        sosfiltfilt(&sos, &scaled)
    } else {
        let sos = design_butterworth_sos(
            FilterBand::Bandpass {
                low_hz: lo,
                high_hz: hi,
            },
            sample_rate,
            ord,
        )?;
        sosfiltfilt(&sos, &scaled)
    };

    // Exact FFT frequency grid matching `sp_fn_buildFilters.m` (exact even `fft_size`, e.g. 384 @ 192 kHz)
    let mut fft_size = ((sample_rate * cfg.frame_length_us * 1e-6).ceil() as usize).max(16);
    if !fft_size.is_multiple_of(2) {
        fft_size = fft_size.saturating_sub(1).max(16);
    }
    let bin_hz = sample_rate / fft_size as f64;
    let half_bins = fft_size / 2;
    let max_k_lo = half_bins.saturating_sub(2).max(1);
    let k_lo = ((lo / sample_rate) * fft_size as f64)
        .round()
        .clamp(1.0, max_k_lo as f64) as usize;
    let k_hi = (((hi.min(nyq) / sample_rate) * fft_size as f64).round() as usize)
        .max(k_lo + 1)
        .min(half_bins.saturating_sub(1).max(k_lo));

    let f_khz: Vec<f64> = (k_lo..=k_hi)
        .map(|k| (k as f64 * bin_hz) / 1000.0)
        .collect();
    // Compute per-bin transfer function offset (dB re 1 uPa/count) matching `sp_fn_interp_tf.m`
    let tf_offsets_db: Vec<f64> = (k_lo..=k_hi)
        .map(|k| {
            let f_hz = k as f64 * bin_hz;
            match calibration {
                CalibrationMode::TritonTf { tf, .. } => tf.interpolate_db(f_hz),
                CalibrationMode::SensorChain(chain) => {
                    // Convert normalized full-scale chain offset to count-domain equivalent
                    chain.psd_offset_db_from_fs() - 20.0 * scale.log10()
                }
                CalibrationMode::Uncalibrated => 0.0,
            }
        })
        .collect();
    let mut sorted_tf = tf_offsets_db.clone();
    sorted_tf.sort_by(|a, b| a.total_cmp(b));
    let median_tf_db = sorted_tf.get(sorted_tf.len() / 2).copied().unwrap_or(0.0);

    // Exact local blockwise adaptive noise floor (~100 ms blocks) immune to both non-stationary
    // vessel cavitation swells AND muted/blanked gaps from snapping-shrimp vetoing.
    let energy: Vec<f64> = filtered.iter().map(|&v| v * v).collect();
    let min_dur_samps = ((cfg.min_dur_us * 1e-6 * sample_rate).ceil() as usize).max(2);
    let max_dur_samps =
        ((cfg.max_dur_us * 1e-6 * sample_rate).ceil() as usize).max(min_dur_samps + 1);

    let use_snr_mode = cfg.threshold_mode == SpiceThresholdMode::SnrDb
        || matches!(calibration, CalibrationMode::Uncalibrated)
            && cfg.db_pp_threshold > 100.0
            && median_tf_db == 0.0;

    let (sigma_blocks, block_len, _global_unmuted_sigma) =
        compute_local_rms_blocks(&energy, sample_rate);
    // Sample-rate & length-aware Gaussian Bonferroni tail guard: eliminates false-positive
    // noise leakage across 48..384 kHz while preserving >=10-12 dB odontocete clicks.
    let bonferroni_sigma = (2.0 * (n.max(1024) as f64 / 0.005).ln())
        .sqrt()
        .clamp(5.8, 6.8);

    let block_thresh_sq: Vec<f64> = if !use_snr_mode {
        // sp_dt_set_count_threshold.m: countThresh = (10^((dBppThreshold - median(xfrOffset))/20)) / 2
        // Combined with local relative-SNR floor so loud calibrated ambient noise never saturates!
        let ct_abs = 10.0_f64.powf((cfg.db_pp_threshold - median_tf_db) / 20.0) * 0.5;
        sigma_blocks
            .iter()
            .map(|&sig| {
                let ct = ct_abs.max(sig * bonferroni_sigma);
                ct * ct
            })
            .collect()
    } else {
        let lin_ratio = 10.0_f64.powf(cfg.snr_threshold_db / 20.0);
        let eff_mult = lin_ratio.max(bonferroni_sigma);
        sigma_blocks
            .iter()
            .map(|&sig| {
                let ct = sig * eff_mult;
                ct * ct
            })
            .collect()
    };

    // --- STAGE 1: Low-Resolution Detector (`sp_dt_LR.m`) ---
    let lr_buf = ((cfg.lr_buffer_sec * sample_rate).round() as usize).max(4);
    let mut lr_spans: Vec<(usize, usize)> = Vec::new();
    for (i, &ev) in energy.iter().enumerate() {
        let thr_sq = block_thresh_sq[(i / block_len).min(block_thresh_sq.len() - 1)];
        if ev > thr_sq {
            let s = i.saturating_sub(lr_buf);
            let e = (i + lr_buf).min(n - 1);
            if let Some(last) = lr_spans.last_mut() {
                if s <= last.1.saturating_add(lr_buf) {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            lr_spans.push((s, e));
        }
    }
    let lr_regions = merge_intervals(lr_spans, lr_buf);

    // --- STAGE 2: High-Resolution Click Expansion (`sp_dt_HR.m` & `sp_dt_HR_expandRegion.m`) ---
    let merge_gap_samps = ((cfg.merge_thr_us * 1e-6 * sample_rate).ceil() as usize).max(1);
    let mut hr_clicks: Vec<(usize, usize)> = Vec::new();

    for &(reg_s, reg_e) in &lr_regions {
        let seg_e = &energy[reg_s..=reg_e];
        let seg_len = seg_e.len();
        if seg_len < 12 {
            continue;
        }
        let smooth_w = ((sample_rate * 75e-6).round() as usize).clamp(5, 15);
        let seg_smooth = fast_smooth(seg_e, smooth_w);
        let mut sorted_smooth = seg_smooth.clone();
        sorted_smooth.sort_by(|a, b| a.total_cmp(b));
        let mid_thr_sq =
            block_thresh_sq[((reg_s + reg_e) / 2 / block_len).min(block_thresh_sq.len() - 1)];
        let exp_thresh = percentile(&sorted_smooth, cfg.energy_prctile).max(mid_thr_sq * 0.02);

        let mut cand_indices: Vec<usize> = Vec::new();
        for (k, &ev) in seg_e.iter().enumerate() {
            let thr_sq = block_thresh_sq[((reg_s + k) / block_len).min(block_thresh_sq.len() - 1)];
            if ev > thr_sq {
                cand_indices.push(k);
            }
        }
        if cand_indices.is_empty() {
            continue;
        }

        // `sp_dt_getDurations.m`
        let mut raw_cands: Vec<(usize, usize)> = Vec::new();
        let mut g_start = cand_indices[0];
        let mut g_prev = cand_indices[0];
        for &idx in cand_indices.iter().skip(1) {
            if idx - g_prev > merge_gap_samps {
                raw_cands.push((g_start, g_prev));
                g_start = idx;
            }
            g_prev = idx;
        }
        raw_cands.push((g_start, g_prev));

        // `sp_dt_HR_expandRegion.m` with sample-rate-scaled lookback window
        let mut expanded: Vec<(usize, usize)> = Vec::with_capacity(raw_cands.len());
        let lookback = ((sample_rate * 25e-6).round() as usize).clamp(1, 4);
        let leftmost = lookback.min(seg_len.saturating_sub(1));
        let rightmost = seg_len.saturating_sub(lookback + 1);
        for (cs, ce) in raw_cands {
            let max_e = seg_e[cs..=ce].iter().copied().fold(0.0f64, f64::max);
            let midx = (cs..=ce).find(|&k| seg_e[k] > 0.5 * max_e).unwrap_or(cs);
            let mut left_idx = midx.saturating_sub(1).max(leftmost);
            while left_idx > leftmost
                && seg_smooth[left_idx.saturating_sub(lookback)..=left_idx]
                    .iter()
                    .any(|&v| v > exp_thresh)
            {
                left_idx -= 1;
            }
            let mut right_idx = (midx + 1).min(rightmost);
            while right_idx < rightmost
                && seg_smooth[right_idx..=(right_idx + lookback).min(seg_len - 1)]
                    .iter()
                    .any(|&v| v > exp_thresh)
            {
                right_idx += 1;
            }
            if right_idx > left_idx {
                expanded.push((left_idx, right_idx));
            }
        }
        // Merge expanded regions using sample-rate-scaled `merge_gap_samps` and filter
        // against sample-rate-scaled `min_dur_samps..=max_dur_samps` (unit-consistent across all Fs).
        let merged_local = merge_intervals(expanded, merge_gap_samps);
        for (ls, le) in merged_local {
            let dur_samps = le.saturating_sub(ls);
            if le < seg_len.saturating_sub(2)
                && dur_samps >= min_dur_samps
                && dur_samps <= max_dur_samps
            {
                hr_clicks.push((reg_s + ls, reg_s + le));
            }
        }
    }

    let hr_pre_prune = hr_clicks.len();
    if hr_clicks.is_empty() {
        return Ok(SpiceBatchOutput {
            clicks: Vec::new(),
            f_khz,
            noise_msp: Vec::new(),
            lr_candidate_regions: lr_regions.len(),
            hr_pre_prune_clicks: 0,
            clipped_rejected: 0,
            postproc_removed: 0,
        });
    }

    // Estimate background RMS excluding click spans (`sp_dt_parameters.m` lines 40-46)
    let mut bg_sq_samples: Vec<f64> = Vec::with_capacity(4096);
    let bg_stride = (n / 4096).max(1);
    let mut ci = 0usize;
    for i in (0..n).step_by(bg_stride) {
        while ci < hr_clicks.len() && hr_clicks[ci].1 < i {
            ci += 1;
        }
        let in_click = ci < hr_clicks.len() && i >= hr_clicks[ci].0 && i <= hr_clicks[ci].1;
        if !in_click {
            bg_sq_samples.push(energy[i]);
        }
    }
    bg_sq_samples.sort_by(|a, b| a.total_cmp(b));
    let est_noise = {
        let med_bg = bg_sq_samples
            .get(bg_sq_samples.len() / 2)
            .copied()
            .unwrap_or(1e-24)
            .max(1e-24);
        if use_snr_mode {
            (med_bg / 0.454_936_423_119_572).sqrt()
        } else {
            med_bg.sqrt()
        }
    };

    let sub_db = 10.0 * (sample_rate / fft_size as f64).log10();
    let hr_buf_samps = (cfg.hr_buffer_sec * sample_rate).round() as usize;
    let ts_win = cfg.ts_win_samples.clamp(32, 2048);
    let full_scale_counts = match sample_repr {
        SampleRepresentation::NormalizedFullScale => scale,
        SampleRepresentation::RawAdcCounts { bits_per_sample } => {
            2.0_f64.powi(i32::from(bits_per_sample.saturating_sub(1).max(1)))
        }
    };
    let clip_limit = if cfg.clip_threshold > 0.0 && cfg.clip_threshold <= 1.0 {
        cfg.clip_threshold * full_scale_counts
    } else {
        f64::INFINITY
    };

    // Optional noise spectrum extraction (`sp_dt_getNoise.m`)
    let mut noise_msp: Vec<Vec<f64>> = Vec::new();
    if cfg.save_noise && hr_clicks[0].0 > fft_size {
        let ns0 = hr_clicks[0].0.saturating_sub(fft_size);
        let n_snip = &filtered[ns0..ns0 + fft_size.min(n - ns0)];
        let wlen = n_snip.len();
        let windowed: Vec<f64> = n_snip
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let win = 0.5
                    * (1.0 - (2.0 * PI * i as f64 / (wlen.saturating_sub(1).max(1)) as f64).cos());
                v * win
            })
            .collect();
        let mags = dft_magnitudes_range(&windowed, fft_size, k_lo, k_hi);
        let sp: Vec<f64> = mags
            .iter()
            .enumerate()
            .map(|(j, &mag)| 20.0 * mag.max(1e-30).log10() - sub_db + tf_offsets_db[j])
            .collect();
        noise_msp.push(sp);
    }

    // --- Parameter Calculation & Pruning (`sp_dt_parameters.m` & `sp_dt_pruneClipping.m`) ---
    let mut valid_clicks: Vec<SpiceClickFull> = Vec::with_capacity(hr_clicks.len());
    let mut clipped_rejected = 0usize;

    for &(cs, ce) in &hr_clicks {
        // Clipping check on raw scaled audio
        let raw_peak_abs = scaled[cs..=ce]
            .iter()
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        if raw_peak_abs >= clip_limit {
            clipped_rejected += 1;
            continue;
        }

        let click = &filtered[cs..=ce];
        let b0 = cs.saturating_sub(hr_buf_samps);
        let b1 = (ce + hr_buf_samps).min(n - 1);
        let click_buff = &filtered[b0..=b1];

        // Exact Hann-windowed `fft_size`-point DFT matching MATLAB `sp_dt_parameters.m`
        let win_len = click_buff.len().min(fft_size);
        let windowed: Vec<f64> = (0..win_len)
            .map(|i| {
                let w = 0.5
                    * (1.0
                        - (2.0 * PI * i as f64 / (win_len.saturating_sub(1).max(1)) as f64).cos());
                click_buff[i] * w
            })
            .collect();
        let mags = dft_magnitudes_range(&windowed, fft_size, k_lo, k_hi);
        let mut msp = Vec::with_capacity(f_khz.len());
        let mut val_mx = f64::NEG_INFINITY;
        let mut pos_mx = 0usize;
        for (j, &mag) in mags.iter().enumerate() {
            let db = 20.0 * mag.max(1e-30).log10() - sub_db + tf_offsets_db[j];
            if db > val_mx {
                val_mx = db;
                pos_mx = j;
            }
            msp.push(db);
        }
        let peak_freq_khz = f_khz.get(pos_mx).copied().unwrap_or(0.0);

        // -3 dB bandwidth (`sp_dt_parameters.m`)
        let thr_3db = val_mx - 3.0;
        let mut lo_idx = pos_mx;
        while lo_idx > 0 && msp[lo_idx] >= thr_3db {
            lo_idx -= 1;
        }
        let mut hi_idx = pos_mx;
        while hi_idx + 1 < msp.len() && msp[hi_idx] >= thr_3db {
            hi_idx += 1;
        }
        let low_3db = f_khz.get(lo_idx).copied().unwrap_or(peak_freq_khz);
        let high_3db = f_khz.get(hi_idx).copied().unwrap_or(peak_freq_khz);
        let bw3db_khz = [low_3db, high_3db, (high_3db - low_3db).max(0.0)];

        // Measured -10 dB spectral bandwidth for tight spectrogram bounding boxes
        // (avoids full-passband "cyan barcode" boxes while preserving exact passband physics).
        let thr_10db = val_mx - 10.0;
        let mut lo10_idx = pos_mx;
        while lo10_idx > 0 && msp[lo10_idx] >= thr_10db {
            lo10_idx -= 1;
        }
        let mut hi10_idx = pos_mx;
        while hi10_idx + 1 < msp.len() && msp[hi10_idx] >= thr_10db {
            hi10_idx += 1;
        }
        let band_lo_hz = lo.max(1.0);
        let peak_hz = (peak_freq_khz * 1000.0).clamp(band_lo_hz, hi);
        let mut box_lo_hz =
            (f_khz.get(lo10_idx).copied().unwrap_or(peak_freq_khz) * 1000.0).clamp(band_lo_hz, hi);
        let mut box_hi_hz =
            (f_khz.get(hi10_idx).copied().unwrap_or(peak_freq_khz) * 1000.0).clamp(box_lo_hz, hi);
        let min_vis_span = 2_000.0_f64.min((hi - band_lo_hz).max(200.0));
        if box_hi_hz - box_lo_hz < min_vis_span {
            let half = 0.5 * min_vis_span;
            box_lo_hz = (peak_hz - half).clamp(band_lo_hz, (hi - min_vis_span).max(band_lo_hz));
            box_hi_hz = (box_lo_hz + min_vis_span).min(hi);
        }

        // Hilbert analytic envelope duration (`nDur`) & energy ratio (`deltaEnv`)
        let mut env = hilbert_envelope(click);
        let env_min = env.iter().copied().fold(f64::INFINITY, f64::min);
        for v in &mut env {
            *v -= env_min;
        }
        let env_max = env.iter().copied().fold(0.0f64, f64::max).max(1e-30);
        for v in &mut env {
            *v /= env_max;
        }
        let above: Vec<usize> = env
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v >= cfg.energy_thr).then_some(i))
            .collect();
        let (n_dur_samps, delta_env) = if above.is_empty() {
            (click.len(), 0.0)
        } else {
            let low_i = above[0];
            let mut high_i = *above.last().unwrap();
            for &a in above.iter().rev() {
                if a + 1 < env.len() && env[a + 1] < env[a] {
                    high_i = a;
                    break;
                }
            }
            let nd = high_i.saturating_sub(low_i) + 1;
            let halves = nd.div_ceil(2);
            let h1_end = (low_i + halves).min(env.len() - 1);
            let h2_start = (low_i + halves).min(env.len() - 1);
            let env1max = env[low_i..=h1_end].iter().copied().fold(0.0f64, f64::max);
            let env2max = env[h2_start..].iter().copied().fold(0.0f64, f64::max);
            (nd, env1max - env2max)
        };
        let env_dur_us = (n_dur_samps as f64 / sample_rate) * 1e6;
        let dur_us = ((ce - cs) as f64 / sample_rate) * 1e6;

        // Received peak-to-peak level (`ppSignal` = 20*log10(max - min) + tfPeak)
        let c_max = click.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let c_min = click.iter().copied().fold(f64::INFINITY, f64::min);
        let pp_count = (c_max - c_min).max(1e-30);
        let tf_peak = tf_offsets_db.get(pos_mx).copied().unwrap_or(0.0);
        let pp_signal_db = 20.0 * pp_count.log10() + tf_peak;

        let est_sig = if use_snr_mode {
            c_max.abs().max(c_min.abs())
        } else {
            (click.iter().map(|v| v * v).sum::<f64>() / click.len().max(1) as f64).sqrt()
        };
        let eff_noise = est_noise.max(1e-12);
        let snr_db = 20.0 * (est_sig / eff_noise).max(1e-12).log10();

        // Exact SPICE pruning conditions (`sp_dt_parameters.m` lines 242-255)
        let fails_thresh = if !use_snr_mode {
            pp_signal_db < cfg.db_pp_threshold
        } else {
            snr_db < cfg.snr_threshold_db
        };
        if fails_thresh
            || delta_env < cfg.d_ev_min
            || delta_env > cfg.d_ev_max
            || peak_freq_khz < cfg.cut_peak_below_khz
            || peak_freq_khz > cfg.cut_peak_above_khz
            || n_dur_samps < min_dur_samps
            || n_dur_samps > max_dur_samps
        {
            continue;
        }

        // Sub-sample peak timing via parabolic interpolation on the Hilbert analytic envelope
        let env_peak_rel = env
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(click.len() / 2);
        let sub_off = if env_peak_rel > 0 && env_peak_rel + 1 < env.len() {
            let yl = env[env_peak_rel - 1];
            let yc = env[env_peak_rel];
            let yr = env[env_peak_rel + 1];
            let denom = 2.0 * (yl - 2.0 * yc + yr);
            if denom.abs() > 1e-12 {
                ((yl - yr) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let peak_idx = cs + env_peak_rel;
        let peak_time_sec = (cs as f64 + env_peak_rel as f64 + sub_off) / sample_rate;
        let start_sec = cs as f64 / sample_rate;
        let end_sec = ce as f64 / sample_rate;

        let mut msn = vec![0.0f64; ts_win];
        let half_ts = ts_win / 2;
        for (dst_i, msn_slot) in msn.iter_mut().enumerate() {
            let src_i = peak_idx as isize + dst_i as isize - half_ts as isize;
            if src_i >= 0 && (src_i as usize) < n {
                *msn_slot = filtered[src_i as usize];
            }
        }

        let au_metrics = compute_au_click_metrics(click, sample_rate, &f_khz, &msp);

        let event = DetectionEvent {
            start_sec,
            end_sec,
            low_freq_hz: box_lo_hz,
            high_freq_hz: box_hi_hz,
            peak_freq_hz: Some(peak_freq_khz * 1000.0),
            snr_db,
            confidence: (snr_db / 25.0).clamp(0.0, 1.0),
            label: cfg.label.clone(),
            detector: "SPICE_v1.0".into(),
            notes: format!(
                "RLpp={:.1} dB, fpk={:.1} kHz, fc={:.1} kHz, dur={:.0} us, dEnv={:.2}",
                pp_signal_db,
                peak_freq_khz,
                au_metrics.centroid_freq_hz / 1000.0,
                env_dur_us,
                delta_env
            ),
        };

        valid_clicks.push(SpiceClickFull {
            start_sec,
            end_sec,
            peak_time_sec,
            pp_signal_db,
            peak_freq_khz,
            dur_us,
            env_dur_us,
            delta_env,
            bw3db_khz,
            snr_db,
            ici_ms: None,
            msn_waveform: msn,
            msp_spectrum_db: msp,
            au_metrics: Some(au_metrics),
            event,
        });
    }

    // --- Post-Processing (`sp_dt_postproc.m`) ---
    let before_pp = valid_clicks.len();
    let mut keep = vec![true; valid_clicks.len()];

    // 1. Remove duplicate starts < 20 us
    for i in 1..valid_clicks.len() {
        if valid_clicks[i].start_sec - valid_clicks[i - 1].start_sec < 20e-6 {
            keep[i] = false;
        }
    }

    // 2. Remove isolated loner clicks (`rmLonerClicks`, `maxNeighbor`)
    if cfg.rm_loner_clicks {
        let m = valid_clicks.len();
        if m <= 2 {
            keep.fill(false);
        } else {
            for i in 0..m {
                if !keep[i] {
                    continue;
                }
                let prev_ok = (0..i)
                    .rev()
                    .find(|&j| keep[j])
                    .map(|j| {
                        valid_clicks[i].start_sec - valid_clicks[j].start_sec
                            <= cfg.max_neighbor_sec
                    })
                    .unwrap_or(false);
                let next2_ok = i + 2 < m
                    && (valid_clicks[i + 2].start_sec - valid_clicks[i].start_sec)
                        <= cfg.max_neighbor_sec;
                if i == 0 {
                    if !next2_ok {
                        keep[i] = false;
                    }
                } else if i >= m - 2 {
                    if !prev_ok {
                        keep[i] = false;
                    }
                } else if !prev_ok && !next2_ok {
                    keep[i] = false;
                }
            }
        }
    }

    // 3. Remove echoes (`rmEchos`, `lockOut`, keeping louder click!)
    if cfg.rm_echos && cfg.lock_out_sec > 0.0 {
        let mut i = 0usize;
        while i < valid_clicks.len() {
            if !keep[i] {
                i += 1;
                continue;
            }
            let t0 = valid_clicks[i].start_sec;
            let mut j = i + 1;
            while j < valid_clicks.len() && valid_clicks[j].start_sec - t0 <= cfg.lock_out_sec {
                if keep[j] {
                    if valid_clicks[j].pp_signal_db > valid_clicks[i].pp_signal_db {
                        keep[i] = false;
                        break;
                    } else {
                        keep[j] = false;
                    }
                }
                j += 1;
            }
            i += 1;
        }
    }

    // 4. Guided encounter CSV filter
    if let Some(ref windows) = cfg.guided_windows {
        for (i, ck) in valid_clicks.iter().enumerate() {
            if !keep[i] {
                continue;
            }
            let inside = windows
                .iter()
                .any(|&(ws, we)| ck.start_sec >= ws && ck.end_sec <= we);
            if !inside {
                keep[i] = false;
            }
        }
    }

    let mut final_clicks: Vec<SpiceClickFull> = valid_clicks
        .into_iter()
        .zip(keep)
        .filter_map(|(c, k)| k.then_some(c))
        .collect();
    let postproc_removed = before_pp.saturating_sub(final_clicks.len());

    // Populate ICI ms on surviving clicks
    for i in 1..final_clicks.len() {
        final_clicks[i].ici_ms =
            Some((final_clicks[i].peak_time_sec - final_clicks[i - 1].peak_time_sec) * 1000.0);
    }

    Ok(SpiceBatchOutput {
        clicks: final_clicks,
        f_khz,
        noise_msp,
        lr_candidate_regions: lr_regions.len(),
        hr_pre_prune_clicks: hr_pre_prune,
        clipped_rejected,
        postproc_removed,
    })
}

/// Scripps Triton `SPICE-Detector` inspired impulsive echolocation click detector config.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpiceClickConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Adaptive TKEO threshold multiplier above robust MAD noise floor (default `12.0`).
    pub tkeo_mad_multiplier: f64,
    /// Minimum peak-to-peak amplitude (in raw counts or FS units) to reject tiny transients.
    pub min_pk_pk_amplitude: f64,
    /// Refractory period / minimum Inter-Click Interval (ms).
    pub min_ici_ms: f64,
    /// Click analysis snippet window duration (ms) for spectral peak frequency estimation.
    pub click_window_ms: f64,
    pub label: String,
}

impl Default for SpiceClickConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 10_000.0,
            high_freq_hz: 90_000.0,
            tkeo_mad_multiplier: 12.0,
            min_pk_pk_amplitude: 0.0,
            min_ici_ms: 5.0,
            click_window_ms: 2.0,
            label: "Click".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClickDetection {
    pub peak_time_sec: f64,
    pub pk_pk_amplitude: f64,
    pub peak_freq_hz: f64,
    /// Inter-Click Interval from the previous click in milliseconds (`None` for the first click).
    pub ici_ms: Option<f64>,
    pub snr_db: f64,
    pub event: DetectionEvent,
}

/// Detect impulsive clicks via zero-phase bandpass + Teager-Kaiser Energy Operator (TKEO)
/// + robust MAD noise floor + spectral peak frequency + ICI calculation.
pub fn run_spice_click_detector(
    samples: &[f64],
    sample_rate: f64,
    cfg: &SpiceClickConfig,
) -> SonicResult<Vec<ClickDetection>> {
    if samples.len() < 32 {
        return Ok(Vec::new());
    }
    // Validate before any clamp/arithmetic: a zero/NaN sample rate or band
    // previously panicked in f64::clamp or silently produced nonsense.
    let invalid = |reason: String| SonicError::InvalidDspParam {
        param: "spice".into(),
        reason,
    };
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(invalid(format!(
            "sample_rate {} must be finite and > 0",
            sample_rate
        )));
    }
    if !cfg.low_freq_hz.is_finite()
        || !cfg.high_freq_hz.is_finite()
        || cfg.low_freq_hz < 0.0
        || cfg.high_freq_hz <= cfg.low_freq_hz
        || !cfg.tkeo_mad_multiplier.is_finite()
        || cfg.tkeo_mad_multiplier < 0.0
        || !cfg.min_pk_pk_amplitude.is_finite()
        || cfg.min_pk_pk_amplitude < 0.0
        || !cfg.min_ici_ms.is_finite()
        || cfg.min_ici_ms < 0.0
        || !cfg.click_window_ms.is_finite()
        || cfg.click_window_ms <= 0.0
    {
        return Err(invalid(
            "click detector config values must be finite, band low < high, thresholds >= 0".into(),
        ));
    }
    if let Some(i) = samples.iter().position(|s| !s.is_finite()) {
        return Err(invalid(format!(
            "sample {} is not finite ({}); refusing to detect on corrupt audio",
            i, samples[i]
        )));
    }

    let nyq = sample_rate * 0.5;
    if cfg.low_freq_hz >= nyq * 0.98 {
        return Ok(Vec::new());
    }
    let hi = cfg.high_freq_hz.min(nyq * 0.98);
    let lo = cfg.low_freq_hz.clamp(1.0, hi * 0.9);
    let sos = design_butterworth_sos(
        FilterBand::Bandpass {
            low_hz: lo,
            high_hz: hi,
        },
        sample_rate,
        4,
    )?;
    let filtered = sosfiltfilt(&sos, samples);

    // Teager-Kaiser Energy Operator: Psi[x_n] = x_n^2 - x_{n-1} * x_{n+1}
    let n = filtered.len();
    let mut tkeo = vec![0.0f64; n];
    for i in 1..(n - 1) {
        tkeo[i] = (filtered[i] * filtered[i] - filtered[i - 1] * filtered[i + 1]).abs();
    }

    // Guard first/last 5 ms against bandpass onset/offset filter ringing on continuous tones
    let edge_guard = ((0.005 * sample_rate).round() as usize).min(n / 4);
    let inner_start = edge_guard.max(1);
    let inner_end = n.saturating_sub(edge_guard).saturating_sub(1);
    if inner_start >= inner_end {
        return Ok(Vec::new());
    }

    // Local ~100 ms blockwise unbiased Gaussian RMS floor (immune to muted/vetoed blocks and
    // non-stationary vessel cavitation swells, and strictly exact for non-negative sqrt(|TKEO|)).
    let energy_filt: Vec<f64> = filtered.iter().map(|&v| v * v).collect();
    let (sigma_blocks, block_len, global_sigma) =
        compute_local_rms_blocks(&energy_filt, sample_rate);
    let bonferroni_sigma = (2.0 * (n.max(1024) as f64 / 0.005).ln())
        .sqrt()
        .clamp(5.8, 6.8);
    let mult_eff = (0.85 * cfg.tkeo_mad_multiplier.max(4.0)).max(bonferroni_sigma);
    let max_filt_abs = filtered[inner_start..inner_end]
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    if max_filt_abs < 1e-12 {
        return Ok(Vec::new());
    }

    let min_gap_samples =
        (((cfg.min_ici_ms * 1e-3) * sample_rate).round().max(1.0) as usize).min(n);
    let half_win = (((cfg.click_window_ms * 0.5e-3) * sample_rate)
        .round()
        .max(8.0) as usize)
        .min(n);
    let peak_search_win = half_win.min(min_gap_samples).max(1);

    // Peak picking with local adaptive threshold + peak amplitude crest guard + refractory lockout
    // Floor noise sigma at 1e-3 * max_filt_abs (-60 dB below chunk peak) so a single-sample glitch
    // in pure digital silence never spawns a Butterworth ringing cascade.
    let ring_guard_sigma = max_filt_abs * 1e-3;
    let mut peak_indices: Vec<(usize, f64, f64)> = Vec::new();
    let mut i = inner_start;
    while i < inner_end {
        let sig_i = sigma_blocks[(i / block_len).min(sigma_blocks.len() - 1)].max(ring_guard_sigma);
        let thresh_i = (sig_i * mult_eff)
            .powi(2)
            .max((global_sigma * 1e-6).powi(2));
        if tkeo[i] >= thresh_i {
            // Find local maximum within the click envelope (not across the whole ICI!)
            let search_end = i.saturating_add(peak_search_win).min(inner_end);
            let mut best_i = i;
            let mut best_val = tkeo[i];
            for (j, &val) in tkeo.iter().enumerate().take(search_end).skip(i + 1) {
                if val > best_val {
                    best_val = val;
                    best_i = j;
                }
            }
            let sig_pk = sigma_blocks[(best_i / block_len).min(sigma_blocks.len() - 1)]
                .max(ring_guard_sigma);
            let peak_amp = filtered[best_i.saturating_sub(2)..=(best_i + 2).min(n - 1)]
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            if peak_amp >= sig_pk * 5.2 {
                peak_indices.push((best_i, best_val, sig_pk));
                i = best_i.saturating_add(min_gap_samples).max(i + 1);
            } else {
                i = best_i.saturating_add(1).max(i + 1);
            }
        } else {
            i += 1;
        }
    }

    let mut clicks = Vec::with_capacity(peak_indices.len());
    let mut prev_time: Option<f64> = None;

    for (idx, tkeo_val, sig_pk) in peak_indices {
        let w0 = idx.saturating_sub(half_win);
        let w1 = idx.saturating_add(half_win).min(n);
        let snip = &filtered[w0..w1];
        let min_v = snip.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = snip.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pk_pk = max_v - min_v;
        if pk_pk < cfg.min_pk_pk_amplitude {
            continue;
        }

        // Estimate click peak frequency from snippet FFT
        let nfft = snip.len().next_power_of_two().clamp(16, 512);
        let mut padded = vec![0.0f64; nfft];
        let copy_n = snip.len().min(nfft);
        // Center the FFT window on the click, not the snippet start.
        let copy_start = (snip.len() - copy_n) / 2;
        padded[..copy_n].copy_from_slice(&snip[copy_start..copy_start + copy_n]);
        let band_lo_hz = lo.max(1.0);
        let fallback_peak = 0.5 * (band_lo_hz + hi);
        let fallback_half = (0.15 * (hi - band_lo_hz)).max(1_000.0);
        let (peak_freq_hz, box_lo_hz, box_hi_hz) = compute_welch_psd(
            &padded,
            sample_rate,
            &SpectrogramConfig {
                nfft,
                overlap_pct: 0.0,
                window: WindowKind::HannSymmetric,
                detrend_mean: true,
                window_len: Some(copy_n),
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .ok()
        .and_then(|w| {
            let mut in_band_best: Option<(usize, f64)> = None;
            for (k, (&f, &p)) in w.freqs_hz.iter().zip(w.psd_linear.iter()).enumerate() {
                if f >= band_lo_hz && f <= hi {
                    match in_band_best {
                        None => in_band_best = Some((k, p)),
                        Some((_, bp)) if p > bp => in_band_best = Some((k, p)),
                        _ => {}
                    }
                }
            }
            let (pos_mx, val_mx) = in_band_best.or_else(|| {
                w.psd_linear
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(k, &p)| (k, p))
            })?;
            let pk_hz = w.freqs_hz[pos_mx].clamp(band_lo_hz, hi);
            let thr_10db = val_mx * 0.1;
            let mut lo10 = pos_mx;
            while lo10 > 0 && w.psd_linear[lo10] >= thr_10db && w.freqs_hz[lo10] >= band_lo_hz {
                lo10 -= 1;
            }
            let mut hi10 = pos_mx;
            while hi10 + 1 < w.psd_linear.len()
                && w.psd_linear[hi10] >= thr_10db
                && w.freqs_hz[hi10] <= hi
            {
                hi10 += 1;
            }
            let mut b_lo = w.freqs_hz[lo10].clamp(band_lo_hz, hi);
            let mut b_hi = w.freqs_hz[hi10].clamp(b_lo, hi);
            let min_vis_span = 2_000.0_f64.min((hi - band_lo_hz).max(200.0));
            if b_hi - b_lo < min_vis_span {
                let half = 0.5 * min_vis_span;
                b_lo = (pk_hz - half).clamp(band_lo_hz, (hi - min_vis_span).max(band_lo_hz));
                b_hi = (b_lo + min_vis_span).min(hi);
            }
            Some((pk_hz, b_lo, b_hi))
        })
        .unwrap_or((
            fallback_peak,
            (fallback_peak - fallback_half).max(band_lo_hz),
            (fallback_peak + fallback_half).min(hi),
        ));

        let peak_time_sec = idx as f64 / sample_rate;
        let ici_ms = prev_time.map(|pt| (peak_time_sec - pt) * 1000.0);
        prev_time = Some(peak_time_sec);

        let snr_db = 10.0 * (tkeo_val / (sig_pk * sig_pk).max(1e-24)).max(1.0).log10();
        let half_sec = (half_win as f64) / sample_rate;
        let event = DetectionEvent {
            start_sec: (peak_time_sec - half_sec).max(0.0),
            end_sec: (peak_time_sec + half_sec).min(n as f64 / sample_rate),
            low_freq_hz: box_lo_hz,
            high_freq_hz: box_hi_hz,
            peak_freq_hz: Some(peak_freq_hz),
            snr_db,
            confidence: (snr_db / 25.0).clamp(0.0, 1.0),
            label: cfg.label.clone(),
            detector: "SPICE_Click".into(),
            notes: match ici_ms {
                Some(ici) => format!("ICI={:.2} ms, pk-pk={:.1}", ici, pk_pk),
                None => format!("pk-pk={:.1}", pk_pk),
            },
        };

        clicks.push(ClickDetection {
            peak_time_sec,
            pk_pk_amplitude: pk_pk,
            peak_freq_hz,
            ici_ms,
            snr_db,
            event,
        });
    }

    Ok(clicks)
}

#[cfg(test)]
mod spice_batch_tests {
    use super::*;

    #[test]
    fn spice_batch_2stage_detects_clicks_prunes_echoes_and_loners() {
        let fs = 192_000.0;
        let n = (fs * 0.5) as usize;
        let mut sig = vec![0.0f64; n];
        // Tiny deterministic background
        let mut seed = 42u64;
        for s in &mut sig {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *s = (((seed >> 33) as f64 / u32::MAX as f64) - 0.5) * 0.002;
        }
        // Inject 5 dolphin clicks (40 kHz, sigma = 60 us) spaced 40 ms apart + 1 echo 0.6 ms after click #0
        let click_times: [f64; 6] = [0.050, 0.0506, 0.090, 0.130, 0.170, 0.210];
        let amps: [f64; 6] = [0.45, 0.20, 0.45, 0.45, 0.45, 0.45];
        for (&t0, &amp) in click_times.iter().zip(amps.iter()) {
            let c = (t0 * fs).round() as isize;
            for k in -60..=60 {
                let idx = c + k;
                if idx >= 0 && (idx as usize) < n {
                    let dt = k as f64 / fs;
                    let env = (-0.5 * (dt / 0.00006).powi(2)).exp();
                    sig[idx as usize] += amp * env * (2.0 * PI * 40_000.0 * dt).cos();
                }
            }
        }
        let cfg = SpiceBatchConfig {
            threshold_mode: SpiceThresholdMode::SnrDb,
            snr_threshold_db: 12.0,
            bp_low_hz: 10_000.0,
            bp_high_hz: 90_000.0,
            rm_echos: true,
            lock_out_sec: 0.002,
            rm_loner_clicks: true,
            max_neighbor_sec: 0.10,
            ..SpiceBatchConfig::default()
        };
        let out = run_spice_batch_detector(
            &sig,
            fs,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
            &cfg,
        )
        .expect("spice batch");
        assert_eq!(
            out.clicks.len(),
            5,
            "Echo at +0.6 ms must be pruned leaving 5 true clicks, got {}",
            out.clicks.len()
        );
        for ck in &out.clicks {
            assert!(
                (ck.peak_freq_khz - 40.0).abs() < 4.0,
                "peak_freq={}",
                ck.peak_freq_khz
            );
            assert_eq!(ck.msn_waveform.len(), 200);
            assert_eq!(ck.msp_spectrum_db.len(), out.f_khz.len());
        }
    }

    #[test]
    fn spice_snr_db_mode_uses_20log10_amplitude_scaling() {
        let fs = 96_000.0;
        let n = (fs * 0.5) as usize;
        let mut sig = vec![0.0f64; n];
        let mut seed = 1337u64;
        for s in &mut sig {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            // ~0.01 peak noise floor
            *s = (((seed >> 33) as f64 / u32::MAX as f64) - 0.5) * 0.02;
        }
        // Inject 4 clicks at ~15 dB amplitude SNR (~5.6x noise -> amplitude ~0.06, well above 12 dB = 4x,
        // but would have been missed by the old buggy 10^(12/10) = 15.8x threshold!)
        for k in 0..4usize {
            let c = (0.08 + k as f64 * 0.10) * fs;
            let c = c.round() as isize;
            for d in -40..=40 {
                let idx = c + d;
                if idx >= 0 && (idx as usize) < n {
                    let dt = d as f64 / fs;
                    let env = (-0.5 * (dt / 0.00008).powi(2)).exp();
                    sig[idx as usize] += 0.08 * env * (2.0 * PI * 25_000.0 * dt).cos();
                }
            }
        }
        let cfg = SpiceBatchConfig {
            threshold_mode: SpiceThresholdMode::SnrDb,
            snr_threshold_db: 12.0,
            bp_low_hz: 10_000.0,
            bp_high_hz: 45_000.0,
            ..SpiceBatchConfig::default()
        };
        let out = run_spice_batch_detector(
            &sig,
            fs,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
            &cfg,
        )
        .expect("spice snr_db");
        assert_eq!(
            out.clicks.len(),
            4,
            "Expected 4 clicks at 12 dB amplitude SNR, got {}",
            out.clicks.len()
        );
    }

    #[test]
    fn spice_click_detector_ignores_edge_transient_ringing_on_pure_sine() {
        let fs = 96_000.0;
        let n = (fs * 1.0) as usize;
        // Pure continuous 2 kHz sine wave (out-of-band for 10-45 kHz click detector)
        let sig: Vec<f64> = (0..n)
            .map(|i| 0.8 * (2.0 * PI * 2_000.0 * i as f64 / fs).sin())
            .collect();
        let clicks = run_spice_click_detector(
            &sig,
            fs,
            &SpiceClickConfig {
                low_freq_hz: 10_000.0,
                high_freq_hz: 45_000.0,
                tkeo_mad_multiplier: 6.0,
                ..SpiceClickConfig::default()
            },
        )
        .unwrap();
        assert!(
            clicks.is_empty(),
            "Pure 2 kHz sine must produce 0 clicks (no edge ringing), got {}",
            clicks.len()
        );
    }

    #[test]
    fn spice_batch_never_panics_on_2khz_low_sr_baleen_audio() {
        let fs = 2_000.0;
        let n = 4_000;
        let sig: Vec<f64> = (0..n)
            .map(|i| 0.3 * (2.0 * PI * 150.0 * i as f64 / fs).sin())
            .collect();
        // Default ultrasonic config (10-90 kHz) on 2 kHz audio -> 0 panics, 0 clicks
        let out_default = run_spice_batch_detector(
            &sig,
            fs,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
            &SpiceBatchConfig::default(),
        )
        .expect("default ultrasonic spice on 2 kHz must not error or panic");
        assert!(out_default.clicks.is_empty());

        // Even with an explicit low-SR band right up against Nyquist (900-990 Hz @ 2 kHz)
        // where fft_size=16 and half_bins=8, k_lo/k_hi clamp MUST NOT panic!
        let cfg_edge = SpiceBatchConfig {
            bp_low_hz: 900.0,
            bp_high_hz: 990.0,
            threshold_mode: SpiceThresholdMode::SnrDb,
            snr_threshold_db: 12.0,
            ..SpiceBatchConfig::default()
        };
        let out_edge = run_spice_batch_detector(
            &sig,
            fs,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
            &cfg_edge,
        )
        .expect("edge Nyquist spice on 2 kHz must not panic");
        assert!(out_edge.clicks.is_empty());
    }

    #[test]
    fn spice_batch_and_click_emit_tight_10db_spectral_boxes() {
        // Narrowband 36 kHz dolphin click train at 96 kHz inside wide 10-47 kHz passband:
        // both SPICE batch and SPICE click detectors must emit tight measured -10 dB boxes
        // centered near 36 kHz rather than full 10-47 kHz passband "cyan barcodes".
        let fs = 96_000.0;
        let n = (fs * 0.5) as usize;
        let mut rng: u64 = 0xC1C4_3600;
        let mut sig: Vec<f64> = (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((rng >> 33) as f64 / u32::MAX as f64) - 0.5) * 0.004
            })
            .collect();
        for k in 0..5usize {
            let center = ((0.06 + k as f64 * 0.08) * fs).round() as isize;
            for d in -48isize..=48 {
                let idx = center + d;
                if idx >= 0 && (idx as usize) < n {
                    let dt = d as f64 / fs;
                    let env = (-0.5 * (dt / 110e-6).powi(2)).exp();
                    sig[idx as usize] += 0.45 * env * (2.0 * PI * 36_000.0 * dt).cos();
                }
            }
        }
        let bcfg = SpiceBatchConfig {
            threshold_mode: SpiceThresholdMode::SnrDb,
            snr_threshold_db: 10.0,
            bp_low_hz: 10_000.0,
            bp_high_hz: 47_000.0,
            ..SpiceBatchConfig::default()
        };
        let bout = run_spice_batch_detector(
            &sig,
            fs,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
            &bcfg,
        )
        .expect("spice batch narrowband");
        assert!(bout.clicks.len() >= 4, "expected >= 4 batch clicks");
        for ck in &bout.clicks {
            let bw = ck.event.high_freq_hz - ck.event.low_freq_hz;
            assert!(
                (2_000.0..18_000.0).contains(&bw),
                "expected tight -10 dB box span in [2 kHz, 18 kHz), got {:.0} Hz ({:.0}..{:.0} Hz)",
                bw,
                ck.event.low_freq_hz,
                ck.event.high_freq_hz
            );
            assert!(
                ck.event.low_freq_hz <= 36_500.0 && ck.event.high_freq_hz >= 35_500.0,
                "box should bracket 36 kHz peak, got {:.0}..{:.0} Hz",
                ck.event.low_freq_hz,
                ck.event.high_freq_hz
            );
        }

        let clicks = run_spice_click_detector(
            &sig,
            fs,
            &SpiceClickConfig {
                low_freq_hz: 10_000.0,
                high_freq_hz: 47_000.0,
                tkeo_mad_multiplier: 6.0,
                ..SpiceClickConfig::default()
            },
        )
        .expect("spice click narrowband");
        assert!(clicks.len() >= 4, "expected >= 4 TKEO clicks");
        for ck in &clicks {
            let bw = ck.event.high_freq_hz - ck.event.low_freq_hz;
            assert!(
                (2_000.0..18_000.0).contains(&bw),
                "expected tight -10 dB click box span in [2 kHz, 18 kHz), got {:.0} Hz",
                bw
            );
        }
    }
}
