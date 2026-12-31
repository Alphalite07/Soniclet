use crate::spice::ClickDetection;
use crate::types::DetectionEvent;
use serde::{Deserialize, Serialize};
use soniclet_core::{CalibrationMode, SampleRepresentation};
use soniclet_dsp::{
    compute_welch_psd, design_butterworth_sos, sosfiltfilt, FilterBand, SpectrogramConfig,
    SpectrogramResult, WindowKind,
};
use std::collections::HashMap;

// ============================================================================
// 1. PAMGUARD CLICK CLASSIFIERS (BASIC / RAINBOWCLICK + BEAKED WHALE SWEEP)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PamGuardClickPreset {
    /// Narrow-Band High-Frequency clicks (Harbour Porpoise / Kogia: 110–150 kHz vs. 40–90 kHz control).
    NbhfPorpoiseKogia,
    /// Beaked Whale upsweep FM clicks (Cuvier's Zc / Blainville's Md: 25–55 kHz, positive sweep rate).
    BeakedWhaleSweep,
    /// Sperm Whale regular clicks (2–15 kHz, 0.4–2.0 s ICI).
    SpermWhale,
    /// General Delphinid echolocation clicks (15–80 kHz broadband).
    Delphinid,
}

impl PamGuardClickPreset {
    pub fn name(self) -> &'static str {
        match self {
            PamGuardClickPreset::NbhfPorpoiseKogia => "NBHF Porpoise / Kogia (110-150 kHz)",
            PamGuardClickPreset::BeakedWhaleSweep => "Beaked Whale FM Sweep (25-55 kHz)",
            PamGuardClickPreset::SpermWhale => "Sperm Whale (2-15 kHz)",
            PamGuardClickPreset::Delphinid => "Delphinid Broadband (15-80 kHz)",
        }
    }
}

/// Full classified click record matching PAMGuard Click Classifier + Triton `LabelVis`/`DetEdit` (`MSN`/`MSP`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifiedClick {
    pub click: ClickDetection,
    pub species_class: String,
    /// PAMGuard Basic Classifier: energy ratio (dB) of Test Band vs. Control Band.
    pub test_control_ratio_db: f64,
    /// PAMGuard Sweep Classifier: zero-crossing instantaneous frequency sweep rate (kHz / ms).
    pub sweep_rate_khz_per_ms: f64,
    /// Captured normalized click waveform snippet (`MSN`) for LabelVis / DetEdit QA.
    pub waveform_snippet: Vec<f32>,
    /// Captured click spectrum in dB (`MSP`) for concatenated click spectrogram & clustering.
    pub spectrum_db: Vec<f32>,
    /// PAMGuard Click Train Identification (CTI) group ID.
    pub train_id: Option<usize>,
    /// Unsupervised cluster ID (Chinese Whispers / ClusterTool).
    pub cluster_id: Option<usize>,
    /// Optional acoustic bearing (0–180 deg) from stereo TDOA localizer.
    pub bearing_deg: Option<f64>,
}

/// Run PAMGuard's Basic (Test-vs-Control Band) AND Frequency-Sweep Click Classifiers on detected clicks,
/// extracting `MSN` waveforms and `MSP` spectra for LabelVis / DetEdit & ClusterTool.
pub fn classify_clicks_pamguard(
    samples: &[f64],
    sample_rate: f64,
    clicks: &[ClickDetection],
    preset: PamGuardClickPreset,
) -> Vec<ClassifiedClick> {
    let half_w = ((0.0012 * sample_rate).round() as usize).clamp(16, 256);
    let nfft = (half_w * 2).next_power_of_two().clamp(64, 512);

    let (test_band, ctrl_band, min_ratio_db, min_sweep) = match preset {
        PamGuardClickPreset::NbhfPorpoiseKogia => {
            ((110_000.0, 150_000.0), (40_000.0, 90_000.0), 6.0, -999.0)
        }
        PamGuardClickPreset::BeakedWhaleSweep => {
            ((25_000.0, 55_000.0), (2_000.0, 18_000.0), 10.0, 3.0)
        }
        PamGuardClickPreset::SpermWhale => ((2_000.0, 15_000.0), (20_000.0, 40_000.0), 4.0, -999.0),
        PamGuardClickPreset::Delphinid => ((15_000.0, 80_000.0), (1_000.0, 10_000.0), 6.0, -999.0),
    };

    // Pre-design bandpass filter for Beaked Whale FM sweep core measurement
    let bw_sos = if preset == PamGuardClickPreset::BeakedWhaleSweep && sample_rate > 52_000.0 {
        let bp_hi = (sample_rate * 0.48).min(60_000.0);
        let bp_lo = 22_000.0_f64.min(bp_hi * 0.75);
        design_butterworth_sos(
            FilterBand::Bandpass {
                low_hz: bp_lo,
                high_hz: bp_hi,
            },
            sample_rate,
            2,
        )
        .ok()
    } else {
        None
    };

    clicks
        .iter()
        .map(|clk| {
            let center = (clk.peak_time_sec * sample_rate).round() as usize;
            let s0 = center.saturating_sub(half_w);
            let s1 = (center + half_w).min(samples.len());
            let raw = &samples[s0..s1];

            // Normalize waveform snippet (`MSN`)
            let peak = raw
                .iter()
                .map(|v| v.abs())
                .fold(0.0f64, f64::max)
                .max(1e-12);
            let waveform_snippet: Vec<f32> = raw.iter().map(|&v| (v / peak) as f32).collect();

            // Zero-crossing instantaneous frequency sweep rate (kHz / ms) — PAMGuard Sweep Classifier!
            // For Beaked Whale FM sweeps, measure across the bandpassed click core and verify duration >= 100 us
            // so ultra-brief broadband snapping shrimp spikes are rejected while noisy tails never corrupt the slope.
            let (sweep_rate_khz_per_ms, eff_dur_us) = if let Some(ref sos) = bw_sos {
                if raw.len() >= 16 {
                    let bp = sosfiltfilt(sos, raw);
                    measure_bandpassed_click_core_sweep(&bp, sample_rate)
                } else {
                    (0.0, 0.0)
                }
            } else {
                (
                    compute_zero_crossing_sweep_khz_per_ms(raw, sample_rate),
                    999.0,
                )
            };

            // Compute click spectrum (`MSP`)
            let mut padded = vec![0.0f64; nfft];
            let take = raw.len().min(nfft);
            padded[..take].copy_from_slice(&raw[..take]);
            let (spectrum_db, test_control_ratio_db) = compute_welch_psd(
                &padded,
                sample_rate,
                &SpectrogramConfig {
                    nfft,
                    overlap_pct: 0.0,
                    window: WindowKind::HannSymmetric,
                    detrend_mean: true,
                    window_len: None,
                },
                &CalibrationMode::Uncalibrated,
                SampleRepresentation::NormalizedFullScale,
            )
            .map(|w| {
                let band_p = |lo: f64, hi: f64| -> f64 {
                    let mut s = 0.0;
                    let mut c = 0usize;
                    for (k, &f) in w.freqs_hz.iter().enumerate() {
                        if f >= lo && f <= hi {
                            s += w.psd_linear[k];
                            c += 1;
                        }
                    }
                    if c > 0 {
                        s / c as f64
                    } else {
                        1e-300
                    }
                };
                let p_test = band_p(test_band.0, test_band.1);
                let p_ctrl = band_p(ctrl_band.0, ctrl_band.1);
                let ratio_db = 10.0 * (p_test.max(1e-300) / p_ctrl.max(1e-300)).log10();
                let spec_f32 = w.psd_db.into_iter().map(|v| v as f32).collect();
                (spec_f32, ratio_db)
            })
            .unwrap_or_else(|_| (vec![0.0; nfft / 2 + 1], 0.0));

            let duration_ok =
                preset != PamGuardClickPreset::BeakedWhaleSweep || eff_dur_us >= 140.0;
            let matched = test_control_ratio_db >= min_ratio_db
                && sweep_rate_khz_per_ms >= min_sweep
                && duration_ok;
            let species_class = if matched {
                match preset {
                    PamGuardClickPreset::NbhfPorpoiseKogia => "NBHF_Porpoise_Kogia".into(),
                    PamGuardClickPreset::BeakedWhaleSweep => "BeakedWhale_FM".into(),
                    PamGuardClickPreset::SpermWhale => "SpermWhale_Click".into(),
                    PamGuardClickPreset::Delphinid => "Delphinid_Click".into(),
                }
            } else {
                "Unclassified_Click".into()
            };

            ClassifiedClick {
                click: clk.clone(),
                species_class,
                test_control_ratio_db,
                sweep_rate_khz_per_ms,
                waveform_snippet,
                spectrum_db,
                train_id: None,
                cluster_id: None,
                bearing_deg: None,
            }
        })
        .collect()
}

/// Extract the high-energy pulse core around the peak amplitude of a bandpassed click,
/// returning `(sweep_rate_khz_per_ms, eff_dur_us)` unaffected by surrounding background noise.
fn measure_bandpassed_click_core_sweep(bp: &[f64], sr: f64) -> (f64, f64) {
    if bp.len() < 12 || sr <= 0.0 {
        return (0.0, 0.0);
    }
    // Short sliding peak envelope (~30 us half-window) to isolate the click pulse cleanly from noise tails
    let env_half = ((0.00003 * sr).round() as usize).clamp(2, 12);
    let mut env = vec![0.0_f64; bp.len()];
    let mut peak_idx = 0usize;
    let mut peak_val = 0.0_f64;
    for (i, slot) in env.iter_mut().enumerate() {
        let a = i.saturating_sub(env_half);
        let b = (i + env_half + 1).min(bp.len());
        let mut mx = 0.0_f64;
        for &v in &bp[a..b] {
            let av = v.abs();
            if av > mx {
                mx = av;
            }
        }
        *slot = mx;
        if mx > peak_val {
            peak_val = mx;
            peak_idx = i;
        }
    }
    if peak_val <= 1e-12 {
        return (0.0, 0.0);
    }

    let thr = peak_val * 0.20;
    let mut left = peak_idx;
    while left > 0 && env[left - 1] >= thr {
        left -= 1;
    }
    let mut right = peak_idx;
    while right + 1 < bp.len() && env[right + 1] >= thr {
        right += 1;
    }

    let eff_dur_us = (right.saturating_sub(left) as f64 / sr) * 1_000_000.0;
    let core = &bp[left..=right];
    if core.len() < 8 {
        return (0.0, eff_dur_us);
    }
    let mut zc_times_ms = Vec::new();
    for i in 1..core.len() {
        if (core[i - 1] <= 0.0 && core[i] > 0.0) || (core[i - 1] >= 0.0 && core[i] < 0.0) {
            let frac = core[i - 1].abs() / (core[i - 1].abs() + core[i].abs()).max(1e-12);
            zc_times_ms.push(((i as f64 - 1.0 + frac) / sr) * 1000.0);
        }
    }
    if zc_times_ms.len() < 4 {
        return (0.0, eff_dur_us);
    }
    let mut pts = Vec::with_capacity(zc_times_ms.len() - 1);
    for w in zc_times_ms.windows(2) {
        let dt_ms = (w[1] - w[0]).max(1e-4);
        let f_khz = 0.5 / dt_ms;
        if (15.0..=75.0).contains(&f_khz) {
            pts.push((0.5 * (w[0] + w[1]), f_khz));
        }
    }
    if pts.len() < 3 {
        return (0.0, eff_dur_us);
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let num: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let den_x: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let den_y: f64 = pts.iter().map(|p| (p.1 - my).powi(2)).sum();
    // Require coherent linear FM upsweep (R^2 >= 0.30) to reject random-phase broadband shrimp spikes
    let r2 = if den_x > 1e-12 && den_y > 1e-12 {
        (num * num) / (den_x * den_y)
    } else {
        0.0
    };
    let slope = if den_x > 1e-12 && r2 >= 0.30 {
        num / den_x
    } else {
        0.0
    };
    (slope, eff_dur_us)
}

fn compute_zero_crossing_sweep_khz_per_ms(x: &[f64], sr: f64) -> f64 {
    if x.len() < 8 {
        return 0.0;
    }
    let mut zc_times_ms = Vec::new();
    for i in 1..x.len() {
        if (x[i - 1] <= 0.0 && x[i] > 0.0) || (x[i - 1] >= 0.0 && x[i] < 0.0) {
            let frac = x[i - 1].abs() / (x[i - 1].abs() + x[i].abs()).max(1e-12);
            zc_times_ms.push(((i as f64 - 1.0 + frac) / sr) * 1000.0);
        }
    }
    if zc_times_ms.len() < 4 {
        return 0.0;
    }
    // Instantaneous frequency at half-cycle midpoints: f_inst (kHz) = 1 / (2 * dt_ms)
    let mut pts = Vec::with_capacity(zc_times_ms.len() - 1);
    for w in zc_times_ms.windows(2) {
        let dt_ms = (w[1] - w[0]).max(1e-4);
        let t_mid = 0.5 * (w[0] + w[1]);
        let f_khz = 0.5 / dt_ms;
        pts.push((t_mid, f_khz));
    }
    // Ordinary least-squares linear regression slope (kHz / ms)
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let num: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let den: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    if den > 1e-12 {
        num / den
    } else {
        0.0
    }
}

/// PAMGuard Click Train Identification (CTI): groups clicks sharing consistent ICI into numbered trains.
pub fn identify_click_trains(
    clicks: &mut [ClassifiedClick],
    max_ici_ms: f64,
    ici_tolerance_frac: f64,
    min_train_clicks: usize,
) -> usize {
    if clicks.len() < min_train_clicks {
        return 0;
    }
    let mut next_train = 1usize;
    let mut i = 0usize;
    while i + 1 < clicks.len() {
        let ici0 = (clicks[i + 1].click.peak_time_sec - clicks[i].click.peak_time_sec) * 1000.0;
        if ici0 > 0.0 && ici0 <= max_ici_ms {
            let mut j = i + 1;
            let mut running_ici = ici0;
            while j + 1 < clicks.len() {
                let next_ici =
                    (clicks[j + 1].click.peak_time_sec - clicks[j].click.peak_time_sec) * 1000.0;
                if (next_ici - running_ici).abs() / running_ici.max(1e-3) <= ici_tolerance_frac {
                    running_ici = 0.7 * running_ici + 0.3 * next_ici;
                    j += 1;
                } else {
                    break;
                }
            }
            if j - i + 1 >= min_train_clicks {
                for slot in &mut clicks[i..=j] {
                    slot.train_id = Some(next_train);
                }
                next_train += 1;
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    next_train - 1
}

/// Scripps Triton `ClusterTool` Chinese Whispers graph clustering over normalized click spectra (`MSP`).
///
/// Applies DC-bin exclusion (bin 0 is dominated by `detrend_mean` cancellation noise) and two passes
/// of a 3-bin triangular smoothing kernel (`[0.25, 0.5, 0.25]`, equivalent to a 5-bin binomial
/// spectral envelope filter) prior to Z-score + L2 normalization. This suppresses the ~5.57 dB
/// single-periodogram bin-to-bin Rayleigh variance while preserving narrowband and broadband click
/// spectral shapes (`MSP`) so acoustically similar clicks merge and distinct species stay separate.
pub fn chinese_whispers_cluster_clicks(
    clicks: &mut [ClassifiedClick],
    cosine_threshold: f32,
    max_iters: usize,
) -> usize {
    let n = clicks.len();
    if n == 0 {
        return 0;
    }
    // Spectral envelope smoothing (skip DC bin 0 when len > 4, 2x [0.25, 0.5, 0.25]) + Z-score + L2
    let norms: Vec<Vec<f32>> = clicks
        .iter()
        .map(|c| {
            let src = if c.spectrum_db.len() > 4 {
                &c.spectrum_db[1..]
            } else {
                &c.spectrum_db[..]
            };
            let mut cur: Vec<f32> = src.to_vec();
            if cur.len() >= 3 {
                let mut tmp = cur.clone();
                for _ in 0..2 {
                    tmp[0] = cur[0];
                    tmp[cur.len() - 1] = cur[cur.len() - 1];
                    for k in 1..(cur.len() - 1) {
                        tmp[k] = 0.25 * cur[k - 1] + 0.5 * cur[k] + 0.25 * cur[k + 1];
                    }
                    std::mem::swap(&mut cur, &mut tmp);
                }
            }
            let m = cur.iter().sum::<f32>() / cur.len().max(1) as f32;
            for x in &mut cur {
                *x -= m;
            }
            let norm = cur.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-9);
            for x in &mut cur {
                *x /= norm;
            }
            cur
        })
        .collect();

    // Build similarity adjacency graph
    let mut adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            let sim: f32 = norms[i].iter().zip(&norms[j]).map(|(&a, &b)| a * b).sum();
            if sim >= cosine_threshold {
                adj[i].push((j, sim));
                adj[j].push((i, sim));
            }
        }
    }

    // Chinese Whispers iterative majority weighted label propagation (deterministic tie-breaking)
    let mut labels: Vec<usize> = (0..n).collect();
    for _ in 0..max_iters.max(1) {
        let mut changed = false;
        for i in 0..n {
            if adj[i].is_empty() {
                continue;
            }
            let mut weights: HashMap<usize, f32> = HashMap::new();
            for &(nbr, w) in &adj[i] {
                *weights.entry(labels[nbr]).or_insert(0.0) += w;
            }
            if let Some((&best_lbl, _)) = weights
                .iter()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
            {
                if labels[i] != best_lbl {
                    labels[i] = best_lbl;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Re-index cluster IDs compactly (0, 1, 2, ...)
    let mut remap: HashMap<usize, usize> = HashMap::new();
    for (i, &lbl) in labels.iter().enumerate() {
        let next = remap.len();
        let cid = *remap.entry(lbl).or_insert(next);
        clicks[i].cluster_id = Some(cid);
    }
    remap.len()
}

// ============================================================================
// 2. PAMGUARD WHISTLE & MOAN DETECTOR (DUAL-ALPHA NOISE + RIDGE CONTOUR TRACKER)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhistleMoanConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// SNR threshold (dB above dual-time-constant adaptive background floor).
    pub snr_threshold_db: f64,
    pub min_duration_sec: f64,
    pub min_contour_bins: usize,
}

impl Default for WhistleMoanConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 1500.0,
            high_freq_hz: 20_000.0,
            snr_threshold_db: 8.0,
            min_duration_sec: 0.08,
            min_contour_bins: 6,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhistleContour {
    pub points_time_freq: Vec<(f64, f64)>,
    pub start_freq_hz: f64,
    pub end_freq_hz: f64,
    pub min_freq_hz: f64,
    pub max_freq_hz: f64,
    pub duration_sec: f64,
    pub mean_slope_hz_per_sec: f64,
    pub inflection_points: usize,
    pub event: DetectionEvent,
}

/// PAMGuard 4-Stage Spectrogram Denoiser for tonal whistle/moan extraction:
/// 1. 3-frame temporal median filter (suppresses 1–2 frame broadband clicks/shrimp impulses)
/// 2. Dual-time-constant adaptive background subtraction initialized at per-frequency `q25`
/// 3. Cross-frequency local median subtraction (suppresses residual broadband streaks)
/// 4. Separable 3x3 Gaussian smoothing (`[0.25, 0.5, 0.25]`)
///
/// Returns a row-major `ntime * (k_hi - k_lo)` SNR matrix in dB.
pub fn denoise_spectrogram_4stage(spec: &SpectrogramResult, k_lo: usize, k_hi: usize) -> Vec<f64> {
    let nb = k_hi.saturating_sub(k_lo);
    if spec.ntime == 0 || nb == 0 {
        return Vec::new();
    }
    let nt = spec.ntime;

    // Stage 1: 3-frame temporal median per bin (rejects single-frame impulsive clicks)
    let mut s1 = vec![0.0_f64; nt * nb];
    for t in 0..nt {
        let tm = t.saturating_sub(1);
        let tp = (t + 1).min(nt - 1);
        for b in 0..nb {
            let a = spec.psd_db_f32[tm * spec.nfreq + k_lo + b] as f64;
            let c = spec.psd_db_f32[t * spec.nfreq + k_lo + b] as f64;
            let d = spec.psd_db_f32[tp * spec.nfreq + k_lo + b] as f64;
            let med = if a <= c {
                if c <= d {
                    c
                } else if a <= d {
                    d
                } else {
                    a
                }
            } else if a <= d {
                a
            } else if c <= d {
                d
            } else {
                c
            };
            s1[t * nb + b] = med;
        }
    }

    // Stage 2: Per-frequency Huber-clamped dual-alpha adaptive background subtraction
    // Initialized at per-frequency temporal median (not q25) and symmetrically clamped on
    // downward Rayleigh fades so deep -20 dB spectral nulls cannot latch `bg[b]` downward
    // and fabricate phantom horizontal whistles in stationary noise.
    let mut bg = vec![0.0_f64; nb];
    let mut col_buf = Vec::with_capacity(nt);
    for b in 0..nb {
        col_buf.clear();
        for t in 0..nt {
            col_buf.push(s1[t * nb + b]);
        }
        col_buf.sort_by(|a, c| a.total_cmp(c));
        bg[b] = col_buf[col_buf.len() / 2];
    }

    let mut s2 = vec![0.0_f64; nt * nb];
    let alpha_bg = 0.05_f64;
    let alpha_sig = 0.005_f64;
    for t in 0..nt {
        for b in 0..nb {
            let val = s1[t * nb + b];
            let snr = val - bg[b];
            s2[t * nb + b] = snr;
            if snr >= 6.0 {
                bg[b] += alpha_sig * snr.min(6.0);
            } else {
                bg[b] += alpha_bg * snr.clamp(-3.0, 3.0);
            }
        }
    }

    // Stage 3: Cross-frequency local median subtraction (knocks down broadband surges)
    let mut s3 = s2.clone();
    if nb >= 17 {
        let mut fbuf = Vec::with_capacity(17);
        for t in 0..nt {
            let row = &s2[t * nb..(t + 1) * nb];
            for b in 0..nb {
                let lo = b.saturating_sub(8);
                let hi = (b + 9).min(nb);
                fbuf.clear();
                fbuf.extend_from_slice(&row[lo..hi]);
                fbuf.sort_by(|a, c| a.total_cmp(c));
                let fmed = fbuf[fbuf.len() / 2].max(0.0);
                s3[t * nb + b] = row[b] - fmed;
            }
        }
    }

    // Stage 4: Separable 3x3 Gaussian smoothing [0.25, 0.5, 0.25]
    let mut tmp = vec![0.0_f64; nt * nb];
    for t in 0..nt {
        let tm = t.saturating_sub(1);
        let tp = (t + 1).min(nt - 1);
        for b in 0..nb {
            tmp[t * nb + b] =
                0.25 * s3[tm * nb + b] + 0.5 * s3[t * nb + b] + 0.25 * s3[tp * nb + b];
        }
    }
    let mut out = vec![0.0_f64; nt * nb];
    for t in 0..nt {
        for b in 0..nb {
            let bm = b.saturating_sub(1);
            let bp = (b + 1).min(nb - 1);
            out[t * nb + b] =
                0.25 * tmp[t * nb + bm] + 0.5 * tmp[t * nb + b] + 0.25 * tmp[t * nb + bp];
        }
    }
    out
}

/// PAMGuard Whistle & Moan Detector:
/// 4-stage spectrogram denoising + multi-peak per-column parabolic log-magnitude ridge extraction
/// + kinematic `(f, df/dt)` track linker (separates X-crossing whistles cleanly!) + harmonic rejection.
pub fn run_whistle_and_moan(
    spec: &SpectrogramResult,
    cfg: &WhistleMoanConfig,
) -> Vec<WhistleContour> {
    if spec.ntime < 3 || spec.nfreq < 4 {
        return Vec::new();
    }
    let k_lo = spec
        .freqs_hz
        .partition_point(|&f| f < cfg.low_freq_hz)
        .min(spec.nfreq - 1);
    let k_hi = spec
        .freqs_hz
        .partition_point(|&f| f <= cfg.high_freq_hz)
        .clamp(k_lo + 1, spec.nfreq);
    let nb = k_hi - k_lo;
    if nb < 3 {
        return Vec::new();
    }

    let snr_grid = denoise_spectrogram_4stage(spec, k_lo, k_hi);
    let df = (spec.freqs_hz[1] - spec.freqs_hz[0]).abs().max(1e-6);
    let dt = (spec.times_sec[1] - spec.times_sec[0]).abs().max(1e-6);
    let gate_base_hz = (df * 4.5).max(500.0);
    let max_miss_frames = 5usize;

    struct ActiveTrack {
        points: Vec<(f64, f64)>,
        snrs: Vec<f64>,
        last_t_idx: usize,
        last_t_sec: f64,
        last_f_hz: f64,
        slope_hz_s: f64,
        misses: usize,
        consec_shared: usize,
    }

    let mut active: Vec<ActiveTrack> = Vec::new();
    let mut finished: Vec<ActiveTrack> = Vec::new();

    for t in 0..spec.ntime {
        let t_sec = spec.times_sec[t];
        let row = &snr_grid[t * nb..(t + 1) * nb];

        // Extract all local frequency maxima in column `t` (±2 bin NMS suppresses bright-SNR chirp shoulders)
        // with parabolic sub-bin refinement, then suppress obvious weaker 2x/3x harmonic peaks in the same frame.
        let mut raw_peaks: Vec<(f64, f64, f64)> = Vec::new(); // (freq_hz, snr_db, raw_psd_db)
        for b in 0..nb {
            let v = row[b];
            if v < cfg.snr_threshold_db {
                continue;
            }
            let lo_nms = b.saturating_sub(2);
            let hi_nms = (b + 2).min(nb - 1);
            let mut is_local_max = true;
            for (k, &rk) in row.iter().enumerate().take(hi_nms + 1).skip(lo_nms) {
                if k < b && rk > v {
                    is_local_max = false;
                    break;
                }
                if k > b && rk >= v {
                    is_local_max = false;
                    break;
                }
            }
            if is_local_max {
                let sub = if b > 0 && b + 1 < nb {
                    let yl = row[b - 1];
                    let yc = v;
                    let yr = row[b + 1];
                    let denom = 2.0 * (yl - 2.0 * yc + yr);
                    if denom.abs() > 1e-12 {
                        ((yl - yr) / denom).clamp(-0.5, 0.5)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let f_hz =
                    (spec.freqs_hz[k_lo + b] + sub * df).clamp(cfg.low_freq_hz, cfg.high_freq_hz);
                // Raw peak PSD in ±1 bin around k_lo + b for true fundamental-vs-harmonic level check
                let fk = k_lo + b;
                let fk_lo = fk.saturating_sub(1);
                let fk_hi = (fk + 1).min(spec.nfreq - 1);
                let mut raw_pk = f64::NEG_INFINITY;
                for j in fk_lo..=fk_hi {
                    raw_pk = raw_pk.max(spec.psd_db_f32[t * spec.nfreq + j] as f64);
                }
                raw_peaks.push((f_hz, v, raw_pk));
            }
        }
        let mut peaks: Vec<(f64, f64)> = Vec::with_capacity(raw_peaks.len());
        for (i, &(f_hi, snr_hi, db_hi)) in raw_peaks.iter().enumerate() {
            let is_harm = raw_peaks.iter().enumerate().any(|(j, &(f_lo, _, db_lo))| {
                if i == j || f_lo <= 100.0 || db_lo < db_hi + 4.5 {
                    return false;
                }
                let r = f_hi / f_lo;
                (r - 2.0).abs() <= 0.06 || (r - 3.0).abs() <= 0.06
            });
            if !is_harm {
                peaks.push((f_hi, snr_hi));
            }
        }

        // Build candidate (track_idx, peak_idx, cost) pairs using kinematic linear prediction
        let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
        for (ti, tr) in active.iter().enumerate() {
            let elapsed = (t_sec - tr.last_t_sec).max(dt);
            let f_pred = tr.last_f_hz + tr.slope_hz_s * elapsed;
            let gap_frames = t.saturating_sub(tr.last_t_idx).max(1) as f64;
            let gate = gate_base_hz * gap_frames.min(3.0);
            for (pi, &(f_pk, _)) in peaks.iter().enumerate() {
                let cost = (f_pk - f_pred).abs();
                if cost <= gate {
                    pairs.push((ti, pi, cost));
                }
            }
        }
        pairs.sort_by(|a, b| a.2.total_cmp(&b.2));

        let mut track_matched = vec![false; active.len()];
        let mut peak_owner: Vec<Option<usize>> = vec![None; peaks.len()];

        // Identify peaks inside a shared X-crossing zone (within cross_gate_hz of >=2 established
        // tracks with opposing slopes >= 400 Hz/s) so NEITHER track corrupts its kinematic velocity
        // vector while passing through the merged crossing bins.
        let cross_gate_hz = (df * 3.5).max(220.0);
        let mut is_crossing_peak = vec![false; peaks.len()];
        for (pi, _) in peaks.iter().enumerate() {
            let mut near_tracks: Vec<usize> = Vec::new();
            for &(ti, p_idx, cost) in &pairs {
                if p_idx == pi && cost <= cross_gate_hz && active[ti].points.len() >= 3 {
                    near_tracks.push(ti);
                }
            }
            'pair_chk: for a in 0..near_tracks.len() {
                for b in (a + 1)..near_tracks.len() {
                    if (active[near_tracks[a]].slope_hz_s - active[near_tracks[b]].slope_hz_s).abs()
                        >= 400.0
                    {
                        is_crossing_peak[pi] = true;
                        break 'pair_chk;
                    }
                }
            }
        }

        // Pass 1: Exclusive (unshared) kinematic assignment so distinct tracks always claim their own
        // diverging peaks immediately after an X-crossing rather than latching onto a crossing partner.
        for &(ti, pi, _) in &pairs {
            if track_matched[ti] || peak_owner[pi].is_some() {
                continue;
            }
            peak_owner[pi] = Some(ti);
            track_matched[ti] = true;
            let (f_pk, snr_pk) = peaks[pi];
            let tr = &mut active[ti];
            let elapsed = (t_sec - tr.last_t_sec).max(1e-6);
            if !is_crossing_peak[pi] {
                let inst_slope = (f_pk - tr.last_f_hz) / elapsed;
                if tr.points.len() == 1 {
                    tr.slope_hz_s = inst_slope.clamp(-50_000.0, 50_000.0);
                } else {
                    tr.slope_hz_s =
                        (0.65 * tr.slope_hz_s + 0.35 * inst_slope).clamp(-50_000.0, 50_000.0);
                }
                tr.consec_shared = 0;
            } else {
                tr.consec_shared += 1;
            }
            tr.points.push((t_sec, f_pk));
            tr.snrs.push(snr_pk);
            tr.last_t_idx = t;
            tr.last_t_sec = t_sec;
            tr.last_f_hz = f_pk;
            tr.misses = 0;
        }

        // Pass 2: Bounded X-crossing peak sharing (<= 6 consecutive frames, tight crossing gate)
        // only for unmatched established tracks with genuinely opposing slopes.
        for &(ti, pi, cost) in &pairs {
            if track_matched[ti] {
                continue;
            }
            let Some(other_ti) = peak_owner[pi] else {
                continue;
            };
            let slope_diff = (active[ti].slope_hz_s - active[other_ti].slope_hz_s).abs();
            if active[ti].points.len() >= 3
                && active[other_ti].points.len() >= 3
                && active[ti].consec_shared < 6
                && slope_diff >= 400.0
                && cost <= cross_gate_hz
            {
                track_matched[ti] = true;
                let (f_pk, snr_pk) = peaks[pi];
                let tr = &mut active[ti];
                tr.points.push((t_sec, f_pk));
                tr.snrs.push(snr_pk);
                tr.last_t_idx = t;
                tr.last_t_sec = t_sec;
                tr.last_f_hz = f_pk;
                tr.misses = 0;
                tr.consec_shared += 1;
            }
        }

        // Age unmatched tracks and retire stale ones
        let mut still_active = Vec::with_capacity(active.len());
        for (ti, mut tr) in active.into_iter().enumerate() {
            if !track_matched[ti] {
                tr.misses += 1;
            }
            if tr.misses > max_miss_frames {
                finished.push(tr);
            } else {
                still_active.push(tr);
            }
        }
        active = still_active;

        // Spawn new tracks for unclaimed peaks
        for (pi, &(f_pk, snr_pk)) in peaks.iter().enumerate() {
            if peak_owner[pi].is_none() {
                active.push(ActiveTrack {
                    points: vec![(t_sec, f_pk)],
                    snrs: vec![snr_pk],
                    last_t_idx: t,
                    last_t_sec: t_sec,
                    last_f_hz: f_pk,
                    slope_hz_s: 0.0,
                    misses: 0,
                    consec_shared: 0,
                });
            }
        }
    }
    finished.extend(active);

    // Robust CFAR background noise scale of the 4-stage denoised grid (subsampled <= 8192 points)
    let min_peak_snr = {
        let total = snr_grid.len();
        let stride = (total / 8192).max(1);
        let mut sample: Vec<f64> = snr_grid
            .iter()
            .step_by(stride)
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        if sample.len() >= 16 {
            sample.sort_by(|a, b| a.total_cmp(b));
            let grid_med = sample[sample.len() / 2];
            let mut devs: Vec<f64> = sample.iter().map(|&v| (v - grid_med).abs()).collect();
            devs.sort_by(|a, b| a.total_cmp(b));
            let grid_sigma = 1.4826 * devs[devs.len() / 2];
            (cfg.snr_threshold_db + 3.0).max(grid_med + 6.0 * grid_sigma)
        } else {
            cfg.snr_threshold_db + 3.0
        }
    };

    // Filter candidate tracks by duration, bin count, and SNR quality (honoring cfg.min_duration_sec directly)
    let min_pts = cfg.min_contour_bins.max(4);
    let mut raw_contours: Vec<(WhistleContour, f64)> = Vec::new(); // (contour, mean_snr)
    for tr in finished {
        if tr.points.len() < min_pts {
            continue;
        }
        let max_snr = tr.snrs.iter().copied().fold(0.0_f64, f64::max);
        let mean_snr = tr.snrs.iter().sum::<f64>() / tr.snrs.len() as f64;
        let req_mean = if tr.points.len() <= 8 {
            cfg.snr_threshold_db + 2.5
        } else {
            cfg.snr_threshold_db + 1.5
        };
        if max_snr < min_peak_snr || mean_snr < req_mean {
            continue;
        }
        let start_t = tr.points.first().unwrap().0;
        let end_t = tr.points.last().unwrap().0;
        let dur = end_t - start_t;
        if dur < cfg.min_duration_sec {
            continue;
        }
        // Reject sparse disconnected Gaussian-noise chains bridged across multi-frame miss gaps:
        // real tonal whistles maintain >= 55% frame occupancy AND smooth piecewise-linear trajectories
        // (small second-difference curvature error vs erratic random bin jumps in white noise).
        let span_frames = ((dur / dt).round() as usize).max(1) + 1;
        let occupancy = tr.points.len() as f64 / span_frames as f64;
        if occupancy < 0.55 {
            continue;
        }
        if tr.points.len() >= 4 {
            let mut err_sum = 0.0_f64;
            let mut err_cnt = 0usize;
            for w in tr.points.windows(3) {
                let dt_tot = (w[2].0 - w[0].0).max(1e-9);
                let frac = ((w[1].0 - w[0].0) / dt_tot).clamp(0.0, 1.0);
                let f_interp = w[0].1 + frac * (w[2].1 - w[0].1);
                err_sum += (w[1].1 - f_interp).abs();
                err_cnt += 1;
            }
            let mean_curv_hz = err_sum / err_cnt.max(1) as f64;
            let max_curv_hz = (df * 2.5).max(150.0);
            if mean_curv_hz > max_curv_hz {
                continue;
            }
        }

        let start_f = tr.points.first().unwrap().1;
        let end_f = tr.points.last().unwrap().1;
        let min_f = tr.points.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let max_f = tr
            .points
            .iter()
            .map(|p| p.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let slope = (end_f - start_f) / dur.max(1e-6);

        let mut inflections = 0usize;
        let mut prev_sign = 0i8;
        for w in tr.points.windows(2) {
            let df_step = w[1].1 - w[0].1;
            let s = if df_step > 20.0 {
                1
            } else if df_step < -20.0 {
                -1
            } else {
                0
            };
            if s != 0 && prev_sign != 0 && s != prev_sign {
                inflections += 1;
            }
            if s != 0 {
                prev_sign = s;
            }
        }

        let snr_w_sum: f64 = tr.snrs.iter().map(|&s| s.max(0.1)).sum();
        let peak_f = if snr_w_sum > 0.0 {
            tr.points
                .iter()
                .zip(tr.snrs.iter())
                .map(|(p, &s)| p.1 * s.max(0.1))
                .sum::<f64>()
                / snr_w_sum
        } else {
            0.5 * (min_f + max_f)
        };

        let event = DetectionEvent {
            start_sec: start_t,
            end_sec: end_t,
            low_freq_hz: min_f,
            high_freq_hz: max_f,
            peak_freq_hz: Some(peak_f),
            snr_db: max_snr,
            confidence: (max_snr / (cfg.snr_threshold_db + 12.0)).clamp(0.0, 1.0),
            label: "Whistle_Contour".into(),
            detector: "PAMGuard_WhistleMoan".into(),
            notes: format!(
                "{:.0}->{:.0} Hz, slope={:.0} Hz/s, infl={}",
                start_f, end_f, slope, inflections
            ),
        };
        raw_contours.push((
            WhistleContour {
                points_time_freq: tr.points,
                start_freq_hz: start_f,
                end_freq_hz: end_f,
                min_freq_hz: min_f,
                max_freq_hz: max_f,
                duration_sec: dur,
                mean_slope_hz_per_sec: slope,
                inflection_points: inflections,
                event,
            },
            mean_snr,
        ));
    }

    // Harmonic rejection: drop tracks that consistently ride at 2x or 3x a louder overlapping fundamental
    // (comparing true raw spectrogram PSD at the exact overlapping time frames so adaptive BG never masks it).
    let raw_db_at = |t_sec: f64, f_hz: f64| -> f64 {
        let t_idx = spec
            .times_sec
            .partition_point(|&t| t < t_sec)
            .min(spec.ntime.saturating_sub(1));
        let f_idx = spec
            .freqs_hz
            .partition_point(|&f| f < f_hz)
            .min(spec.nfreq.saturating_sub(1));
        let f0 = f_idx.saturating_sub(1);
        let f1 = (f_idx + 1).min(spec.nfreq.saturating_sub(1));
        let mut best = f64::NEG_INFINITY;
        for k in f0..=f1 {
            best = best.max(spec.psd_db_f32[t_idx * spec.nfreq + k] as f64);
        }
        best
    };
    let mut is_harmonic = vec![false; raw_contours.len()];
    for i in 0..raw_contours.len() {
        let (ref ci, _) = raw_contours[i];
        let mut harmonic_hits = 0usize;
        let mut louder_fund_hits = 0usize;
        for &(ti, fi) in &ci.points_time_freq {
            let db_i = raw_db_at(ti, fi);
            for (j, (cj, _)) in raw_contours.iter().enumerate() {
                if i == j {
                    continue;
                }
                if ti < cj.event.start_sec - dt || ti > cj.event.end_sec + dt {
                    continue;
                }
                let pos = cj
                    .points_time_freq
                    .partition_point(|&(tj, _)| tj < ti)
                    .min(cj.points_time_freq.len() - 1);
                let (tj, fj) = cj.points_time_freq[pos];
                if (tj - ti).abs() <= dt * 2.5 && fj > 100.0 {
                    let ratio = fi / fj;
                    if (ratio - 2.0).abs() <= 0.08 || (ratio - 3.0).abs() <= 0.08 {
                        harmonic_hits += 1;
                        let db_j = raw_db_at(tj, fj);
                        if db_j >= db_i + 1.0 {
                            louder_fund_hits += 1;
                        }
                        break;
                    }
                }
            }
        }
        let n_pts = ci.points_time_freq.len().max(1) as f64;
        if (harmonic_hits as f64 / n_pts) >= 0.55 && (louder_fund_hits as f64 / n_pts) >= 0.45 {
            is_harmonic[i] = true;
        }
    }

    let mut contours: Vec<WhistleContour> = raw_contours
        .into_iter()
        .zip(is_harmonic)
        .filter_map(|((c, _), h)| (!h).then_some(c))
        .collect();
    contours.sort_by(|a, b| a.event.start_sec.total_cmp(&b.event.start_sec));

    // Merge nearby fragmented non-overlapping ridge segments belonging to the same whistle contour
    let mut merged: Vec<WhistleContour> = Vec::with_capacity(contours.len());
    for c in contours {
        let mut attached = false;
        for prev in merged.iter_mut().rev() {
            let gap_sec = c.event.start_sec - prev.event.end_sec;
            if gap_sec < -dt * 0.5 || gap_sec > 0.10 {
                continue;
            }
            // Prevent merging two distinct crossing tracks with opposing slopes
            if prev.duration_sec >= 0.15
                && c.duration_sec >= 0.15
                && prev.mean_slope_hz_per_sec.abs() > 500.0
                && c.mean_slope_hz_per_sec.abs() > 500.0
                && prev.mean_slope_hz_per_sec.signum() != c.mean_slope_hz_per_sec.signum()
            {
                continue;
            }
            let pred_f = prev.end_freq_hz + prev.mean_slope_hz_per_sec * gap_sec.max(0.0);
            let freq_jump = (c.start_freq_hz - pred_f)
                .abs()
                .min((c.start_freq_hz - prev.end_freq_hz).abs());
            if freq_jump <= 750.0 {
                prev.points_time_freq.extend(c.points_time_freq.clone());
                prev.end_freq_hz = c.end_freq_hz;
                prev.min_freq_hz = prev.min_freq_hz.min(c.min_freq_hz);
                prev.max_freq_hz = prev.max_freq_hz.max(c.max_freq_hz);
                prev.duration_sec = prev.points_time_freq.last().unwrap().0
                    - prev.points_time_freq.first().unwrap().0;
                prev.mean_slope_hz_per_sec =
                    (prev.end_freq_hz - prev.start_freq_hz) / prev.duration_sec.max(1e-6);
                prev.inflection_points += c.inflection_points;
                prev.event.end_sec = c.event.end_sec;
                prev.event.low_freq_hz = prev.min_freq_hz;
                prev.event.high_freq_hz = prev.max_freq_hz;
                prev.event.snr_db = prev.event.snr_db.max(c.event.snr_db);
                prev.event.confidence = prev.event.confidence.max(c.event.confidence);
                attached = true;
                break;
            }
        }
        if !attached {
            merged.push(c);
        }
    }
    merged
}

// ============================================================================
// 3. PAMGUARD GENERALIZED POWER LAW (GPL) DETECTOR (HELBLE ET AL., 2012)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GplConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Power-law exponent `nu` (Helble et al. standard = `2.0` or `3.0`).
    pub nu: f64,
    /// Detection threshold multiplier above median whitened GPL statistic.
    pub threshold_multiplier: f64,
    pub min_duration_sec: f64,
}

impl Default for GplConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 15.0,
            high_freq_hz: 400.0,
            nu: 2.0,
            threshold_multiplier: 6.0,
            min_duration_sec: 0.4,
        }
    }
}

/// Helble et al. (2012) Generalized Power Law (GPL) detector used in PAMGuard for noisy-ocean whales.
/// Performs 2D frequency + time whitening with high-occupancy lower-quantile floor protection
/// (eliminating self-masking on long baleen calls), integrates `norm_mag^(2*nu)`, and segments with hysteresis.
pub fn run_gpl_detector(spec: &SpectrogramResult, cfg: &GplConfig) -> Vec<DetectionEvent> {
    if spec.ntime < 4 || spec.nfreq < 4 {
        return Vec::new();
    }
    let k_lo = spec
        .freqs_hz
        .partition_point(|&f| f < cfg.low_freq_hz)
        .min(spec.nfreq - 1);
    let k_hi = spec
        .freqs_hz
        .partition_point(|&f| f <= cfg.high_freq_hz)
        .clamp(k_lo + 1, spec.nfreq);
    let nb = k_hi - k_lo;

    // 1. Per-frequency noise baseline (bimodal-safe q15/q50 prevents self-masking on long baleen calls)
    let mut freq_base = vec![1e-12; nb];
    let mut buf = Vec::with_capacity(spec.ntime);
    for b in 0..nb {
        buf.clear();
        for t in 0..spec.ntime {
            buf.push(spec.psd_linear[t * spec.nfreq + k_lo + b].sqrt());
        }
        buf.sort_by(|a, c| a.total_cmp(c));
        let q15 = buf[(buf.len() * 15) / 100].max(1e-12);
        let q50 = buf[buf.len() / 2].max(1e-12);
        // For Rayleigh amplitude (noise), q50/q15 ≈ 2.065; >2.8 indicates high-occupancy signal
        freq_base[b] = if q50 > 2.8 * q15 { q15 * 1.4 } else { q50 };
    }

    // 2. Helble 2D (frequency + time) whitened normalized matrix & GPL statistic per column
    let mut gpl_stat = Vec::with_capacity(spec.ntime);
    let mut col_peak_hz = Vec::with_capacity(spec.ntime);
    let mut col_vals = Vec::with_capacity(nb);
    for t in 0..spec.ntime {
        let base = t * spec.nfreq + k_lo;
        let mut white = Vec::with_capacity(nb);
        col_vals.clear();
        for b in 0..nb {
            let r = spec.psd_linear[base + b].sqrt() / freq_base[b];
            col_vals.push(r);
        }
        // Per-column median time-whitening (when >= 8 bins) knocks down broadband transient surges
        let col_floor = if nb >= 8 {
            let mut s = col_vals.clone();
            s.sort_by(|a, c| a.total_cmp(c));
            s[s.len() / 2].max(1.0)
        } else {
            1.0
        };
        let mut col_sum_sq = 0.0;
        let mut best_b = 0usize;
        let mut best_w = -1.0_f64;
        for (b, &r) in col_vals.iter().enumerate() {
            let w = (r / col_floor - 1.0).max(0.0);
            col_sum_sq += w * w;
            if w > best_w {
                best_w = w;
                best_b = b;
            }
            white.push(w);
        }
        let col_norm = col_sum_sq.sqrt().max(1e-12);
        // GPL energy concentration: sum( (w / ||w||)^(2*nu) ) * ||w||^2
        let pow_exp = 2.0 * cfg.nu;
        let concentrated: f64 = white
            .iter()
            .map(|&w| (w / col_norm).powf(pow_exp))
            .sum::<f64>()
            * col_sum_sq;
        gpl_stat.push(concentrated);
        col_peak_hz.push(spec.freqs_hz[k_lo + best_b]);
    }

    // 3. Bimodal-aware baseline for GPL statistic + Schmitt hysteresis
    let mut sorted = gpl_stat.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let q15 = sorted[(sorted.len() * 15) / 100].max(1e-9);
    let q50 = sorted[sorted.len() / 2].max(1e-9);
    let base_floor = if q50 > 4.0 * q15 { q15 } else { q50 };
    let on_thresh = base_floor * cfg.threshold_multiplier;
    let off_thresh = (on_thresh * 0.45).max(base_floor * 2.0);

    let dt = (spec.times_sec[1] - spec.times_sec[0]).max(1e-4);
    let mut spans = Vec::new();
    let mut active = false;
    let mut s0 = 0usize;
    let mut peak = 0.0f64;
    for t in 0..spec.ntime {
        if !active {
            if gpl_stat[t] >= on_thresh {
                active = true;
                s0 = t;
                peak = gpl_stat[t];
            }
        } else if gpl_stat[t] >= off_thresh {
            peak = peak.max(gpl_stat[t]);
        } else {
            spans.push((
                (spec.times_sec[s0] - 0.5 * dt).max(0.0),
                spec.times_sec[t - 1] + 0.5 * dt,
                peak,
            ));
            active = false;
        }
    }
    if active {
        spans.push((
            (spec.times_sec[s0] - 0.5 * dt).max(0.0),
            spec.times_sec[spec.ntime - 1] + 0.5 * dt,
            peak,
        ));
    }

    crate::types::merge_spans(spans, cfg.min_duration_sec, 60.0, dt * 3.0)
        .into_iter()
        .map(|(start_sec, end_sec, pk)| {
            let t0 = spec
                .times_sec
                .partition_point(|&t| t < start_sec)
                .min(spec.ntime - 1);
            let t1 = spec
                .times_sec
                .partition_point(|&t| t <= end_sec)
                .clamp(t0 + 1, spec.ntime);
            let best_t = (t0..t1)
                .max_by(|&a, &b| gpl_stat[a].total_cmp(&gpl_stat[b]))
                .unwrap_or(t0);
            let snr = 10.0 * (pk / base_floor).max(1.0).log10();
            DetectionEvent {
                start_sec,
                end_sec,
                low_freq_hz: cfg.low_freq_hz,
                high_freq_hz: cfg.high_freq_hz,
                peak_freq_hz: Some(col_peak_hz[best_t]),
                snr_db: snr,
                confidence: (snr / 20.0).clamp(0.0, 1.0),
                label: "GPL_Whale_Call".into(),
                detector: "PAMGuard_GPL".into(),
                notes: format!(
                    "GPL nu={:.1}, stat={:.1}x floor, fpk={:.1} Hz",
                    cfg.nu,
                    pk / base_floor,
                    col_peak_hz[best_t]
                ),
            }
        })
        .collect()
}

// ============================================================================
// 4. PAMGUARD MULTI-CHANNEL TDOA BEARING LOCALIZER (0° - 180° BEARING-TIME!)
// ============================================================================

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BearingEstimate {
    /// Time Difference of Arrival in seconds (ch1 relative to ch0).
    pub tdoa_sec: f64,
    /// Acoustic bearing in degrees `[0.0, 180.0]` relative to hydrophone array axis (`90°` = broadside).
    pub bearing_deg: f64,
    /// Normalized cross-correlation peak confidence in `[0.0, 1.0]`.
    pub correlation_peak: f64,
    /// Endfire-safe Cramér-Rao bearing uncertainty estimate (1-sigma degrees).
    #[serde(default)]
    pub bearing_error_deg: f64,
}

fn compute_bearing_error_deg(
    cos_theta: f64,
    corr_peak: f64,
    sample_rate: f64,
    hydrophone_spacing_m: f64,
    sound_speed_mps: f64,
) -> f64 {
    let r = corr_peak.clamp(0.05, 0.9999);
    // Conservative timing uncertainty bound combining sample quantization + correlation SNR
    let sigma_tau = (0.25 / sample_rate) * (1.0 + ((1.0 - r * r).sqrt() / r));
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt().max(0.05);
    let sigma_rad = (sound_speed_mps * sigma_tau) / (hydrophone_spacing_m * sin_theta);
    sigma_rad.to_degrees().clamp(0.01, 90.0)
}

/// Radix-2 complex FFT helper for GCC-PHAT bearing estimation.
fn fft_radix2_complex(buf: &mut [(f64, f64)], inverse: bool) {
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
        let ang = sign * std::f64::consts::TAU / len as f64;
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

/// FFT-based Generalized Cross-Correlation with Phase Transform (GCC-PHAT) bearing estimator
/// with optional frequency-band gating (`band_hz`) for superior accuracy in colored ship/reef noise!
pub fn estimate_tdoa_bearing_gcc_phat(
    ch0: &[f64],
    ch1: &[f64],
    sample_rate: f64,
    hydrophone_spacing_m: f64,
    sound_speed_mps: f64,
    band_hz: Option<(f64, f64)>,
) -> Option<BearingEstimate> {
    let n = ch0.len().min(ch1.len());
    if n < 16 || sample_rate <= 0.0 || hydrophone_spacing_m <= 0.0 || sound_speed_mps <= 0.0 {
        return None;
    }
    if ch0[..n].iter().any(|v| !v.is_finite()) || ch1[..n].iter().any(|v| !v.is_finite()) {
        return None;
    }
    let max_delay_sec = hydrophone_spacing_m / sound_speed_mps;
    let max_lag = ((max_delay_sec * sample_rate).ceil() as isize).clamp(1, (n / 2) as isize);

    let nfft = (2 * n).next_power_of_two().clamp(64, 131_072);
    let m0 = ch0[..n].iter().sum::<f64>() / n as f64;
    let m1 = ch1[..n].iter().sum::<f64>() / n as f64;

    let mut x0 = vec![(0.0_f64, 0.0_f64); nfft];
    let mut x1 = vec![(0.0_f64, 0.0_f64); nfft];
    for i in 0..n {
        x0[i].0 = ch0[i] - m0;
        x1[i].0 = ch1[i] - m1;
    }
    fft_radix2_complex(&mut x0, false);
    fft_radix2_complex(&mut x1, false);

    // Cross-spectrum G = conj(X0) * X1 so IFFT peaks at lag = t1 - t0 (matching `estimate_tdoa_bearing`)
    let mut g = vec![(0.0_f64, 0.0_f64); nfft];
    let df = sample_rate / nfft as f64;
    let (b_lo, b_hi) = band_hz.unwrap_or((0.0, sample_rate * 0.5));
    let mut active_bins = 0usize;
    for k in 0..nfft {
        let freq = if k <= nfft / 2 {
            k as f64 * df
        } else {
            (nfft - k) as f64 * df
        };
        if freq < b_lo || freq > b_hi {
            continue;
        }
        // conj(X0) * X1 = (a - jb)(c + jd) = (ac + bd) + j(ad - bc)
        let re = x0[k].0 * x1[k].0 + x0[k].1 * x1[k].1;
        let im = x0[k].0 * x1[k].1 - x0[k].1 * x1[k].0;
        let mag = (re * re + im * im).sqrt();
        if mag > 1e-18 {
            g[k] = (re / mag, im / mag);
            active_bins += 1;
        }
    }
    if active_bins == 0 {
        return None;
    }
    fft_radix2_complex(&mut g, true);

    // Read circular lags in [-max_lag ..= +max_lag]
    let span = (2 * max_lag + 1) as usize;
    let mut r_vals = Vec::with_capacity(span);
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    let norm_scale = (nfft as f64) / (active_bins as f64).max(1.0);
    for (idx, lag) in (-max_lag..=max_lag).enumerate() {
        let bin = if lag >= 0 {
            lag as usize
        } else {
            (nfft as isize + lag) as usize
        };
        let r = g[bin].0 * norm_scale;
        if r > best_val {
            best_val = r;
            best_idx = idx;
        }
        r_vals.push(r);
    }

    let refined_offset = if best_idx > 0 && best_idx + 1 < r_vals.len() {
        let y_l = r_vals[best_idx - 1];
        let y_c = r_vals[best_idx];
        let y_r = r_vals[best_idx + 1];
        let d = 2.0 * (y_l - 2.0 * y_c + y_r);
        if d.abs() > 1e-12 {
            ((y_l - y_r) / d).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let best_lag = (-max_lag as f64) + (best_idx as f64) + refined_offset;
    let tdoa_sec = best_lag / sample_rate;
    let cos_theta = ((-sound_speed_mps * tdoa_sec) / hydrophone_spacing_m).clamp(-1.0, 1.0);
    let bearing_deg = cos_theta.acos().to_degrees();
    let corr_peak = best_val.clamp(0.0, 1.0);
    let bearing_error_deg = compute_bearing_error_deg(
        cos_theta,
        corr_peak,
        sample_rate,
        hydrophone_spacing_m,
        sound_speed_mps,
    );

    Some(BearingEstimate {
        tdoa_sec,
        bearing_deg,
        correlation_peak: corr_peak,
        bearing_error_deg,
    })
}

/// PAMGuard Stereo / Hydrophone-Pair TDOA Cross-Correlation Bearing Estimator.
/// Uses the standard `+x` array-axis convention matching `delay_and_sum_beamform` (`0°` = `+x`
/// endfire where sensor 1 at `x = +d` leads sensor 0 at `x = 0`, `90°` = broadside, `180°` = `-x`
/// endfire): computes sub-sample parabolic lag `dt = t1 - t0` and solves `theta = arccos(-c * dt / d)`.
pub fn estimate_tdoa_bearing(
    ch0: &[f64],
    ch1: &[f64],
    sample_rate: f64,
    hydrophone_spacing_m: f64,
    sound_speed_mps: f64,
) -> Option<BearingEstimate> {
    let n = ch0.len().min(ch1.len());
    if n < 16 || sample_rate <= 0.0 || hydrophone_spacing_m <= 0.0 || sound_speed_mps <= 0.0 {
        return None;
    }
    if ch0[..n].iter().any(|v| !v.is_finite()) || ch1[..n].iter().any(|v| !v.is_finite()) {
        return None;
    }
    let max_delay_sec = hydrophone_spacing_m / sound_speed_mps;
    let max_lag = ((max_delay_sec * sample_rate).ceil() as isize).clamp(1, (n / 3) as isize);

    let m0 = ch0[..n].iter().sum::<f64>() / n as f64;
    let m1 = ch1[..n].iter().sum::<f64>() / n as f64;
    let norm0 = ch0[..n]
        .iter()
        .map(|&v| (v - m0).powi(2))
        .sum::<f64>()
        .sqrt();
    let norm1 = ch1[..n]
        .iter()
        .map(|&v| (v - m1).powi(2))
        .sum::<f64>()
        .sqrt();
    if !norm0.is_finite() || !norm1.is_finite() || norm0 <= 1e-12 || norm1 <= 1e-12 {
        return None;
    }
    let denom = norm0 * norm1;

    let mut xcorr = Vec::with_capacity((2 * max_lag + 1) as usize);
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;

    for (idx, lag) in (-max_lag..=max_lag).enumerate() {
        let mut dot = 0.0;
        for (i, &v0) in ch0.iter().enumerate().take(n) {
            let j = i as isize + lag;
            if j >= 0 && j < n as isize {
                dot += (v0 - m0) * (ch1[j as usize] - m1);
            }
        }
        let r = dot / denom;
        if r > best_val {
            best_val = r;
            best_idx = idx;
        }
        xcorr.push(r);
    }

    // Parabolic sub-sample refinement for exact microsecond TDOA precision
    let refined_offset = if best_idx > 0 && best_idx + 1 < xcorr.len() {
        let y_l = xcorr[best_idx - 1];
        let y_c = xcorr[best_idx];
        let y_r = xcorr[best_idx + 1];
        let d = 2.0 * (y_l - 2.0 * y_c + y_r);
        if d.abs() > 1e-12 {
            ((y_l - y_r) / d).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let best_lag = (-max_lag as f64) + (best_idx as f64) + refined_offset;
    let tdoa_sec = best_lag / sample_rate;
    let cos_theta = ((-sound_speed_mps * tdoa_sec) / hydrophone_spacing_m).clamp(-1.0, 1.0);
    let bearing_deg = cos_theta.acos().to_degrees();

    let corr_peak = best_val.clamp(0.0, 1.0);
    let bearing_error_deg = compute_bearing_error_deg(
        cos_theta,
        corr_peak,
        sample_rate,
        hydrophone_spacing_m,
        sound_speed_mps,
    );

    Some(BearingEstimate {
        tdoa_sec,
        bearing_deg,
        correlation_peak: corr_peak,
        bearing_error_deg,
    })
}

// ============================================================================
// 5. BUILT-IN TRITON KERNEL PRESETS (BLUE WHALE B-CALL & FISH CHORUS)
// ============================================================================

/// Generate a synthetic 2D spectrogram kernel for NE Pacific Blue Whale B-call 3rd harmonic (~48 -> 44 Hz downsweep)
/// ready to run directly inside `run_template_match` (`xcorr.rs`).
pub fn generate_blue_whale_bcall_template(
    freqs_hz: &[f64],
    dt_sec: f64,
) -> Option<(usize, usize, usize, Vec<f32>)> {
    let k_lo = freqs_hz.partition_point(|&f| f < 38.0);
    let k_hi = freqs_hz.partition_point(|&f| f <= 54.0);
    let bins = k_hi.saturating_sub(k_lo);
    let cols = ((8.0 / dt_sec.max(0.05)).round() as usize).clamp(6, 80);
    if bins < 3 {
        return None;
    }
    let mut tpl = vec![-20.0f32; cols * bins];
    for c in 0..cols {
        let frac = c as f64 / (cols - 1) as f64;
        let f_center = 48.0 - 4.0 * frac; // classic 48 -> 44 Hz downsweep
        for b in 0..bins {
            let df = freqs_hz[k_lo + b] - f_center;
            let amp = (-0.5 * (df / 1.5).powi(2)).exp();
            tpl[c * bins + b] = (-20.0 + 35.0 * amp) as f32;
        }
    }
    Some((k_lo, cols, bins, tpl))
}

/// Generate a synthetic low-frequency Fish Pulse / Chorus kernel (120–380 Hz short harmonic grunt).
pub fn generate_fish_chorus_template(
    freqs_hz: &[f64],
    dt_sec: f64,
) -> Option<(usize, usize, usize, Vec<f32>)> {
    let k_lo = freqs_hz.partition_point(|&f| f < 120.0);
    let k_hi = freqs_hz.partition_point(|&f| f <= 380.0);
    let bins = k_hi.saturating_sub(k_lo);
    let cols = ((0.4 / dt_sec.max(0.01)).round() as usize).clamp(4, 32);
    if bins < 3 {
        return None;
    }
    let mut tpl = vec![-15.0f32; cols * bins];
    for c in 0..cols {
        let env = (-0.5 * ((c as f64 - cols as f64 * 0.5) / (cols as f64 * 0.25)).powi(2)).exp();
        for b in 0..bins {
            let f = freqs_hz[k_lo + b];
            let f_env = (-0.5 * ((f - 250.0) / 35.0).powi(2)).exp();
            tpl[c * bins + b] = (-15.0 + 30.0 * env * f_env) as f32;
        }
    }
    Some((k_lo, cols, bins, tpl))
}

// ============================================================================
// 6. RIGHT WHALE UPSWEEP EDGE DETECTOR & CLICK WAVEFORM TEMPLATE MATCHING
// ============================================================================

/// PAMGuard / Gillespie (2004) North Atlantic Right Whale 50–250 Hz arched upsweep edge-kernel detector.
///
/// Computes a low-frequency spectrogram, applies background normalization, and correlates an arched
/// upsweep kernel (~70 -> 200 Hz over ~1.0 s) across time to flag contact upcalls scoring >= `min_score`.
pub fn run_right_whale_upsweep_detector(
    samples: &[f64],
    sr: f64,
    min_score: f64,
) -> Vec<DetectionEvent> {
    if samples.len() < 256 || !sr.is_finite() || sr < 600.0 {
        return Vec::new();
    }
    let nfft = ((sr * 0.128).round() as usize)
        .next_power_of_two()
        .clamp(128, 4096);
    let spec = match soniclet_dsp::compute_spectrogram(
        samples,
        sr,
        &SpectrogramConfig {
            nfft,
            overlap_pct: 75.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    ) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };

    let k_lo = spec
        .freqs_hz
        .partition_point(|&f| f < 50.0)
        .min(spec.nfreq.saturating_sub(1));
    let k_hi = spec
        .freqs_hz
        .partition_point(|&f| f <= 250.0)
        .clamp(k_lo + 1, spec.nfreq);
    let nb = k_hi - k_lo;
    if nb < 3 || spec.ntime < 8 {
        return Vec::new();
    }

    let dt = (spec.times_sec[1] - spec.times_sec[0]).max(1e-4);
    let tpl_cols = ((1.0 / dt).round() as usize).clamp(6, spec.ntime);

    // Build zero-mean arched upsweep edge kernel: f(u) = 75 + 125 * u^1.3 (50-250 Hz)
    let mut kernel = vec![0.0_f64; tpl_cols * nb];
    let mut k_sum = 0.0;
    for c in 0..tpl_cols {
        let u = c as f64 / (tpl_cols - 1).max(1) as f64;
        let f_track = 75.0 + 125.0 * u.powf(1.3);
        for b in 0..nb {
            let f = spec.freqs_hz[k_lo + b];
            let df = (f - f_track).abs();
            // Positive ridge along upsweep, negative Mexican-hat flanks for edge contrast
            let val = (-0.5 * (df / 16.0).powi(2)).exp()
                - 0.45 * (-0.5 * ((df - 32.0) / 18.0).powi(2)).exp();
            kernel[c * nb + b] = val;
            k_sum += val;
        }
    }
    let k_mean = k_sum / kernel.len() as f64;
    let mut k_norm2 = 0.0;
    for v in &mut kernel {
        *v -= k_mean;
        k_norm2 += *v * *v;
    }
    let k_norm = k_norm2.sqrt().max(1e-12);

    // Per-frequency median subtraction to suppress stationary ship lines
    let mut bg = vec![0.0_f64; nb];
    let mut col_buf = Vec::with_capacity(spec.ntime);
    for b in 0..nb {
        col_buf.clear();
        for t in 0..spec.ntime {
            col_buf.push(spec.psd_db_f32[t * spec.nfreq + k_lo + b] as f64);
        }
        col_buf.sort_by(|a, c| a.total_cmp(c));
        bg[b] = col_buf[col_buf.len() / 2];
    }

    let n_pos = spec.ntime.saturating_sub(tpl_cols) + 1;
    let mut scores = Vec::with_capacity(n_pos);
    let mut snrs = Vec::with_capacity(n_pos);
    for t0 in 0..n_pos {
        let mut patch_sum = 0.0;
        let mut max_snr = 0.0_f64;
        for c in 0..tpl_cols {
            let base = (t0 + c) * spec.nfreq + k_lo;
            for b in 0..nb {
                let v = (spec.psd_db_f32[base + b] as f64 - bg[b]).max(0.0);
                patch_sum += v;
                max_snr = max_snr.max(v);
            }
        }
        let p_mean = patch_sum / (tpl_cols * nb) as f64;
        let mut dot = 0.0;
        let mut p_norm2 = 0.0;
        for c in 0..tpl_cols {
            let base = (t0 + c) * spec.nfreq + k_lo;
            for b in 0..nb {
                let v = (spec.psd_db_f32[base + b] as f64 - bg[b]).max(0.0) - p_mean;
                dot += v * kernel[c * nb + b];
                p_norm2 += v * v;
            }
        }
        let corr = if p_norm2 > 1e-9 && max_snr >= 6.0 {
            (dot / (p_norm2.sqrt() * k_norm)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        scores.push(corr);
        snrs.push(max_snr);
    }

    // Non-maximum suppression over local windows of length `tpl_cols`
    let thresh = min_score.clamp(0.05, 0.99);
    let mut events = Vec::new();
    let mut t = 0usize;
    while t < n_pos {
        if scores[t] >= thresh {
            let mut best_t = t;
            let mut best_sc = scores[t];
            let end_win = (t + tpl_cols).min(n_pos);
            for (idx, &sc) in scores.iter().enumerate().take(end_win).skip(t + 1) {
                if sc > best_sc {
                    best_sc = sc;
                    best_t = idx;
                }
            }
            let start_sec = (spec.times_sec[best_t] - 0.5 * dt).max(0.0);
            let end_sec = spec.times_sec[(best_t + tpl_cols - 1).min(spec.ntime - 1)] + 0.5 * dt;
            events.push(DetectionEvent {
                start_sec,
                end_sec,
                low_freq_hz: 50.0,
                high_freq_hz: 250.0,
                peak_freq_hz: Some(135.0),
                snr_db: snrs[best_t],
                confidence: best_sc,
                label: "RightWhale_Upcall".into(),
                detector: "PAMGuard_RightWhaleUpsweep".into(),
                notes: format!(
                    "upsweep_score={:.3}, peak_snr={:.1} dB",
                    best_sc, snrs[best_t]
                ),
            });
            t = best_t + tpl_cols;
        } else {
            t += 1;
        }
    }
    events
}

/// Time-domain normalized cross-correlation peak between a click waveform and a reference template
/// across small lags (`-max_lag..=+max_lag`, including half-sample interpolation and polarity invariance),
/// centered on each click's peak core (up to 64 samples) so surrounding noise tails never dilute NCC.
pub fn match_click_waveform_template(click_waveform: &[f64], template: &[f64]) -> f64 {
    let raw_n = click_waveform.len().min(template.len());
    if raw_n < 4 {
        return 0.0;
    }
    fn slice_core(buf: &[f64], win: usize) -> &[f64] {
        if buf.len() <= win {
            return buf;
        }
        let pk = buf
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap_or(buf.len() / 2);
        let half = win / 2;
        let start = pk.saturating_sub(half).min(buf.len().saturating_sub(win));
        &buf[start..start + win]
    }
    let win = raw_n.min(64);
    let x = slice_core(click_waveform, win);
    let y = slice_core(template, win);
    let n = x.len().min(y.len());
    let x = &x[..n];
    let y = &y[..n];
    let mx = x.iter().sum::<f64>() / n as f64;
    let my = y.iter().sum::<f64>() / n as f64;
    let nx = x.iter().map(|&v| (v - mx).powi(2)).sum::<f64>().sqrt();
    let ny = y.iter().map(|&v| (v - my).powi(2)).sum::<f64>().sqrt();
    let denom = nx * ny;
    if denom <= 1e-18 {
        return 0.0;
    }

    // Half-sample interpolated template to prevent sub-sample carrier phase drop-off
    let mut y_half = vec![0.0_f64; n];
    for i in 0..(n - 1) {
        y_half[i] = 0.5 * ((y[i] - my) + (y[i + 1] - my));
    }
    y_half[n - 1] = y[n - 1] - my;
    let ny_half = y_half.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let denom_half = (nx * ny_half).max(1e-18);

    let max_lag = (n / 4).clamp(4, 16) as isize;
    let mut best = 0.0_f64;
    for lag in -max_lag..=max_lag {
        let mut dot = 0.0_f64;
        let mut dot_h = 0.0_f64;
        for (i, &xv) in x.iter().enumerate() {
            let j = i as isize + lag;
            if j >= 0 && j < n as isize {
                let dx = xv - mx;
                let ju = j as usize;
                dot += dx * (y[ju] - my);
                dot_h += dx * y_half[ju];
            }
        }
        best = best.max((dot.abs() / denom).clamp(0.0, 1.0));
        best = best.max((dot_h.abs() / denom_half).clamp(0.0, 1.0));
    }
    if best.is_finite() {
        best
    } else {
        0.0
    }
}

/// PAMGuard Matched Template Click Classifier template pair (Match + optional Reject spectrum).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchedTemplatePair {
    pub name: String,
    pub species_label: String,
    pub freqs_khz: Vec<f64>,
    pub match_spectrum_db: Vec<f64>,
    #[serde(default)]
    pub reject_spectrum_db: Option<Vec<f64>>,
    pub min_match_corr: f64,
    pub min_margin: f64,
}

/// Result of classifying a single click against `MatchedTemplatePair` templates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchedTemplateResult {
    pub species_label: String,
    pub match_corr: f64,
    pub reject_corr: f64,
    pub margin: f64,
    pub accepted: bool,
}

/// Built-in PAMGuard-style spectral Match/Reject template pairs (Beaked Whale, NBHF Porpoise, Sperm Whale).
pub fn builtin_matched_template_pairs() -> Vec<MatchedTemplatePair> {
    let freqs: Vec<f64> = (0..40).map(|k| 2.0 + k as f64 * 4.0).collect(); // 2..158 kHz
    let gauss = |f: f64, fc: f64, sigma: f64| -> f64 {
        let d = (f - fc) / sigma;
        -4.3429 * d * d
    };
    let shrimp_reject: Vec<f64> = freqs
        .iter()
        .map(|&f| {
            if f <= 8.0 {
                -0.5 * ((f - 6.0) / 3.0).powi(2)
            } else {
                -0.14 * (f - 8.0)
            }
        })
        .collect();

    vec![
        MatchedTemplatePair {
            name: "Beaked Whale FM (Cuvier/Blainville)".into(),
            species_label: "BeakedWhale_Template".into(),
            freqs_khz: freqs.clone(),
            match_spectrum_db: freqs.iter().map(|&f| gauss(f, 38.0, 9.0)).collect(),
            reject_spectrum_db: Some(shrimp_reject.clone()),
            min_match_corr: 0.65,
            min_margin: 0.25,
        },
        MatchedTemplatePair {
            name: "NBHF Porpoise / Kogia (130 kHz)".into(),
            species_label: "NBHF_Porpoise_Template".into(),
            freqs_khz: freqs.clone(),
            match_spectrum_db: freqs.iter().map(|&f| gauss(f, 130.0, 10.0)).collect(),
            reject_spectrum_db: Some(shrimp_reject.clone()),
            min_match_corr: 0.65,
            min_margin: 0.25,
        },
        MatchedTemplatePair {
            name: "Sperm Whale Click (8 kHz)".into(),
            species_label: "SpermWhale_Template".into(),
            freqs_khz: freqs.clone(),
            match_spectrum_db: freqs.iter().map(|&f| gauss(f, 8.0, 4.5)).collect(),
            reject_spectrum_db: Some(freqs.iter().map(|&f| gauss(f, 35.0, 15.0)).collect()),
            min_match_corr: 0.60,
            min_margin: 0.20,
        },
    ]
}

fn interp_spectrum_at(freqs: &[f64], vals: &[f32], target_f: f64) -> Option<f64> {
    if freqs.is_empty() || freqs.len() != vals.len() {
        return None;
    }
    if target_f < freqs[0] || target_f > *freqs.last().unwrap() {
        return None;
    }
    let idx = freqs.partition_point(|&f| f < target_f);
    if idx == 0 {
        return Some(vals[0] as f64);
    }
    if idx >= freqs.len() {
        return Some(*vals.last().unwrap() as f64);
    }
    let f0 = freqs[idx - 1];
    let f1 = freqs[idx];
    let t = if (f1 - f0).abs() > 1e-12 {
        (target_f - f0) / (f1 - f0)
    } else {
        0.0
    };
    Some(vals[idx - 1] as f64 + t * (vals[idx] as f64 - vals[idx - 1] as f64))
}

fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 3 {
        return 0.0;
    }
    let ma = a[..n].iter().sum::<f64>() / n as f64;
    let mb = b[..n].iter().sum::<f64>() / n as f64;
    let mut num = 0.0_f64;
    let mut da = 0.0_f64;
    let mut db = 0.0_f64;
    for i in 0..n {
        let xa = a[i] - ma;
        let xb = b[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let denom = (da * db).sqrt();
    if denom > 1e-12 {
        (num / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// PAMGuard Matched Template Click Classifier with Match + Reject template pairs.
pub fn classify_clicks_matched_template(
    clicks: &mut [ClassifiedClick],
    freqs_khz: &[f64],
    templates: &[MatchedTemplatePair],
) -> Vec<MatchedTemplateResult> {
    let mut results = Vec::with_capacity(clicks.len());
    for c in clicks.iter_mut() {
        let mut best: Option<MatchedTemplateResult> = None;
        for tpl in templates {
            if tpl.freqs_khz.len() != tpl.match_spectrum_db.len() || tpl.freqs_khz.len() < 4 {
                continue;
            }
            let mut clk_v = Vec::new();
            let mut mat_v = Vec::new();
            let mut rej_v = Vec::new();
            let has_rej = tpl
                .reject_spectrum_db
                .as_ref()
                .map(|r| r.len() == tpl.freqs_khz.len())
                .unwrap_or(false);

            for (i, &fk) in tpl.freqs_khz.iter().enumerate() {
                if let Some(cv) = interp_spectrum_at(freqs_khz, &c.spectrum_db, fk) {
                    if cv.is_finite() {
                        clk_v.push(cv);
                        mat_v.push(tpl.match_spectrum_db[i]);
                        if has_rej {
                            rej_v.push(tpl.reject_spectrum_db.as_ref().unwrap()[i]);
                        }
                    }
                }
            }
            if clk_v.len() < 4 {
                continue;
            }
            let match_corr = pearson_corr(&clk_v, &mat_v);
            let reject_corr = if has_rej {
                pearson_corr(&clk_v, &rej_v)
            } else {
                0.0
            };
            let margin = match_corr - reject_corr;
            let accepted = match_corr >= tpl.min_match_corr && margin >= tpl.min_margin;
            let cand = MatchedTemplateResult {
                species_label: if accepted {
                    tpl.species_label.clone()
                } else {
                    "Unclassified_Click".into()
                },
                match_corr,
                reject_corr,
                margin,
                accepted,
            };
            let replace = match &best {
                None => true,
                Some(prev) => {
                    (cand.accepted && !prev.accepted)
                        || (cand.accepted == prev.accepted && cand.margin > prev.margin)
                }
            };
            if replace {
                best = Some(cand);
            }
        }
        let res = best.unwrap_or(MatchedTemplateResult {
            species_label: "Unclassified_Click".into(),
            match_corr: 0.0,
            reject_corr: 0.0,
            margin: 0.0,
            accepted: false,
        });
        if res.accepted {
            c.species_class = res.species_label.clone();
        }
        results.push(res);
    }
    results
}

#[cfg(test)]
mod pamguard_and_triton_remora_tests {
    use super::*;
    use crate::airgun::{run_airgun_detector, AirgunConfig};
    use crate::fin_whale::{run_fin_whale_index, FinWhaleConfig};
    use crate::spice::{run_spice_click_detector, SpiceClickConfig};
    use soniclet_dsp::{compute_ltsa_columns, compute_spectrogram, LtsaConfig};
    use std::f64::consts::PI;

    #[test]
    fn airgun_detector_verifies_regular_ipi_survey_line() {
        let fs = 2_000.0;
        let dur = 35usize;
        let mut x = vec![0.0f64; fs as usize * dur];
        let mut rng: u64 = 101;
        for s in &mut x {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *s = ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 5.0;
        }
        // Inject 4 regular seismic airgun shots spaced exactly 8.0 seconds apart (at 4, 12, 20, 28 s)
        for &t_shot in &[4.0, 12.0, 20.0, 28.0] {
            let c = (t_shot * fs) as usize;
            for d in 0..400 {
                let env = (-(d as f64) / 80.0).exp();
                x[c + d] += 800.0 * env * (2.0 * PI * 90.0 * (d as f64) / fs).sin();
            }
        }
        let hits = run_airgun_detector(&x, fs, &AirgunConfig::default()).unwrap();
        assert_eq!(
            hits.len(),
            4,
            "Expected 4 confirmed airgun pulses, got {}",
            hits.len()
        );
    }

    #[test]
    fn fin_whale_20hz_index_detects_chorus_bout() {
        let fs = 200.0;
        let n = (fs * 30.0) as usize;
        let mut x = vec![0.0f64; n];
        let mut rng: u64 = 55;
        for (i, sample) in x.iter_mut().enumerate().take(n) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 20.0;
            let t = i as f64 / fs;
            let call = if (5.0..=25.0).contains(&t) {
                120.0 * (2.0 * PI * 21.0 * t).sin()
            } else {
                0.0
            };
            *sample = noise + call;
        }
        let ltsa = compute_ltsa_columns(
            &x,
            fs,
            &LtsaConfig {
                tave_sec: 2.0,
                nfft: 100,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::RawAdcCounts {
                bits_per_sample: 16,
            },
        )
        .unwrap();
        let res = run_fin_whale_index(
            &ltsa,
            &FinWhaleConfig {
                min_bout_sec: 10.0,
                ..Default::default()
            },
        );
        assert_eq!(res.bouts.len(), 1);
    }

    #[test]
    fn pamguard_whistle_moan_gpl_sweep_classifier_and_tdoa_bearing_all_work() {
        // 1. PAMGuard Whistle & Moan + GPL on an FM upsweep whistle (2 kHz -> 5 kHz)
        let fs = 16_000.0;
        let n = 32_000usize;
        let mut x = vec![0.0f64; n];
        let mut rng: u64 = 2027;
        for (i, sample) in x.iter_mut().enumerate().take(n) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 10.0;
            let t = i as f64 / fs;
            let sig = if (0.5..=1.2).contains(&t) {
                let f_t = 2000.0 + 3000.0 * ((t - 0.5) / 0.7);
                let phase =
                    2.0 * PI * (2000.0 * (t - 0.5) + 0.5 * (3000.0 / 0.7) * (t - 0.5).powi(2));
                let _ = f_t;
                500.0 * phase.sin()
            } else {
                0.0
            };
            *sample = noise + sig;
        }
        let spec = compute_spectrogram(
            &x,
            fs,
            &SpectrogramConfig {
                nfft: 512,
                overlap_pct: 50.0,
                window: WindowKind::HannSymmetric,
                detrend_mean: true,
                window_len: None,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::RawAdcCounts {
                bits_per_sample: 16,
            },
        )
        .unwrap();

        let contours = run_whistle_and_moan(
            &spec,
            &WhistleMoanConfig {
                low_freq_hz: 1500.0,
                high_freq_hz: 6000.0,
                snr_threshold_db: 8.0,
                min_duration_sec: 0.2,
                min_contour_bins: 6,
            },
        );
        assert_eq!(contours.len(), 1);
        assert!(contours[0].mean_slope_hz_per_sec > 2000.0);

        let gpl_hits = run_gpl_detector(
            &spec,
            &GplConfig {
                low_freq_hz: 1500.0,
                high_freq_hz: 6000.0,
                nu: 2.0,
                threshold_multiplier: 5.0,
                min_duration_sec: 0.2,
            },
        );
        assert!(!gpl_hits.is_empty());

        // 2. Stereo TDOA Bearing Localizer exact physics check!
        // Sound speed c = 1500 m/s, spacing d = 1.5 m => max delay = 1.0 ms.
        // For plane wave from +x 60 deg => cos(60) = 0.5 => ch1 leads ch0 by 0.5 ms (-50 samples @ 100 kHz)!
        let fs_b = 100_000.0;
        let mut ch0 = vec![0.0f64; 2000];
        let mut ch1 = vec![0.0f64; 2000];
        for i in 500..600 {
            let env = (-0.5 * ((i as f64 - 550.0) / 10.0).powi(2)).exp();
            let val = env * (2.0 * PI * 15_000.0 * (i as f64) / fs_b).sin();
            ch0[i + 50] = val; // arrives at ch0 0.5 ms AFTER ch1
            ch1[i] = val; // arrives at ch1 (x = +1.5 m) first!
        }
        let bearing = estimate_tdoa_bearing(&ch0, &ch1, fs_b, 1.5, 1500.0).unwrap();
        assert!(
            (bearing.bearing_deg - 60.0).abs() < 1.0,
            "Expected 60 deg bearing, got {:.2} deg",
            bearing.bearing_deg
        );

        // 3. Beaked Whale Upsweep Click Classifier + CTI + Chinese Whispers
        let mut bw = vec![0.0f64; 50_000];
        for k in 0..4 {
            let c = 8_000 + k * 10_000; // 100 ms ICI
            for d in -40i32..=40 {
                let t_ms = d as f64 / 100.0; // -0.4 .. +0.4 ms
                let env = (-0.5 * (t_ms / 0.14).powi(2)).exp();
                // Upsweep from 30 kHz to 46 kHz across 0.8 ms (+20 kHz/ms!)
                let phase = 2.0 * PI * (38.0 * t_ms + 0.5 * 20.0 * t_ms * t_ms);
                bw[(c + d) as usize] = 1500.0 * env * phase.cos();
            }
        }
        let clicks = run_spice_click_detector(
            &bw,
            fs_b,
            &SpiceClickConfig {
                low_freq_hz: 20_000.0,
                high_freq_hz: 49_000.0,
                tkeo_mad_multiplier: 10.0,
                min_ici_ms: 20.0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut classified =
            classify_clicks_pamguard(&bw, fs_b, &clicks, PamGuardClickPreset::BeakedWhaleSweep);
        assert_eq!(classified.len(), 4);
        assert!(classified[0].sweep_rate_khz_per_ms > 5.0);
        assert_eq!(classified[0].species_class, "BeakedWhale_FM");
        let trains = identify_click_trains(&mut classified, 300.0, 0.2, 3);
        assert_eq!(trains, 1);
        let n_clusters = chinese_whispers_cluster_clicks(&mut classified, 0.7, 10);
        assert_eq!(n_clusters, 1);
    }

    #[test]
    fn chinese_whispers_separates_two_distinct_species_with_realistic_spectral_jitter() {
        // Synthesize 10 clicks @ 30 kHz + 10 clicks @ 65 kHz (192 kHz sample rate)
        // embedded in broadband background noise so each single-frame FFT has realistic
        // bin-to-bin Rayleigh/exponential spectral jitter (~5 dB).
        let fs = 192_000.0;
        let total_samples = (fs * 0.5) as usize; // 0.5 s -> 96,000 samples
        let mut sig = vec![0.0f64; total_samples];
        let mut rng: u64 = 0x000D_C1DE_2027_u64;
        for s in &mut sig {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((rng >> 33) as f64 / (u32::MAX as f64)) - 0.5;
            *s = u * 8.0;
        }

        for k in 0..20usize {
            let center = 4_000 + k * 4_400; // ~22.9 ms spacing
            let f0 = if k < 10 { 30_000.0 } else { 65_000.0 };
            // Slight realistic per-click center-frequency jitter (+/- 1.5 kHz)
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let jitter_hz = (((rng >> 33) as f64 / (u32::MAX as f64)) - 0.5) * 3_000.0;
            let fc = f0 + jitter_hz;
            for d in -50i32..=50 {
                let t = d as f64 / fs;
                let env = (-0.5 * (t / 0.00009).powi(2)).exp();
                sig[(center as i32 + d) as usize] += 1200.0 * env * (2.0 * PI * fc * t).cos();
            }
        }

        let clicks = run_spice_click_detector(
            &sig,
            fs,
            &SpiceClickConfig {
                low_freq_hz: 15_000.0,
                high_freq_hz: 85_000.0,
                tkeo_mad_multiplier: 10.0,
                min_ici_ms: 10.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            clicks.len(),
            20,
            "Expected 20 detected clicks, got {}",
            clicks.len()
        );

        let mut classified =
            classify_clicks_pamguard(&sig, fs, &clicks, PamGuardClickPreset::Delphinid);
        assert_eq!(classified.len(), 20);

        let n_clusters = chinese_whispers_cluster_clicks(&mut classified, 0.75, 12);
        assert_eq!(
            n_clusters, 2,
            "Expected 10 clicks @ 30 kHz and 10 clicks @ 65 kHz to form exactly 2 clusters, got {}",
            n_clusters
        );

        let c0 = classified[0].cluster_id.unwrap();
        let c1 = classified[10].cluster_id.unwrap();
        assert_ne!(
            c0, c1,
            "30 kHz and 65 kHz species must receive distinct cluster IDs"
        );
        for (idx, item) in classified.iter().enumerate() {
            let expected = if idx < 10 { c0 } else { c1 };
            assert_eq!(
                item.cluster_id,
                Some(expected),
                "Click {} assigned to wrong cluster",
                idx
            );
        }
    }

    #[test]
    fn right_whale_upsweep_and_click_waveform_template_match_work() {
        // 1. Synthesize a 4 s clip @ 2000 Hz containing a 1.0 s Right Whale upcall (75 -> 200 Hz)
        let sr = 2_000.0;
        let n = (sr * 4.0) as usize;
        let mut rng: u64 = 55;
        let mut sig = vec![0.0_f64; n];
        for (i, slot) in sig.iter_mut().enumerate() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.05;
            let t = i as f64 / sr;
            let mut s = noise;
            if (1.2..=2.2).contains(&t) {
                let u = t - 1.2;
                // Instantaneous frequency ~ 75 + 125 * u^1.3 -> integrate phase
                let phase = 2.0 * PI * (75.0 * u + (125.0 / 2.3) * u.powf(2.3));
                let env = (PI * u).sin().max(0.0);
                s += 1.2 * env * phase.sin();
            }
            *slot = s;
        }
        let hits = run_right_whale_upsweep_detector(&sig, sr, 0.35);
        assert_eq!(
            hits.len(),
            1,
            "Expected 1 Right Whale upcall, got {:?}",
            hits
        );
        assert!(hits[0].start_sec >= 0.8 && hits[0].start_sec <= 1.6);

        // 2. Click waveform template matching with 3-sample lag
        let tpl: Vec<f64> = (0..64)
            .map(|i| {
                let x = (i as f64 - 32.0) / 5.0;
                (-0.5 * x * x).exp() * (2.0 * PI * 0.18 * i as f64).cos()
            })
            .collect();
        let mut shifted = vec![0.0_f64; 64];
        shifted[3..64].copy_from_slice(&tpl[..(64 - 3)]);
        let score = match_click_waveform_template(&shifted, &tpl);
        assert!(
            score > 0.95,
            "Expected template match > 0.95, got {:.3}",
            score
        );
    }

    #[test]
    fn matched_template_match_reject_pair_accepts_beaked_and_rejects_shrimp() {
        let freqs: Vec<f64> = (0..48).map(|k| k as f64 * 2.0).collect();
        let make_clk = |spec_fn: &dyn Fn(f64) -> f32| ClassifiedClick {
            click: ClickDetection {
                peak_time_sec: 0.1,
                pk_pk_amplitude: 0.5,
                peak_freq_hz: 38_000.0,
                ici_ms: None,
                snr_db: 20.0,
                event: DetectionEvent {
                    start_sec: 0.099,
                    end_sec: 0.101,
                    low_freq_hz: 10_000.0,
                    high_freq_hz: 90_000.0,
                    peak_freq_hz: Some(38_000.0),
                    snr_db: 20.0,
                    confidence: 0.9,
                    label: "Click".into(),
                    detector: "SPICE".into(),
                    notes: String::new(),
                },
            },
            species_class: "Unclassified_Click".into(),
            test_control_ratio_db: 10.0,
            sweep_rate_khz_per_ms: 0.0,
            waveform_snippet: Vec::new(),
            spectrum_db: freqs.iter().map(|&f| spec_fn(f)).collect(),
            train_id: None,
            cluster_id: None,
            bearing_deg: None,
        };

        let beaked_clk = make_clk(&|f| (-4.34 * ((f - 38.0) / 9.0).powi(2)) as f32);
        let shrimp_clk = make_clk(&|f| {
            if f <= 8.0 {
                (-0.5 * ((f - 6.0) / 3.0).powi(2)) as f32
            } else {
                (-0.14 * (f - 8.0)) as f32
            }
        });

        let tpls = vec![builtin_matched_template_pairs()[0].clone()];
        let mut clicks = vec![beaked_clk, shrimp_clk];
        let res = classify_clicks_matched_template(&mut clicks, &freqs, &tpls);
        assert!(
            res[0].accepted,
            "Beaked whale click must pass Beaked template: {:?}",
            res[0]
        );
        assert_eq!(clicks[0].species_class, "BeakedWhale_Template");
        assert!(
            !res[1].accepted,
            "Broadband shrimp click must fail Beaked vs Shrimp margin: {:?}",
            res[1]
        );
    }

    #[test]
    fn whistle_crossing_short_call_and_zero_noise_fp_regression() {
        use crate::physics_bench::{match_events_iou, scene_dolphin_whistles_overlapping};

        let sr = 48_000.0;
        let spec_cfg = SpectrogramConfig {
            nfft: 1024,
            overlap_pct: 75.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        };

        // 1. Short legitimate 100 ms dolphin whistle (6.0 -> 7.5 kHz, 15 kHz/s) at +6 dB SNR MUST be preserved
        let n = (sr * 1.5) as usize;
        let mut seed: u64 = 0x5EED_1001;
        let mut next_gauss = || -> f64 {
            let mut u = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 11) as f64 / (1u64 << 53) as f64).max(1e-12)
            };
            (-2.0 * u().ln()).sqrt() * (2.0 * PI * u()).cos()
        };
        let sig_amp = 0.25_f64;
        let noise_rms = (sig_amp / std::f64::consts::SQRT_2) / 10.0_f64.powf(6.0 / 20.0);
        let mut short_sig: Vec<f64> = (0..n).map(|_| noise_rms * next_gauss()).collect();
        let mut phase = 0.0_f64;
        for (i, slot) in short_sig.iter_mut().enumerate() {
            let t = i as f64 / sr;
            if (0.60..=0.70).contains(&t) {
                let u = (t - 0.60) / 0.10;
                let f = 6_000.0 + 1_500.0 * u;
                phase += 2.0 * PI * f / sr;
                let env = (PI * u).sin().powf(0.35).clamp(0.0, 1.0);
                *slot += sig_amp * env * phase.sin();
            }
        }
        let spec_short = compute_spectrogram(
            &short_sig,
            sr,
            &spec_cfg,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .unwrap();
        let short_hits = run_whistle_and_moan(
            &spec_short,
            &WhistleMoanConfig {
                low_freq_hz: 1_500.0,
                high_freq_hz: 18_000.0,
                snr_threshold_db: 6.0,
                min_duration_sec: 0.08,
                min_contour_bins: 6,
            },
        );
        assert_eq!(
            short_hits.len(),
            1,
            "Short 100 ms whistle at +6 dB SNR must be detected cleanly without FP: {:?}",
            short_hits.iter().map(|c| &c.event).collect::<Vec<_>>()
        );

        // 2. Stationary white Gaussian noise (3.0 s, 48 kHz) MUST produce 0 false positives
        let n_noise = (sr * 3.0) as usize;
        let noise_only: Vec<f64> = (0..n_noise).map(|_| 0.05 * next_gauss()).collect();
        let spec_noise = compute_spectrogram(
            &noise_only,
            sr,
            &spec_cfg,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .unwrap();
        let noise_hits = run_whistle_and_moan(
            &spec_noise,
            &WhistleMoanConfig {
                low_freq_hz: 1_500.0,
                high_freq_hz: 18_000.0,
                snr_threshold_db: 6.0,
                min_duration_sec: 0.08,
                min_contour_bins: 6,
            },
        );
        assert_eq!(
            noise_hits.len(),
            0,
            "Pure Gaussian noise must produce 0 whistle FPs, got {}",
            noise_hits.len()
        );

        // 3. Crossing whistles + 2nd harmonic at +0, +6, +12, +20 dB MUST all score F1 = 1.000
        for &snr in &[0.0_f64, 6.0, 12.0, 20.0] {
            let sc = scene_dolphin_whistles_overlapping(snr);
            let spec = compute_spectrogram(
                &sc.samples_channels[0],
                sc.sample_rate,
                &spec_cfg,
                &CalibrationMode::Uncalibrated,
                SampleRepresentation::NormalizedFullScale,
            )
            .unwrap();
            let cs = run_whistle_and_moan(
                &spec,
                &WhistleMoanConfig {
                    low_freq_hz: 2_500.0,
                    high_freq_hz: 14_000.0,
                    snr_threshold_db: 7.0,
                    min_duration_sec: 0.25,
                    min_contour_bins: 6,
                },
            );
            let evs: Vec<DetectionEvent> = cs.iter().map(|c| c.event.clone()).collect();
            let rep = match_events_iou(&sc.ground_truth, &evs, 0.30, None);
            assert!(
                (rep.f1 - 1.0).abs() < 1e-9,
                "Expected F1=1.000 at +{snr} dB crossing whistles, got TP={} FP={} FN={} F1={:.3}",
                rep.tp,
                rep.fp,
                rep.fn_count,
                rep.f1
            );
        }
    }
}
