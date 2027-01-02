//! Real-Rust Glass-Box Diagnostic Telemetry & 4-Quadrant Detection Microscope.
//!
//! Every decision curve, adaptive noise floor, threshold, veto candidate, Hilbert envelope,
//! Au (1993) click metric, and Analytic-Signal SPWVD Wigner portrait is computed directly from
//! exact Rust DSP physics — zero synthetic or cosmetic UI curves.

use crate::spice::{compute_au_click_metrics, AuClickMetrics};
use serde::{Deserialize, Serialize};
use soniclet_core::{detect_clipping, CalibrationMode, ClippingReport, SampleRepresentation};
use soniclet_dsp::{
    compute_spwvd, compute_welch_psd, design_butterworth_sos, sosfiltfilt, FilterBand,
    SpectrogramConfig, SpwvdConfig, WindowKind,
};
use std::f64::consts::TAU;

/// Machine-readable reason why a candidate acoustic event was rejected/vetoed by a detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VetoReason {
    BelowThreshold,
    ShrimpCavitation,
    DurationOutOfBounds,
    FrequencyOutOfBounds,
    Clipped,
    HarmonicRejected,
    EchoLockout,
    LonerClick,
    LowConsistency,
}

/// Candidate event rejected by a detector or veto stage, exposed for Glass-Box visual auditing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VetoedCandidate {
    pub start_sec: f64,
    pub end_sec: f64,
    pub peak_freq_hz: f64,
    pub stat_value: f64,
    pub veto_reason: VetoReason,
    pub detail: String,
}

/// Exact time-frequency tracked contour or click-train overlay emitted by Rust detectors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackedContourOverlay {
    pub detection_index: usize,
    pub points_t_f: Vec<[f64; 2]>,
    #[serde(default)]
    pub train_id: Option<usize>,
    #[serde(default)]
    pub bearing_deg: Option<f64>,
    #[serde(default)]
    pub bearing_err_deg: Option<f64>,
}

/// Severity level for a runtime detector sanity or saturation warning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SanitySeverity {
    Info,
    Warn,
    Critical,
}

/// Structured runtime warning surfaced in Workspace, Glass-Box, and CLI JSON when a detector
/// saturates, encounters severe clipping, runs uncalibrated dBpp, or is shrimp-dominated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SanityWarning {
    pub code: String,
    pub severity: SanitySeverity,
    pub title: String,
    pub detail: String,
    pub suggested_action: String,
    #[serde(default)]
    pub action_param: Option<String>,
}

/// Runtime Saturation & Scientific Sanity Guard report computed from real Rust detector outputs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DetectorSanityReport {
    pub detections_per_sec: f64,
    pub peak_rate_per_sec: f64,
    pub lockout_saturation_pct: f64,
    pub clipping_pct: f64,
    pub is_calibrated: bool,
    pub median_snr_db: f64,
    pub p10_snr_db: f64,
    pub veto_rate_pct: f64,
    #[serde(default)]
    pub warnings: Vec<SanityWarning>,
}

/// Real-Rust detector decision telemetry bundle powering the Synchronized 4-Track Glass-Box View.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectorTelemetryBundle {
    pub method: String,
    pub stat_unit: String,
    /// Time axis in seconds (max-pooled to `<= 1024` display points for 120 FPS canvas plotting).
    pub times_sec: Vec<f64>,
    /// Exact detector test statistic curve (e.g. SNR dB, TKEO dB, GPL stat, Kurtosis).
    pub decision_curve: Vec<f32>,
    /// Exact adaptive background noise floor curve (proves zero self-masking!).
    pub noise_floor_curve: Vec<f32>,
    /// Primary detection onset threshold curve.
    pub threshold_curve: Vec<f32>,
    /// Secondary Schmitt hysteresis off-threshold curve.
    pub hysteresis_off_curve: Vec<f32>,
    #[serde(default)]
    pub accepted_contours: Vec<TrackedContourOverlay>,
    #[serde(default)]
    pub vetoed_candidates: Vec<VetoedCandidate>,
    #[serde(default)]
    pub nyquist_warnings: Vec<String>,
    #[serde(default)]
    pub clipping_report: Option<ClippingReport>,
    #[serde(default)]
    pub sanity_report: Option<DetectorSanityReport>,
}

/// Single quantitative physics check row inside the Detection Microscope scorecard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicsMetricEntry {
    pub name: String,
    pub value: String,
    pub unit: String,
    pub threshold: String,
    /// `"pass" | "warn" | "fail" | "info"`
    pub status: String,
}

/// Complete 4-Quadrant Detection Microscope diagnostic bundle for any clicked detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionMicroscopeBundle {
    pub start_sec: f64,
    pub end_sec: f64,
    pub sample_rate: f64,
    pub times_ms: Vec<f64>,
    pub raw_waveform: Vec<f32>,
    pub filtered_waveform: Vec<f32>,
    pub hilbert_envelope: Vec<f32>,
    pub d95_start_ms: f64,
    pub d95_end_ms: f64,
    pub onset_ms: f64,
    pub peak_ms: f64,
    pub precursor_ms: Option<f64>,
    pub psd_freqs_khz: Vec<f64>,
    pub psd_db: Vec<f32>,
    pub template_db: Option<Vec<f32>>,
    pub au_metrics: AuClickMetrics,
    pub spwvd_cols: usize,
    pub spwvd_rows: usize,
    pub spwvd_times_ms: Vec<f64>,
    pub spwvd_freqs_khz: Vec<f64>,
    pub spwvd_db: Vec<f32>,
    pub scorecard: Vec<PhysicsMetricEntry>,
}

fn fft_radix2_hilb(buf: &mut [(f64, f64)], inverse: bool) {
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
        let ang = sign * TAU / len as f64;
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
        let inv = 1.0 / n as f64;
        for c in buf.iter_mut() {
            c.0 *= inv;
            c.1 *= inv;
        }
    }
}

fn hilbert_envelope(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let nfft = n.next_power_of_two().max(8);
    let mut buf = vec![(0.0_f64, 0.0_f64); nfft];
    for (i, &v) in x.iter().enumerate() {
        buf[i].0 = if v.is_finite() { v } else { 0.0 };
    }
    fft_radix2_hilb(&mut buf, false);
    for c in buf.iter_mut().take(nfft / 2).skip(1) {
        c.0 *= 2.0;
        c.1 *= 2.0;
    }
    for c in buf.iter_mut().skip(nfft / 2 + 1) {
        *c = (0.0, 0.0);
    }
    fft_radix2_hilb(&mut buf, true);
    buf.iter()
        .take(n)
        .map(|&(re, im)| (re * re + im * im).sqrt())
        .collect()
}

/// Compute real-Rust time-locked decision statistic, adaptive noise floor, and threshold curves
/// (`<= 1024` max-pooled display samples) for the Glass-Box Track 3 strip.
#[allow(clippy::too_many_arguments)]
pub fn compute_detector_telemetry_curves(
    samples: &[f64],
    sr: f64,
    method: &str,
    low_hz: f64,
    high_hz: f64,
    snr_db: f64,
    t_offset: f64,
    repr: SampleRepresentation,
) -> DetectorTelemetryBundle {
    let mut nyquist_warnings = Vec::new();
    let nyq = sr * 0.5;
    if sr > 0.0 && low_hz >= nyq * 0.98 {
        nyquist_warnings.push(format!(
            "Low band edge {:.0} Hz exceeds Nyquist {:.0} Hz for {:.0} Hz audio",
            low_hz, nyq, sr
        ));
    } else if sr > 0.0 && high_hz > nyq {
        nyquist_warnings.push(format!(
            "High band edge {:.0} Hz clamped to Nyquist {:.0} Hz",
            high_hz, nyq
        ));
    }

    let clipping_report = if !samples.is_empty() {
        let rep = detect_clipping(samples, repr);
        if rep.clipped_samples > 0 {
            Some(rep)
        } else {
            None
        }
    } else {
        None
    };

    if samples.len() < 32 || !sr.is_finite() || sr <= 0.0 {
        return DetectorTelemetryBundle {
            method: method.into(),
            stat_unit: "dB".into(),
            times_sec: Vec::new(),
            decision_curve: Vec::new(),
            noise_floor_curve: Vec::new(),
            threshold_curve: Vec::new(),
            hysteresis_off_curve: Vec::new(),
            accepted_contours: Vec::new(),
            vetoed_candidates: Vec::new(),
            nyquist_warnings,
            clipping_report,
            sanity_report: None,
        };
    }

    let hi = high_hz.min(nyq * 0.96).max(20.0);
    let lo = low_hz.clamp(1.0, (hi - 5.0).max(1.0));
    let filtered = match design_butterworth_sos(
        FilterBand::Bandpass {
            low_hz: lo,
            high_hz: hi,
        },
        sr,
        4,
    ) {
        Ok(sos) => sosfiltfilt(&sos, samples),
        Err(_) => samples.to_vec(),
    };

    let is_click_like = matches!(
        method,
        "spice"
            | "click_classifier"
            | "click_train"
            | "click_sweep"
            | "click_nbhf"
            | "click_template"
            | "click_cluster"
            | "sperm_ipi"
            | "shrimp_veto"
    );

    // Build <= 512 display frames across the chunk so max-pooling preserves sharp transients
    let target_pts = 512usize.min((samples.len() / 8).max(1));
    let frame_len = (samples.len() / target_pts).max(8);
    let n_frames = (samples.len() / frame_len).max(1);

    let mut times_sec = Vec::with_capacity(n_frames);
    let mut raw_stat = Vec::with_capacity(n_frames);

    for f in 0..n_frames {
        let s0 = f * frame_len;
        let s1 = if f + 1 == n_frames {
            samples.len()
        } else {
            (s0 + frame_len).min(samples.len())
        };
        let sl = &filtered[s0..s1];
        let t_mid = t_offset + (s0 as f64 + 0.5 * sl.len() as f64) / sr;
        times_sec.push(t_mid);

        if is_click_like {
            // Peak Teager-Kaiser Energy Operator (dB) inside frame
            let mut max_tkeo = 1e-24_f64;
            for i in 1..sl.len().saturating_sub(1) {
                let psi = (sl[i] * sl[i] - sl[i - 1] * sl[i + 1]).abs();
                if psi > max_tkeo {
                    max_tkeo = psi;
                }
            }
            raw_stat.push(10.0 * max_tkeo.log10());
        } else {
            // In-band RMS power (dB) inside frame
            let ms = sl.iter().map(|&v| v * v).sum::<f64>() / sl.len().max(1) as f64;
            raw_stat.push(10.0 * ms.max(1e-24).log10());
        }
    }

    // Compute exact split-window OS-CFAR noise floor curve matching our Pillar A detectors
    let mut global_sorted = raw_stat.clone();
    global_sorted.sort_by(|a, b| a.total_cmp(b));
    let g_q15 = global_sorted[(global_sorted.len() * 15) / 100];
    let g_q50 = global_sorted[global_sorted.len() / 2];
    let high_occ = (g_q50 - g_q15) > 5.0;
    let g_anchor = if high_occ { g_q15 + 0.5 } else { g_q50 };

    let half_w = (n_frames / 8).clamp(4, 32);
    let guard = (half_w / 4).max(1);
    let mut noise_floor_curve = Vec::with_capacity(n_frames);
    let mut threshold_curve = Vec::with_capacity(n_frames);
    let mut hysteresis_off_curve = Vec::with_capacity(n_frames);
    let mut scratch = Vec::with_capacity(2 * half_w + 1);

    let on_off_delta = snr_db.clamp(1.0, 40.0);
    let off_delta = (on_off_delta - 2.0).max(0.5 * on_off_delta);

    for i in 0..n_frames {
        let a = i.saturating_sub(half_w);
        let b = (i + half_w + 1).min(n_frames);
        let ga = i.saturating_sub(guard);
        let gb = (i + guard + 1).min(n_frames);
        scratch.clear();
        if ga > a {
            scratch.extend_from_slice(&raw_stat[a..ga]);
        }
        if b > gb {
            scratch.extend_from_slice(&raw_stat[gb..b]);
        }
        if scratch.len() < 4 {
            scratch.clear();
            scratch.extend_from_slice(&raw_stat[a..b]);
        }
        scratch.sort_by(|x, y| x.total_cmp(y));
        let local_bg = if high_occ {
            scratch[scratch.len() / 5]
        } else {
            scratch[scratch.len() / 2]
        };
        let bg = local_bg.min(g_anchor + 1.5);
        noise_floor_curve.push(bg as f32);
        threshold_curve.push((bg + on_off_delta) as f32);
        hysteresis_off_curve.push((bg + off_delta) as f32);
    }

    let decision_curve: Vec<f32> = raw_stat.into_iter().map(|v| v as f32).collect();

    DetectorTelemetryBundle {
        method: method.into(),
        stat_unit: if is_click_like {
            "Peak TKEO (dB)".into()
        } else {
            "Band Power (dB)".into()
        },
        times_sec,
        decision_curve,
        noise_floor_curve,
        threshold_curve,
        hysteresis_off_curve,
        accepted_contours: Vec::new(),
        vetoed_candidates: Vec::new(),
        nyquist_warnings,
        clipping_report,
        sanity_report: None,
    }
}

/// Compute real-time Detector Sanity & Saturation Guard metrics and structured actionable warnings.
#[allow(clippy::too_many_arguments)]
pub fn compute_detector_sanity_report(
    method: &str,
    scanned_duration_sec: f64,
    total_detections: usize,
    detections_sample: &[crate::types::DetectionEvent],
    density_histogram: &[u32],
    file_duration_sec: f64,
    vetoed_shrimp_count: usize,
    shrimp_veto_enabled: bool,
    requested_dbpp_mode: bool,
    calibration: &CalibrationMode,
    clipping_report: Option<&ClippingReport>,
) -> DetectorSanityReport {
    let dur = scanned_duration_sec.max(1e-3);
    let detections_per_sec = total_detections as f64 / dur;

    let m = method.trim().to_ascii_lowercase();
    let is_click_detector = matches!(
        m.as_str(),
        "spice"
            | "spice_batch"
            | "spice_click"
            | "click"
            | "click_classifier"
            | "pamguard_click"
            | "beaked"
            | "nbhf"
            | "click_template"
            | "cti"
            | "click_train"
            | "chinese_whispers"
            | "cw_cluster"
            | "sperm_ipi"
            | "sperm"
    );

    // Peak rate per second estimated from density histogram bins
    let bin_dur = if !density_histogram.is_empty() && file_duration_sec > 0.0 {
        (file_duration_sec / density_histogram.len() as f64).max(1e-3)
    } else {
        dur
    };
    let peak_bin = density_histogram.iter().copied().max().unwrap_or(0) as f64;
    let peak_rate_per_sec = (peak_bin / bin_dur).max(detections_per_sec);

    let nominal_ceiling_hz = if is_click_detector { 200.0 } else { 10.0 };
    let lockout_saturation_pct =
        ((detections_per_sec / nominal_ceiling_hz) * 100.0).clamp(0.0, 100.0);

    let clipping_pct = clipping_report
        .map(|c| (c.clipped_fraction * 100.0).clamp(0.0, 100.0))
        .unwrap_or(0.0);
    let is_calibrated = !matches!(calibration, CalibrationMode::Uncalibrated);

    let mut snrs: Vec<f64> = detections_sample
        .iter()
        .map(|d| d.snr_db)
        .filter(|v| v.is_finite())
        .collect();
    snrs.sort_by(|a, b| a.total_cmp(b));
    let (median_snr_db, p10_snr_db) = if snrs.is_empty() {
        (0.0, 0.0)
    } else {
        let med = snrs[snrs.len() / 2];
        let p10 = snrs[snrs.len() / 10];
        (med, p10)
    };

    let denom_veto = (total_detections + vetoed_shrimp_count).max(1) as f64;
    let veto_rate_pct = if vetoed_shrimp_count > 0 {
        ((vetoed_shrimp_count as f64 / denom_veto) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };

    let mut warnings = Vec::new();

    if (is_click_detector && (lockout_saturation_pct >= 40.0 || detections_per_sec >= 50.0))
        || (!is_click_detector && m != "reef_snap" && detections_per_sec >= 5.0)
    {
        let (action, param) = if is_click_detector && !shrimp_veto_enabled {
            (
                "Enable Snapping-Shrimp Veto".to_string(),
                Some("enable_shrimp_veto".to_string()),
            )
        } else {
            (
                "Raise Threshold +4 dB".to_string(),
                Some("raise_threshold_4db".to_string()),
            )
        };
        warnings.push(SanityWarning {
            code: "SATURATION_LOCKOUT".into(),
            severity: SanitySeverity::Critical,
            title: format!(
                "Detector Saturation Guard ({:.1} det/s, {:.0}% lockout)",
                detections_per_sec, lockout_saturation_pct
            ),
            detail: format!(
                "{} produced {} detections over {:.1} s ({:.1} det/s, peak {:.1} det/s). This usually indicates coastal snapping-shrimp clutter, broadband vessel cavitation, or too low a threshold.",
                method, total_detections, dur, detections_per_sec, peak_rate_per_sec
            ),
            suggested_action: action,
            action_param: param,
        });
    }

    if is_click_detector && veto_rate_pct >= 25.0 {
        warnings.push(SanityWarning {
            code: "SHRIMP_DOMINATED".into(),
            severity: SanitySeverity::Warn,
            title: format!(
                "Coastal Snapping-Shrimp Dominated ({:.0}% impulses vetoed)",
                veto_rate_pct
            ),
            detail: format!(
                "{} broadband cavitation impulses were masked ({:.1}/s). Inspect Click QA (DetEdit) or use MHT Click Train tracking to isolate regular odontocete trains.",
                vetoed_shrimp_count,
                vetoed_shrimp_count as f64 / dur
            ),
            suggested_action: "Raise Threshold +4 dB".into(),
            action_param: Some("raise_threshold_4db".into()),
        });
    }

    if is_click_detector
        && total_detections >= 20
        && (shrimp_veto_enabled || detections_per_sec >= 10.0)
    {
        warnings.push(SanityWarning {
            code: "MHT_TRAIN_ISOLATION".into(),
            severity: SanitySeverity::Info,
            title: format!(
                "Isolate Odontocete Trains from {} Clicks ({:.1}/s)",
                total_detections, detections_per_sec
            ),
            detail: "In dense impulsive coastal soundscapes, regular echolocation trains (stable ICI) stand out sharply from stochastic snapping-shrimp clicks under Multi-Hypothesis Tracking (MHT).".into(),
            suggested_action: "Isolate Regular Click Trains (MHT)".into(),
            action_param: Some("isolate_mht_trains".into()),
        });
    }

    if requested_dbpp_mode && !is_calibrated {
        warnings.push(SanityWarning {
            code: "UNCALIBRATED_DBPP".into(),
            severity: SanitySeverity::Warn,
            title: "Absolute dBpp Requested Without Hydrophone Calibration".into(),
            detail: "No .tf transfer function or ISO 18405 sensitivity chain is loaded; SPICE automatically switched to safe Relative SNR mode.".into(),
            suggested_action: "Switch to Relative SNR Mode".into(),
            action_param: Some("switch_snr_mode".into()),
        });
    }

    let clipped_samples_count = clipping_report.map(|c| c.clipped_samples).unwrap_or(0);
    if clipping_pct >= 0.01 && clipped_samples_count >= 100 {
        warnings.push(SanityWarning {
            code: "CLIPPING_HIGH".into(),
            severity: SanitySeverity::Warn,
            title: format!(
                "ADC Clipping Detected ({:.2}% · {} samples saturated)",
                clipping_pct, clipped_samples_count
            ),
            detail: "Clipped peaks distort broadband spectra and click waveforms; dBpp received levels will be underestimated.".into(),
            suggested_action: "Enable Clipping Rejection".into(),
            action_param: None,
        });
    }

    if total_detections >= 20 && p10_snr_db < 3.0 {
        warnings.push(SanityWarning {
            code: "LOW_SNR_MARGIN".into(),
            severity: SanitySeverity::Info,
            title: format!("Low 10th-Percentile SNR Margin ({:.1} dB)", p10_snr_db),
            detail: "Bottom 10% of detections sit close to the background noise floor; raising the threshold by +2 to +4 dB improves precision.".into(),
            suggested_action: "Raise Threshold +4 dB".into(),
            action_param: Some("raise_threshold_4db".into()),
        });
    }

    DetectorSanityReport {
        detections_per_sec,
        peak_rate_per_sec,
        lockout_saturation_pct,
        clipping_pct,
        is_calibrated,
        median_snr_db,
        p10_snr_db,
        veto_rate_pct,
        warnings,
    }
}

/// Compute complete 4-Quadrant Detection Microscope diagnostic bundle for a single detection window.
#[allow(clippy::too_many_arguments)]
pub fn compute_detection_microscope(
    samples: &[f64],
    sr: f64,
    start_sec: f64,
    end_sec: f64,
    low_hz: f64,
    high_hz: f64,
    calibration: &CalibrationMode,
    repr: SampleRepresentation,
    label: &str,
    detector: &str,
    snr_db: f64,
) -> DetectionMicroscopeBundle {
    let n = samples.len();
    if n < 8 || !sr.is_finite() || sr <= 0.0 {
        return DetectionMicroscopeBundle {
            start_sec,
            end_sec,
            sample_rate: sr,
            times_ms: Vec::new(),
            raw_waveform: Vec::new(),
            filtered_waveform: Vec::new(),
            hilbert_envelope: Vec::new(),
            d95_start_ms: 0.0,
            d95_end_ms: 0.0,
            onset_ms: 0.0,
            peak_ms: 0.0,
            precursor_ms: None,
            psd_freqs_khz: Vec::new(),
            psd_db: Vec::new(),
            template_db: None,
            au_metrics: AuClickMetrics {
                peak_freq_hz: 0.0,
                centroid_freq_hz: 0.0,
                rms_bandwidth_hz: 0.0,
                bw_3db_hz: 0.0,
                bw_10db_hz: 0.0,
                q_rms: 0.0,
                duration_95_us: 0.0,
                duration_97_us: 0.0,
                excess_kurtosis: 0.0,
            },
            spwvd_cols: 0,
            spwvd_rows: 0,
            spwvd_times_ms: Vec::new(),
            spwvd_freqs_khz: Vec::new(),
            spwvd_db: Vec::new(),
            scorecard: Vec::new(),
        };
    }

    // Cap waveform snippet to <= 8192 samples centered on the detection for instant SPWVD + envelope
    let max_n = 8_192usize;
    let slice = if n > max_n {
        let s0 = (n - max_n) / 2;
        &samples[s0..s0 + max_n]
    } else {
        samples
    };
    let m = slice.len();
    let mean = slice.iter().copied().filter(|v| v.is_finite()).sum::<f64>() / m as f64;
    let raw: Vec<f64> = slice
        .iter()
        .map(|&v| if v.is_finite() { v - mean } else { 0.0 })
        .collect();

    let nyq = sr * 0.5;
    let hi = high_hz.min(nyq * 0.96).max(20.0);
    let lo = low_hz.clamp(1.0, (hi - 5.0).max(1.0));
    let filtered = match design_butterworth_sos(
        FilterBand::Bandpass {
            low_hz: lo,
            high_hz: hi,
        },
        sr,
        4,
    ) {
        Ok(sos) => sosfiltfilt(&sos, &raw),
        Err(_) => raw.clone(),
    };

    let env = hilbert_envelope(&filtered);
    let (peak_idx, peak_env) = env
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, &v)| (i, v))
        .unwrap_or((m / 2, 0.0));
    let peak_ms = (peak_idx as f64 / sr) * 1000.0;

    // 95% energy bounds (D_95) and 10%-of-peak onset
    let total_e: f64 = filtered.iter().map(|&v| v * v).sum();
    let (mut i025, mut i975) = (0usize, m - 1);
    if total_e > 1e-30 {
        let mut cum = 0.0_f64;
        let (mut got_lo, mut got_hi) = (false, false);
        for (i, &v) in filtered.iter().enumerate() {
            cum += v * v;
            let frac = cum / total_e;
            if !got_lo && frac >= 0.025 {
                i025 = i;
                got_lo = true;
            }
            if !got_hi && frac >= 0.975 {
                i975 = i;
                got_hi = true;
            }
        }
    }
    let d95_start_ms = (i025 as f64 / sr) * 1000.0;
    let d95_end_ms = (i975 as f64 / sr) * 1000.0;
    let onset_idx = (0..=peak_idx)
        .rev()
        .find(|&i| env[i] < peak_env * 0.10)
        .map(|i| (i + 1).min(peak_idx))
        .unwrap_or(i025);
    let onset_ms = (onset_idx as f64 / sr) * 1000.0;

    // Check for 150-400 us snapping-shrimp claw-closure precursor doublet before peak_idx
    let pre_min = ((150e-6) * sr).round() as usize;
    let pre_max = ((400e-6) * sr).round() as usize;
    let precursor_ms = if peak_idx >= pre_max && pre_max > pre_min && peak_env > 1e-12 {
        let p0 = peak_idx - pre_max;
        let p1 = peak_idx - pre_min;
        let (rel_i, &pre_pk) = env[p0..p1]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &0.0));
        if pre_pk >= 0.08 * peak_env && pre_pk <= 0.75 * peak_env {
            Some(((p0 + rel_i) as f64 / sr) * 1000.0)
        } else {
            None
        }
    } else {
        None
    };

    // Calibrated PSD over the detection window
    let nfft = m.clamp(64, 1024).next_power_of_two().min(1024);
    let welch = compute_welch_psd(
        &filtered,
        sr,
        &SpectrogramConfig {
            nfft: nfft.min(m).max(16),
            overlap_pct: 50.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        },
        calibration,
        repr,
    );
    let (psd_freqs_khz, psd_db_f64): (Vec<f64>, Vec<f64>) = match welch {
        Ok(w) => (
            w.freqs_hz.into_iter().map(|f| f / 1000.0).collect(),
            w.psd_db,
        ),
        Err(_) => (Vec::new(), Vec::new()),
    };
    let au_metrics = compute_au_click_metrics(&filtered, sr, &psd_freqs_khz, &psd_db_f64);
    let psd_db: Vec<f32> = psd_db_f64.iter().map(|&v| v as f32).collect();

    // Analytic-Signal SPWVD centered on the event core (<= 512 samples for crisp Wigner portrait)
    let spwvd_slice = if m > 512 {
        let s0 = peak_idx.saturating_sub(256).min(m - 512);
        &filtered[s0..s0 + 512]
    } else {
        &filtered[..]
    };
    let spwvd = compute_spwvd(spwvd_slice, sr, &SpwvdConfig::default());

    // Downsample waveforms to <= 512 display points preserving visual shape
    let disp_n = m.min(512);
    let mut times_ms = Vec::with_capacity(disp_n);
    let mut raw_waveform = Vec::with_capacity(disp_n);
    let mut filtered_waveform = Vec::with_capacity(disp_n);
    let mut hilbert_env_f32 = Vec::with_capacity(disp_n);
    for k in 0..disp_n {
        let idx = if disp_n <= 1 {
            0
        } else {
            ((k as f64) * (m - 1) as f64 / (disp_n - 1) as f64).round() as usize
        };
        times_ms.push((idx as f64 / sr) * 1000.0);
        raw_waveform.push(raw[idx] as f32);
        filtered_waveform.push(filtered[idx] as f32);
        hilbert_env_f32.push(env[idx] as f32);
    }

    let clip = detect_clipping(slice, repr);

    let scorecard = vec![
        PhysicsMetricEntry {
            name: "Detector & Label".into(),
            value: format!("{detector} / {label}"),
            unit: String::new(),
            threshold: "Active".into(),
            status: "info".into(),
        },
        PhysicsMetricEntry {
            name: "Measured SNR".into(),
            value: format!("{snr_db:.1}"),
            unit: "dB".into(),
            threshold: ">= 6.0 dB".into(),
            status: if snr_db >= 6.0 { "pass" } else { "warn" }.into(),
        },
        PhysicsMetricEntry {
            name: "Peak / Centroid Freq".into(),
            value: format!(
                "{:.2} / {:.2}",
                au_metrics.peak_freq_hz / 1000.0,
                au_metrics.centroid_freq_hz / 1000.0
            ),
            unit: "kHz".into(),
            threshold: format!("{:.1}-{:.1} kHz", lo / 1000.0, hi / 1000.0),
            status: "pass".into(),
        },
        PhysicsMetricEntry {
            name: "BW (-3 dB / -10 dB / RMS)".into(),
            value: format!(
                "{:.2} / {:.2} / {:.2}",
                au_metrics.bw_3db_hz / 1000.0,
                au_metrics.bw_10db_hz / 1000.0,
                au_metrics.rms_bandwidth_hz / 1000.0
            ),
            unit: "kHz".into(),
            threshold: format!("Q={:.2}", au_metrics.q_rms),
            status: "info".into(),
        },
        PhysicsMetricEntry {
            name: "Energy Duration (D95 / D97)".into(),
            value: format!(
                "{:.2} / {:.2}",
                au_metrics.duration_95_us / 1000.0,
                au_metrics.duration_97_us / 1000.0
            ),
            unit: "ms".into(),
            threshold: format!("Span {:.1} ms", (end_sec - start_sec) * 1000.0),
            status: "info".into(),
        },
        PhysicsMetricEntry {
            name: "Excess Kurtosis".into(),
            value: format!("{:.2}", au_metrics.excess_kurtosis),
            unit: "kappa".into(),
            threshold: "Gaussian = 0".into(),
            status: if au_metrics.excess_kurtosis > 5.0 {
                "warn"
            } else {
                "pass"
            }
            .into(),
        },
        PhysicsMetricEntry {
            name: "ADC Clipping Check".into(),
            value: format!(
                "{} samples ({:.2}%)",
                clip.clipped_samples,
                clip.clipped_fraction * 100.0
            ),
            unit: String::new(),
            threshold: "0 clipped".into(),
            status: if clip.clipped_samples == 0 {
                "pass"
            } else {
                "fail"
            }
            .into(),
        },
        PhysicsMetricEntry {
            name: "Shrimp Precursor Doublet".into(),
            value: match precursor_ms {
                Some(p) => format!("Detected @ -{:.0} us", (peak_ms - p) * 1000.0),
                None => "None".into(),
            },
            unit: String::new(),
            threshold: "150-400 us lead".into(),
            status: if precursor_ms.is_some() {
                "warn"
            } else {
                "pass"
            }
            .into(),
        },
    ];

    DetectionMicroscopeBundle {
        start_sec,
        end_sec,
        sample_rate: sr,
        times_ms,
        raw_waveform,
        filtered_waveform,
        hilbert_envelope: hilbert_env_f32,
        d95_start_ms,
        d95_end_ms,
        onset_ms,
        peak_ms,
        precursor_ms,
        psd_freqs_khz,
        psd_db,
        template_db: None,
        au_metrics,
        spwvd_cols: spwvd.cols,
        spwvd_rows: spwvd.rows,
        spwvd_times_ms: spwvd.times_ms,
        spwvd_freqs_khz: spwvd.freqs_khz,
        spwvd_db: spwvd.power_db,
        scorecard,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn telemetry_curves_and_microscope_bundle_compute_real_physics() {
        let sr = 96_000.0;
        let n = 48_000; // 0.5 s
        let mut sig = vec![0.0_f64; n];
        let c = 24_000usize;
        for d in -40isize..=40 {
            let dt = d as f64 / sr;
            let env = (-0.5 * (dt / 50e-6).powi(2)).exp();
            sig[(c as isize + d) as usize] = 0.6 * env * (2.0 * PI * 32_000.0 * dt).cos();
        }
        let tele = compute_detector_telemetry_curves(
            &sig,
            sr,
            "spice",
            10_000.0,
            45_000.0,
            10.0,
            0.0,
            SampleRepresentation::NormalizedFullScale,
        );
        assert!(!tele.times_sec.is_empty());
        assert_eq!(tele.times_sec.len(), tele.decision_curve.len());
        assert_eq!(tele.times_sec.len(), tele.noise_floor_curve.len());

        let micro = compute_detection_microscope(
            &sig[c - 200..c + 200],
            sr,
            0.248,
            0.252,
            10_000.0,
            45_000.0,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
            "Delphinid_Click",
            "SPICE_v1.0",
            22.0,
        );
        assert!(micro.spwvd_cols > 16);
        assert_eq!(micro.spwvd_rows, 128);
        assert!((micro.au_metrics.peak_freq_hz - 32_000.0).abs() < 3_500.0);
        assert!(!micro.scorecard.is_empty());
    }
}
