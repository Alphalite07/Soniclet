//! Pure-Rust Golden Synthetic Physics Ground-Truth Generator & Accuracy Benchmark Suite.
//!
//! Provides calibrated synthetic bioacoustic scenes (sinusoids, crossing FM whistles,
//! multi-pulsed sperm whale clicks with drifting surface echoes, coastal reef snapping shrimp
//! with claw-closure precursor doublets + delphinid/beaked/NBHF clicks, long baleen calls,
//! and 2D/3D/TMA multi-hydrophone trajectories) plus 1-to-1 event-level IoU evaluation.
//!
//! Compiles cleanly for both Native Desktop and `wasm32-unknown-unknown` so the exact same
//! ground-truth scenes power offline benchmarks and the in-app 1-Click Synthetic Visual Proof mode.

use crate::bled::{run_bled, BledConfig};
use crate::localize::{
    delay_and_sum_beamform, localize_2d_tdoa, localize_3d_tdoa, solve_tma_bearings, TmaObservation,
};
use crate::pamguard::{
    estimate_tdoa_bearing, run_gpl_detector, run_right_whale_upsweep_detector,
    run_whistle_and_moan, GplConfig, WhistleMoanConfig,
};
use crate::sperm_ipi::estimate_sperm_whale_ipi;
use crate::spice::{run_spice_batch_detector, SpiceBatchConfig, SpiceThresholdMode};
use crate::types::DetectionEvent;
use crate::vad::{run_vad_segmenter, VadConfig};
use crate::veto::{detect_and_mask_impulses, VetoConfig};
use serde::{Deserialize, Serialize};
use soniclet_core::{CalibrationMode, SampleRepresentation};
use soniclet_dsp::{
    compute_hybrid_millidecades, compute_mel_spectrogram, compute_selection_metrics,
    compute_spectrogram, compute_welch_psd_with_mode, SpectrogramConfig, WelchAveraging,
    WindowKind,
};
use std::f64::consts::{PI, TAU};

/// Known analytical ground-truth acoustic event for accuracy benchmarking & visual diffing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundTruthEvent {
    pub start_sec: f64,
    pub end_sec: f64,
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    pub peak_freq_hz: f64,
    pub label: String,
    #[serde(default)]
    pub onset_sec: Option<f64>,
    #[serde(default)]
    pub contour: Vec<(f64, f64)>,
}

/// Metadata describing a calibrated synthetic bioacoustic verification scene.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticSceneMeta {
    pub id: String,
    pub title: String,
    pub description: String,
    pub snr_db: f64,
    pub sample_rate: f64,
    pub channels: usize,
    pub duration_sec: f64,
    pub recommended_detector: String,
    pub expected_physics_note: String,
}

/// Complete calibrated synthetic scene ready for DSP/detector evaluation or Workspace playback.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticProofScene {
    pub samples_channels: Vec<Vec<f64>>,
    pub sample_rate: f64,
    pub ground_truth: Vec<GroundTruthEvent>,
    pub metadata: SyntheticSceneMeta,
}

/// Event-level 1-to-1 temporal IoU evaluation metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventMatchReport {
    pub tp: usize,
    pub fp: usize,
    pub fn_count: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub mean_iou: f64,
    pub timing_rmse_ms: f64,
    pub freq_rmse_hz: f64,
}

/// Spectral, calibration, and filter physics benchmark measurements.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpectralPhysicsMetrics {
    pub parseval_err_db: f64,
    pub median_welch_dc_bias_db: f64,
    pub median_welch_nyq_bias_db: f64,
    pub median_welch_m1_bias_db: f64,
    pub median_welch_m3_bias_db: f64,
    pub mel_nfft_512_vs_2048_drift_db: f64,
    pub hms_435hz_seam_excess_db: f64,
    pub dc_offset_kurtosis_bias: f64,
}

/// Click detection & snapping-shrimp cavitation veto metrics across sample rates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClickAndVetoMetrics {
    pub spice_48khz: EventMatchReport,
    pub spice_96khz: EventMatchReport,
    pub spice_192khz: EventMatchReport,
    pub veto_shrimp_rejection_pct: f64,
    pub veto_precursor_detection_pct: f64,
    pub veto_delphinid_48khz_preserved_pct: f64,
    pub veto_nbhf_300khz_preserved_pct: f64,
}

/// Sperm whale cepstral IPI accuracy metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpermIpiBenchMetrics {
    pub adult_4_5ms_err_ms: Option<f64>,
    pub adult_with_drifting_echo_err_ms: Option<f64>,
    pub calf_1_8ms_err_ms: Option<f64>,
}

/// Whistle & Moan crossing-contour metrics at one SNR level.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhistleSnrRow {
    pub snr_db: f64,
    pub contours_found: usize,
    pub expected_contours: usize,
    pub match_report: EventMatchReport,
}

/// Long-call / self-masking & baleen detector metrics at one SNR level.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaleenSnrRow {
    pub snr_db: f64,
    pub bled_long_call: EventMatchReport,
    pub vad_long_call: EventMatchReport,
    pub gpl_long_call: EventMatchReport,
    pub right_whale_upcall: EventMatchReport,
}

/// Multi-hydrophone localization & failure-mode metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalizationBenchMetrics {
    pub dual_root_4hyd_err_m: f64,
    pub dual_root_4hyd_res_ms: f64,
    pub perturbed_5hyd_3d_rmse_m: f64,
    pub perturbed_5hyd_depth_rmse_m: f64,
    pub near_coplanar_depth_rmse_m: f64,
    pub tdoa_2d_err_m: f64,
    pub beamformer_hf_half_sample_atten_db: f64,
    pub stereo_bearing_in_ship_noise_err_deg: f64,
    pub tma_target_err_m: f64,
}

/// Complete structured benchmark report used for BEFORE vs AFTER verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicsBenchmarkReport {
    pub spectral: SpectralPhysicsMetrics,
    pub clicks_and_veto: ClickAndVetoMetrics,
    pub sperm_ipi: SpermIpiBenchMetrics,
    pub whistles_by_snr: Vec<WhistleSnrRow>,
    pub baleen_by_snr: Vec<BaleenSnrRow>,
    pub localization: LocalizationBenchMetrics,
}

/// Deterministic SplitMix64 + Box-Muller Gaussian / pink-noise generator.
struct DetRng {
    state: u64,
    pink_b: [f64; 7],
}

impl DetRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            pink_b: [0.0; 7],
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal N(0, 1) via Box-Muller transform.
    #[inline]
    fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_unit().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.next_unit();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }

    /// Paul Kellet's approximate 1/f pink noise filter driven by unit Gaussian input.
    fn next_pink(&mut self) -> f64 {
        let white = self.next_gaussian();
        self.pink_b[0] = 0.99886 * self.pink_b[0] + white * 0.0555179;
        self.pink_b[1] = 0.99332 * self.pink_b[1] + white * 0.0750759;
        self.pink_b[2] = 0.96900 * self.pink_b[2] + white * 0.1538520;
        self.pink_b[3] = 0.86650 * self.pink_b[3] + white * 0.3104856;
        self.pink_b[4] = 0.55000 * self.pink_b[4] + white * 0.5329522;
        self.pink_b[5] = -0.7616 * self.pink_b[5] - white * 0.0168980;
        let out = self.pink_b[0]
            + self.pink_b[1]
            + self.pink_b[2]
            + self.pink_b[3]
            + self.pink_b[4]
            + self.pink_b[5]
            + self.pink_b[6]
            + white * 0.5362;
        self.pink_b[6] = white * 0.115926;
        out * 0.28
    }
}

/// 1-to-1 greedy highest-IoU temporal event matcher (with center-proximity fallback for ultra-short clicks).
pub fn match_events_iou(
    gt: &[GroundTruthEvent],
    pred: &[DetectionEvent],
    iou_thresh: f64,
    click_tol_sec: Option<f64>,
) -> EventMatchReport {
    let ng = gt.len();
    let np = pred.len();
    if ng == 0 && np == 0 {
        return EventMatchReport {
            tp: 0,
            fp: 0,
            fn_count: 0,
            precision: 1.0,
            recall: 1.0,
            f1: 1.0,
            mean_iou: 1.0,
            timing_rmse_ms: 0.0,
            freq_rmse_hz: 0.0,
        };
    }

    let mut pairs: Vec<(f64, usize, usize, f64, f64)> = Vec::new();
    for (gi, g) in gt.iter().enumerate() {
        let g_mid = g.onset_sec.unwrap_or(0.5 * (g.start_sec + g.end_sec));
        for (pi, p) in pred.iter().enumerate() {
            let inter = (g.end_sec.min(p.end_sec) - g.start_sec.max(p.start_sec)).max(0.0);
            let union = (g.end_sec.max(p.end_sec) - g.start_sec.min(p.start_sec)).max(1e-9);
            let iou = inter / union;
            let p_mid = 0.5 * (p.start_sec + p.end_sec);
            let dt_sec = (p_mid - g_mid).abs();

            let matched = if let Some(tol) = click_tol_sec {
                dt_sec <= tol || iou >= iou_thresh
            } else {
                iou >= iou_thresh
            };
            if matched {
                let score = if click_tol_sec.is_some() {
                    1.0 / (1.0 + dt_sec * 1000.0) + iou
                } else {
                    iou
                };
                let f_err = p
                    .peak_freq_hz
                    .map(|pf| (pf - g.peak_freq_hz).abs())
                    .unwrap_or(0.0);
                pairs.push((score, gi, pi, iou, f_err));
            }
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut used_g = vec![false; ng];
    let mut used_p = vec![false; np];
    let mut tp = 0usize;
    let mut iou_sum = 0.0_f64;
    let mut dt_sq_sum = 0.0_f64;
    let mut df_sq_sum = 0.0_f64;

    for &(_, gi, pi, iou, f_err) in &pairs {
        if used_g[gi] || used_p[pi] {
            continue;
        }
        used_g[gi] = true;
        used_p[pi] = true;
        tp += 1;
        iou_sum += iou;
        let g = &gt[gi];
        let p = &pred[pi];
        let dt_ms = if click_tol_sec.is_some() {
            let g_t = g.onset_sec.unwrap_or(0.5 * (g.start_sec + g.end_sec));
            let p_t = 0.5 * (p.start_sec + p.end_sec);
            (p_t - g_t) * 1000.0
        } else {
            (p.start_sec - g.start_sec) * 1000.0
        };
        dt_sq_sum += dt_ms * dt_ms;
        df_sq_sum += f_err * f_err;
    }

    let fp = np.saturating_sub(tp);
    let fn_count = ng.saturating_sub(tp);
    let precision = if tp + fp > 0 {
        tp as f64 / (tp + fp) as f64
    } else {
        0.0
    };
    let recall = if tp + fn_count > 0 {
        tp as f64 / (tp + fn_count) as f64
    } else {
        0.0
    };
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };
    let mean_iou = if tp > 0 { iou_sum / tp as f64 } else { 0.0 };
    let timing_rmse_ms = if tp > 0 {
        (dt_sq_sum / tp as f64).sqrt()
    } else {
        f64::NAN
    };
    let freq_rmse_hz = if tp > 0 {
        (df_sq_sum / tp as f64).sqrt()
    } else {
        f64::NAN
    };

    EventMatchReport {
        tp,
        fp,
        fn_count,
        precision,
        recall,
        f1,
        mean_iou,
        timing_rmse_ms,
        freq_rmse_hz,
    }
}

/// Scene 1: Calibrated multi-tone + broadband noise + DC-offset spectral/filter metrology scene.
pub fn scene_calibrated_spectral_and_filter() -> SyntheticProofScene {
    let sr = 16_000.0;
    let dur = 4.0;
    let n = (sr * dur) as usize;
    let mut rng = DetRng::new(0x1840_5001);
    let mut sig = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / sr;
        let tone = 0.5 * (TAU * 1_000.0 * t).sin() + 0.25 * (TAU * 3_500.0 * t).sin();
        let noise = 0.01 * rng.next_gaussian();
        sig.push(tone + noise);
    }
    let gt = vec![
        GroundTruthEvent {
            start_sec: 0.0,
            end_sec: dur,
            low_freq_hz: 950.0,
            high_freq_hz: 1_050.0,
            peak_freq_hz: 1_000.0,
            label: "CalTone_1kHz".into(),
            onset_sec: Some(0.0),
            contour: vec![(0.0, 1_000.0), (dur, 1_000.0)],
        },
        GroundTruthEvent {
            start_sec: 0.0,
            end_sec: dur,
            low_freq_hz: 3_450.0,
            high_freq_hz: 3_550.0,
            peak_freq_hz: 3_500.0,
            label: "CalTone_3.5kHz".into(),
            onset_sec: Some(0.0),
            contour: vec![(0.0, 3_500.0), (dur, 3_500.0)],
        },
    ];
    SyntheticProofScene {
        samples_channels: vec![sig],
        sample_rate: sr,
        ground_truth: gt,
        metadata: SyntheticSceneMeta {
            id: "calibrated_spectral".into(),
            title: "ISO 18405 Spectral & Filter Calibration".into(),
            description: "Calibrated 1 kHz + 3.5 kHz sinusoids in Gaussian noise for Parseval, Median-Welch, Mel, and HMS verification.".into(),
            snr_db: 34.0,
            sample_rate: sr,
            channels: 1,
            duration_sec: dur,
            recommended_detector: "bled".into(),
            expected_physics_note: "Parseval error < 1e-4 dB; zero DC/Nyquist Median-Welch bias; NFFT-invariant Mel; zero 435 Hz HMS overlap.".into(),
        },
    }
}

/// Scene 2: Overlapping crossing dolphin FM whistles (X-crossing upsweep + downsweep + 2nd harmonic).
pub fn scene_dolphin_whistles_overlapping(snr_db: f64) -> SyntheticProofScene {
    let sr = 48_000.0;
    let dur = 3.0;
    let n = (sr * dur) as usize;
    let mut rng = DetRng::new(0xD01F_1002);
    let sig_amp = 0.25_f64;
    let sig_rms = sig_amp / std::f64::consts::SQRT_2;
    let noise_rms = sig_rms / 10.0_f64.powf(snr_db / 20.0);

    let mut sig = vec![0.0_f64; n];
    for s in &mut sig {
        *s = noise_rms * rng.next_gaussian();
    }

    // Whistle A (upsweep 4.0 -> 11.0 kHz over 0.40..1.40 s) + 2nd harmonic (0.30x)
    let mut contour_a = Vec::new();
    let mut contour_b = Vec::new();
    for step in 0..=40 {
        let u = step as f64 / 40.0;
        contour_a.push((0.40 + u, 4_000.0 + 7_000.0 * u));
        contour_b.push((0.50 + u, 11_000.0 - 7_000.0 * u));
    }

    let mut phase_a = 0.0_f64;
    let mut phase_b = 0.0_f64;
    for (i, slot) in sig.iter_mut().enumerate() {
        let t = i as f64 / sr;
        if (0.40..=1.40).contains(&t) {
            let u = t - 0.40;
            let f_a = 4_000.0 + 7_000.0 * u;
            phase_a += TAU * f_a / sr;
            let env = (PI * u).sin().powf(0.35).clamp(0.0, 1.0);
            *slot += sig_amp * env * (phase_a.sin() + 0.30 * (2.0 * phase_a).sin());
        }
        if (0.50..=1.50).contains(&t) {
            let u = t - 0.50;
            let f_b = 11_000.0 - 7_000.0 * u;
            phase_b += TAU * f_b / sr;
            let env = (PI * u).sin().powf(0.35).clamp(0.0, 1.0);
            *slot += sig_amp * env * phase_b.sin();
        }
    }

    let gt = vec![
        GroundTruthEvent {
            start_sec: 0.40,
            end_sec: 1.40,
            low_freq_hz: 4_000.0,
            high_freq_hz: 11_000.0,
            peak_freq_hz: 7_500.0,
            label: "Whistle_Upsweep_A".into(),
            onset_sec: Some(0.40),
            contour: contour_a,
        },
        GroundTruthEvent {
            start_sec: 0.50,
            end_sec: 1.50,
            low_freq_hz: 4_000.0,
            high_freq_hz: 11_000.0,
            peak_freq_hz: 7_500.0,
            label: "Whistle_Downsweep_B".into(),
            onset_sec: Some(0.50),
            contour: contour_b,
        },
    ];

    SyntheticProofScene {
        samples_channels: vec![sig],
        sample_rate: sr,
        ground_truth: gt,
        metadata: SyntheticSceneMeta {
            id: "dolphin_whistles_harmonics".into(),
            title: "Dolphin Whistles + Overlapping X-Crossing & Harmonics".into(),
            description: "Two 1.0 s crossing odontocete FM whistles (4->11 kHz & 11->4 kHz) plus 2nd harmonic at selectable SNR.".into(),
            snr_db,
            sample_rate: sr,
            channels: 1,
            duration_sec: dur,
            recommended_detector: "whistle".into(),
            expected_physics_note: "De-crosses both intersecting whistles cleanly without collapsing into one merged ridge.".into(),
        },
    }
}

/// Scene 3: Sperm whale click train with known 4.50 ms biological IPI + drifting surface-reflection echoes.
pub fn scene_sperm_whale_ipi_and_echoes(snr_db: f64) -> SyntheticProofScene {
    let sr = 96_000.0;
    let dur = 4.0;
    let n = (sr * dur) as usize;
    let mut rng = DetRng::new(0x5B3A_1003);
    let peak_amp = 0.55_f64;
    let noise_rms = (peak_amp * 0.25) / 10.0_f64.powf(snr_db / 20.0);
    let mut sig: Vec<f64> = (0..n).map(|_| noise_rms * rng.next_gaussian()).collect();

    let ipi_sec = 0.0045; // 4.50 ms -> L = 1.258*4.5 + 5.736 = 11.397 m
    let mut gt = Vec::new();
    for k in 0..7usize {
        let t0 = 0.35 + k as f64 * 0.50; // 500 ms ICI regular clicks
                                         // Drifting surface echo lag: 6.0 ms -> 7.8 ms across the 7 clicks (non-constant!)
        let surf_lag = 0.0060 + k as f64 * 0.0003;
        for (p_idx, &amp_scale) in [1.0, 0.65, 0.35].iter().enumerate() {
            let t_p = t0 + p_idx as f64 * ipi_sec;
            let c = (t_p * sr).round() as isize;
            for d in 0..80isize {
                let idx = c + d;
                if idx >= 0 && (idx as usize) < n {
                    let dt = d as f64 / sr;
                    let pulse =
                        peak_amp * amp_scale * (-dt / 0.00022).exp() * (TAU * 7_500.0 * dt).sin();
                    sig[idx as usize] += pulse;
                }
            }
        }
        // Phase-inverted surface reflection at drifting lag `surf_lag`
        let c_echo = ((t0 + surf_lag) * sr).round() as isize;
        for d in 0..80isize {
            let idx = c_echo + d;
            if idx >= 0 && (idx as usize) < n {
                let dt = d as f64 / sr;
                let echo = -0.55 * peak_amp * (-dt / 0.00022).exp() * (TAU * 7_500.0 * dt).sin();
                sig[idx as usize] += echo;
            }
        }
        gt.push(GroundTruthEvent {
            start_sec: t0 - 0.001,
            end_sec: t0 + 0.015,
            low_freq_hz: 2_000.0,
            high_freq_hz: 15_000.0,
            peak_freq_hz: 7_500.0,
            label: "SpermWhale_Click_4.5msIPI".into(),
            onset_sec: Some(t0),
            contour: Vec::new(),
        });
    }

    SyntheticProofScene {
        samples_channels: vec![sig],
        sample_rate: sr,
        ground_truth: gt,
        metadata: SyntheticSceneMeta {
            id: "sperm_whale_ipi_echoes".into(),
            title: "Sperm Whale Click Train + 4.50 ms IPI & Drifting Surface Echoes".into(),
            description: "7 regular 500 ms-ICI sperm whale clicks with constant 4.50 ms biological IPI and drifting 6.0-7.8 ms inverted surface echoes.".into(),
            snr_db,
            sample_rate: sr,
            channels: 1,
            duration_sec: dur,
            recommended_detector: "sperm_ipi".into(),
            expected_physics_note: "Recovers 4.50 ms biological IPI (L=11.40 m) while rejecting the drifting 6-7.8 ms surface reflection.".into(),
        },
    }
}

/// Scene 4: Coastal reef snapping shrimp (with 250 us precursor doublets) + dolphin echolocation clicks.
pub fn scene_coastal_reef_shrimp_and_dolphin(snr_db: f64, sr: f64) -> SyntheticProofScene {
    let dur = 2.0;
    let n = (sr * dur) as usize;
    let mut rng = DetRng::new(0x5A1B_1004);
    let click_amp = 0.50_f64;
    let noise_rms = (click_amp * 0.15) / 10.0_f64.powf(snr_db / 20.0);
    let mut sig: Vec<f64> = (0..n).map(|_| noise_rms * rng.next_gaussian()).collect();

    // 1. Inject 18 broadband snapping-shrimp snaps (2-45 kHz) with 250 us claw-closure precursor
    let pre_shift = (250e-6 * sr).round() as isize;
    for k in 0..18usize {
        let t_s = 0.08 + k as f64 * 0.103;
        let c = (t_s * sr).round() as isize;
        let c_pre = c - pre_shift;
        let half_p = (60e-6 * sr).round() as isize;
        for d in -half_p..=half_p {
            let idx = c_pre + d;
            if idx >= 0 && (idx as usize) < n {
                let dt = d as f64 / sr;
                let env = (-0.5 * (dt / 22e-6).powi(2)).exp();
                sig[idx as usize] += 0.22 * click_amp * env * (TAU * 5_500.0 * dt).cos();
            }
        }
        let half_m = (90e-6 * sr).round() as isize;
        for d in -half_m..=half_m {
            let idx = c + d;
            if idx >= 0 && (idx as usize) < n {
                let dt = d as f64 / sr;
                let env = (-0.5 * (dt / 28e-6).powi(2)).exp();
                let mut val =
                    0.85 * (TAU * 4_800.0 * dt).cos() + 0.55 * (TAU * 12_000.0 * dt).cos();
                if sr >= 96_000.0 {
                    val += 0.45 * (TAU * 32_000.0 * dt).cos();
                }
                sig[idx as usize] += click_amp * env * val;
            }
        }
    }

    // 2. Inject 10 real delphinid echolocation clicks (~120 us duration, centered at 18 kHz @48k or 36 kHz @96k+)
    let fc = if sr <= 50_000.0 { 18_000.0 } else { 36_000.0 };
    let mut gt = Vec::new();
    for k in 0..10usize {
        let t_c = 0.14 + k as f64 * 0.175;
        let c = (t_c * sr).round() as isize;
        let half = (250e-6 * sr).round() as isize;
        for d in -half..=half {
            let idx = c + d;
            if idx >= 0 && (idx as usize) < n {
                let dt = d as f64 / sr;
                let env = (-0.5 * (dt / 42e-6).powi(2)).exp(); // ~120 us FWHM
                sig[idx as usize] += click_amp * env * (TAU * fc * dt).cos();
            }
        }
        gt.push(GroundTruthEvent {
            start_sec: t_c - 0.0005,
            end_sec: t_c + 0.0005,
            low_freq_hz: (fc * 0.55).max(5_000.0),
            high_freq_hz: (fc * 1.45).min(sr * 0.48),
            peak_freq_hz: fc,
            label: "Delphinid_Click".into(),
            onset_sec: Some(t_c),
            contour: Vec::new(),
        });
    }

    SyntheticProofScene {
        samples_channels: vec![sig],
        sample_rate: sr,
        ground_truth: gt,
        metadata: SyntheticSceneMeta {
            id: "coastal_reef_shrimp_dolphin".into(),
            title: "Coastal Reef Snapping Shrimp + Delphinid Click Train".into(),
            description: "18 broadband snapping-shrimp cavitation snaps (250 us precursor doublets) interleaved with 10 crisp 120 us dolphin clicks.".into(),
            snr_db,
            sample_rate: sr,
            channels: 1,
            duration_sec: dur,
            recommended_detector: "spice".into(),
            expected_physics_note: "Veto blanks shrimp cavitation while preserving dolphin clicks across 48/96/192 kHz with exact microsecond duration limits.".into(),
        },
    }
}

/// Scene 5: Low-SNR Baleen long 8 s call (testing self-masking) + Right Whale upcall in pink shipping noise.
pub fn scene_baleen_sweep_and_long_call(snr_db: f64) -> SyntheticProofScene {
    let sr = 2_000.0;
    let dur = 16.0;
    let n = (sr * dur) as usize;
    let mut rng = DetRng::new(0xBA1E_1005);
    let call_amp = 0.25_f64;
    let call_rms = call_amp / std::f64::consts::SQRT_2;
    let noise_rms = call_rms / 10.0_f64.powf(snr_db / 20.0);

    let mut sig: Vec<f64> = (0..n).map(|_| noise_rms * rng.next_pink()).collect();

    // 1. Long 8.0 s Baleen whale downsweep call (48 -> 43 Hz) from t = 2.0..10.0 s
    //    (occupies 80% of BLED's default 10 s background window -> classic self-masking trap!)
    let mut phase_b = 0.0_f64;
    for (i, slot) in sig.iter_mut().enumerate() {
        let t = i as f64 / sr;
        if (2.0..=10.0).contains(&t) {
            let u = (t - 2.0) / 8.0;
            let f = 48.0 - 5.0 * u;
            phase_b += TAU * f / sr;
            let env = (PI * u).sin().powf(0.25).clamp(0.0, 1.0);
            *slot += call_amp * env * phase_b.sin();
        }
    }

    // 2. North Atlantic Right Whale 1.0 s arched upcall (75 -> 200 Hz) at t = 12.2..13.2 s
    for (i, slot) in sig.iter_mut().enumerate() {
        let t = i as f64 / sr;
        if (12.2..=13.2).contains(&t) {
            let u = t - 12.2;
            let phase = TAU * (75.0 * u + (125.0 / 2.3) * u.powf(2.3));
            let env = (PI * u).sin().max(0.0);
            *slot += call_amp * 1.1 * env * phase.sin();
        }
    }

    let gt = vec![
        GroundTruthEvent {
            start_sec: 2.0,
            end_sec: 10.0,
            low_freq_hz: 38.0,
            high_freq_hz: 56.0,
            peak_freq_hz: 45.5,
            label: "Baleen_LongCall_8s".into(),
            onset_sec: Some(2.0),
            contour: vec![(2.0, 48.0), (10.0, 43.0)],
        },
        GroundTruthEvent {
            start_sec: 12.2,
            end_sec: 13.2,
            low_freq_hz: 70.0,
            high_freq_hz: 210.0,
            peak_freq_hz: 135.0,
            label: "RightWhale_Upcall".into(),
            onset_sec: Some(12.2),
            contour: vec![(12.2, 75.0), (12.7, 125.0), (13.2, 200.0)],
        },
    ];

    SyntheticProofScene {
        samples_channels: vec![sig],
        sample_rate: sr,
        ground_truth: gt,
        metadata: SyntheticSceneMeta {
            id: "baleen_sweep_shipping".into(),
            title: "Low-SNR Baleen 8 s Call & Right Whale Upcall in Pink Shipping Noise".into(),
            description: "8.0 s baleen whale call (48->43 Hz) testing background self-masking plus 1.0 s Right Whale arched upcall (75->200 Hz).".into(),
            snr_db,
            sample_rate: sr,
            channels: 1,
            duration_sec: dur,
            recommended_detector: "bled".into(),
            expected_physics_note: "Split-window OS-CFAR prevents self-masking of the 8 s call; GPL & Right Whale Edge recover both low-SNR calls.".into(),
        },
    }
}

/// Scene 6: Multi-hydrophone 2-channel stereo array recording of a moving whale at 60 deg bearing.
pub fn scene_multi_hydrophone_moving_whale(snr_db: f64) -> SyntheticProofScene {
    let sr = 48_000.0;
    let dur = 2.0;
    let n = (sr * dur) as usize;
    let c = 1500.0_f64;
    let spacing_m = 1.5_f64;
    let true_bearing_deg = 60.0_f64;
    let tdoa_sec = -(spacing_m * true_bearing_deg.to_radians().cos()) / c; // -0.5 ms (ch1 leads ch0)
    let mut rng = DetRng::new(0xA44A_1006);
    let sig_amp = 0.45_f64;
    let noise_rms = (sig_amp * 0.25) / 10.0_f64.powf(snr_db / 20.0);

    let mut ch0 = vec![0.0_f64; n];
    let mut ch1 = vec![0.0_f64; n];
    for i in 0..n {
        let t = i as f64 / sr;
        // Add low-frequency shipping rumble (30-120 Hz) to test GCC-PHAT vs raw xcorr robustness
        let ship = 0.35 * (TAU * 55.0 * t).sin() + 0.25 * (TAU * 95.0 * t + 0.7).sin();
        ch0[i] = noise_rms * rng.next_gaussian() + ship;
        ch1[i] = noise_rms * rng.next_gaussian() + ship;
    }

    let mut gt = Vec::new();
    for k in 0..5usize {
        let t_c = 0.25 + k as f64 * 0.35;
        for (ch, shift) in [(&mut ch0, 0.0_f64), (&mut ch1, tdoa_sec)] {
            let center = t_c + shift;
            let i0 = ((center - 0.015) * sr).floor().max(0.0) as usize;
            let i1 = ((center + 0.015) * sr).ceil().min((n - 1) as f64) as usize;
            for (idx, slot) in ch.iter_mut().enumerate().take(i1 + 1).skip(i0) {
                let dt = idx as f64 / sr - center;
                let env = (-0.5 * (dt / 0.0025).powi(2)).exp();
                *slot += sig_amp * env * (TAU * (4_000.0 * dt + 350_000.0 * dt * dt)).cos();
            }
        }
        gt.push(GroundTruthEvent {
            start_sec: t_c - 0.01,
            end_sec: t_c + 0.01,
            low_freq_hz: 2_000.0,
            high_freq_hz: 8_000.0,
            peak_freq_hz: 4_000.0,
            label: "Whale_Pulse_60deg".into(),
            onset_sec: Some(t_c),
            contour: Vec::new(),
        });
    }

    SyntheticProofScene {
        samples_channels: vec![ch0, ch1],
        sample_rate: sr,
        ground_truth: gt,
        metadata: SyntheticSceneMeta {
            id: "multi_hydrophone_moving_whale".into(),
            title: "Multi-Hydrophone Array (60 deg Bearing in Shipping Rumble)".into(),
            description: "2-channel 1.5 m hydrophone pair recording 5 broadband pulses at exact 60.0 deg bearing with strong 55/95 Hz vessel interference.".into(),
            snr_db,
            sample_rate: sr,
            channels: 2,
            duration_sec: dur,
            recommended_detector: "bearing".into(),
            expected_physics_note: "Band-limited GCC-PHAT recovers 60.0 deg bearing cleanly despite strong coherent low-frequency ship rumble.".into(),
        },
    }
}

/// Dispatch any of the 5 named synthetic proof scenes by ID and SNR (dB).
pub fn generate_synthetic_scene_by_id(scene_id: &str, snr_db: f64) -> SyntheticProofScene {
    let snr = if snr_db.is_finite() {
        snr_db.clamp(-12.0, 40.0)
    } else {
        12.0
    };
    match scene_id.trim().to_ascii_lowercase().as_str() {
        "dolphin_whistles_harmonics" | "whistles" => scene_dolphin_whistles_overlapping(snr),
        "sperm_whale_ipi_echoes" | "sperm_ipi" => scene_sperm_whale_ipi_and_echoes(snr),
        "coastal_reef_shrimp_dolphin" | "shrimp_reef" => {
            scene_coastal_reef_shrimp_and_dolphin(snr, 96_000.0)
        }
        "baleen_sweep_shipping" | "baleen" => scene_baleen_sweep_and_long_call(snr),
        "multi_hydrophone_moving_whale" | "array_3d" => scene_multi_hydrophone_moving_whale(snr),
        _ => scene_calibrated_spectral_and_filter(),
    }
}

/// Execute the full pure-Rust Golden Physics Accuracy Benchmark Suite across all 6 pillars.
pub fn run_full_physics_benchmark() -> PhysicsBenchmarkReport {
    let spectral = bench_spectral_physics();
    let clicks_and_veto = bench_clicks_and_veto();
    let sperm_ipi = bench_sperm_ipi();
    let whistles_by_snr = bench_whistles_snr_sweep();
    let baleen_by_snr = bench_baleen_snr_sweep();
    let localization = bench_localization_physics();

    PhysicsBenchmarkReport {
        spectral,
        clicks_and_veto,
        sperm_ipi,
        whistles_by_snr,
        baleen_by_snr,
        localization,
    }
}

fn bench_spectral_physics() -> SpectralPhysicsMetrics {
    let fs = 16_000.0;
    let cal = CalibrationMode::Uncalibrated;
    let repr = SampleRepresentation::NormalizedFullScale;

    // 1. Parseval PSD error on pure 1 kHz sine
    let sine: Vec<f64> = (0..32_768)
        .map(|i| 0.5 * (TAU * 1_000.0 * i as f64 / fs).sin())
        .collect();
    let cfg = SpectrogramConfig {
        nfft: 1024,
        overlap_pct: 50.0,
        window: WindowKind::TritonHanning,
        detrend_mean: true,
        window_len: None,
    };
    let w_mean = compute_welch_psd_with_mode(&sine, fs, &cfg, &cal, repr, WelchAveraging::Mean)
        .expect("welch mean");
    let df = fs / 1024.0;
    let p_int: f64 = w_mean.psd_linear.iter().sum::<f64>() * df;
    let parseval_err_db = (10.0 * (p_int / (0.5 * 0.25)).log10()).abs();

    // 2. Median-Welch bias at DC (k=0), Nyquist (k=N/2), and finite M=1, M=3 on Gaussian noise
    let mut rng = DetRng::new(0x5B3C_0001);
    let n_seg = 400usize;
    let nfft = 256usize;
    let noise: Vec<f64> = (0..n_seg * nfft).map(|_| rng.next_gaussian()).collect();
    let cfg_no_ov = SpectrogramConfig {
        nfft,
        overlap_pct: 0.0,
        window: WindowKind::Rectangular,
        detrend_mean: false,
        window_len: None,
    };
    let wm_400 =
        compute_welch_psd_with_mode(&noise, fs, &cfg_no_ov, &cal, repr, WelchAveraging::Mean)
            .unwrap();
    let wmed_400 = compute_welch_psd_with_mode(
        &noise,
        fs,
        &cfg_no_ov,
        &cal,
        repr,
        WelchAveraging::RobustMedian,
    )
    .unwrap();
    let median_welch_dc_bias_db = wmed_400.psd_db[0] - wm_400.psd_db[0];
    let median_welch_nyq_bias_db = wmed_400.psd_db[nfft / 2] - wm_400.psd_db[nfft / 2];

    // Finite-M=1 & M=3 bias averaged across 100 independent trials over interior bins
    let mut m1_err_sum = 0.0_f64;
    let mut m3_err_sum = 0.0_f64;
    let trials = 60usize;
    for tr in 0..trials {
        let base1 = tr * nfft;
        let wm1 = compute_welch_psd_with_mode(
            &noise[base1..base1 + nfft],
            fs,
            &cfg_no_ov,
            &cal,
            repr,
            WelchAveraging::Mean,
        )
        .unwrap();
        let wmed1 = compute_welch_psd_with_mode(
            &noise[base1..base1 + nfft],
            fs,
            &cfg_no_ov,
            &cal,
            repr,
            WelchAveraging::RobustMedian,
        )
        .unwrap();
        let mut d1 = 0.0;
        for k in 1..(nfft / 2) {
            d1 += wmed1.psd_db[k] - wm1.psd_db[k];
        }
        m1_err_sum += d1 / (nfft / 2 - 1) as f64;

        let base3 = tr * 3 * nfft;
        let wm3 = compute_welch_psd_with_mode(
            &noise[base3..base3 + 3 * nfft],
            fs,
            &cfg_no_ov,
            &cal,
            repr,
            WelchAveraging::Mean,
        )
        .unwrap();
        let wmed3 = compute_welch_psd_with_mode(
            &noise[base3..base3 + 3 * nfft],
            fs,
            &cfg_no_ov,
            &cal,
            repr,
            WelchAveraging::RobustMedian,
        )
        .unwrap();
        let mean_lin_3 = wm3.psd_linear[1..nfft / 2].iter().sum::<f64>();
        let med_lin_3 = wmed3.psd_linear[1..nfft / 2].iter().sum::<f64>();
        m3_err_sum += 10.0 * (med_lin_3 / mean_lin_3.max(1e-30)).log10();
    }
    let median_welch_m1_bias_db = m1_err_sum / trials as f64;
    let median_welch_m3_bias_db = m3_err_sum / trials as f64;

    // 3. Slaney Mel filterbank NFFT-invariance drift (nfft=512 vs nfft=2048 on stationary white noise)
    let spec512 = compute_spectrogram(
        &noise[..16_384],
        fs,
        &SpectrogramConfig {
            nfft: 512,
            overlap_pct: 50.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        },
        &cal,
        repr,
    )
    .unwrap();
    let spec2048 = compute_spectrogram(
        &noise[..16_384],
        fs,
        &SpectrogramConfig {
            nfft: 2048,
            overlap_pct: 50.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        },
        &cal,
        repr,
    )
    .unwrap();
    let mel512 = compute_mel_spectrogram(&spec512, 32, 100.0, 7500.0);
    let mel2048 = compute_mel_spectrogram(&spec2048, 32, 100.0, 7500.0);
    let mean_m512 = mel512.iter().map(|&v| v as f64).sum::<f64>() / mel512.len().max(1) as f64;
    let mean_m2048 = mel2048.iter().map(|&v| v as f64).sum::<f64>() / mel2048.len().max(1) as f64;
    let mel_nfft_512_vs_2048_drift_db = mean_m2048 - mean_m512;

    // 4. HMS 435 Hz seam double-count check on flat 0 dB/Hz PSD (1 Hz grid from 0..2000 Hz)
    let freqs: Vec<f64> = (0..=2000).map(|f| f as f64).collect();
    let flat_psd = vec![0.0_f64; freqs.len()]; // 1.0 linear power/Hz everywhere -> exact integral over [0.5, f_hi] = f_hi - 0.5
    let hms = compute_hybrid_millidecades(&freqs, &flat_psd);
    let seam_bins: Vec<&soniclet_dsp::HybridMillidecadeBin> = hms
        .iter()
        .filter(|b| b.low_hz < 437.0 && b.high_hz > 434.0)
        .collect();
    let seam_sum_power: f64 = seam_bins
        .iter()
        .map(|b| 10.0_f64.powf(b.level_db / 10.0))
        .sum();
    let seam_lo = seam_bins
        .iter()
        .map(|b| b.low_hz)
        .fold(f64::INFINITY, f64::min);
    let seam_hi = seam_bins.iter().map(|b| b.high_hz).fold(0.0_f64, f64::max);
    let expected_seam_power = (seam_hi - seam_lo).max(1e-9);
    let hms_435hz_seam_excess_db = 10.0 * (seam_sum_power / expected_seam_power).log10();

    // 5. Excess kurtosis start-up transient bias on DC-offset clean Gaussian noise (short 0.25 s window @ 48 kHz)
    let fs_k = 48_000.0;
    let dc_noise: Vec<f64> = (0..12_000)
        .map(|_| 2_000.0 + 10.0 * rng.next_gaussian())
        .collect();
    let sel_m = compute_selection_metrics(
        &dc_noise,
        fs_k,
        &SpectrogramConfig {
            nfft: 1024,
            overlap_pct: 50.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        },
        &cal,
        SampleRepresentation::RawAdcCounts {
            bits_per_sample: 16,
        },
    )
    .unwrap();
    let dc_offset_kurtosis_bias = sel_m.excess_kurtosis_2_20khz;

    SpectralPhysicsMetrics {
        parseval_err_db,
        median_welch_dc_bias_db,
        median_welch_nyq_bias_db,
        median_welch_m1_bias_db,
        median_welch_m3_bias_db,
        mel_nfft_512_vs_2048_drift_db,
        hms_435hz_seam_excess_db,
        dc_offset_kurtosis_bias,
    }
}

fn bench_clicks_and_veto() -> ClickAndVetoMetrics {
    let run_spice_at_sr = |sr: f64| -> EventMatchReport {
        // Pure clean delphinid clicks (120 us duration) in moderate noise at target sample rate
        let dur = 1.5;
        let n = (sr * dur) as usize;
        let mut rng = DetRng::new(0xC11C_0001 ^ sr as u64);
        let mut sig: Vec<f64> = (0..n).map(|_| 0.004 * rng.next_gaussian()).collect();
        let fc = if sr <= 50_000.0 {
            16_000.0
        } else if sr <= 100_000.0 {
            32_000.0
        } else {
            42_000.0
        };
        let mut gt = Vec::new();
        for k in 0..10usize {
            let t_c = 0.12 + k as f64 * 0.12;
            let c = (t_c * sr).round() as isize;
            let half = (200e-6 * sr).round() as isize;
            for d in -half..=half {
                let idx = c + d;
                if idx >= 0 && (idx as usize) < n {
                    let dt = d as f64 / sr;
                    // ~110 us FWHM dolphin echolocation click
                    let env = (-0.5 * (dt / 42e-6).powi(2)).exp();
                    sig[idx as usize] += 0.45 * env * (TAU * fc * dt).cos();
                }
            }
            gt.push(GroundTruthEvent {
                start_sec: t_c - 0.0004,
                end_sec: t_c + 0.0004,
                low_freq_hz: 5_000.0,
                high_freq_hz: (sr * 0.48).min(95_000.0),
                peak_freq_hz: fc,
                label: "Delphinid_Click".into(),
                onset_sec: Some(t_c),
                contour: Vec::new(),
            });
        }
        let cfg = SpiceBatchConfig {
            threshold_mode: SpiceThresholdMode::SnrDb,
            snr_threshold_db: 12.0,
            bp_low_hz: 5_000.0,
            bp_high_hz: (sr * 0.48).min(95_000.0),
            ..SpiceBatchConfig::default()
        };
        let out = run_spice_batch_detector(
            &sig,
            sr,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
            &cfg,
        )
        .expect("spice");
        let events: Vec<DetectionEvent> = out.clicks.into_iter().map(|c| c.event).collect();
        match_events_iou(&gt, &events, 0.05, Some(0.003))
    };

    let spice_48khz = run_spice_at_sr(48_000.0);
    let spice_96khz = run_spice_at_sr(96_000.0);
    let spice_192khz = run_spice_at_sr(192_000.0);

    // Snapping-shrimp veto vs delphinid (48 kHz) & NBHF (300 kHz) preservation
    let scene_48 = scene_coastal_reef_shrimp_and_dolphin(16.0, 48_000.0);
    let veto_48 = detect_and_mask_impulses(
        &scene_48.samples_channels[0],
        48_000.0,
        &VetoConfig::default(),
    );
    let mut delph_preserved = 0usize;
    for g in &scene_48.ground_truth {
        let c = (g.onset_sec.unwrap() * 48_000.0).round() as usize;
        let s0 = c.saturating_sub(24);
        let s1 = (c + 24).min(scene_48.samples_channels[0].len());
        let orig_pk = scene_48.samples_channels[0][s0..s1]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let clean_pk = veto_48.cleaned_samples[s0..s1]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        if clean_pk >= 0.85 * orig_pk {
            delph_preserved += 1;
        }
    }
    let veto_delphinid_48khz_preserved_pct =
        100.0 * delph_preserved as f64 / scene_48.ground_truth.len().max(1) as f64;

    // 300 kHz reef shrimp + precursor + 130 kHz NBHF porpoise test
    let fs_300 = 300_000.0_f64;
    let n_300 = 300_000usize;
    let mut rng = DetRng::new(0x3000_BEEF);
    let mut sig_300: Vec<f64> = (0..n_300).map(|_| 0.008 * rng.next_gaussian()).collect();
    let n_shrimp = 20usize;
    let pre_shift = (250e-6 * fs_300).round() as isize;
    for k in 0..n_shrimp {
        let center = 6_000 + k * 14_000;
        let pre_c = (center as isize - pre_shift) as usize;
        for d in -20isize..=20 {
            let idx = (pre_c as isize + d) as usize;
            let dt = d as f64 / fs_300;
            let env = (-0.5 * (dt / 25e-6).powi(2)).exp();
            sig_300[idx] += 1.5 * env * (TAU * 6_000.0 * dt).cos();
        }
        for d in -40isize..=40 {
            let idx = (center as isize + d) as usize;
            let dt = d as f64 / fs_300;
            let env = (-0.5 * (dt / 30e-6).powi(2)).exp();
            sig_300[idx] += 5.5 * env * (TAU * 5_500.0 * dt).cos()
                + 2.8 * env * (TAU * 45_000.0 * dt).cos()
                + 1.8 * env * (TAU * 110_000.0 * dt).cos();
        }
    }
    let mut nbhf_centers = Vec::new();
    for k in 0..10usize {
        let center = 13_000 + k * 28_000;
        nbhf_centers.push(center);
        for d in -60isize..=60 {
            let idx = (center as isize + d) as usize;
            let dt = d as f64 / fs_300;
            let env = (-0.5 * (dt / 45e-6).powi(2)).exp();
            sig_300[idx] += 4.5 * env * (TAU * 130_000.0 * dt).cos();
        }
    }
    let veto_300 = detect_and_mask_impulses(&sig_300, fs_300, &VetoConfig::default());
    let mut nbhf_ok = 0usize;
    for &c in &nbhf_centers {
        let orig = sig_300[c - 40..=c + 40]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let clean = veto_300.cleaned_samples[c - 40..=c + 40]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        if clean >= 0.90 * orig {
            nbhf_ok += 1;
        }
    }

    ClickAndVetoMetrics {
        spice_48khz,
        spice_96khz,
        spice_192khz,
        veto_shrimp_rejection_pct: (100.0 * veto_300.impulses_blanked as f64 / n_shrimp as f64)
            .min(100.0),
        veto_precursor_detection_pct: (100.0 * veto_300.precursor_doublets_detected as f64
            / n_shrimp as f64)
            .min(100.0),
        veto_delphinid_48khz_preserved_pct,
        veto_nbhf_300khz_preserved_pct: 100.0 * nbhf_ok as f64 / nbhf_centers.len() as f64,
    }
}

fn bench_sperm_ipi() -> SpermIpiBenchMetrics {
    let sr = 96_000.0;
    let make_clicks = |ipi_ms: f64, with_drifting_echo: bool| -> Vec<Vec<f64>> {
        let delay = (ipi_ms * 1e-3 * sr).round() as usize;
        let len = 2400usize;
        let mut rng = DetRng::new(0x1B10_0001 ^ (ipi_ms * 100.0) as u64);
        let mut clicks = Vec::new();
        for c in 0..8usize {
            let mut w: Vec<f64> = (0..len).map(|_| 0.015 * rng.next_gaussian()).collect();
            let t0 = 180 + (c % 3) * 12;
            for (p_idx, &amp) in [1.0, 0.60, 0.32].iter().enumerate() {
                let p0 = t0 + p_idx * delay;
                for d in 0..64 {
                    if p0 + d < len {
                        let dt = d as f64 / sr;
                        w[p0 + d] += amp * (-dt / 0.00018).exp() * (TAU * 8_000.0 * dt).sin();
                    }
                }
            }
            if with_drifting_echo {
                // Strong surface echo drifting from 6.0 to 8.1 ms across clicks
                let echo_ms = 6.0 + c as f64 * 0.30;
                let echo_delay = (echo_ms * 1e-3 * sr).round() as usize;
                let p_echo = t0 + echo_delay;
                for d in 0..64 {
                    if p_echo + d < len {
                        let dt = d as f64 / sr;
                        w[p_echo + d] -= 0.80 * (-dt / 0.00018).exp() * (TAU * 8_000.0 * dt).sin();
                    }
                }
            }
            clicks.push(w);
        }
        clicks
    };

    let c_adult = make_clicks(4.5, false);
    let adult_4_5ms_err_ms = estimate_sperm_whale_ipi(&c_adult, sr).map(|r| (r.ipi_ms - 4.5).abs());

    let c_echo = make_clicks(4.5, true);
    let adult_with_drifting_echo_err_ms =
        estimate_sperm_whale_ipi(&c_echo, sr).map(|r| (r.ipi_ms - 4.5).abs());

    let c_calf = make_clicks(1.8, false);
    let calf_1_8ms_err_ms = estimate_sperm_whale_ipi(&c_calf, sr).map(|r| (r.ipi_ms - 1.8).abs());

    SpermIpiBenchMetrics {
        adult_4_5ms_err_ms,
        adult_with_drifting_echo_err_ms,
        calf_1_8ms_err_ms,
    }
}

fn bench_whistles_snr_sweep() -> Vec<WhistleSnrRow> {
    let mut rows = Vec::new();
    for &snr_db in &[0.0_f64, 6.0, 12.0, 20.0] {
        let scene = scene_dolphin_whistles_overlapping(snr_db);
        let spec = compute_spectrogram(
            &scene.samples_channels[0],
            scene.sample_rate,
            &SpectrogramConfig {
                nfft: 1024,
                overlap_pct: 75.0,
                window: WindowKind::HannSymmetric,
                detrend_mean: true,
                window_len: None,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .unwrap();
        let contours = run_whistle_and_moan(
            &spec,
            &WhistleMoanConfig {
                low_freq_hz: 2_500.0,
                high_freq_hz: 14_000.0,
                snr_threshold_db: 7.0,
                min_duration_sec: 0.25,
                min_contour_bins: 6,
            },
        );
        let events: Vec<DetectionEvent> = contours.iter().map(|c| c.event.clone()).collect();
        let report = match_events_iou(&scene.ground_truth, &events, 0.30, None);
        rows.push(WhistleSnrRow {
            snr_db,
            contours_found: contours.len(),
            expected_contours: scene.ground_truth.len(),
            match_report: report,
        });
    }
    rows
}

fn bench_baleen_snr_sweep() -> Vec<BaleenSnrRow> {
    let mut rows = Vec::new();
    for &snr_db in &[0.0_f64, 6.0, 12.0] {
        let scene = scene_baleen_sweep_and_long_call(snr_db);
        let sig = &scene.samples_channels[0];
        let sr = scene.sample_rate;
        let long_gt = vec![scene.ground_truth[0].clone()];
        let rw_gt = vec![scene.ground_truth[1].clone()];

        let spec = compute_spectrogram(
            sig,
            sr,
            &SpectrogramConfig {
                nfft: 512,
                overlap_pct: 75.0,
                window: WindowKind::HannSymmetric,
                detrend_mean: true,
                window_len: None,
            },
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
        )
        .unwrap();

        let bled_hits = run_bled(
            &spec,
            &BledConfig {
                low_freq_hz: 35.0,
                high_freq_hz: 60.0,
                snr_threshold_db: 5.0,
                background_window_sec: 10.0, // 8 s call occupies 80% of 10 s window!
                min_duration_sec: 1.0,
                max_duration_sec: 20.0,
                merge_gap_sec: 0.5,
                label: "Baleen_BLED".into(),
            },
        );
        let vad_hits = run_vad_segmenter(
            sig,
            sr,
            &VadConfig {
                threshold_db: 5.0,
                min_duration_sec: 1.0,
                ..VadConfig::default()
            },
        );
        let gpl_hits = run_gpl_detector(
            &spec,
            &GplConfig {
                low_freq_hz: 30.0,
                high_freq_hz: 80.0,
                nu: 2.0,
                threshold_multiplier: 4.5,
                min_duration_sec: 1.0,
            },
        );
        let rw_hits = run_right_whale_upsweep_detector(sig, sr, 0.35);

        rows.push(BaleenSnrRow {
            snr_db,
            bled_long_call: match_events_iou(&long_gt, &bled_hits, 0.40, None),
            vad_long_call: match_events_iou(&long_gt, &vad_hits, 0.40, None),
            gpl_long_call: match_events_iou(&long_gt, &gpl_hits, 0.40, None),
            right_whale_upcall: match_events_iou(&rw_gt, &rw_hits, 0.30, None),
        });
    }
    rows
}

fn bench_localization_physics() -> LocalizationBenchMetrics {
    let c = 1500.0_f64;

    // 1. 4-hydrophone dual-root ambiguity case:
    // Planar seafloor 4-hydrophone array at z = -100 m; true source at (120, 80, -35) (submerged),
    // which has an EXACT zero-residual mirror root at (120, 80, -165) (or z > 0 if near surface)!
    // Place array near surface z = -20 m with source at (90, 70, -60) -> mirror root is at z = +20 m (IN THE AIR!)
    let hyds_4: [[f64; 3]; 4] = [
        [0.0, 0.0, -20.0],
        [100.0, 0.0, -20.0],
        [50.0, 86.6025, -20.0],
        [50.0, 28.8675, -20.2], // nearly planar -> second mirror root near z = +20 m!
    ];
    let true_src_4 = [90.0_f64, 70.0, -60.0];
    let dist3 = |a: [f64; 3], b: [f64; 3]| {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };
    let d0_4 = dist3(true_src_4, hyds_4[0]);
    let tdoas_4: Vec<f64> = hyds_4
        .iter()
        .skip(1)
        .map(|&h| (dist3(true_src_4, h) - d0_4) / c)
        .collect();
    let sol_4 = localize_3d_tdoa(&hyds_4, &tdoas_4, c).unwrap();
    let dual_root_4hyd_err_m = dist3([sol_4.x_m, sol_4.y_m, sol_4.z_m], true_src_4);
    let dual_root_4hyd_res_ms = sol_4.residual_ms;

    // 2. 5-hydrophone volumetric array under realistic perturbations (0.05 ms clock + 0.5 m pos + 3 m/s c)
    let hyds_5: [[f64; 3]; 5] = [
        [0.0, 0.0, -10.0],
        [120.0, 0.0, -15.0],
        [60.0, 104.0, -12.0],
        [40.0, 40.0, -90.0],
        [-50.0, -40.0, -55.0],
    ];
    let true_src_5 = [180.0_f64, -95.0, -65.0];
    let mut rng = DetRng::new(0x3D10_CAFE);
    let trials = 25usize;
    let mut sq_err_3d = 0.0_f64;
    let mut sq_err_z = 0.0_f64;
    for _ in 0..trials {
        let c_true = c + 3.0 * rng.next_gaussian();
        let mut h_pert = hyds_5;
        for h in &mut h_pert {
            h[0] += 0.5 * rng.next_gaussian();
            h[1] += 0.5 * rng.next_gaussian();
            h[2] += 0.5 * rng.next_gaussian();
        }
        let d0 = dist3(true_src_5, h_pert[0]);
        let tdoas: Vec<f64> = h_pert
            .iter()
            .skip(1)
            .map(|&h| (dist3(true_src_5, h) - d0) / c_true + 5e-5 * rng.next_gaussian())
            .collect();
        if let Ok(sol) = localize_3d_tdoa(&hyds_5, &tdoas, c) {
            let e = dist3([sol.x_m, sol.y_m, sol.z_m], true_src_5);
            sq_err_3d += e * e;
            sq_err_z += (sol.z_m - true_src_5[2]).powi(2);
        }
    }
    let perturbed_5hyd_3d_rmse_m = (sq_err_3d / trials as f64).sqrt();
    let perturbed_5hyd_depth_rmse_m = (sq_err_z / trials as f64).sqrt();

    // 3. Near-coplanar seafloor array error amplification check
    let hyds_flat: [[f64; 3]; 5] = [
        [0.0, 0.0, -100.0],
        [150.0, 0.0, -100.5],
        [75.0, 130.0, -99.5],
        [-75.0, 130.0, -100.2],
        [75.0, -80.0, -99.8],
    ];
    let mut sq_flat_z = 0.0_f64;
    for _ in 0..trials {
        let d0 = dist3(true_src_5, hyds_flat[0]);
        let tdoas: Vec<f64> = hyds_flat
            .iter()
            .skip(1)
            .map(|&h| (dist3(true_src_5, h) - d0) / c + 5e-5 * rng.next_gaussian())
            .collect();
        if let Ok(sol) = localize_3d_tdoa(&hyds_flat, &tdoas, c) {
            sq_flat_z += (sol.z_m - true_src_5[2]).powi(2);
        }
    }
    let near_coplanar_depth_rmse_m = (sq_flat_z / trials as f64).sqrt();

    // 4. 2D triangle TDOA
    let hyds_2d = [[0.0, 0.0], [100.0, 0.0], [50.0, 86.60254]];
    let src_2d = [142.5_f64, 95.0];
    let d2 = |h: [f64; 2]| ((src_2d[0] - h[0]).powi(2) + (src_2d[1] - h[1]).powi(2)).sqrt();
    let tdoas_2d = [
        (d2(hyds_2d[1]) - d2(hyds_2d[0])) / c,
        (d2(hyds_2d[2]) - d2(hyds_2d[0])) / c,
    ];
    let sol_2d = localize_2d_tdoa(&hyds_2d, &tdoas_2d, c).unwrap();
    let tdoa_2d_err_m =
        ((sol_2d.x_m - src_2d[0]).powi(2) + (sol_2d.y_m - src_2d[1]).powi(2)).sqrt();

    // 5. Delay-and-Sum Beamformer HF attenuation at half-sample fractional delay (f = fs/3)
    let sr_bf = 48_000.0;
    let f_hf = sr_bf / 3.0; // 16 kHz tone
    let n_bf = 2048usize;
    // Choose spacing so shift at 60 deg is exact 0.5 samples: d*cos(60)/c * sr = 0.5 -> d = 0.5*1500/(48000*0.5) = 0.03125 m
    let d_half = 0.03125_f64;
    let hyd_x = [0.0, d_half];
    let tau = -(d_half * 60.0_f64.to_radians().cos()) / c;
    let ch0_bf: Vec<f64> = (0..n_bf)
        .map(|k| (TAU * f_hf * (k as f64 / sr_bf)).sin())
        .collect();
    let ch1_bf: Vec<f64> = (0..n_bf)
        .map(|k| (TAU * f_hf * (k as f64 / sr_bf - tau)).sin())
        .collect();
    let bf_out = delay_and_sum_beamform(&[&ch0_bf, &ch1_bf], sr_bf, &hyd_x, 60.0, c);
    let rms_in = (ch0_bf[200..1800].iter().map(|v| v * v).sum::<f64>() / 1600.0).sqrt();
    let rms_bf = (bf_out[200..1800].iter().map(|v| v * v).sum::<f64>() / 1600.0).sqrt();
    let beamformer_hf_half_sample_atten_db = 20.0 * (rms_bf / rms_in.max(1e-12)).log10();

    // 6. Stereo bearing in strong coherent 55/95 Hz shipping rumble (Scene 6)
    let scene6 = scene_multi_hydrophone_moving_whale(12.0);
    let s0 = (0.20 * scene6.sample_rate) as usize;
    let s1 = (0.30 * scene6.sample_rate) as usize;
    let brg = estimate_tdoa_bearing(
        &scene6.samples_channels[0][s0..s1],
        &scene6.samples_channels[1][s0..s1],
        scene6.sample_rate,
        1.5,
        c,
    );
    let stereo_bearing_in_ship_noise_err_deg =
        brg.map(|b| (b.bearing_deg - 60.0).abs()).unwrap_or(90.0);

    // 7. Moving-boat TMA with 1.5 deg realistic bearing noise
    let true_tx = 300.0_f64;
    let true_ty = 250.0_f64;
    let track = [
        (0.0, 0.0, 0.0, 0.0),
        (10.0, 0.0, 100.0, 0.0),
        (20.0, 20.0, 200.0, 15.0),
        (30.0, 55.0, 300.0, 22.0),
        (40.0, 105.0, 390.0, 30.0),
    ];
    let obs: Vec<TmaObservation> = track
        .iter()
        .map(|&(t, bx, by, hdg)| {
            let abs_az = (true_tx - bx).atan2(true_ty - by).to_degrees();
            let rel_b = abs_az - hdg + 1.5 * rng.next_gaussian();
            TmaObservation {
                time_sec: t,
                boat_x_m: bx,
                boat_y_m: by,
                heading_deg: hdg,
                bearing_deg: rel_b,
                weight: Some(1.0),
            }
        })
        .collect();
    let tma_target_err_m = solve_tma_bearings(&obs)
        .map(|r| ((r.target_x_m - true_tx).powi(2) + (r.target_y_m - true_ty).powi(2)).sqrt())
        .unwrap_or(999.0);

    LocalizationBenchMetrics {
        dual_root_4hyd_err_m,
        dual_root_4hyd_res_ms,
        perturbed_5hyd_3d_rmse_m,
        perturbed_5hyd_depth_rmse_m,
        near_coplanar_depth_rmse_m,
        tdoa_2d_err_m,
        beamformer_hf_half_sample_atten_db,
        stereo_bearing_in_ship_noise_err_deg,
        tma_target_err_m,
    }
}

/// Format a `PhysicsBenchmarkReport` as a clean Markdown table for `docs/AUDIT_AND_UPGRADE_PLAN.md`.
pub fn format_benchmark_markdown(r: &PhysicsBenchmarkReport) -> String {
    let mut out = String::new();
    out.push_str("### Spectral, Calibration & Filter Physics\n");
    out.push_str("| Metric | Measured Value |\n|---|---|\n");
    out.push_str(&format!(
        "| Parseval Welch PSD Error (1 kHz sine) | `{:.6e} dB` |\n",
        r.spectral.parseval_err_db
    ));
    out.push_str(&format!(
        "| Median-Welch DC ($k=0$, $\\chi^2_1$) Bias | `{:+.3} dB` |\n",
        r.spectral.median_welch_dc_bias_db
    ));
    out.push_str(&format!(
        "| Median-Welch Nyquist ($k=N/2$, $\\chi^2_1$) Bias | `{:+.3} dB` |\n",
        r.spectral.median_welch_nyq_bias_db
    ));
    out.push_str(&format!(
        "| Median-Welch Finite-Segment ($M=1$) Bias | `{:+.3} dB` |\n",
        r.spectral.median_welch_m1_bias_db
    ));
    out.push_str(&format!(
        "| Median-Welch Finite-Segment ($M=3$) Bias | `{:+.3} dB` |\n",
        r.spectral.median_welch_m3_bias_db
    ));
    out.push_str(&format!(
        "| Slaney Mel NFFT Drift (`nfft=512` vs `2048`) | `{:+.3} dB` |\n",
        r.spectral.mel_nfft_512_vs_2048_drift_db
    ));
    out.push_str(&format!(
        "| HMS 435 Hz Seam Double-Count Excess | `{:+.4} dB` |\n",
        r.spectral.hms_435hz_seam_excess_db
    ));
    out.push_str(&format!(
        "| 2–20 kHz Excess Kurtosis on DC-Offset Gaussian Noise | `{:+.3}` (true = `0.000`) |\n\n",
        r.spectral.dc_offset_kurtosis_bias
    ));

    out.push_str("### Click Detection & Snapping-Shrimp Cavitation Veto\n");
    out.push_str("| Metric | TP / FP / FN | Precision | Recall | F1 | Timing RMSE |\n|---|---|---|---|---|---|\n");
    for (name, m) in [
        (
            "SPICE Batch @ 48 kHz (120 us clicks)",
            &r.clicks_and_veto.spice_48khz,
        ),
        (
            "SPICE Batch @ 96 kHz (120 us clicks)",
            &r.clicks_and_veto.spice_96khz,
        ),
        (
            "SPICE Batch @ 192 kHz (120 us clicks)",
            &r.clicks_and_veto.spice_192khz,
        ),
    ] {
        out.push_str(&format!(
            "| {} | `{}/{}/{}` | `{:.3}` | `{:.3}` | `{:.3}` | `{:.4} ms` |\n",
            name, m.tp, m.fp, m.fn_count, m.precision, m.recall, m.f1, m.timing_rmse_ms
        ));
    }
    out.push_str(&format!(
        "\n- **Shrimp Veto Rejection (300 kHz):** `{:.1}%` | **Precursor Doublets:** `{:.1}%` | **Delphinid Preserved (48 kHz):** `{:.1}%` | **NBHF 130 kHz Preserved (300 kHz):** `{:.1}%`\n\n",
        r.clicks_and_veto.veto_shrimp_rejection_pct,
        r.clicks_and_veto.veto_precursor_detection_pct,
        r.clicks_and_veto.veto_delphinid_48khz_preserved_pct,
        r.clicks_and_veto.veto_nbhf_300khz_preserved_pct,
    ));

    out.push_str("### Sperm Whale Cepstral IPI\n");
    out.push_str("| Test Case | IPI Error (ms) |\n|---|---|\n");
    let fmt_opt = |o: Option<f64>| {
        o.map(|v| format!("`{:.4} ms`", v))
            .unwrap_or_else(|| "`MISSED (None)`".into())
    };
    out.push_str(&format!(
        "| Adult 4.50 ms IPI (clean) | {} |\n",
        fmt_opt(r.sperm_ipi.adult_4_5ms_err_ms)
    ));
    out.push_str(&format!(
        "| Adult 4.50 ms IPI + Drifting 6.0–8.1 ms Surface Echo | {} |\n",
        fmt_opt(r.sperm_ipi.adult_with_drifting_echo_err_ms)
    ));
    out.push_str(&format!(
        "| Calf 1.80 ms IPI (< 2.0 ms legacy cutoff) | {} |\n\n",
        fmt_opt(r.sperm_ipi.calf_1_8ms_err_ms)
    ));

    out.push_str("### Crossing Dolphin Whistles (X-Crossing + 2nd Harmonic)\n");
    out.push_str("| SNR (dB) | Contours Found / Expected | TP / FP / FN | Precision | Recall | F1 | Freq RMSE |\n|---|---|---|---|---|---|---|\n");
    for w in &r.whistles_by_snr {
        let m = &w.match_report;
        out.push_str(&format!(
            "| `{:+.0} dB` | `{}/{}` | `{}/{}/{}` | `{:.3}` | `{:.3}` | `{:.3}` | `{:.1} Hz` |\n",
            w.snr_db,
            w.contours_found,
            w.expected_contours,
            m.tp,
            m.fp,
            m.fn_count,
            m.precision,
            m.recall,
            m.f1,
            m.freq_rmse_hz
        ));
    }

    out.push_str("\n### Baleen 8 s Long Call (Self-Masking Trap) & Right Whale Upcall\n");
    out.push_str("| SNR (dB) | BLED F1 (IoU) | VAD F1 (IoU) | GPL F1 (IoU) | Right Whale Upcall F1 |\n|---|---|---|---|---|\n");
    for b in &r.baleen_by_snr {
        out.push_str(&format!(
            "| `{:+.0} dB` | `{:.3}` (`{:.2}`) | `{:.3}` (`{:.2}`) | `{:.3}` (`{:.2}`) | `{:.3}` |\n",
            b.snr_db,
            b.bled_long_call.f1,
            b.bled_long_call.mean_iou,
            b.vad_long_call.f1,
            b.vad_long_call.mean_iou,
            b.gpl_long_call.f1,
            b.gpl_long_call.mean_iou,
            b.right_whale_upcall.f1
        ));
    }

    out.push_str("\n### Multi-Hydrophone Localization & Failure Modes\n");
    out.push_str("| Metric | Measured Value |\n|---|---|\n");
    out.push_str(&format!(
        "| 4-Hydrophone Near-Surface 3D TDOA Dual-Root Error | `{:.2} m` (residual `{:.4} ms`) |\n",
        r.localization.dual_root_4hyd_err_m, r.localization.dual_root_4hyd_res_ms
    ));
    out.push_str(&format!(
        "| 5-Hydrophone Perturbed 3D TDOA RMSE (Total / Depth) | `{:.2} m` / `{:.2} m` |\n",
        r.localization.perturbed_5hyd_3d_rmse_m, r.localization.perturbed_5hyd_depth_rmse_m
    ));
    out.push_str(&format!(
        "| Near-Coplanar Seafloor 5-Hyd Depth Error Amplification RMSE | `{:.2} m` |\n",
        r.localization.near_coplanar_depth_rmse_m
    ));
    out.push_str(&format!(
        "| 2D Triangle TDOA Error | `{:.4} m` |\n",
        r.localization.tdoa_2d_err_m
    ));
    out.push_str(&format!(
        "| Delay-and-Sum Beamformer HF (`fs/3`) Half-Sample Attenuation | `{:+.3} dB` |\n",
        r.localization.beamformer_hf_half_sample_atten_db
    ));
    out.push_str(&format!(
        "| Stereo TDOA Bearing Error in Coherent 55/95 Hz Ship Rumble | `{:.2} deg` |\n",
        r.localization.stereo_bearing_in_ship_noise_err_deg
    ));
    out.push_str(&format!(
        "| Moving-Boat TMA Error (with 1.5 deg bearing noise) | `{:.2} m` |\n",
        r.localization.tma_target_err_m
    ));

    out
}
