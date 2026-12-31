//! Deterministic 1-on-1 External Cross-Verification Probe for Soniclet v1.0.0 (2027).
//!
//! Invoked by `scripts/verify_one_to_one_all_features.py` to execute all Domain 1-5
//! Rust engines (AI/ML, Localization & Sonar, Detectors & PAMGuard/DSP, Archival I/O,
//! Flowchart DAG) on deterministic synthetic inputs and emit raw outputs + exported
//! files for independent external verification (`NumPy`, `SciPy`, `scikit-learn`,
//! `librosa`, `onnxruntime`, `scipy.io.loadmat`, `scipy.io.wavfile`, `ElementTree`).

use chrono::{TimeZone, Utc};
use serde_json::{json, Value};
use soniclet_ai::{
    apply_temperature_softmax, apply_time_shift_jitter, compute_binary_average_precision,
    compute_ece, encode_agile_mlp_to_onnx_bytes, encode_conv2d_sigmoid_mask_onnx,
    evaluate_event_detections, evaluate_predictions, export_spec_cnn_to_onnx,
    extract_contours_from_mask_2d, fit_temperature_scaling, mine_background_windows,
    run_segmentation_mask_2d, train_agile_classifier, train_spec_cnn, AgileModel, AgileTrainConfig,
    EmbeddingItem, FlowGraph, FlowNodeKind, GeoTemporalFilter, NegativeMiningMode, OnnxSession,
    SimilarityIndex, SpecCnnConfig,
};
use soniclet_core::{CalibrationMode, DiagnosticLog, SampleRepresentation};
use soniclet_detect::{
    beamform_scan_response, chinese_whispers_cluster_clicks, classify_clicks_matched_template,
    classify_clicks_pamguard, collate_and_classify_encounters, compute_au_click_metrics,
    denoise_spectrogram_4stage, detect_and_mask_impulses, estimate_multipath_range_with_depth,
    estimate_sperm_whale_ipi, estimate_tdoa_bearing_gcc_phat, extract_rocca_50_features,
    kalman_smooth_track_2d, localize_2d_tdoa, localize_3d_tdoa_with_uncertainty,
    match_click_waveform_template, predict_whistle, run_airgun_detector, run_bled,
    run_fin_whale_index, run_fish_chorus_detector, run_gpl_detector, run_mht_click_train_detector,
    run_nonlinear_detector, run_ship_detector, run_spice_batch_detector, run_template_match,
    run_vad_segmenter, run_whistle_and_moan, solve_tma_bearings, time_overlaps_veto_intervals,
    train_rocca_rf, AirgunConfig, BledConfig, CavitationTiltFilter, ClassifiedClick,
    ClickDetection, DetectionEvent, DetectorContact, EncounterWindowConfig, FinWhaleConfig,
    FishChorusConfig, GplConfig, MatchedTemplatePair, MhtClickTrainConfig, NlpConfig,
    PamGuardClickPreset, RoccaFeatures, RoccaRfConfig, ShipDetectorConfig, SpiceBatchConfig,
    SpiceThresholdMode, TemplateMatchConfig, TmaObservation, VadConfig, VetoConfig, WhistleContour,
    WhistleMoanConfig,
};
use soniclet_dsp::{
    compute_cepstrogram, compute_decidecade_bands, compute_ecoacoustic_indices,
    compute_hybrid_millidecades, compute_ltsa_columns, compute_mel_spectrogram,
    compute_morlet_scalogram, compute_pcen_matrix, compute_pitch_contour, compute_power_cepstrum,
    compute_selection_metrics, compute_sonar_range, compute_spectrogram, compute_spwvd,
    compute_welch_psd, compute_welch_psd_with_mode, fft_filter_zero_phase,
    francois_garrison_absorption, mackenzie_sound_speed_mps, median_bias_chi2_1,
    median_bias_chi2_2, separate_hpss, spectral_gate_wiener, CepstrogramConfig, DenoiseConfig,
    HpssMode, LtsaConfig, PcenConfig, SonarRangeRequest, SpectrogramConfig, SpwvdConfig,
    WaveletConfig, WelchAveraging, WindowKind,
};
use soniclet_io::{
    parse_pgdf_bytes, write_pgdf_click_fixture, write_pgdf_whistle_fixture, UniversalAudioSource,
};
use soniclet_store::{
    export_raven_tsv, export_tethys_xml_chunked, export_tpws_mat, import_raven_tsv, ReviewStatus,
    SelectionRecord, TpwsPayload,
};
use std::collections::HashSet;
use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::time::Instant;

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

fn write_wav_pcm16(path: &Path, sr: u32, samples: &[f64]) {
    let n = samples.len();
    let data_bytes = (n * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&(sr * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    std::fs::write(path, buf).expect("write_wav_pcm16");
}

fn make_classified_click(
    t_sec: f64,
    pk_khz: f64,
    amp: f64,
    label: &str,
    spec: Vec<f32>,
) -> ClassifiedClick {
    ClassifiedClick {
        click: ClickDetection {
            peak_time_sec: t_sec,
            pk_pk_amplitude: amp,
            peak_freq_hz: pk_khz * 1_000.0,
            ici_ms: None,
            snr_db: 24.0,
            event: DetectionEvent {
                start_sec: (t_sec - 0.0001).max(0.0),
                end_sec: t_sec + 0.0001,
                low_freq_hz: (pk_khz * 1_000.0 - 4_000.0).max(500.0),
                high_freq_hz: pk_khz * 1_000.0 + 4_000.0,
                peak_freq_hz: Some(pk_khz * 1_000.0),
                snr_db: 24.0,
                confidence: 0.95,
                label: label.into(),
                detector: "Probe".into(),
                notes: String::new(),
            },
        },
        species_class: label.into(),
        test_control_ratio_db: 12.0,
        sweep_rate_khz_per_ms: 0.0,
        waveform_snippet: vec![0.0_f32; 64],
        spectrum_db: spec,
        train_id: None,
        cluster_id: None,
        bearing_deg: None,
    }
}

fn nll_for_logits(logits: &[Vec<f32>], labels: &[usize], temp: f32) -> f64 {
    let mut sum = 0.0_f64;
    for (row, &y) in logits.iter().zip(labels) {
        let probs = apply_temperature_softmax(row, temp);
        sum -= (probs[y].max(1e-12) as f64).ln();
    }
    sum / logits.len().max(1) as f64
}

fn domain1_ai_probes(out_dir: &Path) -> Value {
    // 1.1 ROCCA 50-feature extraction on multi-inflection stepped contour
    let t0 = Instant::now();
    let contour_pts: Vec<(f64, f64)> = vec![
        (0.00, 6_000.0),
        (0.04, 6_600.0),
        (0.08, 7_400.0),
        (0.12, 8_800.0), // steep step up
        (0.16, 9_500.0),
        (0.20, 9_200.0), // inflection 1
        (0.24, 8_500.0),
        (0.28, 7_100.0), // steep step down
        (0.32, 7_100.0), // flat
        (0.36, 7_900.0), // inflection 2
        (0.40, 8_900.0),
        (0.44, 10_200.0),
        (0.48, 9_800.0), // inflection 3
        (0.52, 9_000.0),
    ];
    let wc = WhistleContour {
        points_time_freq: contour_pts.clone(),
        start_freq_hz: 6_000.0,
        end_freq_hz: 9_000.0,
        min_freq_hz: 6_000.0,
        max_freq_hz: 10_200.0,
        duration_sec: 0.52,
        mean_slope_hz_per_sec: (9_000.0 - 6_000.0) / 0.52,
        inflection_points: 3,
        event: DetectionEvent {
            start_sec: 0.0,
            end_sec: 0.52,
            low_freq_hz: 6_000.0,
            high_freq_hz: 10_200.0,
            peak_freq_hz: Some(10_200.0),
            snr_db: 18.0,
            confidence: 0.95,
            label: "Whistle".into(),
            detector: "Probe".into(),
            notes: String::new(),
        },
    };
    let rocca_50 = extract_rocca_50_features(&wc);
    let rocca_50_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1.2 ROCCA RF training, determinism, accuracy & 100% OOD rejection
    let t0 = Instant::now();
    let mut rng = Lcg(0x10CC_A001);
    let classes = vec![
        "SpA".to_string(),
        "SpB".to_string(),
        "SpC".to_string(),
        "SpD".to_string(),
    ];
    let mut train_feats = Vec::new();
    let mut train_y = Vec::new();
    let mut test_feats = Vec::new();
    let mut test_y = Vec::new();
    let mut train_raw: Vec<Vec<f64>> = Vec::new();
    let mut test_raw: Vec<Vec<f64>> = Vec::new();
    let centers: [(f64, f64, f64, f64); 4] = [
        (4_500.0, 1_500.0, 0.35, 800.0),
        (9_000.0, 4_000.0, 0.65, 2_200.0),
        (14_000.0, 6_500.0, 0.50, -1_800.0),
        (18_500.0, 3_000.0, 0.90, 400.0),
    ];
    for (ci, &(fm, fr, dur, slp)) in centers.iter().enumerate() {
        for k in 0..30usize {
            let mut v = [0.0_f64; 50];
            v[0] = fm - 0.3 * fr + rng.next_gaussian() * 180.0;
            v[1] = fm + 0.3 * fr + rng.next_gaussian() * 180.0;
            v[2] = (fm - 0.5 * fr + rng.next_gaussian() * 150.0).max(500.0);
            v[3] = fm + 0.5 * fr + rng.next_gaussian() * 150.0;
            v[4] = fm + rng.next_gaussian() * 120.0;
            v[11] = fr + rng.next_gaussian() * 150.0;
            v[18] = (dur + rng.next_gaussian() * 0.04).max(0.05);
            v[19] = slp + rng.next_gaussian() * 150.0;
            v[20] = slp.abs() + rng.next_gaussian() * 120.0;
            let rf_f = RoccaFeatures { values: v };
            if k < 20 {
                train_raw.push(v.to_vec());
                train_feats.push(rf_f);
                train_y.push(ci);
            } else {
                test_raw.push(v.to_vec());
                test_feats.push(rf_f);
                test_y.push(ci);
            }
        }
    }
    let rf_cfg = RoccaRfConfig {
        num_trees: 32,
        max_depth: 6,
        seed: 2027,
        ..RoccaRfConfig::default()
    };
    let rf1 = train_rocca_rf(&train_feats, &train_y, classes.clone(), &rf_cfg);
    let rf2 = train_rocca_rf(&train_feats, &train_y, classes, &rf_cfg);
    let mut rf_ok = 0usize;
    let mut rf_det_exact = true;
    let mut rf_prob_max_sum_err = 0.0_f64;
    for (feat, &yt) in test_feats.iter().zip(&test_y) {
        let p1 = predict_whistle(&rf1, feat);
        let p2 = predict_whistle(&rf2, feat);
        if p1.class_index != p2.class_index || p1.probabilities != p2.probabilities {
            rf_det_exact = false;
        }
        let s: f64 = p1.probabilities.iter().sum();
        rf_prob_max_sum_err = rf_prob_max_sum_err.max((s - 1.0).abs());
        if p1.class_index == yt {
            rf_ok += 1;
        }
    }
    let mut ood_rejected = 0usize;
    let ood_total = 10usize;
    for k in 0..ood_total {
        let mut v = [0.0_f64; 50];
        v[0] = 65_000.0 + k as f64 * 1_500.0;
        v[1] = 80_000.0 + k as f64 * 1_500.0;
        v[2] = 60_000.0;
        v[3] = 90_000.0;
        v[4] = 75_000.0 + k as f64 * 1_000.0;
        v[11] = 30_000.0;
        v[18] = 6.5;
        v[19] = 50_000.0;
        let pred = predict_whistle(&rf1, &RoccaFeatures { values: v });
        if pred.predicted_class == "Unknown_OOD" {
            ood_rejected += 1;
        }
    }
    let rocca_rf_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1.3 Agile MLP math (forward, analytical gradients, training & ONNX export)
    let t0 = Instant::now();
    let agile_probe_model = AgileModel {
        input_dim: 4,
        labels: vec!["C0".into(), "C1".into(), "C2".into()],
        w1: Some(vec![
            0.35, -0.25, 0.60, 0.15, -0.45, //
            -0.20, 0.55, 0.10, -0.40, 0.30, //
            0.45, 0.20, -0.35, 0.70, -0.15, //
            -0.30, -0.10, 0.50, 0.25, 0.65,
        ]),
        b1: Some(vec![0.12, -0.08, 0.22, 0.05, -0.14]),
        w_out: vec![
            0.25, -0.35, 0.40, //
            -0.15, 0.60, -0.25, //
            0.50, 0.10, -0.30, //
            -0.20, 0.35, 0.45, //
            0.30, -0.40, 0.20,
        ],
        b_out: vec![0.04, -0.06, 0.03],
    };
    let agile_probe_x = vec![0.75_f32, -0.45, 0.90, -0.20];
    let agile_probe_target = 1usize;
    let agile_logits = agile_probe_model.predict_logits(&agile_probe_x);
    let agile_probs = agile_probe_model.predict_probs(&agile_probe_x);
    let agile_grads =
        agile_probe_model.compute_sample_gradients(&agile_probe_x, agile_probe_target);

    let mut ag_x_tr = Vec::new();
    let mut ag_y_tr = Vec::new();
    let mut ag_x_va = Vec::new();
    let mut ag_y_va = Vec::new();
    for ci in 0..4usize {
        for k in 0..25usize {
            let mut v = vec![0.0_f32; 8];
            v[ci * 2] = 1.6 + (rng.next_gaussian() * 0.25) as f32;
            v[ci * 2 + 1] = -1.2 + (rng.next_gaussian() * 0.25) as f32;
            for item in &mut v {
                *item += (rng.next_gaussian() * 0.08) as f32;
            }
            if k < 18 {
                ag_x_tr.push(v);
                ag_y_tr.push(ci);
            } else {
                ag_x_va.push(v);
                ag_y_va.push(ci);
            }
        }
    }
    let agile_train_out = train_agile_classifier(
        &ag_x_tr,
        &ag_y_tr,
        &ag_x_va,
        &ag_y_va,
        vec!["A".into(), "B".into(), "C".into(), "D".into()],
        &AgileTrainConfig {
            hidden_dim: 24,
            epochs: 70,
            learning_rate: 0.01,
            mixup_alpha: 0.0,
            label_smoothing: 0.0,
            dropout: 0.0,
            seed: 42,
            ..Default::default()
        },
    )
    .expect("agile train");
    let agile_onnx_bytes =
        encode_agile_mlp_to_onnx_bytes(&agile_train_out.model).expect("agile onnx");
    std::fs::write(out_dir.join("agile.onnx"), &agile_onnx_bytes).expect("write agile.onnx");
    let agile_sess =
        OnnxSession::load_from_bytes(&agile_onnx_bytes, Some(&[1, 8])).expect("load agile");
    let agile_onnx_inputs: Vec<Vec<f32>> = ag_x_va.iter().take(6).cloned().collect();
    let agile_tract_outputs: Vec<Vec<f32>> = agile_onnx_inputs
        .iter()
        .map(|x| agile_sess.run_f32(&[1, 8], x).expect("run agile"))
        .collect();
    let agile_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1.4 Hard-Negative Mining & Time-Shift Jitter + F1/PR-AUC gain vs unmined baseline
    let t0 = Instant::now();
    let anns = vec![(4.0, 5.0), (12.0, 13.0), (22.0, 23.0), (34.0, 35.0)];
    let distractor_energy = |a: f64, b: f64| -> f64 {
        let mid = 0.5 * (a + b);
        if (7.0..=10.0).contains(&mid) || (26.0..=30.0).contains(&mid) {
            120.0
        } else if (16.0..=18.0).contains(&mid) {
            45.0
        } else {
            2.0
        }
    };
    let mined_tr = mine_background_windows(
        0.0,
        20.0,
        &anns,
        1.0,
        0.2,
        4,
        NegativeMiningMode::HardNegative,
        77,
        distractor_energy,
    );
    let mined_va = mine_background_windows(
        20.0,
        40.0,
        &anns,
        1.0,
        0.5,
        4,
        NegativeMiningMode::HardNegative,
        77,
        distractor_energy,
    );
    let jitter_samples: Vec<(f64, f64)> = (0..10u64)
        .map(|s| apply_time_shift_jitter(10.0, 12.0, 40.0, 0.25, 1000 + s))
        .collect();

    let mut base_x = Vec::new();
    let mut base_y = Vec::new();
    let mut hard_x = Vec::new();
    let mut hard_y = Vec::new();
    for _ in 0..16 {
        let pos = vec![
            1.5 + (rng.next_gaussian() * 0.15) as f32,
            1.4 + (rng.next_gaussian() * 0.15) as f32,
            0.2 + (rng.next_gaussian() * 0.1) as f32,
            0.1,
        ];
        base_x.push(pos.clone());
        base_y.push(1usize);
        hard_x.push(pos);
        hard_y.push(1usize);

        let quiet_neg = vec![
            -1.4 + (rng.next_gaussian() * 0.15) as f32,
            -1.3 + (rng.next_gaussian() * 0.15) as f32,
            -0.2,
            0.0,
        ];
        base_x.push(quiet_neg.clone());
        base_y.push(0usize);
        hard_x.push(quiet_neg);
        hard_y.push(0usize);
    }
    for _ in 0..12 {
        let dist = vec![
            1.3 + (rng.next_gaussian() * 0.15) as f32,
            -0.9 + (rng.next_gaussian() * 0.15) as f32,
            1.4 + (rng.next_gaussian() * 0.15) as f32,
            0.1,
        ];
        hard_x.push(dist);
        hard_y.push(0usize);
    }
    let mut eval_hn_x = Vec::new();
    let mut eval_hn_y = Vec::new();
    for _ in 0..15 {
        eval_hn_x.push(vec![
            1.5 + (rng.next_gaussian() * 0.15) as f32,
            1.4 + (rng.next_gaussian() * 0.15) as f32,
            0.2,
            0.1,
        ]);
        eval_hn_y.push(1usize);
        eval_hn_x.push(vec![
            1.3 + (rng.next_gaussian() * 0.15) as f32,
            -0.9 + (rng.next_gaussian() * 0.15) as f32,
            1.4,
            0.1,
        ]);
        eval_hn_y.push(0usize);
    }
    let hn_cfg = AgileTrainConfig {
        hidden_dim: 12,
        epochs: 60,
        mixup_alpha: 0.0,
        label_smoothing: 0.0,
        seed: 99,
        ..Default::default()
    };
    let base_out = train_agile_classifier(
        &base_x,
        &base_y,
        &eval_hn_x,
        &eval_hn_y,
        vec!["Bg".into(), "Call".into()],
        &hn_cfg,
    )
    .expect("base hn train");
    let hard_out = train_agile_classifier(
        &hard_x,
        &hard_y,
        &eval_hn_x,
        &eval_hn_y,
        vec!["Bg".into(), "Call".into()],
        &hn_cfg,
    )
    .expect("hard hn train");
    let base_scores: Vec<f32> = eval_hn_x
        .iter()
        .map(|x| base_out.model.predict_probs(x)[1])
        .collect();
    let hard_scores: Vec<f32> = eval_hn_x
        .iter()
        .map(|x| hard_out.model.predict_probs(x)[1])
        .collect();
    let eval_hn_bool: Vec<bool> = eval_hn_y.iter().map(|&y| y == 1).collect();
    let (base_ap, _) = compute_binary_average_precision(&eval_hn_bool, &base_scores);
    let (hard_ap, _) = compute_binary_average_precision(&eval_hn_bool, &hard_scores);
    let mining_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1.5 2D Spec CNN math (forward, gradients, 4-class convergence & ONNX export)
    let t0 = Instant::now();
    let h = 8usize;
    let w = 8usize;
    let mut cnn_x_tr = Vec::new();
    let mut cnn_y_tr = Vec::new();
    let mut cnn_x_va = Vec::new();
    let mut cnn_y_va = Vec::new();
    for ci in 0..4usize {
        for k in 0..14usize {
            let mut patch = vec![0.0_f32; h * w];
            for r in 0..h {
                for c in 0..w {
                    let base = match ci {
                        0 => {
                            if r < 2 {
                                1.4
                            } else {
                                0.0
                            }
                        }
                        1 => {
                            if r >= 6 {
                                1.4
                            } else {
                                0.0
                            }
                        }
                        2 => {
                            if c == 3 || c == 4 {
                                1.5
                            } else {
                                0.0
                            }
                        }
                        _ => {
                            if r == c || r + 1 == c {
                                1.5
                            } else {
                                0.0
                            }
                        }
                    };
                    patch[r * w + c] = base + (rng.next_gaussian() * 0.08) as f32;
                }
            }
            if k < 10 {
                cnn_x_tr.push(patch);
                cnn_y_tr.push(ci);
            } else {
                cnn_x_va.push(patch);
                cnn_y_va.push(ci);
            }
        }
    }
    let cnn_cfg = SpecCnnConfig {
        in_height: h,
        in_width: w,
        c1: 4,
        c2: 6,
        epochs: 35,
        batch_size: 8,
        learning_rate: 0.012,
        weight_decay: 1e-4,
        spec_augment: false,
        noise_std: 0.0,
        seed: 1337,
    };
    let cnn_out = train_spec_cnn(
        &cnn_x_tr,
        &cnn_y_tr,
        &cnn_x_va,
        &cnn_y_va,
        vec!["Low".into(), "High".into(), "Click".into(), "Chirp".into()],
        &cnn_cfg,
    )
    .expect("cnn train");
    let cnn_probe_patch = cnn_x_va[3].clone();
    let cnn_probe_target = cnn_y_va[3];
    let cnn_probe_probs = cnn_out.model.predict_probs(&cnn_probe_patch);
    let cnn_probe_grads = cnn_out
        .model
        .compute_sample_gradients(&cnn_probe_patch, cnn_probe_target);
    let cnn_onnx_path = out_dir.join("cnn.onnx");
    export_spec_cnn_to_onnx(&cnn_out.model, &cnn_onnx_path).expect("export cnn.onnx");
    let cnn_sess = OnnxSession::load(&cnn_onnx_path, Some(&[1, 1, h, w])).expect("load cnn.onnx");
    let cnn_onnx_inputs: Vec<Vec<f32>> = cnn_x_va.iter().take(4).cloned().collect();
    let cnn_tract_outputs: Vec<Vec<f32>> = cnn_onnx_inputs
        .iter()
        .map(|p| cnn_sess.run_f32(&[1, 1, h, w], p).expect("run cnn"))
        .collect();
    let cnn_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1.6 2D Segmentation Mask ONNX + 8-connected contour extraction
    let t0 = Instant::now();
    let sh = 16usize;
    let sw = 20usize;
    let seg_kernel: [f32; 9] = [0.0, 0.25, 0.0, 0.25, 2.2, 0.25, 0.0, 0.25, 0.0];
    let seg_bias = -1.2_f32;
    let seg_bytes = encode_conv2d_sigmoid_mask_onnx(&seg_kernel, seg_bias, sh, sw);
    std::fs::write(out_dir.join("seg2d.onnx"), &seg_bytes).expect("write seg2d.onnx");
    let seg_sess =
        OnnxSession::load_from_bytes(&seg_bytes, Some(&[1, 1, sh, sw])).expect("load seg");
    let mut seg_patch = vec![0.0_f32; sh * sw];
    for c in 3..16 {
        let r = (3 + (c - 3) / 2).min(sh - 2);
        seg_patch[r * sw + c] = 1.8;
        seg_patch[(r + 1) * sw + c] = 0.9;
    }
    let seg_mask =
        run_segmentation_mask_2d(&seg_sess, &seg_patch, sh, sw, false).expect("seg mask");
    let seg_contours =
        extract_contours_from_mask_2d(&seg_mask, sh, sw, 0.55, 1.0, 3.0, 2_000.0, 20_000.0);
    let seg_empty_mask = vec![0.15_f32; sh * sw];
    let seg_empty_contours =
        extract_contours_from_mask_2d(&seg_empty_mask, sh, sw, 0.55, 1.0, 3.0, 2_000.0, 20_000.0);
    let seg_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1.7 Similarity Index, Convergent PCA & Chinese Whispers
    let t0 = Instant::now();
    let mut sim_idx = SimilarityIndex::new();
    let mut sim_vecs: Vec<Vec<f32>> = Vec::new();
    for k in 0..30usize {
        let a = ((k as f32) - 14.5) * 0.12;
        let b = (((k * 5 + 3) % 13) as f32 - 6.0) * 0.08;
        let c = (((k * 11) % 7) as f32 - 3.0) * 0.03;
        let raw = vec![
            1.2 + a,
            0.4 * a + b,
            -0.5 * b + c,
            0.3 * a - 0.2 * b,
            0.15 * c + 0.05,
            -0.25 * a + 0.1 * c,
        ];
        sim_idx.add(EmbeddingItem {
            id: k,
            label: format!("L{}", k % 3),
            source_file: "synth.wav".into(),
            start_sec: k as f64,
            end_sec: k as f64 + 0.5,
            low_freq_hz: 1_000.0,
            high_freq_hz: 8_000.0,
            vector: raw,
        });
        sim_vecs.push(sim_idx.items.last().unwrap().vector.clone());
    }
    let pca = sim_idx.compute_pca_2d();
    let query_vec = vec![0.8_f32, 0.2, -0.3, 0.4, 0.1, -0.2];
    let top_hits = sim_idx.search_top_k(&query_vec, 5);

    let mut cw_clicks = Vec::new();
    let mut cw_true_labels = Vec::new();
    for cl in 0..3usize {
        for j in 0..10usize {
            let mut spec = vec![-60.0_f32; 32];
            let peak_bin = 4 + cl * 10;
            for (b, slot) in spec.iter_mut().enumerate() {
                let d = (b as f32) - (peak_bin as f32);
                *slot = -60.0 + 50.0 * (-0.5 * (d / 1.8).powi(2)).exp() + (j as f32 * 0.05);
            }
            let t_sec = (j as f64) * 0.05 + (cl as f64) * 2.0;
            cw_clicks.push(make_classified_click(
                t_sec,
                (peak_bin as f64) * 1.5,
                0.5,
                &format!("C{cl}"),
                spec,
            ));
            cw_true_labels.push(cl);
        }
    }
    let cw_num_clusters = chinese_whispers_cluster_clicks(&mut cw_clicks, 0.85, 25);
    let cw_pred_labels: Vec<usize> = cw_clicks
        .iter()
        .map(|c| c.cluster_id.unwrap_or(999))
        .collect();
    let pca_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1.8 Eval & calibration metrics
    let t0 = Instant::now();
    let eval_y_true = vec![0usize, 0, 1, 1, 0, 1, 2, 2, 2, 0, 1, 2];
    let eval_logits: Vec<Vec<f32>> = vec![
        vec![2.6, 0.3, -0.4],
        vec![1.4, 0.9, -0.2],
        vec![0.1, 2.8, -0.5],
        vec![-0.3, 1.9, 0.4],
        vec![0.9, 1.2, -0.6],
        vec![-0.2, 2.5, 0.1],
        vec![-0.8, 0.2, 3.1],
        vec![-0.4, 0.5, 2.2],
        vec![-0.1, 1.1, 0.8],
        vec![2.1, -0.2, -0.7],
        vec![-0.5, 2.9, 0.0],
        vec![-0.6, 0.1, 2.7],
    ];
    let eval_probs: Vec<Vec<f32>> = eval_logits
        .iter()
        .map(|l| apply_temperature_softmax(l, 1.0))
        .collect();
    let eval_report = evaluate_predictions(
        &eval_y_true,
        &eval_probs,
        &["A".into(), "B".into(), "C".into()],
    );
    let bin_y = vec![1usize, 0, 1, 1, 0, 1, 0, 0, 1, 0];
    let bin_y_bool: Vec<bool> = bin_y.iter().map(|&v| v == 1).collect();
    let bin_s = vec![
        0.95_f32, 0.10, 0.82, 0.65, 0.65, 0.55, 0.40, 0.22, 0.30, 0.05,
    ];
    let (bin_ap, _) = compute_binary_average_precision(&bin_y_bool, &bin_s);
    let ece_raw = compute_ece(&eval_y_true, &eval_probs, 10);
    let overconf_logits: Vec<Vec<f32>> = eval_logits
        .iter()
        .map(|row| row.iter().map(|&v| v * 5.0).collect())
        .collect();
    let best_temp = fit_temperature_scaling(&overconf_logits, &eval_y_true);
    let nll_before = nll_for_logits(&overconf_logits, &eval_y_true, 1.0);
    let nll_after = nll_for_logits(&overconf_logits, &eval_y_true, best_temp);
    let ev_gt = vec![
        (1.0_f64, 2.0_f64, 1_000.0, 5_000.0),
        (4.0, 5.0, 1_000.0, 5_000.0),
        (7.0, 8.0, 1_000.0, 5_000.0),
    ];
    let ev_pr = vec![
        (1.1_f64, 2.1_f64, 1_000.0, 5_000.0),
        (4.0, 4.9, 1_000.0, 5_000.0),
        (10.0, 11.0, 1_000.0, 5_000.0),
    ];
    let ev_iou = evaluate_event_detections(&ev_gt, &ev_pr, 0.5, false);
    let eval_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1.9 delphinID Encounter Fusion & Contact Collator
    let t0 = Instant::now();
    let fusion_contacts = vec![
        DetectorContact {
            start_sec: 0.5,
            end_sec: 0.9,
            detector: "ROCCA".into(),
            species_hint: "Tursiops".into(),
            confidence: 0.68,
            weight: 1.2,
            is_veto: false,
        },
        DetectorContact {
            start_sec: 1.2,
            end_sec: 1.4,
            detector: "ClickTrain".into(),
            species_hint: "Tursiops".into(),
            confidence: 0.64,
            weight: 1.0,
            is_veto: false,
        },
        DetectorContact {
            start_sec: 1.8,
            end_sec: 2.1,
            detector: "Whistle".into(),
            species_hint: "Stenella".into(),
            confidence: 0.58,
            weight: 0.9,
            is_veto: false,
        },
        DetectorContact {
            start_sec: 2.4,
            end_sec: 2.8,
            detector: "ONNX".into(),
            species_hint: "Tursiops".into(),
            confidence: 0.72,
            weight: 1.1,
            is_veto: false,
        },
        DetectorContact {
            start_sec: 8.2,
            end_sec: 8.5,
            detector: "Click".into(),
            species_hint: "Tursiops".into(),
            confidence: 0.75,
            weight: 1.0,
            is_veto: false,
        },
        DetectorContact {
            start_sec: 8.3,
            end_sec: 8.8,
            detector: "ShrimpVeto".into(),
            species_hint: "Shrimp".into(),
            confidence: 0.99,
            weight: 1.0,
            is_veto: true,
        },
    ];
    let fusion_cfg = EncounterWindowConfig {
        window_sec: 4.0,
        hop_sec: 4.0,
        min_events: 2,
    };
    let fusion_decisions = collate_and_classify_encounters(&fusion_contacts, &fusion_cfg);
    let mut single_ok = 0usize;
    let mut single_tot = 0usize;
    let mut enc_ok = 0usize;
    let enc_tot = 40usize;
    for _ in 0..enc_tot {
        let mut contacts = Vec::new();
        for c in 0..5usize {
            let correct_call = rng.next_f64() < 0.65;
            if correct_call {
                single_ok += 1;
            }
            single_tot += 1;
            contacts.push(DetectorContact {
                start_sec: (c as f64) * 0.6,
                end_sec: (c as f64) * 0.6 + 0.3,
                detector: format!("D{c}"),
                species_hint: if correct_call {
                    "TargetSp".into()
                } else {
                    "ConfuserSp".into()
                },
                confidence: 0.65,
                weight: 1.0,
                is_veto: false,
            });
        }
        let dec = collate_and_classify_encounters(
            &contacts,
            &EncounterWindowConfig {
                window_sec: 4.0,
                hop_sec: 4.0,
                min_events: 2,
            },
        );
        if let Some(d0) = dec.first() {
            if d0.predicted_species == "TargetSp" {
                enc_ok += 1;
            }
        }
    }
    let fusion_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1.10 Geo-Temporal Prior
    let t0 = Instant::now();
    let mut allowed = HashSet::new();
    allowed.insert("SpA".to_string());
    allowed.insert("SpB".to_string());
    allowed.insert("SpC".to_string());
    let gf = GeoTemporalFilter {
        latitude_deg: 13.08,
        longitude_deg: 80.27,
        week: 18,
        min_species_occurrence_prob: 0.05,
        allowed_species: Some(allowed),
    };
    let gf_meta_vec = gf.meta_input_vec();
    let gf_labels = vec!["SpA".into(), "SpB".into(), "SpC".into(), "SpD_OOB".into()];
    let gf_raw = vec![0.40_f32, 0.30, 0.20, 0.10];
    let gf_priors = vec![0.80_f32, 0.02, 0.50, 0.90];
    let gf_reweighted = gf.apply_geo_prior_probs(&gf_raw, &gf_priors, Some(&gf_labels));
    let gf_all_gated =
        gf.apply_geo_prior_probs(&gf_raw, &[0.01, 0.01, 0.01, 0.90], Some(&gf_labels));
    let geoprior_ms = t0.elapsed().as_secs_f64() * 1000.0;

    json!({
        "rocca_50": {
            "contour_pts": contour_pts,
            "values": rocca_50.values.to_vec(),
            "runtime_ms": rocca_50_ms,
        },
        "rocca_rf": {
            "train_x": train_raw,
            "train_y": train_y,
            "test_x": test_raw,
            "test_y": test_y,
            "accuracy": rf_ok as f64 / test_y.len() as f64,
            "deterministic": rf_det_exact,
            "max_prob_sum_err": rf_prob_max_sum_err,
            "ood_rejected": ood_rejected,
            "ood_total": ood_total,
            "runtime_ms": rocca_rf_ms,
        },
        "agile_mlp": {
            "probe_model": agile_probe_model,
            "probe_x": agile_probe_x,
            "probe_target": agile_probe_target,
            "probe_logits": agile_logits,
            "probe_probs": agile_probs,
            "probe_grads": agile_grads,
            "train_x": ag_x_tr,
            "train_y": ag_y_tr,
            "val_x": ag_x_va,
            "val_y": ag_y_va,
            "val_accuracy": agile_train_out.val_report.accuracy,
            "onnx_inputs": agile_onnx_inputs,
            "tract_outputs": agile_tract_outputs,
            "runtime_ms": agile_ms,
        },
        "hard_negative_mining": {
            "annotations": anns,
            "mined_train": mined_tr,
            "mined_val": mined_va,
            "jitter_samples": jitter_samples,
            "base_f1": base_out.val_report.macro_f1,
            "hard_f1": hard_out.val_report.macro_f1,
            "base_ap": base_ap,
            "hard_ap": hard_ap,
            "runtime_ms": mining_ms,
        },
        "spec_cnn": {
            "model": cnn_out.model,
            "probe_patch": cnn_probe_patch,
            "probe_target": cnn_probe_target,
            "probe_probs": cnn_probe_probs,
            "probe_grads": cnn_probe_grads,
            "val_accuracy": cnn_out.val_report.accuracy,
            "onnx_inputs": cnn_onnx_inputs,
            "tract_outputs": cnn_tract_outputs,
            "runtime_ms": cnn_ms,
        },
        "seg_mask_2d": {
            "height": sh,
            "width": sw,
            "patch": seg_patch,
            "tract_mask": seg_mask,
            "contours": seg_contours,
            "empty_contours_count": seg_empty_contours.len(),
            "runtime_ms": seg_ms,
        },
        "pca_similarity_cw": {
            "vectors": sim_vecs,
            "pca": pca,
            "query": query_vec,
            "top_hits": top_hits.iter().map(|h| json!({"index": h.index, "sim": h.cosine_similarity})).collect::<Vec<_>>(),
            "cw_num_clusters": cw_num_clusters,
            "cw_true_labels": cw_true_labels,
            "cw_pred_labels": cw_pred_labels,
            "runtime_ms": pca_ms,
        },
        "eval_metrics": {
            "y_true": eval_y_true,
            "probs": eval_probs,
            "report": eval_report,
            "bin_y": bin_y,
            "bin_scores": bin_s,
            "bin_ap": bin_ap,
            "ece": ece_raw,
            "best_temp": best_temp,
            "nll_before": nll_before,
            "nll_after": nll_after,
            "event_iou": ev_iou,
            "runtime_ms": eval_ms,
        },
        "encounter_fusion": {
            "contacts": fusion_contacts,
            "decisions": fusion_decisions,
            "single_call_acc": single_ok as f64 / single_tot as f64,
            "encounter_acc": enc_ok as f64 / enc_tot as f64,
            "runtime_ms": fusion_ms,
        },
        "geo_prior": {
            "lat": gf.latitude_deg,
            "lon": gf.longitude_deg,
            "week": gf.week,
            "min_prob": gf.min_species_occurrence_prob,
            "meta_vec": gf_meta_vec,
            "raw_probs": gf_raw,
            "priors": gf_priors,
            "labels": gf_labels,
            "reweighted": gf_reweighted,
            "all_gated": gf_all_gated,
            "runtime_ms": geoprior_ms,
        },
    })
}

fn domain2_localization_sonar_probes() -> Value {
    let mut rng = Lcg(0x10CA_1234);

    // 2.1 Stereo TDOA GCC-PHAT
    let t0 = Instant::now();
    let fs_st = 96_000.0_f64;
    let spacing = 2.0_f64;
    let c_mps = 1500.0_f64;
    let true_delay_samps = 48usize;
    let n_st = 2048usize;
    let mut ch0 = vec![0.0_f64; n_st];
    let mut ch1 = vec![0.0_f64; n_st];
    for d in -45i32..=45 {
        let tm = d as f64 / 96.0;
        let env = (-0.5 * (tm / 0.12).powi(2)).exp();
        let v = env * (TAU * (24.0 * tm + 10.0 * tm * tm)).cos();
        ch0[(900 + true_delay_samps as i32 + d) as usize] = v;
        ch1[(900 + d) as usize] = v;
    }
    let gcc = estimate_tdoa_bearing_gcc_phat(&ch0, &ch1, fs_st, spacing, c_mps, None);
    let gcc_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2.2 2D TDOA + 95% Error Ellipse + Delay-and-Sum Beamformer
    let t0 = Instant::now();
    let hyd2d: [[f64; 2]; 4] = [[-50.0, 0.0], [50.0, 0.0], [0.0, 60.0], [0.0, -40.0]];
    let true_xy = [180.0_f64, 140.0_f64];
    let dists2d: Vec<f64> = hyd2d
        .iter()
        .map(|h| ((true_xy[0] - h[0]).powi(2) + (true_xy[1] - h[1]).powi(2)).sqrt())
        .collect();
    let tdoas2d: Vec<f64> = (1..4).map(|i| (dists2d[i] - dists2d[0]) / c_mps).collect();
    let loc2d = localize_2d_tdoa(&hyd2d, &tdoas2d, c_mps);
    let ch_refs: [&[f64]; 2] = [&ch0, &ch1];
    let bf_scan = beamform_scan_response(&ch_refs, fs_st, &[0.0, spacing], c_mps, 1.0);
    let loc2d_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2.3 3D Volumetric TDOA + CRLB + 4-hydrophone dual-root + 200-trial Monte Carlo 95% coverage
    let t0 = Instant::now();
    let hyd3d_5 = [
        [0.0, 0.0, -10.0],
        [400.0, 0.0, -25.0],
        [0.0, 400.0, -35.0],
        [400.0, 400.0, -15.0],
        [200.0, 200.0, -120.0],
    ];
    let true_xyz = [230.0_f64, 170.0_f64, -310.0_f64];
    let d3: Vec<f64> = hyd3d_5
        .iter()
        .map(|h| {
            ((true_xyz[0] - h[0]).powi(2)
                + (true_xyz[1] - h[1]).powi(2)
                + (true_xyz[2] - h[2]).powi(2))
            .sqrt()
        })
        .collect();
    let tdoas3d_5: Vec<f64> = (1..5).map(|i| (d3[i] - d3[0]) / c_mps).collect();
    let sigma_t_s = 0.0002_f64;
    // Pass sigma_pos=0.0, sigma_c=0.0 so pure timing CRLB is verified 1-on-1 against Fisher (J^T J)^-1 * sigma_t^2
    let loc3d_5 =
        localize_3d_tdoa_with_uncertainty(&hyd3d_5, &tdoas3d_5, c_mps, sigma_t_s, 0.0, 0.0).ok();
    let hyd3d_4 = &hyd3d_5[..4];
    let tdoas3d_4 = &tdoas3d_5[..3];
    let loc3d_4 =
        localize_3d_tdoa_with_uncertainty(hyd3d_4, tdoas3d_4, c_mps, sigma_t_s, 0.0, 0.0).ok();

    let mut mc_estimates: Vec<[f64; 3]> = Vec::with_capacity(200);
    for _ in 0..200usize {
        let noisy_dt: Vec<f64> = tdoas3d_5
            .iter()
            .map(|&dt| dt + rng.next_gaussian() * sigma_t_s)
            .collect();
        if let Ok(sol) =
            localize_3d_tdoa_with_uncertainty(&hyd3d_5, &noisy_dt, c_mps, sigma_t_s, 0.0, 0.0)
        {
            mc_estimates.push([sol.x_m, sol.y_m, sol.z_m]);
        }
    }
    let loc3d_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2.4 Moving-Boat TMA + Kalman-RTS Smoother
    let t0 = Instant::now();
    let whale_tma = [250.0_f64, 220.0_f64];
    let boat_track = [
        (0.0, 0.0, 0.0, 0.0),
        (30.0, 0.0, 120.0, 0.0),
        (60.0, 0.0, 240.0, 0.0),
        (90.0, 0.0, 360.0, 0.0),
        (120.0, 45.0, 460.0, 30.0),
    ];
    let tma_obs: Vec<TmaObservation> = boat_track
        .iter()
        .map(|&(t, bx, by, hdg)| {
            let dx = whale_tma[0] - bx;
            let dy = whale_tma[1] - by;
            let abs_ang = dx.atan2(dy).to_degrees();
            let rel = (abs_ang - hdg).rem_euclid(360.0);
            TmaObservation {
                time_sec: t,
                boat_x_m: bx,
                boat_y_m: by,
                heading_deg: hdg,
                bearing_deg: rel,
                weight: None,
            }
        })
        .collect();
    let tma_sol = solve_tma_bearings(&tma_obs).ok();
    let raw_track: Vec<[f64; 3]> = (0..12)
        .map(|k| {
            let t = k as f64 * 10.0;
            [
                t,
                100.0 + 1.5 * t + rng.next_gaussian() * 4.0,
                50.0 - 0.8 * t + rng.next_gaussian() * 4.0,
            ]
        })
        .collect();
    let rts_smoothed = kalman_smooth_track_2d(&raw_track);
    let tma_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2.5 Single-Hydrophone Multipath Ranging (synthesized direct + inverted surface reflection)
    let t0 = Instant::now();
    let h_depth = 800.0_f64;
    let w_depth = 1000.0_f64;
    let true_r_m = 2_400.0_f64;
    let true_z_s = 120.0_f64;
    let d_dir = (true_r_m.powi(2) + (h_depth - true_z_s).powi(2)).sqrt();
    let d_surf = (true_r_m.powi(2) + (h_depth + true_z_s).powi(2)).sqrt();
    let dt_surf_s = (d_surf - d_dir) / c_mps;
    let fs_mp = 96_000.0_f64;
    let lag_samps = (dt_surf_s * fs_mp).round() as usize;
    let mut mp_sig = vec![0.0_f64; 2 * lag_samps + 4000];
    let c_dir = 1000usize;
    let c_surf = c_dir + lag_samps;
    for d in -24isize..=24 {
        let env = (-0.5 * (d as f64 / 6.0).powi(2)).exp();
        let pulse = env * (TAU * 18_000.0 * d as f64 / fs_mp).cos();
        mp_sig[(c_dir as isize + d) as usize] += pulse;
        mp_sig[(c_surf as isize + d) as usize] -= 0.72 * pulse; // phase-inverted surface echo
    }
    let mp_sol = estimate_multipath_range_with_depth(
        &mp_sig,
        fs_mp,
        h_depth,
        w_depth,
        c_mps,
        Some(true_z_s),
    );
    let mp_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2.6 Francois-Garrison (1982) + Mackenzie (1981) + Passive Sonar Equation
    let t0 = Instant::now();
    let fg_cases = [
        (0.1, 10.0, 35.0, 8.0, 100.0),
        (1.0, 15.0, 35.0, 8.0, 50.0),
        (10.0, 20.0, 35.0, 8.1, 200.0),
        (50.0, 4.0, 34.5, 7.9, 1000.0),
        (120.0, 25.0, 36.0, 8.2, 20.0),
    ];
    let fg_results: Vec<f64> = fg_cases
        .iter()
        .map(|&(f, t, s, ph, z)| francois_garrison_absorption(f, t, s, ph, z).0)
        .collect();
    let mack_cases = [
        (0.0, 35.0, 0.0),
        (10.0, 35.0, 0.0),
        (20.0, 35.0, 100.0),
        (4.0, 34.8, 2000.0),
        (2.0, 35.0, 4000.0),
        (28.0, 36.5, 30.0),
    ];
    let mack_results: Vec<f64> = mack_cases
        .iter()
        .map(|&(t, s, z)| mackenzie_sound_speed_mps(t, s, z))
        .collect();
    let sonar_sph = compute_sonar_range(&SonarRangeRequest {
        source_level_db: 185.0,
        noise_level_db: 75.0,
        directivity_index_db: 3.0,
        detection_threshold_db: 10.0,
        freq_khz: 10.0,
        spreading_k: 2.0,
        temp_c: 15.0,
        salinity_psu: 35.0,
        ph: 8.0,
        depth_m: 100.0,
        transition_range_m: None,
    });
    let sonar_prac = compute_sonar_range(&SonarRangeRequest {
        spreading_k: 1.5,
        ..SonarRangeRequest::default()
    });
    let sonar_cyl = compute_sonar_range(&SonarRangeRequest {
        spreading_k: 1.0,
        transition_range_m: Some(500.0),
        ..SonarRangeRequest::default()
    });
    let sonar_ms = t0.elapsed().as_secs_f64() * 1000.0;

    json!({
        "stereo_gcc_phat": {
            "fs": fs_st,
            "spacing_m": spacing,
            "c_mps": c_mps,
            "ch0": ch0,
            "ch1": ch1,
            "result": gcc,
            "runtime_ms": gcc_ms,
        },
        "loc_2d_beamformer": {
            "hydrophones": hyd2d,
            "true_xy": true_xy,
            "tdoas_sec": tdoas2d,
            "c_mps": c_mps,
            "loc2d": loc2d,
            "beamformer_scan": bf_scan,
            "runtime_ms": loc2d_ms,
        },
        "loc_3d_crlb": {
            "hydrophones_5": hyd3d_5,
            "true_xyz": true_xyz,
            "tdoas_5": tdoas3d_5,
            "sigma_t_s": sigma_t_s,
            "c_mps": c_mps,
            "loc3d_5": loc3d_5,
            "loc3d_4": loc3d_4,
            "mc_estimates": mc_estimates,
            "runtime_ms": loc3d_ms,
        },
        "tma_kalman_rts": {
            "true_xy": whale_tma,
            "observations": tma_obs,
            "tma": tma_sol,
            "raw_track": raw_track,
            "rts_smoothed": rts_smoothed,
            "runtime_ms": tma_ms,
        },
        "multipath_range": {
            "true_slant_range_m": d_dir,
            "true_horiz_range_m": true_r_m,
            "true_depth_m": true_z_s,
            "dt_surf_ms": dt_surf_s * 1000.0,
            "h_depth_m": h_depth,
            "water_depth_m": w_depth,
            "c_mps": c_mps,
            "result": mp_sol,
            "runtime_ms": mp_ms,
        },
        "sonar_physics": {
            "fg_cases": fg_cases,
            "fg_results": fg_results,
            "mack_cases": mack_cases,
            "mack_results": mack_results,
            "sonar_spherical": sonar_sph,
            "sonar_practical": sonar_prac,
            "sonar_cylindrical_transition": sonar_cyl,
            "runtime_ms": sonar_ms,
        },
    })
}

fn domain3_detectors_dsp_probes() -> Value {
    let mut rng = Lcg(0xDE73_C701);

    // 3.1 Adaptive MHT Click Train Detector
    let t0 = Instant::now();
    let mut mht_clicks = Vec::new();
    let make_spec_click = |t_sec: f64, pk_khz: f64, amp: f64, label: &str| {
        let mut spec = vec![-60.0_f32; 32];
        let pk_bin = ((pk_khz / 60.0) * 31.0).clamp(1.0, 30.0);
        for (b, s) in spec.iter_mut().enumerate() {
            let d = (b as f64) - pk_bin;
            *s = (-60.0 + 45.0 * (-0.5 * (d / 1.5).powi(2)).exp()) as f32;
        }
        make_classified_click(t_sec, pk_khz, amp, label, spec)
    };
    for k in 0..12usize {
        let t = 0.20 + (k as f64) * 0.080;
        mht_clicks.push(make_spec_click(t, 40.0, 0.90, "Beaked"));
        if k % 2 == 0 {
            mht_clicks.push(make_spec_click(t + 0.0012, 40.0, 0.30, "Beaked"));
        }
    }
    for k in 0..10usize {
        let t = 0.25 + (k as f64) * 0.140;
        mht_clicks.push(make_spec_click(t, 24.0, 0.80, "Delphinid"));
    }
    for &ts in &[0.31, 0.49, 0.77, 1.03, 1.38] {
        mht_clicks.push(make_spec_click(ts, 5.0, 0.70, "SnappingShrimp"));
    }
    mht_clicks.sort_by(|a, b| a.click.peak_time_sec.total_cmp(&b.click.peak_time_sec));
    let mht_res = run_mht_click_train_detector(&mut mht_clicks, &MhtClickTrainConfig::default());
    let mht_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3.2 Matched Template Click Classifier
    let t0 = Instant::now();
    let tpl_a: Vec<f64> = (0..64)
        .map(|i| {
            let u = (i as f64 - 32.0) / 8.0;
            (-0.5 * u * u).exp() * (TAU * 0.18 * i as f64).cos()
        })
        .collect();
    let tpl_b: Vec<f64> = (0..64)
        .map(|i| {
            let u = (i as f64 - 32.0) / 8.0;
            (-0.5 * u * u).exp() * (TAU * 0.36 * i as f64).cos()
        })
        .collect();
    let probe_click_wave: Vec<f64> = (0..64)
        .map(|i| {
            let sh = (i as isize - 2).clamp(0, 63) as usize;
            0.9 * tpl_a[sh] + 0.05 * tpl_b[i]
        })
        .collect();
    let match_a = match_click_waveform_template(&probe_click_wave, &tpl_a);
    let match_b = match_click_waveform_template(&probe_click_wave, &tpl_b);

    let freqs_khz: Vec<f64> = (0..32).map(|k| (k as f64) * 2.0).collect();
    let mut mat_spec = vec![-60.0_f64; 32];
    let mut rej_spec = vec![-60.0_f64; 32];
    for k in 0..32 {
        mat_spec[k] = -60.0 + 45.0 * (-0.5 * ((k as f64 - 20.0) / 2.2).powi(2)).exp();
        rej_spec[k] = -60.0 + 45.0 * (-0.5 * ((k as f64 - 8.0) / 2.2).powi(2)).exp();
    }
    let pair = MatchedTemplatePair {
        name: "Beaked_vs_Dolphin".into(),
        species_label: "Beaked_Template".into(),
        freqs_khz: freqs_khz.clone(),
        match_spectrum_db: mat_spec.clone(),
        reject_spectrum_db: Some(rej_spec),
        min_match_corr: 0.70,
        min_margin: 0.15,
    };
    let mut single_cc = vec![make_classified_click(
        0.5,
        40.0,
        0.9,
        "Click",
        mat_spec.iter().map(|&v| v as f32).collect(),
    )];
    let mt_classified = classify_clicks_matched_template(&mut single_cc, &freqs_khz, &[pair]);
    let mt_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3.3 4-Stage Whistle & Moan Denoiser + Crossing X-Whistles
    let t0 = Instant::now();
    let fs_w = 48_000.0_f64;
    let n_w = (fs_w * 2.0) as usize;
    let mut x_whistle: Vec<f64> = (0..n_w).map(|_| rng.next_gaussian() * 0.015).collect();
    for (idx, slot) in x_whistle
        .iter_mut()
        .enumerate()
        .take((1.5 * fs_w) as usize)
        .skip((0.3 * fs_w) as usize)
    {
        let t = (idx as f64) / fs_w - 0.3;
        let dur = 1.2;
        let env = (PI * (t / dur)).sin().powf(0.4);
        let ph1 = TAU * (5_000.0 * t + 0.5 * (8_000.0 / dur) * t * t);
        let ph2 = TAU * (13_000.0 * t - 0.5 * (8_000.0 / dur) * t * t);
        *slot += 0.30 * env * (ph1.sin() + ph2.sin());
    }
    let w_spec = compute_spectrogram(
        &x_whistle,
        fs_w,
        &SpectrogramConfig {
            nfft: 512,
            overlap_pct: 50.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("w_spec");
    let k_lo_w = w_spec.freqs_hz.partition_point(|&f| f < 3_000.0);
    let k_hi_w = w_spec
        .freqs_hz
        .partition_point(|&f| f <= 16_000.0)
        .min(w_spec.nfreq);
    let denoised_4s = denoise_spectrogram_4stage(&w_spec, k_lo_w, k_hi_w);
    let wmd_contours = run_whistle_and_moan(
        &w_spec,
        &WhistleMoanConfig {
            low_freq_hz: 3_000.0,
            high_freq_hz: 16_000.0,
            snr_threshold_db: 7.0,
            min_duration_sec: 0.25,
            min_contour_bins: 8,
        },
    );
    let wmd_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3.4 GPL & BLED
    let t0 = Instant::now();
    let fs_gb = 4_000.0_f64;
    let n_gb = (fs_gb * 6.0) as usize;
    let mut gb_sig: Vec<f64> = (0..n_gb).map(|_| rng.next_gaussian() * 0.02).collect();
    let gb_noise: Vec<f64> = (0..n_gb).map(|_| rng.next_gaussian() * 0.02).collect();
    for &(t_s, dur) in &[(1.0_f64, 0.8_f64), (3.5_f64, 0.8_f64)] {
        for (idx, slot) in gb_sig
            .iter_mut()
            .enumerate()
            .take(((t_s + dur) * fs_gb) as usize)
            .skip((t_s * fs_gb) as usize)
        {
            let t = idx as f64 / fs_gb - t_s;
            let env = (PI * t / dur).sin();
            let ph = TAU * (450.0 * t + 0.5 * (250.0 / dur) * t * t);
            *slot += 0.35 * env * ph.sin();
        }
    }
    let gb_scfg = SpectrogramConfig {
        nfft: 256,
        overlap_pct: 50.0,
        window: WindowKind::HannSymmetric,
        detrend_mean: true,
        window_len: None,
    };
    let gb_spec = compute_spectrogram(
        &gb_sig,
        fs_gb,
        &gb_scfg,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("gb_spec");
    let gb_noise_spec = compute_spectrogram(
        &gb_noise,
        fs_gb,
        &gb_scfg,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("gb_noise_spec");
    let gpl_cfg = GplConfig {
        low_freq_hz: 300.0,
        high_freq_hz: 900.0,
        nu: 2.0,
        threshold_multiplier: 6.0,
        min_duration_sec: 0.25,
    };
    let bled_cfg = BledConfig {
        low_freq_hz: 300.0,
        high_freq_hz: 900.0,
        snr_threshold_db: 7.0,
        min_duration_sec: 0.25,
        max_duration_sec: 3.0,
        ..BledConfig::default()
    };
    let gpl_ev = run_gpl_detector(&gb_spec, &gpl_cfg);
    let gpl_null = run_gpl_detector(&gb_noise_spec, &gpl_cfg);
    let bled_ev = run_bled(&gb_spec, &bled_cfg);
    let bled_null = run_bled(&gb_noise_spec, &bled_cfg);
    let gpl_bled_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3.5 Analytic SPWVD
    let t0 = Instant::now();
    let sr_sp = 192_000.0_f64;
    let n_sp = 96usize;
    let dur_sp = n_sp as f64 / sr_sp;
    let spwvd_sig: Vec<f64> = (0..n_sp)
        .map(|i| {
            let t = i as f64 / sr_sp;
            let u = t / dur_sp;
            let ph = TAU * (25_000.0 * t + 0.5 * (30_000.0 / dur_sp) * t * t);
            (PI * u).sin().powf(0.5) * ph.cos()
        })
        .collect();
    let spwvd_cfg = SpwvdConfig {
        n_freq: 64,
        time_smooth_bins: 7,
        freq_smooth_bins: 15,
    };
    let spwvd_res = compute_spwvd(&spwvd_sig, sr_sp, &spwvd_cfg);
    let spwvd_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3.6 Mel Spectrogram
    let t0 = Instant::now();
    let fs_mel = 16_000.0_f64;
    let n_mel_samps = 4096usize;
    let mel_sig: Vec<f64> = (0..n_mel_samps)
        .map(|i| {
            let t = i as f64 / fs_mel;
            0.4 * (TAU * 600.0 * t).sin()
                + 0.3 * (TAU * 2_400.0 * t).sin()
                + 0.05 * rng.next_gaussian()
        })
        .collect();
    let mel_spec = compute_spectrogram(
        &mel_sig,
        fs_mel,
        &SpectrogramConfig {
            nfft: 512,
            overlap_pct: 50.0,
            window: WindowKind::HannPeriodic,
            detrend_mean: false,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("mel_spec");
    let mel_db = compute_mel_spectrogram(&mel_spec, 32, 100.0, 7500.0);
    let mel_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3.7 Zero-Phase Arbitrary FFT Filter
    let t0 = Instant::now();
    let fs_fft = 16_000.0_f64;
    let n_fft_s = 4096usize;
    let mut fft_imp = vec![0.0_f64; n_fft_s];
    fft_imp[2048] = 1.0;
    let fft_knots = vec![
        (0.0, 0.0),
        (900.0, 0.0),
        (1100.0, 1.0),
        (3000.0, 1.0),
        (3200.0, 0.0),
        (8000.0, 0.0),
    ];
    let fft_imp_out = fft_filter_zero_phase(&fft_imp, fs_fft, &fft_knots).expect("fft imp");
    let fft_mix: Vec<f64> = (0..n_fft_s)
        .map(|i| {
            let t = i as f64 / fs_fft;
            (TAU * 2_000.0 * t).sin() + (TAU * 5_000.0 * t).sin()
        })
        .collect();
    let fft_mix_out = fft_filter_zero_phase(&fft_mix, fs_fft, &fft_knots).expect("fft mix");
    let fft_filt_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3.8 Nonlinear Vocalizations (Detector #25)
    let t0 = Instant::now();
    let fs_nlp = 16_000.0_f64;
    let n_nlp = (fs_nlp * 1.5) as usize;
    let nlp_cfg = NlpConfig::default();
    let mut sig_sub = vec![0.0_f64; n_nlp];
    let mut sig_biph = vec![0.0_f64; n_nlp];
    let mut sig_jump = vec![0.0_f64; n_nlp];
    let mut sig_chaos = vec![0.0_f64; n_nlp];
    let mut sig_bp = vec![0.0_f64; n_nlp];
    let mut sig_clean_sine = vec![0.0_f64; n_nlp];
    let mut sig_gauss = vec![0.0_f64; n_nlp];
    let mut jump_phase = 0.0_f64;
    for i in 0..n_nlp {
        let t = i as f64 / fs_nlp;
        let active = (0.25..=0.65).contains(&t);
        let bg = rng.next_gaussian() * 0.001;
        sig_gauss[i] = bg;
        sig_clean_sine[i] = bg
            + if active {
                0.35 * (TAU * 800.0 * t).sin()
            } else {
                0.0
            };
        sig_sub[i] = bg
            + if active {
                0.45 * (TAU * 800.0 * t).sin()
                    + 0.25 * (TAU * 1_600.0 * t).sin()
                    + 0.35 * (TAU * 400.0 * t).sin()
            } else {
                0.0
            };
        sig_biph[i] = bg
            + if active {
                0.40 * (TAU * 900.0 * t).sin()
                    + 0.35 * (TAU * 1_430.0 * t).sin()
                    + 0.15 * (TAU * 2_330.0 * t).sin()
                    + 0.12 * (TAU * 530.0 * t).sin()
            } else {
                0.0
            };
        let fj = if t < 0.75 { 750.0 } else { 1_350.0 };
        jump_phase += TAU * fj / fs_nlp;
        sig_jump[i] = bg + 0.40 * jump_phase.sin();
        sig_chaos[i] = bg
            + if active {
                0.35 * rng.next_gaussian()
            } else {
                0.0
            };
        sig_bp[i] = bg;
    }
    let mut bp_pos = (0.35 * fs_nlp) as usize;
    while bp_pos + 16 < (0.95 * fs_nlp) as usize {
        for d in 0..12usize {
            let env = (-0.5 * ((d as f64 - 5.0) / 2.0).powi(2)).exp();
            sig_bp[bp_pos + d] += 0.65 * env * (TAU * 2_800.0 * d as f64 / fs_nlp).cos();
        }
        bp_pos += 53;
    }
    let nlp_sub = run_nonlinear_detector(&sig_sub, fs_nlp, &nlp_cfg);
    let nlp_biph = run_nonlinear_detector(&sig_biph, fs_nlp, &nlp_cfg);
    let nlp_jump = run_nonlinear_detector(&sig_jump, fs_nlp, &nlp_cfg);
    let nlp_chaos = run_nonlinear_detector(&sig_chaos, fs_nlp, &nlp_cfg);
    let nlp_bp = run_nonlinear_detector(&sig_bp, fs_nlp, &nlp_cfg);
    let nlp_null_sine = run_nonlinear_detector(&sig_clean_sine, fs_nlp, &nlp_cfg);
    let nlp_null_noise = run_nonlinear_detector(&sig_gauss, fs_nlp, &nlp_cfg);
    let nlp_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3.9 HPSS Separation
    let t0 = Instant::now();
    let fs_hpss = 16_000.0_f64;
    let n_hpss = 16_000usize;
    let mut hpss_mix = vec![0.0_f64; n_hpss];
    let mut hpss_tone_ref = vec![0.0_f64; n_hpss];
    let mut hpss_click_ref = vec![0.0_f64; n_hpss];
    for i in 0..n_hpss {
        let t = i as f64 / fs_hpss;
        let tone = 0.4 * (TAU * 1_200.0 * t).sin() + 0.25 * (TAU * 2_400.0 * t).sin();
        hpss_tone_ref[i] = tone;
        hpss_mix[i] += tone;
    }
    for k in 1..10usize {
        let c = k * 1_600;
        for d in -3isize..=3 {
            let idx = (c as isize + d) as usize;
            let v =
                0.9 * (-0.5 * (d as f64 / 1.2).powi(2)).exp() * if d % 2 == 0 { 1.0 } else { -1.0 };
            hpss_click_ref[idx] += v;
            hpss_mix[idx] += v;
        }
    }
    let hpss_h = separate_hpss(&hpss_mix, 512, 128, HpssMode::Harmonic);
    let hpss_p = separate_hpss(&hpss_mix, 512, 128, HpssMode::Percussive);
    let hpss_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3.10 Live f0/HNR YIN
    let t0 = Instant::now();
    let fs_yin = 16_000.0_f64;
    let n_yin = 16_000usize;
    let mut ph_acc = 0.0_f64;
    let mut yin_sig = Vec::with_capacity(n_yin);
    for i in 0..n_yin {
        let t = i as f64 / fs_yin;
        let f_inst = 440.0 + 30.0 * (TAU * 2.0 * t).sin();
        ph_acc += TAU * f_inst / fs_yin;
        let clean = 0.55 * ph_acc.sin() + 0.25 * (2.0 * ph_acc).sin() + 0.12 * (3.0 * ph_acc).sin();
        yin_sig.push(clean + 0.02 * rng.next_gaussian());
    }
    let pitch_res = compute_pitch_contour(&yin_sig, fs_yin, 100.0, 1200.0);
    let yin_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3.11 Morlet Wavelet CWT & Cepstrogram / Power Cepstrum
    let t0 = Instant::now();
    let fs_cw = 8_000.0_f64;
    let n_cw = 2048usize;
    let cwt_sig: Vec<f64> = (0..n_cw)
        .map(|i| 0.6 * (TAU * 1_000.0 * (i as f64 / fs_cw)).sin())
        .collect();
    let cwt_res = compute_morlet_scalogram(
        &cwt_sig,
        fs_cw,
        &WaveletConfig {
            f_min_hz: 200.0,
            f_max_hz: 3_000.0,
            num_voices: 40,
            omega0: 6.0,
            time_stride: 32,
        },
    )
    .expect("cwt");

    let fs_cep = 16_000.0_f64;
    let n_cep = 2048usize;
    let echo_lag = 64usize; // 4.0 ms @ 16 kHz
    let base_pulse: Vec<f64> = (0..n_cep).map(|_| rng.next_gaussian()).collect();
    let mut cep_sig = vec![0.0_f64; n_cep];
    for i in 0..n_cep {
        cep_sig[i] = base_pulse[i]
            + if i >= echo_lag {
                0.65 * base_pulse[i - echo_lag]
            } else {
                0.0
            };
    }
    let pcep_vals = compute_power_cepstrum(&cep_sig, n_cep);
    let pcep_q_ms: Vec<f64> = (0..pcep_vals.len())
        .map(|k| (k as f64 / fs_cep) * 1000.0)
        .collect();
    let cepstro = compute_cepstrogram(
        &cep_sig,
        fs_cep,
        &CepstrogramConfig {
            nfft: 512,
            overlap_pct: 50.0,
            min_quefrency_ms: 0.5,
            max_quefrency_ms: 10.0,
        },
    )
    .expect("cepstro");
    let cwt_cep_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3.12 Wiener Spectral Gating Denoiser
    let t0 = Instant::now();
    let fs_wn = 16_000.0_f64;
    let n_wn = 32_000usize;
    let wn_clean: Vec<f64> = (0..n_wn)
        .map(|i| {
            let t = i as f64 / fs_wn;
            if (0.8..=1.5).contains(&t) {
                0.80 * (TAU * 1_500.0 * t).sin()
            } else {
                0.0
            }
        })
        .collect();
    let wn_noisy: Vec<f64> = wn_clean
        .iter()
        .map(|&s| s + 0.14 * rng.next_gaussian())
        .collect();
    let wn_cfg = DenoiseConfig {
        oversubtraction: 3.0,
        noise_percentile: 0.35,
        ..DenoiseConfig::default()
    };
    let wn_denoised = spectral_gate_wiener(&wn_noisy, fs_wn, &wn_cfg);
    let wiener_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3.13 Specialized Marine & Terrestrial Suite (8 checks)
    let t0 = Instant::now();
    // (a) Sperm Whale IPI (exact 4.5 ms -> ~13.9 m)
    let fs_sp = 48_000.0_f64;
    let ipi_samps = (0.0045 * fs_sp).round() as usize; // 216 samples = 4.50 ms
    let mut sperm_clicks: Vec<Vec<f64>> = Vec::with_capacity(4);
    for _ in 0..4usize {
        let mut clip = vec![0.0_f64; 1024];
        for (p_idx, amp) in [1.0_f64, 0.58, 0.32].iter().enumerate() {
            let p0 = 120 + p_idx * ipi_samps;
            for d in -18isize..=18 {
                let idx = (p0 as isize + d) as usize;
                let env = (-0.5 * (d as f64 / 5.0).powi(2)).exp();
                clip[idx] += amp * env * (TAU * 4_500.0 * d as f64 / fs_sp).cos();
            }
        }
        sperm_clicks.push(clip);
    }
    let sperm_res = estimate_sperm_whale_ipi(&sperm_clicks, fs_sp);

    // (b) CavitationTiltFilter & Impulse Veto
    let fs_sh = 96_000.0_f64;
    let mut tilt_buf: Vec<f64> = (0..19_200).map(|_| rng.next_gaussian() * 0.002).collect();
    let mut shrimp_wave = vec![0.0_f64; 512];
    for d in -200isize..=200 {
        let t = d as f64 / fs_sh;
        let env = (-0.5 * (t / 0.00018).powi(2)).exp();
        let sh_v = env * (1.4 * (TAU * 5_000.0 * t).cos() + 0.12 * (TAU * 28_000.0 * t).cos());
        let dl_v = env * (0.03 * (TAU * 5_000.0 * t).cos() + 1.2 * (TAU * 32_000.0 * t).cos());
        tilt_buf[(4_800 + d) as usize] += sh_v; // t = 0.05 s
        tilt_buf[(14_400 + d) as usize] += dl_v; // t = 0.15 s
        shrimp_wave[(256 + d) as usize] = sh_v;
    }
    let ctf = CavitationTiltFilter::new(&tilt_buf, fs_sh);
    let tilt_shrimp_vetoed = ctf.is_shrimp_cavitation(0.05);
    let tilt_dolphin_vetoed = ctf.is_shrimp_cavitation(0.15);

    let mut veto_sig: Vec<f64> = (0..48_000).map(|_| rng.next_gaussian() * 0.005).collect();
    for k in 0..6usize {
        let c = 4_000 + k * 7_000;
        for d in -40isize..=40 {
            let t = d as f64 / fs_sh;
            let env = (-0.5 * (t / 0.00015).powi(2)).exp();
            veto_sig[(c as isize + d) as usize] += 1.5 * env * (TAU * 5_000.0 * t).cos();
        }
    }
    let veto_res = detect_and_mask_impulses(&veto_sig, fs_sh, &VetoConfig::default());

    // (c) Fin Whale 20 Hz (LTSA), Airgun, Ship (LTSA), Fish Chorus (waveform), VAD, XCorr
    let fs_lf = 200.0_f64;
    let n_lf = (fs_lf * 36.0) as usize;
    let mut fin_sig: Vec<f64> = (0..n_lf).map(|_| rng.next_gaussian() * 0.01).collect();
    let fin_noise: Vec<f64> = (0..n_lf).map(|_| rng.next_gaussian() * 0.01).collect();
    for (idx, slot) in fin_sig
        .iter_mut()
        .enumerate()
        .take((26.0 * fs_lf) as usize)
        .skip((6.0 * fs_lf) as usize)
    {
        *slot += 0.35 * (TAU * 21.0 * (idx as f64 / fs_lf)).sin();
    }
    let fin_lcfg = LtsaConfig {
        tave_sec: 2.0,
        nfft: 200,
        detrend_mean: true,
        window: WindowKind::HannSymmetric,
    };
    let fin_ltsa = compute_ltsa_columns(
        &fin_sig,
        fs_lf,
        &fin_lcfg,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("fin_ltsa");
    let fin_nltsa = compute_ltsa_columns(
        &fin_noise,
        fs_lf,
        &fin_lcfg,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("fin_nltsa");
    let fin_res = run_fin_whale_index(&fin_ltsa, &FinWhaleConfig::default());
    let fin_null = run_fin_whale_index(&fin_nltsa, &FinWhaleConfig::default());

    let fs_ag = 500.0_f64;
    let n_ag = (fs_ag * 45.0) as usize;
    let mut ag_sig: Vec<f64> = (0..n_ag).map(|_| rng.next_gaussian() * 0.005).collect();
    let ag_noise: Vec<f64> = (0..n_ag).map(|_| rng.next_gaussian() * 0.005).collect();
    for k in 0..4usize {
        let c = ((5.0 + k as f64 * 10.0) * fs_ag) as usize;
        for d in 0..120usize {
            let t = d as f64 / fs_ag;
            ag_sig[c + d] += 0.9 * (-t * 14.0).exp() * (TAU * 55.0 * t).sin();
        }
    }
    let ag_ev = run_airgun_detector(&ag_sig, fs_ag, &AirgunConfig::default()).unwrap_or_default();
    let ag_null =
        run_airgun_detector(&ag_noise, fs_ag, &AirgunConfig::default()).unwrap_or_default();

    let fs_ship = 2_000.0_f64;
    let n_ship = (fs_ship * 40.0) as usize;
    let mut ship_sig: Vec<f64> = (0..n_ship).map(|_| rng.next_gaussian() * 0.01).collect();
    let ship_noise: Vec<f64> = (0..n_ship).map(|_| rng.next_gaussian() * 0.01).collect();
    for (idx, slot) in ship_sig
        .iter_mut()
        .enumerate()
        .take((30.0 * fs_ship) as usize)
        .skip((10.0 * fs_ship) as usize)
    {
        let t = idx as f64 / fs_ship;
        *slot += 0.25 * (TAU * 85.0 * t).sin()
            + 0.25 * (TAU * 140.0 * t).sin()
            + 0.20 * (TAU * 210.0 * t).sin();
    }
    let ship_lcfg = LtsaConfig {
        tave_sec: 2.0,
        nfft: 1024,
        detrend_mean: true,
        window: WindowKind::HannSymmetric,
    };
    let ship_ltsa = compute_ltsa_columns(
        &ship_sig,
        fs_ship,
        &ship_lcfg,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("ship_ltsa");
    let ship_nltsa = compute_ltsa_columns(
        &ship_noise,
        fs_ship,
        &ship_lcfg,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("ship_nltsa");
    let ship_cfg = ShipDetectorConfig {
        min_duration_sec: 6.0,
        ..ShipDetectorConfig::default()
    };
    let ship_ev = run_ship_detector(&ship_ltsa, &ship_cfg);
    let ship_null = run_ship_detector(&ship_nltsa, &ship_cfg);

    let fs_fc = 4_000.0_f64;
    let n_fc = (fs_fc * 16.0) as usize;
    let mut fc_sig: Vec<f64> = (0..n_fc).map(|_| rng.next_gaussian() * 0.01).collect();
    let fc_noise: Vec<f64> = (0..n_fc).map(|_| rng.next_gaussian() * 0.01).collect();
    for (idx, slot) in fc_sig
        .iter_mut()
        .enumerate()
        .take((12.0 * fs_fc) as usize)
        .skip((4.0 * fs_fc) as usize)
    {
        let t = idx as f64 / fs_fc;
        *slot += 0.25 * (TAU * 600.0 * t).sin() + 0.22 * (TAU * 850.0 * t).sin();
    }
    let fc_cfg = FishChorusConfig {
        min_bout_sec: 3.0,
        ..FishChorusConfig::default()
    };
    let fc_res = run_fish_chorus_detector(&fc_sig, fs_fc, &fc_cfg);
    let fc_null = run_fish_chorus_detector(&fc_noise, fs_fc, &fc_cfg);

    let vad_ev = run_vad_segmenter(&gb_sig, fs_gb, &VadConfig::default());
    let vad_null = run_vad_segmenter(&gb_noise, fs_gb, &VadConfig::default());

    let t_col0 = gb_spec.times_sec.partition_point(|&t| t < 1.1);
    let f_row0 = gb_spec.freqs_hz.partition_point(|&f| f < 400.0);
    let t_len = 8usize.min(gb_spec.ntime.saturating_sub(t_col0));
    let f_len = 12usize.min(gb_spec.nfreq.saturating_sub(f_row0));
    let mut tpl_flat = Vec::with_capacity(t_len * f_len);
    for dt in 0..t_len {
        for df in 0..f_len {
            tpl_flat.push(gb_spec.psd_db_f32[(t_col0 + dt) * gb_spec.nfreq + (f_row0 + df)]);
        }
    }
    let xc_cfg = TemplateMatchConfig {
        min_score: 0.65,
        min_separation_sec: 1.0,
        label: "ProbeTpl".into(),
    };
    let xcorr_ev = run_template_match(&gb_spec, f_row0, t_len, f_len, &tpl_flat, &xc_cfg);
    let xcorr_null = run_template_match(&gb_noise_spec, f_row0, t_len, f_len, &tpl_flat, &xc_cfg);
    let spec_suite_ms = t0.elapsed().as_secs_f64() * 1000.0;

    json!({
        "mht_click_train": {
            "result": mht_res,
            "runtime_ms": mht_ms,
        },
        "matched_template": {
            "tpl_a": tpl_a,
            "tpl_b": tpl_b,
            "probe_wave": probe_click_wave,
            "match_a": match_a,
            "match_b": match_b,
            "classified": mt_classified,
            "runtime_ms": mt_ms,
        },
        "wmd_4stage_crossing": {
            "spec_nfreq": w_spec.nfreq,
            "spec_ntime": w_spec.ntime,
            "k_lo": k_lo_w,
            "k_hi": k_hi_w,
            "raw_db": w_spec.psd_db_f32,
            "denoised_4stage": denoised_4s,
            "contours_count": wmd_contours.len(),
            "contours": wmd_contours.iter().map(|c| json!({
                "start_sec": c.event.start_sec,
                "end_sec": c.event.end_sec,
                "start_freq_hz": c.start_freq_hz,
                "end_freq_hz": c.end_freq_hz,
                "slope": c.mean_slope_hz_per_sec,
            })).collect::<Vec<_>>(),
            "runtime_ms": wmd_ms,
        },
        "gpl_bled": {
            "gpl_events": gpl_ev,
            "gpl_null_count": gpl_null.len(),
            "bled_events": bled_ev,
            "bled_null_count": bled_null.len(),
            "runtime_ms": gpl_bled_ms,
        },
        "spwvd": {
            "signal": spwvd_sig,
            "sr": sr_sp,
            "config": spwvd_cfg,
            "result": spwvd_res,
            "runtime_ms": spwvd_ms,
        },
        "mel_librosa": {
            "fs": fs_mel,
            "nfft": 512,
            "n_mels": 32,
            "f_min": 100.0,
            "f_max": 7500.0,
            "nfreq": mel_spec.nfreq,
            "ntime": mel_spec.ntime,
            "freqs_hz": mel_spec.freqs_hz,
            "psd_linear": mel_spec.psd_linear,
            "mel_db": mel_db,
            "runtime_ms": mel_ms,
        },
        "zero_phase_fft_filter": {
            "fs": fs_fft,
            "knots": fft_knots,
            "impulse_out": fft_imp_out,
            "mix_in": fft_mix,
            "mix_out": fft_mix_out,
            "runtime_ms": fft_filt_ms,
        },
        "nonlinear_nlp": {
            "subharmonics": nlp_sub.events.iter().map(|e| e.kind.label()).collect::<Vec<_>>(),
            "biphonation": nlp_biph.events.iter().map(|e| e.kind.label()).collect::<Vec<_>>(),
            "freq_jump": nlp_jump.events.iter().map(|e| e.kind.label()).collect::<Vec<_>>(),
            "chaos": nlp_chaos.events.iter().map(|e| e.kind.label()).collect::<Vec<_>>(),
            "burst_pulse": nlp_bp.events.iter().map(|e| e.kind.label()).collect::<Vec<_>>(),
            "null_sine_count": nlp_null_sine.events.len(),
            "null_noise_count": nlp_null_noise.events.len(),
            "runtime_ms": nlp_ms,
        },
        "hpss": {
            "mix": hpss_mix,
            "tone_ref": hpss_tone_ref,
            "click_ref": hpss_click_ref,
            "harmonic": hpss_h,
            "percussive": hpss_p,
            "runtime_ms": hpss_ms,
        },
        "pitch_yin_hnr": {
            "fs": fs_yin,
            "signal": yin_sig,
            "result": pitch_res,
            "runtime_ms": yin_ms,
        },
        "cwt_cepstrogram": {
            "cwt_freqs": cwt_res.freqs_hz,
            "cwt_nfreq": cwt_res.nfreq,
            "cwt_ntime": cwt_res.ntime,
            "cwt_mag_db": cwt_res.magnitude_db_f32,
            "cep_fs": fs_cep,
            "cep_sig": cep_sig,
            "power_cepstrum_q_ms": pcep_q_ms,
            "power_cepstrum_vals": pcep_vals,
            "cepstro_nquef": cepstro.nquef,
            "cepstro_ntime": cepstro.ntime,
            "runtime_ms": cwt_cep_ms,
        },
        "wiener_denoise": {
            "clean": wn_clean,
            "noisy": wn_noisy,
            "denoised": wn_denoised,
            "runtime_ms": wiener_ms,
        },
        "specialized_suite": {
            "sperm_res": sperm_res,
            "shrimp_wave": shrimp_wave,
            "shrimp_fs": fs_sh,
            "tilt_shrimp_vetoed": tilt_shrimp_vetoed,
            "tilt_dolphin_vetoed": tilt_dolphin_vetoed,
            "veto_count": veto_res.impulses_blanked,
            "fin_events": fin_res.bouts.len(),
            "fin_null": fin_null.bouts.len(),
            "airgun_events": ag_ev.len(),
            "airgun_null": ag_null.len(),
            "ship_events": ship_ev.len(),
            "ship_null": ship_null.len(),
            "fish_events": fc_res.bouts.len(),
            "fish_null": fc_null.bouts.len(),
            "vad_events": vad_ev.len(),
            "vad_null": vad_null.len(),
            "xcorr_events": xcorr_ev.len(),
            "xcorr_null": xcorr_null.len(),
            "runtime_ms": spec_suite_ms,
        },
    })
}

fn domain4_io_probes(
    out_dir: &Path,
    wav_pcm16_in: Option<&Path>,
    wav_f32_in: Option<&Path>,
) -> Value {
    let anchor = Utc.with_ymd_and_hms(2027, 1, 15, 0, 0, 0).unwrap();

    // 4.1 MATLAB Level-5 TPWS1.mat
    let t0 = Instant::now();
    let tpws = TpwsPayload {
        mtt: vec![
            [739_000.125, 739_000.125_1],
            [739_000.250, 739_000.250_2],
            [739_000.500, 739_000.500_3],
        ],
        mpp: vec![128.5, 134.25, 121.75],
        msn: vec![
            vec![0.0, 0.5, -0.5, 0.25],
            vec![0.1, -0.4, 0.8, -0.2],
            vec![-0.2, 0.3, 0.6, -0.7],
        ],
        msp: vec![
            vec![85.0, 92.5, 110.25],
            vec![88.0, 96.0, 115.5],
            vec![82.5, 90.0, 108.0],
        ],
        f_khz: vec![10.0, 25.0, 40.0],
        noise_msp: vec![vec![70.0, 71.5, 72.0]],
    };
    let tpws_path = out_dir.join("tpws1.mat");
    export_tpws_mat(&tpws, &tpws_path).expect("export tpws1.mat");
    let tpws_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 4.2 Tethys XML (>100k multi-part)
    let t0 = Instant::now();
    let mut tethys_recs = Vec::with_capacity(105_000);
    for i in 0..105_000usize {
        tethys_recs.push(SelectionRecord {
            id: (i + 1) as i64,
            deployment_id: "PROBE_DEP_01".into(),
            source_file: "probe.wav".into(),
            channel: 1,
            begin_time_sec: (i as f64) * 0.01,
            end_time_sec: (i as f64) * 0.01 + 0.005,
            low_freq_hz: 15_000.0,
            high_freq_hz: 42_000.0,
            peak_freq_hz: Some(32_000.0),
            spl_rms_db: Some(128.0),
            confidence: 0.92,
            label: if i % 2 == 0 {
                "Tursiops truncatus".into()
            } else {
                "Ziphius cavirostris".into()
            },
            detector_source: "SPICE".into(),
            review_status: ReviewStatus::Confirmed,
            notes: String::new(),
            created_utc: anchor,
        });
    }
    let tethys_base = out_dir.join("tethys_multi.xml");
    let tethys_parts = export_tethys_xml_chunked(
        &tethys_recs,
        "PROBE_DEP_01",
        Some(anchor),
        &tethys_base,
        100_000,
    )
    .expect("export tethys chunked");
    let tethys_part_names: Vec<String> = tethys_parts
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let tethys_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 4.3 PAMGuard .pgdf binary fixtures
    let t0 = Instant::now();
    let click_pgdf = write_pgdf_click_fixture(6);
    let whistle_pgdf = write_pgdf_whistle_fixture(6);
    std::fs::write(out_dir.join("clicks.pgdf"), &click_pgdf).expect("write clicks.pgdf");
    std::fs::write(out_dir.join("whistles.pgdf"), &whistle_pgdf).expect("write whistles.pgdf");
    let parsed_clicks = parse_pgdf_bytes(&click_pgdf, Some(96_000)).expect("parse clicks.pgdf");
    let parsed_whistles =
        parse_pgdf_bytes(&whistle_pgdf, Some(96_000)).expect("parse whistles.pgdf");
    let pgdf_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 4.4 Raven TSV round-trip + external WAV read parity
    let t0 = Instant::now();
    let raven_recs = vec![
        SelectionRecord {
            id: 1,
            deployment_id: "PROBE_DEP_01".into(),
            source_file: "probe.wav".into(),
            channel: 1,
            begin_time_sec: 1.25,
            end_time_sec: 2.75,
            low_freq_hz: 450.0,
            high_freq_hz: 1_250.0,
            peak_freq_hz: Some(820.0),
            spl_rms_db: Some(112.5),
            confidence: 0.91,
            label: "Baleen_Call".into(),
            detector_source: "BLED".into(),
            review_status: ReviewStatus::Confirmed,
            notes: "Probe_1".into(),
            created_utc: anchor,
        },
        SelectionRecord {
            id: 2,
            deployment_id: "PROBE_DEP_01".into(),
            source_file: "probe.wav".into(),
            channel: 1,
            begin_time_sec: 4.50,
            end_time_sec: 5.10,
            low_freq_hz: 6_200.0,
            high_freq_hz: 14_800.0,
            peak_freq_hz: Some(10_400.0),
            spl_rms_db: Some(118.0),
            confidence: 0.96,
            label: "Delphinid_Whistle".into(),
            detector_source: "WhistleMoan".into(),
            review_status: ReviewStatus::Unreviewed,
            notes: "Probe_2".into(),
            created_utc: anchor,
        },
    ];
    let raven_path = out_dir.join("raven.tsv");
    export_raven_tsv(&raven_recs, &raven_path).expect("export raven.tsv");
    let raven_rt =
        import_raven_tsv(&raven_path, "PROBE_DEP_01", "probe.wav").expect("import raven.tsv");

    let log = DiagnosticLog::new();
    let pcm16_read = wav_pcm16_in.map(|p| {
        let src = UniversalAudioSource::open(p, &log).expect("open pcm16");
        src.read_channel_page(0, 0, src.meta.total_frames as usize)
            .expect("read pcm16")
    });
    let f32_read = wav_f32_in.map(|p| {
        let src = UniversalAudioSource::open(p, &log).expect("open f32");
        src.read_channel_page(0, 0, src.meta.total_frames as usize)
            .expect("read f32")
    });
    let io_ms = t0.elapsed().as_secs_f64() * 1000.0;

    json!({
        "tpws": {
            "payload": tpws,
            "runtime_ms": tpws_ms,
        },
        "tethys": {
            "part_files": tethys_part_names,
            "total_records": 105_000,
            "runtime_ms": tethys_ms,
        },
        "pgdf": {
            "parsed_clicks": parsed_clicks,
            "parsed_whistles": parsed_whistles,
            "runtime_ms": pgdf_ms,
        },
        "raven_wav": {
            "exported": raven_recs,
            "reimported": raven_rt,
            "pcm16_samples": pcm16_read,
            "f32_samples": f32_read,
            "runtime_ms": io_ms,
        },
    })
}

fn domain5_surface_probes(out_dir: &Path) -> Value {
    let t0 = Instant::now();
    let mut rng = Lcg(0x50AF_ACE5);
    let fs = 16_000.0_f64;
    let n = (fs * 4.0) as usize;
    let mut sig: Vec<f64> = (0..n).map(|_| rng.next_gaussian() * 0.015).collect();
    for &(t_s, dur) in &[(0.8_f64, 0.7_f64), (2.4_f64, 0.7_f64)] {
        for (idx, slot) in sig
            .iter_mut()
            .enumerate()
            .take(((t_s + dur) * fs) as usize)
            .skip((t_s * fs) as usize)
        {
            let t = idx as f64 / fs - t_s;
            let env = (PI * t / dur).sin();
            *slot += 0.35 * env * (TAU * 2_200.0 * t).sin();
        }
    }
    write_wav_pcm16(&out_dir.join("cli_probe.wav"), fs as u32, &sig);

    // Match the Flowchart DAG ZeroPhaseFftFilter transition knots
    let nyq = 0.5 * fs;
    let stop_gain = 10.0_f64.powf(-60.0 / 20.0);
    let bw = (3_000.0_f64 - 1_500.0).max(50.0);
    let trans = (bw * 0.15).clamp(20.0, 400.0);
    let knots = vec![
        (0.0, stop_gain),
        ((1_500.0 - trans).max(0.0), stop_gain),
        (1_500.0, 1.0),
        (3_000.0, 1.0),
        ((3_000.0 + trans).min(nyq), stop_gain),
        (nyq, stop_gain),
    ];
    let filtered = fft_filter_zero_phase(&sig, fs, &knots).expect("direct fft filter");
    let scfg = SpectrogramConfig {
        nfft: 512,
        overlap_pct: 50.0,
        window: WindowKind::HannSymmetric,
        detrend_mean: true,
        window_len: None,
    };
    let direct_spec = compute_spectrogram(
        &filtered,
        fs,
        &scfg,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("direct spec");
    let direct_bled = run_bled(
        &direct_spec,
        &BledConfig {
            low_freq_hz: 1_500.0,
            high_freq_hz: 3_000.0,
            snr_threshold_db: 7.0,
            label: "DAG_BLED".into(),
            ..BledConfig::default()
        },
    );
    let direct_raw_spec = compute_spectrogram(
        &sig,
        fs,
        &SpectrogramConfig {
            nfft: 1024,
            overlap_pct: 50.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("direct raw spec");
    let direct_cli_bled = run_bled(
        &direct_raw_spec,
        &BledConfig {
            low_freq_hz: 1_500.0,
            high_freq_hz: 3_000.0,
            snr_threshold_db: 7.0,
            ..BledConfig::default()
        },
    );
    let direct_mel = compute_mel_spectrogram(&direct_spec, 32, 200.0, 7500.0);

    // Equivalent Flowchart DAG execution
    let mut g = FlowGraph::new("ProbeDAG");
    let n_in = g.add_node("Audio", FlowNodeKind::AudioInput, [0.0, 0.0]);
    let n_fft = g.add_node(
        "FFT",
        FlowNodeKind::ZeroPhaseFftFilter {
            low_hz: 1_500.0,
            high_hz: 3_000.0,
            stopband_db: -60.0,
        },
        [100.0, 0.0],
    );
    let n_sp = g.add_node(
        "Spec",
        FlowNodeKind::Spectrogram {
            nfft: 512,
            overlap_pct: 50.0,
        },
        [200.0, 0.0],
    );
    let n_bl = g.add_node(
        "BLED",
        FlowNodeKind::BledDetector {
            low_hz: 1_500.0,
            high_hz: 3_000.0,
            snr_db: 7.0,
            label: "DAG_BLED".into(),
        },
        [300.0, 0.0],
    );
    let n_mel = g.add_node(
        "Mel",
        FlowNodeKind::MelSpectrogram {
            n_mels: 32,
            f_min_hz: 200.0,
            f_max_hz: 7500.0,
            use_pcen: false,
        },
        [300.0, 100.0],
    );
    let n_sink = g.add_node("Sink", FlowNodeKind::SelectionSink, [400.0, 0.0]);
    g.connect(n_in, n_fft);
    g.connect(n_fft, n_sp);
    g.connect(n_sp, n_bl);
    g.connect(n_sp, n_mel);
    g.connect(n_bl, n_sink);
    let dag_res = g.execute(&sig, None, fs, None).expect("dag execute");
    let dag_ms = t0.elapsed().as_secs_f64() * 1000.0;

    json!({
        "flowchart_dag": {
            "direct_bled": direct_bled,
            "dag_events": dag_res.detections,
            "dag_node_reports": dag_res.node_reports,
            "direct_mel_len": direct_mel.len(),
            "runtime_ms": dag_ms,
        },
        "cli_core": {
            "direct_cli_bled": direct_cli_bled,
            "fs": fs,
        },
    })
}

fn domain6_literature_benchmarks() -> Value {
    let mut rng = Lcg(0xCAFE_BEEF);

    // 6.1 (#37) Welch (1967), ISO 18405:2017 & Merchant et al. (2015) Median-Welch chi^2 bias
    let t0 = Instant::now();
    let fs_w = 16_384.0_f64;
    let n_w = 16_384usize;
    let sig_w: Vec<f64> = (0..n_w)
        .map(|i| {
            let t = i as f64 / fs_w;
            0.5 * (TAU * 1024.0 * t).sin() + 0.25 * (TAU * 3072.0 * t).sin()
        })
        .collect();
    let wcfg = SpectrogramConfig {
        nfft: 1024,
        overlap_pct: 50.0,
        window: WindowKind::HannSymmetric,
        detrend_mean: false,
        window_len: None,
    };
    let welch_mean = compute_welch_psd(
        &sig_w,
        fs_w,
        &wcfg,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("welch mean");
    let sel_m = compute_selection_metrics(
        &sig_w,
        fs_w,
        &wcfg,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("iso18405 metrics");
    let noise_w: Vec<f64> = (0..65_536).map(|_| rng.next_gaussian()).collect();
    let welch_med = compute_welch_psd_with_mode(
        &noise_w,
        fs_w,
        &SpectrogramConfig {
            nfft: 512,
            overlap_pct: 0.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: false,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
        WelchAveraging::RobustMedian,
    )
    .expect("welch median");
    let welch_mean_noise = compute_welch_psd_with_mode(
        &noise_w,
        fs_w,
        &SpectrogramConfig {
            nfft: 512,
            overlap_pct: 0.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: false,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
        WelchAveraging::Mean,
    )
    .expect("welch mean noise");
    let chi2_2_m128 = median_bias_chi2_2(128);
    let chi2_2_asymp = median_bias_chi2_2(100_000);
    let chi2_1_asymp = median_bias_chi2_1(100_000);
    let welch_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 6.2 (#38) Martin et al. (2021) Hybrid Millidecade Spectra (HMS) & IEC 61260-1 Decidecades
    let t0 = Instant::now();
    let n_bins_hms = 4001usize; // 0..4000 Hz at 1 Hz df
    let freqs_hms: Vec<f64> = (0..n_bins_hms).map(|k| k as f64).collect();
    let flat_psd_db: Vec<f64> = vec![60.0; n_bins_hms]; // constant 1e6 linear PSD/Hz
    let hms_bins = compute_hybrid_millidecades(&freqs_hms, &flat_psd_db);
    let dec_bins = compute_decidecade_bands(&freqs_hms, &flat_psd_db);
    let hms_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 6.3 (#39) Wang et al. (2017) & Lostanlen et al. (2019) PCEN
    let t0 = Instant::now();
    let pcen_nt = 32usize;
    let pcen_nf = 24usize;
    let pcen_sr = 16_000.0_f64;
    let pcen_hop = 256usize;
    let mut pcen_in = vec![0.0_f64; pcen_nt * pcen_nf];
    for t in 0..pcen_nt {
        for f in 0..pcen_nf {
            let bg = 0.25 + 0.05 * (f as f64 / pcen_nf as f64);
            let burst = if (12..=15).contains(&t) && (8..=12).contains(&f) {
                3.5
            } else {
                0.0
            };
            pcen_in[t * pcen_nf + f] = bg + burst;
        }
    }
    let pcen_cfg = PcenConfig::default();
    let pcen_out = compute_pcen_matrix(&pcen_in, pcen_nt, pcen_nf, pcen_sr, pcen_hop, &pcen_cfg);
    let pcen_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 6.4 (#40) Ecoacoustic Indices (Pieretti 2011 ACI, Villanueva-Rivera 2011 ADI/AEI, Boelman 2007 BI, Kasten 2012 NDSI)
    let t0 = Instant::now();
    let fs_eco = 22_050.0_f64;
    let n_eco = (fs_eco * 2.0) as usize;
    let mut eco_sig = vec![0.0_f64; n_eco];
    for (i, slot) in eco_sig.iter_mut().enumerate() {
        let t = i as f64 / fs_eco;
        // Modulated biophony (3.5 kHz & 5.2 kHz pulses) + quiet anthrophony (1.4 kHz hum)
        let mod_env = 0.5 + 0.5 * (TAU * 6.0 * t).sin();
        *slot = 0.04 * (TAU * 1_400.0 * t).sin()
            + 0.35 * mod_env * (TAU * 3_500.0 * t).sin()
            + 0.28 * (0.5 + 0.5 * (TAU * 9.0 * t).cos()) * (TAU * 5_200.0 * t).sin()
            + rng.next_gaussian() * 0.005;
    }
    let eco_spec = compute_spectrogram(
        &eco_sig,
        fs_eco,
        &SpectrogramConfig {
            nfft: 512,
            overlap_pct: 50.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("eco spec");
    let eco_idx =
        compute_ecoacoustic_indices(&eco_spec, (1000.0, 2000.0), (2000.0, 8000.0), -50.0, 10);
    let eco_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 6.5 (#41) Frasier et al. (2017) SPICE Click Detector & Au (1993) Click Biometrics
    let t0 = Instant::now();
    let fs_sp = 192_000.0_f64;
    let n_sp = (fs_sp * 0.5) as usize;
    let mut sp_sig: Vec<f64> = (0..n_sp).map(|_| rng.next_gaussian() * 1e-4).collect();
    let sp_click_times = [0.10_f64, 0.20, 0.30, 0.40];
    for &tc in &sp_click_times {
        let c_idx = (tc * fs_sp) as i32;
        for d in -48i32..=48 {
            let k = c_idx + d;
            if k >= 0 && (k as usize) < n_sp {
                let dt = d as f64 / fs_sp;
                let env = (-0.5 * (dt / 0.000045).powi(2)).exp();
                sp_sig[k as usize] += 0.35 * env * (TAU * 42_000.0 * dt).cos();
            }
        }
    }
    let sp_cfg = SpiceBatchConfig {
        threshold_mode: SpiceThresholdMode::SnrDb,
        snr_threshold_db: 12.0,
        bp_low_hz: 10_000.0,
        bp_high_hz: 90_000.0,
        rm_loner_clicks: false,
        rm_echos: false,
        ..SpiceBatchConfig::default()
    };
    let sp_out = run_spice_batch_detector(
        &sp_sig,
        fs_sp,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
        &sp_cfg,
    )
    .expect("spice batch");
    let au_metrics = sp_out.clicks.first().map(|c| {
        compute_au_click_metrics(&c.msn_waveform, fs_sp, &sp_out.f_khz, &c.msp_spectrum_db)
    });
    let sp_first_wave = sp_out
        .clicks
        .first()
        .map(|c| c.msn_waveform.clone())
        .unwrap_or_default();
    let sp_first_spec = sp_out
        .clicks
        .first()
        .map(|c| c.msp_spectrum_db.clone())
        .unwrap_or_default();
    let spice_au_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 6.6 (#42) Au & Banks (1998), Versluis et al. (2000) & Lillis et al. (2017) Shrimp Cavitation Veto
    let t0 = Instant::now();
    let fs_rv = 96_000.0_f64;
    let n_rv = (fs_rv * 1.5) as usize;
    let mut rv_gauss: Vec<f64> = (0..n_rv).map(|_| rng.next_gaussian() * 0.01).collect();
    let mut rv_reef = rv_gauss.clone();
    // Inject 20 broadband 2-40 kHz snapping-shrimp cavitation impulses
    for idx in 0..20usize {
        let tc = 0.06 + idx as f64 * 0.068;
        let c = (tc * fs_rv) as i32;
        for d in -40i32..=40 {
            let k = c + d;
            if k >= 0 && (k as usize) < n_rv {
                let dt = d as f64 / fs_rv;
                let env = (-0.5 * (dt / 0.00009).powi(2)).exp();
                // Broadband LF-dominant cavitation (4.5 kHz + 8 kHz + 24 kHz)
                let snap = 0.45
                    * env
                    * ((TAU * 4_500.0 * dt).cos()
                        + 0.7 * (TAU * 8_500.0 * dt).cos()
                        + 0.35 * (TAU * 26_000.0 * dt).cos());
                rv_reef[k as usize] += snap;
            }
        }
    }
    // Inject 6 narrowband HF dolphin clicks (36 kHz, zero LF energy)
    let dolph_times = [0.16_f64, 0.36, 0.56, 0.76, 0.96, 1.16];
    for &tc in &dolph_times {
        let c = (tc * fs_rv) as i32;
        for d in -35i32..=35 {
            let k = c + d;
            if k >= 0 && (k as usize) < n_rv {
                let dt = d as f64 / fs_rv;
                let env = (-0.5 * (dt / 0.00005).powi(2)).exp();
                rv_reef[k as usize] += 0.38 * env * (TAU * 36_000.0 * dt).cos();
            }
        }
    }
    let veto_gauss = detect_and_mask_impulses(&rv_gauss, fs_rv, &VetoConfig::default());
    let veto_reef = detect_and_mask_impulses(&rv_reef, fs_rv, &VetoConfig::default());
    let sp_reef_cfg = SpiceBatchConfig {
        threshold_mode: SpiceThresholdMode::SnrDb,
        snr_threshold_db: 12.0,
        bp_low_hz: 10_000.0,
        bp_high_hz: 45_000.0,
        rm_loner_clicks: false,
        rm_echos: false,
        ..SpiceBatchConfig::default()
    };
    let sp_no_veto = run_spice_batch_detector(
        &rv_reef,
        fs_rv,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
        &sp_reef_cfg,
    )
    .expect("spice reef no veto");
    let sp_with_veto_count = sp_no_veto
        .clicks
        .iter()
        .filter(|c| {
            !time_overlaps_veto_intervals(c.peak_time_sec, &veto_reef.blanked_intervals_sec, 0.002)
        })
        .count();
    let dolph_kept = dolph_times
        .iter()
        .filter(|&&tc| {
            sp_no_veto.clicks.iter().any(|c| {
                (c.peak_time_sec - tc).abs() < 0.005
                    && !time_overlaps_veto_intervals(
                        c.peak_time_sec,
                        &veto_reef.blanked_intervals_sec,
                        0.002,
                    )
            })
        })
        .count();
    let _ = &mut rv_gauss;
    let shrimp_veto_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 6.7 (#43) Beaked Whale FM Upsweep (Zimmer 2005 / Baumann-Pickering 2013) & NBHF (Kyhn 2013)
    let t0 = Instant::now();
    // 192 kHz Beaked Whale FM upsweep clicks (25 -> 48 kHz over 300 us)
    let fs_bk = 192_000.0_f64;
    let n_bk = (fs_bk * 0.6) as usize;
    let mut bk_sig: Vec<f64> = (0..n_bk).map(|_| rng.next_gaussian() * 2e-4).collect();
    let bk_times = [0.10_f64, 0.22, 0.34, 0.46];
    let mut bk_clicks = Vec::new();
    for &tc in &bk_times {
        let dur = 0.00032_f64;
        let c = (tc * fs_bk) as usize;
        let half = (0.5 * dur * fs_bk) as usize;
        for j in 0..(2 * half) {
            let t = j as f64 / fs_bk;
            let env = (PI * t / dur).sin();
            let f0 = 26_000.0;
            let f1 = 48_000.0;
            let phase = TAU * (f0 * t + 0.5 * (f1 - f0) * t * t / dur);
            let idx = c.saturating_sub(half) + j;
            if idx < n_bk {
                bk_sig[idx] += 0.45 * env * phase.sin();
            }
        }
        bk_clicks.push(ClickDetection {
            peak_time_sec: tc,
            pk_pk_amplitude: 0.9,
            peak_freq_hz: 37_000.0,
            ici_ms: Some(120.0),
            snr_db: 28.0,
            event: DetectionEvent {
                start_sec: tc - 0.0002,
                end_sec: tc + 0.0002,
                low_freq_hz: 24_000.0,
                high_freq_hz: 52_000.0,
                peak_freq_hz: Some(37_000.0),
                snr_db: 28.0,
                confidence: 0.95,
                label: "Click".into(),
                detector: "SPICE".into(),
                notes: String::new(),
            },
        });
    }
    let bk_cls = classify_clicks_pamguard(
        &bk_sig,
        fs_bk,
        &bk_clicks,
        PamGuardClickPreset::BeakedWhaleSweep,
    );
    let bk_matched = bk_cls
        .iter()
        .filter(|c| c.species_class.to_lowercase().contains("beaked"))
        .count();

    // 288 kHz NBHF porpoise/Kogia clicks (130 kHz narrowband, ~100 us)
    let fs_nb = 288_000.0_f64;
    let n_nb = (fs_nb * 0.4) as usize;
    let mut nb_sig: Vec<f64> = (0..n_nb).map(|_| rng.next_gaussian() * 2e-4).collect();
    let nb_times = [0.08_f64, 0.16, 0.24, 0.32];
    let mut nb_clicks = Vec::new();
    for &tc in &nb_times {
        let c = (tc * fs_nb) as i32;
        for d in -45i32..=45 {
            let k = c + d;
            if k >= 0 && (k as usize) < n_nb {
                let dt = d as f64 / fs_nb;
                let env = (-0.5 * (dt / 0.000045).powi(2)).exp();
                nb_sig[k as usize] += 0.42 * env * (TAU * 130_000.0 * dt).cos();
            }
        }
        nb_clicks.push(ClickDetection {
            peak_time_sec: tc,
            pk_pk_amplitude: 0.84,
            peak_freq_hz: 130_000.0,
            ici_ms: Some(80.0),
            snr_db: 28.0,
            event: DetectionEvent {
                start_sec: tc - 0.0001,
                end_sec: tc + 0.0001,
                low_freq_hz: 115_000.0,
                high_freq_hz: 145_000.0,
                peak_freq_hz: Some(130_000.0),
                snr_db: 28.0,
                confidence: 0.95,
                label: "Click".into(),
                detector: "SPICE".into(),
                notes: String::new(),
            },
        });
    }
    let nb_cls = classify_clicks_pamguard(
        &nb_sig,
        fs_nb,
        &nb_clicks,
        PamGuardClickPreset::NbhfPorpoiseKogia,
    );
    let nb_matched = nb_cls
        .iter()
        .filter(|c| {
            let s = c.species_class.to_lowercase();
            s.contains("nbhf") || s.contains("porpoise")
        })
        .count();
    // 96 kHz Nyquist guard for NBHF (Nyquist 48 kHz < 110 kHz NBHF band -> 0 matches!)
    let nb_nyq_cls = classify_clicks_pamguard(
        &rv_reef[..48_000],
        96_000.0,
        &[ClickDetection {
            peak_time_sec: 0.16,
            pk_pk_amplitude: 0.76,
            peak_freq_hz: 36_000.0,
            ici_ms: None,
            snr_db: 24.0,
            event: DetectionEvent {
                start_sec: 0.159,
                end_sec: 0.161,
                low_freq_hz: 20_000.0,
                high_freq_hz: 45_000.0,
                peak_freq_hz: Some(36_000.0),
                snr_db: 24.0,
                confidence: 0.9,
                label: "Click".into(),
                detector: "SPICE".into(),
                notes: String::new(),
            },
        }],
        PamGuardClickPreset::NbhfPorpoiseKogia,
    );
    let nb_nyq_matched = nb_nyq_cls
        .iter()
        .filter(|c| {
            let s = c.species_class.to_lowercase();
            s.contains("nbhf") || s.contains("porpoise")
        })
        .count();
    let bk_nb_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 6.8 (#44) Gordon (1991) & Growcott et al. (2011) Sperm Whale IPI Multi-Point Table
    let t0 = Instant::now();
    let fs_ipi = 48_000.0_f64;
    let target_ipis_ms = [2.5_f64, 4.0, 5.0, 6.0, 7.0];
    let mut ipi_table = Vec::new();
    for &ipi_target in &target_ipis_ms {
        let mut clicks = Vec::new();
        for _ in 0..8usize {
            let mut w = vec![0.0_f64; 1024];
            for (p_idx, &amp) in [1.0_f64, 0.62, 0.34, 0.16].iter().enumerate() {
                let c = 120.0 + (p_idx as f64) * ipi_target * 0.001 * fs_ipi;
                for (i, slot) in w.iter_mut().enumerate() {
                    let dt = (i as f64 - c) / fs_ipi;
                    let env = (-0.5 * (dt / 0.00014).powi(2)).exp();
                    *slot += amp * env * (TAU * 7_500.0 * dt).sin();
                }
            }
            clicks.push(w);
        }
        let res = estimate_sperm_whale_ipi(&clicks, fs_ipi).expect("sperm ipi table");
        ipi_table.push(json!({
            "target_ipi_ms": ipi_target,
            "measured_ipi_ms": res.ipi_ms,
            "growcott_m": res.body_length_m,
            "gordon_m": res.gordon_body_length_m,
            "confidence": res.confidence,
        }));
    }
    let ipi_table_ms = t0.elapsed().as_secs_f64() * 1000.0;

    json!({
        "welch_iso18405": {
            "fs": fs_w,
            "signal": sig_w,
            "welch_freqs": welch_mean.freqs_hz,
            "welch_psd_linear": welch_mean.psd_linear,
            "sel_metrics": sel_m,
            "median_noise_psd_db": welch_med.psd_db,
            "mean_noise_psd_db": welch_mean_noise.psd_db,
            "chi2_2_m128": chi2_2_m128,
            "chi2_2_asymp": chi2_2_asymp,
            "chi2_1_asymp": chi2_1_asymp,
            "runtime_ms": welch_ms,
        },
        "hms_martin2021": {
            "hms_bins": hms_bins,
            "dec_bins": dec_bins,
            "runtime_ms": hms_ms,
        },
        "pcen_lostanlen2019": {
            "ntime": pcen_nt,
            "nfreq": pcen_nf,
            "sr": pcen_sr,
            "hop": pcen_hop,
            "cfg": pcen_cfg,
            "input": pcen_in,
            "output": pcen_out,
            "runtime_ms": pcen_ms,
        },
        "ecoacoustic_indices": {
            "freqs_hz": eco_spec.freqs_hz,
            "ntime": eco_spec.ntime,
            "nfreq": eco_spec.nfreq,
            "psd_linear": eco_spec.psd_linear,
            "psd_db_f32": eco_spec.psd_db_f32,
            "indices": eco_idx,
            "runtime_ms": eco_ms,
        },
        "spice_au1993": {
            "detected_count": sp_out.clicks.len(),
            "expected_count": sp_click_times.len(),
            "f_khz": sp_out.f_khz,
            "first_waveform": sp_first_wave,
            "first_spectrum_db": sp_first_spec,
            "au_metrics": au_metrics,
            "sr": fs_sp,
            "runtime_ms": spice_au_ms,
        },
        "shrimp_cavitation_veto": {
            "gauss_kurtosis": veto_gauss.excess_kurtosis_2_20khz,
            "reef_kurtosis": veto_reef.excess_kurtosis_2_20khz,
            "impulses_blanked": veto_reef.impulses_blanked,
            "spice_without_veto": sp_no_veto.clicks.len(),
            "spice_with_veto": sp_with_veto_count,
            "dolph_kept": dolph_kept,
            "dolph_total": dolph_times.len(),
            "runtime_ms": shrimp_veto_ms,
        },
        "beaked_nbhf_clicks": {
            "beaked_matched": bk_matched,
            "beaked_total": bk_times.len(),
            "nbhf_matched": nb_matched,
            "nbhf_total": nb_times.len(),
            "nbhf_96k_nyquist_guard_matched": nb_nyq_matched,
            "runtime_ms": bk_nb_ms,
        },
        "sperm_ipi_table": {
            "rows": ipi_table,
            "runtime_ms": ipi_table_ms,
        },
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: one_to_one_probe <out_dir> [--wav-pcm16 <path>] [--wav-f32 <path>]");
        std::process::exit(2);
    }
    let out_dir = PathBuf::from(&args[1]);
    std::fs::create_dir_all(&out_dir).expect("create out_dir");

    let mut wav_pcm16: Option<PathBuf> = None;
    let mut wav_f32: Option<PathBuf> = None;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--wav-pcm16" if i + 1 < args.len() => {
                wav_pcm16 = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--wav-f32" if i + 1 < args.len() => {
                wav_f32 = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let payload = json!({
        "domain1_ai": domain1_ai_probes(&out_dir),
        "domain2_loc_sonar": domain2_localization_sonar_probes(),
        "domain3_detectors_dsp": domain3_detectors_dsp_probes(),
        "domain4_io": domain4_io_probes(&out_dir, wav_pcm16.as_deref(), wav_f32.as_deref()),
        "domain5_surface": domain5_surface_probes(&out_dir),
        "domain6_literature": domain6_literature_benchmarks(),
    });

    std::fs::write(
        out_dir.join("probe_outputs.json"),
        serde_json::to_string(&payload).expect("serialize probe_outputs.json"),
    )
    .expect("write probe_outputs.json");
}
