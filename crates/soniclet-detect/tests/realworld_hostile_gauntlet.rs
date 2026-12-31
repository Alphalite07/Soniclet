//! Hostile Real-World Ocean Gauntlet — Phase 2 Robustness, False-Positive & Saturation Suite.
//!
//! Stress-tests Soniclet's detectors, snapping-shrimp veto, localizers, classifiers, and
//! long-file algorithms against hostile H0 ocean scenarios (stationary Gaussian + 4-decade gain
//! sweep, colored Wenz/Knudsen shipping noise, dense 220 snaps/s coastal snapping-shrimp chorus,
//! modulated vessel noise, silence/dither, DC offset/1-sample glitch, severe clipping, NaN/Inf
//! poison, empty/short audio, calibrated DbPp ambient saturation), joint H1 + clutter ROC,
//! multi-rate Nyquist sweep (8–384 kHz), chunk-seam stitching, O(N) scalability, and adversarial
//! localizer/classifier edge cases.

use soniclet_core::{
    AcousticMedium, CalibrationMode, SampleRepresentation, SensorCalibrationChain,
};
use soniclet_detect::{
    classify_clicks_pamguard, collate_and_classify_encounters, detect_and_mask_impulses,
    estimate_sperm_whale_ipi, estimate_tdoa_bearing, estimate_tdoa_bearing_gcc_phat,
    extract_rocca_50_features, generate_blue_whale_bcall_template, generate_fish_chorus_template,
    localize_2d_tdoa, localize_3d_tdoa, predict_whistle, run_airgun_detector, run_bled,
    run_fin_whale_index, run_fish_chorus_detector, run_gpl_detector, run_mht_click_train_detector,
    run_nonlinear_detector, run_right_whale_upsweep_detector, run_ship_detector,
    run_spice_batch_detector, run_spice_click_detector, run_template_match, run_vad_segmenter,
    run_whistle_and_moan, train_rocca_rf, AirgunConfig, BledConfig, ClassifiedClick,
    ClickDetection, DetectionEvent, DetectorContact, EncounterWindowConfig, FinWhaleConfig,
    FishChorusConfig, GplConfig, MhtClickTrainConfig, NlpConfig, PamGuardClickPreset,
    RoccaRfConfig, ShipDetectorConfig, SpiceBatchConfig, SpiceClickConfig, SpiceThresholdMode,
    TemplateMatchConfig, VadConfig, VetoConfig, WhistleContour, WhistleMoanConfig,
};
use soniclet_dsp::{
    compute_ltsa_columns, compute_spectrogram, spectral_gate_wiener, DenoiseConfig, LtsaConfig,
    SpectrogramConfig, WindowKind,
};
use std::f64::consts::TAU;
use std::time::Instant;

/// Deterministic SplitMix64 + Box-Muller Gaussian / pink / brownian noise generator.
struct GauntletRng {
    state: u64,
    pink_b: [f64; 7],
    brown: f64,
}

impl GauntletRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            pink_b: [0.0; 7],
            brown: 0.0,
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

    #[inline]
    fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_unit().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.next_unit();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }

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
        out * 0.25
    }

    /// Leaky integrator producing realistic 1/f^2 Wenz low-frequency ocean noise.
    fn next_wenz_brown(&mut self) -> f64 {
        self.brown = 0.995 * self.brown + 0.06 * self.next_gaussian();
        self.brown
    }
}

fn make_spec(samples: &[f64], sr: f64, nfft: usize) -> soniclet_dsp::SpectrogramResult {
    compute_spectrogram(
        samples,
        sr,
        &SpectrogramConfig {
            nfft,
            overlap_pct: 50.0,
            window: WindowKind::HannSymmetric,
            detrend_mean: true,
            window_len: None,
        },
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .expect("spectrogram")
}

/// Synthesize dense realistic coastal snapping-shrimp chorus (220 snaps/s @ 96 kHz):
/// broadband 2–48 kHz cavitation pulse + 250 us claw-closure precursor doublet + reef reverb tail.
fn synthesize_dense_shrimp_chorus(
    dur_sec: f64,
    sr: f64,
    snaps_per_sec: f64,
    seed: u64,
) -> Vec<f64> {
    let n = (dur_sec * sr).round() as usize;
    let mut rng = GauntletRng::new(seed);
    let mut sig: Vec<f64> = (0..n).map(|_| 0.004 * rng.next_gaussian()).collect();
    let total_snaps = (dur_sec * snaps_per_sec).round() as usize;
    let pre_shift = (250e-6 * sr).round() as isize;
    let snap_half = (90e-6 * sr).round() as isize;
    let rev_len = (1.5e-3 * sr).round() as isize;

    for _ in 0..total_snaps {
        let center = (0.01 * sr + rng.next_unit() * (dur_sec - 0.02).max(0.05) * sr) as isize;
        let amp = 0.12 + 0.38 * rng.next_unit();
        let f_lf = 3_500.0 + 4_000.0 * rng.next_unit();
        let f_mf = 14_000.0 + 12_000.0 * rng.next_unit();
        let f_hf = 32_000.0 + 10_000.0 * rng.next_unit();

        // Precursor doublet (250 us before main cavitation collapse)
        let pre_c = center - pre_shift;
        for d in -(snap_half / 2)..=(snap_half / 2) {
            let idx = pre_c + d;
            if idx >= 0 && (idx as usize) < n {
                let dt = d as f64 / sr;
                let env = (-0.5 * (dt / 24e-6).powi(2)).exp();
                sig[idx as usize] += 0.30 * amp * env * (TAU * f_lf * dt).cos();
            }
        }
        // Main broadband cavitation collapse (2–45 kHz)
        for d in -snap_half..=snap_half {
            let idx = center + d;
            if idx >= 0 && (idx as usize) < n {
                let dt = d as f64 / sr;
                let env = (-0.5 * (dt / 28e-6).powi(2)).exp();
                let pulse = 0.55 * (TAU * f_lf * dt).cos()
                    + 0.30 * (TAU * f_mf * dt).cos()
                    + 0.18 * (TAU * f_hf * dt).cos();
                sig[idx as usize] += amp * env * pulse;
            }
        }
        // Short exponentially decaying reef reverberation tail
        for d in 1..=rev_len {
            let idx = center + d;
            if idx >= 0 && (idx as usize) < n {
                let dt = d as f64 / sr;
                let decay = (-dt / 0.00045).exp();
                sig[idx as usize] += 0.08 * amp * decay * rng.next_gaussian();
            }
        }
    }
    sig
}

fn assert_all_events_finite(tag: &str, events: &[DetectionEvent]) {
    for (i, e) in events.iter().enumerate() {
        assert!(
            e.start_sec.is_finite()
                && e.end_sec.is_finite()
                && e.low_freq_hz.is_finite()
                && e.high_freq_hz.is_finite()
                && e.snr_db.is_finite()
                && e.confidence.is_finite(),
            "{tag}: non-finite field in event #{i}: {:?}",
            e
        );
    }
}

/// H0_1: Stationary Gaussian noise across 4 amplitude scales (0.001x, 0.01x, 0.1x, 1.0x)
/// verifying BOTH low FP ceiling AND strict scale invariance across all core detectors.
#[test]
fn gauntlet_h0_stationary_gaussian_and_scale_invariance() {
    let sr_hf = 96_000.0;
    let dur_hf = 10.0;
    let n_hf = (sr_hf * dur_hf) as usize;
    let mut rng = GauntletRng::new(0x0001_6A05);
    let base_hf: Vec<f64> = (0..n_hf).map(|_| rng.next_gaussian()).collect();

    let sr_lf = 16_000.0;
    let dur_lf = 10.0;
    let n_lf = (sr_lf * dur_lf) as usize;
    let base_lf: Vec<f64> = (0..n_lf).map(|_| rng.next_gaussian()).collect();

    let scales = [0.001_f64, 0.01, 0.1, 1.0];
    let mut spice_batch_8_counts = Vec::new();
    let mut spice_batch_12_counts = Vec::new();
    let mut spice_click_counts = Vec::new();
    let mut nlp_counts = Vec::new();
    let mut bled_counts = Vec::new();
    let mut whistle_counts = Vec::new();
    let mut gpl_counts = Vec::new();
    let mut airgun_counts = Vec::new();
    let mut fish_counts = Vec::new();
    let mut vad_counts = Vec::new();
    let mut rw_counts = Vec::new();

    for &g in &scales {
        let x_hf: Vec<f64> = base_hf.iter().map(|&v| v * g).collect();
        let x_lf: Vec<f64> = base_lf.iter().map(|&v| v * g).collect();

        let sb8 = run_spice_batch_detector(
            &x_hf,
            sr_hf,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
            &SpiceBatchConfig {
                threshold_mode: SpiceThresholdMode::SnrDb,
                snr_threshold_db: 8.0,
                bp_low_hz: 10_000.0,
                bp_high_hz: 46_000.0,
                ..SpiceBatchConfig::default()
            },
        )
        .unwrap();
        spice_batch_8_counts.push(sb8.clicks.len());

        let sb12 = run_spice_batch_detector(
            &x_hf,
            sr_hf,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
            &SpiceBatchConfig {
                threshold_mode: SpiceThresholdMode::SnrDb,
                snr_threshold_db: 12.0,
                bp_low_hz: 10_000.0,
                bp_high_hz: 46_000.0,
                ..SpiceBatchConfig::default()
            },
        )
        .unwrap();
        spice_batch_12_counts.push(sb12.clicks.len());

        let sc = run_spice_click_detector(
            &x_hf,
            sr_hf,
            &SpiceClickConfig {
                low_freq_hz: 10_000.0,
                high_freq_hz: 46_000.0,
                ..SpiceClickConfig::default()
            },
        )
        .unwrap();
        spice_click_counts.push(sc.len());

        let nlp = run_nonlinear_detector(&x_lf, sr_lf, &NlpConfig::default());
        nlp_counts.push(nlp.detections.len());

        let spec_lf = make_spec(&x_lf, sr_lf, 1024);
        bled_counts.push(run_bled(&spec_lf, &BledConfig::default()).len());
        whistle_counts.push(run_whistle_and_moan(&spec_lf, &WhistleMoanConfig::default()).len());
        gpl_counts.push(run_gpl_detector(&spec_lf, &GplConfig::default()).len());
        airgun_counts.push(
            run_airgun_detector(&x_lf, sr_lf, &AirgunConfig::default())
                .unwrap()
                .len(),
        );
        fish_counts.push(
            run_fish_chorus_detector(&x_lf, sr_lf, &FishChorusConfig::default())
                .events
                .len(),
        );
        vad_counts.push(run_vad_segmenter(&x_lf, sr_lf, &VadConfig::default()).len());
        rw_counts.push(run_right_whale_upsweep_detector(&x_lf, sr_lf, 0.35).len());
    }

    // Check Sperm IPI, Fin Whale, Ship, Blue B-Call / Fish XCorr on Gaussian noise
    let noise_snips: Vec<Vec<f64>> = (0..8)
        .map(|k| {
            base_hf[k * 2048..(k + 1) * 2048]
                .iter()
                .map(|&v| v * 0.05)
                .collect()
        })
        .collect();
    let sperm_fp = estimate_sperm_whale_ipi(&noise_snips, sr_hf).is_some();

    let lf_x: Vec<f64> = (0..30_000).map(|_| 0.05 * rng.next_gaussian()).collect();
    let ltsa = compute_ltsa_columns(
        &lf_x,
        1_000.0,
        &LtsaConfig {
            tave_sec: 1.0,
            nfft: 512,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
        },
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
    )
    .unwrap();
    let fin_fp = run_fin_whale_index(&ltsa, &FinWhaleConfig::default())
        .bouts
        .len();
    let ship_fp = run_ship_detector(&ltsa, &ShipDetectorConfig::default()).len();

    let spec_b = make_spec(&lf_x, 1_000.0, 512);
    let dt_b = (spec_b.times_sec[1] - spec_b.times_sec[0]).max(0.01);
    let bcall_fp = generate_blue_whale_bcall_template(&spec_b.freqs_hz, dt_b)
        .map(|(k, c, b, t)| {
            run_template_match(
                &spec_b,
                k,
                c,
                b,
                &t,
                &TemplateMatchConfig {
                    min_score: 0.55,
                    min_separation_sec: 4.0,
                    label: "BlueWhale_BCall".into(),
                },
            )
            .len()
        })
        .unwrap_or(0);
    let fish_xc_fp = generate_fish_chorus_template(&spec_b.freqs_hz, dt_b)
        .map(|(k, c, b, t)| {
            run_template_match(
                &spec_b,
                k,
                c,
                b,
                &t,
                &TemplateMatchConfig {
                    min_score: 0.55,
                    min_separation_sec: 0.5,
                    label: "Fish_XCorr".into(),
                },
            )
            .len()
        })
        .unwrap_or(0);

    println!(
        "[GAUNTLET H0_1 GAUSSIAN+SCALE] scales={:?}\n  spice_batch(8dB)={:?}\n  spice_batch(12dB)={:?}\n  spice_click(TKEO)={:?}\n  nonlinear_nlp={:?}\n  bled={:?} whistle={:?} gpl={:?} airgun={:?} fish={:?} vad={:?} right_whale={:?}\n  sperm_fp={} fin_fp={} ship_fp={} bcall_xc_fp={} fish_xc_fp={}",
        scales,
        spice_batch_8_counts,
        spice_batch_12_counts,
        spice_click_counts,
        nlp_counts,
        bled_counts,
        whistle_counts,
        gpl_counts,
        airgun_counts,
        fish_counts,
        vad_counts,
        rw_counts,
        sperm_fp,
        fin_fp,
        ship_fp,
        bcall_fp,
        fish_xc_fp,
    );

    // Strict assertions
    assert!(
        spice_batch_8_counts.iter().all(|&c| c == 0),
        "SPICE batch (SnrDb=8) must emit 0 FPs on 10s Gaussian noise across all scales, got {:?}",
        spice_batch_8_counts
    );
    assert!(
        spice_batch_12_counts.iter().all(|&c| c == 0),
        "SPICE batch (SnrDb=12) must emit 0 FPs on 10s Gaussian noise across all scales, got {:?}",
        spice_batch_12_counts
    );
    assert!(
        spice_click_counts.iter().all(|&c| c == 0),
        "SPICE click (TKEO) must emit 0 FPs on 10s Gaussian noise across all scales, got {:?}",
        spice_click_counts
    );
    assert!(
        nlp_counts.iter().all(|&c| c == 0),
        "Nonlinear NLP must emit 0 FPs on Gaussian noise across all scales, got {:?}",
        nlp_counts
    );
    assert!(
        bled_counts.windows(2).all(|w| w[0] == w[1]) && bled_counts[0] <= 1,
        "BLED must be scale-invariant and <=1 FP on Gaussian noise, got {:?}",
        bled_counts
    );
    assert!(
        whistle_counts.iter().all(|&c| c == 0),
        "Whistle & Moan must emit 0 FPs on Gaussian noise, got {:?}",
        whistle_counts
    );
    assert!(
        gpl_counts.iter().all(|&c| c == 0),
        "GPL must emit 0 FPs on Gaussian noise, got {:?}",
        gpl_counts
    );
    assert!(
        airgun_counts.iter().all(|&c| c == 0),
        "Airgun must emit 0 FPs on Gaussian noise, got {:?}",
        airgun_counts
    );
    assert!(
        fish_counts.iter().all(|&c| c == 0),
        "Fish Chorus must emit 0 FPs on Gaussian noise, got {:?}",
        fish_counts
    );
    assert!(
        vad_counts.windows(2).all(|w| w[0] == w[1]) && vad_counts[0] <= 1,
        "VAD must be scale-invariant and <=1 FP on Gaussian noise, got {:?}",
        vad_counts
    );
    assert!(
        rw_counts.iter().all(|&c| c == 0),
        "Right Whale Upsweep must emit 0 FPs on Gaussian noise, got {:?}",
        rw_counts
    );
    assert!(
        !sperm_fp,
        "Sperm Whale IPI must return None on Gaussian noise"
    );
    assert_eq!(
        fin_fp, 0,
        "Fin Whale 20Hz must emit 0 FPs on Gaussian noise"
    );
    assert_eq!(
        ship_fp, 0,
        "Ship Detector must emit 0 FPs on Gaussian noise"
    );
    assert_eq!(
        bcall_fp, 0,
        "Blue B-Call XCorr must emit 0 FPs on Gaussian noise"
    );
    assert_eq!(
        fish_xc_fp, 0,
        "Fish XCorr must emit 0 FPs on Gaussian noise"
    );
}

/// 2. H0_2 & H0_4: Colored 1/f^2 Wenz shipping + pink Knudsen ocean noise & modulated vessel noise.
#[test]
fn gauntlet_h0_colored_ocean_and_vessel_noise() {
    let sr = 96_000.0;
    let dur = 8.0;
    let n = (sr * dur) as usize;
    let mut rng = GauntletRng::new(0x0002_C010);

    // H0_2: Colored 1/f^2 + pink ocean ambient
    let colored: Vec<f64> = (0..n)
        .map(|_| 0.08 * rng.next_wenz_brown() + 0.04 * rng.next_pink())
        .collect();

    // H0_4: Modulated vessel passage (propeller blade-rate AM on broadband cavitation + 60/120 Hz tonals)
    let vessel: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            let env = 0.4 + 0.6 * (-0.5 * ((t - 4.0) / 1.5).powi(2)).exp();
            let blade_am = 1.0 + 0.45 * (TAU * 12.0 * t).sin();
            let cav = 0.05 * env * blade_am * rng.next_pink();
            let line = 0.06 * env * ((TAU * 68.0 * t).sin() + 0.5 * (TAU * 136.0 * t).sin());
            cav + line
        })
        .collect();

    for (label, sig) in [("H0_2_Colored", &colored), ("H0_4_Vessel", &vessel)] {
        let sb = run_spice_batch_detector(
            sig,
            sr,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
            &SpiceBatchConfig {
                threshold_mode: SpiceThresholdMode::SnrDb,
                snr_threshold_db: 12.0,
                bp_low_hz: 10_000.0,
                bp_high_hz: 46_000.0,
                ..SpiceBatchConfig::default()
            },
        )
        .unwrap();
        let sc = run_spice_click_detector(
            sig,
            sr,
            &SpiceClickConfig {
                low_freq_hz: 10_000.0,
                high_freq_hz: 46_000.0,
                ..SpiceClickConfig::default()
            },
        )
        .unwrap();
        let beaked_fp =
            classify_clicks_pamguard(sig, sr, &sc, PamGuardClickPreset::BeakedWhaleSweep)
                .iter()
                .filter(|c| c.species_class != "Unclassified_Click")
                .count();

        // Downsampled 8 kHz slice for LF tonal detectors
        let lf: Vec<f64> = sig.iter().step_by(12).copied().collect();
        let sr_lf = sr / 12.0;
        let spec = make_spec(&lf, sr_lf, 512);
        let wm = run_whistle_and_moan(&spec, &WhistleMoanConfig::default()).len();
        let gpl = run_gpl_detector(&spec, &GplConfig::default()).len();
        let rw = run_right_whale_upsweep_detector(&lf, sr_lf, 0.35).len();
        let airgun = run_airgun_detector(&lf, sr_lf, &AirgunConfig::default())
            .unwrap()
            .len();
        let nlp = run_nonlinear_detector(&lf, sr_lf, &NlpConfig::default())
            .detections
            .len();

        println!(
            "[GAUNTLET {label}] spice_batch={} spice_click={} beaked_fp={} whistle={} gpl={} rw={} airgun={} nlp={}",
            sb.clicks.len(),
            sc.len(),
            beaked_fp,
            wm,
            gpl,
            rw,
            airgun,
            nlp
        );

        assert!(
            sb.clicks.len() <= 2,
            "{label}: SPICE batch must not flood on colored/vessel noise, got {}",
            sb.clicks.len()
        );
        assert!(
            sc.len() <= 2,
            "{label}: SPICE click (TKEO) must not flood on colored/vessel noise, got {}",
            sc.len()
        );
        assert_eq!(beaked_fp, 0, "{label}: Beaked whale must have 0 FPs");
        assert_eq!(rw, 0, "{label}: Right whale must have 0 FPs");
        assert_eq!(airgun, 0, "{label}: Airgun must have 0 FPs");
        assert!(
            nlp <= 1,
            "{label}: Nonlinear NLP must not flood on colored/vessel noise, got {nlp}"
        );
    }
}

/// H0_3 + Joint H1+Clutter ROC: Dense 220 snaps/s coastal snapping-shrimp chorus @ 96 kHz
/// alone AND mixed with 20 realistic delphinid echolocation clicks.
#[test]
fn gauntlet_h0_dense_coastal_shrimp_chorus_and_joint_roc() {
    let sr = 96_000.0;
    let dur = 5.0;
    let snaps_per_sec = 220.0;
    let expected_snaps = (dur * snaps_per_sec) as usize;

    // (a) Pure dense coastal snapping-shrimp chorus (H0_3)
    let shrimp_only = synthesize_dense_shrimp_chorus(dur, sr, snaps_per_sec, 0x0003_5410);
    let veto_pure = detect_and_mask_impulses(&shrimp_only, sr, &VetoConfig::default());
    let veto_rej_pct =
        (100.0 * veto_pure.impulses_blanked as f64 / expected_snaps as f64).min(100.0);

    let sp_cfg = SpiceBatchConfig {
        threshold_mode: SpiceThresholdMode::SnrDb,
        snr_threshold_db: 12.0,
        bp_low_hz: 10_000.0,
        bp_high_hz: 46_000.0,
        ..SpiceBatchConfig::default()
    };
    let spice_raw = run_spice_batch_detector(
        &shrimp_only,
        sr,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
        &sp_cfg,
    )
    .unwrap();
    let spice_vetoed = run_spice_batch_detector(
        &veto_pure.cleaned_samples,
        sr,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
        &sp_cfg,
    )
    .unwrap();

    let raw_clicks = run_spice_click_detector(
        &veto_pure.cleaned_samples,
        sr,
        &SpiceClickConfig {
            low_freq_hz: 10_000.0,
            high_freq_hz: 46_000.0,
            ..SpiceClickConfig::default()
        },
    )
    .unwrap();
    let beaked_fp = classify_clicks_pamguard(
        &veto_pure.cleaned_samples,
        sr,
        &raw_clicks,
        PamGuardClickPreset::BeakedWhaleSweep,
    )
    .iter()
    .filter(|c| c.species_class != "Unclassified_Click")
    .count();
    let delph_fp_vetoed = classify_clicks_pamguard(
        &veto_pure.cleaned_samples,
        sr,
        &raw_clicks,
        PamGuardClickPreset::Delphinid,
    )
    .iter()
    .filter(|c| c.species_class != "Unclassified_Click")
    .count();

    // (b) Joint H1 + Clutter: inject 20 realistic high-Q 36 kHz delphinid clicks into 220 snaps/s shrimp
    let mut mixed = shrimp_only.clone();
    let mut delph_times = Vec::new();
    for k in 0..20usize {
        let t_c = 0.20 + k as f64 * 0.22;
        delph_times.push(t_c);
        let c = (t_c * sr).round() as isize;
        let half = (160e-6 * sr).round() as isize;
        for d in -half..=half {
            let idx = c + d;
            if idx >= 0 && (idx as usize) < mixed.len() {
                let dt = d as f64 / sr;
                let env = (-0.5 * (dt / 40e-6).powi(2)).exp();
                mixed[idx as usize] += 0.65 * env * (TAU * 36_000.0 * dt).cos();
            }
        }
    }
    let veto_mix = detect_and_mask_impulses(&mixed, sr, &VetoConfig::default());
    let mut delph_preserved = 0usize;
    for &t_c in &delph_times {
        let c = (t_c * sr).round() as usize;
        let s0 = c.saturating_sub(32);
        let s1 = (c + 32).min(mixed.len());
        let orig_pk = mixed[s0..s1]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let clean_pk = veto_mix.cleaned_samples[s0..s1]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        if clean_pk >= 0.75 * orig_pk {
            delph_preserved += 1;
        }
    }
    let delph_pres_pct = 100.0 * delph_preserved as f64 / delph_times.len() as f64;

    let spice_mix_vetoed = run_spice_batch_detector(
        &veto_mix.cleaned_samples,
        sr,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
        &sp_cfg,
    )
    .unwrap();
    let mut delph_recovered = 0usize;
    for &t_c in &delph_times {
        if spice_mix_vetoed
            .clicks
            .iter()
            .any(|ck| (ck.peak_time_sec - t_c).abs() <= 0.005)
        {
            delph_recovered += 1;
        }
    }
    let delph_rec_pct = 100.0 * delph_recovered as f64 / delph_times.len() as f64;

    let spice_reduction_pct = if spice_raw.clicks.is_empty() {
        0.0
    } else {
        100.0 * (1.0 - (spice_vetoed.clicks.len() as f64 / spice_raw.clicks.len() as f64))
    };

    println!(
        "[GAUNTLET H0_3 SHRIMP+JOINT_ROC] snaps_injected={} veto_blanked={} ({:.1}%)\n  spice_raw={} -> spice_vetoed={} (reduction={:.1}%)\n  beaked_fp={} delphinid_fp_after_veto={}\n  joint_H1: delph_preserved={}/20 ({:.1}%), spice_vetoed_recovered={}/20 ({:.1}%), total_mix_hits={}",
        expected_snaps,
        veto_pure.impulses_blanked,
        veto_rej_pct,
        spice_raw.clicks.len(),
        spice_vetoed.clicks.len(),
        spice_reduction_pct,
        beaked_fp,
        delph_fp_vetoed,
        delph_preserved,
        delph_pres_pct,
        delph_recovered,
        delph_rec_pct,
        spice_mix_vetoed.clicks.len(),
    );

    assert!(
        veto_rej_pct >= 75.0,
        "Shrimp veto must reject >=75% of dense 220 snaps/s chorus (no self-masking!), got {:.1}%",
        veto_rej_pct
    );
    assert!(
        spice_vetoed.clicks.len() < spice_raw.clicks.len() && spice_reduction_pct >= 70.0,
        "Enabling shrimp veto MUST reduce SPICE hits by >=70% (never increase!), raw={} vetoed={} ({:.1}%)",
        spice_raw.clicks.len(),
        spice_vetoed.clicks.len(),
        spice_reduction_pct
    );
    assert_eq!(
        beaked_fp, 0,
        "Beaked whale must have 0 FPs on shrimp chorus"
    );
    assert!(
        delph_fp_vetoed <= 15,
        "Delphinid click classifier on vetoed shrimp chorus must not flood, got {}",
        delph_fp_vetoed
    );
    assert!(
        delph_pres_pct >= 80.0,
        "Shrimp veto must preserve >=80% of 36 kHz delphinid clicks, got {:.1}%",
        delph_pres_pct
    );
    assert!(
        delph_rec_pct >= 75.0,
        "SPICE+veto must recover >=75% of injected delphinid clicks in 220 snaps/s reef, got {:.1}%",
        delph_rec_pct
    );
}

/// H0_5..H0_10: Silence, dither, DC offset, 1-sample glitch, clipping, NaN/Inf poison,
/// empty/short buffers, and calibrated DbPp ambient noise saturation trap.
#[test]
fn gauntlet_h0_pathological_edge_inputs_and_dbpp_saturation() {
    let sr = 48_000.0;
    let n = 48_000usize; // 1.0 s
    let mut rng = GauntletRng::new(0x0004_BAD0);

    // H0_5: Pure silence & ultra-quiet dither (1e-7)
    let silence = vec![0.0_f64; n];
    let dither: Vec<f64> = (0..n).map(|_| 1e-7 * rng.next_gaussian()).collect();

    // H0_6: Constant DC offset (+0.25) & single-sample ADC glitch (+1.0)
    let dc_only = vec![0.25_f64; n];
    let mut glitch = vec![0.0_f64; n];
    glitch[n / 2] = 1.0;

    // H0_7: Severe ADC clipping (10% clipped to +-1.0)
    let clipped: Vec<f64> = (0..n)
        .map(|_| (0.65 * rng.next_gaussian()).clamp(-1.0, 1.0))
        .collect();

    // H0_8: NaN / +Inf / -Inf poisoned samples
    let mut poisoned: Vec<f64> = (0..n).map(|_| 0.02 * rng.next_gaussian()).collect();
    poisoned[100] = f64::NAN;
    poisoned[1000] = f64::INFINITY;
    poisoned[2000] = f64::NEG_INFINITY;
    poisoned[n / 2] = f64::NAN;

    // Verify zero panics + finite outputs on NaN/Inf poisoned audio across ALL detectors & denoiser
    let sb_p = run_spice_batch_detector(
        &poisoned,
        sr,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
        &SpiceBatchConfig {
            threshold_mode: SpiceThresholdMode::SnrDb,
            snr_threshold_db: 12.0,
            bp_low_hz: 5_000.0,
            bp_high_hz: 22_000.0,
            ..SpiceBatchConfig::default()
        },
    );
    let sc_p = run_spice_click_detector(
        &poisoned,
        sr,
        &SpiceClickConfig {
            low_freq_hz: 5_000.0,
            high_freq_hz: 22_000.0,
            ..SpiceClickConfig::default()
        },
    );
    let veto_p = detect_and_mask_impulses(&poisoned, sr, &VetoConfig::default());
    let ag_p = run_airgun_detector(&poisoned, sr, &AirgunConfig::default()).unwrap_or_default();
    let fish_p = run_fish_chorus_detector(&poisoned, sr, &FishChorusConfig::default());
    let vad_p = run_vad_segmenter(&poisoned, sr, &VadConfig::default());
    let nlp_p = run_nonlinear_detector(&poisoned, sr, &NlpConfig::default());
    let rw_p = run_right_whale_upsweep_detector(&poisoned, sr, 0.35);
    let den_p = spectral_gate_wiener(&poisoned, sr, &DenoiseConfig::default());
    let ipi_p = estimate_sperm_whale_ipi(
        &[poisoned[..2048].to_vec(), poisoned[2048..4096].to_vec()],
        sr,
    );

    let veto_nan_cnt = veto_p
        .cleaned_samples
        .iter()
        .filter(|v| !v.is_finite())
        .count();
    let den_nan_cnt = den_p.iter().filter(|v| !v.is_finite()).count();
    let sb_p_len = sb_p.as_ref().map(|o| o.clicks.len()).unwrap_or(0);
    let sc_p_len = sc_p.as_ref().map(|o| o.len()).unwrap_or(0);

    // H0_9: Empty & ultra-short (16 samples)
    for tiny in [&[][..], &[0.0_f64; 16][..]] {
        let _ = run_spice_batch_detector(
            tiny,
            sr,
            &CalibrationMode::Uncalibrated,
            SampleRepresentation::NormalizedFullScale,
            &SpiceBatchConfig::default(),
        );
        let _ = run_spice_click_detector(tiny, sr, &SpiceClickConfig::default());
        let _ = detect_and_mask_impulses(tiny, sr, &VetoConfig::default());
        let _ = run_airgun_detector(tiny, sr, &AirgunConfig::default());
        let _ = run_fish_chorus_detector(tiny, sr, &FishChorusConfig::default());
        let _ = run_vad_segmenter(tiny, sr, &VadConfig::default());
        let _ = run_nonlinear_detector(tiny, sr, &NlpConfig::default());
        let _ = run_right_whale_upsweep_detector(tiny, sr, 0.35);
    }

    // H0_10: Calibrated SensorChain where stationary ambient Gaussian noise is ~128 dBpp (> 118 dBpp threshold!)
    // SensorChain: sensitivity = -170 dB, gain = 0 dB, V_peak = 1 V -> 1 FS = 10^(170/20) uPa = 3.16e8 uPa (170 dB).
    // Noise RMS = 0.005 FS -> RMS ~ 124 dB, peak-to-peak ~ 138 dBpp >> 118 dBpp!
    let loud_cal_chain = CalibrationMode::SensorChain(SensorCalibrationChain {
        medium: AcousticMedium::Water,
        sensitivity_db_re_v_per_upa: -170.0,
        preamp_gain_db: 0.0,
        adc_v_peak: 1.0,
    });
    let cal_ambient: Vec<f64> = (0..n).map(|_| 0.005 * rng.next_gaussian()).collect();
    let dbpp_sat = run_spice_batch_detector(
        &cal_ambient,
        sr,
        &loud_cal_chain,
        SampleRepresentation::NormalizedFullScale,
        &SpiceBatchConfig {
            threshold_mode: SpiceThresholdMode::DbPp,
            db_pp_threshold: 118.0,
            bp_low_hz: 5_000.0,
            bp_high_hz: 22_000.0,
            ..SpiceBatchConfig::default()
        },
    )
    .unwrap();

    // Check silence, dither, DC, glitch, clipped counts
    let sil_sb = run_spice_batch_detector(
        &silence,
        sr,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
        &SpiceBatchConfig {
            threshold_mode: SpiceThresholdMode::SnrDb,
            snr_threshold_db: 12.0,
            bp_low_hz: 5_000.0,
            bp_high_hz: 22_000.0,
            ..SpiceBatchConfig::default()
        },
    )
    .unwrap()
    .clicks
    .len();
    let dc_sb = run_spice_batch_detector(
        &dc_only,
        sr,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
        &SpiceBatchConfig {
            threshold_mode: SpiceThresholdMode::SnrDb,
            snr_threshold_db: 12.0,
            bp_low_hz: 5_000.0,
            bp_high_hz: 22_000.0,
            ..SpiceBatchConfig::default()
        },
    )
    .unwrap()
    .clicks
    .len();
    let dith_sc = run_spice_click_detector(&dither, sr, &SpiceClickConfig::default())
        .unwrap()
        .len();
    let glitch_sc = run_spice_click_detector(&glitch, sr, &SpiceClickConfig::default())
        .unwrap()
        .len();
    let clip_sb = run_spice_batch_detector(
        &clipped,
        sr,
        &CalibrationMode::Uncalibrated,
        SampleRepresentation::NormalizedFullScale,
        &SpiceBatchConfig {
            threshold_mode: SpiceThresholdMode::SnrDb,
            snr_threshold_db: 12.0,
            bp_low_hz: 5_000.0,
            bp_high_hz: 22_000.0,
            ..SpiceBatchConfig::default()
        },
    )
    .unwrap()
    .clicks
    .len();

    println!(
        "[GAUNTLET H0_5..10 EDGE+DBPP] sil_sb={} dc_sb={} dither_sc={} glitch_sc={} clipped_sb={}\n  NaN_poison: veto_nans={} denoise_nans={} sb={} sc={} ag={} fish={} vad={} nlp={} rw={} ipi_some={}\n  H0_10_DbPp_loud_ambient_hits={}",
        sil_sb,
        dc_sb,
        dith_sc,
        glitch_sc,
        clip_sb,
        veto_nan_cnt,
        den_nan_cnt,
        sb_p_len,
        sc_p_len,
        ag_p.len(),
        fish_p.events.len(),
        vad_p.len(),
        nlp_p.detections.len(),
        rw_p.len(),
        ipi_p.is_some(),
        dbpp_sat.clicks.len(),
    );

    assert_eq!(sil_sb, 0, "Silence must yield 0 SPICE detections");
    assert_eq!(dc_sb, 0, "Constant DC offset must yield 0 SPICE detections");
    assert_eq!(
        dith_sc, 0,
        "Ultra-quiet dither must yield 0 SPICE click detections"
    );
    assert!(
        glitch_sc <= 1,
        "Single-sample glitch must not spawn a ringing cascade, got {glitch_sc}"
    );
    assert_eq!(
        clip_sb, 0,
        "Clipped Gaussian noise must yield 0 SPICE detections, got {clip_sb}"
    );
    assert_eq!(
        veto_nan_cnt, 0,
        "Veto output must contain 0 NaN/Inf on poisoned input, got {veto_nan_cnt}"
    );
    assert_eq!(
        den_nan_cnt, 0,
        "Wiener denoise output must contain 0 NaN/Inf on poisoned input, got {den_nan_cnt}"
    );
    assert_all_events_finite("airgun_poison", &ag_p);
    assert_all_events_finite("fish_poison", &fish_p.events);
    assert_all_events_finite("vad_poison", &vad_p);
    assert_all_events_finite("nlp_poison", &nlp_p.detections);
    assert_all_events_finite("rw_poison", &rw_p);
    assert!(
        dbpp_sat.clicks.len() <= 2,
        "H0_10: Calibrated DbPp mode MUST enforce a relative-SNR floor and never saturate on loud ambient noise! Got {} hits in 1 s",
        dbpp_sat.clicks.len()
    );
}

/// 5. Multi-Rate Sweep (8..384 kHz) Nyquist guards + chunk-seam stitching consistency.
#[test]
fn gauntlet_multirate_sweep_and_chunk_stitching() {
    let rates = [
        8_000.0_f64,
        16_000.0,
        48_000.0,
        96_000.0,
        192_000.0,
        384_000.0,
    ];
    let mut mut_issues = Vec::new();

    for &sr in &rates {
        let dur = if sr >= 192_000.0 { 0.5 } else { 1.5 };
        let n = (sr * dur) as usize;
        let mut rng = GauntletRng::new(0x0005_0000 ^ sr as u64);
        let sig: Vec<f64> = (0..n).map(|_| 0.02 * rng.next_gaussian()).collect();

        // Request ultrasonic 110–150 kHz band across ALL sample rates:
        // when sr <= 220 kHz (Nyquist <= 110 kHz), MUST cleanly return 0 hits (never panic or clamp into audio band!).
        let sc_nbhf = run_spice_click_detector(
            &sig,
            sr,
            &SpiceClickConfig {
                low_freq_hz: 110_000.0,
                high_freq_hz: 150_000.0,
                ..SpiceClickConfig::default()
            },
        )
        .unwrap_or_default();
        if sr < 225_000.0 && !sc_nbhf.is_empty() {
            mut_issues.push(format!(
                "sr={sr}: NBHF spice_click returned {} hits above Nyquist",
                sc_nbhf.len()
            ));
        }

        // Request 10–40 kHz fish chorus on 8 kHz file (low_freq_hz > Nyquist = 4 kHz!)
        let fish_oor = run_fish_chorus_detector(
            &sig,
            sr,
            &FishChorusConfig {
                low_freq_hz: 10_000.0,
                high_freq_hz: 40_000.0,
                ..FishChorusConfig::default()
            },
        );
        if sr <= 20_000.0 && !fish_oor.events.is_empty() {
            mut_issues.push(format!(
                "sr={sr}: FishChorus returned {} hits above Nyquist",
                fish_oor.events.len()
            ));
        }

        // Normal in-band SPICE batch across all sample rates up to 384 kHz
        if sr >= 48_000.0 {
            let sb = run_spice_batch_detector(
                &sig,
                sr,
                &CalibrationMode::Uncalibrated,
                SampleRepresentation::NormalizedFullScale,
                &SpiceBatchConfig {
                    threshold_mode: SpiceThresholdMode::SnrDb,
                    snr_threshold_db: 12.0,
                    bp_low_hz: 10_000.0,
                    bp_high_hz: (sr * 0.48).min(160_000.0),
                    ..SpiceBatchConfig::default()
                },
            )
            .unwrap();
            if sb.clicks.len() > 1 {
                mut_issues.push(format!(
                    "sr={sr}: SPICE batch leaked {} FPs on Gaussian noise",
                    sb.clicks.len()
                ));
            }
        }
    }

    // Chunk-stitching test: 2.0 s tone call straddling t = 10.0 s in a 20.0 s file
    let sr = 8_000.0;
    let n = (20.0 * sr) as usize;
    let mut rng = GauntletRng::new(0x0005_571C);
    let mut sig: Vec<f64> = (0..n).map(|_| 0.01 * rng.next_gaussian()).collect();
    for (i, slot) in sig.iter_mut().enumerate() {
        let t = i as f64 / sr;
        if (9.0..=11.0).contains(&t) {
            *slot += 0.25 * (TAU * 1200.0 * t).sin();
        }
    }
    let bcfg = BledConfig {
        low_freq_hz: 800.0,
        high_freq_hz: 1600.0,
        snr_threshold_db: 6.0,
        background_window_sec: 8.0,
        min_duration_sec: 0.2,
        max_duration_sec: 10.0,
        merge_gap_sec: 0.2,
        label: "SeamCall".into(),
    };
    let single = run_bled(&make_spec(&sig, sr, 512), &bcfg);
    let c1_len = (10.5 * sr) as usize;
    let c2_start = (9.5 * sr) as usize;
    let mut ev1 = run_bled(&make_spec(&sig[..c1_len], sr, 512), &bcfg);
    let mut ev2 = run_bled(&make_spec(&sig[c2_start..], sr, 512), &bcfg);
    for e in &mut ev2 {
        e.start_sec += 9.5;
        e.end_sec += 9.5;
    }
    // Mirror engine.rs seam stitching rule
    for d in ev2 {
        if let Some(prev) = ev1.iter_mut().find(|p| {
            p.label == d.label && d.start_sec <= p.end_sec + 0.15 && d.end_sec >= p.start_sec - 0.15
        }) {
            prev.start_sec = prev.start_sec.min(d.start_sec);
            prev.end_sec = prev.end_sec.max(d.end_sec);
        } else {
            ev1.push(d);
        }
    }

    println!(
        "[GAUNTLET MULTIRATE+SEAM] issues={:?} | single_pass={} stitched_chunks={}",
        mut_issues,
        single.len(),
        ev1.len()
    );
    assert!(
        mut_issues.is_empty(),
        "Multi-rate Nyquist/FP issues: {:?}",
        mut_issues
    );
    assert_eq!(single.len(), 1, "Single-pass seam call count must be 1");
    assert_eq!(
        ev1.len(),
        1,
        "Stitched overlapping chunks must produce exactly 1 event"
    );
}

/// 6. O(N) Scalability Benchmark: MHT Click Train Detector & Contact Collator Fusion.
#[test]
fn gauntlet_scalability_o_n_mht_and_fusion() {
    let make_clicks = |count: usize| -> Vec<ClassifiedClick> {
        let mut clicks = Vec::with_capacity(count);
        // Generate regular 50 ms click trains separated by 5 s silent gaps so expired trains accumulate!
        let mut t = 0.0_f64;
        for i in 0..count {
            if i > 0 && i % 10 == 0 {
                t += 5.0; // > max_ici_ms (2.0 s) so previous train expires!
            } else {
                t += 0.05;
            }
            clicks.push(ClassifiedClick {
                click: ClickDetection {
                    peak_time_sec: t,
                    pk_pk_amplitude: 0.5,
                    peak_freq_hz: 35_000.0,
                    ici_ms: Some(50.0),
                    snr_db: 18.0,
                    event: DetectionEvent {
                        start_sec: t,
                        end_sec: t + 0.001,
                        low_freq_hz: 20_000.0,
                        high_freq_hz: 50_000.0,
                        peak_freq_hz: Some(35_000.0),
                        snr_db: 18.0,
                        confidence: 0.9,
                        label: "Delphinid_Click".into(),
                        detector: "SPICE".into(),
                        notes: String::new(),
                    },
                },
                species_class: "Delphinid_Click".into(),
                test_control_ratio_db: 12.0,
                sweep_rate_khz_per_ms: 0.0,
                waveform_snippet: vec![0.0; 16],
                spectrum_db: vec![-80.0, -70.0, -40.0, -20.0, -35.0, -60.0, -80.0, -85.0],
                train_id: None,
                cluster_id: None,
                bearing_deg: Some(60.0),
            });
        }
        clicks
    };

    // Compare 400 vs 2,000 clicks (5x input size -> O(N) gives ~5x, O(N^2) gives ~25x!)
    // Warm up once and take min-of-3 to filter out sub-2ms CI runner scheduling jitter.
    let mut c_warm = make_clicks(400);
    let _ = run_mht_click_train_detector(&mut c_warm, &MhtClickTrainConfig::default());

    let mut ms_small = f64::INFINITY;
    let mut small_trains = 0usize;
    for _ in 0..3 {
        let mut c_small = make_clicks(400);
        let t0 = Instant::now();
        let res_small = run_mht_click_train_detector(&mut c_small, &MhtClickTrainConfig::default());
        ms_small = ms_small.min(t0.elapsed().as_secs_f64() * 1000.0);
        small_trains = res_small.trains.len();
    }

    let mut ms_large = f64::INFINITY;
    let mut large_trains = 0usize;
    for _ in 0..3 {
        let mut c_large = make_clicks(2_000);
        let t1 = Instant::now();
        let res_large = run_mht_click_train_detector(&mut c_large, &MhtClickTrainConfig::default());
        ms_large = ms_large.min(t1.elapsed().as_secs_f64() * 1000.0);
        large_trains = res_large.trains.len();
    }
    let mht_ratio = ms_large / ms_small.max(0.05);

    // Contact Collator Fusion on 50,000 contacts spanning 7,200 s (2 hours)
    let contacts: Vec<DetectorContact> = (0..50_000)
        .map(|i| {
            let t = (i as f64 / 50_000.0) * 7_200.0;
            DetectorContact {
                start_sec: t,
                end_sec: t + 0.2,
                detector: if i % 2 == 0 {
                    "SPICE".into()
                } else {
                    "Whistle".into()
                },
                species_hint: "Tursiops_truncatus".into(),
                confidence: 0.85,
                weight: 1.0,
                is_veto: false,
            }
        })
        .collect();
    let _ = collate_and_classify_encounters(&contacts[..5_000], &EncounterWindowConfig::default());
    let mut ms_fusion = f64::INFINITY;
    let mut fusion_decisions = 0usize;
    for _ in 0..3 {
        let tf = Instant::now();
        let encs = collate_and_classify_encounters(&contacts, &EncounterWindowConfig::default());
        ms_fusion = ms_fusion.min(tf.elapsed().as_secs_f64() * 1000.0);
        fusion_decisions = encs.len();
    }

    println!(
        "[GAUNTLET SCALABILITY] MHT 400={:.1}ms ({} trains) | MHT 2000={:.1}ms ({} trains) | ratio={:.2}x (5x input)\n  Fusion 50k contacts / 2h = {:.1}ms ({} decisions)",
        ms_small,
        small_trains,
        ms_large,
        large_trains,
        mht_ratio,
        ms_fusion,
        fusion_decisions,
    );

    assert!(
        ms_large < 500.0 && (ms_large < 40.0 || mht_ratio <= 12.0),
        "MHT Click Train must be O(N) (<500 ms for 2k clicks, ratio <=12x for 5x input or <40 ms total), got {:.1} ms (ratio {:.2}x)",
        ms_large,
        mht_ratio
    );
    assert!(
        ms_fusion < 500.0,
        "Contact Collator Fusion on 50k contacts / 2h must be O(N log N) (<500 ms), got {:.1} ms",
        ms_fusion
    );
}

/// 7. Adversarial Localizer, ROCCA OOD Classifier & Nonlinear NLP Scale-Invariance Sensitivity.
#[test]
fn gauntlet_localizer_and_classifier_adversarial() {
    // (a) 2D TDOA with NaN hydrophone coord -> must return None
    let nan_hyds_2d = [[0.0, 0.0], [f64::NAN, 100.0], [50.0, 86.6]];
    let loc2_nan = localize_2d_tdoa(&nan_hyds_2d, &[0.01, 0.02], 1500.0);

    // (b) Physically impossible TDOA: baseline = 100 m -> max physical |dt| = 0.0667 s; supply 0.50 s (7.5x c!)
    let hyds_2d = [[0.0, 0.0], [100.0, 0.0], [50.0, 86.6]];
    let loc2_imp = localize_2d_tdoa(&hyds_2d, &[0.50, -0.45], 1500.0);
    let loc2_imp_ok = match &loc2_imp {
        None => true,
        Some(sol) => {
            !sol.converged
                && sol
                    .uncertainty_warning
                    .as_deref()
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .contains("impossible")
        }
    };

    let hyds_3d = [
        [0.0, 0.0, -50.0],
        [100.0, 0.0, -50.0],
        [50.0, 86.6, -50.0],
        [50.0, 28.9, -120.0],
    ];
    let loc3_imp = localize_3d_tdoa(&hyds_3d, &[0.50, -0.45, 0.40], 1500.0);
    let loc3_imp_ok = match &loc3_imp {
        Err(_) => true,
        Ok(sol) => {
            !sol.converged
                && sol
                    .uncertainty_warning
                    .as_deref()
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .contains("impossible")
        }
    };

    // (c) Stereo TDOA bearing on NaN-poisoned audio -> must return None (never Some(NaN))
    let mut ch0 = vec![0.1_f64; 512];
    let ch1 = vec![0.1_f64; 512];
    ch0[10] = f64::NAN;
    let brg_xcorr_nan = estimate_tdoa_bearing(&ch0, &ch1, 48_000.0, 1.5, 1500.0);
    let brg_gcc_nan = estimate_tdoa_bearing_gcc_phat(&ch0, &ch1, 48_000.0, 1.5, 1500.0, None);

    // (d) ROCCA OOD contour rejection: train 2 normal dolphin whistle classes (4–8 kHz & 10–16 kHz, 0.4–0.8 s)
    // then test an extreme out-of-distribution garbage contour (80 Hz flat, 0.005 s, 0 Hz range).
    let make_contour = |f_start: f64, f_end: f64, dur: f64| -> WhistleContour {
        let pts: Vec<(f64, f64)> = (0..12)
            .map(|k| {
                let u = k as f64 / 11.0;
                (u * dur, f_start + (f_end - f_start) * u)
            })
            .collect();
        WhistleContour {
            points_time_freq: pts,
            start_freq_hz: f_start,
            end_freq_hz: f_end,
            min_freq_hz: f_start.min(f_end),
            max_freq_hz: f_start.max(f_end),
            duration_sec: dur,
            mean_slope_hz_per_sec: (f_end - f_start) / dur.max(1e-6),
            inflection_points: 0,
            event: DetectionEvent {
                start_sec: 0.0,
                end_sec: dur,
                low_freq_hz: f_start.min(f_end),
                high_freq_hz: f_start.max(f_end),
                peak_freq_hz: Some(0.5 * (f_start + f_end)),
                snr_db: 12.0,
                confidence: 0.9,
                label: "Whistle".into(),
                detector: "WhistleMoan".into(),
                notes: String::new(),
            },
        }
    };
    let mut feats = Vec::new();
    let mut labels = Vec::new();
    for k in 0..10 {
        let j = k as f64 * 80.0;
        feats.push(extract_rocca_50_features(&make_contour(
            4000.0 + j,
            7500.0 + j,
            0.55,
        )));
        labels.push(0usize);
        feats.push(extract_rocca_50_features(&make_contour(
            11000.0 + j,
            15500.0 + j,
            0.45,
        )));
        labels.push(1usize);
    }
    let rf = train_rocca_rf(
        &feats,
        &labels,
        vec!["Tursiops_truncatus".into(), "Delphinus_delphis".into()],
        &RoccaRfConfig::default(),
    );
    let ood_contour = make_contour(80.0, 80.0, 0.005);
    let ood_pred = predict_whistle(&rf, &extract_rocca_50_features(&ood_contour));
    let rocca_ood_rejected = ood_pred
        .predicted_class
        .to_ascii_lowercase()
        .contains("unknown")
        || ood_pred
            .predicted_class
            .to_ascii_lowercase()
            .contains("ood");

    // (e) Nonlinear NLP scale-invariance sensitivity: synthetic subharmonic call (f0=1000 Hz + f0/2=500 Hz)
    // tested at loud (0.2x) AND quiet (0.002x = -54 dBFS) amplitude — must detect BOTH!
    let sr_nlp = 16_000.0;
    let n_nlp = (2.0 * sr_nlp) as usize;
    let mut rng = GauntletRng::new(0x0007_0910);
    let make_subharm = |amp: f64| -> Vec<f64> {
        let mut r = GauntletRng::new(0x0007_0910);
        (0..n_nlp)
            .map(|i| {
                let t = i as f64 / sr_nlp;
                let noise = amp * 0.015 * r.next_gaussian();
                if (0.5..=1.3).contains(&t) {
                    noise
                        + amp
                            * (1.0 * (TAU * 1000.0 * t).sin()
                                + 0.7 * (TAU * 2000.0 * t).sin()
                                + 0.65 * (TAU * 500.0 * t).sin()
                                + 0.45 * (TAU * 1500.0 * t).sin())
                } else {
                    noise
                }
            })
            .collect()
    };
    let _ = rng.next_u64();
    let nlp_loud = run_nonlinear_detector(&make_subharm(0.2), sr_nlp, &NlpConfig::default());
    let nlp_quiet = run_nonlinear_detector(&make_subharm(0.002), sr_nlp, &NlpConfig::default());

    println!(
        "[GAUNTLET ADVERSARIAL] loc2_nan_is_none={} loc2_imp_ok={} loc3_imp_ok={} brg_xcorr_nan={:?} brg_gcc_nan={:?}\n  rocca_ood_pred='{}' rejected={}\n  nlp_subharm: loud(0.2x)={} quiet(0.002x)={}",
        loc2_nan.is_none(),
        loc2_imp_ok,
        loc3_imp_ok,
        brg_xcorr_nan.is_none(),
        brg_gcc_nan.is_none(),
        ood_pred.predicted_class,
        rocca_ood_rejected,
        nlp_loud.detections.len(),
        nlp_quiet.detections.len(),
    );

    assert!(
        loc2_nan.is_none(),
        "localize_2d_tdoa must return None on NaN hydrophone coords"
    );
    assert!(
        loc2_imp_ok,
        "localize_2d_tdoa must reject or flag physically impossible TDOAs, got {:?}",
        loc2_imp
    );
    assert!(
        loc3_imp_ok,
        "localize_3d_tdoa must reject or flag physically impossible TDOAs, got {:?}",
        loc3_imp
    );
    assert!(
        brg_xcorr_nan.is_none(),
        "estimate_tdoa_bearing must return None on NaN input"
    );
    assert!(
        brg_gcc_nan.is_none(),
        "estimate_tdoa_bearing_gcc_phat must return None on NaN input"
    );
    assert!(
        rocca_ood_rejected,
        "ROCCA must reject extreme OOD noise contour instead of hallucinating '{}'",
        ood_pred.predicted_class
    );
    assert!(
        !nlp_loud.detections.is_empty() && !nlp_quiet.detections.is_empty(),
        "NLP must be scale-invariant: loud={} quiet={}",
        nlp_loud.detections.len(),
        nlp_quiet.detections.len()
    );
}
