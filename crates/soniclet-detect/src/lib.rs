pub mod airgun;
pub mod bled;
pub mod click_train;
pub mod fin_whale;
pub mod fish;
pub mod fusion;
pub mod localize;
pub mod nonlinear;
pub mod pamguard;
pub mod physics_bench;
pub mod rocca;
pub mod ship;
pub mod sperm_ipi;
pub mod spice;
pub mod telemetry;
pub mod types;
pub mod vad;
pub mod veto;
pub mod xcorr;

pub use airgun::{run_airgun_detector, AirgunConfig};
pub use bled::{run_bled, BledConfig};
pub use click_train::{
    reclassify_click_trains_offline, run_mht_click_train_detector, ClickTrainSummary,
    MhtClickTrainConfig, MhtClickTrainResult,
};
pub use fin_whale::{run_fin_whale_index, FinWhaleConfig, FinWhaleIndexResult};
pub use fish::{run_fish_chorus_detector, FishChorusBout, FishChorusConfig, FishChorusResult};
pub use fusion::{
    collate_and_classify_encounters, DetectorContact, EncounterDecision, EncounterWindowConfig,
};
pub use localize::{
    beamform_scan_response, delay_and_sum_beamform, estimate_multipath_range,
    estimate_multipath_range_with_depth, kalman_smooth_track_2d, localize_2d_tdoa,
    localize_3d_tdoa, localize_3d_tdoa_with_uncertainty, solve_tma_bearings, Localization2D,
    Localize3dResult, MultipathRangeResult, TmaObservation, TmaResult,
};
pub use nonlinear::{run_nonlinear_detector, NlpAnalysisResult, NlpConfig, NlpEvent, NlpKind};
pub use pamguard::{
    builtin_matched_template_pairs, chinese_whispers_cluster_clicks,
    classify_clicks_matched_template, classify_clicks_pamguard, denoise_spectrogram_4stage,
    estimate_tdoa_bearing, estimate_tdoa_bearing_gcc_phat, generate_blue_whale_bcall_template,
    generate_fish_chorus_template, identify_click_trains, match_click_waveform_template,
    run_gpl_detector, run_right_whale_upsweep_detector, run_whistle_and_moan, BearingEstimate,
    ClassifiedClick, GplConfig, MatchedTemplatePair, MatchedTemplateResult, PamGuardClickPreset,
    WhistleContour, WhistleMoanConfig,
};
pub use physics_bench::{
    format_benchmark_markdown, generate_synthetic_scene_by_id, match_events_iou,
    run_full_physics_benchmark, scene_baleen_sweep_and_long_call,
    scene_calibrated_spectral_and_filter, scene_coastal_reef_shrimp_and_dolphin,
    scene_dolphin_whistles_overlapping, scene_multi_hydrophone_moving_whale,
    scene_sperm_whale_ipi_and_echoes, EventMatchReport, GroundTruthEvent, PhysicsBenchmarkReport,
    SyntheticProofScene, SyntheticSceneMeta,
};
pub use rocca::{
    classify_encounter, extract_rocca_50_features, predict_whistle, train_rocca_rf,
    RoccaEncounterResult, RoccaFeatures, RoccaPrediction, RoccaRandomForest, RoccaRfConfig,
    FEATURE_NAMES as ROCCA_FEATURE_NAMES,
};
pub use ship::{run_ship_detector, ShipDetectorConfig};
pub use sperm_ipi::{estimate_sperm_whale_ipi, SpermIpiResult};
pub use spice::{
    compute_au_click_metrics, run_spice_batch_detector, run_spice_click_detector, AuClickMetrics,
    ClickDetection, SpiceBatchConfig, SpiceBatchOutput, SpiceClickConfig, SpiceClickFull,
    SpiceThresholdMode,
};
pub use telemetry::{
    compute_detection_microscope, compute_detector_sanity_report,
    compute_detector_telemetry_curves, DetectionMicroscopeBundle, DetectorSanityReport,
    DetectorTelemetryBundle, PhysicsMetricEntry, SanitySeverity, SanityWarning,
    TrackedContourOverlay, VetoReason, VetoedCandidate,
};
pub use types::DetectionEvent;
pub use vad::{run_vad_segmenter, VadConfig};
pub use veto::{
    compute_reef_snap_ecology, detect_and_mask_impulses, reef_ecology_to_csv,
    time_overlaps_veto_intervals, CavitationTiltFilter, ReefSnapEcology, VetoConfig, VetoResult,
};
pub use xcorr::{run_template_match, TemplateMatchConfig};
