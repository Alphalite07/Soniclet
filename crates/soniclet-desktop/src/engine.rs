use chrono::{DateTime, Duration, Timelike, Utc};
use serde::{Deserialize, Serialize};
use soniclet_ai::{
    apply_time_shift_jitter, encode_conv2d_sigmoid_mask_onnx, extract_builtin_acoustic_embedding,
    extract_contours_from_mask_2d, extract_mel_patch_2d_with_pcen, mine_background_windows,
    run_live_gold_standard_self_test, run_segmentation_mask_2d, train_agile_classifier,
    train_spec_cnn, AgileTrainConfig, ClassificationReport, ClusterPoint2D, EmbeddingItem,
    EpochMetrics, FlowGraph, NegativeMiningMode, NodeRunReport, OnnxSession,
    SegmentedWhistleContour, SimilarityHit, SimilarityIndex, SpecCnnConfig,
};
use soniclet_audio::{
    encode_playback_chunk_bytes, encode_playback_pcm_bytes, select_playback_samples,
    PlaybackSettings,
};
use soniclet_cache::{
    ActiveFilterSpec, MemoryBudgetConfig, MemoryPreset, PagedAudioEngine, WaveformMipmap,
};
use soniclet_core::{
    list_regional_presets, load_gold_standard_provenance, AcousticMedium, CalibrationMode,
    DiagnosticEntry, DiagnosticLog, SampleRepresentation, SelfTestCertificate,
    SensorCalibrationChain, Subsystem, TransferFunction, GOLD_STANDARD_PROVENANCE_JSON,
};
use soniclet_detect::{
    beamform_scan_response, builtin_matched_template_pairs, chinese_whispers_cluster_clicks,
    classify_clicks_matched_template, classify_clicks_pamguard, classify_encounter,
    compute_detection_microscope, compute_detector_sanity_report,
    compute_detector_telemetry_curves, compute_reef_snap_ecology, denoise_spectrogram_4stage,
    detect_and_mask_impulses, estimate_multipath_range, estimate_sperm_whale_ipi,
    estimate_tdoa_bearing, extract_rocca_50_features, generate_blue_whale_bcall_template,
    generate_fish_chorus_template, generate_synthetic_scene_by_id, identify_click_trains,
    localize_2d_tdoa, localize_3d_tdoa, match_click_waveform_template, predict_whistle,
    run_airgun_detector, run_bled, run_fin_whale_index, run_fish_chorus_detector, run_gpl_detector,
    run_mht_click_train_detector, run_nonlinear_detector, run_right_whale_upsweep_detector,
    run_ship_detector, run_spice_batch_detector, run_spice_click_detector, run_template_match,
    run_vad_segmenter, run_whistle_and_moan, solve_tma_bearings, time_overlaps_veto_intervals,
    train_rocca_rf, AirgunConfig, BledConfig, CavitationTiltFilter, ClassifiedClick,
    DetectionEvent, DetectorTelemetryBundle, FinWhaleConfig, FinWhaleIndexResult, FishChorusConfig,
    FishChorusResult, GplConfig, Localization2D, MhtClickTrainConfig, NlpConfig,
    PamGuardClickPreset, ReefSnapEcology, RoccaFeatures, RoccaRandomForest, RoccaRfConfig,
    ShipDetectorConfig, SpermIpiResult, SpiceBatchConfig, SpiceClickConfig, SpiceThresholdMode,
    TemplateMatchConfig, TmaObservation, TrackedContourOverlay, VadConfig, VetoConfig, VetoReason,
    VetoedCandidate, WhistleMoanConfig,
};
use soniclet_dsp::{
    analyze_traced_contour, compute_cepstrogram, compute_decidecade_bands,
    compute_ecoacoustic_indices, compute_hybrid_millidecades, compute_ltsa_columns,
    compute_mel_spectrogram, compute_morlet_scalogram, compute_pcen_spectrogram,
    compute_pitch_contour, compute_presence_bouts, compute_selection_metrics, compute_sonar_range,
    compute_soundscape_percentiles, compute_spectrogram, compute_welch_psd,
    compute_welch_psd_with_mode, decimate_signal, separate_hpss, spectral_gate_wiener,
    CepstrogramConfig, DecidecadeBand, DenoiseConfig, EcoacousticIndices, FilterBand, HpssMode,
    HybridMillidecadeBin, LtsaConfig, PcenConfig, SelectionMetrics, SonarRangeRequest,
    SoundscapePercentiles, SpectrogramConfig, WaveletConfig, WelchAveraging, WindowKind,
};
use soniclet_io::{parse_pgdf_bytes, UniversalAudioSource};
use soniclet_store::{
    build_reproducibility_pack_zip_bytes, compute_diel_activity, encode_tpws_mat_bytes,
    format_references_bibtex, format_references_markdown, format_references_ris, lookup_itis_tsn,
    render_verification_certificate_pdf_bytes, DielSummary, ReproPackInput, SelectionRecord,
    TpwsPayload,
};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use web_time::Instant;

/// Hard per-chunk frame cap (~12 MB f64) so no operation ever allocates hundreds of MB or full-file RAM.
const MAX_SINGLE_CHUNK_FRAMES: usize = 1_500_000;
/// Maximum uniformly stratified display detections kept in RAM for UI rendering.
const MAX_DISPLAY_DETECTIONS: usize = 20_000;
/// High scientific TPWS1.mat click cap for full-file odontocete surveys.
const MAX_SCIENTIFIC_TPWS: usize = 500_000;
/// Fixed temporal density histogram resolution across [0.0..file_duration_sec].
const DENSITY_HISTOGRAM_BINS: usize = 500;
/// Maximum cached spectrogram tiles in the in-memory LRU cache.
const MAX_TILE_LRU_ENTRIES: usize = 32;
/// High merged classified click cap for full-file odontocete surveys.
const MAX_MERGED_CLASSIFIED_CLICKS: usize = 5_000;
/// High merged bearing fix cap for multi-channel surveys.
const MAX_MERGED_BEARINGS: usize = 4_096;

#[inline]
fn sanitize_f64(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn sanitize_json_value(val: &mut serde_json::Value) {
    match val {
        serde_json::Value::Array(arr) => {
            for item in arr.iter_mut() {
                sanitize_json_value(item);
            }
        }
        serde_json::Value::Object(map) => {
            for v in map.values_mut() {
                sanitize_json_value(v);
            }
        }
        serde_json::Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    *val = serde_json::json!(0.0);
                }
            }
        }
        _ => {}
    }
}

/// Serialize any struct to JSON while recursively sanitizing any non-finite floats
/// so silent or edge windows never fail `serde_json::to_string`.
pub fn to_safe_json<T: Serialize>(val: &T) -> Result<String, String> {
    let mut v = serde_json::to_value(val).map_err(|e| format!("JSON serialization error: {e}"))?;
    sanitize_json_value(&mut v);
    serde_json::to_string(&v).map_err(|e| format!("JSON encode error: {e}"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioSessionInfo {
    pub name: String,
    pub sample_rate: u32,
    pub num_channels: u16,
    pub duration_sec: f64,
    pub total_frames: u64,
    pub container: String,
    pub is_lossy: bool,
    pub bits_per_sample: Option<u16>,
    pub start_utc: Option<String>,
    pub coastal_reef_impulse_rate_hz: f64,
    pub excess_kurtosis_2_20khz: f64,
    pub snaps_per_min: f64,
    pub vessel_floor_db: f64,
    pub recommended_shrimp_veto: bool,
    pub sample_repr: String,
    pub health_notes: Vec<String>,
    pub waveform_min: Vec<f32>,
    pub waveform_max: Vec<f32>,
    pub minimap_rms: Vec<f32>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveformWindowResponse {
    pub t_start: f64,
    pub t_end: f64,
    pub min: Vec<f32>,
    pub max: Vec<f32>,
    pub rms: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BearingPoint {
    pub time_sec: f64,
    pub bearing_deg: f64,
    pub confidence: f64,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressEventPayload {
    pub op: String,
    pub detector: String,
    pub pct: f64,
    pub processed_sec: f64,
    pub total_sec: f64,
    pub detections_so_far: usize,
    #[serde(default)]
    pub total_detections_found: usize,
    pub eta_sec: Option<f64>,
    pub stage: String,
    pub done: bool,
    pub cancelled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectorRunResponse {
    pub detections: Vec<DetectionEvent>,
    pub classified_clicks: Vec<ClassifiedClick>,
    #[serde(default)]
    pub click_waveforms: Vec<Vec<f32>>,
    #[serde(default)]
    pub click_spectra_db: Vec<Vec<f32>>,
    #[serde(default)]
    pub click_freqs_khz: Vec<f64>,
    #[serde(default)]
    pub vetoed_shrimp_count: usize,
    pub sperm_ipi: Option<SpermIpiResult>,
    pub fish_chorus: Option<FishChorusResult>,
    pub reef_ecology: Option<ReefSnapEcology>,
    pub bearings_deg: Vec<BearingPoint>,
    pub localization_2d: Option<Localization2D>,
    pub compute_ms: f64,
    pub summary: String,
    #[serde(default)]
    pub cancelled: bool,
    #[serde(default)]
    pub scanned_start_sec: f64,
    #[serde(default)]
    pub scanned_end_sec: f64,
    #[serde(default)]
    pub chunks_run: usize,
    #[serde(default)]
    pub diagnostic_note: Option<String>,
    #[serde(default)]
    pub density_histogram: Vec<u32>,
    #[serde(default)]
    pub total_detections_found: usize,
    #[serde(default)]
    pub downsampled_for_display: bool,
    #[serde(default)]
    pub telemetry: Option<DetectorTelemetryBundle>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectionMetricsResponse {
    pub metrics: SelectionMetrics,
    pub ecoacoustic: EcoacousticIndices,
    pub decidecades: Vec<DecidecadeBand>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoundscapeDielResponse {
    pub percentiles: SoundscapePercentiles,
    pub hms_bins: Vec<HybridMillidecadeBin>,
    pub fin_whale: FinWhaleIndexResult,
    pub ecoacoustic: EcoacousticIndices,
    pub diel: DielSummary,
    pub reef_ecology: ReefSnapEcology,
    pub welch_mode: String,
    pub welch_freqs_hz: Vec<f64>,
    pub welch_psd_db: Vec<f64>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowchartRunResponse {
    pub node_reports: Vec<NodeRunReport>,
    pub detections: Vec<DetectionEvent>,
    pub classified_clicks: Vec<ClassifiedClick>,
    pub bearings_time_deg: Vec<(f64, f64, String)>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AiTrainOptions {
    #[serde(default)]
    pub use_pcen: bool,
    #[serde(default)]
    pub neg_mining: Option<String>,
    #[serde(default)]
    pub neg_ratio: Option<f64>,
    #[serde(default)]
    pub time_jitter_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiTrainResponse {
    pub arch: String,
    pub labels: Vec<String>,
    pub history: Vec<EpochMetrics>,
    pub report: ClassificationReport,
    #[serde(rename = "macroPrAuc")]
    pub macro_pr_auc: f32,
    #[serde(rename = "optimalThreshold")]
    pub optimal_threshold: f32,
    #[serde(rename = "prCurve")]
    pub pr_curve: Vec<[f32; 2]>,
    #[serde(rename = "thresholdCurve")]
    pub threshold_curve: Vec<[f32; 4]>,
    pub cluster_pts: Vec<ClusterPoint2D>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentationScanResponse {
    pub mask_cols: usize,
    pub mask_rows: usize,
    pub t_start: f64,
    pub t_end: f64,
    pub f_min: f64,
    pub f_max: f64,
    pub mask_probs: Vec<f32>,
    pub detections: Vec<DetectionEvent>,
    pub contours: Vec<SegmentedWhistleContour>,
    pub diagnostic_note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimilarityPcaResponse {
    pub count: usize,
    pub cluster_pts: Vec<ClusterPoint2D>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimilaritySearchResponse {
    pub hits: Vec<SimilarityHit>,
    pub compute_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub cache_used_mb: f64,
    #[serde(default)]
    pub audio_cache_mb: f64,
    #[serde(default)]
    pub spec_cache_mb: f64,
    pub total_budget_mb: usize,
    pub system_ram_mb: usize,
    pub last_dsp_ms: f64,
    pub renderer: String,
    pub diagnostics: Vec<DiagnosticEntry>,
}

/// Stateful chunk-by-chunk detector job for non-blocking WASM stepping and unified streaming.
pub struct DetectorJobState {
    pub method: String,
    pub channel: usize,
    pub low_hz: f64,
    pub high_hz: f64,
    pub snr_db: f64,
    pub shrimp_veto: bool,
    pub denoise_enabled: bool,
    pub params_json: Option<String>,
    pub scan_start: f64,
    pub scan_end: f64,
    pub total_span: f64,
    pub max_chunk_sec: f64,
    pub step_sec: f64,
    pub cursor: f64,
    pub last_scanned_end: f64,
    pub chunks_run: usize,
    pub total_chunks_est: usize,
    pub done: bool,
    pub cancelled: bool,
    pub started_at: Instant,
    pub merged_dets: Vec<DetectionEvent>,
    pub merged_clicks: Vec<ClassifiedClick>,
    pub click_waveforms: Vec<Vec<f32>>,
    pub click_spectra_db: Vec<Vec<f32>>,
    pub click_freqs_khz: Vec<f64>,
    pub merged_tpws: Option<TpwsPayload>,
    pub total_vetoed: usize,
    pub last_sperm: Option<SpermIpiResult>,
    pub last_fish: Option<FishChorusResult>,
    pub last_reef: Option<ReefSnapEcology>,
    pub merged_bearings: Vec<BearingPoint>,
    pub last_loc: Option<Localization2D>,
    pub last_single_summary: Option<String>,
    pub max_signal_peak_db: f64,
    pub max_signal_rms_db: f64,
    pub sample_rate: f64,
    pub num_channels: u16,
    pub density_histogram: Vec<u32>,
    pub total_detections_found: usize,
    pub keep_stride: usize,
    pub seen_for_stride: usize,
    pub downsampled_for_display: bool,
    pub file_duration_sec: f64,
    pub merged_telemetry: Option<DetectorTelemetryBundle>,
}

impl DetectorJobState {
    fn push_deduped_detection(&mut self, d: DetectionEvent) {
        self.total_detections_found += 1;
        let bin = ((d.start_sec / self.file_duration_sec.max(1e-6)) * DENSITY_HISTOGRAM_BINS as f64)
            .floor()
            .clamp(0.0, (DENSITY_HISTOGRAM_BINS - 1) as f64) as usize;
        self.density_histogram[bin] = self.density_histogram[bin].saturating_add(1);

        let accept = self.seen_for_stride.is_multiple_of(self.keep_stride);
        self.seen_for_stride += 1;
        if accept {
            self.merged_dets.push(d);
            if self.merged_dets.len() >= MAX_DISPLAY_DETECTIONS {
                let mut write = 0usize;
                for read in (0..self.merged_dets.len()).step_by(2) {
                    self.merged_dets.swap(write, read);
                    write += 1;
                }
                self.merged_dets.truncate(write);
                self.keep_stride = self.keep_stride.saturating_mul(2);
                self.downsampled_for_display = true;
            }
        }
    }
}

/// Core Soniclet session engine shared identically across WASM and Native Desktop.
pub struct SonicletEngine {
    pub log: DiagnosticLog,
    pub memory_cfg: MemoryBudgetConfig,
    pub pager: Option<PagedAudioEngine>,
    pub mipmap: Option<Arc<WaveformMipmap>>,
    pub calibration: CalibrationMode,
    pub cal_version: u64,
    pub tile_lru: VecDeque<(String, Vec<u8>)>,
    pub similarity_index: SimilarityIndex,
    pub last_certificate: Option<SelfTestCertificate>,
    pub last_tpws: Option<TpwsPayload>,
    pub last_classified_clicks: Vec<ClassifiedClick>,
    pub last_click_freqs_khz: Vec<f64>,
    pub last_dsp_ms: f64,
    pub renderer: String,
    pub session_name: String,
    pub cancel_flag: Arc<AtomicBool>,
    pub active_detector_job: Option<DetectorJobState>,
    pub hpss_mode: HpssMode,
    pub pcen_config: PcenConfig,
}

impl Default for SonicletEngine {
    fn default() -> Self {
        Self::new("WebAssembly (soniclet-wasm)")
    }
}

impl SonicletEngine {
    pub fn new(renderer: impl Into<String>) -> Self {
        Self {
            log: DiagnosticLog::new(),
            memory_cfg: MemoryBudgetConfig::auto_detect(),
            pager: None,
            mipmap: None,
            calibration: CalibrationMode::Uncalibrated,
            cal_version: 0,
            tile_lru: VecDeque::with_capacity(MAX_TILE_LRU_ENTRIES),
            similarity_index: SimilarityIndex::new(),
            last_certificate: None,
            last_tpws: None,
            last_classified_clicks: Vec::new(),
            last_click_freqs_khz: Vec::new(),
            last_dsp_ms: 0.0,
            renderer: renderer.into(),
            session_name: String::new(),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            active_detector_job: None,
            hpss_mode: HpssMode::Off,
            pcen_config: PcenConfig::default(),
        }
    }

    #[allow(dead_code)]
    pub fn cancel_active_operation(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }

    pub fn reset_cancel(&self) {
        self.cancel_flag.store(false, Ordering::SeqCst);
    }

    pub fn load_source(
        &mut self,
        name: String,
        src: UniversalAudioSource,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let health = src
            .inspect_health()
            .map_err(|e| format!("Health inspection failed: {e}"))?;
        let mipmap = WaveformMipmap::build_streaming(&src, 0)
            .map_err(|e| format!("Waveform mipmap build failed: {e}"))?;
        let buckets = mipmap.query_envelope(0, src.meta.total_frames, 512);
        let waveform_min: Vec<f32> = buckets.iter().map(|b| sanitize_f32(b.min)).collect();
        let waveform_max: Vec<f32> = buckets.iter().map(|b| sanitize_f32(b.max)).collect();
        let minimap_rms: Vec<f32> = buckets.iter().map(|b| sanitize_f32(b.rms)).collect();
        let sample_repr = match src.meta.sample_repr {
            SampleRepresentation::RawAdcCounts { bits_per_sample } => {
                format!("raw_adc_{bits_per_sample}")
            }
            SampleRepresentation::NormalizedFullScale => "normalized_fs".to_string(),
        };

        let info = AudioSessionInfo {
            name: name.clone(),
            sample_rate: src.meta.sample_rate,
            num_channels: src.meta.num_channels,
            duration_sec: sanitize_f64(src.meta.duration_sec),
            total_frames: src.meta.total_frames,
            container: src.meta.container.display_name().to_string(),
            is_lossy: src.meta.is_lossy,
            bits_per_sample: src.meta.bits_per_sample,
            start_utc: src.meta.start_utc.map(|dt| dt.to_rfc3339()),
            coastal_reef_impulse_rate_hz: sanitize_f64(health.coastal_reef_impulse_rate_hz),
            excess_kurtosis_2_20khz: sanitize_f64(health.excess_kurtosis_2_20khz),
            snaps_per_min: sanitize_f64(health.snaps_per_min),
            vessel_floor_db: sanitize_f64(health.vessel_floor_db),
            recommended_shrimp_veto: health.recommended_shrimp_veto,
            sample_repr,
            health_notes: health.notes,
            waveform_min,
            waveform_max,
            minimap_rms,
            compute_ms: sanitize_f64(t0.elapsed().as_secs_f64() * 1000.0),
        };

        self.last_dsp_ms = info.compute_ms;
        self.session_name = name;
        self.pager = Some(PagedAudioEngine::with_memory_config(
            Arc::new(src),
            &self.memory_cfg,
        ));
        self.mipmap = Some(Arc::new(mipmap));
        self.tile_lru.clear();
        self.similarity_index = SimilarityIndex::new();

        to_safe_json(&info)
    }

    #[allow(dead_code)]
    pub fn fast_mipmap_tuple(&self) -> Option<(Arc<WaveformMipmap>, u32, f64, u64)> {
        let mipmap = self.mipmap.as_ref()?;
        let pager = self.pager.as_ref()?;
        let meta = &pager.source.meta;
        Some((
            Arc::clone(mipmap),
            meta.sample_rate,
            meta.duration_sec,
            meta.total_frames,
        ))
    }

    pub fn get_waveform_window(
        &self,
        channel: usize,
        start_sec: f64,
        end_sec: f64,
        bins: usize,
    ) -> Result<String, String> {
        let pager = self.require_pager()?;
        let meta = &pager.source.meta;
        let sr = meta.sample_rate as f64;
        let ch = channel.min(meta.num_channels.saturating_sub(1) as usize);
        let t0 = start_sec.clamp(0.0, meta.duration_sec.max(0.0));
        let t1 = end_sec.clamp(t0, meta.duration_sec.max(t0));
        let start_frame = (t0 * sr).floor() as u64;
        let end_frame = ((t1 * sr).ceil() as u64)
            .max(start_frame.saturating_add(1))
            .min(meta.total_frames);
        let n_bins = bins.clamp(16, 4096);

        if ch == 0 {
            let mipmap = self
                .mipmap
                .as_ref()
                .ok_or_else(|| "No waveform mipmap available".to_string())?;
            let buckets = mipmap.query_envelope(start_frame, end_frame, n_bins);
            let resp = WaveformWindowResponse {
                t_start: sanitize_f64(t0),
                t_end: sanitize_f64(t1),
                min: buckets.iter().map(|b| sanitize_f32(b.min)).collect(),
                max: buckets.iter().map(|b| sanitize_f32(b.max)).collect(),
                rms: buckets.iter().map(|b| sanitize_f32(b.rms)).collect(),
            };
            return to_safe_json(&resp);
        }

        // Multi-channel non-zero channel: compute envelope directly from cached pager window
        let total = (end_frame.saturating_sub(start_frame) as usize)
            .min(self.memory_cfg.max_viewport_frames())
            .max(1);
        let samples = pager
            .read_cached_window(ch, start_frame, total)
            .map_err(|e| format!("Channel {ch} waveform read failed: {e}"))?;
        let mut min_v = Vec::with_capacity(n_bins);
        let mut max_v = Vec::with_capacity(n_bins);
        let mut rms_v = Vec::with_capacity(n_bins);
        let n = samples.len();
        for b in 0..n_bins {
            let a = (b * n) / n_bins;
            let z = (((b + 1) * n) / n_bins).max(a + 1).min(n);
            if a >= z {
                min_v.push(0.0);
                max_v.push(0.0);
                rms_v.push(0.0);
                continue;
            }
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            let mut acc = 0.0;
            for &s in &samples[a..z] {
                let v = sanitize_f64(s);
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
                acc += v * v;
            }
            let cnt = (z - a) as f64;
            min_v.push(sanitize_f32(lo as f32));
            max_v.push(sanitize_f32(hi as f32));
            rms_v.push(sanitize_f32((acc / cnt).sqrt() as f32));
        }
        let resp = WaveformWindowResponse {
            t_start: sanitize_f64(t0),
            t_end: sanitize_f64(t1),
            min: min_v,
            max: max_v,
            rms: rms_v,
        };
        to_safe_json(&resp)
    }

    pub fn close_audio(&mut self) -> Result<String, String> {
        self.pager = None;
        self.mipmap = None;
        self.tile_lru.clear();
        self.similarity_index = SimilarityIndex::new();
        self.active_detector_job = None;
        self.session_name.clear();
        self.log.info(
            Subsystem::System,
            "Closed active audio session and freed caches",
        );
        Ok("closed".into())
    }

    pub fn set_calibration(
        &mut self,
        enabled: bool,
        sensitivity_db: f64,
        preamp_gain_db: f64,
        adc_v_peak: f64,
        medium: Option<String>,
    ) -> Result<String, String> {
        self.cal_version = self.cal_version.wrapping_add(1);
        if !enabled {
            self.calibration = CalibrationMode::Uncalibrated;
            self.log.info(
                Subsystem::System,
                "Calibration disabled (Uncalibrated dBFS)",
            );
            return to_safe_json(&serde_json::json!({ "mode": "uncalibrated" }));
        }
        let med = match medium
            .as_deref()
            .unwrap_or("water")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "air" => AcousticMedium::Air,
            _ => AcousticMedium::Water,
        };
        let chain = SensorCalibrationChain {
            medium: med,
            sensitivity_db_re_v_per_upa: sanitize_f64(sensitivity_db),
            preamp_gain_db: sanitize_f64(preamp_gain_db),
            adc_v_peak: sanitize_f64(adc_v_peak).max(1e-6),
        };
        self.calibration = CalibrationMode::SensorChain(chain);
        self.log.info(
            Subsystem::System,
            format!(
                "ISO 18405 calibration active: sens {:.1} dB, gain {:.1} dB, V_pk {:.3} V",
                chain.sensitivity_db_re_v_per_upa, chain.preamp_gain_db, chain.adc_v_peak
            ),
        );
        to_safe_json(&serde_json::json!({
            "mode": "sensor_chain",
            "sensitivity_db": chain.sensitivity_db_re_v_per_upa,
            "preamp_gain_db": chain.preamp_gain_db,
            "adc_v_peak": chain.adc_v_peak,
        }))
    }

    pub fn load_tf_text(
        &mut self,
        name: String,
        text: String,
        medium: Option<String>,
    ) -> Result<String, String> {
        let tf = TransferFunction::from_str_table(name.clone(), &text)
            .map_err(|e| format!("Failed to parse Triton .tf file '{name}': {e}"))?;
        let count = tf.freqs_hz.len();
        let min_hz = tf.freqs_hz.first().copied().unwrap_or(0.0);
        let max_hz = tf.freqs_hz.last().copied().unwrap_or(0.0);
        let med = match medium
            .as_deref()
            .unwrap_or("water")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "air" => AcousticMedium::Air,
            _ => AcousticMedium::Water,
        };
        self.calibration = CalibrationMode::TritonTf { tf, medium: med };
        self.cal_version = self.cal_version.wrapping_add(1);
        self.log.info(
            Subsystem::System,
            format!("Loaded Triton .tf curve '{name}' ({count} pts, {min_hz:.1}-{max_hz:.1} Hz)"),
        );
        to_safe_json(&serde_json::json!({
            "mode": "triton_tf",
            "name": name,
            "point_count": count,
            "min_hz": min_hz,
            "max_hz": max_hz,
        }))
    }

    pub fn clear_calibration(&mut self) -> Result<String, String> {
        self.calibration = CalibrationMode::Uncalibrated;
        self.cal_version = self.cal_version.wrapping_add(1);
        self.log.info(
            Subsystem::System,
            "Cleared calibration to Uncalibrated (dBFS)",
        );
        to_safe_json(&serde_json::json!({ "mode": "uncalibrated" }))
    }

    pub fn open_audio_bytes(&mut self, name: String, bytes: Vec<u8>) -> Result<String, String> {
        let src = UniversalAudioSource::from_bytes(&name, bytes, &self.log)
            .map_err(|e| format!("Failed to open audio '{name}': {e}"))?;
        self.load_source(name, src)
    }

    fn require_pager(&self) -> Result<&PagedAudioEngine, String> {
        self.pager
            .as_ref()
            .ok_or_else(|| "No audio file loaded".to_string())
    }

    fn parse_window_kind(kind: &str) -> WindowKind {
        match kind.trim().to_ascii_lowercase().as_str() {
            "hann" | "hann_symmetric" | "hannsymmetric" => WindowKind::HannSymmetric,
            "hann_periodic" | "hannperiodic" => WindowKind::HannPeriodic,
            "hamming" => WindowKind::Hamming,
            "blackman" | "blackman_harris" | "blackmanharris" => WindowKind::BlackmanHarris,
            "rect" | "rectangular" => WindowKind::Rectangular,
            _ => WindowKind::TritonHanning,
        }
    }

    fn parse_filter_spec(
        filter_mode: &str,
        low_hz: f64,
        high_hz: f64,
        sr: f64,
        ab_bypass: bool,
    ) -> Option<ActiveFilterSpec> {
        if ab_bypass {
            return None;
        }
        let nyq = sr * 0.5;
        let mode = filter_mode.trim().to_ascii_lowercase();
        let band = match mode.as_str() {
            "" | "none" | "off" | "bypass" => return None,
            "highpass" | "hp" => {
                let fc = low_hz.clamp(1.0, nyq * 0.95);
                FilterBand::Highpass { cutoff_hz: fc }
            }
            "lowpass" | "lp" => {
                let fc = high_hz.clamp(1.0, nyq * 0.95);
                FilterBand::Lowpass { cutoff_hz: fc }
            }
            "bandstop" | "notch" | "bs" => {
                let lo = low_hz.clamp(1.0, nyq * 0.92);
                let hi = high_hz.clamp(lo + 1.0, nyq * 0.95);
                FilterBand::Bandstop {
                    low_hz: lo,
                    high_hz: hi,
                }
            }
            "bandpass" | "bandpass_fir" | "bp" => {
                let lo = low_hz.clamp(1.0, nyq * 0.92);
                let hi = high_hz.clamp(lo + 1.0, nyq * 0.95);
                FilterBand::Bandpass {
                    low_hz: lo,
                    high_hz: hi,
                }
            }
            _ => return None,
        };
        Some(ActiveFilterSpec::ZeroPhaseButterworth { band, order: 4 })
    }

    /// Read a time window with optional display filter, shrimp veto, and Wiener spectral denoiser.
    #[allow(clippy::too_many_arguments)]
    pub fn read_processed_window(
        &self,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        filter_mode: &str,
        filter_low_hz: f64,
        filter_high_hz: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        denoise_strength: f64,
        ab_bypass: bool,
    ) -> Result<(Vec<f64>, f64, f64, f64), String> {
        let pager = self.require_pager()?;
        let meta = &pager.source.meta;
        let sr = meta.sample_rate as f64;
        let ch = channel.min(meta.num_channels.saturating_sub(1) as usize);
        let t0 = start_sec.clamp(0.0, meta.duration_sec.max(0.0));
        let span = span_sec.max(0.01).min((meta.duration_sec - t0).max(0.01));
        let start_frame = (t0 * sr).floor() as u64;
        let max_frames = self
            .memory_cfg
            .max_viewport_frames()
            .min(MAX_SINGLE_CHUNK_FRAMES);
        let req_frames = ((span * sr).ceil() as usize).clamp(1, max_frames);

        let filter =
            Self::parse_filter_spec(filter_mode, filter_low_hz, filter_high_hz, sr, ab_bypass);
        let mut samples = pager
            .read_filtered_window(ch, start_frame, req_frames, filter)
            .map_err(|e| format!("Audio read failed: {e}"))?;

        if !ab_bypass {
            if shrimp_veto && samples.len() >= 64 {
                let veto = detect_and_mask_impulses(&samples, sr, &VetoConfig::default());
                samples = veto.cleaned_samples;
            }
            if denoise_enabled && samples.len() >= 128 {
                let strength = if denoise_strength.is_finite() {
                    denoise_strength.clamp(0.5, 5.0)
                } else {
                    1.5
                };
                let dcfg = DenoiseConfig {
                    nfft: 1024.min(samples.len().next_power_of_two() / 2).max(64),
                    oversubtraction: strength,
                    ..DenoiseConfig::default()
                };
                samples = spectral_gate_wiener(&samples, sr, &dcfg);
            }
            if self.hpss_mode != HpssMode::Off && samples.len() >= 128 {
                let hpss_nfft = 1024.min(samples.len().next_power_of_two() / 2).max(64);
                samples = separate_hpss(&samples, hpss_nfft, hpss_nfft / 4, self.hpss_mode);
            }
        }

        let actual_end = t0 + (samples.len() as f64 / sr);
        Ok((samples, sr, t0, actual_end))
    }

    /// Encode a column-major `[col * rows + row]` matrix into the shared 48-byte LE header
    /// + row-major `[row * cols + col]` `f32` little-endian binary wire format.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tile_binary(
        cols: usize,
        rows: usize,
        t_start_sec: f64,
        t_end_sec: f64,
        f_min_hz: f64,
        f_max_hz: f64,
        compute_ms: f64,
        col_major_db: &[f32],
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(48 + rows * cols * 4);
        out.extend_from_slice(&(cols as u32).to_le_bytes());
        out.extend_from_slice(&(rows as u32).to_le_bytes());
        out.extend_from_slice(&t_start_sec.to_le_bytes());
        out.extend_from_slice(&t_end_sec.to_le_bytes());
        out.extend_from_slice(&f_min_hz.to_le_bytes());
        out.extend_from_slice(&f_max_hz.to_le_bytes());
        out.extend_from_slice(&compute_ms.to_le_bytes());
        for row in 0..rows {
            for col in 0..cols {
                let v = col_major_db
                    .get(col * rows + row)
                    .copied()
                    .unwrap_or(-120.0);
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    fn store_tile_lru(&mut self, key: String, bytes: &[u8]) {
        if self.tile_lru.len() >= MAX_TILE_LRU_ENTRIES {
            self.tile_lru.pop_front();
        }
        self.tile_lru.push_back((key, bytes.to_vec()));
    }

    /// Compute exact OpenGL texel-edge time bounds `[t_start, t_end]` for an STFT tile
    /// whose column `c` (`0..ntime`) is centered at `buffer_t_start + (c * hop + 0.5 * win_len) / sr`.
    /// Because hardware `GL_TEXTURE_2D` places texel `c` at `u = (c + 0.5) / ntime`, mapping
    /// `u = 0` to `t_first_center - 0.5 * dt_hop` and `u = 1` to `t_last_center + 0.5 * dt_hop`
    /// eliminates any half-window horizontal shift across all NFFT/overlap/sample-rate settings.
    #[inline]
    fn exact_stft_tile_bounds(
        buffer_t_start: f64,
        ntime: usize,
        win_len: usize,
        overlap_pct: f64,
        sr: f64,
    ) -> (f64, f64) {
        let overlap_samples =
            ((overlap_pct.clamp(0.0, 99.0) / 100.0) * win_len as f64).round() as usize;
        let hop = (win_len - overlap_samples).max(1);
        let t_first_center = buffer_t_start + (0.5 * win_len as f64) / sr;
        let dt_hop = (hop as f64) / sr;
        if ntime <= 1 {
            let half_w = 0.5 * (win_len as f64 / sr);
            (t_first_center - half_w, t_first_center + half_w)
        } else {
            (
                t_first_center - 0.5 * dt_hop,
                t_first_center + ((ntime as f64) - 0.5) * dt_hop,
            )
        }
    }

    /// Reflection-pad a signal slice on the left/right so centered STFT windows cover viewport edges cleanly.
    fn reflect_pad_signal(samples: &[f64], pad_left: usize, pad_right: usize) -> Vec<f64> {
        let n = samples.len();
        if n == 0 || (pad_left == 0 && pad_right == 0) {
            return samples.to_vec();
        }
        let mut out = Vec::with_capacity(pad_left + n + pad_right);
        for k in (1..=pad_left).rev() {
            let idx = if n > 1 { k.min(n - 1) } else { 0 };
            out.push(samples[idx]);
        }
        out.extend_from_slice(samples);
        for k in 1..=pad_right {
            let idx = if n > 1 {
                n.saturating_sub(1 + k.min(n - 1))
            } else {
                0
            };
            out.push(samples[idx]);
        }
        out
    }

    /// Read a centered segment of length `seg_len` centered at `center_frame` (in file samples),
    /// clamping/reflection-padding cleanly at file start or EOF so every strided texel `c` sits at exact `t_c`.
    fn read_centered_segment(
        pager: &PagedAudioEngine,
        ch: usize,
        center_frame: i64,
        seg_len: usize,
        total_frames: u64,
        filter: Option<ActiveFilterSpec>,
    ) -> Result<Vec<f64>, String> {
        let half = (seg_len / 2) as i64;
        let win_start = center_frame - half;
        let win_end = win_start + seg_len as i64;
        let read_start = win_start.max(0) as u64;
        let read_end = (win_end.max(0) as u64).min(total_frames);
        let pad_left = (-win_start).max(0) as usize;
        let read_len = read_end.saturating_sub(read_start) as usize;
        let mut core = if read_len > 0 {
            pager
                .read_filtered_window(ch, read_start, read_len, filter)
                .map_err(|e| format!("Centered strided read failed: {e}"))?
        } else {
            Vec::new()
        };
        let pad_right = seg_len.saturating_sub(pad_left + core.len());
        if pad_left == 0 && pad_right == 0 && core.len() == seg_len {
            return Ok(core);
        }
        if core.is_empty() {
            core.resize(seg_len, 0.0);
            return Ok(core);
        }
        let mut padded = Self::reflect_pad_signal(&core, pad_left, pad_right);
        padded.resize(seg_len, 0.0);
        Ok(padded)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_spectrogram_tile(
        &mut self,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        nfft: usize,
        window_len: Option<usize>,
        overlap_pct: f64,
        window_kind: String,
        filter_mode: String,
        filter_low_hz: f64,
        filter_high_hz: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        denoise_strength: f64,
        ab_bypass: bool,
        interactive: Option<bool>,
    ) -> Result<Vec<u8>, String> {
        let t0 = Instant::now();
        let (sr, duration_sec, total_frames, num_channels, repr) = {
            let pager = self.require_pager()?;
            let m = &pager.source.meta;
            (
                m.sample_rate as f64,
                m.duration_sec,
                m.total_frames,
                m.num_channels,
                m.sample_repr,
            )
        };
        let ch = channel.min(num_channels.saturating_sub(1) as usize);
        let t_start_clamped = start_sec.clamp(0.0, duration_sec.max(0.0));
        let span_clamped = span_sec
            .max(0.01)
            .min((duration_sec - t_start_clamped).max(0.01));
        let start_frame = (t_start_clamped * sr).floor() as u64;
        let frame_count =
            ((span_clamped * sr).ceil() as u64).min(total_frames.saturating_sub(start_frame));
        let is_interactive = interactive.unwrap_or(false);

        let cache_key = format!(
            "{}|{}|{}|{}|{:?}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            ch,
            (t_start_clamped * 1000.0).round() as i64,
            (span_clamped * 1000.0).round() as i64,
            nfft,
            window_len,
            (overlap_pct * 10.0).round() as i64,
            window_kind,
            filter_mode,
            filter_low_hz.round() as i64,
            filter_high_hz.round() as i64,
            shrimp_veto,
            denoise_enabled,
            (denoise_strength * 10.0).round() as i64,
            ab_bypass,
            is_interactive,
            self.cal_version,
            self.hpss_mode.as_str()
        );
        if let Some(pos) = self.tile_lru.iter().position(|(k, _)| k == &cache_key) {
            if let Some(entry) = self.tile_lru.remove(pos) {
                let bytes = entry.1.clone();
                self.tile_lru.push_back(entry);
                self.last_dsp_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return Ok(bytes);
            }
        }

        let target_cols: usize = if is_interactive { 640 } else { 1200 };
        let nfft_adaptive = nfft.clamp(16, 8192);
        let nfft_adaptive = if nfft_adaptive.is_multiple_of(2) {
            nfft_adaptive
        } else {
            nfft_adaptive.saturating_sub(1).max(16)
        };
        let hop_frames = ((nfft_adaptive as f64) * (1.0 - overlap_pct.clamp(0.0, 99.0) / 100.0))
            .round()
            .max(1.0) as u64;
        let est_cols = frame_count / hop_frames;

        // Viewport-adaptive exact full-span strided STFT:
        // Prevents 15.625 s truncation on 96 kHz 16-31 s views AND avoids redundant FFTs on wide views.
        // Packs all `target_cols` windows into one contiguous buffer so `compute_spectrogram` plans the FFT
        // ONCE and executes all columns in parallel (Rayon on desktop, tight loop on WASM) in < 15 ms!
        if frame_count > MAX_SINGLE_CHUNK_FRAMES as u64 || est_cols > (target_cols as u64 * 2) {
            let pager = self.require_pager()?;
            let win_eff = window_len.filter(|&w| w >= 4 && w <= nfft_adaptive);
            let seg_len = win_eff.unwrap_or(nfft_adaptive);
            let cfg = SpectrogramConfig {
                nfft: nfft_adaptive,
                overlap_pct: 0.0,
                window: Self::parse_window_kind(&window_kind),
                detrend_mean: true,
                window_len: win_eff,
            };
            let nfreq = nfft_adaptive / 2 + 1;
            let num_cols = target_cols;
            let filter =
                Self::parse_filter_spec(&filter_mode, filter_low_hz, filter_high_hz, sr, ab_bypass);

            let t_end_actual = t_start_clamped + (frame_count as f64 / sr);
            let actual_span = (t_end_actual - t_start_clamped).max(1e-6);
            let mut packed = Vec::with_capacity(num_cols * seg_len);
            for c in 0..num_cols {
                // Exact OpenGL texel-center timestamp: u = (c + 0.5) / num_cols
                let t_c = t_start_clamped + ((c as f64 + 0.5) / num_cols as f64) * actual_span;
                let center_frame = (t_c * sr).round() as i64;
                let mut seg = Self::read_centered_segment(
                    pager,
                    ch,
                    center_frame,
                    seg_len,
                    total_frames,
                    filter,
                )?;
                if !ab_bypass && shrimp_veto && seg.len() >= 64 {
                    let veto = detect_and_mask_impulses(&seg, sr, &VetoConfig::default());
                    seg = veto.cleaned_samples;
                    if seg.len() < seg_len {
                        seg.resize(seg_len, 0.0);
                    }
                }
                packed.extend_from_slice(&seg[..seg_len]);
            }

            let spec = compute_spectrogram(&packed, sr, &cfg, &self.calibration, repr)
                .map_err(|e| format!("Strided spectrogram batch failed: {e}"))?;

            let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.last_dsp_ms = compute_ms;
            let bytes = Self::encode_tile_binary(
                spec.ntime,
                nfreq,
                t_start_clamped,
                t_end_actual,
                0.0,
                sr * 0.5,
                compute_ms,
                &spec.psd_db_f32,
            );
            self.store_tile_lru(cache_key, &bytes);
            return Ok(bytes);
        }

        // Read with symmetric half-window halo so STFT column centers cover [t_start_clamped, t_end]
        // with zero edge gaps and exact texel-center timestamp alignment (zero N_fft/2 shift!).
        let est_nfft = nfft.clamp(16, 65_536);
        let est_win_len = window_len
            .filter(|&w| w >= 4 && w <= est_nfft)
            .unwrap_or(est_nfft);
        let halo_samps = est_win_len / 2;
        let halo_sec = (halo_samps as f64) / sr;
        let req_end_sec = (t_start_clamped + span_clamped).min(duration_sec);
        let read_req_start = (t_start_clamped - halo_sec).max(0.0);
        let read_req_end = (req_end_sec + halo_sec).min(duration_sec);
        let read_req_span = (read_req_end - read_req_start).max(0.01);

        let (raw_samples, sr, read_t_start, read_t_end) = self.read_processed_window(
            channel,
            read_req_start,
            read_req_span,
            &filter_mode,
            filter_low_hz,
            filter_high_hz,
            shrimp_veto,
            denoise_enabled,
            denoise_strength,
            ab_bypass,
        )?;

        let pad_left_sec = (halo_sec - (t_start_clamped - read_t_start).max(0.0)).max(0.0);
        let pad_right_sec = (halo_sec - (read_t_end - req_end_sec).max(0.0)).max(0.0);
        let pad_left = (pad_left_sec * sr).round() as usize;
        let pad_right = (pad_right_sec * sr).round() as usize;
        let samples = Self::reflect_pad_signal(&raw_samples, pad_left, pad_right);
        let padded_t_start = read_t_start - (pad_left as f64 / sr);

        let nfft_eff = nfft.clamp(16, 65_536).min(samples.len().max(16));
        let nfft_eff = if nfft_eff.is_multiple_of(2) {
            nfft_eff
        } else {
            nfft_eff.saturating_sub(1).max(16)
        };
        let win_len_opt = window_len.filter(|&w| w >= 4 && w <= nfft_eff);
        let win_len_eff = win_len_opt.unwrap_or(nfft_eff);
        let cfg = SpectrogramConfig {
            nfft: nfft_eff,
            overlap_pct: overlap_pct.clamp(0.0, 99.0),
            window: Self::parse_window_kind(&window_kind),
            detrend_mean: true,
            window_len: win_len_opt,
        };

        let spec = compute_spectrogram(&samples, sr, &cfg, &self.calibration, repr)
            .map_err(|e| format!("Spectrogram failed: {e}"))?;
        let (tile_t_start, tile_t_end) = Self::exact_stft_tile_bounds(
            padded_t_start,
            spec.ntime,
            win_len_eff,
            cfg.overlap_pct,
            sr,
        );

        // Cap emitted GPU texture columns to <= 1536 via peak-preserving column pooling
        // so WebGL2 texture upload stays fast and never exceeds MAX_TEXTURE_SIZE.
        let (emit_cols, emit_data): (usize, Vec<f32>) = if spec.ntime > 1536 {
            let target = 1024usize;
            let nfreq = spec.nfreq;
            let mut pooled = vec![f32::NEG_INFINITY; target * nfreq];
            for tc in 0..target {
                let c0 = (tc * spec.ntime) / target;
                let c1 = (((tc + 1) * spec.ntime) / target)
                    .max(c0 + 1)
                    .min(spec.ntime);
                for c in c0..c1 {
                    let src_base = c * nfreq;
                    let dst_base = tc * nfreq;
                    for r in 0..nfreq {
                        let v = spec.psd_db_f32[src_base + r];
                        if v > pooled[dst_base + r] {
                            pooled[dst_base + r] = v;
                        }
                    }
                }
            }
            (target, pooled)
        } else {
            (spec.ntime, spec.psd_db_f32)
        };

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        let bytes = Self::encode_tile_binary(
            emit_cols,
            spec.nfreq,
            tile_t_start,
            tile_t_end,
            0.0,
            sr * 0.5,
            compute_ms,
            &emit_data,
        );
        self.store_tile_lru(cache_key, &bytes);
        Ok(bytes)
    }

    pub fn compute_transform_tile(
        &mut self,
        kind: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        nfft: usize,
    ) -> Result<Vec<u8>, String> {
        let t0 = Instant::now();
        let (sr, duration_sec, total_frames, num_channels, repr) = {
            let pager = self.require_pager()?;
            let m = &pager.source.meta;
            (
                m.sample_rate as f64,
                m.duration_sec,
                m.total_frames,
                m.num_channels,
                m.sample_repr,
            )
        };
        let ch = channel.min(num_channels.saturating_sub(1) as usize);
        let t_start_clamped = start_sec.clamp(0.0, duration_sec.max(0.0));
        let span_clamped = span_sec
            .max(0.01)
            .min((duration_sec - t_start_clamped).max(0.01));
        let start_frame = (t_start_clamped * sr).floor() as u64;
        let frame_count =
            ((span_clamped * sr).ceil() as u64).min(total_frames.saturating_sub(start_frame));
        let kind_lc = kind.trim().to_ascii_lowercase();

        let cache_key = if kind_lc == "pcen" {
            format!(
                "xfm|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
                kind_lc,
                ch,
                (t_start_clamped * 1000.0).round() as i64,
                (span_clamped * 1000.0).round() as i64,
                nfft,
                self.cal_version,
                self.hpss_mode.as_str(),
                (self.pcen_config.time_constant_sec * 1e4).round() as i64,
                (self.pcen_config.gain * 1e4).round() as i64,
                (self.pcen_config.bias * 1e4).round() as i64,
                (self.pcen_config.power * 1e4).round() as i64,
            )
        } else {
            format!(
                "xfm|{}|{}|{}|{}|{}|{}|{}",
                kind_lc,
                ch,
                (t_start_clamped * 1000.0).round() as i64,
                (span_clamped * 1000.0).round() as i64,
                nfft,
                self.cal_version,
                self.hpss_mode.as_str(),
            )
        };
        if let Some(pos) = self.tile_lru.iter().position(|(k, _)| k == &cache_key) {
            if let Some(entry) = self.tile_lru.remove(pos) {
                let bytes = entry.1.clone();
                self.tile_lru.push_back(entry);
                self.last_dsp_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return Ok(bytes);
            }
        }

        // O(1)-RAM strided Morlet scalogram for wide windows (> 262_144 frames, e.g. >5.5 s @ 48 kHz):
        // Uses exact continuous Morlet CWT below 262k frames for zero chunk-seam artifacts,
        // and bounded strided CWT on very wide multi-minute views.
        if matches!(kind_lc.as_str(), "wavelet" | "scalogram" | "morlet") && frame_count > 262_144 {
            let pager = self.require_pager()?;
            let num_cols = 256usize;
            let seg_len = 128usize;
            let max_offset = frame_count.saturating_sub(seg_len as u64);
            let mut packed = Vec::with_capacity(num_cols * seg_len);
            for c in 0..num_cols {
                let off = (c as u64).saturating_mul(max_offset) / ((num_cols - 1) as u64);
                let mut seg = pager
                    .read_cached_window(ch, start_frame.saturating_add(off), seg_len)
                    .map_err(|e| format!("Strided wavelet read failed: {e}"))?;
                if seg.len() < seg_len {
                    seg.resize(seg_len, 0.0);
                }
                packed.extend_from_slice(&seg[..seg_len]);
            }
            let f_min_hz = (50.0_f64).min(sr * 0.05).max(1.0);
            let f_max_hz = (sr * 0.48).max(f_min_hz + 1.0);
            let wcfg = WaveletConfig {
                f_min_hz,
                f_max_hz,
                num_voices: 48,
                omega0: 6.0,
                time_stride: seg_len,
            };
            let mut sc = compute_morlet_scalogram(&packed, sr, &wcfg)
                .map_err(|e| format!("Strided Morlet scalogram failed: {e}"))?;
            // Normalize Morlet |W|^2 dB to STFT PSD-comparable physical dBFS / calibrated dB scale
            let sr_db = 10.0 * sr.max(1.0).log10();
            for v_idx in 0..sc.nfreq {
                let f_v = sc.freqs_hz.get(v_idx).copied().unwrap_or(f_min_hz);
                let shift = (self.calibration.psd_db_offset_at(f_v, repr) - sr_db) as f32;
                for col in 0..sc.ntime {
                    sc.magnitude_db_f32[col * sc.nfreq + v_idx] += shift;
                }
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.last_dsp_ms = ms;
            let t_end_actual = t_start_clamped + (frame_count as f64 / sr);
            let f_min = sc.freqs_hz.first().copied().unwrap_or(f_min_hz);
            let f_max = sc.freqs_hz.last().copied().unwrap_or(f_max_hz);
            let bytes = Self::encode_tile_binary(
                sc.ntime,
                sc.nfreq,
                t_start_clamped,
                t_end_actual,
                f_min,
                f_max,
                ms,
                &sc.magnitude_db_f32,
            );
            self.store_tile_lru(cache_key, &bytes);
            return Ok(bytes);
        }

        // O(1)-RAM strided chunked path for wide viewports (> MAX_SINGLE_CHUNK_FRAMES, e.g. 345 MB–50 GB files)
        if frame_count > MAX_SINGLE_CHUNK_FRAMES as u64
            && matches!(
                kind_lc.as_str(),
                "ltsa" | "mel" | "cepstrogram" | "cepstrum" | "pcen"
            )
        {
            let pager = self.require_pager()?;
            let nfft_eff = nfft.clamp(64, 8192);
            let nfft_eff = if nfft_eff.is_multiple_of(2) {
                nfft_eff
            } else {
                nfft_eff.saturating_sub(1).max(64)
            };
            let t_end_actual = t_start_clamped + (frame_count as f64 / sr);

            let bytes = if kind_lc == "ltsa" {
                let num_cols = 600usize;
                let frames_per_col = (2048 / nfft_eff).clamp(1, 2);
                let seg_len = frames_per_col * nfft_eff;
                let max_offset = frame_count.saturating_sub(seg_len as u64);
                let mut packed = Vec::with_capacity(num_cols * seg_len);
                for c in 0..num_cols {
                    let off = (c as u64).saturating_mul(max_offset) / ((num_cols - 1) as u64);
                    let mut seg = pager
                        .read_cached_window(ch, start_frame.saturating_add(off), seg_len)
                        .map_err(|e| format!("Strided LTSA read failed: {e}"))?;
                    if seg.len() < seg_len {
                        seg.resize(seg_len, 0.0);
                    }
                    packed.extend_from_slice(&seg[..seg_len]);
                }
                let ltsa = compute_ltsa_columns(
                    &packed,
                    sr,
                    &LtsaConfig {
                        tave_sec: ((frames_per_col as f64) + 0.1) * (nfft_eff as f64) / sr,
                        nfft: nfft_eff,
                        window: WindowKind::TritonHanning,
                        detrend_mean: true,
                    },
                    &self.calibration,
                    repr,
                )
                .map_err(|e| format!("Strided LTSA batch failed: {e}"))?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                Self::encode_tile_binary(
                    ltsa.ntime,
                    ltsa.nfreq,
                    t_start_clamped,
                    t_end_actual,
                    0.0,
                    sr * 0.5,
                    ms,
                    &ltsa.data_db_f32,
                )
            } else if kind_lc == "mel" {
                let num_cols = 512usize;
                let n_mels = 64usize;
                let max_offset = frame_count.saturating_sub(nfft_eff as u64);
                let mut packed = Vec::with_capacity(num_cols * nfft_eff);
                for c in 0..num_cols {
                    let off = (c as u64).saturating_mul(max_offset) / ((num_cols - 1) as u64);
                    let mut seg = pager
                        .read_cached_window(ch, start_frame.saturating_add(off), nfft_eff)
                        .map_err(|e| format!("Strided Mel read failed: {e}"))?;
                    if seg.len() < nfft_eff {
                        seg.resize(nfft_eff, 0.0);
                    }
                    packed.extend_from_slice(&seg[..nfft_eff]);
                }
                let cfg = SpectrogramConfig {
                    nfft: nfft_eff,
                    overlap_pct: 0.0,
                    window: WindowKind::TritonHanning,
                    detrend_mean: true,
                    window_len: None,
                };
                let sp = compute_spectrogram(&packed, sr, &cfg, &self.calibration, repr)
                    .map_err(|e| format!("Strided Mel STFT failed: {e}"))?;
                let mel = compute_mel_spectrogram(&sp, n_mels, 0.0, sr * 0.5);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                Self::encode_tile_binary(
                    sp.ntime,
                    n_mels,
                    t_start_clamped,
                    t_end_actual,
                    0.0,
                    sr * 0.5,
                    ms,
                    &mel,
                )
            } else if kind_lc == "pcen" {
                let num_cols = 600usize;
                let max_offset = frame_count.saturating_sub(nfft_eff as u64);
                let mut packed = Vec::with_capacity(num_cols * nfft_eff);
                for c in 0..num_cols {
                    let off = (c as u64).saturating_mul(max_offset) / ((num_cols - 1) as u64);
                    let mut seg = pager
                        .read_cached_window(ch, start_frame.saturating_add(off), nfft_eff)
                        .map_err(|e| format!("Strided PCEN read failed: {e}"))?;
                    if seg.len() < nfft_eff {
                        seg.resize(nfft_eff, 0.0);
                    }
                    packed.extend_from_slice(&seg[..nfft_eff]);
                }
                let pcen = compute_pcen_spectrogram(&packed, sr, nfft_eff, 0.0, &self.pcen_config)
                    .map_err(|e| format!("Strided PCEN failed: {e}"))?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                Self::encode_tile_binary(
                    pcen.ntime,
                    pcen.nfreq,
                    t_start_clamped,
                    t_end_actual,
                    0.0,
                    sr * 0.5,
                    ms,
                    &pcen.pcen_display_db_f32,
                )
            } else {
                // Strided cepstrogram
                let num_cols = 512usize;
                let max_offset = frame_count.saturating_sub(nfft_eff as u64);
                let mut packed = Vec::with_capacity(num_cols * nfft_eff);
                for c in 0..num_cols {
                    let off = (c as u64).saturating_mul(max_offset) / ((num_cols - 1) as u64);
                    let mut seg = pager
                        .read_cached_window(ch, start_frame.saturating_add(off), nfft_eff)
                        .map_err(|e| format!("Strided Cepstrogram read failed: {e}"))?;
                    if seg.len() < nfft_eff {
                        seg.resize(nfft_eff, 0.0);
                    }
                    packed.extend_from_slice(&seg[..nfft_eff]);
                }
                let ccfg = CepstrogramConfig {
                    nfft: nfft_eff,
                    overlap_pct: 0.0,
                    min_quefrency_ms: 0.5,
                    max_quefrency_ms: 12.0,
                };
                let cep = compute_cepstrogram(&packed, sr, &ccfg)
                    .map_err(|e| format!("Strided Cepstrogram failed: {e}"))?;
                let q_min = cep.quefrencies_ms.first().copied().unwrap_or(0.5);
                let q_max = cep.quefrencies_ms.last().copied().unwrap_or(12.0);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                Self::encode_tile_binary(
                    cep.ntime,
                    cep.nquef.max(1),
                    t_start_clamped,
                    t_end_actual,
                    q_min,
                    q_max,
                    ms,
                    &cep.cepstrum_f32,
                )
            };
            self.store_tile_lru(cache_key, &bytes);
            return Ok(bytes);
        }

        let (samples, sr, t_start, t_end) = self.read_processed_window(
            channel, start_sec, span_sec, "none", 0.0, 0.0, false, false, 1.5, true,
        )?;
        let nfft_eff = nfft.clamp(64, 16_384).min(samples.len().max(64));
        let nfft_eff = if nfft_eff.is_multiple_of(2) {
            nfft_eff
        } else {
            nfft_eff.saturating_sub(1).max(64)
        };

        let bytes = match kind_lc.as_str() {
            "ltsa" => {
                let dur = samples.len() as f64 / sr;
                let tave = (dur / 240.0).max(nfft_eff as f64 / sr);
                let ltsa = compute_ltsa_columns(
                    &samples,
                    sr,
                    &LtsaConfig {
                        tave_sec: tave,
                        nfft: nfft_eff,
                        window: WindowKind::TritonHanning,
                        detrend_mean: true,
                    },
                    &self.calibration,
                    repr,
                )
                .map_err(|e| format!("LTSA failed: {e}"))?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                Self::encode_tile_binary(
                    ltsa.ntime,
                    ltsa.nfreq,
                    t_start,
                    t_end,
                    0.0,
                    sr * 0.5,
                    ms,
                    &ltsa.data_db_f32,
                )
            }
            "mel" => {
                let cfg = SpectrogramConfig {
                    nfft: nfft_eff,
                    overlap_pct: 50.0,
                    window: WindowKind::TritonHanning,
                    detrend_mean: true,
                    window_len: None,
                };
                let spec = compute_spectrogram(&samples, sr, &cfg, &self.calibration, repr)
                    .map_err(|e| format!("Mel STFT failed: {e}"))?;
                let (tile_t0, tile_t1) =
                    Self::exact_stft_tile_bounds(t_start, spec.ntime, nfft_eff, cfg.overlap_pct, sr);
                let n_mels = 64usize;
                let mel = compute_mel_spectrogram(&spec, n_mels, 0.0, sr * 0.5);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                Self::encode_tile_binary(
                    spec.ntime,
                    n_mels,
                    tile_t0,
                    tile_t1,
                    0.0,
                    sr * 0.5,
                    ms,
                    &mel,
                )
            }
            "wavelet" | "scalogram" | "morlet" => {
                let stride = (samples.len() / 256).max(1);
                let f_min_hz = (50.0_f64).min(sr * 0.05).max(1.0);
                let f_max_hz = (sr * 0.48).max(f_min_hz + 1.0);
                let wcfg = WaveletConfig {
                    f_min_hz,
                    f_max_hz,
                    num_voices: 48,
                    omega0: 6.0,
                    time_stride: stride,
                };
                let mut sc = compute_morlet_scalogram(&samples, sr, &wcfg)
                    .map_err(|e| format!("Morlet scalogram failed: {e}"))?;
                // Normalize Morlet |W|^2 dB to STFT PSD-comparable physical dBFS / calibrated dB scale
                let sr_db = 10.0 * sr.max(1.0).log10();
                for v_idx in 0..sc.nfreq {
                    let f_v = sc.freqs_hz.get(v_idx).copied().unwrap_or(f_min_hz);
                    let shift = (self.calibration.psd_db_offset_at(f_v, repr) - sr_db) as f32;
                    for col in 0..sc.ntime {
                        sc.magnitude_db_f32[col * sc.nfreq + v_idx] += shift;
                    }
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                let f_min = sc.freqs_hz.first().copied().unwrap_or(f_min_hz);
                let f_max = sc.freqs_hz.last().copied().unwrap_or(f_max_hz);
                Self::encode_tile_binary(
                    sc.ntime,
                    sc.nfreq,
                    t_start,
                    t_end,
                    f_min,
                    f_max,
                    ms,
                    &sc.magnitude_db_f32,
                )
            }
            "cepstrogram" | "cepstrum" => {
                let ccfg = CepstrogramConfig {
                    nfft: nfft_eff,
                    overlap_pct: 50.0,
                    min_quefrency_ms: 0.5,
                    max_quefrency_ms: 12.0,
                };
                let cep = compute_cepstrogram(&samples, sr, &ccfg)
                    .map_err(|e| format!("Cepstrogram failed: {e}"))?;
                let (tile_t0, tile_t1) = Self::exact_stft_tile_bounds(
                    t_start,
                    cep.ntime,
                    nfft_eff,
                    ccfg.overlap_pct,
                    sr,
                );
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                let q_min = cep.quefrencies_ms.first().copied().unwrap_or(0.5);
                let q_max = cep.quefrencies_ms.last().copied().unwrap_or(12.0);
                Self::encode_tile_binary(
                    cep.ntime,
                    cep.nquef,
                    tile_t0,
                    tile_t1,
                    q_min,
                    q_max,
                    ms,
                    &cep.cepstrum_f32,
                )
            }
            "pcen" => {
                let pcen = compute_pcen_spectrogram(&samples, sr, nfft_eff, 50.0, &self.pcen_config)
                    .map_err(|e| format!("PCEN spectrogram failed: {e}"))?;
                let (tile_t0, tile_t1) =
                    Self::exact_stft_tile_bounds(t_start, pcen.ntime, nfft_eff, 50.0, sr);
                let (emit_cols, emit_data): (usize, Vec<f32>) = if pcen.ntime > 1536 {
                    let target = 1024usize;
                    let nfreq = pcen.nfreq;
                    let mut pooled = vec![f32::NEG_INFINITY; target * nfreq];
                    for tc in 0..target {
                        let c0 = (tc * pcen.ntime) / target;
                        let c1 = (((tc + 1) * pcen.ntime) / target).max(c0 + 1).min(pcen.ntime);
                        for c in c0..c1 {
                            let src_base = c * nfreq;
                            let dst_base = tc * nfreq;
                            for r in 0..nfreq {
                                let v = pcen.pcen_display_db_f32[src_base + r];
                                if v > pooled[dst_base + r] {
                                    pooled[dst_base + r] = v;
                                }
                            }
                        }
                    }
                    (target, pooled)
                } else {
                    (pcen.ntime, pcen.pcen_display_db_f32)
                };
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                Self::encode_tile_binary(
                    emit_cols,
                    pcen.nfreq,
                    tile_t0,
                    tile_t1,
                    0.0,
                    sr * 0.5,
                    ms,
                    &emit_data,
                )
            }
            "wmd_denoised" => {
                let spec = compute_spectrogram(
                    &samples,
                    sr,
                    &SpectrogramConfig {
                        nfft: nfft_eff,
                        overlap_pct: 50.0,
                        window: WindowKind::HannSymmetric,
                        detrend_mean: true,
                        window_len: None,
                    },
                    &self.calibration,
                    repr,
                )
                .map_err(|e| format!("WMD denoised spectrogram failed: {e}"))?;
                let (tile_t0, tile_t1) =
                    Self::exact_stft_tile_bounds(t_start, spec.ntime, nfft_eff, 50.0, sr);
                let snr_f64 = denoise_spectrogram_4stage(&spec, 0, spec.nfreq);
                let data_f32: Vec<f32> = snr_f64
                    .into_iter()
                    .map(|v| sanitize_f32((v - 90.0).clamp(-120.0, 20.0) as f32))
                    .collect();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_dsp_ms = ms;
                Self::encode_tile_binary(
                    spec.ntime,
                    spec.nfreq,
                    tile_t0,
                    tile_t1,
                    0.0,
                    sr * 0.5,
                    ms,
                    &data_f32,
                )
            }
            other => {
                return Err(format!(
                    "Unknown transform kind '{other}' (expected ltsa, mel, wavelet, cepstrogram, pcen, or wmd_denoised)"
                ))
            }
        };
        self.store_tile_lru(cache_key, &bytes);
        Ok(bytes)
    }

    /// Stream the ENTIRE active recording (`0.0 .. duration_sec`) in bounded `<= MAX_SINGLE_CHUNK_FRAMES`
    /// chunks to compute a true full-file Long-Term Spectral Average (LTSA), emitting progress events,
    /// honoring `cancel_flag`, and capping output columns to `<= 1024` for fast WebGL2 rendering.
    pub fn compute_full_ltsa_streaming_with_progress<F: FnMut(ProgressEventPayload)>(
        &mut self,
        channel: usize,
        nfft: usize,
        tave_sec: Option<f64>,
        mut on_progress: F,
    ) -> Result<Vec<u8>, String> {
        self.reset_cancel();
        let t0 = Instant::now();
        let (sr, duration_sec, total_frames, num_channels, repr) = {
            let pager = self.require_pager()?;
            let m = &pager.source.meta;
            (
                m.sample_rate as f64,
                m.duration_sec,
                m.total_frames,
                m.num_channels,
                m.sample_repr,
            )
        };
        if total_frames < 64 {
            return Err("Audio recording is too short for full-file LTSA".into());
        }
        let ch = channel.min(num_channels.saturating_sub(1) as usize);
        let nfft_eff = nfft.clamp(64, 16_384).min(total_frames as usize);
        let nfft_eff = if nfft_eff.is_multiple_of(2) {
            nfft_eff
        } else {
            nfft_eff.saturating_sub(1).max(64)
        };
        let nfreq = nfft_eff / 2 + 1;
        let min_tave = (nfft_eff as f64 / sr).max(1e-3);
        let max_chunk_sec = (MAX_SINGLE_CHUNK_FRAMES as f64 / sr).max(min_tave * 2.0);
        let desired_tave = match tave_sec {
            Some(t) if t.is_finite() && t > 0.0 => t.max(min_tave),
            _ => (duration_sec / 512.0).max(min_tave),
        };
        // Ensure each chunk holds at least one full tave column without exceeding MAX_SINGLE_CHUNK_FRAMES.
        let chunk_tave = desired_tave.min((max_chunk_sec * 0.5).max(min_tave));
        let frames_per_col = ((chunk_tave * sr).round() as u64)
            .max(nfft_eff as u64)
            .min(MAX_SINGLE_CHUNK_FRAMES as u64);
        let cols_per_chunk = (MAX_SINGLE_CHUNK_FRAMES as u64 / frames_per_col).max(1);
        let chunk_frames = (cols_per_chunk * frames_per_col) as usize;

        on_progress(ProgressEventPayload {
            op: "ltsa".into(),
            detector: "ltsa".into(),
            pct: 0.0,
            processed_sec: 0.0,
            total_sec: sanitize_f64(duration_sec),
            detections_so_far: 0,
            total_detections_found: 0,
            eta_sec: None,
            stage: "Starting full-file streaming LTSA".into(),
            done: false,
            cancelled: false,
        });

        let mut all_cols_db: Vec<f32> = Vec::new();
        let mut total_cols = 0usize;
        let mut cursor = 0u64;
        let mut cancelled = false;
        let mut chunks_run = 0usize;

        while cursor < total_frames {
            if self.cancel_flag.load(Ordering::SeqCst) {
                cancelled = true;
                break;
            }
            let to_read = (chunk_frames as u64).min(total_frames - cursor) as usize;
            if to_read < nfft_eff {
                break;
            }
            let samples = {
                let pager = self.require_pager()?;
                pager
                    .read_cached_window(ch, cursor, to_read)
                    .map_err(|e| format!("Full-file LTSA read failed: {e}"))?
            };
            if samples.len() < nfft_eff {
                break;
            }
            let ltsa = compute_ltsa_columns(
                &samples,
                sr,
                &LtsaConfig {
                    tave_sec: chunk_tave,
                    nfft: nfft_eff,
                    window: WindowKind::TritonHanning,
                    detrend_mean: true,
                },
                &self.calibration,
                repr,
            )
            .map_err(|e| format!("Full-file LTSA chunk failed: {e}"))?;
            total_cols += ltsa.ntime;
            all_cols_db.extend_from_slice(&ltsa.data_db_f32);
            cursor = cursor.saturating_add(samples.len() as u64);
            chunks_run += 1;

            let processed_sec = (cursor as f64 / sr).min(duration_sec);
            let done_now = cursor >= total_frames || (total_frames - cursor) < nfft_eff as u64;
            let pct = if done_now {
                100.0
            } else {
                ((processed_sec / duration_sec.max(1e-6)) * 100.0).clamp(0.0, 99.9)
            };
            let elapsed = t0.elapsed().as_secs_f64();
            let eta_sec = if done_now || processed_sec <= 1e-6 || elapsed <= 1e-6 {
                Some(0.0)
            } else {
                Some(sanitize_f64(
                    (duration_sec - processed_sec).max(0.0) * (elapsed / processed_sec),
                ))
            };
            on_progress(ProgressEventPayload {
                op: "ltsa".into(),
                detector: "ltsa".into(),
                pct: sanitize_f64(pct),
                processed_sec: sanitize_f64(processed_sec),
                total_sec: sanitize_f64(duration_sec),
                detections_so_far: total_cols,
                total_detections_found: total_cols,
                eta_sec,
                stage: format!(
                    "LTSA chunk {} ({:.1}/{:.1} s, {} cols)",
                    chunks_run, processed_sec, duration_sec, total_cols
                ),
                done: done_now,
                cancelled: false,
            });
            if done_now {
                break;
            }
        }

        if cancelled {
            let processed_sec = (cursor as f64 / sr).min(duration_sec);
            let pct = ((processed_sec / duration_sec.max(1e-6)) * 100.0).clamp(0.0, 100.0);
            on_progress(ProgressEventPayload {
                op: "ltsa".into(),
                detector: "ltsa".into(),
                pct: sanitize_f64(pct),
                processed_sec: sanitize_f64(processed_sec),
                total_sec: sanitize_f64(duration_sec),
                detections_so_far: total_cols,
                total_detections_found: total_cols,
                eta_sec: Some(0.0),
                stage: format!(
                    "LTSA cancelled at {:.1}/{:.1} s",
                    processed_sec, duration_sec
                ),
                done: true,
                cancelled: true,
            });
            if total_cols == 0 {
                return Err("Full-file LTSA cancelled before first column".into());
            }
        } else if total_cols == 0 {
            on_progress(ProgressEventPayload {
                op: "ltsa".into(),
                detector: "ltsa".into(),
                pct: 100.0,
                processed_sec: sanitize_f64(duration_sec),
                total_sec: sanitize_f64(duration_sec),
                detections_so_far: 0,
                total_detections_found: 0,
                eta_sec: Some(0.0),
                stage: "LTSA complete (0 columns)".into(),
                done: true,
                cancelled: false,
            });
            return Err("Audio recording produced 0 LTSA columns".into());
        }

        // Pool columns to <= 1024 via linear-power mean averaging for fast WebGL2 rendering
        let target_cols = if desired_tave > chunk_tave * 1.05 {
            ((duration_sec / desired_tave).ceil() as usize)
                .clamp(1, 1024)
                .min(total_cols)
        } else {
            total_cols.min(1024)
        };
        let (emit_cols, emit_data): (usize, Vec<f32>) = if total_cols > target_cols {
            let mut pooled = vec![-120.0_f32; target_cols * nfreq];
            for tc in 0..target_cols {
                let c0 = (tc * total_cols) / target_cols;
                let c1 = (((tc + 1) * total_cols) / target_cols)
                    .max(c0 + 1)
                    .min(total_cols);
                let count = (c1 - c0) as f64;
                let dst_base = tc * nfreq;
                for r in 0..nfreq {
                    let mut lin_sum = 0.0_f64;
                    for c in c0..c1 {
                        let db = all_cols_db[c * nfreq + r] as f64;
                        if db.is_finite() {
                            lin_sum += 10.0_f64.powf(db / 10.0);
                        }
                    }
                    let mean_db = 10.0 * (lin_sum / count).max(1e-30).log10();
                    pooled[dst_base + r] = sanitize_f32(mean_db as f32);
                }
            }
            (target_cols, pooled)
        } else {
            (total_cols, all_cols_db)
        };

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;
        let t_end = (cursor as f64 / sr).min(duration_sec).max(0.01);
        Ok(Self::encode_tile_binary(
            emit_cols,
            nfreq,
            0.0,
            t_end,
            0.0,
            sr * 0.5,
            compute_ms,
            &emit_data,
        ))
    }

    #[allow(dead_code)]
    pub fn compute_full_ltsa_streaming(
        &mut self,
        channel: usize,
        nfft: usize,
        tave_sec: Option<f64>,
    ) -> Result<Vec<u8>, String> {
        self.compute_full_ltsa_streaming_with_progress(channel, nfft, tave_sec, |_| {})
    }

    #[allow(dead_code)]
    pub fn clone_source_arc(&self) -> Option<Arc<UniversalAudioSource>> {
        self.pager.as_ref().map(|p| Arc::clone(&p.source))
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn get_playback_pcm_chunk(
        &mut self,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        speed_factor: f64,
        heterodyne: bool,
        carrier_hz: f64,
        filter_mode: String,
        filter_low_hz: f64,
        filter_high_hz: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        ab_bypass: bool,
        volume: Option<f32>,
        locked_dc: Option<f64>,
        locked_peak: Option<f64>,
    ) -> Result<Vec<u8>, String> {
        let (sr, duration_sec, total_frames) = {
            let p = self.require_pager()?;
            (
                p.source.meta.sample_rate as f64,
                p.source.meta.duration_sec,
                p.source.meta.total_frames,
            )
        };
        let s_clamped = start_sec.clamp(0.0, (duration_sec - 0.01).max(0.0));
        let span_clamped = span_sec.clamp(0.05, (duration_sec - s_clamped).max(0.05));
        let halo_sec = 0.15_f64.min(duration_sec * 0.1);
        let read_start = (s_clamped - halo_sec).max(0.0);
        let read_end = (s_clamped + span_clamped + halo_sec).min(duration_sec);
        let read_span = (read_end - read_start).max(0.05);
        let trim_left = ((s_clamped - read_start) * sr).round() as usize;
        let core_len = (((span_clamped * sr).round() as u64)
            .min(total_frames.saturating_sub((s_clamped * sr).floor() as u64)))
            as usize;

        let (padded, sr_eff, _, _) = self.read_processed_window(
            channel,
            read_start,
            read_span,
            if ab_bypass { "none" } else { &filter_mode },
            filter_low_hz,
            filter_high_hz,
            !ab_bypass && shrimp_veto,
            !ab_bypass && denoise_enabled,
            1.5,
            ab_bypass,
        )?;
        let start_i = trim_left.min(padded.len());
        let end_i = (start_i + core_len).min(padded.len());
        let clean = &padded[start_i..end_i];
        let het_idx = (s_clamped * sr_eff).round() as u64;
        let settings = PlaybackSettings {
            speed_factor,
            heterodyne_enabled: heterodyne,
            heterodyne_carrier_hz: carrier_hz,
            volume: volume.unwrap_or(0.9).clamp(0.0, 1.5),
            ab_bypass,
        };
        Ok(encode_playback_chunk_bytes(
            clean,
            sr_eff,
            48_000.0,
            settings,
            locked_dc,
            locked_peak,
            het_idx,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_playback_pcm(
        &mut self,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        speed_factor: f64,
        heterodyne: bool,
        carrier_hz: f64,
        filter_mode: String,
        filter_low_hz: f64,
        filter_high_hz: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        ab_bypass: bool,
        volume: Option<f32>,
    ) -> Result<Vec<u8>, String> {
        let (raw, sr, _, _) = self.read_processed_window(
            channel, start_sec, span_sec, "none", 0.0, 0.0, false, false, 1.5, true,
        )?;
        let processed = if !ab_bypass
            && (shrimp_veto
                || denoise_enabled
                || !matches!(filter_mode.as_str(), "" | "none" | "off"))
        {
            let (p, _, _, _) = self.read_processed_window(
                channel,
                start_sec,
                span_sec,
                &filter_mode,
                filter_low_hz,
                filter_high_hz,
                shrimp_veto,
                denoise_enabled,
                1.5,
                false,
            )?;
            Some(p)
        } else {
            None
        };
        let chosen = select_playback_samples(&raw, processed.as_deref(), ab_bypass);
        let settings = PlaybackSettings {
            speed_factor,
            heterodyne_enabled: heterodyne,
            heterodyne_carrier_hz: carrier_hz,
            volume: volume.unwrap_or(0.9).clamp(0.0, 1.5),
            ab_bypass,
        };
        Ok(encode_playback_pcm_bytes(chosen, sr, 48_000.0, settings))
    }

    pub fn list_regional_presets(&self) -> Result<String, String> {
        to_safe_json(&list_regional_presets())
    }

    #[allow(dead_code)]
    pub fn export_tpws_mat_bytes(&self) -> Result<Vec<u8>, String> {
        let payload = self.last_tpws.as_ref().ok_or_else(|| {
            "No SPICE click detections available for TPWS1.mat export. Run SPICE Clicks first."
                .to_string()
        })?;
        Ok(encode_tpws_mat_bytes(payload))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_detector(
        &mut self,
        method: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        low_hz: f64,
        high_hz: f64,
        snr_db: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
    ) -> Result<String, String> {
        let (mut resp, peak_db, rms_db, sr, num_ch) = self.run_detector_single_window_with_stats(
            &method,
            channel,
            start_sec,
            span_sec,
            low_hz,
            high_hz,
            snr_db,
            shrimp_veto,
            denoise_enabled,
            None,
        )?;
        if resp.detections.is_empty() && !resp.cancelled {
            resp.diagnostic_note = Some(Self::build_zero_detection_diagnostic(
                &method,
                low_hz,
                high_hz,
                snr_db,
                None,
                sr,
                num_ch,
                peak_db,
                rms_db,
                &self.calibration,
            ));
        }
        to_safe_json(&resp)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_zero_detection_diagnostic(
        method: &str,
        low_hz: f64,
        high_hz: f64,
        snr_db: f64,
        params_json: Option<&str>,
        sr: f64,
        num_channels: u16,
        peak_db: f64,
        rms_db: f64,
        calibration: &CalibrationMode,
    ) -> String {
        let m = method.trim().to_ascii_lowercase();
        let nyq = sr * 0.5;
        let lo = low_hz.clamp(1.0, (nyq * 0.95).max(2.0));
        let hi = high_hz.clamp(lo + 1.0, (nyq * 0.99).max(lo + 1.0));
        if m == "nbhf" && nyq < 110_000.0 {
            return format!(
                "NBHF Porpoise/Kogia requires Nyquist >= 110 kHz (110-150 kHz clicks), but this file has Nyquist {:.1} kHz (SR {:.0} Hz).",
                nyq / 1000.0,
                sr
            );
        }
        if m == "beaked" && nyq < 25_000.0 {
            return format!(
                "Beaked Whale FM Sweep requires Nyquist >= 25 kHz (25-80 kHz clicks), but this file has Nyquist {:.1} kHz (SR {:.0} Hz).",
                nyq / 1000.0,
                sr
            );
        }
        if matches!(
            m.as_str(),
            "spice"
                | "spice_batch"
                | "spice_click"
                | "click"
                | "click_classifier"
                | "pamguard_click"
                | "click_template"
                | "cti"
                | "click_train"
                | "chinese_whispers"
                | "cw_cluster"
        ) && lo >= 5_000.0
            && nyq < 10_000.0
        {
            return "Ultrasonic click band exceeds file Nyquist frequency; no valid results found."
                .to_string();
        }
        if matches!(
            m.as_str(),
            "bearing" | "tdoa_bearing" | "beamformer" | "localize_2d"
        ) && num_channels < 2
        {
            return format!(
                "Requires >= 2 channels for TDOA/Beamformer (loaded file has {} channel, mono). No valid results found.",
                num_channels
            );
        }
        let pval: serde_json::Value = params_json
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
        let peak_disp = sanitize_f64(peak_db);
        let rms_disp = sanitize_f64(rms_db);
        if rms_disp < -62.0 && peak_disp < -48.0 {
            return format!(
                "Signal RMS ({:.1} dBFS, peak {:.1} dBFS) is below minimum detection floor (-62.0 dBFS / peak -48.0 dBFS). Verify recording gain or signal presence.",
                rms_disp, peak_disp
            );
        }
        let quiet_hint = if peak_disp <= -110.0 {
            " (signal is near-silent)"
        } else {
            ""
        };
        if matches!(
            m.as_str(),
            "spice" | "spice_batch" | "spice_click" | "click"
        ) {
            let dbpp = pval
                .get("db_pp_threshold")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite())
                .unwrap_or(118.0);
            let snr_eff = pval
                .get("snr_threshold_db")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite())
                .unwrap_or(snr_db.max(4.0));
            let mode_str = match pval.get("threshold_mode").and_then(|v| v.as_str()) {
                Some("db_pp") | Some("dbpp") => format!("dBpp >= {:.1}", dbpp),
                Some("snr_db") | Some("snr") => format!("SNR >= {:.1} dB", snr_eff),
                _ => {
                    if matches!(calibration, CalibrationMode::Uncalibrated) {
                        format!("SNR >= {:.1} dB", snr_eff)
                    } else {
                        format!("dBpp >= {:.1} / SNR >= {:.1} dB", dbpp, snr_eff)
                    }
                }
            };
            return format!(
                "0 clicks exceeded threshold ({}) across [{:.0}-{:.0} Hz] (file Nyquist {:.1} kHz, signal peak ~{:.1} dBFS, RMS ~{:.1} dBFS{}). Try lowering threshold or widening frequency band.",
                mode_str,
                lo,
                hi,
                nyq / 1000.0,
                peak_disp,
                rms_disp,
                quiet_hint
            );
        }
        format!(
            "0 events exceeded threshold (SNR >= {:.1} dB) across [{:.0}-{:.0} Hz] (file Nyquist {:.1} kHz, signal peak ~{:.1} dBFS, RMS ~{:.1} dBFS{}). Try lowering threshold or widening frequency band.",
            snr_db,
            lo,
            hi,
            nyq / 1000.0,
            peak_disp,
            rms_disp,
            quiet_hint
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn init_detector_job(
        &mut self,
        method: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        low_hz: f64,
        high_hz: f64,
        snr_db: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        full_file: bool,
        params_json: Option<String>,
    ) -> Result<(DetectorJobState, ProgressEventPayload), String> {
        self.reset_cancel();
        let (sr, duration_sec, num_channels) = {
            let p = self.require_pager()?;
            (
                p.source.meta.sample_rate as f64,
                p.source.meta.duration_sec,
                p.source.meta.num_channels,
            )
        };
        let scan_start = if full_file {
            0.0
        } else {
            start_sec.clamp(0.0, duration_sec)
        };
        let scan_end = if full_file {
            duration_sec
        } else {
            (scan_start + span_sec.max(0.05)).min(duration_sec)
        };
        let total_span = (scan_end - scan_start).max(0.05);
        let max_chunk_sec = (MAX_SINGLE_CHUNK_FRAMES as f64 / sr).clamp(5.0, 60.0);
        let is_click_method = matches!(
            method.as_str(),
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
        let overlap_sec = if is_click_method {
            0.5_f64.min(max_chunk_sec * 0.15)
        } else {
            1.0_f64.min(max_chunk_sec * 0.15)
        };
        let step_sec = (max_chunk_sec - overlap_sec).max(1.0);
        let total_chunks_est = if total_span <= max_chunk_sec + 1e-3 {
            1
        } else {
            (((total_span - max_chunk_sec) / step_sec).ceil().max(0.0) as usize) + 1
        };
        let job = DetectorJobState {
            method: method.clone(),
            channel,
            low_hz,
            high_hz,
            snr_db,
            shrimp_veto,
            denoise_enabled,
            params_json,
            scan_start,
            scan_end,
            total_span,
            max_chunk_sec,
            step_sec,
            cursor: scan_start,
            last_scanned_end: scan_start,
            chunks_run: 0,
            total_chunks_est,
            done: false,
            cancelled: false,
            started_at: Instant::now(),
            merged_dets: Vec::new(),
            merged_clicks: Vec::new(),
            click_waveforms: Vec::new(),
            click_spectra_db: Vec::new(),
            click_freqs_khz: Vec::new(),
            merged_tpws: None,
            total_vetoed: 0,
            last_sperm: None,
            last_fish: None,
            last_reef: None,
            merged_bearings: Vec::new(),
            last_loc: None,
            last_single_summary: None,
            max_signal_peak_db: f64::NEG_INFINITY,
            max_signal_rms_db: f64::NEG_INFINITY,
            sample_rate: sr,
            num_channels,
            density_histogram: vec![0u32; DENSITY_HISTOGRAM_BINS],
            total_detections_found: 0,
            keep_stride: 1,
            seen_for_stride: 0,
            downsampled_for_display: false,
            file_duration_sec: duration_sec,
            merged_telemetry: None,
        };
        let init_ev = ProgressEventPayload {
            op: "detector".into(),
            detector: method,
            pct: 0.0,
            processed_sec: 0.0,
            total_sec: sanitize_f64(total_span),
            detections_so_far: 0,
            total_detections_found: 0,
            eta_sec: None,
            stage: format!(
                "Starting scan ({} chunk{})",
                total_chunks_est,
                if total_chunks_est == 1 { "" } else { "s" }
            ),
            done: false,
            cancelled: false,
        };
        Ok((job, init_ev))
    }

    fn step_job_once(
        &mut self,
        job: &mut DetectorJobState,
    ) -> Result<ProgressEventPayload, String> {
        if job.done {
            let processed_sec = (job.last_scanned_end - job.scan_start).clamp(0.0, job.total_span);
            let pct = if job.cancelled {
                ((processed_sec / job.total_span.max(1e-6)) * 100.0).clamp(0.0, 100.0)
            } else {
                100.0
            };
            return Ok(ProgressEventPayload {
                op: "detector".into(),
                detector: job.method.clone(),
                pct: sanitize_f64(pct),
                processed_sec: sanitize_f64(processed_sec),
                total_sec: sanitize_f64(job.total_span),
                detections_so_far: job.merged_dets.len(),
                total_detections_found: job.total_detections_found,
                eta_sec: Some(0.0),
                stage: if job.cancelled {
                    "Cancelled".into()
                } else {
                    "Complete".into()
                },
                done: true,
                cancelled: job.cancelled,
            });
        }

        if self.cancel_flag.load(Ordering::SeqCst) {
            job.cancelled = true;
            job.done = true;
            let processed_sec = (job.last_scanned_end - job.scan_start).clamp(0.0, job.total_span);
            let pct = ((processed_sec / job.total_span.max(1e-6)) * 100.0).clamp(0.0, 100.0);
            return Ok(ProgressEventPayload {
                op: "detector".into(),
                detector: job.method.clone(),
                pct: sanitize_f64(pct),
                processed_sec: sanitize_f64(processed_sec),
                total_sec: sanitize_f64(job.total_span),
                detections_so_far: job.merged_dets.len(),
                total_detections_found: job.total_detections_found,
                eta_sec: Some(0.0),
                stage: format!(
                    "Cancelled after {} chunk{} ({} detections)",
                    job.chunks_run,
                    if job.chunks_run == 1 { "" } else { "s" },
                    job.total_detections_found
                ),
                done: true,
                cancelled: true,
            });
        }

        let chunk_span = (job.scan_end - job.cursor).min(job.max_chunk_sec).max(0.05);
        let chunk_end = (job.cursor + chunk_span).min(job.scan_end);
        let is_spice = matches!(
            job.method.trim().to_ascii_lowercase().as_str(),
            "spice" | "spice_batch" | "spice_click" | "click"
        );
        let pjson = job.params_json.as_deref();

        let (r, peak_db, rms_db, _, _) = self.run_detector_single_window_with_stats(
            &job.method,
            job.channel,
            job.cursor,
            chunk_span,
            job.low_hz,
            job.high_hz,
            job.snr_db,
            job.shrimp_veto,
            job.denoise_enabled,
            pjson,
        )?;

        if peak_db > job.max_signal_peak_db {
            job.max_signal_peak_db = peak_db;
        }
        if rms_db > job.max_signal_rms_db {
            job.max_signal_rms_db = rms_db;
        }
        job.chunks_run += 1;
        job.last_scanned_end = chunk_end;
        job.total_vetoed += r.vetoed_shrimp_count;
        job.last_single_summary = Some(r.summary);

        // Merge SPICE TPWS1.mat payload across ALL chunks with 2 ms overlap deduplication (up to MAX_SCIENTIFIC_TPWS)
        if is_spice {
            if let Some(mut chunk_tpws) = self.last_tpws.take() {
                match job.merged_tpws.as_mut() {
                    None => {
                        if chunk_tpws.mtt.len() > MAX_SCIENTIFIC_TPWS {
                            chunk_tpws.mtt.truncate(MAX_SCIENTIFIC_TPWS);
                            chunk_tpws.mpp.truncate(MAX_SCIENTIFIC_TPWS);
                            chunk_tpws.msn.truncate(MAX_SCIENTIFIC_TPWS);
                            chunk_tpws.msp.truncate(MAX_SCIENTIFIC_TPWS);
                        }
                        job.merged_tpws = Some(chunk_tpws);
                    }
                    Some(acc) => {
                        if acc.f_khz.is_empty() && !chunk_tpws.f_khz.is_empty() {
                            acc.f_khz = chunk_tpws.f_khz;
                        }
                        for nm in chunk_tpws.noise_msp {
                            if acc.noise_msp.len() < 128 {
                                acc.noise_msp.push(nm);
                            }
                        }
                        for (((mtt, mpp), msn), msp) in chunk_tpws
                            .mtt
                            .into_iter()
                            .zip(chunk_tpws.mpp)
                            .zip(chunk_tpws.msn)
                            .zip(chunk_tpws.msp)
                        {
                            let dup = acc
                                .mtt
                                .iter()
                                .rev()
                                .take(256)
                                .any(|prev| (prev[0] - mtt[0]).abs() < 0.002);
                            if !dup && acc.mtt.len() < MAX_SCIENTIFIC_TPWS {
                                acc.mtt.push(mtt);
                                acc.mpp.push(mpp);
                                acc.msn.push(msn);
                                acc.msp.push(msp);
                            }
                        }
                    }
                }
            }
        }

        // Boundary deduplication & seam stitching across overlapping chunks + 500-bin density histogram
        for d in r.detections {
            let is_click = (d.end_sec - d.start_sec) < 0.02;
            if is_click {
                let is_dup = job
                    .merged_dets
                    .iter()
                    .rev()
                    .take(256)
                    .any(|prev| (prev.start_sec - d.start_sec).abs() < 0.002);
                if !is_dup {
                    job.push_deduped_detection(d);
                }
            } else if let Some(prev) = job.merged_dets.iter_mut().rev().take(256).find(|prev| {
                prev.label == d.label
                    && prev.detector == d.detector
                    && d.start_sec <= prev.end_sec + 0.15
                    && d.end_sec >= prev.start_sec - 0.15
                    && d.low_freq_hz <= prev.high_freq_hz
                    && d.high_freq_hz >= prev.low_freq_hz
            }) {
                // Stitch calls straddling a chunk seam into a single continuous DetectionEvent
                prev.start_sec = prev.start_sec.min(d.start_sec);
                prev.end_sec = prev.end_sec.max(d.end_sec);
                prev.low_freq_hz = prev.low_freq_hz.min(d.low_freq_hz);
                prev.high_freq_hz = prev.high_freq_hz.max(d.high_freq_hz);
                if d.snr_db > prev.snr_db {
                    prev.snr_db = d.snr_db;
                    prev.peak_freq_hz = d.peak_freq_hz.or(prev.peak_freq_hz);
                }
                prev.confidence = prev.confidence.max(d.confidence);
            } else {
                job.push_deduped_detection(d);
            }
        }
        for cc in r.classified_clicks {
            let is_dup = job
                .merged_clicks
                .iter()
                .rev()
                .take(256)
                .any(|prev| (prev.click.peak_time_sec - cc.click.peak_time_sec).abs() < 0.002);
            if !is_dup && job.merged_clicks.len() < MAX_MERGED_CLASSIFIED_CLICKS {
                job.merged_clicks.push(cc);
            }
        }
        if job.click_freqs_khz.is_empty() && !r.click_freqs_khz.is_empty() {
            job.click_freqs_khz = r.click_freqs_khz;
        }
        for wf in r.click_waveforms {
            if job.click_waveforms.len() < 64 {
                job.click_waveforms.push(wf);
            }
        }
        for sp in r.click_spectra_db {
            if job.click_spectra_db.len() < 64 {
                job.click_spectra_db.push(sp);
            }
        }
        if r.sperm_ipi.is_some() {
            job.last_sperm = r.sperm_ipi;
        }
        if r.fish_chorus.is_some() {
            job.last_fish = r.fish_chorus;
        }
        if r.reef_ecology.is_some() {
            job.last_reef = r.reef_ecology;
        }
        for b in r.bearings_deg {
            if job.merged_bearings.len() < MAX_MERGED_BEARINGS {
                job.merged_bearings.push(b);
            }
        }
        if r.localization_2d.is_some() {
            job.last_loc = r.localization_2d;
        }
        if let Some(t_chunk) = r.telemetry {
            match job.merged_telemetry.as_mut() {
                None => job.merged_telemetry = Some(t_chunk),
                Some(acc) => {
                    acc.times_sec.extend(t_chunk.times_sec);
                    acc.decision_curve.extend(t_chunk.decision_curve);
                    acc.noise_floor_curve.extend(t_chunk.noise_floor_curve);
                    acc.threshold_curve.extend(t_chunk.threshold_curve);
                    acc.hysteresis_off_curve
                        .extend(t_chunk.hysteresis_off_curve);
                    acc.accepted_contours.extend(t_chunk.accepted_contours);
                    for vc in t_chunk.vetoed_candidates {
                        if acc.vetoed_candidates.len() < 500 {
                            acc.vetoed_candidates.push(vc);
                        }
                    }
                    for w in t_chunk.nyquist_warnings {
                        if !acc.nyquist_warnings.contains(&w) {
                            acc.nyquist_warnings.push(w);
                        }
                    }
                    if acc.clipping_report.is_none() {
                        acc.clipping_report = t_chunk.clipping_report;
                    }
                    if acc.times_sec.len() > 1024 {
                        let target = 512usize;
                        let n = acc.times_sec.len();
                        let mut nt = Vec::with_capacity(target);
                        let mut nd = Vec::with_capacity(target);
                        let mut nn = Vec::with_capacity(target);
                        let mut nth = Vec::with_capacity(target);
                        let mut nhy = Vec::with_capacity(target);
                        for k in 0..target {
                            let a = (k * n) / target;
                            let b = (((k + 1) * n) / target).max(a + 1).min(n);
                            let mut best_i = a;
                            for j in (a + 1)..b {
                                if acc.decision_curve[j] > acc.decision_curve[best_i] {
                                    best_i = j;
                                }
                            }
                            nt.push(acc.times_sec[best_i]);
                            nd.push(acc.decision_curve[best_i]);
                            nn.push(acc.noise_floor_curve[best_i]);
                            nth.push(acc.threshold_curve[best_i]);
                            nhy.push(acc.hysteresis_off_curve[best_i]);
                        }
                        acc.times_sec = nt;
                        acc.decision_curve = nd;
                        acc.noise_floor_curve = nn;
                        acc.threshold_curve = nth;
                        acc.hysteresis_off_curve = nhy;
                    }
                }
            }
        }

        if chunk_end >= job.scan_end - 1e-3 || job.cursor + job.step_sec >= job.scan_end - 1e-3 {
            job.cursor = job.scan_end;
            job.done = true;
        } else {
            job.cursor += job.step_sec;
        }

        let processed_sec = (job.last_scanned_end - job.scan_start).clamp(0.0, job.total_span);
        let pct = if job.done {
            100.0
        } else {
            ((processed_sec / job.total_span.max(1e-6)) * 100.0).clamp(0.0, 99.9)
        };
        let elapsed = job.started_at.elapsed().as_secs_f64();
        let eta_sec = if job.done || processed_sec <= 1e-6 || elapsed <= 1e-6 {
            Some(0.0)
        } else {
            let rem = (job.total_span - processed_sec).max(0.0);
            Some(sanitize_f64(rem * (elapsed / processed_sec)))
        };

        Ok(ProgressEventPayload {
            op: "detector".into(),
            detector: job.method.clone(),
            pct: sanitize_f64(pct),
            processed_sec: sanitize_f64(processed_sec),
            total_sec: sanitize_f64(job.total_span),
            detections_so_far: job.merged_dets.len(),
            total_detections_found: job.total_detections_found,
            eta_sec,
            stage: if job.done {
                format!(
                    "Complete ({} chunk{}, {} detections)",
                    job.chunks_run,
                    if job.chunks_run == 1 { "" } else { "s" },
                    job.total_detections_found
                )
            } else {
                format!(
                    "Chunk {}/{} ({:.1}/{:.1} s, {} detections)",
                    job.chunks_run,
                    job.total_chunks_est.max(job.chunks_run),
                    processed_sec,
                    job.total_span,
                    job.total_detections_found
                )
            },
            done: job.done,
            cancelled: false,
        })
    }

    fn finalize_detector_job(&mut self, job: DetectorJobState) -> DetectorRunResponse {
        if job.merged_tpws.is_some() {
            self.last_tpws = job.merged_tpws;
        }
        if !job.merged_clicks.is_empty() {
            self.last_classified_clicks = job.merged_clicks.clone();
            self.last_click_freqs_khz = job.click_freqs_khz.clone();
        }
        let compute_ms = job.started_at.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;
        let scanned_end_sec = if job.chunks_run == 0 {
            job.scan_start
        } else {
            job.last_scanned_end.min(job.scan_end)
        };
        let diagnostic_note = if job.merged_dets.is_empty() && !job.cancelled {
            let peak_db = if job.max_signal_peak_db.is_finite() {
                job.max_signal_peak_db
            } else {
                -120.0
            };
            let rms_db = if job.max_signal_rms_db.is_finite() {
                job.max_signal_rms_db
            } else {
                -120.0
            };
            Some(Self::build_zero_detection_diagnostic(
                &job.method,
                job.low_hz,
                job.high_hz,
                job.snr_db,
                job.params_json.as_deref(),
                job.sample_rate,
                job.num_channels,
                peak_db,
                rms_db,
                &self.calibration,
            ))
        } else {
            None
        };
        let summary = if job.downsampled_for_display {
            format!(
                "{} chunked scan ({} chunk{}{}: {:.1}-{:.1}s): {} detections found (displaying {} uniformly stratified across 100% of file) in {:.1} ms",
                job.method,
                job.chunks_run,
                if job.chunks_run == 1 { "" } else { "s" },
                if job.cancelled { ", cancelled" } else { "" },
                job.scan_start,
                scanned_end_sec,
                job.total_detections_found,
                job.merged_dets.len(),
                compute_ms
            )
        } else if job.chunks_run == 1 && !job.cancelled {
            job.last_single_summary.unwrap_or_else(|| {
                format!(
                    "{} scan ({:.1}-{:.1}s): {} detections in {:.1} ms",
                    job.method,
                    job.scan_start,
                    scanned_end_sec,
                    job.total_detections_found,
                    compute_ms
                )
            })
        } else {
            format!(
                "{} chunked scan ({} chunks{}: {:.1}-{:.1}s): {} detections in {:.1} ms",
                job.method,
                job.chunks_run,
                if job.cancelled { ", cancelled" } else { "" },
                job.scan_start,
                scanned_end_sec,
                job.total_detections_found,
                compute_ms
            )
        };
        let requested_dbpp = job
            .params_json
            .as_deref()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            .and_then(|v| {
                v.get("threshold_mode")
                    .and_then(|x| x.as_str())
                    .map(|x| x.to_ascii_lowercase())
            })
            .map(|m| m == "db_pp" || m == "dbpp")
            .unwrap_or(false);
        let mut telemetry = job.merged_telemetry;
        if let Some(ref mut tele) = telemetry {
            let scanned_dur = (scanned_end_sec - job.scan_start).max(1e-3);
            let clip_ref = tele.clipping_report.as_ref();
            tele.sanity_report = Some(compute_detector_sanity_report(
                &job.method,
                scanned_dur,
                job.total_detections_found,
                &job.merged_dets,
                &job.density_histogram,
                job.file_duration_sec,
                job.total_vetoed,
                job.shrimp_veto,
                requested_dbpp,
                &self.calibration,
                clip_ref,
            ));
        }

        DetectorRunResponse {
            detections: job.merged_dets,
            classified_clicks: job.merged_clicks,
            click_waveforms: job.click_waveforms,
            click_spectra_db: job.click_spectra_db,
            click_freqs_khz: job.click_freqs_khz,
            vetoed_shrimp_count: job.total_vetoed,
            sperm_ipi: job.last_sperm,
            fish_chorus: job.last_fish,
            reef_ecology: job.last_reef,
            bearings_deg: job.merged_bearings,
            localization_2d: job.last_loc,
            compute_ms,
            summary,
            cancelled: job.cancelled,
            scanned_start_sec: sanitize_f64(job.scan_start),
            scanned_end_sec: sanitize_f64(scanned_end_sec),
            chunks_run: job.chunks_run,
            diagnostic_note,
            density_histogram: job.density_histogram,
            total_detections_found: job.total_detections_found,
            downsampled_for_display: job.downsampled_for_display,
            telemetry,
        }
    }

    fn run_ship_full_span_ltsa(
        &mut self,
        job: &mut DetectorJobState,
    ) -> Result<ProgressEventPayload, String> {
        let pager = self.require_pager()?;
        let meta = &pager.source.meta;
        let sr = meta.sample_rate as f64;
        let repr = meta.sample_repr;
        let ch = job
            .channel
            .min(meta.num_channels.saturating_sub(1) as usize);
        let fs_scale = match repr {
            SampleRepresentation::RawAdcCounts { bits_per_sample } => {
                (1u64 << bits_per_sample.saturating_sub(1).min(31)) as f64
            }
            SampleRepresentation::NormalizedFullScale => 1.0,
        };
        let start_frame = (job.scan_start * sr).floor() as u64;
        let end_frame = ((job.scan_end * sr).ceil() as u64)
            .min(meta.total_frames)
            .max(start_frame);
        let total_span = (end_frame.saturating_sub(start_frame)) as f64 / sr;
        let tave_sec = if total_span >= 180.0 {
            5.0
        } else {
            (total_span / 40.0).clamp(0.5, 5.0)
        };
        let slice_frames = ((tave_sec * sr).round() as usize).clamp(256, MAX_SINGLE_CHUNK_FRAMES);
        let dec_factor = if sr > 8_000.0 {
            ((sr / 8_000.0).floor() as usize).clamp(2, 32)
        } else {
            1
        };
        let eff_sr = sr / dec_factor as f64;
        let lf_nfft = if eff_sr >= 4_000.0 {
            2048usize
        } else {
            1024usize
        };
        let w_cfg = SpectrogramConfig {
            nfft: lf_nfft,
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        };
        let pval: serde_json::Value = job
            .params_json
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
        let p_f64 = |key: &str, def: f64| -> f64 {
            pval.get(key)
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite())
                .unwrap_or(def)
        };

        let mut ltsa_freqs: Vec<f64> = Vec::new();
        let mut ltsa_times: Vec<f64> = Vec::new();
        let mut ltsa_data: Vec<f32> = Vec::new();
        let mut cur = start_frame;
        while cur < end_frame {
            if self.cancel_flag.load(Ordering::SeqCst) {
                job.cancelled = true;
                break;
            }
            let take = (end_frame - cur).min(slice_frames as u64) as usize;
            if take < 256 {
                break;
            }
            let t_off = cur as f64 / sr;
            let raw = pager
                .read_cached_window(ch, cur, take)
                .map_err(|e| format!("Ship LTSA read failed: {e}"))?;
            let mut pk = 0.0_f64;
            let mut sq = 0.0_f64;
            for &s in &raw {
                let a = s.abs();
                if a > pk {
                    pk = a;
                }
                sq += s * s;
            }
            let rms = (sq / raw.len().max(1) as f64).sqrt();
            let pk_db = 20.0 * (pk / fs_scale).max(1e-12).log10();
            let rm_db = 20.0 * (rms / fs_scale).max(1e-12).log10();
            if pk_db > job.max_signal_peak_db {
                job.max_signal_peak_db = pk_db;
            }
            if rm_db > job.max_signal_rms_db {
                job.max_signal_rms_db = rm_db;
            }

            let (lf_slice, lf_sr) = if dec_factor > 1 {
                match decimate_signal(&raw, sr, dec_factor) {
                    Ok((dec, nsr)) if dec.len() >= 256 => (dec, nsr),
                    _ => (raw, sr),
                }
            } else {
                (raw, sr)
            };
            let nfft_use = lf_nfft.min(lf_slice.len()).max(64);
            let nfft_use = if nfft_use.is_multiple_of(2) {
                nfft_use
            } else {
                nfft_use.saturating_sub(1).max(64)
            };
            let cur_cfg = SpectrogramConfig {
                nfft: nfft_use,
                ..w_cfg
            };
            if let Ok(w) = compute_welch_psd_with_mode(
                &lf_slice,
                lf_sr,
                &cur_cfg,
                &self.calibration,
                repr,
                WelchAveraging::Mean,
            ) {
                if ltsa_freqs.is_empty() {
                    ltsa_freqs = w.freqs_hz.clone();
                }
                if w.psd_db.len() == ltsa_freqs.len() {
                    ltsa_times.push(t_off + 0.5 * (take as f64 / sr));
                    for &db in &w.psd_db {
                        ltsa_data.push(if db.is_finite() { db as f32 } else { -120.0 });
                    }
                }
            }
            job.chunks_run += 1;
            job.last_scanned_end = (cur + take as u64) as f64 / sr;
            cur = cur.saturating_add(take as u64);
        }

        if ltsa_times.len() >= 3 && !ltsa_freqs.is_empty() {
            let nfreq = ltsa_freqs.len();
            let ntime = ltsa_times.len();
            let full_ltsa = soniclet_dsp::LtsaResult {
                freqs_hz: ltsa_freqs,
                times_sec: ltsa_times,
                nfreq,
                ntime,
                data_db_f32: ltsa_data,
                data_db_i8: Vec::new(),
            };
            let default_min_dur = if total_span >= 180.0 { 60.0 } else { 10.0 };
            let min_dur = p_f64("min_duration_sec", default_min_dur).max(2.0);
            let bg_win = p_f64(
                "background_window_sec",
                (total_span * 2.0).clamp(60.0, 3600.0),
            );
            let ship_events = run_ship_detector(
                &full_ltsa,
                &ShipDetectorConfig {
                    low_freq_hz: job.low_hz.min(400.0),
                    high_freq_hz: job
                        .high_hz
                        .min(eff_sr * 0.45)
                        .max(job.low_hz.min(400.0) + 50.0),
                    snr_threshold_db: job.snr_db.max(1.0),
                    min_duration_sec: min_dur,
                    background_window_sec: bg_win,
                    ..ShipDetectorConfig::default()
                },
            );
            for ev in ship_events {
                job.push_deduped_detection(ev);
            }
        }
        job.done = true;
        Ok(ProgressEventPayload {
            op: "detector".into(),
            detector: job.method.clone(),
            pct: 100.0,
            processed_sec: (job.last_scanned_end - job.scan_start).max(0.0),
            total_sec: job.total_span,
            detections_so_far: job.merged_dets.len(),
            total_detections_found: job.total_detections_found,
            eta_sec: Some(0.0),
            stage: format!(
                "Ship full-span LTSA complete ({} slices, {} transits)",
                job.chunks_run, job.total_detections_found
            ),
            done: true,
            cancelled: job.cancelled,
        })
    }

    /// Run any detector in bounded chunked streaming mode with live progress callbacks
    /// (O(1) RAM: <= 12 MB per chunk, 0.5 s overlap halo, boundary deduplication, cancellable via `cancel_flag`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_detector_chunked_with_progress<F: FnMut(ProgressEventPayload)>(
        &mut self,
        method: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        low_hz: f64,
        high_hz: f64,
        snr_db: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        full_file: bool,
        params_json: Option<String>,
        mut on_progress: F,
    ) -> Result<String, String> {
        let (mut job, init_ev) = self.init_detector_job(
            method,
            channel,
            start_sec,
            span_sec,
            low_hz,
            high_hz,
            snr_db,
            shrimp_veto,
            denoise_enabled,
            full_file,
            params_json,
        )?;
        on_progress(init_ev);

        while !job.done {
            if matches!(
                job.method.trim().to_ascii_lowercase().as_str(),
                "ship" | "vessel"
            ) && job.total_span > job.max_chunk_sec
            {
                let ev = self.run_ship_full_span_ltsa(&mut job)?;
                on_progress(ev);
                break;
            }
            let ev = self.step_job_once(&mut job)?;
            on_progress(ev);
        }

        let resp = self.finalize_detector_job(job);
        to_safe_json(&resp)
    }

    /// Run any detector in bounded chunked streaming mode across `[start_sec, start_sec + span_sec]`
    /// or the entire file (`full_file = true`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_detector_chunked(
        &mut self,
        method: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        low_hz: f64,
        high_hz: f64,
        snr_db: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        full_file: bool,
        params_json: Option<String>,
    ) -> Result<String, String> {
        self.run_detector_chunked_with_progress(
            method,
            channel,
            start_sec,
            span_sec,
            low_hz,
            high_hz,
            snr_db,
            shrimp_veto,
            denoise_enabled,
            full_file,
            params_json,
            |_| {},
        )
    }

    /// Initialize a stateful chunk-by-chunk detector job (ideal for non-blocking WASM UI loops).
    /// Returns the initial `ProgressEventPayload` JSON (`pct = 0.0`).
    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn start_detector_job(
        &mut self,
        method: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        low_hz: f64,
        high_hz: f64,
        snr_db: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        full_file: bool,
        params_json: Option<String>,
    ) -> Result<String, String> {
        let (job, init_ev) = self.init_detector_job(
            method,
            channel,
            start_sec,
            span_sec,
            low_hz,
            high_hz,
            snr_db,
            shrimp_veto,
            denoise_enabled,
            full_file,
            params_json,
        )?;
        self.active_detector_job = Some(job);
        to_safe_json(&init_ev)
    }

    /// Execute one bounded chunk of the active detector job and return `ProgressEventPayload` JSON.
    #[allow(dead_code)]
    pub fn step_detector_chunk(&mut self) -> Result<String, String> {
        let mut job = self
            .active_detector_job
            .take()
            .ok_or_else(|| "No active detector job to step".to_string())?;
        let res = self.step_job_once(&mut job);
        self.active_detector_job = Some(job);
        let ev = res?;
        to_safe_json(&ev)
    }

    /// Cancel the active detector job cleanly, preserving all partial detections found so far.
    #[allow(dead_code)]
    pub fn cancel_detector_job(&mut self) -> Result<String, String> {
        self.cancel_active_operation();
        let Some(job) = self.active_detector_job.as_mut() else {
            let idle_ev = ProgressEventPayload {
                op: "detector".into(),
                detector: String::new(),
                pct: 0.0,
                processed_sec: 0.0,
                total_sec: 0.0,
                detections_so_far: 0,
                total_detections_found: 0,
                eta_sec: None,
                stage: "Cancelled".into(),
                done: true,
                cancelled: true,
            };
            return to_safe_json(&idle_ev);
        };
        job.cancelled = true;
        job.done = true;
        let processed_sec = (job.last_scanned_end - job.scan_start).clamp(0.0, job.total_span);
        let pct = ((processed_sec / job.total_span.max(1e-6)) * 100.0).clamp(0.0, 100.0);
        let ev = ProgressEventPayload {
            op: "detector".into(),
            detector: job.method.clone(),
            pct: sanitize_f64(pct),
            processed_sec: sanitize_f64(processed_sec),
            total_sec: sanitize_f64(job.total_span),
            detections_so_far: job.merged_dets.len(),
            total_detections_found: job.total_detections_found,
            eta_sec: Some(0.0),
            stage: format!(
                "Cancelled after {} chunk{} ({} detections)",
                job.chunks_run,
                if job.chunks_run == 1 { "" } else { "s" },
                job.total_detections_found
            ),
            done: true,
            cancelled: true,
        };
        to_safe_json(&ev)
    }

    /// Consume the active detector job and return the final `DetectorRunResponse` JSON
    /// (including all partial detections if cancelled).
    #[allow(dead_code)]
    pub fn finish_detector_job(&mut self) -> Result<String, String> {
        let job = self
            .active_detector_job
            .take()
            .ok_or_else(|| "No active detector job to finish".to_string())?;
        let resp = self.finalize_detector_job(job);
        to_safe_json(&resp)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_detector_single_window_with_stats(
        &mut self,
        method: &str,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        low_hz: f64,
        high_hz: f64,
        snr_db: f64,
        shrimp_veto: bool,
        denoise_enabled: bool,
        params_json: Option<&str>,
    ) -> Result<(DetectorRunResponse, f64, f64, f64, u16), String> {
        let t0 = Instant::now();
        let pval: serde_json::Value = params_json
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));
        let p_f64 = |key: &str, def: f64| -> f64 {
            pval.get(key)
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite())
                .unwrap_or(def)
        };
        let p_bool = |key: &str, def: bool| -> bool {
            pval.get(key).and_then(|v| v.as_bool()).unwrap_or(def)
        };
        let p_usize = |key: &str, def: usize| -> usize {
            pval.get(key)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(def)
        };
        let p_str = |key: &str| -> Option<&str> { pval.get(key).and_then(|v| v.as_str()) };
        // Read raw window ONCE; apply shrimp veto & denoise cleanly without reading twice!
        let (mut samples, sr, t_offset, _) = self.read_processed_window(
            channel, start_sec, span_sec, "none", low_hz, high_hz, false, false, 1.5, true,
        )?;
        let m_pre = method.trim().to_ascii_lowercase();
        let is_click_detector_mode = matches!(
            m_pre.as_str(),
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
        );
        let mut vetoed_shrimp_count: usize = 0;
        let mut shrimp_veto_intervals: Vec<(f64, f64)> = Vec::new();
        let mut tilt_filter: Option<CavitationTiltFilter> = None;
        if shrimp_veto && samples.len() >= 64 {
            let veto_info = detect_and_mask_impulses(&samples, sr, &VetoConfig::default());
            vetoed_shrimp_count = veto_info.impulses_blanked;
            shrimp_veto_intervals = veto_info.blanked_intervals_sec;
            // For STFT/tonal/cepstral detectors, waveform blanking removes broadband click smears.
            // For click detectors, keep raw samples intact so local adaptive noise floors never
            // depress, then monotonically filter detections by `shrimp_veto_intervals` + per-click
            // bandwidth-normalized cavitation spectral tilt (`CavitationTiltFilter`).
            if !is_click_detector_mode {
                samples = veto_info.cleaned_samples;
            } else {
                tilt_filter = Some(CavitationTiltFilter::new(&samples, sr));
            }
        }
        if denoise_enabled && samples.len() >= 128 {
            let dcfg = DenoiseConfig {
                nfft: 1024.min(samples.len().next_power_of_two() / 2).max(64),
                oversubtraction: 1.5,
                ..DenoiseConfig::default()
            };
            samples = spectral_gate_wiener(&samples, sr, &dcfg);
        }

        let pager = self.require_pager()?;
        let repr = pager.source.meta.sample_repr;
        let num_ch = pager.source.meta.num_channels;
        let file_duration_sec = pager.source.meta.duration_sec;
        let nyq = sr * 0.5;
        let lo = low_hz.clamp(1.0, (nyq * 0.95).max(2.0));
        let hi = high_hz.clamp(lo + 1.0, (nyq * 0.99).max(lo + 1.0));
        let dur_sec = (samples.len() as f64 / sr).max(0.01);
        let ultrasonic_blocked = matches!(
            method.trim().to_ascii_lowercase().as_str(),
            "spice"
                | "spice_batch"
                | "spice_click"
                | "click"
                | "click_classifier"
                | "pamguard_click"
                | "click_template"
                | "cti"
                | "click_train"
                | "chinese_whispers"
                | "cw_cluster"
        ) && low_hz >= 5_000.0
            && nyq < 10_000.0;

        // Compute signal peak & RMS dBFS for zero-detection diagnostic telemetry (O(N), zero extra I/O)
        let fs_scale = match repr {
            SampleRepresentation::RawAdcCounts { bits_per_sample } => {
                (1u64 << bits_per_sample.saturating_sub(1).min(31)) as f64
            }
            SampleRepresentation::NormalizedFullScale => 1.0,
        };
        let mut peak_abs = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for &s in &samples {
            let a = s.abs();
            if a > peak_abs {
                peak_abs = a;
            }
            sum_sq += s * s;
        }
        let rms = if !samples.is_empty() {
            (sum_sq / samples.len() as f64).sqrt()
        } else {
            0.0
        };
        let sig_peak_db = 20.0 * (peak_abs / fs_scale).max(1e-6).log10();
        let sig_rms_db = 20.0 * (rms / fs_scale).max(1e-6).log10();

        let mut detections: Vec<DetectionEvent> = Vec::new();
        let mut classified_clicks: Vec<ClassifiedClick> = Vec::new();
        let mut click_waveforms: Vec<Vec<f32>> = Vec::new();
        let mut click_spectra_db: Vec<Vec<f32>> = Vec::new();
        let mut click_freqs_khz: Vec<f64> = Vec::new();
        let mut sperm_ipi: Option<SpermIpiResult> = None;
        let mut fish_chorus: Option<FishChorusResult> = None;
        let mut reef_ecology: Option<ReefSnapEcology> = None;
        let mut bearings_deg: Vec<BearingPoint> = Vec::new();
        let mut localization_2d: Option<Localization2D> = None;
        let mut accepted_contours: Vec<TrackedContourOverlay> = Vec::new();

        let start_utc_hour =
            pager.source.meta.start_utc.map(|dt| {
                dt.hour() as f64 + dt.minute() as f64 / 60.0 + dt.second() as f64 / 3600.0
            });

        let spec_cfg = SpectrogramConfig {
            nfft: 1024.min(samples.len().max(64)),
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        };

        let m = method.trim().to_ascii_lowercase();
        let below_noise_floor = sig_rms_db < -62.0 && sig_peak_db < -48.0;
        let is_scale_invariant_detector = matches!(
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
                | "whistle"
                | "whistle_moan"
                | "rocca"
                | "fin_whale"
                | "fin"
                | "sperm_ipi"
                | "sperm"
                | "xcorr"
                | "template_match"
                | "xcorr_blue_bcall"
                | "xcorr_fish"
                | "beamformer"
                | "localize_2d"
                | "bearing"
                | "tdoa_bearing"
        );
        let summary = if below_noise_floor && is_scale_invariant_detector {
            format!(
                "{} skipped quiet window: signal RMS ({:.1} dBFS, peak {:.1} dBFS) below minimum detection floor (-62.0 dBFS)",
                method,
                sanitize_f64(sig_rms_db),
                sanitize_f64(sig_peak_db)
            )
        } else {
            match m.as_str() {
                "bled" => {
                    let spec =
                        compute_spectrogram(&samples, sr, &spec_cfg, &self.calibration, repr)
                            .map_err(|e| format!("BLED spectrogram failed: {e}"))?;
                    let b_snr = p_f64("snr_threshold_db", snr_db).max(1.0);
                    detections = run_bled(
                        &spec,
                        &BledConfig {
                            low_freq_hz: lo,
                            high_freq_hz: hi,
                            snr_threshold_db: b_snr,
                            background_window_sec: p_f64("background_window_sec", 10.0).max(0.5),
                            min_duration_sec: p_f64("min_duration_sec", 0.05).max(0.01),
                            max_duration_sec: p_f64("max_duration_sec", 30.0).max(0.1),
                            merge_gap_sec: p_f64("merge_gap_sec", 0.15).max(0.0),
                            ..BledConfig::default()
                        },
                    );
                    format!(
                        "BLED detected {} events in {:.0}-{:.0} Hz (SNR >= {:.1} dB)",
                        detections.len(),
                        lo,
                        hi,
                        b_snr
                    )
                }
                "spice" | "spice_batch" | "spice_click" | "click" => {
                    if ultrasonic_blocked {
                        "Ultrasonic click band exceeds file Nyquist frequency; no valid results found."
                        .to_string()
                    } else {
                        let guided_windows: Option<Vec<(f64, f64)>> = pval
                            .get("guided_windows")
                            .and_then(|v| v.as_array())
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|row| {
                                        let a = row.as_array()?;
                                        Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?))
                                    })
                                    .collect()
                            });
                        let thresh_mode = match p_str("threshold_mode") {
                            Some("db_pp") | Some("dbpp") => SpiceThresholdMode::DbPp,
                            Some("snr_db") | Some("snr") => SpiceThresholdMode::SnrDb,
                            _ => {
                                if matches!(self.calibration, CalibrationMode::Uncalibrated) {
                                    SpiceThresholdMode::SnrDb
                                } else {
                                    SpiceThresholdMode::DbPp
                                }
                            }
                        };
                        let scfg = SpiceBatchConfig {
                            threshold_mode: thresh_mode,
                            db_pp_threshold: p_f64("db_pp_threshold", 118.0),
                            snr_threshold_db: p_f64("snr_threshold_db", snr_db.max(4.0)),
                            bp_low_hz: lo,
                            bp_high_hz: hi,
                            min_dur_us: p_f64("min_dur_us", 30.0).max(5.0),
                            max_dur_us: p_f64("max_dur_us", 1_200.0).max(50.0),
                            cut_peak_below_khz: p_f64("cut_peak_below_khz", (lo / 1000.0).max(1.0)),
                            cut_peak_above_khz: p_f64(
                                "cut_peak_above_khz",
                                (hi / 1000.0).min(nyq / 1000.0),
                            ),
                            d_ev_min: p_f64("d_ev_min", -0.5),
                            d_ev_max: p_f64("d_ev_max", 0.9),
                            clip_threshold: p_f64("clip_threshold", 0.98),
                            rm_loner_clicks: p_bool("rm_loner_clicks", false),
                            max_neighbor_sec: p_f64("max_neighbor_sec", 10.0).max(0.05),
                            rm_echos: p_bool("rm_echos", false),
                            lock_out_sec: p_f64("lock_out_sec", 0.001).max(0.0),
                            save_noise: p_bool("save_noise", true),
                            save_for_tpws: p_bool("save_for_tpws", true),
                            lr_buffer_sec: p_f64("lr_buffer_sec", 0.0025).max(0.0002),
                            hr_buffer_sec: p_f64("hr_buffer_sec", 0.00025).max(0.00005),
                            merge_thr_us: p_f64("merge_thr_us", 100.0).max(10.0),
                            energy_prctile: p_f64("energy_prctile", 70.0).clamp(10.0, 99.0),
                            energy_thr: p_f64("energy_thr", 0.25).clamp(0.05, 0.95),
                            frame_length_us: p_f64("frame_length_us", 2_000.0)
                                .clamp(200.0, 20_000.0),
                            filter_order: p_usize("filter_order", 5).clamp(1, 10),
                            ts_win_samples: p_usize("ts_win_samples", 200).clamp(32, 1024),
                            guided_windows,
                            ..SpiceBatchConfig::default()
                        };
                        let mut bout =
                            run_spice_batch_detector(&samples, sr, &self.calibration, repr, &scfg)
                                .map_err(|e| format!("SPICE v1.0 batch detector failed: {e}"))?;
                        if !shrimp_veto_intervals.is_empty() || tilt_filter.is_some() {
                            let mut extra_vetoed: Vec<(f64, f64)> = Vec::new();
                            bout.clicks.retain(|c| {
                                let in_iv = !shrimp_veto_intervals.is_empty()
                                    && time_overlaps_veto_intervals(
                                        c.peak_time_sec,
                                        &shrimp_veto_intervals,
                                        0.0005,
                                    );
                                if in_iv {
                                    return false;
                                }
                                if tilt_filter
                                    .as_ref()
                                    .is_some_and(|tf| tf.is_shrimp_cavitation(c.peak_time_sec))
                                {
                                    extra_vetoed.push((
                                        (c.peak_time_sec - 0.0003).max(0.0),
                                        c.peak_time_sec + 0.0003,
                                    ));
                                    return false;
                                }
                                true
                            });
                            if !extra_vetoed.is_empty() {
                                vetoed_shrimp_count =
                                    vetoed_shrimp_count.saturating_add(extra_vetoed.len());
                                shrimp_veto_intervals.extend(extra_vetoed);
                                shrimp_veto_intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
                            }
                        }

                        // Cache full TPWS1.mat payload (`MTT/MPP/MSN/MSP/f`) for 1-click MATLAB/DetEdit export
                        let tpws = TpwsPayload {
                            mtt: bout
                                .clicks
                                .iter()
                                .map(|c| [c.start_sec + t_offset, c.end_sec + t_offset])
                                .collect(),
                            mpp: bout.clicks.iter().map(|c| c.pp_signal_db).collect(),
                            msn: bout.clicks.iter().map(|c| c.msn_waveform.clone()).collect(),
                            msp: bout
                                .clicks
                                .iter()
                                .map(|c| c.msp_spectrum_db.clone())
                                .collect(),
                            f_khz: bout.f_khz.clone(),
                            noise_msp: bout.noise_msp.clone(),
                        };
                        self.last_tpws = Some(tpws);
                        click_freqs_khz = bout.f_khz.clone();
                        for ck in bout.clicks.iter().take(64) {
                            click_waveforms
                                .push(ck.msn_waveform.iter().map(|&v| v as f32).collect());
                            click_spectra_db
                                .push(ck.msp_spectrum_db.iter().map(|&v| v as f32).collect());
                        }

                        // Bridge to PAMGuard CTI & CW click metadata cleanly
                        let base_clicks: Vec<soniclet_detect::ClickDetection> = bout
                            .clicks
                            .iter()
                            .map(|c| soniclet_detect::ClickDetection {
                                peak_time_sec: c.peak_time_sec,
                                pk_pk_amplitude: c.pp_signal_db,
                                peak_freq_hz: c.peak_freq_khz * 1000.0,
                                ici_ms: c.ici_ms,
                                snr_db: c.snr_db,
                                event: c.event.clone(),
                            })
                            .collect();
                        classified_clicks = classify_clicks_pamguard(
                            &samples,
                            sr,
                            &base_clicks,
                            PamGuardClickPreset::Delphinid,
                        );
                        let n_trains =
                            identify_click_trains(&mut classified_clicks, 250.0, 0.35, 3);
                        let n_clusters = if classified_clicks.len() <= 400 {
                            chinese_whispers_cluster_clicks(&mut classified_clicks, 0.75, 10)
                        } else {
                            0
                        };

                        // Emit up to 5000 highest-RLpp clicks per chunk while TPWS1.mat holds ALL clicks
                        let mut sorted_idx: Vec<usize> = (0..bout.clicks.len()).collect();
                        sorted_idx.sort_by(|&a, &b| {
                            bout.clicks[b]
                                .pp_signal_db
                                .total_cmp(&bout.clicks[a].pp_signal_db)
                        });
                        for &idx in sorted_idx.iter().take(5_000) {
                            detections.push(bout.clicks[idx].event.clone());
                        }
                        detections.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
                        if classified_clicks.len() > MAX_MERGED_CLASSIFIED_CLICKS {
                            classified_clicks.truncate(MAX_MERGED_CLASSIFIED_CLICKS);
                        }
                        format!(
                    "SPICE v1.0 detected {} clicks ({} LR regions, {} clipped, {} post-pruned, {} trains, {} CW clusters; plotted {})",
                    bout.clicks.len(),
                    bout.lr_candidate_regions,
                    bout.clipped_rejected,
                    bout.postproc_removed,
                    n_trains,
                    n_clusters,
                    detections.len()
                )
                    }
                }
                "click_classifier" | "pamguard_click" | "nbhf" | "beaked" => {
                    if m == "nbhf" && nyq < 110_000.0 {
                        format!(
                        "NBHF Porpoise/Kogia requires Nyquist >= 110 kHz (file Nyquist is {:.1} kHz) — 0 matches",
                        nyq / 1000.0
                    )
                    } else if m == "beaked" && nyq < 25_000.0 {
                        format!(
                        "Beaked Whale FM Sweep requires Nyquist >= 25 kHz (file Nyquist is {:.1} kHz) — 0 matches",
                        nyq / 1000.0
                    )
                    } else if ultrasonic_blocked {
                        "Ultrasonic click band exceeds file Nyquist frequency; no valid results found."
                        .to_string()
                    } else {
                        let preset = if m == "nbhf" {
                            PamGuardClickPreset::NbhfPorpoiseKogia
                        } else if m == "beaked" {
                            PamGuardClickPreset::BeakedWhaleSweep
                        } else {
                            PamGuardClickPreset::Delphinid
                        };
                        let mut clicks = run_spice_click_detector(
                            &samples,
                            sr,
                            &SpiceClickConfig {
                                low_freq_hz: lo,
                                high_freq_hz: hi,
                                tkeo_mad_multiplier: snr_db.max(4.0),
                                min_ici_ms: if m == "nbhf" { 2.0 } else { 5.0 },
                                ..SpiceClickConfig::default()
                            },
                        )
                        .map_err(|e| format!("Click classifier failed: {e}"))?;
                        if !shrimp_veto_intervals.is_empty() || tilt_filter.is_some() {
                            let mut extra_vetoed: Vec<(f64, f64)> = Vec::new();
                            clicks.retain(|c| {
                                let in_iv = !shrimp_veto_intervals.is_empty()
                                    && time_overlaps_veto_intervals(
                                        c.peak_time_sec,
                                        &shrimp_veto_intervals,
                                        0.0005,
                                    );
                                if in_iv {
                                    return false;
                                }
                                if tilt_filter
                                    .as_ref()
                                    .is_some_and(|tf| tf.is_shrimp_cavitation(c.peak_time_sec))
                                {
                                    extra_vetoed.push((
                                        (c.peak_time_sec - 0.0003).max(0.0),
                                        c.peak_time_sec + 0.0003,
                                    ));
                                    return false;
                                }
                                true
                            });
                            if !extra_vetoed.is_empty() {
                                vetoed_shrimp_count =
                                    vetoed_shrimp_count.saturating_add(extra_vetoed.len());
                                shrimp_veto_intervals.extend(extra_vetoed);
                                shrimp_veto_intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
                            }
                        }
                        classified_clicks = classify_clicks_pamguard(&samples, sr, &clicks, preset);
                        let n_trains =
                            identify_click_trains(&mut classified_clicks, 250.0, 0.35, 3);
                        let n_clusters = if classified_clicks.len() <= 400 {
                            chinese_whispers_cluster_clicks(&mut classified_clicks, 0.75, 10)
                        } else {
                            0
                        };
                        // ONLY emit positively matched species clicks (filter out Unclassified_Click!)
                        let mut matched: Vec<&ClassifiedClick> = classified_clicks
                            .iter()
                            .filter(|cc| cc.species_class != "Unclassified_Click")
                            .collect();
                        let matched_total = matched.len();
                        matched
                            .sort_by(|a, b| b.click.event.snr_db.total_cmp(&a.click.event.snr_db));
                        for cc in matched.into_iter().take(5_000) {
                            detections.push(DetectionEvent {
                                start_sec: (cc.click.peak_time_sec - 0.002).max(0.0),
                                end_sec: cc.click.peak_time_sec + 0.002,
                                low_freq_hz: cc.click.event.low_freq_hz,
                                high_freq_hz: cc.click.event.high_freq_hz,
                                peak_freq_hz: Some(cc.click.peak_freq_hz),
                                snr_db: cc.click.event.snr_db,
                                confidence: cc.click.event.confidence.clamp(0.0, 1.0),
                                label: cc.species_class.clone(),
                                detector: "PAMGuard_ClickClassifier".into(),
                                notes: format!(
                                    "T/C {:.1} dB, Sweep {:.2} kHz/ms{}",
                                    cc.test_control_ratio_db,
                                    cc.sweep_rate_khz_per_ms,
                                    cc.train_id
                                        .map(|id| format!(", Train #{id}"))
                                        .unwrap_or_default()
                                ),
                            });
                        }
                        detections.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
                        if classified_clicks.len() > MAX_MERGED_CLASSIFIED_CLICKS {
                            classified_clicks.truncate(MAX_MERGED_CLASSIFIED_CLICKS);
                        }
                        format!(
                            "PAMGuard {} matched {}/{} clicks ({} CTI trains, {} CW clusters)",
                            preset.name(),
                            matched_total,
                            clicks.len(),
                            n_trains,
                            n_clusters
                        )
                    }
                }
                "click_template" => {
                    if ultrasonic_blocked {
                        "Ultrasonic click band exceeds file Nyquist frequency; no valid results found."
                        .to_string()
                    } else {
                        let mut clicks = run_spice_click_detector(
                            &samples,
                            sr,
                            &SpiceClickConfig {
                                low_freq_hz: lo,
                                high_freq_hz: hi,
                                tkeo_mad_multiplier: snr_db.max(4.0),
                                ..SpiceClickConfig::default()
                            },
                        )
                        .map_err(|e| format!("Template click search failed: {e}"))?;
                        if !shrimp_veto_intervals.is_empty() || tilt_filter.is_some() {
                            clicks.retain(|c| {
                                !((!shrimp_veto_intervals.is_empty()
                                    && time_overlaps_veto_intervals(
                                        c.peak_time_sec,
                                        &shrimp_veto_intervals,
                                        0.0005,
                                    ))
                                    || tilt_filter
                                        .as_ref()
                                        .is_some_and(|tf| tf.is_shrimp_cavitation(c.peak_time_sec)))
                            });
                        }
                        classified_clicks = classify_clicks_pamguard(
                            &samples,
                            sr,
                            &clicks,
                            PamGuardClickPreset::Delphinid,
                        );
                        if classified_clicks.len() >= 2 {
                            if let Some(best) = classified_clicks.iter().max_by(|a, b| {
                                a.click.event.snr_db.total_cmp(&b.click.event.snr_db)
                            }) {
                                if best.click.event.snr_db < 8.0 {
                                    "Matched-Template Click Classifier: 0 salient template clicks (>= 8 dB SNR) found"
                                    .into()
                                } else {
                                    let tpl: Vec<f64> =
                                        best.waveform_snippet.iter().map(|&v| v as f64).collect();
                                    let min_corr = (snr_db / 12.0).clamp(0.55, 0.78);
                                    let mut matched_evs = Vec::new();
                                    for cc in &classified_clicks {
                                        let wf: Vec<f64> =
                                            cc.waveform_snippet.iter().map(|&v| v as f64).collect();
                                        let corr = match_click_waveform_template(&wf, &tpl);
                                        if corr >= min_corr && matched_evs.len() < 5_000 {
                                            matched_evs.push(DetectionEvent {
                                                start_sec: (cc.click.peak_time_sec - 0.002)
                                                    .max(0.0),
                                                end_sec: cc.click.peak_time_sec + 0.002,
                                                low_freq_hz: cc.click.event.low_freq_hz,
                                                high_freq_hz: cc.click.event.high_freq_hz,
                                                peak_freq_hz: Some(cc.click.peak_freq_hz),
                                                snr_db: cc.click.event.snr_db,
                                                confidence: corr.clamp(0.0, 1.0),
                                                label: "Matched_Template_Click".into(),
                                                detector: "PAMGuard_TemplateClick".into(),
                                                notes: format!(
                                                    "Waveform NCC={:.3} (thresh {:.2})",
                                                    corr, min_corr
                                                ),
                                            });
                                        }
                                    }
                                    if matched_evs.len() >= 2 {
                                        let cnt = matched_evs.len();
                                        detections = matched_evs;
                                        format!(
                                    "Matched-Template Click Classifier matched {}/{} clicks (NCC >= {:.2})",
                                    cnt,
                                    classified_clicks.len(),
                                    min_corr
                                )
                                    } else {
                                        "Matched-Template Click Classifier: 0 repeated template matches found"
                                    .into()
                                    }
                                }
                            } else {
                                "Matched-Template Click Classifier: 0 candidate clicks found".into()
                            }
                        } else {
                            "Matched-Template Click Classifier: 0 candidate clicks found".into()
                        }
                    }
                }
                "cti" | "click_train" => {
                    if ultrasonic_blocked {
                        "Ultrasonic click band exceeds file Nyquist frequency; no valid results found."
                        .to_string()
                    } else {
                        let mut clicks = run_spice_click_detector(
                            &samples,
                            sr,
                            &SpiceClickConfig {
                                low_freq_hz: lo,
                                high_freq_hz: hi,
                                tkeo_mad_multiplier: snr_db.max(4.0),
                                ..SpiceClickConfig::default()
                            },
                        )
                        .map_err(|e| format!("CTI click search failed: {e}"))?;
                        if !shrimp_veto_intervals.is_empty() || tilt_filter.is_some() {
                            clicks.retain(|c| {
                                !((!shrimp_veto_intervals.is_empty()
                                    && time_overlaps_veto_intervals(
                                        c.peak_time_sec,
                                        &shrimp_veto_intervals,
                                        0.0005,
                                    ))
                                    || tilt_filter
                                        .as_ref()
                                        .is_some_and(|tf| tf.is_shrimp_cavitation(c.peak_time_sec)))
                            });
                        }
                        classified_clicks = classify_clicks_pamguard(
                            &samples,
                            sr,
                            &clicks,
                            PamGuardClickPreset::Delphinid,
                        );
                        let n_trains =
                            identify_click_trains(&mut classified_clicks, 250.0, 0.35, 3);
                        for tid in 1..=n_trains {
                            let members: Vec<&ClassifiedClick> = classified_clicks
                                .iter()
                                .filter(|c| c.train_id == Some(tid))
                                .collect();
                            if let (Some(first), Some(last)) = (members.first(), members.last()) {
                                let mean_f =
                                    members.iter().map(|c| c.click.peak_freq_hz).sum::<f64>()
                                        / members.len() as f64;
                                let mean_ici = if members.len() > 1 {
                                    ((last.click.peak_time_sec - first.click.peak_time_sec)
                                        * 1000.0)
                                        / (members.len() - 1) as f64
                                } else {
                                    0.0
                                };
                                detections.push(DetectionEvent {
                                    start_sec: first.click.peak_time_sec,
                                    end_sec: (last.click.peak_time_sec + 0.01)
                                        .max(first.click.peak_time_sec + 0.02),
                                    low_freq_hz: lo,
                                    high_freq_hz: hi,
                                    peak_freq_hz: Some(mean_f),
                                    snr_db: members
                                        .iter()
                                        .map(|c| c.click.event.snr_db)
                                        .fold(0.0, f64::max),
                                    confidence: 0.9,
                                    label: format!("ClickTrain_#{tid}"),
                                    detector: "PAMGuard_CTI".into(),
                                    notes: format!(
                                        "{} clicks, mean ICI {:.1} ms",
                                        members.len(),
                                        mean_ici
                                    ),
                                });
                            }
                        }
                        format!(
                            "PAMGuard CTI identified {} click trains across {} clicks",
                            n_trains,
                            clicks.len()
                        )
                    }
                }
                "chinese_whispers" | "cw_cluster" => {
                    if ultrasonic_blocked {
                        "Ultrasonic click band exceeds file Nyquist frequency; no valid results found."
                        .to_string()
                    } else {
                        let mut clicks = run_spice_click_detector(
                            &samples,
                            sr,
                            &SpiceClickConfig {
                                low_freq_hz: lo,
                                high_freq_hz: hi,
                                tkeo_mad_multiplier: snr_db.max(4.0),
                                ..SpiceClickConfig::default()
                            },
                        )
                        .map_err(|e| format!("CW click search failed: {e}"))?;
                        if !shrimp_veto_intervals.is_empty() || tilt_filter.is_some() {
                            clicks.retain(|c| {
                                !((!shrimp_veto_intervals.is_empty()
                                    && time_overlaps_veto_intervals(
                                        c.peak_time_sec,
                                        &shrimp_veto_intervals,
                                        0.0005,
                                    ))
                                    || tilt_filter
                                        .as_ref()
                                        .is_some_and(|tf| tf.is_shrimp_cavitation(c.peak_time_sec)))
                            });
                        }
                        classified_clicks = classify_clicks_pamguard(
                            &samples,
                            sr,
                            &clicks,
                            PamGuardClickPreset::Delphinid,
                        );
                        if classified_clicks.len() > 300 {
                            classified_clicks.sort_by(|a, b| {
                                b.click.event.snr_db.total_cmp(&a.click.event.snr_db)
                            });
                            classified_clicks.truncate(300);
                            classified_clicks.sort_by(|a, b| {
                                a.click.peak_time_sec.total_cmp(&b.click.peak_time_sec)
                            });
                        }
                        let cap = classified_clicks.len();
                        let n_clusters = chinese_whispers_cluster_clicks(
                            &mut classified_clicks[..cap],
                            0.75,
                            12,
                        );
                        for cid in 0..n_clusters {
                            let members: Vec<&ClassifiedClick> = classified_clicks[..cap]
                                .iter()
                                .filter(|c| c.cluster_id == Some(cid))
                                .collect();
                            if members.len() < 3 {
                                continue;
                            }
                            if let (Some(first), Some(last)) = (members.first(), members.last()) {
                                let mean_f =
                                    members.iter().map(|c| c.click.peak_freq_hz).sum::<f64>()
                                        / members.len() as f64;
                                detections.push(DetectionEvent {
                                    start_sec: first.click.peak_time_sec,
                                    end_sec: (last.click.peak_time_sec + 0.01)
                                        .max(first.click.peak_time_sec + 0.02),
                                    low_freq_hz: lo,
                                    high_freq_hz: hi,
                                    peak_freq_hz: Some(mean_f),
                                    snr_db: members
                                        .iter()
                                        .map(|c| c.click.event.snr_db)
                                        .fold(0.0, f64::max),
                                    confidence: 0.85,
                                    label: format!("CW_Cluster_{}", cid + 1),
                                    detector: "ChineseWhispers".into(),
                                    notes: format!(
                                        "{} clicks, mean peak {:.1} kHz",
                                        members.len(),
                                        mean_f / 1000.0
                                    ),
                                });
                            }
                        }
                        format!(
                            "Chinese Whispers grouped {} clicks into {} spectral clusters",
                            cap,
                            detections.len()
                        )
                    }
                }
                "whistle" | "whistle_moan" | "rocca" => {
                    let spec =
                        compute_spectrogram(&samples, sr, &spec_cfg, &self.calibration, repr)
                            .map_err(|e| format!("Whistle spectrogram failed: {e}"))?;
                    let contours = run_whistle_and_moan(
                        &spec,
                        &WhistleMoanConfig {
                            low_freq_hz: lo,
                            high_freq_hz: hi,
                            snr_threshold_db: snr_db.max(2.0),
                            ..WhistleMoanConfig::default()
                        },
                    );
                    let mut evs: Vec<DetectionEvent> =
                        contours.iter().map(|c| c.event.clone()).collect();
                    for (ci, c) in contours.iter().enumerate() {
                        accepted_contours.push(TrackedContourOverlay {
                            detection_index: ci,
                            points_t_f: c
                                .points_time_freq
                                .iter()
                                .map(|&(t, f)| [t + t_offset, f])
                                .collect(),
                            train_id: None,
                            bearing_deg: None,
                            bearing_err_deg: None,
                        });
                    }
                    if m == "rocca" {
                        let rf = build_default_rocca_reference_rf();
                        let feats: Vec<RoccaFeatures> =
                            contours.iter().map(extract_rocca_50_features).collect();
                        let enc = classify_encounter(&rf, &contours);
                        for (ev, feat) in evs.iter_mut().zip(feats.iter()) {
                            let pred = predict_whistle(&rf, feat);
                            let conf = pred
                                .probabilities
                                .get(pred.class_index)
                                .copied()
                                .unwrap_or(0.5)
                                .clamp(0.0, 1.0);
                            ev.detector = "ROCCA_50Feat_RF".into();
                            ev.label = pred.predicted_class.clone();
                            ev.confidence = conf;
                            ev.notes = format!(
                                "ROCCA RF: {} ({:.0}%) | mean {:.0} Hz, range {:.0} Hz, dur {:.2}s",
                                pred.predicted_class,
                                conf * 100.0,
                                feat.values[4],
                                feat.values[11],
                                feat.values[18]
                            );
                        }
                        detections = evs;
                        if let Some(e) = enc {
                            let e_conf = e
                                .mean_probabilities
                                .get(e.class_index)
                                .copied()
                                .unwrap_or(0.5);
                            format!(
                                "ROCCA 50-Feat RF classified {} whistles -> Encounter: {} ({:.0}%)",
                                detections.len(),
                                e.predicted_class,
                                e_conf * 100.0
                            )
                        } else {
                            format!(
                            "ROCCA 50-Feat RF: 0 whistle contours above {:.1} dB SNR in {:.0}-{:.0} Hz",
                            snr_db.max(2.0),
                            lo,
                            hi
                        )
                        }
                    } else {
                        detections = evs;
                        format!(
                            "Whistle & Moan tracked {} contours in {:.0}-{:.0} Hz",
                            detections.len(),
                            lo,
                            hi
                        )
                    }
                }
                "gpl" => {
                    let spec =
                        compute_spectrogram(&samples, sr, &spec_cfg, &self.calibration, repr)
                            .map_err(|e| format!("GPL spectrogram failed: {e}"))?;
                    detections = run_gpl_detector(
                        &spec,
                        &GplConfig {
                            low_freq_hz: lo,
                            high_freq_hz: hi,
                            threshold_multiplier: snr_db.max(2.0),
                            ..GplConfig::default()
                        },
                    );
                    format!(
                        "PAMGuard GPL detected {} tonal calls in {:.0}-{:.0} Hz",
                        detections.len(),
                        lo,
                        hi
                    )
                }
                "airgun" => {
                    detections = run_airgun_detector(
                        &samples,
                        sr,
                        &AirgunConfig {
                            low_freq_hz: lo,
                            high_freq_hz: hi,
                            mad_multiplier: snr_db.max(3.0),
                            ..AirgunConfig::default()
                        },
                    )
                    .map_err(|e| format!("Airgun detector failed: {e}"))?;
                    format!(
                        "Triton Airgun detected {} seismic pulses in {:.0}-{:.0} Hz",
                        detections.len(),
                        lo,
                        hi
                    )
                }
                "fin_whale" | "fin" => {
                    // Auto-decimate high-SR recordings so 15-30 Hz band has <= 2 Hz FFT bin resolution!
                    let (lf_samples, lf_sr) = if sr > 4000.0 {
                        let factor = ((sr / 2000.0).floor() as usize).clamp(2, 64);
                        match decimate_signal(&samples, sr, factor) {
                            Ok((dec, new_sr)) if dec.len() >= 256 => (dec, new_sr),
                            _ => (samples.clone(), sr),
                        }
                    } else {
                        (samples.clone(), sr)
                    };
                    let lf_nfft = 1024usize.min(lf_samples.len().max(64));
                    let lf_nfft = if lf_nfft.is_multiple_of(2) {
                        lf_nfft
                    } else {
                        lf_nfft.saturating_sub(1).max(64)
                    };
                    let lf_dur = lf_samples.len() as f64 / lf_sr;
                    let tave = (lf_dur / 40.0).max(lf_nfft as f64 / lf_sr);
                    let ltsa = compute_ltsa_columns(
                        &lf_samples,
                        lf_sr,
                        &LtsaConfig {
                            tave_sec: tave,
                            nfft: lf_nfft,
                            window: WindowKind::TritonHanning,
                            detrend_mean: true,
                        },
                        &self.calibration,
                        repr,
                    )
                    .map_err(|e| format!("Fin whale LTSA failed: {e}"))?;
                    let res = run_fin_whale_index(
                        &ltsa,
                        &FinWhaleConfig {
                            threshold_db: snr_db.max(1.0),
                            min_bout_sec: (dur_sec * 0.15).clamp(1.0, 15.0),
                            ..FinWhaleConfig::default()
                        },
                    );
                    let peak_idx = res
                        .index_db
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite())
                        .fold(f64::NEG_INFINITY, f64::max);
                    detections = res.bouts;
                    format!(
                        "Fin Whale 20 Hz Index found {} bouts (peak {:.1} dB at {:.0} Hz eff. SR)",
                        detections.len(),
                        if peak_idx.is_finite() { peak_idx } else { 0.0 },
                        lf_sr
                    )
                }
                "ship" | "vessel" => {
                    // Auto-decimate high-SR recordings to <= 8 kHz (retaining full 20-3500 Hz vessel + cavitation spectrum)
                    let (lf_samples, lf_sr) = if sr > 8_000.0 {
                        let factor = ((sr / 8_000.0).floor() as usize).clamp(2, 32);
                        match decimate_signal(&samples, sr, factor) {
                            Ok((dec, new_sr)) if dec.len() >= 256 => (dec, new_sr),
                            _ => (samples.clone(), sr),
                        }
                    } else {
                        (samples.clone(), sr)
                    };
                    let lf_nfft = (if lf_sr >= 4_000.0 {
                        2048usize
                    } else {
                        1024usize
                    })
                    .min(lf_samples.len().max(64));
                    let lf_nfft = if lf_nfft.is_multiple_of(2) {
                        lf_nfft
                    } else {
                        lf_nfft.saturating_sub(1).max(64)
                    };
                    let lf_dur = lf_samples.len() as f64 / lf_sr;
                    let tave = if lf_dur >= 180.0 {
                        5.0
                    } else {
                        (lf_dur / 40.0).max(lf_nfft as f64 / lf_sr)
                    };
                    let ltsa = compute_ltsa_columns(
                        &lf_samples,
                        lf_sr,
                        &LtsaConfig {
                            tave_sec: tave,
                            nfft: lf_nfft,
                            window: WindowKind::TritonHanning,
                            detrend_mean: true,
                        },
                        &self.calibration,
                        repr,
                    )
                    .map_err(|e| format!("Ship LTSA failed: {e}"))?;
                    let default_min_dur = if dur_sec >= 180.0 { 60.0 } else { 10.0 };
                    let min_dur = p_f64("min_duration_sec", default_min_dur).max(2.0);
                    let bg_win =
                        p_f64("background_window_sec", (dur_sec * 2.0).clamp(60.0, 3600.0));
                    detections = run_ship_detector(
                        &ltsa,
                        &ShipDetectorConfig {
                            low_freq_hz: lo.min(400.0),
                            high_freq_hz: hi.min(lf_sr * 0.45).max(lo.min(400.0) + 50.0),
                            snr_threshold_db: snr_db.max(1.0),
                            min_duration_sec: min_dur,
                            background_window_sec: bg_win,
                            ..ShipDetectorConfig::default()
                        },
                    );
                    format!(
                        "Triton Ship detector found {} vessel passages (min dur {:.0}s)",
                        detections.len(),
                        min_dur
                    )
                }
                "fish" | "fish_chorus" => {
                    let fc = run_fish_chorus_detector(
                        &samples,
                        sr,
                        &FishChorusConfig {
                            low_freq_hz: lo,
                            high_freq_hz: hi,
                            snr_threshold_db: snr_db.max(2.0),
                            ..FishChorusConfig::default()
                        },
                    );
                    detections = fc.events.clone();
                    let nbouts = fc.bouts.len();
                    let pr = fc.pulse_rate_hz;
                    let cidx = fc.chorus_energy_index_db;
                    fish_chorus = Some(fc);
                    format!(
                        "Fish Chorus Remora found {} bouts (pulse {:.1} Hz, chorus index {:.1} dB)",
                        nbouts, pr, cidx
                    )
                }
                "sperm" | "sperm_ipi" => {
                    if nyq < 1200.0 {
                        format!(
                        "Sperm Whale IPI requires sample rate >= 2.4 kHz (file Nyquist {:.0} Hz)",
                        nyq
                    )
                    } else {
                        let s_hi = hi.min(nyq * 0.95);
                        let s_lo = lo.max(500.0).min(s_hi * 0.8);
                        let clicks = run_spice_click_detector(
                            &samples,
                            sr,
                            &SpiceClickConfig {
                                low_freq_hz: s_lo,
                                high_freq_hz: s_hi,
                                tkeo_mad_multiplier: snr_db.max(4.0),
                                min_ici_ms: 25.0,
                                ..SpiceClickConfig::default()
                            },
                        )
                        .map_err(|e| format!("Sperm IPI click search failed: {e}"))?;
                        let win_samps = ((0.025 * sr).round() as usize).max(64);
                        let mut snippets = Vec::new();
                        for c in &clicks {
                            let center = (c.peak_time_sec * sr).round() as usize;
                            let s0 = center.saturating_sub(win_samps / 8);
                            let s1 = (s0 + win_samps).min(samples.len());
                            if s1 > s0 + 32 {
                                snippets.push(samples[s0..s1].to_vec());
                            }
                        }
                        sperm_ipi = estimate_sperm_whale_ipi(&snippets, sr);
                        if let Some(ref ipi) = sperm_ipi {
                            let note = format!(
                                "IPI={:.2} ms -> BodyLen={:.1} m ({} clicks, conf {:.0}%)",
                                ipi.ipi_ms,
                                ipi.body_length_m,
                                ipi.click_count,
                                ipi.confidence * 100.0
                            );
                            for c in &clicks {
                                detections.push(DetectionEvent {
                                    start_sec: (c.peak_time_sec - 0.001).max(0.0),
                                    end_sec: c.peak_time_sec + 0.015,
                                    low_freq_hz: s_lo,
                                    high_freq_hz: s_hi,
                                    peak_freq_hz: Some(c.peak_freq_hz),
                                    snr_db: c.event.snr_db,
                                    confidence: ipi.confidence.clamp(0.0, 1.0),
                                    label: "SpermWhale_IPI".into(),
                                    detector: "SpermWhale_IPI".into(),
                                    notes: note.clone(),
                                });
                            }
                            format!(
                                "Sperm Whale IPI: {:.2} ms -> est. body length {:.1} m ({} clicks)",
                                ipi.ipi_ms, ipi.body_length_m, ipi.click_count
                            )
                        } else {
                            format!(
                            "Sperm Whale IPI: insufficient multi-pulse clicks ({} clicks found, SR {:.0} Hz)",
                            clicks.len(),
                            sr
                        )
                        }
                    }
                }
                "right_whale" | "upsweep" => {
                    // Auto-decimate high-SR files so 50-250 Hz upsweep edge kernel has <= 4 Hz bin resolution
                    let (lf_samples, lf_sr) = if sr > 4000.0 {
                        let factor = ((sr / 2000.0).floor() as usize).clamp(2, 64);
                        match decimate_signal(&samples, sr, factor) {
                            Ok((dec, new_sr)) if dec.len() >= 256 => (dec, new_sr),
                            _ => (samples.clone(), sr),
                        }
                    } else {
                        (samples.clone(), sr)
                    };
                    let min_sc = (snr_db / 18.0).clamp(0.25, 0.75);
                    detections = run_right_whale_upsweep_detector(&lf_samples, lf_sr, min_sc);
                    format!(
                    "Right Whale Upsweep detected {} upcalls (score >= {:.2}, eff. SR {:.0} Hz)",
                    detections.len(),
                    min_sc,
                    lf_sr
                )
                }
                "vad" => {
                    detections = run_vad_segmenter(
                        &samples,
                        sr,
                        &VadConfig {
                            threshold_db: snr_db.max(2.0),
                            ..VadConfig::default()
                        },
                    );
                    format!(
                        "VAD segmenter found {} active bouts (thresh {:.1} dB)",
                        detections.len(),
                        snr_db.max(2.0)
                    )
                }
                "bearing" | "tdoa_bearing" => {
                    if num_ch < 2 {
                        "Requires >= 2 channels for TDOA/Beamformer (loaded file has 1 channel). No valid results found.".to_string()
                    } else {
                        let (ch1, _, _, _) = self.read_processed_window(
                            1,
                            start_sec,
                            span_sec,
                            "none",
                            lo,
                            hi,
                            shrimp_veto,
                            denoise_enabled,
                            1.5,
                            false,
                        )?;
                        let step = ((0.5 * sr).round() as usize).max(256);
                        let len = samples.len().min(ch1.len());
                        let mut pos = 0usize;
                        while pos + step <= len {
                            if let Some(b) = estimate_tdoa_bearing(
                                &samples[pos..pos + step],
                                &ch1[pos..pos + step],
                                sr,
                                1.5,
                                1500.0,
                            ) {
                                let t_rel = pos as f64 / sr;
                                bearings_deg.push(BearingPoint {
                                    time_sec: t_offset + t_rel,
                                    bearing_deg: b.bearing_deg,
                                    confidence: b.correlation_peak,
                                    label: "TDOA".into(),
                                });
                                if detections.len() < 2_000 && b.correlation_peak >= 0.15 {
                                    detections.push(DetectionEvent {
                                        start_sec: t_rel,
                                        end_sec: t_rel + (step as f64 / sr),
                                        low_freq_hz: lo,
                                        high_freq_hz: hi,
                                        peak_freq_hz: Some(0.5 * (lo + hi)),
                                        snr_db: b.correlation_peak * 20.0,
                                        confidence: b.correlation_peak.clamp(0.0, 1.0),
                                        label: format!("TDOA_{:.0}deg", b.bearing_deg),
                                        detector: "Stereo_TDOA".into(),
                                        notes: format!(
                                            "Bearing {:.1} deg, TDOA {:.3} ms, corr {:.2}",
                                            b.bearing_deg,
                                            b.tdoa_sec * 1000.0,
                                            b.correlation_peak
                                        ),
                                    });
                                }
                            }
                            pos += step;
                        }
                        let mean_brg = if !bearings_deg.is_empty() {
                            bearings_deg.iter().map(|b| b.bearing_deg).sum::<f64>()
                                / bearings_deg.len() as f64
                        } else {
                            0.0
                        };
                        format!(
                            "Stereo TDOA computed {} bearings (mean {:.1} deg; plotted {} fixes)",
                            bearings_deg.len(),
                            mean_brg,
                            detections.len()
                        )
                    }
                }
                "reef_snap" | "reef" | "shrimp" => {
                    let win_sec = (dur_sec / 12.0).clamp(1.0, 10.0);
                    let eco = compute_reef_snap_ecology(
                        &samples,
                        sr,
                        start_utc_hour,
                        win_sec,
                        &VetoConfig::default(),
                    );
                    // Emit visible spectrogram markers for windows with active snapping-shrimp pops
                    for (i, (&ts, &rate)) in eco
                        .timestamps_sec
                        .iter()
                        .zip(eco.snaps_per_min_series.iter())
                        .enumerate()
                    {
                        if rate > 0.0 && detections.len() < 2_000 {
                            detections.push(DetectionEvent {
                                start_sec: ts,
                                end_sec: (ts + win_sec).min(dur_sec),
                                low_freq_hz: 2000.0_f64.min(nyq * 0.8),
                                high_freq_hz: 20_000.0_f64.min(nyq * 0.98),
                                peak_freq_hz: Some(5000.0_f64.min(nyq * 0.9)),
                                snr_db: sanitize_f64(eco.reef_spl_2_20khz_db),
                                confidence: (rate / 300.0).clamp(0.1, 1.0),
                                label: format!("ReefSnap_{:.0}/m", rate),
                                detector: "ReefSnapEcology".into(),
                                notes: format!(
                                    "Bin #{}: {:.1} snaps/min, κ={:.2}, SPL {:.1} dB",
                                    i + 1,
                                    rate,
                                    sanitize_f64(eco.excess_kurtosis_2_20khz),
                                    sanitize_f64(eco.reef_spl_2_20khz_db)
                                ),
                            });
                        }
                    }
                    let sum = format!(
                    "Reef Snap Ecology: {:.1} snaps/min, 2-20 kHz SPL {:.1} dB, κ={:.2}, crepuscular {:.2}",
                    sanitize_f64(eco.mean_snaps_per_min),
                    sanitize_f64(eco.reef_spl_2_20khz_db),
                    sanitize_f64(eco.excess_kurtosis_2_20khz),
                    sanitize_f64(eco.crepuscular_index),
                );
                    reef_ecology = Some(eco);
                    sum
                }
                "xcorr" | "template_match" | "xcorr_blue_bcall" | "xcorr_fish" => {
                    // Auto-decimate high-SR recordings for Blue Whale B-Call (38-54 Hz needs ~1 Hz bin resolution)
                    let (xc_samples, xc_sr, xc_cfg) = if m == "xcorr_blue_bcall" && sr > 4000.0 {
                        let factor = ((sr / 1000.0).floor() as usize).clamp(2, 96);
                        match decimate_signal(&samples, sr, factor) {
                            Ok((dec, new_sr)) if dec.len() >= 128 => {
                                let lf_nfft = 1024usize.min(dec.len());
                                let lf_nfft = if lf_nfft.is_multiple_of(2) {
                                    lf_nfft
                                } else {
                                    lf_nfft.saturating_sub(1).max(64)
                                };
                                (
                                    dec,
                                    new_sr,
                                    SpectrogramConfig {
                                        nfft: lf_nfft,
                                        overlap_pct: 75.0,
                                        window: WindowKind::HannSymmetric,
                                        detrend_mean: true,
                                        window_len: None,
                                    },
                                )
                            }
                            _ => (samples.clone(), sr, spec_cfg),
                        }
                    } else {
                        (samples.clone(), sr, spec_cfg)
                    };
                    let spec =
                        compute_spectrogram(&xc_samples, xc_sr, &xc_cfg, &self.calibration, repr)
                            .map_err(|e| format!("XCorr spectrogram failed: {e}"))?;
                    let dt = if spec.times_sec.len() > 1 {
                        (spec.times_sec[1] - spec.times_sec[0]).max(0.005)
                    } else {
                        0.05
                    };
                    let min_score = if m == "xcorr_fish" {
                        (snr_db / 18.0).clamp(0.35, 0.85)
                    } else {
                        (snr_db / 15.0).clamp(0.45, 0.92)
                    };
                    let preset_tpl = if m == "xcorr_blue_bcall" {
                        generate_blue_whale_bcall_template(&spec.freqs_hz, dt)
                            .map(|(k, c, b, t)| (k, c, b, t, "BlueWhale_BCall"))
                    } else if m == "xcorr_fish" {
                        generate_fish_chorus_template(&spec.freqs_hz, dt)
                            .map(|(k, c, b, t)| (k, c, b, t, "Fish_Chorus_XCorr"))
                    } else {
                        None
                    };
                    if let Some((k_lo, tpl_cols, tpl_bins, tpl, lbl)) = preset_tpl {
                        let min_sep = if m == "xcorr_blue_bcall" {
                            4.0
                        } else if m == "xcorr_fish" {
                            0.5
                        } else {
                            0.25
                        };
                        detections = run_template_match(
                            &spec,
                            k_lo,
                            tpl_cols,
                            tpl_bins,
                            &tpl,
                            &TemplateMatchConfig {
                                min_score,
                                min_separation_sec: min_sep,
                                label: lbl.into(),
                            },
                        );
                    } else {
                        let k_lo = spec.freqs_hz.iter().position(|&f| f >= lo).unwrap_or(0);
                        let k_hi = spec
                            .freqs_hz
                            .iter()
                            .rposition(|&f| f <= hi)
                            .unwrap_or(spec.nfreq.saturating_sub(1))
                            .max(k_lo);
                        let tpl_bins = (k_hi - k_lo + 1).max(1);
                        let tpl_cols = (spec.ntime / 8).clamp(3, 24).min(spec.ntime);
                        if spec.ntime >= tpl_cols && tpl_bins > 0 {
                            // Compute per-frequency median background floor so pure stationary noise
                            // never self-correlates to 1.000 against an auto-extracted noise patch!
                            let mut bg_db = vec![-120.0_f64; tpl_bins];
                            let mut col_tmp = Vec::with_capacity(spec.ntime);
                            for b in 0..tpl_bins {
                                col_tmp.clear();
                                for t in 0..spec.ntime {
                                    col_tmp.push(spec.psd_db_f32[t * spec.nfreq + k_lo + b] as f64);
                                }
                                col_tmp.sort_by(|a, c| a.total_cmp(c));
                                bg_db[b] = col_tmp[col_tmp.len() / 2];
                            }
                            let mut best_c0 = 0usize;
                            let mut best_excess = f64::NEG_INFINITY;
                            let mut best_peak_snr = 0.0_f64;
                            for c0 in 0..=(spec.ntime - tpl_cols) {
                                let mut ex = 0.0;
                                let mut pk = 0.0_f64;
                                for c in 0..tpl_cols {
                                    let base = (c0 + c) * spec.nfreq + k_lo;
                                    for b in 0..tpl_bins {
                                        let d =
                                            (spec.psd_db_f32[base + b] as f64 - bg_db[b]).max(0.0);
                                        ex += d;
                                        if d > pk {
                                            pk = d;
                                        }
                                    }
                                }
                                if ex > best_excess {
                                    best_excess = ex;
                                    best_peak_snr = pk;
                                    best_c0 = c0;
                                }
                            }
                            if best_peak_snr >= 6.0 {
                                let mut tpl = Vec::with_capacity(tpl_cols * tpl_bins);
                                for c in 0..tpl_cols {
                                    let base = (best_c0 + c) * spec.nfreq + k_lo;
                                    tpl.extend_from_slice(&spec.psd_db_f32[base..base + tpl_bins]);
                                }
                                detections = run_template_match(
                                    &spec,
                                    k_lo,
                                    tpl_cols,
                                    tpl_bins,
                                    &tpl,
                                    &TemplateMatchConfig {
                                        min_score,
                                        min_separation_sec: 0.25,
                                        label: "XCorr_Template".into(),
                                    },
                                );
                            }
                        }
                    }
                    format!(
                    "Spectrogram XCorr matched {} occurrences in {:.0}-{:.0} Hz (score >= {:.2})",
                    detections.len(),
                    lo,
                    hi,
                    min_score
                )
                }
                "beamformer" | "localize_2d" => {
                    if num_ch < 2 {
                        "Requires >= 2 channels for TDOA/Beamformer (loaded file has 1 channel). No valid results found.".to_string()
                    } else {
                        let mut ch_bufs: Vec<Vec<f64>> = vec![samples.clone()];
                        for c_idx in 1..(num_ch as usize).min(4) {
                            let (s_c, _, _, _) = self.read_processed_window(
                                c_idx,
                                start_sec,
                                span_sec,
                                "none",
                                lo,
                                hi,
                                shrimp_veto,
                                denoise_enabled,
                                1.5,
                                false,
                            )?;
                            ch_bufs.push(s_c);
                        }
                        let min_len = ch_bufs.iter().map(|v| v.len()).min().unwrap_or(0);
                        let slices: Vec<&[f64]> = ch_bufs.iter().map(|v| &v[..min_len]).collect();
                        let spacing_m = 1.5;
                        let hydro_x: Vec<f64> =
                            (0..slices.len()).map(|i| i as f64 * spacing_m).collect();
                        let scan = beamform_scan_response(&slices, sr, &hydro_x, 1500.0, 5.0);
                        let mut scan_dbs: Vec<f64> =
                            scan.iter().map(|s| s.1).filter(|v| v.is_finite()).collect();
                        scan_dbs.sort_by(|a, b| a.total_cmp(b));
                        let median_scan_db =
                            scan_dbs.get(scan_dbs.len() / 2).copied().unwrap_or(0.0);
                        let mut best_peak = None;
                        if let Some((best_deg, best_db)) = scan.iter().copied().max_by(|a, b| {
                            a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                        }) {
                            if best_db.is_finite() && (best_db - median_scan_db) >= 2.0 {
                                best_peak = Some((best_deg, best_db));
                                bearings_deg.push(BearingPoint {
                                    time_sec: t_offset,
                                    bearing_deg: best_deg,
                                    confidence: 0.9,
                                    label: format!("Beamformer ({best_db:.1} dB)"),
                                });
                            }
                        }
                        if ch_bufs.len() >= 3 {
                            let mut tdoas = Vec::new();
                            for c_idx in 1..ch_bufs.len() {
                                if let Some(b) = estimate_tdoa_bearing(
                                    slices[0],
                                    slices[c_idx],
                                    sr,
                                    spacing_m,
                                    1500.0,
                                ) {
                                    tdoas.push(b.tdoa_sec);
                                }
                            }
                            if tdoas.len() == ch_bufs.len() - 1 {
                                let coords: Vec<[f64; 2]> = (0..ch_bufs.len())
                                    .map(|i| {
                                        let ang = (i as f64) * std::f64::consts::TAU
                                            / (ch_bufs.len() as f64);
                                        [spacing_m * ang.cos(), spacing_m * ang.sin()]
                                    })
                                    .collect();
                                localization_2d = localize_2d_tdoa(&coords, &tdoas, 1500.0);
                            }
                        }
                        if let Some((best_deg, best_db)) = best_peak {
                            detections.push(DetectionEvent {
                                start_sec: 0.0,
                                end_sec: dur_sec.min(5.0),
                                low_freq_hz: lo,
                                high_freq_hz: hi,
                                peak_freq_hz: Some(0.5 * (lo + hi)),
                                snr_db: sanitize_f64(best_db),
                                confidence: 0.9,
                                label: format!("Beamformer_{:.0}deg", best_deg),
                                detector: "Beamformer_2D".into(),
                                notes: format!(
                                    "Peak {:.0} deg ({:.1} dB, {}ch){}",
                                    best_deg,
                                    best_db,
                                    slices.len(),
                                    if let Some(ref loc) = localization_2d {
                                        format!(", 2D ({:.1}m, {:.1}m)", loc.x_m, loc.y_m)
                                    } else {
                                        String::new()
                                    }
                                ),
                            });
                        }
                        format!(
                            "Delay-and-Sum Beamformer scanned {} angles ({}ch){}",
                            scan.len(),
                            slices.len(),
                            if let Some(ref loc) = localization_2d {
                                format!(", 2D pos ({:.1}m, {:.1}m)", loc.x_m, loc.y_m)
                            } else {
                                String::new()
                            }
                        )
                    }
                }
                "nonlinear_nlp" | "nlp" | "nonlinear" => {
                    let nlp_cfg = NlpConfig {
                        low_freq_hz: lo,
                        high_freq_hz: hi,
                        snr_db: snr_db.clamp(2.0, 40.0),
                        shr_thresh_db: p_f64("shr_thresh_db", -6.0),
                        jump_hz: p_f64("jump_hz", 250.0),
                        entropy_thresh: p_f64("entropy_thresh", 0.72),
                        min_dur_ms: p_f64("min_dur_ms", 40.0),
                    };
                    let norm: Vec<f64> = if (fs_scale - 1.0).abs() > 1e-9 {
                        samples.iter().map(|&s| s / fs_scale).collect()
                    } else {
                        samples.clone()
                    };
                    let res = run_nonlinear_detector(&norm, sr, &nlp_cfg);
                    detections = res.detections;
                    res.summary
                }
                other => {
                    return Err(format!("Unknown detector method '{other}'"));
                }
            }
        };

        // Extract aligned click waveforms & spectra for DetEdit QA when clicks were detected
        if !classified_clicks.is_empty() && click_waveforms.is_empty() {
            let max_clicks = classified_clicks.len().min(64);
            let half_win = ((0.0005 * sr).round() as usize).clamp(16, 128);
            let win_n = half_win * 2;
            let nfft_c = win_n.next_power_of_two().clamp(64, 512);
            let nfreq_c = nfft_c / 2 + 1;
            let step_f = (nfreq_c / 32).max(1);
            for r in (0..nfreq_c).step_by(step_f) {
                click_freqs_khz.push((r as f64 * sr / nfft_c as f64) / 1000.0);
            }
            let c_cfg = SpectrogramConfig {
                nfft: nfft_c,
                overlap_pct: 0.0,
                window: WindowKind::HannSymmetric,
                detrend_mean: true,
                window_len: Some(win_n),
            };
            for cc in classified_clicks.iter().take(max_clicks) {
                let center = (cc.click.peak_time_sec * sr).round() as usize;
                let s0 = center.saturating_sub(half_win);
                let s1 = (s0 + win_n).min(samples.len());
                let mut snip = vec![0.0_f64; win_n];
                let copy_len = s1.saturating_sub(s0).min(win_n);
                if copy_len > 0 {
                    snip[..copy_len].copy_from_slice(&samples[s0..s0 + copy_len]);
                }
                let peak = snip.iter().map(|v| v.abs()).fold(1e-9_f64, f64::max);
                let mut wf48 = Vec::with_capacity(48);
                for k in 0..48 {
                    let idx = (k * win_n) / 48;
                    wf48.push(sanitize_f32((snip[idx] / peak) as f32));
                }
                click_waveforms.push(wf48);
                if let Ok(sp) = compute_spectrogram(&snip, sr, &c_cfg, &self.calibration, repr) {
                    let mut row_db = Vec::with_capacity(click_freqs_khz.len());
                    for r in (0..nfreq_c).step_by(step_f) {
                        row_db.push(sanitize_f32(
                            sp.psd_db_f32.get(r).copied().unwrap_or(-100.0),
                        ));
                    }
                    click_spectra_db.push(row_db);
                }
            }
        }

        // Shift detection timestamps by window offset t_offset
        for d in &mut detections {
            d.start_sec += t_offset;
            d.end_sec += t_offset;
        }
        for cc in &mut classified_clicks {
            cc.click.peak_time_sec += t_offset;
        }

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        let mut density_histogram = vec![0u32; DENSITY_HISTOGRAM_BINS];
        let denom = file_duration_sec.max(1e-6);
        for d in &detections {
            let bin = ((d.start_sec / denom) * DENSITY_HISTOGRAM_BINS as f64)
                .floor()
                .clamp(0.0, (DENSITY_HISTOGRAM_BINS - 1) as f64) as usize;
            density_histogram[bin] = density_histogram[bin].saturating_add(1);
        }
        let total_detections_found = detections.len();

        let mut telemetry =
            compute_detector_telemetry_curves(&samples, sr, method, lo, hi, snr_db, t_offset, repr);
        telemetry.accepted_contours = accepted_contours;
        if !shrimp_veto_intervals.is_empty() {
            let max_veto_emit = 200usize;
            let n_iv = shrimp_veto_intervals.len();
            let step = (n_iv / max_veto_emit).max(1);
            let mid_freq = ((lo + hi) * 0.5).clamp(2_000.0, (nyq * 0.9).max(2_000.0));
            for &(iv_s, iv_e) in shrimp_veto_intervals
                .iter()
                .step_by(step)
                .take(max_veto_emit)
            {
                telemetry.vetoed_candidates.push(VetoedCandidate {
                    start_sec: sanitize_f64(iv_s + t_offset),
                    end_sec: sanitize_f64(iv_e.max(iv_s + 0.001) + t_offset),
                    peak_freq_hz: sanitize_f64(mid_freq),
                    stat_value: sanitize_f64(snr_db),
                    veto_reason: VetoReason::ShrimpCavitation,
                    detail: "Masked by Snapping-Shrimp Cavitation Veto".into(),
                });
            }
        }
        let requested_dbpp = matches!(p_str("threshold_mode"), Some("db_pp") | Some("dbpp"));
        let clip_ref = telemetry.clipping_report.as_ref();
        telemetry.sanity_report = Some(compute_detector_sanity_report(
            method,
            dur_sec,
            total_detections_found,
            &detections,
            &density_histogram,
            file_duration_sec,
            vetoed_shrimp_count,
            shrimp_veto,
            requested_dbpp,
            &self.calibration,
            clip_ref,
        ));

        Ok((
            DetectorRunResponse {
                detections,
                classified_clicks,
                click_waveforms,
                click_spectra_db,
                click_freqs_khz,
                vetoed_shrimp_count,
                sperm_ipi,
                fish_chorus,
                reef_ecology,
                bearings_deg,
                localization_2d,
                compute_ms,
                summary,
                cancelled: false,
                scanned_start_sec: sanitize_f64(t_offset),
                scanned_end_sec: sanitize_f64(t_offset + dur_sec),
                chunks_run: 1,
                diagnostic_note: None,
                density_histogram,
                total_detections_found,
                downsampled_for_display: false,
                telemetry: Some(telemetry),
            },
            sig_peak_db,
            sig_rms_db,
            sr,
            num_ch,
        ))
    }

    pub fn compute_selection_metrics(
        &mut self,
        channel: usize,
        start_sec: f64,
        end_sec: f64,
        low_hz: f64,
        high_hz: f64,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let span = (end_sec - start_sec).max(0.02);
        let (samples, sr, _, _) = self.read_processed_window(
            channel, start_sec, span, "none", low_hz, high_hz, false, false, 1.5, true,
        )?;
        let pager = self.require_pager()?;
        let repr = pager.source.meta.sample_repr;

        let nfft = 1024.min(samples.len().max(64));
        let nfft = if nfft.is_multiple_of(2) {
            nfft
        } else {
            nfft.saturating_sub(1).max(64)
        };
        let spec_cfg = SpectrogramConfig {
            nfft,
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        };
        let metrics = compute_selection_metrics(&samples, sr, &spec_cfg, &self.calibration, repr)
            .map_err(|e| format!("Selection metrics failed: {e}"))?;
        let spec = compute_spectrogram(&samples, sr, &spec_cfg, &self.calibration, repr)
            .map_err(|e| format!("Selection spectrogram failed: {e}"))?;
        let ecoacoustic = compute_ecoacoustic_indices(
            &spec,
            (20.0, 500.0),
            (low_hz.max(500.0), high_hz.min(sr * 0.5).max(1000.0)),
            -50.0,
            10,
        );
        let welch = compute_welch_psd(&samples, sr, &spec_cfg, &self.calibration, repr)
            .map_err(|e| format!("Welch PSD failed: {e}"))?;
        let decidecades = compute_decidecade_bands(&welch.freqs_hz, &welch.psd_db);

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        to_safe_json(&SelectionMetricsResponse {
            metrics,
            ecoacoustic,
            decidecades,
            compute_ms,
        })
    }

    pub fn compute_soundscape_and_diel(
        &mut self,
        channel: usize,
        selections_json: String,
        welch_mode: Option<String>,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let pager = self.require_pager()?;
        let meta = pager.source.meta.clone();
        let sr = meta.sample_rate as f64;
        let max_dur = (self.memory_cfg.max_viewport_frames() as f64) / sr;
        let span = meta.duration_sec.min(max_dur).clamp(0.1, 60.0);
        let (samples, _, _, _) = self.read_processed_window(
            channel, 0.0, span, "none", 0.0, 0.0, false, false, 1.5, true,
        )?;
        let nfft = 1024.min(samples.len().max(64));
        let nfft = if nfft.is_multiple_of(2) {
            nfft
        } else {
            nfft.saturating_sub(1).max(64)
        };
        let tave = ((samples.len() as f64 / sr) / 60.0).max(nfft as f64 / sr);
        let ltsa = compute_ltsa_columns(
            &samples,
            sr,
            &LtsaConfig {
                tave_sec: tave,
                nfft,
                window: WindowKind::TritonHanning,
                detrend_mean: true,
            },
            &self.calibration,
            meta.sample_repr,
        )
        .map_err(|e| format!("Soundscape LTSA failed: {e}"))?;

        let welch_avg = match welch_mode
            .as_deref()
            .unwrap_or("mean")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "median" | "robust_median" | "robustmedian" => WelchAveraging::RobustMedian,
            _ => WelchAveraging::Mean,
        };
        let welch_mode_label = match welch_avg {
            WelchAveraging::RobustMedian => "median".to_string(),
            WelchAveraging::Mean => "mean".to_string(),
        };
        let spec_cfg = SpectrogramConfig {
            nfft,
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        };
        let welch = compute_welch_psd_with_mode(
            &samples,
            sr,
            &spec_cfg,
            &self.calibration,
            meta.sample_repr,
            welch_avg,
        )
        .map_err(|e| format!("Soundscape Welch PSD failed: {e}"))?;

        let percentiles = compute_soundscape_percentiles(&ltsa);
        let hms_bins = match welch_avg {
            WelchAveraging::RobustMedian => {
                compute_hybrid_millidecades(&welch.freqs_hz, &welch.psd_db)
            }
            WelchAveraging::Mean => {
                compute_hybrid_millidecades(&percentiles.freqs_hz, &percentiles.l50_db)
            }
        };
        let fin_whale = run_fin_whale_index(&ltsa, &FinWhaleConfig::default());
        let eco_spec =
            compute_spectrogram(&samples, sr, &spec_cfg, &self.calibration, meta.sample_repr)
                .map_err(|e| format!("Soundscape ecoacoustic STFT failed: {e}"))?;
        let ecoacoustic = compute_ecoacoustic_indices(
            &eco_spec,
            (20.0, (sr * 0.5).min(2000.0)),
            ((sr * 0.5).min(1000.0), (sr * 0.5).clamp(1500.0, 12000.0)),
            -50.0,
            10,
        );

        let selections: Vec<SelectionRecord> =
            serde_json::from_str(&selections_json).unwrap_or_default();
        let base_hour = meta
            .start_utc
            .map(|dt| dt.hour() as f64 + dt.minute() as f64 / 60.0 + dt.second() as f64 / 3600.0)
            .unwrap_or(0.0);
        let hours: Vec<f64> = selections
            .iter()
            .map(|s| base_hour + s.begin_time_sec / 3600.0)
            .collect();
        let diel = compute_diel_activity(&hours);

        let reef_cap = samples.len().min((60.0 * sr).round() as usize);
        let reef_dur = reef_cap as f64 / sr;
        let reef_win_sec = (reef_dur / 12.0).clamp(1.0, 10.0);
        let start_utc_hour = meta
            .start_utc
            .map(|dt| dt.hour() as f64 + dt.minute() as f64 / 60.0 + dt.second() as f64 / 3600.0);
        let reef_ecology = compute_reef_snap_ecology(
            &samples[..reef_cap],
            sr,
            start_utc_hour,
            reef_win_sec,
            &VetoConfig::default(),
        );

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        to_safe_json(&SoundscapeDielResponse {
            percentiles,
            hms_bins,
            fin_whale,
            ecoacoustic,
            diel,
            reef_ecology,
            welch_mode: welch_mode_label,
            welch_freqs_hz: welch.freqs_hz,
            welch_psd_db: welch.psd_db,
            compute_ms,
        })
    }

    pub fn list_flowchart_presets(&self) -> Result<String, String> {
        let presets = vec![
            FlowGraph::preset_marine_pam(),
            FlowGraph::preset_beaked_whale_bearing(),
            FlowGraph::preset_hybrid_ai(),
            FlowGraph::preset_arabian_sea_coastal_pam(),
        ];
        to_safe_json(&presets)
    }

    pub fn run_flowchart(
        &mut self,
        graph_json: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let graph: FlowGraph = serde_json::from_str(&graph_json)
            .map_err(|e| format!("Invalid flowchart JSON: {e}"))?;
        let (sr, duration_sec, num_channels, repr) = {
            let pager = self.require_pager()?;
            (
                pager.source.meta.sample_rate as f64,
                pager.source.meta.duration_sec,
                pager.source.meta.num_channels,
                pager.source.meta.sample_repr,
            )
        };
        let fs_scale = match repr {
            SampleRepresentation::RawAdcCounts { bits_per_sample } => {
                (1u64 << bits_per_sample.saturating_sub(1).min(31)) as f64
            }
            SampleRepresentation::NormalizedFullScale => 1.0,
        };
        let scan_start = start_sec.clamp(0.0, duration_sec.max(0.0));
        let scan_end = (scan_start + span_sec.max(0.01)).min(duration_sec.max(scan_start));
        let total_span = (scan_end - scan_start).max(0.01);
        let total_frames_est = (total_span * sr).ceil() as u64;

        if total_frames_est <= MAX_SINGLE_CHUNK_FRAMES as u64 {
            let (mut ch0, sr_eff, t_offset, _) = self.read_processed_window(
                channel, scan_start, total_span, "none", 0.0, 0.0, false, false, 1.5, true,
            )?;
            let mut ch1 = if num_channels >= 2 {
                let (s1, _, _, _) = self.read_processed_window(
                    1, scan_start, total_span, "none", 0.0, 0.0, false, false, 1.5, true,
                )?;
                Some(s1)
            } else {
                None
            };
            if (fs_scale - 1.0).abs() > 1e-9 {
                let inv = 1.0 / fs_scale;
                for s in &mut ch0 {
                    *s *= inv;
                }
                if let Some(ref mut s1) = ch1 {
                    for s in s1.iter_mut() {
                        *s *= inv;
                    }
                }
            }

            let mut res = graph
                .execute(&ch0, ch1.as_deref(), sr_eff, None)
                .map_err(|e| format!("Flowchart execution failed: {e}"))?;
            for d in &mut res.detections {
                d.start_sec += t_offset;
                d.end_sec += t_offset;
            }
            for cc in &mut res.classified_clicks {
                cc.click.peak_time_sec += t_offset;
            }
            for b in &mut res.bearings_time_deg {
                b.0 += t_offset;
            }

            let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.last_dsp_ms = compute_ms;

            return to_safe_json(&FlowchartRunResponse {
                node_reports: res.node_reports,
                detections: res.detections,
                classified_clicks: res.classified_clicks,
                bearings_time_deg: res.bearings_time_deg,
                compute_ms,
            });
        }

        // Full-file / multi-chunk streaming flowchart execution across [scan_start, scan_end]
        let max_chunk_sec = (MAX_SINGLE_CHUNK_FRAMES as f64 / sr).max(1.0);
        let mut cursor = scan_start;
        let mut merged_reports: Vec<NodeRunReport> = Vec::new();
        let mut merged_dets: Vec<DetectionEvent> = Vec::new();
        let mut merged_clicks: Vec<ClassifiedClick> = Vec::new();
        let mut merged_bearings: Vec<(f64, f64, String)> = Vec::new();
        let mut chunks_run = 0usize;

        while cursor < scan_end - 1e-4 {
            let chunk_span = (scan_end - cursor).min(max_chunk_sec).max(0.05);
            let (mut ch0, sr_eff, t_offset, t_actual_end) = self.read_processed_window(
                channel, cursor, chunk_span, "none", 0.0, 0.0, false, false, 1.5, true,
            )?;
            if ch0.len() < 64 {
                break;
            }
            let mut ch1 = if num_channels >= 2 {
                let (s1, _, _, _) = self.read_processed_window(
                    1, cursor, chunk_span, "none", 0.0, 0.0, false, false, 1.5, true,
                )?;
                Some(s1)
            } else {
                None
            };
            if (fs_scale - 1.0).abs() > 1e-9 {
                let inv = 1.0 / fs_scale;
                for s in &mut ch0 {
                    *s *= inv;
                }
                if let Some(ref mut s1) = ch1 {
                    for s in s1.iter_mut() {
                        *s *= inv;
                    }
                }
            }

            let res = graph
                .execute(&ch0, ch1.as_deref(), sr_eff, None)
                .map_err(|e| format!("Flowchart chunk execution failed: {e}"))?;
            chunks_run += 1;

            for rep in res.node_reports {
                if let Some(existing) = merged_reports.iter_mut().find(|r| r.node_id == rep.node_id)
                {
                    existing.elapsed_ms += rep.elapsed_ms;
                    existing.items_produced =
                        existing.items_produced.saturating_add(rep.items_produced);
                    existing.status = rep.status;
                } else {
                    merged_reports.push(rep);
                }
            }
            for mut d in res.detections {
                d.start_sec += t_offset;
                d.end_sec += t_offset;
                if merged_dets.len() < MAX_DISPLAY_DETECTIONS {
                    merged_dets.push(d);
                }
            }
            for mut cc in res.classified_clicks {
                cc.click.peak_time_sec += t_offset;
                if merged_clicks.len() < MAX_MERGED_CLASSIFIED_CLICKS {
                    merged_clicks.push(cc);
                }
            }
            for mut b in res.bearings_time_deg {
                b.0 += t_offset;
                if merged_bearings.len() < MAX_MERGED_BEARINGS {
                    merged_bearings.push(b);
                }
            }

            if t_actual_end <= cursor + 1e-6 || t_actual_end >= scan_end - 1e-4 {
                break;
            }
            cursor = t_actual_end;
        }

        if chunks_run > 1 {
            for rep in &mut merged_reports {
                rep.status = format!("{} ({} chunks)", rep.status, chunks_run);
            }
        }

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        to_safe_json(&FlowchartRunResponse {
            node_reports: merged_reports,
            detections: merged_dets,
            classified_clicks: merged_clicks,
            bearings_time_deg: merged_bearings,
            compute_ms,
        })
    }

    pub fn train_ai_model(
        &mut self,
        arch: String,
        selections_json: String,
        channel: usize,
        epochs: usize,
        opts_json: Option<String>,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let opts: AiTrainOptions = match opts_json.as_deref() {
            Some(s) if !s.trim().is_empty() => {
                serde_json::from_str(s).map_err(|e| format!("Invalid train options JSON: {e}"))?
            }
            _ => AiTrainOptions::default(),
        };
        let neg_mode = opts
            .neg_mining
            .as_deref()
            .map(NegativeMiningMode::from_str_lossy)
            .unwrap_or(NegativeMiningMode::Off);
        let jitter_pct = opts.time_jitter_pct.unwrap_or(0.0).clamp(0.0, 0.25);

        let selections: Vec<SelectionRecord> = serde_json::from_str(&selections_json)
            .map_err(|e| format!("Invalid selections JSON: {e}"))?;
        if selections.len() < 4 && neg_mode == NegativeMiningMode::Off {
            return Err("Need at least 4 labeled selections across >= 2 classes to train".into());
        }
        if selections.len() < 2 {
            return Err("Need at least 2 labeled selections to train".into());
        }

        let (total_dur, sr_meta, num_ch_meta) = {
            let p = self.require_pager()?;
            (
                p.source.meta.duration_sec,
                p.source.meta.sample_rate as f64,
                p.source.meta.num_channels,
            )
        };
        let ch_clamped = channel.min(num_ch_meta.saturating_sub(1) as usize);

        let mut label_to_idx: HashMap<String, usize> = HashMap::new();
        let mut labels: Vec<String> = Vec::new();
        for s in &selections {
            if !label_to_idx.contains_key(&s.label) {
                let idx = labels.len();
                label_to_idx.insert(s.label.clone(), idx);
                labels.push(s.label.clone());
            }
        }
        if labels.len() < 2 && neg_mode == NegativeMiningMode::Off {
            return Err(
                "Need at least 2 distinct species/call labels to train a classifier".into(),
            );
        }

        // Per-class stratified contiguous temporal-block 75/25 split (sorted by time to avoid leakage)
        let mut by_class: Vec<Vec<usize>> = vec![Vec::new(); labels.len()];
        for (i, s) in selections.iter().enumerate() {
            by_class[label_to_idx[&s.label]].push(i);
        }
        for idxs in &mut by_class {
            idxs.sort_by(|&a, &b| {
                selections[a]
                    .begin_time_sec
                    .total_cmp(&selections[b].begin_time_sec)
            });
        }

        // Tuples: (begin_sec, end_sec, low_hz, high_hz, class_idx, label, source_file, is_positive)
        type SampleItem = (f64, f64, f64, f64, usize, String, String, bool);
        let mut train_items: Vec<SampleItem> = Vec::new();
        let mut val_items: Vec<SampleItem> = Vec::new();
        for idxs in &by_class {
            if idxs.len() == 1 {
                let s = &selections[idxs[0]];
                train_items.push((
                    s.begin_time_sec,
                    s.end_time_sec,
                    s.low_freq_hz,
                    s.high_freq_hz,
                    label_to_idx[&s.label],
                    s.label.clone(),
                    s.source_file.clone(),
                    true,
                ));
            } else {
                let cut = (idxs.len() * 3 / 4).max(1).min(idxs.len() - 1);
                for &i in &idxs[..cut] {
                    let s = &selections[i];
                    train_items.push((
                        s.begin_time_sec,
                        s.end_time_sec,
                        s.low_freq_hz,
                        s.high_freq_hz,
                        label_to_idx[&s.label],
                        s.label.clone(),
                        s.source_file.clone(),
                        true,
                    ));
                }
                for &i in &idxs[cut..] {
                    let s = &selections[i];
                    val_items.push((
                        s.begin_time_sec,
                        s.end_time_sec,
                        s.low_freq_hz,
                        s.high_freq_hz,
                        label_to_idx[&s.label],
                        s.label.clone(),
                        s.source_file.clone(),
                        true,
                    ));
                }
            }
        }
        if val_items.is_empty() && train_items.len() >= 2 {
            if let Some(last) = train_items.pop() {
                val_items.push(last);
            }
        }

        // Optional zero-leakage Hard-Negative / Uniform Background Mining
        if neg_mode != NegativeMiningMode::Off && total_dur > 2.0 {
            let bg_label = "Background".to_string();
            let bg_cls = if let Some(&existing) = label_to_idx.get(&bg_label) {
                existing
            } else {
                let idx = labels.len();
                label_to_idx.insert(bg_label.clone(), idx);
                labels.push(bg_label.clone());
                idx
            };

            let all_anns: Vec<(f64, f64)> = selections
                .iter()
                .map(|s| (s.begin_time_sec, s.end_time_sec))
                .collect();
            let mean_dur = (selections
                .iter()
                .map(|s| (s.end_time_sec - s.begin_time_sec).max(0.05))
                .sum::<f64>()
                / selections.len().max(1) as f64)
                .clamp(0.1, 3.0);
            let mean_lo = selections.iter().map(|s| s.low_freq_hz).sum::<f64>()
                / selections.len().max(1) as f64;
            let mean_hi = selections.iter().map(|s| s.high_freq_hz).sum::<f64>()
                / selections.len().max(1) as f64;
            let neg_ratio = opts.neg_ratio.unwrap_or(1.0).clamp(0.25, 4.0);
            let tr_neg_target =
                ((train_items.len() as f64 * neg_ratio).round() as usize).clamp(2, 64);
            let va_neg_target =
                ((val_items.len() as f64 * neg_ratio).round() as usize).clamp(1, 32);

            // Temporal split point for strict zero-leakage negative mining
            let split_t = (total_dur * 0.75)
                .clamp(mean_dur + 0.5, (total_dur - mean_dur - 0.5).max(mean_dur));

            let pager_ref = self.require_pager()?;
            let energy_fn = |w0: f64, w1: f64| -> f64 {
                let sf = (w0.max(0.0) * sr_meta).floor() as u64;
                let nf = (((w1 - w0).max(0.02) * sr_meta).ceil() as usize).clamp(32, 32_768);
                match pager_ref.read_cached_window(ch_clamped, sf, nf) {
                    Ok(buf) if !buf.is_empty() => {
                        let e = buf.iter().map(|&v| v * v).sum::<f64>() / buf.len() as f64;
                        e.sqrt()
                    }
                    _ => 0.0,
                }
            };

            let tr_negs = mine_background_windows(
                0.0,
                split_t,
                &all_anns,
                mean_dur,
                0.5,
                tr_neg_target,
                neg_mode,
                202_701,
                energy_fn,
            );
            let va_negs = mine_background_windows(
                split_t,
                total_dur,
                &all_anns,
                mean_dur,
                0.5,
                va_neg_target,
                neg_mode,
                202_702,
                energy_fn,
            );

            for (w0, w1) in tr_negs {
                train_items.push((
                    w0,
                    w1,
                    mean_lo,
                    mean_hi,
                    bg_cls,
                    bg_label.clone(),
                    self.session_name.clone(),
                    false,
                ));
            }
            for (w0, w1) in va_negs {
                val_items.push((
                    w0,
                    w1,
                    mean_lo,
                    mean_hi,
                    bg_cls,
                    bg_label.clone(),
                    self.session_name.clone(),
                    false,
                ));
            }
        }

        if labels.len() < 2 {
            return Err("Need at least 2 distinct classes to train a classifier".into());
        }

        let arch_lc = arch.trim().to_ascii_lowercase();
        let mut idx = SimilarityIndex::new();
        let mut tr_embs: Vec<Vec<f32>> = Vec::with_capacity(train_items.len());
        let mut va_embs: Vec<Vec<f32>> = Vec::with_capacity(val_items.len());
        let mut tr_patches: Vec<Vec<f32>> = Vec::with_capacity(train_items.len());
        let mut va_patches: Vec<Vec<f32>> = Vec::with_capacity(val_items.len());
        let mut tr_rocca: Vec<RoccaFeatures> = Vec::with_capacity(train_items.len());
        let mut va_rocca: Vec<RoccaFeatures> = Vec::with_capacity(val_items.len());
        let mut tr_y: Vec<usize> = Vec::with_capacity(train_items.len());
        let mut va_y: Vec<usize> = Vec::with_capacity(val_items.len());

        let pcen_cfg = self.pcen_config;
        let use_pcen = opts.use_pcen;

        for (i, item) in train_items.iter().enumerate() {
            let (mut b0, mut b1, lo_hz, hi_hz, cls, ref lbl, ref src_f, is_pos) = *item;
            if is_pos && jitter_pct > 0.0 {
                let (j0, j1) =
                    apply_time_shift_jitter(b0, b1, total_dur, jitter_pct, 9001 + i as u64);
                b0 = j0;
                b1 = j1;
            }
            let span = (b1 - b0).max(0.05);
            let (samples, sr, _, _) = self.read_processed_window(
                channel, b0, span, "none", lo_hz, hi_hz, false, false, 1.5, true,
            )?;
            let emb = extract_builtin_acoustic_embedding(&samples, sr);
            idx.add(EmbeddingItem {
                id: 0,
                label: lbl.clone(),
                source_file: src_f.clone(),
                start_sec: b0,
                end_sec: b1,
                low_freq_hz: lo_hz,
                high_freq_hz: hi_hz,
                vector: emb.clone(),
            });
            if arch_lc == "spec_cnn" {
                let patch = extract_mel_patch_2d_with_pcen(
                    &samples,
                    sr,
                    512,
                    32,
                    lo_hz.max(10.0),
                    hi_hz.min(sr * 0.5).max(lo_hz + 50.0),
                    32,
                    use_pcen,
                    Some(&pcen_cfg),
                );
                tr_patches.push(patch);
            } else if arch_lc == "rocca_rf" {
                let mut vals = [0.0_f64; 50];
                for (k, &v) in emb.iter().take(50).enumerate() {
                    vals[k] = v as f64;
                }
                vals[0] = lo_hz;
                vals[1] = hi_hz;
                vals[18] = span;
                tr_rocca.push(RoccaFeatures { values: vals });
            }
            tr_embs.push(emb);
            tr_y.push(cls);
        }

        for item in &val_items {
            let (b0, b1, lo_hz, hi_hz, cls, ref lbl, ref src_f, _) = *item;
            let span = (b1 - b0).max(0.05);
            let (samples, sr, _, _) = self.read_processed_window(
                channel, b0, span, "none", lo_hz, hi_hz, false, false, 1.5, true,
            )?;
            let emb = extract_builtin_acoustic_embedding(&samples, sr);
            idx.add(EmbeddingItem {
                id: 0,
                label: lbl.clone(),
                source_file: src_f.clone(),
                start_sec: b0,
                end_sec: b1,
                low_freq_hz: lo_hz,
                high_freq_hz: hi_hz,
                vector: emb.clone(),
            });
            if arch_lc == "spec_cnn" {
                let patch = extract_mel_patch_2d_with_pcen(
                    &samples,
                    sr,
                    512,
                    32,
                    lo_hz.max(10.0),
                    hi_hz.min(sr * 0.5).max(lo_hz + 50.0),
                    32,
                    use_pcen,
                    Some(&pcen_cfg),
                );
                va_patches.push(patch);
            } else if arch_lc == "rocca_rf" {
                let mut vals = [0.0_f64; 50];
                for (k, &v) in emb.iter().take(50).enumerate() {
                    vals[k] = v as f64;
                }
                vals[0] = lo_hz;
                vals[1] = hi_hz;
                vals[18] = span;
                va_rocca.push(RoccaFeatures { values: vals });
            }
            va_embs.push(emb);
            va_y.push(cls);
        }

        let cluster_pts = idx.project_2d_and_cluster(labels.len().clamp(2, 8));
        self.similarity_index = idx;

        let (history, report) = match arch_lc.as_str() {
            "spec_cnn" => {
                let cfg = SpecCnnConfig {
                    epochs: epochs.clamp(3, 60),
                    ..SpecCnnConfig::default()
                };
                let out =
                    train_spec_cnn(&tr_patches, &tr_y, &va_patches, &va_y, labels.clone(), &cfg)
                        .map_err(|e| format!("SpecCNN training failed: {e}"))?;
                (out.history, out.val_report)
            }
            "rocca_rf" => {
                let rf =
                    train_rocca_rf(&tr_rocca, &tr_y, labels.clone(), &RoccaRfConfig::default());
                let pred_probs: Vec<Vec<f32>> = va_rocca
                    .iter()
                    .map(|f| {
                        predict_whistle(&rf, f)
                            .probabilities
                            .into_iter()
                            .map(|p| p as f32)
                            .collect()
                    })
                    .collect();
                let report = soniclet_ai::evaluate_predictions(&va_y, &pred_probs, &labels);
                let hist = vec![EpochMetrics {
                    epoch: 1,
                    train_loss: 0.0,
                    val_loss: 1.0 - report.accuracy,
                    train_acc: report.accuracy,
                    val_acc: report.accuracy,
                }];
                (hist, report)
            }
            _ => {
                let cfg = AgileTrainConfig {
                    epochs: epochs.clamp(5, 200),
                    ..AgileTrainConfig::default()
                };
                let out =
                    train_agile_classifier(&tr_embs, &tr_y, &va_embs, &va_y, labels.clone(), &cfg)
                        .map_err(|e| format!("Agile MLP training failed: {e}"))?;
                (out.history, out.val_report)
            }
        };

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;

        let macro_pr_auc = report.macro_pr_auc;
        let optimal_threshold = report.optimal_threshold;
        let pr_curve = report.pr_curve.clone();
        let threshold_curve = report.threshold_curve.clone();

        to_safe_json(&AiTrainResponse {
            arch: arch_lc,
            labels,
            history,
            report,
            macro_pr_auc,
            optimal_threshold,
            pr_curve,
            threshold_curve,
            cluster_pts,
            compute_ms,
        })
    }

    pub fn build_similarity_and_pca(
        &mut self,
        selections_json: String,
        channel: usize,
        k: usize,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let selections: Vec<SelectionRecord> = serde_json::from_str(&selections_json)
            .map_err(|e| format!("Invalid selections JSON: {e}"))?;
        let mut idx = SimilarityIndex::new();
        for s in &selections {
            let span = (s.end_time_sec - s.begin_time_sec).max(0.04);
            let (samples, sr, _, _) = self.read_processed_window(
                channel,
                s.begin_time_sec,
                span,
                "none",
                s.low_freq_hz,
                s.high_freq_hz,
                false,
                false,
                1.5,
                true,
            )?;
            let emb = extract_builtin_acoustic_embedding(&samples, sr);
            idx.add(EmbeddingItem {
                id: 0,
                label: s.label.clone(),
                source_file: s.source_file.clone(),
                start_sec: s.begin_time_sec,
                end_sec: s.end_time_sec,
                low_freq_hz: s.low_freq_hz,
                high_freq_hz: s.high_freq_hz,
                vector: emb,
            });
        }
        let cluster_pts = idx.project_2d_and_cluster(k.clamp(1, 16));
        let count = idx.items.len();
        self.similarity_index = idx;

        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;
        to_safe_json(&SimilarityPcaResponse {
            count,
            cluster_pts,
            compute_ms,
        })
    }

    pub fn search_similar(
        &mut self,
        start_sec: f64,
        end_sec: f64,
        channel: usize,
        top_k: usize,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let span = (end_sec - start_sec).max(0.04);
        let (samples, sr, _, _) = self.read_processed_window(
            channel, start_sec, span, "none", 0.0, 0.0, false, false, 1.5, true,
        )?;
        let query = extract_builtin_acoustic_embedding(&samples, sr);
        let hits = self
            .similarity_index
            .search_top_k(&query, top_k.clamp(1, 100));
        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_dsp_ms = compute_ms;
        to_safe_json(&SimilaritySearchResponse { hits, compute_ms })
    }

    pub fn get_provenance_json(&self) -> String {
        GOLD_STANDARD_PROVENANCE_JSON.to_string()
    }

    pub fn run_live_self_test(&mut self) -> Result<String, String> {
        let cert = run_live_gold_standard_self_test();
        self.last_dsp_ms = cert.total_elapsed_ms;
        let json = to_safe_json(&cert)?;
        self.last_certificate = Some(cert);
        Ok(json)
    }

    pub fn export_certificate_pdf_bytes(&mut self) -> Vec<u8> {
        let cert = self.last_certificate.clone().unwrap_or_else(|| {
            let c = run_live_gold_standard_self_test();
            self.last_certificate = Some(c.clone());
            c
        });
        render_verification_certificate_pdf_bytes(&cert)
    }

    pub fn export_references_text(&self, format: String) -> String {
        let prov = load_gold_standard_provenance();
        match format.trim().to_ascii_lowercase().as_str() {
            "ris" => format_references_ris(&prov.references),
            "md" | "markdown" => format_references_markdown(&prov.references),
            _ => format_references_bibtex(&prov.references),
        }
    }

    pub fn build_repro_pack_zip_bytes(
        &mut self,
        selections_json: String,
        settings_json: String,
    ) -> Result<Vec<u8>, String> {
        let selections: Vec<SelectionRecord> =
            serde_json::from_str(&selections_json).unwrap_or_default();
        let cert = self.last_certificate.clone().unwrap_or_else(|| {
            let c = run_live_gold_standard_self_test();
            self.last_certificate = Some(c.clone());
            c
        });
        let prov = load_gold_standard_provenance();
        build_reproducibility_pack_zip_bytes(&ReproPackInput {
            session_settings_json: settings_json,
            selections,
            certificate: cert,
            references: prov.references,
        })
        .map_err(|e| format!("Reproducibility pack build failed: {e}"))
    }

    pub fn export_selections_text(
        &self,
        format: String,
        selections_json: String,
    ) -> Result<String, String> {
        let records: Vec<SelectionRecord> = serde_json::from_str(&selections_json)
            .map_err(|e| format!("Invalid selections JSON: {e}"))?;
        let anchor_utc: DateTime<Utc> = self
            .pager
            .as_ref()
            .and_then(|p| p.source.meta.start_utc)
            .unwrap_or_else(Utc::now);

        match format.trim().to_ascii_lowercase().as_str() {
            "raven_tsv" | "raven" | "tsv" => {
                let mut out = String::from(
                    "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tLabel\tConfidence\tSPL RMS (dB)\tPeak Freq (Hz)\tDetector\tReview\tNotes\n",
                );
                for (idx, r) in records.iter().enumerate() {
                    let spl = r.spl_rms_db.map(|v| format!("{v:.2}")).unwrap_or_default();
                    let pf = r
                        .peak_freq_hz
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_default();
                    out.push_str(&format!(
                        "{}\tSpectrogram 1\t{}\t{:.6}\t{:.6}\t{:.2}\t{:.2}\t{}\t{:.4}\t{}\t{}\t{}\t{}\t{}\n",
                        idx + 1,
                        r.channel,
                        r.begin_time_sec,
                        r.end_time_sec,
                        r.low_freq_hz,
                        r.high_freq_hz,
                        r.label.replace(['\t', '\n', '\r'], " "),
                        r.confidence,
                        spl,
                        pf,
                        r.detector_source.replace(['\t', '\n', '\r'], " "),
                        r.review_status.as_str(),
                        r.notes.replace(['\t', '\n', '\r'], " "),
                    ));
                }
                Ok(out)
            }
            "audacity" => {
                let mut out = String::new();
                for r in &records {
                    out.push_str(&format!(
                        "{:.6}\t{:.6}\t{}\n",
                        r.begin_time_sec,
                        r.end_time_sec,
                        r.label.replace(['\t', '\n', '\r'], " ")
                    ));
                }
                Ok(out)
            }
            "csv" => {
                let mut out = String::from(
                    "id,deployment_id,source_file,channel,begin_time_sec,end_time_sec,low_freq_hz,high_freq_hz,label,confidence,detector_source,review_status,spl_rms_db,peak_freq_hz,notes\n",
                );
                for r in &records {
                    out.push_str(&format!(
                        "{},{},{},{},{:.6},{:.6},{:.2},{:.2},{},{:.4},{},{},{},{},{}\n",
                        r.id,
                        csv_escape(&r.deployment_id),
                        csv_escape(&r.source_file),
                        r.channel,
                        r.begin_time_sec,
                        r.end_time_sec,
                        r.low_freq_hz,
                        r.high_freq_hz,
                        csv_escape(&r.label),
                        r.confidence,
                        csv_escape(&r.detector_source),
                        r.review_status.as_str(),
                        r.spl_rms_db.map(|v| format!("{v:.3}")).unwrap_or_default(),
                        r.peak_freq_hz
                            .map(|v| format!("{v:.2}"))
                            .unwrap_or_default(),
                        csv_escape(&r.notes),
                    ));
                }
                Ok(out)
            }
            "json" => serde_json::to_string_pretty(&records).map_err(|e| e.to_string()),
            "tethys_xml" | "tethys" | "xml" => {
                let mut out = String::new();
                out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
                out.push_str("<ty:Detections xmlns:ty=\"http://tethys.sdsu.edu/schema/1.0\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\n");
                out.push_str(&format!("  <Id>{}</Id>\n", xml_esc(&self.session_name)));
                out.push_str("  <Algorithm>\n    <Software>Soniclet</Software>\n    <Version>1.0.0</Version>\n    <Reference>https://doi.org/10.5281/zenodo.25562296</Reference>\n  </Algorithm>\n  <OnEffort>\n");
                for r in &records {
                    let (tsn, sci) = lookup_itis_tsn(&r.label);
                    let ts = anchor_utc
                        + Duration::microseconds((r.begin_time_sec * 1_000_000.0).round() as i64);
                    let te = anchor_utc
                        + Duration::microseconds((r.end_time_sec * 1_000_000.0).round() as i64);
                    out.push_str(&format!(
                        "    <Detection>\n      <Start>{}</Start>\n      <End>{}</End>\n      <Channel>{}</Channel>\n      <SpeciesId Group=\"{}\">{}</SpeciesId>\n      <Call>{}</Call>\n      <Parameters>\n        <LowFreqHz>{:.2}</LowFreqHz>\n        <HighFreqHz>{:.2}</HighFreqHz>\n        <Confidence>{:.4}</Confidence>\n        <Detector>{}</Detector>\n        <ReviewStatus>{}</ReviewStatus>\n      </Parameters>\n    </Detection>\n",
                        ts.to_rfc3339(),
                        te.to_rfc3339(),
                        r.channel,
                        xml_esc(sci),
                        tsn,
                        xml_esc(&r.label),
                        r.low_freq_hz,
                        r.high_freq_hz,
                        r.confidence,
                        xml_esc(&r.detector_source),
                        r.review_status.as_str(),
                    ));
                }
                out.push_str("  </OnEffort>\n</ty:Detections>\n");
                Ok(out)
            }
            other => Err(format!("Unsupported selection export format '{other}'")),
        }
    }

    pub fn build_telemetry_snapshot(&self) -> TelemetrySnapshot {
        let (audio_bytes, pager_spec_bytes) = self
            .pager
            .as_ref()
            .map(|p| {
                let (a, s) = p.stats();
                (a.bytes_used, s.bytes_used)
            })
            .unwrap_or((0, 0));
        let lru_bytes: usize = self.tile_lru.iter().map(|(k, v)| k.len() + v.len()).sum();
        let audio_cache_mb = audio_bytes as f64 / (1024.0 * 1024.0);
        let spec_cache_mb = (pager_spec_bytes + lru_bytes) as f64 / (1024.0 * 1024.0);
        TelemetrySnapshot {
            cache_used_mb: audio_cache_mb + spec_cache_mb,
            audio_cache_mb,
            spec_cache_mb,
            total_budget_mb: self.memory_cfg.total_budget_mb,
            system_ram_mb: self.memory_cfg.system_ram_mb,
            last_dsp_ms: self.last_dsp_ms,
            renderer: self.renderer.clone(),
            diagnostics: self.log.snapshot(),
        }
    }

    pub fn get_telemetry(&self) -> Result<String, String> {
        let snap = self.build_telemetry_snapshot();
        to_safe_json(&snap)
    }

    pub fn clear_caches(&mut self) -> Result<String, String> {
        let (fa, fs_pager) = if let Some(pager) = &self.pager {
            pager.clear_all_caches()
        } else {
            (0, 0)
        };
        let fs_lru: usize = self.tile_lru.iter().map(|(k, v)| k.len() + v.len()).sum();
        self.tile_lru.clear();
        let fa_mb = fa as f64 / (1024.0 * 1024.0);
        let fs_mb = (fs_pager + fs_lru) as f64 / (1024.0 * 1024.0);
        let total_mb = fa_mb + fs_mb;
        self.log.info(
            Subsystem::System,
            format!(
                "Cleared RAM & tile caches ({total_mb:.2} MB freed: {fa_mb:.2} MB audio, {fs_mb:.2} MB spec)"
            ),
        );
        to_safe_json(&serde_json::json!({
            "freed_audio_mb": fa_mb,
            "freed_spec_mb": fs_mb,
            "total_freed_mb": total_mb
        }))
    }

    pub fn set_memory_budget(&mut self, budget_mb: usize) -> Result<String, String> {
        self.memory_cfg.preset = MemoryPreset::Custom;
        self.memory_cfg.total_budget_mb = budget_mb.clamp(256, 32_768);
        if let Some(ref pager) = self.pager {
            pager.apply_memory_config(&self.memory_cfg);
        }
        self.log.info(
            Subsystem::System,
            format!(
                "Memory budget updated to {} MB",
                self.memory_cfg.total_budget_mb
            ),
        );
        self.get_telemetry()
    }

    // ========================================================================
    // WAVE 3 BIOACOUSTICS PRO COMMANDS (HPSS, Pitch/Contour, 3D/TMA/Multipath, Sonar, Bouts)
    // ========================================================================

    pub fn set_hpss_mode(&mut self, mode: String) -> Result<String, String> {
        let parsed = HpssMode::from_str_lossy(&mode);
        self.hpss_mode = parsed;
        self.tile_lru.clear();
        self.log.info(
            Subsystem::Dsp,
            format!("HPSS separation mode set to '{}'", parsed.as_str()),
        );
        to_safe_json(&serde_json::json!({
            "hpss_mode": parsed.as_str()
        }))
    }

    pub fn set_pcen_params(
        &mut self,
        time_constant_sec: f64,
        gain: f64,
        bias: f64,
        power: f64,
    ) -> Result<String, String> {
        let cfg = PcenConfig {
            time_constant_sec: if time_constant_sec.is_finite() {
                time_constant_sec.clamp(0.01, 10.0)
            } else {
                0.400
            },
            gain: if gain.is_finite() {
                gain.clamp(0.0, 1.0)
            } else {
                0.98
            },
            bias: if bias.is_finite() {
                bias.clamp(0.0, 20.0)
            } else {
                2.0
            },
            power: if power.is_finite() {
                power.clamp(0.0, 1.0)
            } else {
                0.5
            },
            eps: self.pcen_config.eps,
        };
        self.pcen_config = cfg;
        self.tile_lru.clear();
        self.log.info(
            Subsystem::Dsp,
            format!(
                "PCEN updated: T={:.3}s, alpha={:.2}, delta={:.2}, r={:.2}",
                cfg.time_constant_sec, cfg.gain, cfg.bias, cfg.power
            ),
        );
        to_safe_json(&cfg)
    }

    pub fn run_segmentation_scan(
        &mut self,
        channel: Option<usize>,
        start_sec: f64,
        span_sec: f64,
        threshold: f64,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let ch = channel.unwrap_or(0);
        let thr = if threshold.is_finite() {
            threshold.clamp(0.05, 0.99) as f32
        } else {
            0.5
        };
        let (samples, sr, t_start, t_end) = self.read_processed_window(
            ch, start_sec, span_sec, "none", 0.0, 0.0, false, false, 1.5, false,
        )?;

        let mask_rows = 48usize;
        let mask_cols = 64usize;
        let f_min = (sr * 0.02).clamp(100.0, 2_000.0);
        let f_max = (sr * 0.45).max(f_min + 200.0);

        let rms = if samples.is_empty() {
            0.0
        } else {
            (samples.iter().map(|v| v * v).sum::<f64>() / samples.len() as f64).sqrt()
        };
        let peak_abs = samples.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let peak_db = 20.0 * peak_abs.max(1e-12).log10();

        let mut patch = vec![0.0_f32; mask_rows * mask_cols];
        let nfft_seg = 512usize.min(samples.len().next_power_of_two()).max(64);
        if rms >= 1e-4 && peak_db >= -50.0 && samples.len() >= nfft_seg {
            if let Ok(pcen) =
                compute_pcen_spectrogram(&samples, sr, nfft_seg, 50.0, &self.pcen_config)
            {
                let df = sr / nfft_seg as f64;
                for r in 0..mask_rows {
                    let f_hz = f_min + (r as f64 / (mask_rows - 1).max(1) as f64) * (f_max - f_min);
                    let bin_f = (f_hz / df).clamp(0.0, (pcen.nfreq.saturating_sub(1)) as f64);
                    let b0 = bin_f.floor() as usize;
                    let b1 = (b0 + 1).min(pcen.nfreq.saturating_sub(1));
                    let bf = bin_f - b0 as f64;
                    for c in 0..mask_cols {
                        let col_f = (c as f64 / (mask_cols - 1).max(1) as f64)
                            * (pcen.ntime.saturating_sub(1) as f64);
                        let c0 = col_f.floor() as usize;
                        let c1 = (c0 + 1).min(pcen.ntime.saturating_sub(1));
                        let cf = col_f - c0 as f64;
                        let v00 = pcen.pcen_raw[c0 * pcen.nfreq + b0];
                        let v01 = pcen.pcen_raw[c0 * pcen.nfreq + b1];
                        let v10 = pcen.pcen_raw[c1 * pcen.nfreq + b0];
                        let v11 = pcen.pcen_raw[c1 * pcen.nfreq + b1];
                        let v0 = v00 + (v01 - v00) * bf;
                        let v1 = v10 + (v11 - v10) * bf;
                        patch[r * mask_cols + c] = (v0 + (v1 - v0) * cf) as f32;
                    }
                }
                let n = patch.len() as f64;
                let mean = patch.iter().map(|&v| v as f64).sum::<f64>() / n;
                let std = (patch
                    .iter()
                    .map(|&v| {
                        let d = v as f64 - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / n)
                    .sqrt();
                if std > 1e-6 {
                    for v in &mut patch {
                        *v = (((*v as f64) - mean) / std).clamp(-6.0, 6.0) as f32;
                    }
                } else {
                    patch.fill(0.0);
                }
            }
        }

        // Pure-Rust ONNX 2D Conv(3x3 tonal ridge filter) -> Sigmoid segmentation mask
        let ridge_kernel: [f32; 9] = [
            -0.40, -0.60, -0.40, //
            0.70, 1.40, 0.70, //
            -0.40, -0.60, -0.40,
        ];
        let bias = -5.5_f32;
        let onnx_bytes = encode_conv2d_sigmoid_mask_onnx(&ridge_kernel, bias, mask_rows, mask_cols);
        let sess = OnnxSession::load_from_bytes(&onnx_bytes, Some(&[1, 1, mask_rows, mask_cols]))
            .map_err(|e| format!("Segmentation ONNX load failed: {e}"))?;
        let mask_probs = run_segmentation_mask_2d(&sess, &patch, mask_rows, mask_cols, false)
            .map_err(|e| format!("Segmentation ONNX inference failed: {e}"))?;

        let contours = extract_contours_from_mask_2d(
            &mask_probs,
            mask_rows,
            mask_cols,
            thr,
            t_start,
            t_end,
            f_min,
            f_max,
        );

        let detections: Vec<DetectionEvent> = contours
            .iter()
            .map(|c| DetectionEvent {
                start_sec: c.start_sec,
                end_sec: c.end_sec,
                low_freq_hz: c.low_freq_hz,
                high_freq_hz: c.high_freq_hz,
                peak_freq_hz: Some(c.peak_freq_hz),
                snr_db: (c.mean_confidence as f64 * 20.0),
                confidence: c.mean_confidence as f64,
                label: format!("SegMask_{}", c.predicted_species),
                detector: "ONNX_SegMask2D".into(),
                notes: format!(
                    "2D ONNX Mask ({} px, mask {:.0}%) | ROCCA RF: {} ({:.0}%)",
                    c.pixel_count,
                    c.mean_confidence * 100.0,
                    c.predicted_species,
                    c.species_confidence * 100.0
                ),
            })
            .collect();

        let diagnostic_note = if detections.is_empty() {
            Some(format!(
                "2D ONNX segmentation mask found 0 contours above threshold {:.2} across {:.0}-{:.0} Hz.",
                thr, f_min, f_max
            ))
        } else {
            None
        };

        self.last_dsp_ms = t0.elapsed().as_secs_f64() * 1000.0;
        to_safe_json(&SegmentationScanResponse {
            mask_cols,
            mask_rows,
            t_start: sanitize_f64(t_start),
            t_end: sanitize_f64(t_end),
            f_min: sanitize_f64(f_min),
            f_max: sanitize_f64(f_max),
            mask_probs,
            detections,
            contours,
            diagnostic_note,
        })
    }

    pub fn import_pgdf_bytes(
        &self,
        bytes: Vec<u8>,
        fallback_sr: Option<u32>,
    ) -> Result<String, String> {
        let sr = fallback_sr
            .or_else(|| self.pager.as_ref().map(|p| p.source.meta.sample_rate))
            .or(Some(96_000));
        let parsed = parse_pgdf_bytes(&bytes, sr).map_err(|e| format!("{e}"))?;
        let detections: Vec<DetectionEvent> = parsed
            .detections
            .iter()
            .map(|d| DetectionEvent {
                start_sec: sanitize_f64(d.start_sec),
                end_sec: sanitize_f64(d.end_sec),
                low_freq_hz: sanitize_f64(d.low_freq_hz),
                high_freq_hz: sanitize_f64(d.high_freq_hz),
                peak_freq_hz: d.peak_freq_hz.map(sanitize_f64),
                snr_db: sanitize_f64(d.amplitude_db),
                confidence: 1.0,
                label: d.label.clone(),
                detector: d.detector.clone(),
                notes: d.notes.clone(),
            })
            .collect();
        let count = detections.len();
        to_safe_json(&serde_json::json!({
            "header": parsed.header,
            "module_version": parsed.module_version,
            "sample_rate_used": parsed.sample_rate_used,
            "has_file_footer": parsed.has_file_footer,
            "skipped_records": parsed.skipped_records,
            "count": count,
            "pgdf_detections": parsed.detections,
            "detections": detections,
        }))
    }

    pub fn compute_pitch_contour(
        &mut self,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        min_f0_hz: f64,
        max_f0_hz: f64,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let (samples, sr, t_offset, _) = self.read_processed_window(
            channel, start_sec, span_sec, "none", 0.0, 0.0, false, false, 1.5, false,
        )?;
        let mut res = compute_pitch_contour(&samples, sr, min_f0_hz, max_f0_hz);
        for t in &mut res.times_sec {
            *t += t_offset;
        }
        self.last_dsp_ms = t0.elapsed().as_secs_f64() * 1000.0;
        to_safe_json(&res)
    }

    pub fn analyze_traced_contour(
        &mut self,
        channel: usize,
        points_json: String,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let pts: Vec<[f64; 2]> = serde_json::from_str(&points_json)
            .map_err(|e| format!("Invalid traced contour points JSON: {e}"))?;
        if pts.is_empty() {
            return Err("Traced contour requires at least 1 [time_sec, freq_hz] point".into());
        }
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for p in &pts {
            if p[0].is_finite() {
                t_min = t_min.min(p[0]);
                t_max = t_max.max(p[0]);
            }
        }
        let pad = 0.05;
        let start_sec = (t_min - pad).max(0.0);
        let span_sec = ((t_max - t_min) + 2.0 * pad).max(0.05);
        let (samples, sr, t_offset, _) = self.read_processed_window(
            channel, start_sec, span_sec, "none", 0.0, 0.0, false, false, 1.5, false,
        )?;
        let rel_pts: Vec<[f64; 2]> = pts
            .iter()
            .map(|p| [(p[0] - t_offset).max(0.0), p[1]])
            .collect();
        let mut analysis = analyze_traced_contour(&samples, sr, &rel_pts);
        analysis.start_sec += t_offset;
        analysis.end_sec += t_offset;
        self.last_dsp_ms = t0.elapsed().as_secs_f64() * 1000.0;
        to_safe_json(&analysis)
    }

    pub fn localize_3d_tdoa(
        &self,
        hydrophones_json: String,
        tdoas_json: String,
        sound_speed: f64,
    ) -> Result<String, String> {
        let hydrophones: Vec<[f64; 3]> = serde_json::from_str(&hydrophones_json)
            .map_err(|e| format!("Invalid hydrophones JSON: {e}"))?;
        let tdoas: Vec<f64> =
            serde_json::from_str(&tdoas_json).map_err(|e| format!("Invalid tdoas JSON: {e}"))?;
        let res = localize_3d_tdoa(&hydrophones, &tdoas, sound_speed)?;
        to_safe_json(&res)
    }

    pub fn solve_tma_bearings(&self, observations_json: String) -> Result<String, String> {
        let obs: Vec<TmaObservation> = serde_json::from_str(&observations_json)
            .map_err(|e| format!("Invalid TMA observations JSON: {e}"))?;
        let res = solve_tma_bearings(&obs)?;
        to_safe_json(&res)
    }

    pub fn estimate_multipath_range(
        &mut self,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        hydrophone_depth_m: f64,
        water_depth_m: f64,
        sound_speed: f64,
    ) -> Result<String, String> {
        let t0 = Instant::now();
        let (samples, sr, _, _) = self.read_processed_window(
            channel, start_sec, span_sec, "none", 0.0, 0.0, false, false, 1.5, true,
        )?;
        let res =
            estimate_multipath_range(&samples, sr, hydrophone_depth_m, water_depth_m, sound_speed);
        self.last_dsp_ms = t0.elapsed().as_secs_f64() * 1000.0;
        to_safe_json(&res)
    }

    pub fn compute_sonar_range(&self, req_json: String) -> Result<String, String> {
        let req: SonarRangeRequest = serde_json::from_str(&req_json)
            .map_err(|e| format!("Invalid sonar range request JSON: {e}"))?;
        let res = compute_sonar_range(&req);
        to_safe_json(&res)
    }

    pub fn compute_presence_bouts(
        &self,
        times_json: String,
        total_duration_sec: f64,
        bin_sec: f64,
        max_bout_gap_sec: f64,
    ) -> Result<String, String> {
        let times: Vec<f64> =
            serde_json::from_str(&times_json).map_err(|e| format!("Invalid times JSON: {e}"))?;
        let res = compute_presence_bouts(&times, total_duration_sec, bin_sec, max_bout_gap_sec);
        to_safe_json(&res)
    }

    /// Anti-aliased integer decimation of the active recording (chunked O(1) RAM) returning a PCM16 WAV.
    pub fn decimate_audio_wav_bytes(
        &mut self,
        channel: usize,
        factor: usize,
    ) -> Result<Vec<u8>, String> {
        let f = factor.clamp(2, 64);
        let (sr, duration_sec) = {
            let p = self.require_pager()?;
            (p.source.meta.sample_rate as f64, p.source.meta.duration_sec)
        };
        let span = duration_sec
            .min(MAX_SINGLE_CHUNK_FRAMES as f64 / sr)
            .max(0.05);
        let (samples, _, _, _) = self.read_processed_window(
            channel, 0.0, span, "none", 0.0, 0.0, false, false, 1.5, true,
        )?;
        let (dec, new_sr) =
            decimate_signal(&samples, sr, f).map_err(|e| format!("Decimation failed: {e}"))?;
        let peak = dec
            .iter()
            .map(|v| v.abs())
            .fold(1e-9_f64, f64::max)
            .max(1.0);
        let sr_u32 = new_sr.round().max(100.0) as u32;
        let data_bytes = (dec.len() * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&sr_u32.to_le_bytes());
        wav.extend_from_slice(&(sr_u32 * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for &v in &dec {
            let q = ((v / peak).clamp(-1.0, 1.0) * 32767.0).round() as i16;
            wav.extend_from_slice(&q.to_le_bytes());
        }
        Ok(wav)
    }

    /// Live in-app smoke test verifying core detectors on calibrated in-memory acoustic ground truth.
    pub fn run_live_detector_smoke_test(&mut self) -> Result<String, String> {
        use std::f64::consts::PI;
        let t_all = Instant::now();
        let mut results: Vec<serde_json::Value> = Vec::new();

        // 1. BLED + GPL + Whistle + VAD on 2 s 4 kHz tonal burst (600->900 Hz)
        {
            let sr = 4000.0;
            let n = (sr * 3.0) as usize;
            let mut sig = vec![0.0_f64; n];
            for (i, s) in sig.iter_mut().enumerate() {
                let t = i as f64 / sr;
                let noise = ((i as f64 * 12.9898).sin() * 43758.5453).fract() * 0.02 - 0.01;
                *s = noise
                    + if (0.8..=1.8).contains(&t) {
                        let f = 600.0 + 250.0 * (t - 0.8);
                        0.6 * (2.0 * PI * f * t).sin()
                    } else {
                        0.0
                    };
            }
            let spec = compute_spectrogram(
                &sig,
                sr,
                &SpectrogramConfig {
                    nfft: 256,
                    overlap_pct: 75.0,
                    window: WindowKind::HannSymmetric,
                    detrend_mean: true,
                    window_len: None,
                },
                &CalibrationMode::Uncalibrated,
                SampleRepresentation::NormalizedFullScale,
            )
            .map_err(|e| format!("{e}"))?;

            let t0 = Instant::now();
            let bled = run_bled(
                &spec,
                &BledConfig {
                    low_freq_hz: 400.0,
                    high_freq_hz: 1200.0,
                    snr_threshold_db: 6.0,
                    ..BledConfig::default()
                },
            );
            results.push(serde_json::json!({ "detector": "BLED Energy", "passed": !bled.is_empty(), "detail": format!("{} event(s) in 400-1200 Hz", bled.len()), "ms": t0.elapsed().as_secs_f64()*1000.0 }));

            let t0 = Instant::now();
            let gpl = run_gpl_detector(
                &spec,
                &GplConfig {
                    low_freq_hz: 400.0,
                    high_freq_hz: 1200.0,
                    threshold_multiplier: 4.0,
                    ..GplConfig::default()
                },
            );
            results.push(serde_json::json!({ "detector": "PAMGuard GPL Whale", "passed": !gpl.is_empty(), "detail": format!("{} tonal call(s)", gpl.len()), "ms": t0.elapsed().as_secs_f64()*1000.0 }));

            let t0 = Instant::now();
            let wm = run_whistle_and_moan(
                &spec,
                &WhistleMoanConfig {
                    low_freq_hz: 400.0,
                    high_freq_hz: 1200.0,
                    snr_threshold_db: 6.0,
                    ..WhistleMoanConfig::default()
                },
            );
            results.push(serde_json::json!({ "detector": "Whistle & Moan + ROCCA", "passed": !wm.is_empty(), "detail": format!("{} contour(s) + 50 features", wm.len()), "ms": t0.elapsed().as_secs_f64()*1000.0 }));

            let t0 = Instant::now();
            let vad = run_vad_segmenter(
                &sig,
                sr,
                &VadConfig {
                    threshold_db: 6.0,
                    ..VadConfig::default()
                },
            );
            results.push(serde_json::json!({ "detector": "Energy VAD Segmenter", "passed": !vad.is_empty(), "detail": format!("{} active bout(s)", vad.len()), "ms": t0.elapsed().as_secs_f64()*1000.0 }));
        }

        // 2. SPICE Clicks + CTI + Chinese Whispers + Shrimp Veto on 96 kHz impulse train
        {
            let sr = 96_000.0;
            let n = (sr * 0.5) as usize;
            let mut sig = vec![0.0_f64; n];
            for k in 0..8usize {
                let c0 = 4000 + k * 4800; // 50 ms exact ICI
                for d in 0..32 {
                    if c0 + d < n {
                        let t = d as f64 / sr;
                        sig[c0 + d] += (-t / 0.00008).exp() * (2.0 * PI * 28_000.0 * t).sin();
                    }
                }
            }
            let t0 = Instant::now();
            let clicks = run_spice_click_detector(
                &sig,
                sr,
                &SpiceClickConfig {
                    low_freq_hz: 10_000.0,
                    high_freq_hz: 45_000.0,
                    tkeo_mad_multiplier: 6.0,
                    ..SpiceClickConfig::default()
                },
            )
            .unwrap_or_default();
            let mut cls =
                classify_clicks_pamguard(&sig, sr, &clicks, PamGuardClickPreset::Delphinid);
            let trains = identify_click_trains(&mut cls, 100.0, 0.25, 3);
            let clusters = chinese_whispers_cluster_clicks(&mut cls, 0.75, 10);
            results.push(serde_json::json!({ "detector": "SPICE + Click Classifier + CTI + CW", "passed": clicks.len() >= 6 && trains >= 1 && clusters >= 1, "detail": format!("{} clicks, {} train(s), {} cluster(s)", clicks.len(), trains, clusters), "ms": t0.elapsed().as_secs_f64()*1000.0 }));
        }

        // 3. Stereo TDOA 60.0 deg & 2D Localization
        {
            let sr = 48_000.0;
            let n = 4096usize;
            let delay = 24usize; // +x 60 deg -> ch1 leads ch0 by 0.5 ms -> cos(theta) = 0.5
            let mut ch0 = vec![0.0_f64; n];
            let mut ch1 = vec![0.0_f64; n];
            for i in 400..1200 {
                let t = (i - 400) as f64 / sr;
                let s = (2.0 * PI * (2000.0 + 3000.0 * t) * t).sin();
                ch0[i + delay] = s;
                ch1[i] = s;
            }
            let t0 = Instant::now();
            let brg = estimate_tdoa_bearing(&ch0, &ch1, sr, 1.5, 1500.0);
            let err_deg = brg
                .as_ref()
                .map(|b| (b.bearing_deg - 60.0).abs())
                .unwrap_or(99.0);
            results.push(serde_json::json!({ "detector": "Stereo TDOA & 2D Beamformer", "passed": err_deg < 0.5, "detail": format!("Bearing {:.2} deg (err {:.3} deg)", brg.map(|b| b.bearing_deg).unwrap_or(0.0), err_deg), "ms": t0.elapsed().as_secs_f64()*1000.0 }));
        }

        // 4. Sperm Whale Cepstral IPI (exact 5.0 ms -> 12.03 m)
        {
            let sr: f64 = 96_000.0;
            let delay = (0.005 * sr).round() as usize;
            let mut clicks = Vec::new();
            for _ in 0..6 {
                let mut w = vec![0.0_f64; 2048];
                for (pi, &amp) in [1.0, 0.65, 0.35].iter().enumerate() {
                    let s0 = 150 + pi * delay;
                    for d in 0..48 {
                        let t = d as f64 / sr;
                        w[s0 + d] += amp * (-t / 0.00018).exp() * (2.0 * PI * 8500.0 * t).sin();
                    }
                }
                clicks.push(w);
            }
            let t0 = Instant::now();
            let ipi = estimate_sperm_whale_ipi(&clicks, sr);
            let err_ms = ipi.as_ref().map(|r| (r.ipi_ms - 5.0).abs()).unwrap_or(99.0);
            results.push(serde_json::json!({ "detector": "Sperm Whale Cepstral IPI", "passed": err_ms < 0.1, "detail": format!("IPI={:.3} ms, L={:.2} m", ipi.as_ref().map(|r| r.ipi_ms).unwrap_or(0.0), ipi.as_ref().map(|r| r.body_length_m).unwrap_or(0.0)), "ms": t0.elapsed().as_secs_f64()*1000.0 }));
        }

        let passed = results
            .iter()
            .filter(|r| r["passed"].as_bool() == Some(true))
            .count();
        to_safe_json(&serde_json::json!({
            "passed": passed,
            "total": results.len(),
            "elapsed_ms": t_all.elapsed().as_secs_f64() * 1000.0,
            "checks": results
        }))
    }

    /// Inspect any detection or selection in the 4-Quadrant Glass-Box Detection Microscope
    /// (Waveform + Hilbert Envelope + D95/Precursor + Calibrated PSD + Analytic-Signal SPWVD + Scorecard).
    #[allow(clippy::too_many_arguments)]
    pub fn inspect_detection_microscope(
        &mut self,
        channel: usize,
        start_sec: f64,
        end_sec: f64,
        low_hz: f64,
        high_hz: f64,
        label: String,
        detector: String,
        snr_db: f64,
    ) -> Result<String, String> {
        let (sr, dur, num_channels, repr) = {
            let p = self.require_pager()?;
            (
                p.source.meta.sample_rate as f64,
                p.source.meta.duration_sec,
                p.source.meta.num_channels,
                p.source.meta.sample_repr,
            )
        };
        let ch = channel.min(num_channels.saturating_sub(1) as usize);
        let s0 = start_sec.clamp(0.0, dur.max(0.0));
        let s1 = end_sec.max(s0 + 0.002).min(dur.max(0.002));
        let pad = ((s1 - s0) * 0.15).clamp(0.001, 0.25);
        let read_start = (s0 - pad).max(0.0);
        let read_end = (s1 + pad).min(dur);
        let start_frame = (read_start * sr).floor() as u64;
        let max_frames = 32_768usize;
        let n_frames = (((read_end - read_start) * sr).ceil() as usize).clamp(32, max_frames);
        let samples = {
            let p = self.require_pager()?;
            p.read_cached_window(ch, start_frame, n_frames)
                .map_err(|e| format!("Microscope audio read failed: {e}"))?
        };

        let bundle = compute_detection_microscope(
            &samples,
            sr,
            s0,
            s1,
            low_hz,
            high_hz,
            &self.calibration,
            repr,
            &label,
            &detector,
            snr_db,
        );
        to_safe_json(&bundle)
    }

    /// Generate any of the 6 pure-Rust Golden Synthetic Physics Proof Scenes, load it as an active
    /// lossless WAV recording in the workspace pager, and return `{ summary, scene, ground_truth }`.
    pub fn load_synthetic_proof_scene(
        &mut self,
        scene_id: String,
        snr_db: f64,
    ) -> Result<String, String> {
        let proof = generate_synthetic_scene_by_id(&scene_id, snr_db);
        let n_ch = proof.samples_channels.len().clamp(1, 8) as u16;
        let n_frames = proof
            .samples_channels
            .iter()
            .map(|c| c.len())
            .min()
            .unwrap_or(0);
        if n_frames == 0 {
            return Err("Synthetic scene generated 0 samples".into());
        }
        let sr_u32 = proof.sample_rate.round().max(100.0) as u32;
        let peak = proof
            .samples_channels
            .iter()
            .flat_map(|c| c.iter())
            .map(|v| v.abs())
            .fold(1.0_f64, f64::max);
        let norm_scale = if peak > 0.98 { 0.95 / peak } else { 1.0 };

        let block_align = n_ch * 2;
        let byte_rate = sr_u32 * u32::from(block_align);
        let data_bytes = (n_frames * block_align as usize) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&n_ch.to_le_bytes());
        wav.extend_from_slice(&sr_u32.to_le_bytes());
        wav.extend_from_slice(&byte_rate.to_le_bytes());
        wav.extend_from_slice(&block_align.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        #[allow(clippy::needless_range_loop)]
        for i in 0..n_frames {
            for chan in proof.samples_channels.iter().take(n_ch as usize) {
                let s = (chan[i] * norm_scale).clamp(-1.0, 1.0);
                let q = (s * 32767.0).round() as i16;
                wav.extend_from_slice(&q.to_le_bytes());
            }
        }

        let name = format!(
            "synthetic_{}_{:.0}dB.wav",
            proof.metadata.id, proof.metadata.snr_db
        );
        let summary_json = self.open_audio_bytes(name, wav)?;
        let summary: serde_json::Value = serde_json::from_str(&summary_json)
            .map_err(|e| format!("Audio summary decode failed: {e}"))?;

        to_safe_json(&serde_json::json!({
            "summary": summary,
            "scene": proof.metadata,
            "ground_truth": proof.ground_truth,
        }))
    }

    /// PAMGuard Offline Click Re-Classifier: re-run Adaptive MHT Click Train Detection or
    /// Matched Template (Match/Reject pairs) on cached clicks without re-reading raw audio.
    pub fn reclassify_clicks_offline(
        &mut self,
        mode: String,
        params_json: Option<String>,
    ) -> Result<String, String> {
        if self.last_classified_clicks.is_empty() {
            return Err("No cached clicks available; run a click detector first".into());
        }
        let m = mode.trim().to_ascii_lowercase();
        if m == "matched_template" || m == "template" {
            let freqs = if self.last_click_freqs_khz.is_empty() {
                let n = self.last_classified_clicks[0].spectrum_db.len().max(2);
                let nyq_khz = self
                    .pager
                    .as_ref()
                    .map(|p| p.source.meta.sample_rate as f64 * 0.5 / 1000.0)
                    .unwrap_or(48.0);
                (0..n)
                    .map(|k| k as f64 * nyq_khz / (n - 1).max(1) as f64)
                    .collect()
            } else {
                self.last_click_freqs_khz.clone()
            };
            let templates = builtin_matched_template_pairs();
            let results = classify_clicks_matched_template(
                &mut self.last_classified_clicks,
                &freqs,
                &templates,
            );
            let accepted = results.iter().filter(|r| r.accepted).count();
            return to_safe_json(&serde_json::json!({
                "mode": "matched_template",
                "accepted_count": accepted,
                "total_clicks": self.last_classified_clicks.len(),
                "results": results,
                "classified_clicks": self.last_classified_clicks,
                "summary": format!(
                    "Offline Matched Template classified {}/{} clicks across {} Match/Reject pairs",
                    accepted,
                    self.last_classified_clicks.len(),
                    templates.len()
                )
            }));
        }

        let cfg: MhtClickTrainConfig = params_json
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or_default();
        let mht = run_mht_click_train_detector(&mut self.last_classified_clicks, &cfg);
        to_safe_json(&serde_json::json!({
            "mode": "mht_click_train",
            "mht": mht,
            "classified_clicks": self.last_classified_clicks,
            "summary": mht.summary,
        }))
    }
}

/// Deterministic built-in marine odontocete reference Random Forest for live ROCCA whistle classification.
fn build_default_rocca_reference_rf() -> RoccaRandomForest {
    let classes = vec![
        "Sousa_plumbea".to_string(),
        "Tursiops_aduncus".to_string(),
        "Stenella_longirostris".to_string(),
        "Delphinus_delphis".to_string(),
    ];
    // Canonical literature frequency/duration/slope centroids (Oswald et al. 2007; Arabian Sea packs)
    let centroids: [(f64, f64, f64, f64); 4] = [
        (5500.0, 2800.0, 0.45, 400.0), // Sousa plumbea (lower mean, narrow range)
        (9500.0, 6200.0, 0.65, 1800.0), // Tursiops aduncus (mid-high, sweeping)
        (13500.0, 7500.0, 0.55, 2800.0), // Stenella longirostris (high freq)
        (11000.0, 8800.0, 0.75, 3500.0), // Delphinus delphis (wide range, high inflections)
    ];
    let mut feats = Vec::with_capacity(48);
    let mut ys = Vec::with_capacity(48);
    for (ci, &(f_mean, f_rng, dur, slope)) in centroids.iter().enumerate() {
        for k in 0..12usize {
            let jitter = ((k as f64) - 5.5) * 0.04;
            let mut v = [0.0_f64; 50];
            v[0] = (f_mean - f_rng * 0.3) * (1.0 + jitter);
            v[1] = (f_mean + f_rng * 0.3) * (1.0 + jitter);
            v[2] = (f_mean - f_rng * 0.5).max(500.0) * (1.0 + jitter);
            v[3] = (f_mean + f_rng * 0.5) * (1.0 + jitter);
            v[4] = f_mean * (1.0 + jitter);
            v[5] = f_mean * (1.0 + jitter * 0.8);
            v[11] = f_rng * (1.0 + jitter);
            v[18] = dur * (1.0 + jitter);
            v[20] = slope * (1.0 + jitter);
            feats.push(RoccaFeatures { values: v });
            ys.push(ci);
        }
    }
    train_rocca_rf(
        &feats,
        &ys,
        classes,
        &RoccaRfConfig {
            num_trees: 16,
            max_depth: 5,
            seed: 2027,
            ..RoccaRfConfig::default()
        },
    )
}

fn csv_escape(s: &str) -> String {
    let s_owned;
    let s = if s.starts_with(['=', '+', '-', '@', '\t', '\r']) {
        s_owned = format!("'{s}");
        &s_owned
    } else {
        s
    };
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn xml_esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_wav_bytes(sr: u32, dur_sec: f64, freq_hz: f64) -> Vec<u8> {
        let n = (sr as f64 * dur_sec).round() as usize;
        let data_bytes = (n * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&(sr * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..n {
            let v = (2.0 * std::f64::consts::PI * freq_hz * i as f64 / sr as f64).sin();
            let q = (v * 20_000.0).round() as i16;
            out.extend_from_slice(&q.to_le_bytes());
        }
        out
    }

    #[test]
    fn wasm_engine_roundtrips_audio_tile_and_self_test() {
        let mut eng = SonicletEngine::new("test");
        let wav = synth_wav_bytes(16_000, 1.0, 1000.0);
        let info_json = eng.open_audio_bytes("tone.wav".into(), wav).unwrap();
        let info: AudioSessionInfo = serde_json::from_str(&info_json).unwrap();
        assert_eq!(info.sample_rate, 16_000);
        assert_eq!(info.num_channels, 1);
        assert!(!info.waveform_min.is_empty());

        let tile = eng
            .compute_spectrogram_tile(
                0,
                0.0,
                1.0,
                512,
                None,
                50.0,
                "triton_hanning".into(),
                "none".into(),
                0.0,
                0.0,
                false,
                false,
                1.5,
                false,
                None,
            )
            .unwrap();
        assert!(tile.len() > 48);
        let cols = u32::from_le_bytes(tile[0..4].try_into().unwrap()) as usize;
        let rows = u32::from_le_bytes(tile[4..8].try_into().unwrap()) as usize;
        assert_eq!(tile.len(), 48 + cols * rows * 4);

        let cert_json = eng.run_live_self_test().unwrap();
        let cert: SelfTestCertificate = serde_json::from_str(&cert_json).unwrap();
        assert!(cert.all_passed);
        assert_eq!(cert.total_count, 20);

        let pdf = eng.export_certificate_pdf_bytes();
        assert!(pdf.starts_with(b"%PDF-1.4"));
    }

    fn synth_burst_wav_bytes(
        sr: u32,
        dur_sec: f64,
        burst_times_sec: &[f64],
        freq_hz: f64,
    ) -> Vec<u8> {
        let n = (sr as f64 * dur_sec).round() as usize;
        let data_bytes = (n * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&(sr * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        let mut rng: u64 = 12345;
        for i in 0..n {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 33) as f64 / (u32::MAX as f64) - 0.5) * 0.01;
            let t = i as f64 / sr as f64;
            let in_burst = burst_times_sec.iter().any(|&bt| t >= bt && t <= bt + 0.5);
            let sig = if in_burst {
                0.5 * (2.0 * std::f64::consts::PI * freq_hz * t).sin()
            } else {
                0.0
            };
            let q = ((noise + sig).clamp(-1.0, 1.0) * 30_000.0).round() as i16;
            out.extend_from_slice(&q.to_le_bytes());
        }
        out
    }

    #[test]
    fn detector_job_stepper_matches_chunked_and_emits_monotonic_progress() {
        // 120 kHz * 18 s = 2.16M frames -> forces >= 2 chunks (> MAX_SINGLE_CHUNK_FRAMES = 1.5M)
        let sr = 120_000u32;
        let wav = synth_burst_wav_bytes(sr, 18.0, &[2.0, 15.0], 2000.0);
        let mut eng = SonicletEngine::new("test");
        eng.open_audio_bytes("multi_chunk.wav".into(), wav).unwrap();

        let mut progress_events: Vec<ProgressEventPayload> = Vec::new();
        let chunked_json = eng
            .run_detector_chunked_with_progress(
                "bled".into(),
                0,
                0.0,
                18.0,
                1000.0,
                4000.0,
                8.0,
                false,
                false,
                true,
                None,
                |ev| progress_events.push(ev),
            )
            .unwrap();
        let chunked_resp: DetectorRunResponse = serde_json::from_str(&chunked_json).unwrap();
        assert!(
            chunked_resp.chunks_run >= 2,
            "Expected >= 2 chunks, got {}",
            chunked_resp.chunks_run
        );
        assert!(!chunked_resp.cancelled);
        assert!(!chunked_resp.detections.is_empty());
        assert!((chunked_resp.scanned_start_sec - 0.0).abs() < 1e-3);
        assert!((chunked_resp.scanned_end_sec - 18.0).abs() < 0.1);

        // Verify monotonic 0% -> 100% progress from callback
        assert!(progress_events.len() >= 3);
        assert_eq!(progress_events.first().unwrap().pct, 0.0);
        assert!(progress_events.last().unwrap().done);
        assert_eq!(progress_events.last().unwrap().pct, 100.0);
        for w in progress_events.windows(2) {
            assert!(
                w[1].pct >= w[0].pct,
                "Progress pct must be monotonic: {} -> {}",
                w[0].pct,
                w[1].pct
            );
        }

        // Now run via stateful WASM stepper: start -> step* -> finish
        let init_json = eng
            .start_detector_job(
                "bled".into(),
                0,
                0.0,
                18.0,
                1000.0,
                4000.0,
                8.0,
                false,
                false,
                true,
                None,
            )
            .unwrap();
        let init_ev: ProgressEventPayload = serde_json::from_str(&init_json).unwrap();
        assert_eq!(init_ev.pct, 0.0);
        assert!(!init_ev.done);

        let mut stepper_events = vec![init_ev];
        loop {
            let ev_json = eng.step_detector_chunk().unwrap();
            let ev: ProgressEventPayload = serde_json::from_str(&ev_json).unwrap();
            let done = ev.done;
            stepper_events.push(ev);
            if done {
                break;
            }
        }
        for w in stepper_events.windows(2) {
            assert!(w[1].pct >= w[0].pct);
        }
        assert_eq!(stepper_events.last().unwrap().pct, 100.0);

        let fin_json = eng.finish_detector_job().unwrap();
        let fin_resp: DetectorRunResponse = serde_json::from_str(&fin_json).unwrap();
        assert_eq!(fin_resp.chunks_run, chunked_resp.chunks_run);
        assert_eq!(fin_resp.detections.len(), chunked_resp.detections.len());
        for (a, b) in fin_resp
            .detections
            .iter()
            .zip(chunked_resp.detections.iter())
        {
            assert!((a.start_sec - b.start_sec).abs() < 1e-6);
            assert!((a.end_sec - b.end_sec).abs() < 1e-6);
            assert_eq!(a.label, b.label);
        }
    }

    #[test]
    fn detector_job_mid_cancel_preserves_partial_detections() {
        // 120 kHz * 18 s -> 2 chunks; burst in chunk 1 at 2.0 s and chunk 2 at 15.0 s
        let sr = 120_000u32;
        let wav = synth_burst_wav_bytes(sr, 18.0, &[2.0, 15.0], 2000.0);
        let mut eng = SonicletEngine::new("test");
        eng.open_audio_bytes("cancel_test.wav".into(), wav).unwrap();

        let _ = eng
            .start_detector_job(
                "bled".into(),
                0,
                0.0,
                18.0,
                1000.0,
                4000.0,
                8.0,
                false,
                false,
                true,
                None,
            )
            .unwrap();
        // Step 1 chunk (covers 0..12.5 s -> detects the 2.0 s burst)
        let ev1: ProgressEventPayload =
            serde_json::from_str(&eng.step_detector_chunk().unwrap()).unwrap();
        assert!(!ev1.done);
        assert!(ev1.detections_so_far >= 1);

        // Cancel mid-job
        let cancel_ev: ProgressEventPayload =
            serde_json::from_str(&eng.cancel_detector_job().unwrap()).unwrap();
        assert!(cancel_ev.cancelled);
        assert!(cancel_ev.done);

        // Finish and verify partial detections are preserved
        let fin: DetectorRunResponse =
            serde_json::from_str(&eng.finish_detector_job().unwrap()).unwrap();
        assert!(fin.cancelled);
        assert_eq!(fin.chunks_run, 1);
        assert!(
            !fin.detections.is_empty(),
            "Partial detections from chunk 1 must be preserved"
        );
        assert!(fin.scanned_end_sec < 18.0);
    }

    #[test]
    fn zero_detections_populates_diagnostic_note() {
        let mut eng = SonicletEngine::new("test");
        // 16 kHz mono file (Nyquist = 8 kHz)
        let wav = synth_wav_bytes(16_000, 1.0, 1000.0);
        eng.open_audio_bytes("mono_16k.wav".into(), wav).unwrap();

        // 1. Nyquist violation on NBHF
        let nbhf_json = eng
            .run_detector_chunked(
                "nbhf".into(),
                0,
                0.0,
                1.0,
                110_000.0,
                150_000.0,
                6.0,
                false,
                false,
                true,
                None,
            )
            .unwrap();
        let nbhf: DetectorRunResponse = serde_json::from_str(&nbhf_json).unwrap();
        assert!(nbhf.detections.is_empty());
        let note = nbhf
            .diagnostic_note
            .expect("diagnostic_note must be populated");
        assert!(
            note.contains("Nyquist"),
            "Expected Nyquist explanation, got: {note}"
        );

        // 2. Mono file on Stereo TDOA Bearing
        let brg_json = eng
            .run_detector_chunked(
                "bearing".into(),
                0,
                0.0,
                1.0,
                500.0,
                4000.0,
                6.0,
                false,
                false,
                true,
                None,
            )
            .unwrap();
        let brg: DetectorRunResponse = serde_json::from_str(&brg_json).unwrap();
        assert!(brg.detections.is_empty());
        let note_brg = brg
            .diagnostic_note
            .expect("diagnostic_note must be populated");
        assert!(note_brg.contains("2 audio channels") || note_brg.contains("mono"));

        // 3. Impossible SNR threshold on BLED
        let bled_json = eng
            .run_detector_chunked(
                "bled".into(),
                0,
                0.0,
                1.0,
                500.0,
                4000.0,
                99.0,
                false,
                false,
                true,
                None,
            )
            .unwrap();
        let bled: DetectorRunResponse = serde_json::from_str(&bled_json).unwrap();
        assert!(bled.detections.is_empty());
        let note_bled = bled
            .diagnostic_note
            .expect("diagnostic_note must be populated");
        assert!(note_bled.contains("0 events exceeded threshold"));
    }

    #[test]
    fn full_ltsa_streaming_emits_progress_and_valid_tile() {
        let mut eng = SonicletEngine::new("test");
        let wav = synth_wav_bytes(16_000, 3.0, 1000.0);
        eng.open_audio_bytes("ltsa_test.wav".into(), wav).unwrap();
        let mut evs = Vec::new();
        let tile = eng
            .compute_full_ltsa_streaming_with_progress(0, 512, Some(0.25), |ev| evs.push(ev))
            .unwrap();
        assert!(tile.len() > 48);
        let cols = u32::from_le_bytes(tile[0..4].try_into().unwrap()) as usize;
        let rows = u32::from_le_bytes(tile[4..8].try_into().unwrap()) as usize;
        assert!(cols > 0 && cols <= 1024);
        assert_eq!(rows, 257);
        assert_eq!(tile.len(), 48 + cols * rows * 4);
        assert!(!evs.is_empty());
        assert_eq!(evs.first().unwrap().op, "ltsa");
        assert!(evs.last().unwrap().done);
    }

    #[test]
    fn negative_control_quiet_noise_and_idle_cancel_regression() {
        // Idle cancel must return clean cancelled payload with op == "detector" (never Err)
        let mut eng = SonicletEngine::new("test");
        let idle_ev: ProgressEventPayload =
            serde_json::from_str(&eng.cancel_detector_job().unwrap()).unwrap();
        assert_eq!(idle_ev.op, "detector");
        assert!(idle_ev.cancelled);
        assert!(idle_ev.done);

        // 2 s of -70 dBFS stationary white noise at 96 kHz (RMS ~ 3.16e-4 FS -> ~10 counts in 16-bit)
        let sr = 96_000u32;
        let n = (sr * 2) as usize;
        let data_bytes = (n * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..n {
            // Simple Box-Muller-like sum of 4 uniforms -> approx Gaussian with std ~ 0.000316 (-70 dBFS)
            let mut s = 0.0_f64;
            for _ in 0..4 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                s += (rng >> 33) as f64 / (u32::MAX as f64) - 0.5;
            }
            let sample = (s * 0.000316 * 32768.0).round().clamp(-60.0, 60.0) as i16;
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        eng.open_audio_bytes("neg_ctrl_minus70dbfs.wav".into(), wav)
            .unwrap();

        for method in [
            "click_classifier",
            "cti",
            "chinese_whispers",
            "click_template",
            "sperm_ipi",
            "whistle",
            "rocca",
            "fin_whale",
        ] {
            let mut ops = Vec::new();
            let json = eng
                .run_detector_chunked_with_progress(
                    method.into(),
                    0,
                    0.0,
                    2.0,
                    500.0,
                    40_000.0,
                    6.0,
                    false,
                    false,
                    true,
                    None,
                    |ev| ops.push(ev.op),
                )
                .unwrap();
            assert!(ops.iter().all(|o| o == "detector"));
            let resp: DetectorRunResponse = serde_json::from_str(&json).unwrap();
            assert!(
                resp.detections.is_empty(),
                "Detector '{method}' produced {} false positives on -70 dBFS noise",
                resp.detections.len()
            );
            let note = resp
                .diagnostic_note
                .expect("diagnostic_note must be populated on -70 dBFS noise");
            assert!(
                note.contains("-62.0 dBFS"),
                "Expected floor explanation for '{method}', got: {note}"
            );
        }
    }

    #[test]
    fn clear_caches_returns_finite_json_and_resets_telemetry_cache_usage() {
        let mut eng = SonicletEngine::new("test");
        let wav = synth_wav_bytes(16_000, 1.0, 1000.0);
        eng.open_audio_bytes("cache_clear_test.wav".into(), wav)
            .unwrap();

        let _ = eng
            .compute_spectrogram_tile(
                0,
                0.0,
                1.0,
                512,
                None,
                50.0,
                "triton_hanning".into(),
                "none".into(),
                0.0,
                0.0,
                false,
                false,
                1.5,
                false,
                None,
            )
            .unwrap();

        let before: TelemetrySnapshot =
            serde_json::from_str(&eng.get_telemetry().unwrap()).unwrap();
        assert!(
            before.cache_used_mb > 0.0,
            "expected non-zero cache usage before clear_caches"
        );
        assert!(
            (before.cache_used_mb - (before.audio_cache_mb + before.spec_cache_mb)).abs() < 1e-12
        );

        let cleared_json = eng.clear_caches().unwrap();
        let cleared: serde_json::Value = serde_json::from_str(&cleared_json).unwrap();
        let freed_audio_mb = cleared["freed_audio_mb"].as_f64().unwrap();
        let freed_spec_mb = cleared["freed_spec_mb"].as_f64().unwrap();
        let total_freed_mb = cleared["total_freed_mb"].as_f64().unwrap();
        assert!(freed_audio_mb.is_finite() && freed_audio_mb >= 0.0);
        assert!(freed_spec_mb.is_finite() && freed_spec_mb >= 0.0);
        assert!(total_freed_mb.is_finite() && total_freed_mb > 0.0);
        assert!((total_freed_mb - (freed_audio_mb + freed_spec_mb)).abs() < 1e-12);

        let after: TelemetrySnapshot = serde_json::from_str(&eng.get_telemetry().unwrap()).unwrap();
        assert_eq!(after.cache_used_mb, 0.0);
        assert_eq!(after.audio_cache_mb, 0.0);
        assert_eq!(after.spec_cache_mb, 0.0);
    }

    #[test]
    fn progressive_stratified_downsampling_preserves_full_file_coverage_and_histogram() {
        let mut job = DetectorJobState {
            method: "spice".into(),
            channel: 0,
            low_hz: 1000.0,
            high_hz: 40_000.0,
            snr_db: 6.0,
            shrimp_veto: false,
            denoise_enabled: false,
            params_json: None,
            scan_start: 0.0,
            scan_end: 1800.0,
            total_span: 1800.0,
            max_chunk_sec: 15.0,
            step_sec: 14.5,
            cursor: 0.0,
            last_scanned_end: 1800.0,
            chunks_run: 120,
            total_chunks_est: 120,
            done: true,
            cancelled: false,
            started_at: Instant::now(),
            merged_dets: Vec::new(),
            merged_clicks: Vec::new(),
            click_waveforms: Vec::new(),
            click_spectra_db: Vec::new(),
            click_freqs_khz: Vec::new(),
            merged_tpws: None,
            total_vetoed: 0,
            last_sperm: None,
            last_fish: None,
            last_reef: None,
            merged_bearings: Vec::new(),
            last_loc: None,
            last_single_summary: None,
            max_signal_peak_db: -10.0,
            max_signal_rms_db: -25.0,
            sample_rate: 96_000.0,
            num_channels: 1,
            density_histogram: vec![0u32; DENSITY_HISTOGRAM_BINS],
            total_detections_found: 0,
            keep_stride: 1,
            seen_for_stride: 0,
            downsampled_for_display: false,
            file_duration_sec: 1800.0,
            merged_telemetry: None,
        };

        let total_events = 45_000usize;
        for i in 0..total_events {
            let t = (i as f64 / total_events as f64) * 1800.0;
            job.push_deduped_detection(DetectionEvent {
                start_sec: t,
                end_sec: t + 0.002,
                low_freq_hz: 10_000.0,
                high_freq_hz: 40_000.0,
                peak_freq_hz: Some(25_000.0),
                snr_db: 12.0,
                confidence: 0.9,
                label: "Click".into(),
                detector: "SPICE".into(),
                notes: String::new(),
            });
        }

        assert!(job.downsampled_for_display);
        assert_eq!(job.total_detections_found, total_events);
        assert_eq!(job.density_histogram.len(), 500);
        let hist_sum: u64 = job.density_histogram.iter().map(|&c| c as u64).sum();
        assert_eq!(hist_sum, total_events as u64);
        assert!(
            job.merged_dets.len() >= MAX_DISPLAY_DETECTIONS / 2
                && job.merged_dets.len() < MAX_DISPLAY_DETECTIONS,
            "Expected display count in [10000..20000), got {}",
            job.merged_dets.len()
        );

        let early = job
            .merged_dets
            .iter()
            .filter(|d| d.start_sec < 600.0)
            .count();
        let mid = job
            .merged_dets
            .iter()
            .filter(|d| (600.0..1200.0).contains(&d.start_sec))
            .count();
        let late = job
            .merged_dets
            .iter()
            .filter(|d| d.start_sec >= 1200.0)
            .count();
        assert!(
            early > 3000 && mid > 3000 && late > 3000,
            "Uniform coverage failed: early={early}, mid={mid}, late={late}"
        );
    }

    #[test]
    fn spectrogram_tile_96khz_30s_no_truncation_and_lru_cache_hit() {
        let mut eng = SonicletEngine::new("test");
        // 30 s @ 96 kHz = 2,880,000 frames (> MAX_SINGLE_CHUNK_FRAMES = 1.5M)
        let wav = synth_wav_bytes(96_000, 30.0, 5000.0);
        eng.open_audio_bytes("ocean_30s_96k.wav".into(), wav)
            .unwrap();

        let t_cold = Instant::now();
        let tile1 = eng
            .compute_spectrogram_tile(
                0,
                0.0,
                30.0,
                1024,
                None,
                50.0,
                "triton_hanning".into(),
                "none".into(),
                0.0,
                0.0,
                false,
                false,
                1.5,
                false,
                Some(false),
            )
            .unwrap();
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
        assert!(tile1.len() > 48);
        let cols = u32::from_le_bytes(tile1[0..4].try_into().unwrap()) as usize;
        let rows = u32::from_le_bytes(tile1[4..8].try_into().unwrap()) as usize;
        let t_start = f64::from_le_bytes(tile1[8..16].try_into().unwrap());
        let t_end = f64::from_le_bytes(tile1[16..24].try_into().unwrap());
        assert_eq!(cols, 1200);
        assert_eq!(rows, 513);
        assert!((t_start - 0.0).abs() < 1e-6);
        assert!(
            (t_end - 30.0).abs() < 0.05,
            "Expected tEnd ~ 30.0 s (NOT 15.625 s!), got {t_end}"
        );

        // Second identical call must hit LRU cache and return byte-identical tile much faster than cold compute
        let t_hit = Instant::now();
        let tile2 = eng
            .compute_spectrogram_tile(
                0,
                0.0,
                30.0,
                1024,
                None,
                50.0,
                "triton_hanning".into(),
                "none".into(),
                0.0,
                0.0,
                false,
                false,
                1.5,
                false,
                Some(false),
            )
            .unwrap();
        let hit_ms = t_hit.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(tile1, tile2);
        assert!(
            hit_ms < 50.0 && (hit_ms < cold_ms * 0.5 || hit_ms < 20.0),
            "Expected LRU hit (<50 ms and faster than cold={cold_ms:.2} ms), got {hit_ms:.3} ms"
        );
    }

    fn encode_pcm16_wav(sr: u32, samples: &[f64]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            wav.extend_from_slice(&q.to_le_bytes());
        }
        wav
    }

    #[test]
    fn nonlinear_nlp_pcm16_raw_adc_counts_detects_subharmonics_and_zero_fp_on_quiet_noise() {
        let sr = 16_000u32;
        let n = 16_000usize;
        let f0 = 800.0_f64;

        // 1. 16-bit PCM WAV (RawAdcCounts) with subharmonic vocalization -> MUST detect NLP_Subharmonics
        let sub_sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                if (0.2..0.8).contains(&t) {
                    0.45 * (std::f64::consts::TAU * f0 * t).sin()
                        + 0.25 * (std::f64::consts::TAU * 2.0 * f0 * t).sin()
                        + 0.35 * (std::f64::consts::TAU * 0.5 * f0 * t).sin()
                } else {
                    0.0
                }
            })
            .collect();
        let mut eng = SonicletEngine::new("test");
        eng.open_audio_bytes(
            "subharmonics_pcm16.wav".into(),
            encode_pcm16_wav(sr, &sub_sig),
        )
        .unwrap();
        let out_json = eng
            .run_detector(
                "nonlinear_nlp".into(),
                0,
                0.0,
                1.0,
                150.0,
                6000.0,
                8.0,
                false,
                false,
            )
            .unwrap();
        let resp: DetectorRunResponse = serde_json::from_str(&out_json).unwrap();
        assert!(
            resp.detections
                .iter()
                .any(|d| d.label == "NLP_Subharmonics"),
            "Expected NLP_Subharmonics on 16-bit PCM WAV, got {:?}",
            resp.detections
        );

        // 2. 16-bit PCM WAV (RawAdcCounts) with -70 dBFS Gaussian noise -> MUST produce 0 FP
        let amp = 10.0_f64.powf(-70.0 / 20.0);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u01 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1e-12, 1.0 - 1e-12)
        };
        let noise: Vec<f64> = (0..n)
            .map(|_| {
                let u1 = next_u01();
                let u2 = next_u01();
                amp * (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
            })
            .collect();
        eng.open_audio_bytes(
            "quiet_70dbfs_pcm16.wav".into(),
            encode_pcm16_wav(sr, &noise),
        )
        .unwrap();
        let quiet_json = eng
            .run_detector(
                "nonlinear_nlp".into(),
                0,
                0.0,
                1.0,
                150.0,
                6000.0,
                8.0,
                false,
                false,
            )
            .unwrap();
        let quiet_resp: DetectorRunResponse = serde_json::from_str(&quiet_json).unwrap();
        assert!(
            quiet_resp.detections.is_empty(),
            "Expected 0 FP on -70 dBFS 16-bit PCM noise, got {:?}",
            quiet_resp.detections
        );
    }

    #[test]
    fn mono_bearing_and_beamformer_return_zero_with_diagnostic_note() {
        let sr = 48_000u32;
        let sig: Vec<f64> = (0..sr as usize)
            .map(|i| 0.4 * (std::f64::consts::TAU * 4_000.0 * i as f64 / sr as f64).sin())
            .collect();
        let mut eng = SonicletEngine::new("test");
        eng.open_audio_bytes("mono.wav".into(), encode_pcm16_wav(sr, &sig))
            .unwrap();

        for method in ["bearing", "beamformer"] {
            let json = eng
                .run_detector(
                    method.into(),
                    0,
                    0.0,
                    1.0,
                    500.0,
                    10_000.0,
                    6.0,
                    false,
                    false,
                )
                .unwrap();
            let resp: DetectorRunResponse = serde_json::from_str(&json).unwrap();
            assert!(
                resp.detections.is_empty(),
                "{method} must return 0 detections on mono"
            );
            assert!(
                resp.bearings_deg.is_empty(),
                "{method} must return 0 bearings on mono"
            );
            let note = resp.diagnostic_note.unwrap_or_default();
            assert!(
                note.contains("Requires >= 2 channels for TDOA/Beamformer"),
                "Expected mono diagnostic note for {method}, got: {note}"
            );
        }
    }

    #[test]
    fn pcen_tile_pgdf_import_and_segmentation_scan_work_end_to_end() {
        let sr = 32_000u32;
        let n = (sr as usize) * 2;
        // Whistle chirp from 4 kHz to 9 kHz at t = 0.4..1.4 s
        let chirp: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                if (0.4..=1.4).contains(&t) {
                    let u = t - 0.4;
                    let phase = std::f64::consts::TAU * (4_000.0 * u + 2_500.0 * u * u);
                    0.5 * phase.sin()
                } else {
                    0.002 * ((i as f64 * 12.9898).sin() * 43758.5453).fract()
                }
            })
            .collect();

        let mut eng = SonicletEngine::new("test");
        eng.open_audio_bytes("chirp.wav".into(), encode_pcm16_wav(sr, &chirp))
            .unwrap();

        // 1. PCEN params + PCEN transform tile
        let pcen_cfg_json = eng.set_pcen_params(0.35, 0.95, 2.0, 0.5).unwrap();
        assert!(pcen_cfg_json.contains("0.35"));
        let tile = eng
            .compute_transform_tile("pcen".into(), 0, 0.0, 2.0, 512)
            .unwrap();
        assert!(tile.len() > 48);

        // 2. 2D ONNX segmentation scan on whistle chirp -> detects contour
        let seg_json = eng.run_segmentation_scan(Some(0), 0.0, 2.0, 0.5).unwrap();
        let seg: SegmentationScanResponse = serde_json::from_str(&seg_json).unwrap();
        assert_eq!(seg.mask_rows, 48);
        assert_eq!(seg.mask_cols, 64);
        assert_eq!(seg.mask_probs.len(), 48 * 64);
        assert!(
            !seg.detections.is_empty(),
            "Expected segmented whistle contour"
        );

        // 3. 2D ONNX segmentation scan on silent noise -> 0 detections
        let quiet = vec![0.0_f64; n];
        eng.open_audio_bytes("quiet.wav".into(), encode_pcm16_wav(sr, &quiet))
            .unwrap();
        let seg_q_json = eng.run_segmentation_scan(Some(0), 0.0, 2.0, 0.5).unwrap();
        let seg_q: SegmentationScanResponse = serde_json::from_str(&seg_q_json).unwrap();
        assert!(
            seg_q.detections.is_empty(),
            "Silent audio must yield 0 segmented contours"
        );

        // 4. Direct PAMGuard .pgdf whistle & click import
        let w_bytes = soniclet_io::write_pgdf_whistle_fixture(6);
        let w_json = eng.import_pgdf_bytes(w_bytes, Some(96_000)).unwrap();
        let w_val: serde_json::Value = serde_json::from_str(&w_json).unwrap();
        assert_eq!(w_val["count"].as_u64(), Some(2));

        let c_bytes = soniclet_io::write_pgdf_click_fixture(6);
        let c_json = eng.import_pgdf_bytes(c_bytes, Some(96_000)).unwrap();
        let c_val: serde_json::Value = serde_json::from_str(&c_json).unwrap();
        assert_eq!(c_val["count"].as_u64(), Some(3));
    }

    #[test]
    fn transform_tiles_wavelet_and_ltsa_96khz_30s_no_truncation_and_lru_hit() {
        let mut eng = SonicletEngine::new("test");
        // 30 s @ 96 kHz = 2,880,000 frames (> MAX_SINGLE_CHUNK_FRAMES = 1.5M)
        let wav = synth_wav_bytes(96_000, 30.0, 12_000.0);
        eng.open_audio_bytes("ocean_30s_96k_xfm.wav".into(), wav)
            .unwrap();

        // 1. Wavelet over full 30 s @ 96 kHz: no truncation, full Nyquist, 48 voices, crisp cols, fast LRU hit
        let t_w_cold = Instant::now();
        let wav_tile1 = eng
            .compute_transform_tile("wavelet".into(), 0, 0.0, 30.0, 1024)
            .unwrap();
        let w_cold_ms = t_w_cold.elapsed().as_secs_f64() * 1000.0;
        assert!(wav_tile1.len() > 48);
        let w_cols = u32::from_le_bytes(wav_tile1[0..4].try_into().unwrap()) as usize;
        let w_rows = u32::from_le_bytes(wav_tile1[4..8].try_into().unwrap()) as usize;
        let w_t_start = f64::from_le_bytes(wav_tile1[8..16].try_into().unwrap());
        let w_t_end = f64::from_le_bytes(wav_tile1[16..24].try_into().unwrap());
        let w_f_max = f64::from_le_bytes(wav_tile1[32..40].try_into().unwrap());
        assert!(w_cols >= 128, "Expected wavelet cols >= 128, got {w_cols}");
        assert_eq!(w_rows, 48, "Expected 48 Morlet voices, got {w_rows}");
        assert!((w_t_start - 0.0).abs() < 1e-6);
        assert!(
            (w_t_end - 30.0).abs() < 0.05,
            "Expected wavelet tEnd ~ 30.0 s (NOT 15.625 s!), got {w_t_end}"
        );
        assert!(
            w_f_max > 40_000.0,
            "Expected full 96 kHz Nyquist wavelet coverage (> 40 kHz), got {w_f_max}"
        );

        let t_w_hit = Instant::now();
        let wav_tile2 = eng
            .compute_transform_tile("wavelet".into(), 0, 0.0, 30.0, 1024)
            .unwrap();
        let w_hit_ms = t_w_hit.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(wav_tile1, wav_tile2);
        assert!(
            w_hit_ms < 50.0 && (w_hit_ms < w_cold_ms * 0.5 || w_hit_ms < 20.0),
            "Expected wavelet LRU hit (<50 ms, cold={w_cold_ms:.2} ms), got {w_hit_ms:.3} ms"
        );

        // 2. Zoomed LTSA (5.0..17.0 s @ 96 kHz): crisp horizontal resolution (>= 64 cols) + LRU hit
        let t_l_cold = Instant::now();
        let ltsa_tile1 = eng
            .compute_transform_tile("ltsa".into(), 0, 5.0, 12.0, 1024)
            .unwrap();
        let l_cold_ms = t_l_cold.elapsed().as_secs_f64() * 1000.0;
        assert!(ltsa_tile1.len() > 48);
        let l_cols = u32::from_le_bytes(ltsa_tile1[0..4].try_into().unwrap()) as usize;
        let l_t_start = f64::from_le_bytes(ltsa_tile1[8..16].try_into().unwrap());
        let l_t_end = f64::from_le_bytes(ltsa_tile1[16..24].try_into().unwrap());
        assert!(
            (l_t_start - 5.0).abs() < 0.05,
            "Expected LTSA tStart ~ 5.0, got {l_t_start}"
        );
        assert!(
            (l_t_end - 17.0).abs() < 0.05,
            "Expected LTSA tEnd ~ 17.0, got {l_t_end}"
        );
        assert!(
            l_cols >= 64,
            "Expected zoomed LTSA cols >= 64, got {l_cols}"
        );

        let t_l_hit = Instant::now();
        let ltsa_tile2 = eng
            .compute_transform_tile("ltsa".into(), 0, 5.0, 12.0, 1024)
            .unwrap();
        let l_hit_ms = t_l_hit.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(ltsa_tile1, ltsa_tile2);
        assert!(
            l_hit_ms < 50.0 && (l_hit_ms < l_cold_ms * 0.5 || l_hit_ms < 20.0),
            "Expected LTSA LRU hit (<50 ms, cold={l_cold_ms:.2} ms), got {l_hit_ms:.3} ms"
        );

        // 3. Wide strided transforms (30 s @ 96 kHz > MAX_SINGLE_CHUNK_FRAMES) are sharp and cached
        for (kind, expected_cols) in [
            ("ltsa", 600usize),
            ("mel", 512usize),
            ("pcen", 600usize),
            ("cepstrogram", 512usize),
        ] {
            let t_cold = Instant::now();
            let tile1 = eng
                .compute_transform_tile(kind.into(), 0, 0.0, 30.0, 1024)
                .unwrap();
            let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
            let cols = u32::from_le_bytes(tile1[0..4].try_into().unwrap()) as usize;
            let t_end = f64::from_le_bytes(tile1[16..24].try_into().unwrap());
            assert_eq!(
                cols, expected_cols,
                "Expected {expected_cols} strided cols for {kind}, got {cols}"
            );
            assert!(
                (t_end - 30.0).abs() < 0.05,
                "Expected {kind} tEnd ~ 30.0, got {t_end}"
            );
            let t_hit = Instant::now();
            let tile2 = eng
                .compute_transform_tile(kind.into(), 0, 0.0, 30.0, 1024)
                .unwrap();
            let hit_ms = t_hit.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(tile1, tile2, "LRU mismatch for {kind}");
            assert!(
                hit_ms < 50.0 && (hit_ms < cold_ms * 0.5 || hit_ms < 20.0),
                "Expected {kind} LRU hit (<50 ms, cold={cold_ms:.2} ms), got {hit_ms:.3} ms"
            );
        }
    }

    #[test]
    fn click_classifier_populates_spectra_at_non_power_of_two_rates() {
        for &sr in &[48_000.0_f64, 96_000.0_f64, 192_000.0_f64] {
            let n_samples = (sr * 0.5) as usize;
            let mut pcm = vec![0.0_f64; n_samples];
            // Inject 6 crisp echolocation clicks inside passband (15 kHz for 48k, 35 kHz for 96k/192k)
            let fc = if sr <= 48_000.0 { 15_000.0 } else { 35_000.0 };
            for k in 0..6 {
                let t_c = 0.06 + k as f64 * 0.07;
                let i_c = (t_c * sr).round() as usize;
                let half = (0.00025 * sr).round() as usize;
                for d in -(half as isize)..=(half as isize) {
                    let idx = i_c as isize + d;
                    if idx >= 0 && (idx as usize) < n_samples {
                        let dt = d as f64 / sr;
                        let env = (-0.5 * (dt / 0.00005).powi(2)).exp();
                        pcm[idx as usize] +=
                            0.85 * env * (2.0 * std::f64::consts::PI * fc * dt).cos();
                    }
                }
            }
            let wav = encode_pcm16_wav(sr as u32, &pcm);
            let mut eng = SonicletEngine::new("test");
            eng.open_audio_bytes(format!("clicks_{}.wav", sr as u32), wav)
                .unwrap();
            let lo = if sr <= 48_000.0 { 8_000.0 } else { 15_000.0 };
            let hi = (sr * 0.45).min(80_000.0);
            let resp_json = eng
                .run_detector(
                    "click_classifier".into(),
                    0,
                    0.0,
                    0.5,
                    lo,
                    hi,
                    6.0,
                    false,
                    false,
                )
                .unwrap();
            let resp: DetectorRunResponse = serde_json::from_str(&resp_json).unwrap();
            assert!(
                !resp.click_waveforms.is_empty(),
                "Expected click_waveforms non-empty at sr={sr}"
            );
            assert_eq!(
                resp.click_spectra_db.len(),
                resp.click_waveforms.len(),
                "Expected click_spectra_db populated 1:1 with click_waveforms at sr={sr}"
            );
            assert!(
                !resp.click_freqs_khz.is_empty(),
                "Expected click_freqs_khz non-empty at sr={sr}"
            );
            for spec in &resp.click_spectra_db {
                assert_eq!(spec.len(), resp.click_freqs_khz.len());
                assert!(spec.iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn chunked_detector_stitches_seam_straddling_whale_call_without_splitting() {
        // At 96 kHz, MAX_SINGLE_CHUNK_FRAMES (1_500_000) -> max_chunk_sec = 15.625 s.
        // Place a 2.5 s whale call at t = 14.5 .. 17.0 s straddling the 15.625 s chunk seam!
        let sr = 96_000.0_f64;
        let dur_sec = 20.0_f64;
        let n = (sr * dur_sec) as usize;
        let mut pcm = vec![0.0_f64; n];
        let mut seed: u64 = 0x5EA1_1001;
        for (i, slot) in pcm.iter_mut().enumerate() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = (((seed >> 33) as f64 / u32::MAX as f64) - 0.5) * 0.02;
            let t = i as f64 / sr;
            let call = if (14.5..=17.0).contains(&t) {
                0.55 * (2.0 * std::f64::consts::PI * 1_200.0 * t).sin()
            } else {
                0.0
            };
            *slot = noise + call;
        }
        let wav = encode_pcm16_wav(sr as u32, &pcm);
        let mut eng = SonicletEngine::new("test");
        eng.open_audio_bytes("seam_whale_20s.wav".into(), wav)
            .unwrap();
        let resp_json = eng
            .run_detector_chunked(
                "bled".into(),
                0,
                0.0,
                dur_sec,
                800.0,
                1_600.0,
                8.0,
                false,
                false,
                true,
                None,
            )
            .unwrap();
        let resp: DetectorRunResponse = serde_json::from_str(&resp_json).unwrap();
        assert_eq!(
            resp.detections.len(),
            1,
            "Seam-straddling 2.5 s whale call must stitch into 1 continuous event, got {:?}",
            resp.detections
        );
        let d = &resp.detections[0];
        assert!(
            (d.start_sec - 14.5).abs() < 0.25 && (d.end_sec - 17.0).abs() < 0.25,
            "Expected stitched span ~[14.5, 17.0], got [{:.2}, {:.2}]",
            d.start_sec,
            d.end_sec
        );
    }

    #[test]
    fn glassbox_synthetic_scene_telemetry_microscope_and_wmd_tile_work() {
        let mut eng = SonicletEngine::new("test");
        let loaded_json = eng
            .load_synthetic_proof_scene("dolphin_whistles_harmonics".into(), 12.0)
            .unwrap();
        let loaded: serde_json::Value = serde_json::from_str(&loaded_json).unwrap();
        assert_eq!(loaded["scene"]["id"], "dolphin_whistles_harmonics");
        assert_eq!(loaded["ground_truth"].as_array().unwrap().len(), 2);

        let det_json = eng
            .run_detector(
                "whistle".into(),
                0,
                0.0,
                3.0,
                2_500.0,
                14_000.0,
                7.0,
                false,
                false,
            )
            .unwrap();
        let resp: DetectorRunResponse = serde_json::from_str(&det_json).unwrap();
        let tele = resp.telemetry.expect("telemetry bundle must be populated");
        assert!(!tele.times_sec.is_empty());
        assert_eq!(tele.times_sec.len(), tele.decision_curve.len());
        assert!(!tele.accepted_contours.is_empty());

        let micro_json = eng
            .inspect_detection_microscope(
                0,
                0.45,
                0.55,
                2_500.0,
                14_000.0,
                "Whistle_Contour".into(),
                "PAMGuard_WhistleMoan".into(),
                15.0,
            )
            .unwrap();
        let micro: serde_json::Value = serde_json::from_str(&micro_json).unwrap();
        assert!(micro["spwvd_cols"].as_u64().unwrap() >= 16);
        assert_eq!(micro["spwvd_rows"].as_u64().unwrap(), 128);
        assert!(!micro["scorecard"].as_array().unwrap().is_empty());

        let wmd_tile = eng
            .compute_transform_tile("wmd_denoised".into(), 0, 0.0, 2.0, 512)
            .unwrap();
        assert!(wmd_tile.len() > 40);
    }

    #[test]
    fn stft_tile_has_zero_half_window_shift_and_sperm_ipi_detects_all_7_clicks() {
        // 1. 96 kHz impulse at exact t = 1.0000 s (zoomed normal path & wide strided path)
        let sr = 96_000.0_f64;
        let dur_sec = 2.0_f64;
        let n = (sr * dur_sec) as usize;
        let mut pcm = vec![0.0_f64; n];
        let c0 = (1.0 * sr).round() as usize;
        for d in -20isize..=20 {
            let dt = d as f64 / sr;
            let env = (-0.5 * (dt / 50e-6).powi(2)).exp();
            pcm[(c0 as isize + d) as usize] =
                0.8 * env * (2.0 * std::f64::consts::PI * 30_000.0 * dt).cos();
        }
        let wav = encode_pcm16_wav(sr as u32, &pcm);
        let mut eng = SonicletEngine::new("test");
        eng.open_audio_bytes("impulse_1s_96k.wav".into(), wav)
            .unwrap();

        let decode_peak_t = |bytes: &[u8]| -> (f64, f64, f64, usize) {
            let cols = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
            let rows = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
            let t_start = f64::from_le_bytes(bytes[8..16].try_into().unwrap());
            let t_end = f64::from_le_bytes(bytes[16..24].try_into().unwrap());
            let mut best_c = 0usize;
            let mut best_sum = f64::NEG_INFINITY;
            for c in 0..cols {
                let mut s = 0.0_f64;
                for r in (rows / 4)..(rows * 3 / 4) {
                    let off = 48 + (r * cols + c) * 4;
                    let v = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as f64;
                    s += v;
                }
                if s > best_sum {
                    best_sum = s;
                    best_c = c;
                }
            }
            let peak_t = t_start + ((best_c as f64 + 0.5) / cols as f64) * (t_end - t_start);
            (peak_t, t_start, t_end, cols)
        };

        // Zoomed normal path (0.9..1.1 s, NFFT = 1024, overlap 75% -> hop = 256 -> dt = 2.67 ms)
        let bytes_zoom = eng
            .compute_spectrogram_tile(
                0,
                0.9,
                0.2,
                1024,
                None,
                75.0,
                "hann".into(),
                "none".into(),
                0.0,
                0.0,
                false,
                false,
                1.5,
                true,
                Some(false),
            )
            .unwrap();
        let (peak_t_zoom, tz0, tz1, _) = decode_peak_t(&bytes_zoom);
        assert!(
            tz0 <= 0.9001 && tz1 >= 1.0999,
            "Halo bounds must cover viewport: [{tz0}, {tz1}]"
        );
        assert!(
            (peak_t_zoom - 1.0).abs() <= 0.0020,
            "Zoomed STFT impulse peak must sit at 1.000 s (got {peak_t_zoom:.5} s)"
        );

        // 2. Sperm Whale IPI synthetic scene emits all 7 clicks with exact 4.50 ms IPI
        let mut eng2 = SonicletEngine::new("test");
        eng2.load_synthetic_proof_scene("sperm_whale_ipi_echoes".into(), 12.0)
            .unwrap();
        let det_json = eng2
            .run_detector(
                "sperm_ipi".into(),
                0,
                0.0,
                4.0,
                2_000.0,
                16_000.0,
                8.0,
                false,
                false,
            )
            .unwrap();
        let resp: DetectorRunResponse = serde_json::from_str(&det_json).unwrap();
        assert_eq!(
            resp.detections.len(),
            7,
            "sperm_ipi must detect all 7 sperm whale clicks, got {}",
            resp.detections.len()
        );
        let ipi = resp.sperm_ipi.expect("sperm_ipi summary must be Some");
        assert!(
            (ipi.ipi_ms - 4.5).abs() < 0.15,
            "Expected IPI ~4.50 ms, got {:.3} ms",
            ipi.ipi_ms
        );
    }

    #[test]
    fn milestone3_engine_flowchart_tf_calibration_and_ultrasonic_playback() {
        // 1. Desktop/WASM Engine <-> Flowchart DAG 1-to-1 parity on crossing whistles
        let mut eng = SonicletEngine::new("test");
        eng.load_synthetic_proof_scene("dolphin_whistles_harmonics".into(), 12.0)
            .unwrap();
        let det_json = eng
            .run_detector(
                "whistle".into(),
                0,
                0.0,
                3.0,
                2_500.0,
                14_000.0,
                6.0,
                false,
                false,
            )
            .unwrap();
        let det_resp: DetectorRunResponse = serde_json::from_str(&det_json).unwrap();
        assert_eq!(det_resp.detections.len(), 2);

        let graph_json = serde_json::json!({
            "name": "Milestone3 Parity Graph",
            "nodes": [
                { "id": 1, "title": "Audio Input", "kind": "AudioInput", "pos": [0.0, 0.0], "enabled": true },
                { "id": 2, "title": "STFT", "kind": { "Spectrogram": { "nfft": 1024, "overlap_pct": 50.0 } }, "pos": [200.0, 0.0], "enabled": true },
                { "id": 3, "title": "Whistle & Moan", "kind": { "WhistleMoan": { "low_hz": 2500.0, "high_hz": 14000.0, "snr_db": 6.0 } }, "pos": [400.0, 0.0], "enabled": true },
                { "id": 4, "title": "Sink", "kind": "SelectionSink", "pos": [600.0, 0.0], "enabled": true }
            ],
            "edges": [
                { "from_node": 1, "to_node": 2 },
                { "from_node": 2, "to_node": 3 },
                { "from_node": 3, "to_node": 4 }
            ],
            "next_id": 5
        })
        .to_string();
        let flow_json = eng.run_flowchart(graph_json, 0, 0.0, 3.0).unwrap();
        let flow_val: serde_json::Value = serde_json::from_str(&flow_json).unwrap();
        let flow_dets = flow_val["detections"].as_array().unwrap();
        assert_eq!(
            flow_dets.len(),
            det_resp.detections.len(),
            "Flowchart DAG must match Engine whistle count 1-to-1"
        );
        for (e_det, f_det) in det_resp.detections.iter().zip(flow_dets.iter()) {
            let fs = f_det["start_sec"].as_f64().unwrap();
            let fe = f_det["end_sec"].as_f64().unwrap();
            let fl = f_det["low_freq_hz"].as_f64().unwrap();
            let fh = f_det["high_freq_hz"].as_f64().unwrap();
            assert!(
                (e_det.start_sec - fs).abs() <= 0.02,
                "start mismatch: {} vs {}",
                e_det.start_sec,
                fs
            );
            assert!(
                (e_det.end_sec - fe).abs() <= 0.02,
                "end mismatch: {} vs {}",
                e_det.end_sec,
                fe
            );
            assert!(
                (e_det.low_freq_hz - fl).abs() <= 50.0,
                "low_hz mismatch: {} vs {}",
                e_det.low_freq_hz,
                fl
            );
            assert!(
                (e_det.high_freq_hz - fh).abs() <= 50.0,
                "high_hz mismatch: {} vs {}",
                e_det.high_freq_hz,
                fh
            );
        }

        // 2. End-to-end .tf calibration shift on compute_spectrogram_tile (+72.0 dB at 1000 Hz)
        let sr_t = 16_000.0_f64;
        let tone: Vec<f64> = (0..16_000)
            .map(|i| 0.5 * (2.0 * std::f64::consts::PI * 1_000.0 * i as f64 / sr_t).sin())
            .collect();
        let mut eng_tf = SonicletEngine::new("test");
        eng_tf
            .open_audio_bytes("tone_1k.wav".into(), encode_pcm16_wav(16_000, &tone))
            .unwrap();
        let bin_1k_db = |bytes: &[u8]| -> f64 {
            let cols = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
            let rows = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
            let row_1k = ((1_000.0 / 8_000.0) * (rows - 1) as f64).round() as usize;
            let mid_c = cols / 2;
            let off = 48 + (row_1k * cols + mid_c) * 4;
            f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as f64
        };
        let tile_uncal = eng_tf
            .compute_spectrogram_tile(
                0,
                0.0,
                1.0,
                1024,
                None,
                50.0,
                "hann".into(),
                "none".into(),
                0.0,
                0.0,
                false,
                false,
                1.5,
                true,
                Some(false),
            )
            .unwrap();
        let db_before = bin_1k_db(&tile_uncal);
        eng_tf
            .load_tf_text(
                "ref_harp.tf".into(),
                "100.0 70.0\n1000.0 72.0\n10000.0 76.0\n".into(),
                Some("water".into()),
            )
            .unwrap();
        let tile_cal = eng_tf
            .compute_spectrogram_tile(
                0,
                0.0,
                1.0,
                1024,
                None,
                50.0,
                "hann".into(),
                "none".into(),
                0.0,
                0.0,
                false,
                false,
                1.5,
                true,
                Some(false),
            )
            .unwrap();
        let db_after = bin_1k_db(&tile_cal);
        // TransferFunction adds tf_db relative to RawAdcCounts (16-bit WAV -> 20*log10(32768) = 90.309 dB offset on raw vs FS)
        let delta_db = db_after - db_before;
        assert!(
            (delta_db - 72.0).abs() < 0.05 || (delta_db - (72.0 + 90.3089987)).abs() < 0.05,
            "Expected .tf shift of +72.0 dB (or +72.0 + 90.31 ADC ref), got delta={delta_db:.3} dB (before={db_before:.2}, after={db_after:.2})"
        );

        // 3. Ultrasonic 384 kHz playback: 0.1x time-expansion AND 127 kHz heterodyne (130 kHz -> 3.0 kHz audible!)
        let sr_u = 384_000.0_f64;
        let n_u = 38_400usize; // 0.10 s
        let ultra: Vec<f64> = (0..n_u)
            .map(|i| 0.7 * (2.0 * std::f64::consts::PI * 130_000.0 * i as f64 / sr_u).sin())
            .collect();
        let decode_playback = |bytes: &[u8]| -> (u32, Vec<f32>) {
            let sr_out = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
            let mut samps = Vec::with_capacity((bytes.len() - 4) / 4);
            for &chunk in bytes[4..].as_chunks::<4>().0 {
                samps.push(f32::from_le_bytes(chunk));
            }
            (sr_out, samps)
        };

        let te_bytes = encode_playback_pcm_bytes(
            &ultra,
            sr_u,
            48_000.0,
            PlaybackSettings {
                speed_factor: 0.1,
                heterodyne_enabled: false,
                heterodyne_carrier_hz: 0.0,
                volume: 1.0,
                ab_bypass: false,
            },
        );
        let (te_sr, te_pcm) = decode_playback(&te_bytes);
        assert!(
            te_sr <= 48_000,
            "Time-expanded 384 kHz playback rate must be <= 48 kHz, got {te_sr}"
        );
        assert!(!te_pcm.is_empty());
        assert!(te_pcm.iter().all(|v| v.is_finite() && v.abs() <= 1.0001));

        let het_bytes = encode_playback_pcm_bytes(
            &ultra,
            sr_u,
            48_000.0,
            PlaybackSettings {
                speed_factor: 1.0,
                heterodyne_enabled: true,
                heterodyne_carrier_hz: 127_000.0,
                volume: 1.0,
                ab_bypass: false,
            },
        );
        let (het_sr, het_pcm) = decode_playback(&het_bytes);
        assert!(
            het_sr <= 48_000,
            "Heterodyned 384 kHz playback rate must be <= 48 kHz, got {het_sr}"
        );
        assert!(het_pcm.len() >= 1024);
        assert!(het_pcm.iter().all(|v| v.is_finite() && v.abs() <= 1.0001));
        let het_f64: Vec<f64> = het_pcm.iter().map(|&v| v as f64).collect();
        let w_het = compute_welch_psd(
            &het_f64,
            het_sr as f64,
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
        .unwrap();
        let (pk_k, _) = w_het
            .psd_linear
            .iter()
            .enumerate()
            .skip(2)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let peak_hz = w_het.freqs_hz[pk_k];
        assert!(
            (peak_hz - 3_000.0).abs() <= 400.0,
            "130 kHz heterodyned with 127 kHz carrier must peak near 3000 Hz, got {peak_hz:.1} Hz"
        );
    }
}
