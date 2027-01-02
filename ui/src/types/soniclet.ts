export type ThemeId = 'obsidian' | 'ocean' | 'daylight' | 'night';

export type ViewId =
  | 'welcome'
  | 'workspace'
  | 'flowchart'
  | 'clickqa'
  | 'soundscape'
  | 'ai'
  | 'live'
  | 'batch'
  | 'proof'
  | 'tutorial';

export type SubModeId =
  | 'studio'
  | 'ltsa'
  | 'multiline'
  | 'mel'
  | 'wavelet'
  | 'cepstrogram'
  | 'surface3d'
  | 'waveform'
  | 'welch'
  | 'triton'
  | 'raven'
  | 'compare'
  | 'pcen'
  | 'glassbox';

export type WorkspaceTool = 'select' | 'pan' | 'zoom' | 'trace';

export type OverlayDisplayMode = 'auto' | 'boxes' | 'ticks' | 'contours' | 'hide';

export interface PcenParams {
  timeConstantSec: number;
  gain: number;
  bias: number;
  power: number;
}

export type HpssMode = 'off' | 'harmonic' | 'percussive';

export type HubTabId = 1 | 2 | 3 | 4 | 5;

export type ColormapId =
  | 'viridis'
  | 'magma'
  | 'inferno'
  | 'plasma'
  | 'ocean'
  | 'grayscale'
  | 'inverted_gray';

export type WindowType = 'hann' | 'hamming' | 'blackman' | 'blackman_harris' | 'kaiser';
export type WindowFn = WindowType;

export interface AudioSummary {
  id: string;
  name: string;
  path: string;
  format: string;
  sampleRateHz: number;
  channels: number;
  totalSamples: number;
  durationSec: number;
  bitDepth: number;
  isLtsa?: boolean;
  startUtc?: string;
  demoIndex?: 1 | 2 | 3;
  excessKurtosis2To20kHz?: number;
  snapsPerMin?: number;
  coastalReefImpulseRateHz?: number;
  recommendedShrimpVeto?: boolean;
  vesselFloorDb?: number;
  healthNotes?: string[];
  sampleRepr?: string;
  waveformMin?: number[];
  waveformMax?: number[];
  minimapRms?: number[];
}

export interface SpectrogramTile {
  cols: number;
  rows: number;
  tStart: number;
  tEnd: number;
  fMin: number;
  fMax: number;
  computeMs: number;
  /** Row-major (row = freq bin 0..rows-1, col = time frame 0..cols-1) dB matrix */
  data: Float32Array;
}

export interface WaveformData {
  tStart: number;
  tEnd: number;
  min: Float32Array;
  max: Float32Array;
  rms: Float32Array;
}

export interface DspParams {
  nfft: number;
  winLen: number;
  overlapPct: number;
  windowType: WindowType;
  minDb: number;
  maxDb: number;
  brightness: number;
  contrast: number;
  colormap: ColormapId;
  logFreq: boolean;
  harmonics: number; // 0 = off, 1..5
  bypassFilters: boolean;
  filterEnabled: boolean;
  filterLowHz: number;
  filterHighHz: number;
  shrimpVetoEnabled: boolean;
  denoiseEnabled: boolean;
  denoiseStrength: number;
  hpssMode?: HpssMode;
  welchMode: 'mean' | 'median';
  heterodyneEnabled: boolean;
  heterodyneHz: number;
  playbackSpeed: number;
  volume: number;
  loopPlayback: boolean;
}

export interface CalibrationState {
  enabled: boolean;
  hydrophoneSensDb: number; // dB re 1 V / uPa (e.g. -172.0)
  preampGainDb: number;
  vPeakFullScale: number; // V_peak
  tfFileName: string | null;
  tfText?: string | null;
  standard: 'ISO 18405:2017' | 'Triton .tf' | 'Uncalibrated (dBFS)';
}

export interface SelectionRow {
  id: string;
  beginTimeSec: number;
  endTimeSec: number;
  lowFreqHz: number;
  highFreqHz: number;
  peakFreqHz: number;
  deltaTimeMs: number;
  deltaFreqHz: number;
  snrDb: number;
  label: string;
  species: string;
  status: 'unreviewed' | 'accepted' | 'rejected';
  confidence: number;
  source: 'manual' | 'detector' | 'ai';
  channel?: number;
  notes?: string;
}

export interface DetectorHit {
  id: string;
  detector: string;
  tStart: number;
  tEnd: number;
  fLow: number;
  fHigh: number;
  score: number;
  label: string;
  peakFreqHz?: number;
  snrDb?: number;
  notes?: string;
  bearingDeg?: number;
}

export interface ClickQaItem {
  id: string;
  index: number;
  peakTimeSec: number;
  peakFreqKhz: number;
  snrDb: number;
  speciesClass: string;
  sweepRateKhzPerMs: number;
  trainId: number | null;
  iciMs: number | null;
  status: 'unreviewed' | 'accepted' | 'rejected';
  waveform: number[];
  spectrumDb: number[];
}

export interface SpermIpiInfo {
  ipiMs: number;
  bodyLengthM: number;
  confidence: number;
  clickCount: number;
}

export interface BearingTrackPoint {
  timeSec: number;
  bearingDeg: number;
  confidence: number;
  label: string;
}

export interface Localization2DInfo {
  xM: number;
  yM: number;
  residualMs: number;
  converged: boolean;
  iterations: number;
}

export type DetectorScope = 'view' | 'range' | 'full';

export interface ProgressEventPayload {
  op: 'detector' | 'detect' | 'ltsa' | 'flowchart' | 'soundscape' | 'batch' | 'ai';
  detector: string;
  pct: number;
  processed_sec: number;
  total_sec: number;
  detections_so_far: number;
  total_detections_found?: number;
  eta_sec: number | null;
  stage: string;
  done?: boolean;
  cancelled?: boolean;
  current_chunk?: number;
  total_chunks?: number;
  elapsed_ms?: number;
}

export interface DetectorRunOutput {
  hits: DetectorHit[];
  clicks: ClickQaItem[];
  totalClassifiedClicksFound?: number;
  clickFreqsKhz: number[];
  vetoedShrimpCount: number;
  spermIpi: SpermIpiInfo | null;
  bearings: BearingTrackPoint[];
  localization2d: Localization2DInfo | null;
  reefEcology?: ReefSnapEcology;
  computeMs: number;
  summary: string;
  cancelled?: boolean;
  scannedStartSec?: number;
  scannedEndSec?: number;
  chunksRun?: number;
  diagnosticNote?: string | null;
  densityHistogram?: number[];
  totalDetectionsFound?: number;
  downsampledForDisplay?: boolean;
  telemetry?: DetectorTelemetryBundle | null;
}

export interface SpeciesPreset {
  id: string;
  common_name: string;
  scientific_name: string;
  region: string;
  low_freq_hz: number;
  high_freq_hz: number;
  recommended_sample_rate_hz: number;
  recommended_nfft: number;
  recommended_detector: string;
  recommend_shrimp_veto: boolean;
  call_duration_range_sec: [number, number];
  notes: string;
  citation: string;
}

export interface RegionalPresetPack {
  pack_id: string;
  name: string;
  short_name: string;
  region_summary: string;
  presets: SpeciesPreset[];
}

export interface TelemetryState {
  dspMs: number;
  cacheUsedMb: number;
  cacheLimitMb: number;
  audioCacheMb?: number;
  specCacheMb?: number;
  systemRamMb?: number;
  engineMode: 'tauri' | 'wasm' | 'web-dsp';
  fps: number;
}

export interface TelemetrySnapshot {
  cacheUsedMb: number;
  totalBudgetMb: number;
  systemRamMb: number;
  lastDspMs: number;
  renderer: string;
  audioCacheMb?: number;
  specCacheMb?: number;
}

export interface RecentFileEntry {
  path: string;
  name: string;
  openedAt: string;
}

export interface UserSettings {
  theme: ThemeId;
  defaultColormap: ColormapId;
  defaultNfft: number;
  defaultWindow: WindowFn;
  defaultOverlapPct: number;
  defaultWelchMode: 'mean' | 'median';
  defaultRegionPack: string;
  defaultScope: DetectorScope;
  defaultReplaceDetections: boolean;
  defaultPlaybackSpeed: number;
  defaultFollowPlayhead: boolean;
  autoSaveSession: boolean;
  ramLimitMb: number;
  recentFiles: Array<{ path: string; name: string; openedAt: string }>;
}

export interface ClearCacheResult {
  freedAudioMb: number;
  freedSpecMb: number;
  totalFreedMb: number;
}

export interface StorageStats {
  crashLogCount: number;
  crashLogKb: number;
  settingsPath: string;
  settingsKb: number;
}

export interface DiagnosticEntry {
  id: string;
  ts: string;
  level: 'info' | 'warn' | 'error';
  source: string;
  message: string;
}

export interface SelfTestCheck {
  id: number;
  name: string;
  category: string;
  reference: string;
  measured: string;
  tolerance: string;
  passed: boolean;
  durationMs: number;
}

export interface SelfTestReport {
  timestamp: string;
  totalPassed: number;
  totalChecks: number;
  totalDurationMs: number;
  checks: SelfTestCheck[];
}

export interface ReefSnapEcology {
  timestampsSec: number[];
  snapsPerMinSeries: number[];
  meanSnapsPerMin: number;
  reefSpl2To20kHzDb: number;
  excessKurtosis2To20kHz: number;
  dayDb: number | null;
  nightDb: number | null;
  dayNightShiftDb: number;
  crepuscularIndex: number;
}

export interface SoundscapeResult {
  freqsHz: number[];
  l05: number[];
  l10: number[];
  l50: number[];
  l90: number[];
  l95: number[];
  hmsBandsHz: number[];
  hmsMedianDb: number[];
  welchFreqsHz: number[];
  welchPsdDb: number[];
  finWhale20HzIndexDb: number;
  aci: number;
  adi: number;
  bi: number;
  ndsi: number;
  dielHours: number[];
  dielCounts: number[];
  reefEcology?: ReefSnapEcology;
  welchMode: 'mean' | 'median';
  computeMs: number;
}

export interface AiTrainOptions {
  use_pcen?: boolean;
  neg_mining?: 'off' | 'uniform' | 'hard';
  neg_ratio?: number;
  time_jitter_pct?: number;
}

export interface AiTrainResult {
  modelType: 'agile_mlp' | 'spec_cnn' | 'rocca_rf';
  epochs: number[];
  trainLoss: number[];
  valAcc: number[];
  macroF1: number;
  accuracy: number;
  classes: string[];
  confusionMatrix: number[][];
  pcaPoints: { x: number; y: number; label: string; id: string; tSec: number; cluster: number }[];
  heldOutMatches: { id: string; tSec: number; similarity: number; predicted: string; fPeakHz: number }[];
  computeMs: number;
  macroPrAuc?: number;
  optimalThreshold?: number;
  prCurve?: [number, number][];
  thresholdCurve?: [number, number, number, number][];
  perClassPrAuc?: Record<string, number>;
}

export interface SegmentationScanResult {
  mask_cols: number;
  mask_rows: number;
  t_start: number;
  t_end: number;
  f_min: number;
  f_max: number;
  mask_probs: number[];
  detections: DetectorHit[];
  diagnostic_note?: string;
}

export interface PgdfImportResult {
  module_type: string;
  module_name: string;
  stream_name: string;
  file_format: string;
  detections: SelectionRow[];
}

export interface ReferenceItem {
  id: string;
  category: string;
  authors: string;
  year: number;
  title: string;
  venue: string;
  doi?: string;
  bibtexKey: string;
}

export interface RustFlowNode {
  id: number;
  title: string;
  kind: string | Record<string, Record<string, unknown>>;
  pos: [number, number];
  enabled: boolean;
}

export interface RustFlowEdge {
  from_node: number;
  to_node: number;
}

export interface RustFlowGraph {
  name: string;
  nodes: RustFlowNode[];
  edges: RustFlowEdge[];
  next_id: number;
}

export interface RustNodeRunReport {
  node_id: number;
  title: string;
  elapsed_ms: number;
  items_produced: number;
  status: string;
}

export interface FlowchartRunOutput {
  nodeReports: RustNodeRunReport[];
  detections: DetectorHit[];
  bearingsCount: number;
  clicksCount: number;
  computeMs: number;
}

export interface LiveFrameData {
  active: boolean;
  recording: boolean;
  recordedSec: number;
  deviceName: string;
  sampleRate: number;
  peakDbfs: number;
  samplesTail: number[];
}

export interface PopoutSyncPayload {
  summary: AudioSummary | null;
  viewStartSec: number;
  viewEndSec: number;
  channel: number;
  params: DspParams;
  calibration: CalibrationState;
  selections: SelectionRow[];
  theme: ThemeId;
}

export interface PitchContourResult {
  times_sec: number[];
  f0_hz: number[];
  hnr_db: number[];
  voiced: boolean[];
  median_f0_hz: number;
  mean_hnr_db: number;
}

export interface TracedContourResult {
  duration_sec: number;
  min_freq_hz: number;
  max_freq_hz: number;
  mean_freq_hz: number;
  bandwidth_hz: number;
  slope_hz_per_sec: number;
  inflection_count: number;
  rocca_features: number[];
  predicted_species: string;
  confidence: number;
  shr_db: number;
  hnr_db: number;
  max_jump_hz: number;
  chaos_entropy: number;
  nlp_flags: string[];
}

export interface Localize3dTdoaResult {
  x_m: number;
  y_m: number;
  z_m: number;
  range_m: number;
  azimuth_deg: number;
  elevation_deg: number;
  gdop: number;
  residual_ms: number;
  converged: boolean;
  iterations: number;
  ambiguous_dual_root?: boolean;
  alternate_solution?: [number, number, number] | null;
  sigma_xyz_m?: [number, number, number];
  condition_number?: number;
  uncertainty_warning?: string | null;
}

export interface TmaObservation {
  time_sec: number;
  x_m: number;
  y_m: number;
  heading_deg: number;
  bearing_deg: number;
}

export interface TmaResult {
  target_x_m: number;
  target_y_m: number;
  range_m: number;
  perp_distance_m: number;
  residual_deg: number;
  ambig_x_m: number;
  ambig_y_m: number;
  ambig_residual_deg: number;
  smoothed_track: [number, number, number][];
  primary_side?: string;
  ellipse_semi_major_m?: number;
  ellipse_semi_minor_m?: number;
  ellipse_angle_deg?: number;
  uncertainty_warning?: string | null;
}

export interface MultipathRangeResult {
  direct_surface_lag_ms: number;
  slant_range_m: number;
  estimated_depth_m: number;
  peak_prominence: number;
  confidence: number;
  note: string;
}

export interface SonarRangeRequest {
  freq_khz: number;
  source_level_db: number;
  noise_level_db: number;
  directivity_index_db?: number;
  detection_threshold_db: number;
  spreading_k: number;
  temp_c: number;
  salinity_psu: number;
  ph: number;
  depth_m: number;
}

export interface SonarRangeResult {
  fom_db: number;
  absorption_db_per_km: number;
  sound_speed_mps: number;
  max_range_m: number;
  max_range_km: number;
  range_curve_km: number[];
  tl_curve_db: number[];
}

export interface PresenceBin {
  bin_idx: number;
  start_sec: number;
  end_sec: number;
  count: number;
  present: boolean;
}

export interface CallBout {
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  call_count: number;
}

export interface PresenceBoutsResult {
  total_duration_sec?: number;
  bin_sec?: number;
  max_bout_gap_sec?: number;
  total_calls?: number;
  total_bins: number;
  bins_present: number;
  presence_pct: number;
  bout_count: number;
  mean_bout_dur_sec: number;
  bins: PresenceBin[];
  bouts: CallBout[];
}

export type VetoReason =
  | 'below_threshold'
  | 'shrimp_cavitation'
  | 'duration_out_of_bounds'
  | 'frequency_out_of_bounds'
  | 'clipped'
  | 'harmonic_rejected'
  | 'echo_lockout'
  | 'loner_click'
  | 'low_consistency';

export interface VetoedCandidate {
  start_sec: number;
  end_sec: number;
  peak_freq_hz: number;
  stat_value: number;
  veto_reason: VetoReason;
  detail: string;
}

export interface TrackedContourOverlay {
  detection_index: number;
  points_t_f: [number, number][];
  train_id?: number | null;
  bearing_deg?: number | null;
  bearing_err_deg?: number | null;
}

export interface ClippingReport {
  clipped_samples: number;
  total_samples: number;
  clipped_fraction: number;
  peak_abs: number;
}

export type SanitySeverity = 'info' | 'warn' | 'critical';

export interface SanityWarning {
  code: string;
  severity: SanitySeverity;
  title: string;
  detail: string;
  suggested_action: string;
  action_param?: string | null;
}

export interface DetectorSanityReport {
  detections_per_sec: number;
  peak_rate_per_sec: number;
  lockout_saturation_pct: number;
  clipping_pct: number;
  is_calibrated: boolean;
  median_snr_db: number;
  p10_snr_db: number;
  veto_rate_pct: number;
  warnings: SanityWarning[];
}

export interface DetectorTelemetryBundle {
  method: string;
  stat_unit: string;
  times_sec: number[];
  decision_curve: number[];
  noise_floor_curve: number[];
  threshold_curve: number[];
  hysteresis_off_curve: number[];
  accepted_contours: TrackedContourOverlay[];
  vetoed_candidates: VetoedCandidate[];
  nyquist_warnings: string[];
  clipping_report?: ClippingReport | null;
  sanity_report?: DetectorSanityReport | null;
}

export interface AuClickMetrics {
  peak_freq_hz: number;
  centroid_freq_hz: number;
  rms_bandwidth_hz: number;
  bw_3db_hz: number;
  bw_10db_hz: number;
  q_rms: number;
  duration_95_us: number;
  duration_97_us: number;
  excess_kurtosis: number;
}

export interface PhysicsMetricEntry {
  name: string;
  value: string;
  unit: string;
  threshold: string;
  status: 'pass' | 'warn' | 'fail' | 'info' | string;
}

export interface DetectionMicroscopeBundle {
  start_sec: number;
  end_sec: number;
  sample_rate: number;
  times_ms: number[];
  raw_waveform: number[];
  filtered_waveform: number[];
  hilbert_envelope: number[];
  d95_start_ms: number;
  d95_end_ms: number;
  onset_ms: number;
  peak_ms: number;
  precursor_ms: number | null;
  psd_freqs_khz: number[];
  psd_db: number[];
  template_db: number[] | null;
  au_metrics: AuClickMetrics;
  spwvd_cols: number;
  spwvd_rows: number;
  spwvd_times_ms: number[];
  spwvd_freqs_khz: number[];
  spwvd_db: number[];
  scorecard: PhysicsMetricEntry[];
}

export interface GroundTruthEvent {
  start_sec: number;
  end_sec: number;
  low_freq_hz: number;
  high_freq_hz: number;
  peak_freq_hz: number;
  label: string;
  onset_sec?: number | null;
  contour: [number, number][];
}

export interface SyntheticSceneMeta {
  id: string;
  title: string;
  description: string;
  snr_db: number;
  sample_rate: number;
  channels: number;
  duration_sec: number;
  recommended_detector: string;
  expected_physics_note: string;
}

export interface SyntheticProofLoadResult {
  summary: AudioSummary;
  scene: SyntheticSceneMeta;
  ground_truth: GroundTruthEvent[];
}

export interface OfflineReclassifyResult {
  mode: string;
  summary: string;
  accepted_count?: number;
  total_clicks?: number;
  mht?: {
    trains: Array<{
      train_id: number;
      click_indices: number[];
      start_sec: number;
      end_sec: number;
      mean_ici_ms: number;
      ici_cv: number;
      mean_peak_freq_khz: number;
      mean_bearing_deg?: number | null;
      species_class: string;
      confidence: number;
      chi2_score: number;
    }>;
    rejected_shrimp_indices: number[];
    rejected_echo_indices: number[];
    summary: string;
  };
}
