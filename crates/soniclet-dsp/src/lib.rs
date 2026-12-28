pub mod denoise;
pub mod filter;
pub mod hpss;
pub mod metrics;
pub mod pcen;
pub mod pitch;
pub mod sonar;
pub mod soundscape;
pub mod spectral;
pub mod transforms;
pub mod windows;

pub use denoise::{spectral_gate_wiener, DenoiseConfig};
pub use filter::{
    design_butterworth_sos, design_fir_windowed_sinc, filtfilt_fir, filtfilt_fir_paged_with_halo,
    sos_magnitude_at, sosfiltfilt, FilterBand, SecondOrderSection,
};
pub use hpss::{separate_hpss, HpssMode};
pub use metrics::{
    compute_decidecade_bands, compute_ecoacoustic_indices, compute_selection_metrics,
    DecidecadeBand, EcoacousticIndices, PfcMetrics, SelectionMetrics,
};
pub use pcen::{compute_pcen_matrix, compute_pcen_spectrogram, PcenConfig, PcenSpectrogramResult};
pub use pitch::{
    analyze_traced_contour, compute_pitch_contour, PitchContourResult, TracedContourAnalysis,
};
pub use sonar::{
    compute_presence_bouts, compute_sonar_range, francois_garrison_absorption, CallBout,
    EffortBin, PresenceBoutResult, SonarRangeRequest, SonarRangeResult,
};
pub use soundscape::{
    compute_hybrid_millidecades, compute_soundscape_percentiles, compute_trihyb_hms_batch,
    decimate_signal, export_hybrid_millidecade_csv, export_trihyb_csv, HybridMillidecadeBin,
    SoundscapePercentiles, TriHybRow,
};
pub use spectral::{
    compute_ltsa_columns, compute_mel_spectrogram, compute_spectrogram, compute_welch_psd,
    compute_welch_psd_with_mode, LtsaConfig, LtsaResult, SpectrogramConfig, SpectrogramResult,
    WelchAveraging, WelchResult,
};
pub use transforms::{
    compute_cepstrogram, compute_morlet_scalogram, compute_power_cepstrum, CepstrogramConfig,
    CepstrogramResult, ScalogramResult, WaveletConfig,
};
pub use windows::{generate_window, WindowKind};
