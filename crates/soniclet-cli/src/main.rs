use chrono::{Datelike, Timelike};
use clap::{Parser, Subcommand, ValueEnum};
use soniclet_ai::run_live_gold_standard_self_test;
use soniclet_cache::PagedAudioEngine;
use soniclet_core::{
    find_preset_by_id, list_regional_presets, load_gold_standard_provenance, AcousticMedium,
    CalibrationMode, DiagnosticLog, TransferFunction,
};
use soniclet_detect::{
    beamform_scan_response, chinese_whispers_cluster_clicks, classify_clicks_pamguard,
    classify_encounter, compute_detector_sanity_report, compute_reef_snap_ecology,
    detect_and_mask_impulses, estimate_sperm_whale_ipi, estimate_tdoa_bearing,
    extract_rocca_50_features, generate_blue_whale_bcall_template, generate_fish_chorus_template,
    identify_click_trains, localize_2d_tdoa, match_click_waveform_template, predict_whistle,
    reef_ecology_to_csv, run_airgun_detector, run_bled, run_fin_whale_index,
    run_fish_chorus_detector, run_gpl_detector, run_nonlinear_detector,
    run_right_whale_upsweep_detector, run_ship_detector, run_spice_batch_detector,
    run_spice_click_detector, run_template_match, run_vad_segmenter, run_whistle_and_moan,
    time_overlaps_veto_intervals, train_rocca_rf, AirgunConfig, BledConfig, CavitationTiltFilter,
    ClassifiedClick, DetectionEvent, FinWhaleConfig, FishChorusConfig, FishChorusResult, GplConfig,
    Localization2D, NlpConfig, PamGuardClickPreset, ReefSnapEcology, RoccaFeatures,
    RoccaRandomForest, RoccaRfConfig, ShipDetectorConfig, SpermIpiResult, SpiceBatchConfig,
    SpiceClickConfig, SpiceThresholdMode, TemplateMatchConfig, VadConfig, VetoConfig,
    WhistleMoanConfig,
};
use soniclet_dsp::{
    compute_decidecade_bands, compute_ecoacoustic_indices, compute_ltsa_columns,
    compute_selection_metrics, compute_spectrogram, compute_trihyb_hms_batch,
    compute_welch_psd_with_mode, decimate_signal, export_trihyb_csv, spectral_gate_wiener,
    DenoiseConfig, LtsaConfig, SpectrogramConfig, WelchAveraging, WindowKind,
};
use soniclet_io::ltsa::Ltsa64Header;
use soniclet_io::{
    parse_pgdf_file, sniff_file, ContainerKind, Ltsa64File, LtsaDirectoryEntry, LtsaFile,
    LtsaHeader, UniversalAudioSource,
};
use soniclet_store::{
    export_audacity_labels, export_csv, export_detection_clips, export_excel_xlsx,
    export_pdf_report, export_raven_tsv, export_references_file, export_tethys_xml,
    export_tpws_mat, export_verification_certificate_json, export_verification_certificate_pdf,
    format_references_bibtex, AnalysisReportBundle, ProjectDatabase, SelectionRecord, TpwsPayload,
};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "soniclet-cli",
    version,
    about = "Soniclet — MATLAB-Independent Multi-Core Bioacoustics & Marine PAM CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum MediumArg {
    Water,
    Air,
}

#[derive(Clone, Copy, ValueEnum)]
enum WelchModeArg {
    Mean,
    Median,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Inspect any audio or LTSA file (magic-byte sniffing, HARP/GUANO headers, health report).
    Inspect { file: PathBuf },

    /// Compute multi-core LTSA from a single file or entire folder (BatchLTSA) -> `.ltsa` v4 or `.ltsa64`.
    Ltsa {
        /// Audio file OR directory of audio files.
        input: PathBuf,
        /// Output path ending in `.ltsa` (Triton v4) or `.ltsa64` (lossless 64-bit).
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 5.0)]
        tave: f64,
        #[arg(long, default_value_t = 1024)]
        nfft: usize,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        #[arg(long)]
        tf: Option<PathBuf>,
    },

    /// Compute ISO 18405 broadband metrics, decidecade bands, and ecoacoustic indices (ACI/ADI/AEI/BI/NDSI).
    Metrics {
        file: PathBuf,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        #[arg(long, default_value_t = 1024)]
        nfft: usize,
        #[arg(long)]
        tf: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = MediumArg::Water)]
        medium: MediumArg,
        /// Welch PSD averaging mode: classical `mean` or unbiased `median` (immune to snapping-shrimp spikes).
        #[arg(long, value_enum, default_value_t = WelchModeArg::Mean)]
        welch_mode: WelchModeArg,
        /// Optional maximum duration in seconds to read from start of file (useful for rapid sweeps on huge files).
        #[arg(long)]
        max_sec: Option<f64>,
        #[arg(long)]
        json: Option<PathBuf>,
        #[arg(long)]
        xlsx: Option<PathBuf>,
        #[arg(long)]
        pdf: Option<PathBuf>,
    },

    /// Run any of the 25 physics detectors in chunked O(1)-RAM streaming mode and export Raven/Audacity/CSV/JSON/SQLite/Excel/PDF.
    Detect {
        file: PathBuf,
        /// Detector name (all 25 UI detectors: bled, spice, click_classifier, beaked, nbhf, click_template, cti,
        /// chinese_whispers, whistle, rocca, gpl, airgun, fin_whale, ship, fish_chorus, sperm_ipi, right_whale,
        /// xcorr, xcorr_blue_bcall, xcorr_fish, bearing, beamformer, reef_snap, vad, nonlinear).
        #[arg(long)]
        mode: String,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        /// Optional start time in seconds (default 0.0).
        #[arg(long)]
        start_sec: Option<f64>,
        /// Optional end time in seconds.
        #[arg(long)]
        end_sec: Option<f64>,
        /// Scan entire file from 0.0 s to EOF in bounded O(1)-RAM chunks.
        #[arg(long, default_value_t = false)]
        full_file: bool,
        /// Optional maximum duration in seconds to read from start of file (legacy alias for --end-sec).
        #[arg(long)]
        max_sec: Option<f64>,
        /// Optional JSON parameter file path OR inline JSON string.
        #[arg(long)]
        params: Option<String>,
        /// Enable snapping-shrimp impulse veto pre-cleaning.
        #[arg(long, default_value_t = false)]
        shrimp_veto: bool,
        /// Enable Wiener spectral denoising pre-cleaning.
        #[arg(long, default_value_t = false)]
        denoise: bool,
        /// Band low edge; default depends on mode.
        #[arg(long)]
        low_hz: Option<f64>,
        /// Band high edge; default depends on mode.
        #[arg(long)]
        high_hz: Option<f64>,
        /// Threshold: SNR dB / TKEO MAD multiplier / score depending on mode.
        #[arg(long)]
        snr_db: Option<f64>,
        /// Rolling background window (s) for BLED/Ship/ReefSnap.
        #[arg(long)]
        background_window_sec: Option<f64>,
        /// Minimum event duration (s) for BLED/Ship/VAD.
        #[arg(long)]
        min_duration_sec: Option<f64>,
        /// Optional Scripps HARP `.tf` calibration file for calibrated dB re 1 uPa detection.
        #[arg(long)]
        tf: Option<PathBuf>,
        #[arg(long, default_value = "DEFAULT_DEPLOY")]
        deployment: String,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        raven: Option<PathBuf>,
        #[arg(long)]
        audacity: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
        /// Export structured JSON to path (use `-` to emit JSON directly to stdout).
        #[arg(long)]
        json: Option<PathBuf>,
        /// Export Tethys XML acoustic detections document.
        #[arg(long)]
        tethys: Option<PathBuf>,
        #[arg(long)]
        xlsx: Option<PathBuf>,
        #[arg(long)]
        pdf: Option<PathBuf>,
    },

    /// Run the 20-check live Gold-Standard scientific self-test and optionally export PDF/JSON/BibTeX.
    Verify {
        /// Export a pure-Rust PDF 1.4 Gold-Standard Verification Certificate.
        #[arg(long)]
        pdf: Option<PathBuf>,
        /// Export the structured Verification Certificate as JSON.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Export the complete Soniclet scientific reference library as BibTeX (`.bib`).
        #[arg(long)]
        bib: Option<PathBuf>,
    },

    /// Compute MANTA / TriHyb batch Hybrid Millidecade Spectra (HMS) across a file or folder -> CSV.
    Trihyb {
        /// Audio file OR directory of audio files.
        input: PathBuf,
        /// Output CSV path for TriHyb HMS matrix.
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 1024)]
        nfft: usize,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        #[arg(long)]
        tf: Option<PathBuf>,
    },

    /// Detect acoustic events and export centered 16-bit PCM WAV clips to a directory.
    Clips {
        file: PathBuf,
        #[arg(short, long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        #[arg(long, default_value_t = 500.0)]
        low_hz: f64,
        #[arg(long, default_value_t = 4000.0)]
        high_hz: f64,
        #[arg(long, default_value_t = 6.0)]
        snr_db: f64,
        #[arg(long, default_value_t = 0.25)]
        pad_sec: f64,
    },

    /// Run Frasier (2020) 2-Stage Scripps Triton SPICE-Detector Batch v1.0 with optional TPWS1.mat export.
    SpiceBatch {
        /// Audio file to scan (WAV / RF64 / XWAV / FLAC / etc.).
        file: PathBuf,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        /// Optional Scripps HARP `.tf` calibration file for exact dBpp thresholding.
        #[arg(long)]
        tf: Option<PathBuf>,
        /// Optional JSON parameter file (`SpiceBatchConfig`) matching the GUI Save/Load Params schema.
        #[arg(long)]
        params: Option<PathBuf>,
        /// Optional guided detection CSV (`start_sec,end_sec` rows).
        #[arg(long)]
        guided_csv: Option<PathBuf>,
        /// Export pure-Rust MATLAB Level-5 `TPWS1.mat` (`MTT`, `MPP`, `MSN`, `MSP`, `f`).
        #[arg(long)]
        save_tpws: Option<PathBuf>,
        /// Export Raven Pro TSV selection table.
        #[arg(long)]
        raven: Option<PathBuf>,
        /// Export structured JSON summary & click list.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Optional calibrated peak-to-peak threshold in dBpp (enables DbPp mode).
        #[arg(long)]
        dbpp: Option<f64>,
        /// Optional SNR RL threshold in dB (enables SnrDb mode).
        #[arg(long)]
        snr: Option<f64>,
        #[arg(long)]
        low_hz: Option<f64>,
        #[arg(long)]
        high_hz: Option<f64>,
        #[arg(long, default_value_t = false)]
        rm_loners: bool,
        #[arg(long, default_value_t = false)]
        rm_echos: bool,
        #[arg(long)]
        max_sec: Option<f64>,
    },

    /// List literature-backed regional species preset packs (Arabian Sea, NE Pacific, NW Atlantic, Terrestrial).
    Presets {
        /// Optional preset ID to inspect in full detail (e.g. `sousa_plumbea`, `narw_upcall`).
        #[arg(long)]
        id: Option<String>,
        /// Emit machine-readable JSON instead of human-readable table.
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Import a PAMGuard binary `.pgdf` file (Whistle & Moan or Click Detector) to table or JSON.
    ImportPgdf {
        /// Path to `.pgdf` binary file.
        path: PathBuf,
        /// Fallback audio sample rate in Hz (used to convert sample offsets to seconds).
        #[arg(long, default_value_t = 96_000)]
        sr: u32,
        /// Emit machine-readable JSON instead of human-readable summary table.
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Emit deterministic PCEN, PR-AUC, and 2D ONNX segmentation-mask benchmark JSON for cross-language parity checks.
    PcenCheck,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let log = DiagnosticLog::new();

    let result = match cli.command {
        Commands::Inspect { file } => cmd_inspect(&file, &log),
        Commands::Ltsa {
            input,
            output,
            tave,
            nfft,
            channel,
            tf,
        } => cmd_ltsa(&input, &output, tave, nfft, channel, tf.as_deref(), &log),
        Commands::Metrics {
            file,
            channel,
            nfft,
            tf,
            medium,
            welch_mode,
            max_sec,
            json,
            xlsx,
            pdf,
        } => cmd_metrics(
            &file,
            channel,
            nfft,
            tf.as_deref(),
            medium,
            welch_mode,
            max_sec,
            json.as_deref(),
            xlsx.as_deref(),
            pdf.as_deref(),
            &log,
        ),
        Commands::Detect {
            file,
            mode,
            channel,
            start_sec,
            end_sec,
            full_file,
            max_sec,
            params,
            shrimp_veto,
            denoise,
            low_hz,
            high_hz,
            snr_db,
            background_window_sec,
            min_duration_sec,
            tf,
            deployment,
            db,
            raven,
            audacity,
            csv,
            json,
            tethys,
            xlsx,
            pdf,
        } => cmd_detect(
            &file,
            &mode,
            channel,
            start_sec,
            end_sec,
            full_file,
            max_sec,
            params.as_deref(),
            shrimp_veto,
            denoise,
            low_hz,
            high_hz,
            snr_db,
            background_window_sec,
            min_duration_sec,
            tf.as_deref(),
            &deployment,
            db.as_deref(),
            raven.as_deref(),
            audacity.as_deref(),
            csv.as_deref(),
            json.as_deref(),
            tethys.as_deref(),
            xlsx.as_deref(),
            pdf.as_deref(),
            &log,
        ),
        Commands::Verify { pdf, json, bib } => {
            cmd_verify(pdf.as_deref(), json.as_deref(), bib.as_deref())
        }
        Commands::Trihyb {
            input,
            output,
            nfft,
            channel,
            tf,
        } => cmd_trihyb(&input, &output, nfft, channel, tf.as_deref(), &log),
        Commands::Clips {
            file,
            out_dir,
            channel,
            low_hz,
            high_hz,
            snr_db,
            pad_sec,
        } => cmd_clips(
            &file, &out_dir, channel, low_hz, high_hz, snr_db, pad_sec, &log,
        ),
        Commands::SpiceBatch {
            file,
            channel,
            tf,
            params,
            guided_csv,
            save_tpws,
            raven,
            json,
            dbpp,
            snr,
            low_hz,
            high_hz,
            rm_loners,
            rm_echos,
            max_sec,
        } => cmd_spice_batch(
            &file,
            channel,
            tf.as_deref(),
            params.as_deref(),
            guided_csv.as_deref(),
            save_tpws.as_deref(),
            raven.as_deref(),
            json.as_deref(),
            dbpp,
            snr,
            low_hz,
            high_hz,
            rm_loners,
            rm_echos,
            max_sec,
            &log,
        ),
        Commands::Presets { id, json } => cmd_presets(id.as_deref(), json),
        Commands::ImportPgdf { path, sr, json } => cmd_import_pgdf(&path, sr, json),
        Commands::PcenCheck => cmd_pcen_check(),
    };

    // Always print Diagnostics Console warnings/errors transparently (zero silent failures!)
    for entry in log.snapshot() {
        if entry.severity != soniclet_core::DiagnosticSeverity::Info {
            eprintln!("{}", entry.format_line());
        }
    }

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("[FATAL] {}", msg);
            ExitCode::FAILURE
        }
    }
}

const CLI_CHUNK_FRAMES: u64 = 1_500_000;
const CLI_MAX_DISPLAY_DETECTIONS: usize = 20_000;
const CLI_DENSITY_HISTOGRAM_BINS: usize = 500;
const CLI_MAX_SPICE_BATCH_CLICKS: usize = 1_000_000;

/// Compute total frames to process honoring optional `--max-sec`.
fn bounded_total_frames(src: &UniversalAudioSource, max_sec: Option<f64>) -> u64 {
    match max_sec {
        Some(sec) if sec.is_finite() && sec > 0.0 => {
            let cap = (sec * src.meta.sample_rate as f64).round() as u64;
            cap.min(src.meta.total_frames)
        }
        _ => src.meta.total_frames,
    }
}

/// Stream a channel in O(1) constant RAM (`CLI_CHUNK_FRAMES` ~12 MB) and compute frame-weighted Welch PSD.
fn compute_chunked_welch_psd(
    src: &Arc<UniversalAudioSource>,
    channel: usize,
    total_frames: u64,
    cfg: &SpectrogramConfig,
    cal: &CalibrationMode,
    welch_mode: WelchAveraging,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let fs = src.meta.sample_rate as f64;
    let pager = PagedAudioEngine::with_default_budgets(Arc::clone(src));
    if total_frames <= CLI_CHUNK_FRAMES {
        let samples = pager
            .read_cached_window(channel, 0, total_frames as usize)
            .map_err(|e| e.to_string())?;
        let w =
            compute_welch_psd_with_mode(&samples, fs, cfg, cal, src.meta.sample_repr, welch_mode)
                .map_err(|e| e.to_string())?;
        return Ok((w.freqs_hz, w.psd_db));
    }
    let mut freqs_hz: Vec<f64> = Vec::new();
    let mut accum_lin: Vec<f64> = Vec::new();
    let mut weight_sum = 0.0_f64;
    let mut cursor = 0u64;
    while cursor < total_frames {
        let take = (total_frames - cursor).min(CLI_CHUNK_FRAMES) as usize;
        if take < cfg.nfft.max(64) {
            break;
        }
        let samples = pager
            .read_cached_window(channel, cursor, take)
            .map_err(|e| e.to_string())?;
        let w =
            compute_welch_psd_with_mode(&samples, fs, cfg, cal, src.meta.sample_repr, welch_mode)
                .map_err(|e| e.to_string())?;
        if freqs_hz.is_empty() {
            freqs_hz = w.freqs_hz;
            accum_lin = vec![0.0; w.psd_db.len()];
        }
        let wt = take as f64;
        for (acc, &db) in accum_lin.iter_mut().zip(w.psd_db.iter()) {
            *acc += 10.0_f64.powf(db / 10.0) * wt;
        }
        weight_sum += wt;
        cursor += take as u64;
    }
    if weight_sum <= 0.0 {
        return Err("Audio file too short for Welch PSD".into());
    }
    let psd_db = accum_lin
        .into_iter()
        .map(|v| 10.0 * (v / weight_sum).max(1e-300).log10())
        .collect();
    Ok((freqs_hz, psd_db))
}

/// Refuse to overwrite the input file with an output/report.
fn ensure_output_not_input(input: &Path, output: &Path) -> Result<(), String> {
    if output.as_os_str() == "-" {
        return Ok(());
    }
    let same = match (input.canonicalize(), output.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => input == output,
    };
    if same {
        return Err(format!(
            "output '{}' would overwrite input '{}'; choose a different path",
            output.display(),
            input.display()
        ));
    }
    Ok(())
}

/// Ensure parent directory exists before writing any output file (no-op for stdout `-`).
fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if path.as_os_str() == "-" {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "could not create parent directory '{}': {}",
                    parent.display(),
                    e
                )
            })?;
        }
    }
    Ok(())
}

fn is_stdout_path(p: Option<&Path>) -> bool {
    p.map(|path| path.as_os_str() == "-").unwrap_or(false)
}

fn load_calibration(tf: Option<&Path>, medium: AcousticMedium) -> Result<CalibrationMode, String> {
    match tf {
        Some(p) => {
            let table = TransferFunction::from_file(p).map_err(|e| e.to_string())?;
            Ok(CalibrationMode::TritonTf { tf: table, medium })
        }
        None => Ok(CalibrationMode::Uncalibrated),
    }
}

fn cmd_inspect(file: &Path, log: &DiagnosticLog) -> Result<(), String> {
    let kind = sniff_file(file).map_err(|e| e.to_string())?;
    println!("File:          {}", file.display());
    println!("True Format:   {}", kind.display_name());

    if kind == ContainerKind::Ltsa {
        let ltsa = LtsaFile::read(file).map_err(|e| e.to_string())?;
        println!("LTSA Version:  v{}", ltsa.header.version);
        println!("Sample Rate:   {} Hz", ltsa.header.sample_rate);
        println!(
            "NFFT / dfreq:  {} ({} Hz)",
            ltsa.header.nfft, ltsa.header.dfreq_hz
        );
        println!("tave:          {} s", ltsa.header.tave_sec);
        println!("Raw Files:     {}", ltsa.directory.len());
        return Ok(());
    }
    if kind == ContainerKind::Ltsa64 {
        let ltsa = Ltsa64File::read(file).map_err(|e| e.to_string())?;
        println!("Sample Rate:   {} Hz", ltsa.header.sample_rate);
        println!(
            "NFFT / dfreq:  {} ({:.2} Hz)",
            ltsa.header.nfft, ltsa.header.dfreq_hz
        );
        println!("tave:          {} s", ltsa.header.tave_sec);
        println!("Total Columns: {}", ltsa.header.total_cols);
        return Ok(());
    }

    let src = UniversalAudioSource::open(file, log).map_err(|e| e.to_string())?;
    let health = src.inspect_health().map_err(|e| e.to_string())?;

    println!("Sample Rate:   {} Hz", src.meta.sample_rate);
    println!("Channels:      {}", src.meta.num_channels);
    println!("Bit Depth:     {:?}", src.meta.bits_per_sample);
    println!("Total Frames:  {}", src.meta.total_frames);
    println!("Duration:      {:.3} s", src.meta.duration_sec);
    println!("Sample Repr:   {:?}", src.meta.sample_repr);
    println!("Time Origin:   {:?}", src.meta.time_origin);
    println!("Start UTC:     {:?}", src.meta.start_utc);
    println!("File Size:     {} bytes", health.file_size_bytes);
    println!("Gaps Detected: {}", health.gap_count);
    println!(
        "Reef Impulses: {:.1} Hz (Shrimp Veto recommended: {})",
        health.coastal_reef_impulse_rate_hz, health.recommended_shrimp_veto
    );
    println!(
        "Reef Snap Rate:             {:.1} snaps/min",
        health.snaps_per_min
    );
    println!(
        "Excess Kurtosis (2-20 kHz): {:.2}",
        health.excess_kurtosis_2_20khz
    );
    println!("Vessel Floor:  {:.1} dB", health.vessel_floor_db);
    println!(
        "Calibration:   {}",
        if health.calibration_reliable {
            "Reliable (Lossless)"
        } else {
            "WARNING: Lossy codec (relative dB FS only)"
        }
    );

    if let Some(h) = &src.meta.harp {
        println!(
            "HARP Metadata: Site={}, Exp={}, Inst={}, Depth={} m, Lat={:.4}, Lon={:.4}, RawFiles={}",
            h.site_name,
            h.experiment_name,
            h.instrument_id,
            h.depth_m,
            h.latitude_deg,
            h.longitude_deg,
            h.raw_files.len()
        );
    }
    for n in health.notes {
        println!("  * {}", n);
    }
    Ok(())
}

fn cmd_ltsa(
    input: &Path,
    output: &Path,
    tave: f64,
    nfft: usize,
    channel: usize,
    tf: Option<&Path>,
    log: &DiagnosticLog,
) -> Result<(), String> {
    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext != "ltsa" && ext != "ltsa64" {
        return Err(format!(
            "LTSA output '{}' must end in .ltsa (Triton v4) or .ltsa64 (lossless)",
            output.display()
        ));
    }
    if !tave.is_finite() || tave <= 0.0 {
        return Err(format!("--tave must be finite and > 0, got {}", tave));
    }
    let cal = load_calibration(tf, AcousticMedium::Water)?;
    let files = collect_audio_files(input)?;
    for f in &files {
        ensure_output_not_input(f, output)?;
    }
    if files.is_empty() {
        return Err(format!("No audio files found at '{}'", input.display()));
    }

    let mut all_dir: Vec<LtsaDirectoryEntry> = Vec::new();
    let mut all_i8: Vec<i8> = Vec::new();
    let mut all_f32: Vec<f32> = Vec::new();
    let mut ref_sr: Option<u32> = None;

    for (idx, path) in files.iter().enumerate() {
        let src = Arc::new(UniversalAudioSource::open(path, log).map_err(|e| e.to_string())?);
        let sr = src.meta.sample_rate;
        if let Some(expected) = ref_sr {
            if sr != expected {
                return Err(format!(
                    "Sample rate mismatch in BatchLTSA: '{}' is {} Hz (expected {} Hz)",
                    path.display(),
                    sr,
                    expected
                ));
            }
        } else {
            ref_sr = Some(sr);
        }

        // Stream LTSA in tave-aligned bounded chunks (~1.5M frames = 12 MB f64) so 4-50 GB files run in O(1) RAM!
        let frames_per_col = ((tave * sr as f64).round() as u64).max(nfft as u64);
        let cols_per_chunk = (1_500_000u64 / frames_per_col).max(1);
        let chunk_frames = (cols_per_chunk * frames_per_col) as usize;
        let pager = PagedAudioEngine::with_default_budgets(Arc::clone(&src));
        let mut cursor = 0u64;
        let mut file_cols = 0usize;
        let mut file_nfreq = nfft / 2 + 1;

        while cursor < src.meta.total_frames {
            let to_read = (chunk_frames as u64).min(src.meta.total_frames - cursor) as usize;
            if to_read < nfft || (file_cols > 0 && (to_read as u64) < frames_per_col) {
                break;
            }
            let chunk = pager
                .read_cached_window(channel, cursor, to_read)
                .map_err(|e| e.to_string())?;
            if chunk.len() < nfft {
                break;
            }
            let res = compute_ltsa_columns(
                &chunk,
                sr as f64,
                &LtsaConfig {
                    tave_sec: tave,
                    nfft,
                    window: WindowKind::TritonHanning,
                    detrend_mean: true,
                },
                &cal,
                src.meta.sample_repr,
            )
            .map_err(|e| e.to_string())?;
            file_nfreq = res.nfreq;
            file_cols += res.ntime;
            for &db in &res.data_db_f32 {
                all_i8.push(db.round().clamp(-127.0, 127.0) as i8);
                all_f32.push(db);
            }
            cursor = cursor.saturating_add(chunk.len() as u64);
        }
        let res_ntime = file_cols;
        let _ = file_nfreq;

        let dt = match src.meta.start_utc {
            Some(dt) => dt,
            None => {
                eprintln!(
                    "[WARN] '{}' has no embedded start time; LTSA directory entry uses current UTC (not recording time)",
                    path.display()
                );
                chrono::Utc::now()
            }
        };
        let fname = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "audio".into());

        all_dir.push(LtsaDirectoryEntry {
            year: (dt.year() - 2000).clamp(0, 255) as u8,
            month: dt.month() as u8,
            day: dt.day() as u8,
            hour: dt.hour() as u8,
            minute: dt.minute() as u8,
            second: dt.second() as u8,
            ticks_ms: (dt.timestamp_subsec_millis()).min(999) as u16,
            byte_loc: 0,
            nave: u32::try_from(res_ntime)
                .map_err(|_| "LTSA column count exceeds u32".to_string())?,
            rfile_id: (idx + 1) as u32,
            filename: fname,
        });
    }

    let sr = ref_sr.ok_or("no audio files were processed")?;
    let nfreq = nfft / 2 + 1;
    let total_cols: u64 = all_dir.iter().map(|d| d.nave as u64).sum();
    let nfft_u32 = u32::try_from(nfft).map_err(|_| format!("--nfft {} is too large", nfft))?;
    let channel_u16 =
        u16::try_from(channel + 1).map_err(|_| format!("channel {} is too large", channel))?;

    ensure_parent_dir(output)?;
    if ext == "ltsa64" {
        let ltsa64 = Ltsa64File {
            header: Ltsa64Header {
                tave_sec: tave,
                dfreq_hz: sr as f64 / nfft as f64,
                sample_rate: sr,
                nfft: nfft_u32,
                nfreq: nfreq as u32,
                channel: channel_u16,
                total_cols,
            },
            directory: all_dir,
            data_db_f32: all_f32,
        };
        ltsa64.write(output).map_err(|e| e.to_string())?;
        println!(
            "Wrote lossless LTSA64 ({} cols x {} bins) -> {}",
            total_cols,
            nfreq,
            output.display()
        );
    } else {
        let ltsa_v4 = LtsaFile {
            header: LtsaHeader {
                version: 4,
                dir_start_pos: 65, // 1-based, as Triton writes it
                data_start_pos: 0,
                tave_sec: tave as f32,
                dfreq_hz: (sr as f64 / nfft as f64) as f32,
                sample_rate: sr,
                nfft: nfft_u32,
                nrftot: all_dir.len() as u32,
                nxwav: u16::try_from(files.len()).map_err(|_| {
                    "too many files for Triton .ltsa v4 (nxwav is u16); use .ltsa64".to_string()
                })?,
                channel: u8::try_from(channel_u16).map_err(|_| {
                    "channel too large for Triton .ltsa v4 (u8); use .ltsa64".to_string()
                })?,
            },
            directory: all_dir,
            data_db_i8: all_i8,
        };
        ltsa_v4.write_v4(output).map_err(|e| e.to_string())?;
        println!(
            "Wrote Triton-compatible .ltsa v4 ({} cols x {} bins) -> {}",
            total_cols,
            nfreq,
            output.display()
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_metrics(
    file: &Path,
    channel: usize,
    nfft: usize,
    tf: Option<&Path>,
    medium_arg: MediumArg,
    welch_mode_arg: WelchModeArg,
    max_sec: Option<f64>,
    json_out: Option<&Path>,
    xlsx_out: Option<&Path>,
    pdf_out: Option<&Path>,
    log: &DiagnosticLog,
) -> Result<(), String> {
    let medium = match medium_arg {
        MediumArg::Water => AcousticMedium::Water,
        MediumArg::Air => AcousticMedium::Air,
    };
    let welch_mode = match welch_mode_arg {
        WelchModeArg::Mean => WelchAveraging::Mean,
        WelchModeArg::Median => WelchAveraging::RobustMedian,
    };
    if let Some(ms) = max_sec {
        if !ms.is_finite() || ms <= 0.0 {
            return Err(format!("--max-sec must be finite and > 0, got {}", ms));
        }
    }
    let json_stdout = is_stdout_path(json_out);
    for out in [json_out, xlsx_out, pdf_out].into_iter().flatten() {
        ensure_output_not_input(file, out)?;
    }
    let cal = load_calibration(tf, medium)?;
    let src = Arc::new(UniversalAudioSource::open(file, log).map_err(|e| e.to_string())?);
    if channel >= src.meta.num_channels as usize {
        return Err(format!(
            "Channel {} out of range (file has {} channel(s))",
            channel, src.meta.num_channels
        ));
    }
    let total_frames = bounded_total_frames(&src, max_sec);
    let fs = src.meta.sample_rate as f64;
    let pager = PagedAudioEngine::with_default_budgets(Arc::clone(&src));

    let cfg = SpectrogramConfig {
        nfft,
        overlap_pct: 50.0,
        window: WindowKind::TritonHanning,
        detrend_mean: true,
        window_len: None,
    };
    let (welch_freqs_hz, welch_psd_db) =
        compute_chunked_welch_psd(&src, channel, total_frames, &cfg, &cal, welch_mode)?;
    let df = if welch_freqs_hz.len() > 1 {
        welch_freqs_hz[1] - welch_freqs_hz[0]
    } else {
        1.0
    };
    let welch_integrated_spl_db = 10.0
        * (welch_psd_db
            .iter()
            .map(|&db| 10.0_f64.powf(db / 10.0))
            .sum::<f64>()
            * df)
            .max(1e-300)
            .log10();
    let decidecades = compute_decidecade_bands(&welch_freqs_hz, &welch_psd_db);

    // Bounded O(1) RAM chunked metrics & ecoacoustic summary (exact single-pass for <=1.5M frames)
    let (metrics, eco) = if total_frames <= CLI_CHUNK_FRAMES {
        let samples = pager
            .read_cached_window(channel, 0, total_frames as usize)
            .map_err(|e| e.to_string())?;
        let m = compute_selection_metrics(&samples, fs, &cfg, &cal, src.meta.sample_repr)
            .map_err(|e| e.to_string())?;
        let spec = compute_spectrogram(&samples, fs, &cfg, &cal, src.meta.sample_repr)
            .map_err(|e| e.to_string())?;
        let e = compute_ecoacoustic_indices(&spec, (1000.0, 2000.0), (2000.0, 8000.0), -50.0, 10);
        (m, e)
    } else {
        let mut cursor = 0u64;
        let mut first_metrics = None;
        let mut rms_lin_sum = 0.0_f64;
        let mut peak_db = f64::NEG_INFINITY;
        let mut pk_pk_db = f64::NEG_INFINITY;
        let mut kurt_sum = 0.0_f64;
        let mut aci_sum = 0.0_f64;
        let mut adi_sum = 0.0_f64;
        let mut aei_sum = 0.0_f64;
        let mut bi_sum = 0.0_f64;
        let mut ndsi_sum = 0.0_f64;
        let mut n_chunks = 0.0_f64;
        let mut total_dur = 0.0_f64;
        while cursor < total_frames {
            let take = (total_frames - cursor).min(CLI_CHUNK_FRAMES) as usize;
            if take < cfg.nfft.max(64) {
                break;
            }
            let samples = pager
                .read_cached_window(channel, cursor, take)
                .map_err(|e| e.to_string())?;
            let m = compute_selection_metrics(&samples, fs, &cfg, &cal, src.meta.sample_repr)
                .map_err(|e| e.to_string())?;
            let spec = compute_spectrogram(&samples, fs, &cfg, &cal, src.meta.sample_repr)
                .map_err(|e| e.to_string())?;
            let e =
                compute_ecoacoustic_indices(&spec, (1000.0, 2000.0), (2000.0, 8000.0), -50.0, 10);
            rms_lin_sum += 10.0_f64.powf(m.spl_rms_db / 10.0) * m.duration_sec;
            peak_db = peak_db.max(m.spl_peak_db);
            pk_pk_db = pk_pk_db.max(m.spl_pk_pk_db);
            kurt_sum += m.excess_kurtosis_2_20khz;
            aci_sum += e.aci;
            adi_sum += e.adi;
            aei_sum += e.aei;
            bi_sum += e.bi;
            ndsi_sum += e.ndsi;
            total_dur += m.duration_sec;
            n_chunks += 1.0;
            if first_metrics.is_none() {
                first_metrics = Some(m);
            }
            cursor += take as u64;
        }
        let mut agg = first_metrics.ok_or_else(|| "Audio too short for metrics".to_string())?;
        agg.duration_sec = total_dur;
        agg.spl_rms_db = 10.0 * (rms_lin_sum / total_dur.max(1e-9)).max(1e-300).log10();
        agg.spl_peak_db = peak_db;
        agg.spl_pk_pk_db = pk_pk_db;
        agg.sel_db = agg.spl_rms_db + 10.0 * total_dur.max(1e-9).log10();
        agg.excess_kurtosis_2_20khz = kurt_sum / n_chunks.max(1.0);
        let eco_avg = soniclet_dsp::EcoacousticIndices {
            aci: aci_sum / n_chunks.max(1.0),
            adi: adi_sum / n_chunks.max(1.0),
            aei: aei_sum / n_chunks.max(1.0),
            bi: bi_sum / n_chunks.max(1.0),
            ndsi: ndsi_sum / n_chunks.max(1.0),
        };
        (agg, eco_avg)
    };

    let unit_label = cal.psd_unit_label(src.meta.sample_repr);
    let welch_mode_label = match welch_mode {
        WelchAveraging::Mean => "Mean (Classical Welch)",
        WelchAveraging::RobustMedian => "RobustMedian (Unbiased median / ln(2))",
    };
    if !json_stdout {
        println!("=== Soniclet Acoustic Metrics ({}) ===", unit_label);
        println!("Welch Mode:                 {}", welch_mode_label);
        println!("Analyzed Duration:          {:.2} s", metrics.duration_sec);
        println!("SPL RMS:                    {:.2} dB", metrics.spl_rms_db);
        println!(
            "Welch Integrated SPL:       {:.2} dB",
            welch_integrated_spl_db
        );
        println!("SPL Peak (0-pk):            {:.2} dB", metrics.spl_peak_db);
        println!("SPL Peak-to-Peak:           {:.2} dB", metrics.spl_pk_pk_db);
        println!("SEL (1 s ref):              {:.2} dB", metrics.sel_db);
        println!(
            "Excess Kurtosis (2-20 kHz): {:.2}",
            metrics.excess_kurtosis_2_20khz
        );
        println!("Peak Freq:                  {:.1} Hz", metrics.peak_freq_hz);
        println!(
            "Center Freq:                {:.1} Hz (90% BW: {:.1} Hz)",
            metrics.center_freq_hz, metrics.bw_90_hz
        );
        println!(
            "Ecoacoustic:                ACI={:.2}, ADI={:.3}, AEI={:.3}, BI={:.2}, NDSI={:.3}",
            eco.aci, eco.adi, eco.aei, eco.bi, eco.ndsi
        );
        println!("Decidecade Bands:           {} computed", decidecades.len());
    }

    if let Some(p) = json_out {
        let payload = serde_json::json!({
            "file": file.display().to_string(),
            "units": unit_label,
            "welch_mode": welch_mode,
            "welch_integrated_spl_db": welch_integrated_spl_db,
            "metrics": metrics,
            "ecoacoustic_indices": eco,
            "decidecades": decidecades,
        });
        let text = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("could not serialize metrics JSON: {}", e))?;
        if json_stdout {
            println!("{}", text);
        } else {
            ensure_parent_dir(p)?;
            std::fs::write(p, text)
                .map_err(|e| format!("could not write '{}': {}", p.display(), e))?;
        }
    }

    let bundle = AnalysisReportBundle {
        title: "Acoustic Metrics Analysis".into(),
        source_file: file.display().to_string(),
        container_name: src.meta.container.display_name().into(),
        sample_rate: src.meta.sample_rate,
        num_channels: src.meta.num_channels,
        duration_sec: src.meta.duration_sec,
        is_lossy: src.meta.is_lossy,
        unit_label: unit_label.into(),
        overall_metrics: Some(metrics),
        eco_indices: Some(eco),
        decidecades,
        selections: Vec::new(),
    };

    if let Some(p) = xlsx_out {
        ensure_parent_dir(p)?;
        export_excel_xlsx(&bundle, p).map_err(|e| e.to_string())?;
        if !json_stdout {
            println!("Saved Excel report -> {}", p.display());
        }
    }
    if let Some(p) = pdf_out {
        ensure_parent_dir(p)?;
        export_pdf_report(&bundle, p).map_err(|e| e.to_string())?;
        if !json_stdout {
            println!("Saved PDF report -> {}", p.display());
        }
    }
    Ok(())
}

fn build_cli_rocca_reference_rf() -> RoccaRandomForest {
    let classes = vec![
        "Sousa_plumbea".to_string(),
        "Tursiops_aduncus".to_string(),
        "Stenella_longirostris".to_string(),
        "Delphinus_delphis".to_string(),
    ];
    let centroids: [(f64, f64, f64, f64); 4] = [
        (5500.0, 2800.0, 0.45, 400.0),
        (9500.0, 6200.0, 0.65, 1800.0),
        (13500.0, 7500.0, 0.55, 2800.0),
        (11000.0, 8800.0, 0.75, 3500.0),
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

fn load_cli_params(params_arg: Option<&str>) -> Result<serde_json::Value, String> {
    match params_arg {
        None => Ok(serde_json::Value::Object(serde_json::Map::new())),
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(serde_json::Value::Object(serde_json::Map::new()));
            }
            if trimmed.starts_with('{') {
                serde_json::from_str::<serde_json::Value>(trimmed)
                    .map_err(|e| format!("invalid inline --params JSON: {e}"))
            } else {
                let p = Path::new(trimmed);
                let text = std::fs::read_to_string(p)
                    .map_err(|e| format!("could not read --params file '{}': {e}", p.display()))?;
                serde_json::from_str::<serde_json::Value>(&text)
                    .map_err(|e| format!("invalid JSON in --params file '{}': {e}", p.display()))
            }
        }
    }
}

fn cli_detector_defaults(mode_lc: &str) -> Result<(f64, f64, f64), String> {
    match mode_lc {
        "bled" => Ok((500.0, 4000.0, 6.0)),
        "spice" | "spice_batch" | "spice_click" | "click" => Ok((10_000.0, 90_000.0, 12.0)),
        "click_classifier" | "pamguard_click" | "click_template" | "cti" | "click_train"
        | "chinese_whispers" | "cw_cluster" => Ok((10_000.0, 90_000.0, 14.0)),
        "beaked" => Ok((25_000.0, 80_000.0, 14.0)),
        "nbhf" => Ok((110_000.0, 150_000.0, 14.0)),
        "whistle" | "whistle_moan" | "rocca" => Ok((2000.0, 20_000.0, 6.0)),
        "gpl" => Ok((100.0, 4000.0, 4.0)),
        "airgun" => Ok((10.0, 500.0, 6.0)),
        "fin_whale" | "fin" => Ok((15.0, 30.0, 4.0)),
        "ship" | "vessel" => Ok((20.0, 500.0, 5.0)),
        "fish_chorus" | "fish" => Ok((100.0, 2000.0, 4.0)),
        "sperm_ipi" | "sperm" => Ok((1000.0, 20_000.0, 6.0)),
        "right_whale" | "upsweep" => Ok((50.0, 250.0, 6.0)),
        "xcorr" | "template_match" | "xcorr_blue_bcall" | "xcorr_fish" => Ok((20.0, 4000.0, 8.0)),
        "bearing" | "tdoa_bearing" | "beamformer" | "localize_2d" => Ok((500.0, 10_000.0, 6.0)),
        "reef_snap" | "reef-snap" | "reef" | "shrimp" => Ok((2000.0, 20_000.0, 6.0)),
        "vad" => Ok((50.0, 8000.0, 8.0)),
        "nonlinear_nlp" | "nlp" | "nonlinear" => Ok((150.0, 12_000.0, 8.0)),
        other => Err(format!(
            "Unknown detector mode '{other}'. Supported modes: bled, spice, click_classifier, beaked, nbhf, click_template, cti, chinese_whispers, whistle, rocca, gpl, airgun, fin_whale, ship, fish_chorus, sperm_ipi, right_whale, xcorr, xcorr_blue_bcall, xcorr_fish, bearing, beamformer, reef_snap, vad, nonlinear_nlp"
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_cli_zero_diagnostic(
    mode: &str,
    lo: f64,
    hi: f64,
    snr_db: f64,
    pval: &serde_json::Value,
    sr: f64,
    num_channels: u16,
    peak_db: f64,
    rms_db: f64,
) -> String {
    let m = mode.trim().to_ascii_lowercase();
    let nyq = sr * 0.5;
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
            "{} requires >= 2 audio channels for TDOA/beamforming, but loaded file is mono (1 channel).",
            mode
        );
    }
    let peak_disp = if peak_db.is_finite() { peak_db } else { -120.0 };
    let rms_disp = if rms_db.is_finite() { rms_db } else { -120.0 };
    if rms_disp < -62.0 && peak_disp < -48.0 {
        return format!(
            "Signal RMS ({:.1} dBFS, peak {:.1} dBFS) is below minimum detection floor (-62.0 dBFS / peak -48.0 dBFS). Verify recording gain or signal presence.",
            rms_disp, peak_disp
        );
    }
    if matches!(
        m.as_str(),
        "spice" | "spice_batch" | "spice_click" | "click"
    ) {
        let dbpp = pval
            .get("db_pp_threshold")
            .and_then(|v| v.as_f64())
            .unwrap_or(118.0);
        let snr_eff = pval
            .get("snr_threshold_db")
            .and_then(|v| v.as_f64())
            .unwrap_or(snr_db.max(4.0));
        return format!(
            "0 clicks exceeded threshold (SNR >= {:.1} dB / dBpp >= {:.1}) across [{:.0}-{:.0} Hz] (file Nyquist {:.1} kHz, signal peak ~{:.1} dBFS, RMS ~{:.1} dBFS). Try lowering threshold or widening frequency band.",
            snr_eff,
            dbpp,
            lo,
            hi,
            nyq / 1000.0,
            peak_disp,
            rms_disp
        );
    }
    format!(
        "0 events exceeded threshold (SNR >= {:.1} dB) across [{:.0}-{:.0} Hz] (file Nyquist {:.1} kHz, signal peak ~{:.1} dBFS, RMS ~{:.1} dBFS). Try lowering threshold or widening frequency band.",
        snr_db,
        lo,
        hi,
        nyq / 1000.0,
        peak_disp,
        rms_disp
    )
}

#[allow(clippy::too_many_arguments)]
fn cmd_detect(
    file: &Path,
    mode_raw: &str,
    channel: usize,
    start_sec_opt: Option<f64>,
    end_sec_opt: Option<f64>,
    full_file: bool,
    max_sec: Option<f64>,
    params_arg: Option<&str>,
    shrimp_veto: bool,
    denoise: bool,
    low_hz: Option<f64>,
    high_hz: Option<f64>,
    snr_db: Option<f64>,
    background_window_sec: Option<f64>,
    min_duration_sec: Option<f64>,
    tf: Option<&Path>,
    deployment: &str,
    db_out: Option<&Path>,
    raven_out: Option<&Path>,
    audacity_out: Option<&Path>,
    csv_out: Option<&Path>,
    json_out: Option<&Path>,
    tethys_out: Option<&Path>,
    xlsx_out: Option<&Path>,
    pdf_out: Option<&Path>,
    log: &DiagnosticLog,
) -> Result<(), String> {
    let t0_all = Instant::now();
    let mode_lc = mode_raw.trim().to_ascii_lowercase().replace('-', "_");
    let (def_low, def_high, def_snr) = cli_detector_defaults(&mode_lc)?;
    let pval = load_cli_params(params_arg)?;
    let p_f64 = |key: &str, def: f64| -> f64 {
        pval.get(key)
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite())
            .unwrap_or(def)
    };
    let p_bool =
        |key: &str, def: bool| -> bool { pval.get(key).and_then(|v| v.as_bool()).unwrap_or(def) };
    let p_usize = |key: &str, def: usize| -> usize {
        pval.get(key)
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(def)
    };
    let p_str = |key: &str| -> Option<&str> { pval.get(key).and_then(|v| v.as_str()) };

    if let Some(l) = low_hz {
        if !l.is_finite() || l < 0.0 {
            return Err(format!("--low-hz must be finite and >= 0, got {}", l));
        }
    }
    if let Some(h) = high_hz {
        if !h.is_finite() || h <= 0.0 {
            return Err(format!("--high-hz must be finite and > 0, got {}", h));
        }
    }
    if let (Some(l), Some(h)) = (low_hz, high_hz) {
        if l >= h {
            return Err(format!(
                "--low-hz ({}) must be strictly less than --high-hz ({})",
                l, h
            ));
        }
    }
    if let Some(ss) = start_sec_opt {
        if !ss.is_finite() || ss < 0.0 {
            return Err(format!("--start-sec must be finite and >= 0, got {}", ss));
        }
    }
    if let Some(es) = end_sec_opt {
        if !es.is_finite() || es <= 0.0 {
            return Err(format!("--end-sec must be finite and > 0, got {}", es));
        }
    }
    if let (Some(ss), Some(es)) = (start_sec_opt, end_sec_opt) {
        if ss >= es {
            return Err(format!(
                "--start-sec ({}) must be strictly less than --end-sec ({})",
                ss, es
            ));
        }
    }
    if let Some(ms) = max_sec {
        if !ms.is_finite() || ms <= 0.0 {
            return Err(format!("--max-sec must be finite and > 0, got {}", ms));
        }
    }

    let low_hz = low_hz.unwrap_or(def_low);
    let high_hz = high_hz.unwrap_or(def_high);
    if low_hz >= high_hz {
        return Err(format!(
            "effective band low ({} Hz) must be strictly less than high ({} Hz)",
            low_hz, high_hz
        ));
    }
    let snr_db = snr_db.unwrap_or(def_snr);
    if !snr_db.is_finite() || snr_db < 0.0 {
        return Err(format!("--snr-db must be finite and >= 0, got {}", snr_db));
    }

    let json_stdout = is_stdout_path(json_out);
    for out in [
        db_out,
        raven_out,
        audacity_out,
        csv_out,
        if json_stdout { None } else { json_out },
        tethys_out,
        xlsx_out,
        pdf_out,
    ]
    .into_iter()
    .flatten()
    {
        ensure_output_not_input(file, out)?;
    }

    let cal = load_calibration(tf, AcousticMedium::Water)?;
    let src = Arc::new(UniversalAudioSource::open(file, log).map_err(|e| e.to_string())?);
    let fs = src.meta.sample_rate as f64;
    let nyq = fs * 0.5;
    let duration_sec = src.meta.duration_sec;
    let num_ch = src.meta.num_channels;
    if channel >= num_ch as usize {
        return Err(format!(
            "Channel {} out of range (file has {} channel(s))",
            channel, num_ch
        ));
    }
    let ch = channel;
    let repr = src.meta.sample_repr;
    let pager = PagedAudioEngine::with_default_budgets(Arc::clone(&src));

    let scan_start = if full_file {
        0.0
    } else {
        start_sec_opt.unwrap_or(0.0).clamp(0.0, duration_sec)
    };
    let scan_end = if full_file {
        duration_sec
    } else if let Some(es) = end_sec_opt {
        es.clamp(scan_start, duration_sec)
    } else if let Some(ms) = max_sec {
        (scan_start + ms.max(0.05)).min(duration_sec)
    } else {
        duration_sec
    };
    let start_frame_global = (scan_start * fs).floor() as u64;
    let end_frame_global = ((scan_end * fs).ceil() as u64)
        .min(src.meta.total_frames)
        .max(start_frame_global);

    let lo = low_hz.clamp(1.0, (nyq * 0.95).max(2.0));
    let hi = high_hz.clamp(lo + 1.0, (nyq * 0.99).max(lo + 1.0));
    let ultrasonic_blocked = matches!(
        mode_lc.as_str(),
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
    let max_chunk_sec = (CLI_CHUNK_FRAMES as f64 / fs).clamp(5.0, 60.0);
    let overlap_sec = 0.5_f64.min(max_chunk_sec * 0.15);
    let overlap_frames = ((overlap_sec * fs).round() as u64).min(CLI_CHUNK_FRAMES / 4);
    let step_frames = CLI_CHUNK_FRAMES.saturating_sub(overlap_frames).max(1);

    let start_utc_hour = src
        .meta
        .start_utc
        .map(|dt| dt.hour() as f64 + dt.minute() as f64 / 60.0 + dt.second() as f64 / 3600.0);
    let fs_scale = match repr {
        soniclet_core::SampleRepresentation::RawAdcCounts { bits_per_sample } => {
            (1u64 << bits_per_sample.saturating_sub(1).min(31)) as f64
        }
        soniclet_core::SampleRepresentation::NormalizedFullScale => 1.0,
    };

    let mut cursor = start_frame_global;
    let mut chunks_run = 0usize;
    let mut events: Vec<DetectionEvent> = Vec::new();
    let mut density_histogram: Vec<u32> = vec![0u32; CLI_DENSITY_HISTOGRAM_BINS];
    let mut total_detections_found: usize = 0;
    let mut total_vetoed: usize = 0;
    let mut keep_stride: usize = 1;
    let mut seen_for_stride: usize = 0;
    let mut downsampled_for_display = false;
    let mut last_reef: Option<ReefSnapEcology> = None;
    let mut all_reef_ts: Vec<f64> = Vec::new();
    let mut all_reef_rates: Vec<f64> = Vec::new();
    let mut reef_spl_lin_sum = 0.0_f64;
    let mut reef_kurt_sum = 0.0_f64;
    let mut last_sperm: Option<SpermIpiResult> = None;
    let mut last_fish: Option<FishChorusResult> = None;
    let mut bearings_count = 0usize;
    let mut last_loc: Option<Localization2D> = None;
    let mut max_peak_db = f64::NEG_INFINITY;
    let mut max_rms_db = f64::NEG_INFINITY;
    let mut last_chunk_end_sec = scan_start;

    // Multi-minute O(1)-RAM full-span LTSA accumulation for Ship/Vessel detector:
    // avoids 31s chunk fragmentation and uses an authentic multi-minute ambient baseline!
    if matches!(mode_lc.as_str(), "ship" | "vessel") && end_frame_global > start_frame_global {
        let total_span = (end_frame_global - start_frame_global) as f64 / fs;
        let tave_sec = if total_span >= 180.0 {
            5.0
        } else {
            (total_span / 40.0).clamp(0.5, 5.0)
        };
        let slice_frames = ((tave_sec * fs).round() as usize).clamp(256, CLI_CHUNK_FRAMES as usize);
        let dec_factor = if fs > 8_000.0 {
            ((fs / 8_000.0).floor() as usize).clamp(2, 32)
        } else {
            1
        };
        let eff_sr = fs / dec_factor as f64;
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
        let mut ltsa_freqs: Vec<f64> = Vec::new();
        let mut ltsa_times: Vec<f64> = Vec::new();
        let mut ltsa_data: Vec<f32> = Vec::new();
        let mut s_cur = start_frame_global;
        while s_cur < end_frame_global {
            let take = (end_frame_global - s_cur).min(slice_frames as u64) as usize;
            if take < 256 {
                break;
            }
            let t_off = s_cur as f64 / fs;
            let raw = pager
                .read_cached_window(ch, s_cur, take)
                .map_err(|e| e.to_string())?;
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
            if pk_db > max_peak_db {
                max_peak_db = pk_db;
            }
            if rm_db > max_rms_db {
                max_rms_db = rm_db;
            }

            let (lf_slice, lf_sr) = if dec_factor > 1 {
                match decimate_signal(&raw, fs, dec_factor) {
                    Ok((dec, nsr)) if dec.len() >= 256 => (dec, nsr),
                    _ => (raw, fs),
                }
            } else {
                (raw, fs)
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
                &cal,
                repr,
                WelchAveraging::Mean,
            ) {
                if ltsa_freqs.is_empty() {
                    ltsa_freqs = w.freqs_hz.clone();
                }
                if w.psd_db.len() == ltsa_freqs.len() {
                    ltsa_times.push(t_off + 0.5 * (take as f64 / fs));
                    for &db in &w.psd_db {
                        ltsa_data.push(if db.is_finite() { db as f32 } else { -120.0 });
                    }
                }
            }
            chunks_run += 1;
            last_chunk_end_sec = (s_cur + take as u64) as f64 / fs;
            s_cur = s_cur.saturating_add(take as u64);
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
            let min_dur = min_duration_sec
                .unwrap_or_else(|| p_f64("min_duration_sec", default_min_dur))
                .max(2.0);
            let bg_win =
                background_window_sec.unwrap_or_else(|| (total_span * 2.0).clamp(60.0, 3600.0));
            let ship_events = run_ship_detector(
                &full_ltsa,
                &ShipDetectorConfig {
                    low_freq_hz: lo.min(400.0),
                    high_freq_hz: hi.min(eff_sr * 0.45).max(lo.min(400.0) + 50.0),
                    snr_threshold_db: snr_db.max(1.0),
                    min_duration_sec: min_dur,
                    background_window_sec: bg_win,
                    ..ShipDetectorConfig::default()
                },
            );
            for ev in ship_events {
                total_detections_found += 1;
                let bin = ((ev.start_sec / duration_sec.max(1e-6))
                    * CLI_DENSITY_HISTOGRAM_BINS as f64)
                    .floor()
                    .clamp(0.0, (CLI_DENSITY_HISTOGRAM_BINS - 1) as f64)
                    as usize;
                density_histogram[bin] = density_histogram[bin].saturating_add(1);
                events.push(ev);
            }
        }
        cursor = end_frame_global;
    }

    while cursor < end_frame_global {
        let take = (end_frame_global - cursor).min(CLI_CHUNK_FRAMES) as usize;
        if take < 64 {
            break;
        }
        let t_off = cursor as f64 / fs;
        let mut samples = pager
            .read_cached_window(ch, cursor, take)
            .map_err(|e| e.to_string())?;
        let is_click_detector_mode = matches!(
            mode_lc.as_str(),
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
        let mut shrimp_veto_intervals: Vec<(f64, f64)> = Vec::new();
        let mut tilt_filter: Option<CavitationTiltFilter> = None;
        if shrimp_veto && samples.len() >= 64 {
            let vres = detect_and_mask_impulses(&samples, fs, &VetoConfig::default());
            total_vetoed += vres.impulses_blanked;
            shrimp_veto_intervals = vres.blanked_intervals_sec;
            if !is_click_detector_mode {
                samples = vres.cleaned_samples;
            } else {
                tilt_filter = Some(CavitationTiltFilter::new(&samples, fs));
            }
        }
        if denoise && samples.len() >= 128 {
            let dcfg = DenoiseConfig {
                nfft: 1024.min(samples.len().next_power_of_two() / 2).max(64),
                oversubtraction: 1.5,
                ..DenoiseConfig::default()
            };
            samples = spectral_gate_wiener(&samples, fs, &dcfg);
        }

        let dur_sec = (samples.len() as f64 / fs).max(0.01);
        last_chunk_end_sec = (t_off + dur_sec).min(scan_end);
        chunks_run += 1;

        let mut peak_abs = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for &s in &samples {
            let a = s.abs();
            if a > peak_abs {
                peak_abs = a;
            }
            sum_sq += s * s;
        }
        let rms = (sum_sq / samples.len().max(1) as f64).sqrt();
        let chunk_peak_db = 20.0 * (peak_abs / fs_scale).max(1e-6).log10();
        let chunk_rms_db = 20.0 * (rms / fs_scale).max(1e-6).log10();
        max_peak_db = max_peak_db.max(chunk_peak_db);
        max_rms_db = max_rms_db.max(chunk_rms_db);

        let spec_cfg = SpectrogramConfig {
            nfft: 1024.min(samples.len().max(64)),
            overlap_pct: 50.0,
            window: WindowKind::TritonHanning,
            detrend_mean: true,
            window_len: None,
        };

        let mut chunk_events: Vec<DetectionEvent> = Vec::new();
        let below_noise_floor = chunk_rms_db < -62.0 && chunk_peak_db < -48.0;
        let is_scale_invariant_detector = matches!(
            mode_lc.as_str(),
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

        if !(below_noise_floor && is_scale_invariant_detector) {
            match mode_lc.as_str() {
                "bled" => {
                    let spec = compute_spectrogram(&samples, fs, &spec_cfg, &cal, repr)
                        .map_err(|e| e.to_string())?;
                    let b_snr = p_f64("snr_threshold_db", snr_db).max(1.0);
                    chunk_events = run_bled(
                        &spec,
                        &BledConfig {
                            low_freq_hz: lo,
                            high_freq_hz: hi,
                            snr_threshold_db: b_snr,
                            background_window_sec: background_window_sec
                                .unwrap_or_else(|| p_f64("background_window_sec", 10.0))
                                .max(0.5),
                            min_duration_sec: min_duration_sec
                                .unwrap_or_else(|| p_f64("min_duration_sec", 0.05))
                                .max(0.01),
                            max_duration_sec: p_f64("max_duration_sec", 30.0).max(0.1),
                            merge_gap_sec: p_f64("merge_gap_sec", 0.15).max(0.0),
                            ..BledConfig::default()
                        },
                    );
                }
                "spice" | "spice_batch" | "spice_click" | "click" => {
                    if !ultrasonic_blocked {
                        let thresh_mode = match p_str("threshold_mode") {
                            Some("db_pp") | Some("dbpp") => SpiceThresholdMode::DbPp,
                            _ => SpiceThresholdMode::SnrDb,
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
                            filter_order: p_usize("filter_order", 5).clamp(1, 10),
                            ts_win_samples: p_usize("ts_win_samples", 200).clamp(32, 1024),
                            ..SpiceBatchConfig::default()
                        };
                        let mut bout = run_spice_batch_detector(&samples, fs, &cal, repr, &scfg)
                            .map_err(|e| e.to_string())?;
                        if !shrimp_veto_intervals.is_empty() || tilt_filter.is_some() {
                            let before_n = bout.clicks.len();
                            bout.clicks.retain(|c| {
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
                            let dropped = before_n.saturating_sub(bout.clicks.len());
                            if dropped > total_vetoed {
                                total_vetoed = dropped;
                            }
                        }
                        chunk_events = bout.clicks.into_iter().map(|c| c.event).collect();
                    }
                }
                "click_classifier" | "pamguard_click" | "nbhf" | "beaked" => {
                    let nyq_ok = !ultrasonic_blocked
                        && !((mode_lc == "nbhf" && nyq < 110_000.0)
                            || (mode_lc == "beaked" && nyq < 25_000.0));
                    if nyq_ok {
                        let preset = if mode_lc == "nbhf" {
                            PamGuardClickPreset::NbhfPorpoiseKogia
                        } else if mode_lc == "beaked" {
                            PamGuardClickPreset::BeakedWhaleSweep
                        } else {
                            PamGuardClickPreset::Delphinid
                        };
                        let mut clicks = run_spice_click_detector(
                            &samples,
                            fs,
                            &SpiceClickConfig {
                                low_freq_hz: lo,
                                high_freq_hz: hi,
                                tkeo_mad_multiplier: snr_db.max(4.0),
                                min_ici_ms: if mode_lc == "nbhf" { 2.0 } else { 5.0 },
                                ..SpiceClickConfig::default()
                            },
                        )
                        .map_err(|e| e.to_string())?;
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
                        let mut cls = classify_clicks_pamguard(&samples, fs, &clicks, preset);
                        let _ = identify_click_trains(&mut cls, 250.0, 0.35, 3);
                        for cc in cls
                            .into_iter()
                            .filter(|cc| cc.species_class != "Unclassified_Click")
                        {
                            chunk_events.push(DetectionEvent {
                                start_sec: (cc.click.peak_time_sec - 0.002).max(0.0),
                                end_sec: cc.click.peak_time_sec + 0.002,
                                low_freq_hz: cc.click.event.low_freq_hz,
                                high_freq_hz: cc.click.event.high_freq_hz,
                                peak_freq_hz: Some(cc.click.peak_freq_hz),
                                snr_db: cc.click.event.snr_db,
                                confidence: cc.click.event.confidence.clamp(0.0, 1.0),
                                label: cc.species_class,
                                detector: "PAMGuard_ClickClassifier".into(),
                                notes: format!(
                                    "T/C {:.1} dB, Sweep {:.2} kHz/ms",
                                    cc.test_control_ratio_db, cc.sweep_rate_khz_per_ms
                                ),
                            });
                        }
                    }
                }
                "click_template" => {
                    if !ultrasonic_blocked {
                        let mut clicks = run_spice_click_detector(
                            &samples,
                            fs,
                            &SpiceClickConfig {
                                low_freq_hz: lo,
                                high_freq_hz: hi,
                                tkeo_mad_multiplier: snr_db.max(4.0),
                                ..SpiceClickConfig::default()
                            },
                        )
                        .map_err(|e| e.to_string())?;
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
                        let cls = classify_clicks_pamguard(
                            &samples,
                            fs,
                            &clicks,
                            PamGuardClickPreset::Delphinid,
                        );
                        if cls.len() >= 2 {
                            if let Some(best) = cls.iter().max_by(|a, b| {
                                a.click.event.snr_db.total_cmp(&b.click.event.snr_db)
                            }) {
                                if best.click.event.snr_db >= 8.0 {
                                    let tpl: Vec<f64> =
                                        best.waveform_snippet.iter().map(|&v| v as f64).collect();
                                    let min_corr = (snr_db / 12.0).clamp(0.55, 0.78);
                                    let mut matched = Vec::new();
                                    for cc in &cls {
                                        let wf: Vec<f64> =
                                            cc.waveform_snippet.iter().map(|&v| v as f64).collect();
                                        let corr = match_click_waveform_template(&wf, &tpl);
                                        if corr >= min_corr {
                                            matched.push(DetectionEvent {
                                                start_sec: (cc.click.peak_time_sec - 0.002)
                                                    .max(0.0),
                                                end_sec: cc.click.peak_time_sec + 0.002,
                                                low_freq_hz: lo,
                                                high_freq_hz: hi,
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
                                    // Never emit a single isolated self-matched noise spike
                                    if matched.len() >= 2 {
                                        chunk_events = matched;
                                    }
                                }
                            }
                        }
                    }
                }
                "cti" | "click_train" => {
                    if !ultrasonic_blocked {
                        let mut clicks = run_spice_click_detector(
                            &samples,
                            fs,
                            &SpiceClickConfig {
                                low_freq_hz: lo,
                                high_freq_hz: hi,
                                tkeo_mad_multiplier: snr_db.max(4.0),
                                ..SpiceClickConfig::default()
                            },
                        )
                        .map_err(|e| e.to_string())?;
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
                        let mut cls = classify_clicks_pamguard(
                            &samples,
                            fs,
                            &clicks,
                            PamGuardClickPreset::Delphinid,
                        );
                        let n_trains = identify_click_trains(&mut cls, 250.0, 0.35, 3);
                        for tid in 1..=n_trains {
                            let members: Vec<&ClassifiedClick> =
                                cls.iter().filter(|c| c.train_id == Some(tid)).collect();
                            if let (Some(first), Some(last)) = (members.first(), members.last()) {
                                let mean_f =
                                    members.iter().map(|c| c.click.peak_freq_hz).sum::<f64>()
                                        / members.len() as f64;
                                chunk_events.push(DetectionEvent {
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
                                    notes: format!("{} clicks", members.len()),
                                });
                            }
                        }
                    }
                }
                "chinese_whispers" | "cw_cluster" => {
                    if !ultrasonic_blocked {
                        let mut clicks = run_spice_click_detector(
                            &samples,
                            fs,
                            &SpiceClickConfig {
                                low_freq_hz: lo,
                                high_freq_hz: hi,
                                tkeo_mad_multiplier: snr_db.max(4.0),
                                ..SpiceClickConfig::default()
                            },
                        )
                        .map_err(|e| e.to_string())?;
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
                        let mut cls = classify_clicks_pamguard(
                            &samples,
                            fs,
                            &clicks,
                            PamGuardClickPreset::Delphinid,
                        );
                        if cls.len() > 300 {
                            cls.sort_by(|a, b| {
                                b.click.event.snr_db.total_cmp(&a.click.event.snr_db)
                            });
                            cls.truncate(300);
                            cls.sort_by(|a, b| {
                                a.click.peak_time_sec.total_cmp(&b.click.peak_time_sec)
                            });
                        }
                        let cap = cls.len();
                        let n_clusters = chinese_whispers_cluster_clicks(&mut cls[..cap], 0.75, 12);
                        for cid in 0..n_clusters {
                            let members: Vec<&ClassifiedClick> = cls[..cap]
                                .iter()
                                .filter(|c| c.cluster_id == Some(cid))
                                .collect();
                            // Require >= 3 clicks for a valid odontocete click cluster (reject singletons/noise)
                            if members.len() < 3 {
                                continue;
                            }
                            if let (Some(first), Some(last)) = (members.first(), members.last()) {
                                let mean_f =
                                    members.iter().map(|c| c.click.peak_freq_hz).sum::<f64>()
                                        / members.len() as f64;
                                chunk_events.push(DetectionEvent {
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
                    }
                }
                "whistle" | "whistle_moan" | "rocca" => {
                    let spec = compute_spectrogram(&samples, fs, &spec_cfg, &cal, repr)
                        .map_err(|e| e.to_string())?;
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
                    if mode_lc == "rocca" {
                        let rf = build_cli_rocca_reference_rf();
                        let feats: Vec<RoccaFeatures> =
                            contours.iter().map(extract_rocca_50_features).collect();
                        let _ = classify_encounter(&rf, &contours);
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
                        }
                    }
                    chunk_events = evs;
                }
                "gpl" => {
                    let spec = compute_spectrogram(&samples, fs, &spec_cfg, &cal, repr)
                        .map_err(|e| e.to_string())?;
                    chunk_events = run_gpl_detector(
                        &spec,
                        &GplConfig {
                            low_freq_hz: lo,
                            high_freq_hz: hi,
                            threshold_multiplier: snr_db.max(2.0),
                            ..GplConfig::default()
                        },
                    );
                }
                "airgun" => {
                    chunk_events = run_airgun_detector(
                        &samples,
                        fs,
                        &AirgunConfig {
                            low_freq_hz: lo,
                            high_freq_hz: hi,
                            mad_multiplier: snr_db.max(3.0),
                            ..AirgunConfig::default()
                        },
                    )
                    .map_err(|e| e.to_string())?;
                }
                "fin_whale" | "fin" => {
                    let (lf_samples, lf_sr) = if fs > 4000.0 {
                        let factor = ((fs / 2000.0).floor() as usize).clamp(2, 64);
                        match decimate_signal(&samples, fs, factor) {
                            Ok((dec, new_sr)) if dec.len() >= 256 => (dec, new_sr),
                            _ => (samples.clone(), fs),
                        }
                    } else {
                        (samples.clone(), fs)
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
                        &cal,
                        repr,
                    )
                    .map_err(|e| e.to_string())?;
                    let res = run_fin_whale_index(
                        &ltsa,
                        &FinWhaleConfig {
                            threshold_db: snr_db.max(1.0),
                            min_bout_sec: (dur_sec * 0.15).clamp(1.0, 15.0),
                            ..FinWhaleConfig::default()
                        },
                    );
                    chunk_events = res.bouts;
                }
                "ship" | "vessel" => {
                    let (lf_samples, lf_sr) = if fs > 4000.0 {
                        let factor = ((fs / 2000.0).floor() as usize).clamp(2, 64);
                        match decimate_signal(&samples, fs, factor) {
                            Ok((dec, new_sr)) if dec.len() >= 256 => (dec, new_sr),
                            _ => (samples.clone(), fs),
                        }
                    } else {
                        (samples.clone(), fs)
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
                        &cal,
                        repr,
                    )
                    .map_err(|e| e.to_string())?;
                    let min_dur = min_duration_sec
                        .unwrap_or_else(|| p_f64("min_duration_sec", 10.0))
                        .max(2.0);
                    chunk_events = run_ship_detector(
                        &ltsa,
                        &ShipDetectorConfig {
                            low_freq_hz: lo.min(400.0),
                            high_freq_hz: hi.min(lf_sr * 0.45).max(lo.min(400.0) + 50.0),
                            snr_threshold_db: snr_db.max(1.0),
                            min_duration_sec: min_dur,
                            background_window_sec: background_window_sec
                                .unwrap_or_else(|| (dur_sec * 2.0).clamp(30.0, 3600.0)),
                            ..ShipDetectorConfig::default()
                        },
                    );
                }
                "fish_chorus" | "fish" => {
                    let fc = run_fish_chorus_detector(
                        &samples,
                        fs,
                        &FishChorusConfig {
                            low_freq_hz: lo,
                            high_freq_hz: hi,
                            snr_threshold_db: snr_db.max(2.0),
                            ..FishChorusConfig::default()
                        },
                    );
                    chunk_events = fc.events.clone();
                    last_fish = Some(fc);
                }
                "sperm_ipi" | "sperm" => {
                    if nyq >= 1200.0 {
                        let s_hi = hi.min(nyq * 0.95);
                        let s_lo = lo.max(500.0).min(s_hi * 0.8);
                        let clicks = run_spice_click_detector(
                            &samples,
                            fs,
                            &SpiceClickConfig {
                                low_freq_hz: s_lo,
                                high_freq_hz: s_hi,
                                tkeo_mad_multiplier: snr_db.max(4.0),
                                min_ici_ms: 25.0,
                                ..SpiceClickConfig::default()
                            },
                        )
                        .map_err(|e| e.to_string())?;
                        let win_samps = ((0.025 * fs).round() as usize).max(64);
                        let mut snippets = Vec::new();
                        for c in &clicks {
                            let center = (c.peak_time_sec * fs).round() as usize;
                            let s0 = center.saturating_sub(win_samps / 8);
                            let s1 = (s0 + win_samps).min(samples.len());
                            if s1 > s0 + 32 {
                                snippets.push(samples[s0..s1].to_vec());
                            }
                        }
                        if let Some(ipi) = estimate_sperm_whale_ipi(&snippets, fs) {
                            let note = format!(
                                "IPI={:.2} ms -> BodyLen={:.1} m ({} clicks, conf {:.0}%)",
                                ipi.ipi_ms,
                                ipi.body_length_m,
                                ipi.click_count,
                                ipi.confidence * 100.0
                            );
                            for c in &clicks {
                                chunk_events.push(DetectionEvent {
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
                            last_sperm = Some(ipi);
                        }
                    }
                }
                "right_whale" | "upsweep" => {
                    let (lf_samples, lf_sr) = if fs > 4000.0 {
                        let factor = ((fs / 2000.0).floor() as usize).clamp(2, 64);
                        match decimate_signal(&samples, fs, factor) {
                            Ok((dec, new_sr)) if dec.len() >= 256 => (dec, new_sr),
                            _ => (samples.clone(), fs),
                        }
                    } else {
                        (samples.clone(), fs)
                    };
                    let min_sc = (snr_db / 18.0).clamp(0.25, 0.75);
                    chunk_events = run_right_whale_upsweep_detector(&lf_samples, lf_sr, min_sc);
                }
                "xcorr" | "template_match" | "xcorr_blue_bcall" | "xcorr_fish" => {
                    let (xc_samples, xc_sr, xc_cfg) =
                        if mode_lc == "xcorr_blue_bcall" && fs > 4000.0 {
                            let factor = ((fs / 1000.0).floor() as usize).clamp(2, 96);
                            match decimate_signal(&samples, fs, factor) {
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
                                _ => (samples.clone(), fs, spec_cfg),
                            }
                        } else {
                            (samples.clone(), fs, spec_cfg)
                        };
                    let spec = compute_spectrogram(&xc_samples, xc_sr, &xc_cfg, &cal, repr)
                        .map_err(|e| e.to_string())?;
                    let dt = if spec.times_sec.len() > 1 {
                        (spec.times_sec[1] - spec.times_sec[0]).max(0.005)
                    } else {
                        0.05
                    };
                    let min_score = if mode_lc == "xcorr_fish" {
                        (snr_db / 18.0).clamp(0.35, 0.85)
                    } else {
                        (snr_db / 15.0).clamp(0.45, 0.92)
                    };
                    let preset_tpl = if mode_lc == "xcorr_blue_bcall" {
                        generate_blue_whale_bcall_template(&spec.freqs_hz, dt)
                            .map(|(k, c, b, t)| (k, c, b, t, "BlueWhale_BCall"))
                    } else if mode_lc == "xcorr_fish" {
                        generate_fish_chorus_template(&spec.freqs_hz, dt)
                            .map(|(k, c, b, t)| (k, c, b, t, "Fish_Chorus_XCorr"))
                    } else {
                        None
                    };
                    if let Some((k_lo, tpl_cols, tpl_bins, tpl, lbl)) = preset_tpl {
                        let min_sep = if mode_lc == "xcorr_blue_bcall" {
                            4.0
                        } else if mode_lc == "xcorr_fish" {
                            0.5
                        } else {
                            0.25
                        };
                        chunk_events = run_template_match(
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
                                chunk_events = run_template_match(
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
                }
                "bearing" | "tdoa_bearing" => {
                    if num_ch >= 2 {
                        let ch1 = pager
                            .read_cached_window(1, cursor, take)
                            .map_err(|e| e.to_string())?;
                        let step = ((0.5 * fs).round() as usize).max(256);
                        let len = samples.len().min(ch1.len());
                        let mut pos = 0usize;
                        while pos + step <= len {
                            if let Some(b) = estimate_tdoa_bearing(
                                &samples[pos..pos + step],
                                &ch1[pos..pos + step],
                                fs,
                                1.5,
                                1500.0,
                            ) {
                                bearings_count += 1;
                                if b.correlation_peak >= 0.15 {
                                    let t_rel = pos as f64 / fs;
                                    chunk_events.push(DetectionEvent {
                                        start_sec: t_rel,
                                        end_sec: t_rel + (step as f64 / fs),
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
                    }
                }
                "beamformer" | "localize_2d" => {
                    if num_ch >= 2 {
                        let mut ch_bufs: Vec<Vec<f64>> = vec![samples.clone()];
                        for c_idx in 1..(num_ch as usize).min(4) {
                            let s_c = pager
                                .read_cached_window(c_idx, cursor, take)
                                .map_err(|e| e.to_string())?;
                            ch_bufs.push(s_c);
                        }
                        let min_len = ch_bufs.iter().map(|v| v.len()).min().unwrap_or(0);
                        let slices: Vec<&[f64]> = ch_bufs.iter().map(|v| &v[..min_len]).collect();
                        let spacing_m = 1.5;
                        let hydro_x: Vec<f64> =
                            (0..slices.len()).map(|i| i as f64 * spacing_m).collect();
                        let scan = beamform_scan_response(&slices, fs, &hydro_x, 1500.0, 5.0);
                        let mut scan_dbs: Vec<f64> =
                            scan.iter().map(|s| s.1).filter(|v| v.is_finite()).collect();
                        scan_dbs.sort_by(|a, b| a.total_cmp(b));
                        let median_scan_db =
                            scan_dbs.get(scan_dbs.len() / 2).copied().unwrap_or(0.0);
                        if ch_bufs.len() >= 3 {
                            let mut tdoas = Vec::new();
                            for c_idx in 1..ch_bufs.len() {
                                if let Some(b) = estimate_tdoa_bearing(
                                    slices[0],
                                    slices[c_idx],
                                    fs,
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
                                last_loc = localize_2d_tdoa(&coords, &tdoas, 1500.0);
                            }
                        }
                        if let Some((best_deg, best_db)) = scan.iter().copied().max_by(|a, b| {
                            a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                        }) {
                            if best_db.is_finite() && (best_db - median_scan_db) >= 2.0 {
                                bearings_count += 1;
                                chunk_events.push(DetectionEvent {
                                    start_sec: 0.0,
                                    end_sec: dur_sec.min(5.0),
                                    low_freq_hz: lo,
                                    high_freq_hz: hi,
                                    peak_freq_hz: Some(0.5 * (lo + hi)),
                                    snr_db: best_db,
                                    confidence: 0.9,
                                    label: format!("Beamformer_{:.0}deg", best_deg),
                                    detector: "Beamformer_2D".into(),
                                    notes: format!(
                                        "Peak {:.0} deg ({:.1} dB, gain {:.1} dB, {}ch)",
                                        best_deg,
                                        best_db,
                                        best_db - median_scan_db,
                                        slices.len()
                                    ),
                                });
                            }
                        }
                    }
                }
                "reef_snap" | "reef" | "shrimp" => {
                    let win_sec =
                        background_window_sec.unwrap_or_else(|| (dur_sec / 12.0).clamp(1.0, 10.0));
                    let chunk_utc = start_utc_hour.map(|h| (h + t_off / 3600.0) % 24.0);
                    let eco = compute_reef_snap_ecology(
                        &samples,
                        fs,
                        chunk_utc,
                        win_sec,
                        &VetoConfig::default(),
                    );
                    for (&ts, &rate) in eco
                        .timestamps_sec
                        .iter()
                        .zip(eco.snaps_per_min_series.iter())
                    {
                        all_reef_ts.push(ts + t_off);
                        all_reef_rates.push(rate);
                        if rate > 0.0 {
                            chunk_events.push(DetectionEvent {
                                start_sec: ts,
                                end_sec: (ts + win_sec).min(dur_sec),
                                low_freq_hz: 2000.0_f64.min(nyq * 0.8),
                                high_freq_hz: 20_000.0_f64.min(nyq * 0.98),
                                peak_freq_hz: Some(5000.0_f64.min(nyq * 0.9)),
                                snr_db: if eco.reef_spl_2_20khz_db.is_finite() {
                                    eco.reef_spl_2_20khz_db
                                } else {
                                    0.0
                                },
                                confidence: (rate / 300.0).clamp(0.1, 1.0),
                                label: format!("ReefSnap_{:.0}/m", rate),
                                detector: "ReefSnapEcology".into(),
                                notes: format!("{:.1} snaps/min", rate),
                            });
                        }
                    }
                    reef_spl_lin_sum += 10.0_f64.powf(eco.reef_spl_2_20khz_db / 10.0);
                    reef_kurt_sum += eco.excess_kurtosis_2_20khz;
                    last_reef = Some(eco);
                }
                "vad" => {
                    chunk_events = run_vad_segmenter(
                        &samples,
                        fs,
                        &VadConfig {
                            threshold_db: snr_db.max(2.0),
                            min_duration_sec: min_duration_sec
                                .unwrap_or_else(|| VadConfig::default().min_duration_sec),
                            ..Default::default()
                        },
                    );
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
                    chunk_events = run_nonlinear_detector(&norm, fs, &nlp_cfg).detections;
                }
                _ => unreachable!("validated by cli_detector_defaults"),
            }
        }

        // Shift timestamps, apply overlap boundary deduplication, update 500-bin density histogram,
        // and apply progressive uniform temporal-stratified downsampling (cap 20,000 display events)
        let hist_denom = duration_sec.max(1e-6);
        for mut ev in chunk_events {
            ev.start_sec += t_off;
            ev.end_sec += t_off;
            let is_click = (ev.end_sec - ev.start_sec) < 0.02;
            let is_dup = events.iter().rev().take(256).any(|p| {
                if is_click {
                    (p.start_sec - ev.start_sec).abs() < 0.002
                } else {
                    p.label == ev.label
                        && (p.start_sec - ev.start_sec).abs() < 0.15
                        && (p.end_sec - ev.end_sec).abs() < 0.25
                }
            });
            if !is_dup {
                total_detections_found += 1;
                let bin = ((ev.start_sec / hist_denom) * CLI_DENSITY_HISTOGRAM_BINS as f64)
                    .floor()
                    .clamp(0.0, (CLI_DENSITY_HISTOGRAM_BINS - 1) as f64)
                    as usize;
                density_histogram[bin] = density_histogram[bin].saturating_add(1);

                let accept = seen_for_stride.is_multiple_of(keep_stride);
                seen_for_stride += 1;
                if accept {
                    events.push(ev);
                    if events.len() >= CLI_MAX_DISPLAY_DETECTIONS {
                        let mut write = 0usize;
                        for read in (0..events.len()).step_by(2) {
                            events.swap(write, read);
                            write += 1;
                        }
                        events.truncate(write);
                        keep_stride = keep_stride.saturating_mul(2);
                        downsampled_for_display = true;
                    }
                }
            }
        }

        if cursor + take as u64 >= end_frame_global {
            break;
        }
        cursor += step_frames;
    }

    if let Some(ref mut eco) = last_reef {
        if chunks_run > 1 {
            eco.mean_snaps_per_min = if all_reef_rates.is_empty() {
                0.0
            } else {
                all_reef_rates.iter().sum::<f64>() / all_reef_rates.len() as f64
            };
            eco.reef_spl_2_20khz_db =
                10.0 * (reef_spl_lin_sum / chunks_run as f64).max(1e-300).log10();
            eco.excess_kurtosis_2_20khz = reef_kurt_sum / chunks_run as f64;
            eco.timestamps_sec = all_reef_ts;
            eco.snaps_per_min_series = all_reef_rates;
        }
    }

    let compute_ms = t0_all.elapsed().as_secs_f64() * 1000.0;
    let scanned_end_sec = if chunks_run == 0 {
        scan_start
    } else {
        last_chunk_end_sec.min(scan_end)
    };
    let diagnostic_note = if events.is_empty() {
        Some(build_cli_zero_diagnostic(
            &mode_lc,
            low_hz,
            high_hz,
            snr_db,
            &pval,
            fs,
            num_ch,
            max_peak_db,
            max_rms_db,
        ))
    } else {
        None
    };
    let summary = if downsampled_for_display {
        format!(
            "{} scan ({} chunk{}: {:.2}-{:.2}s): {} detections found (displaying {} uniformly stratified across 100% of file) in {:.1} ms",
            mode_lc,
            chunks_run,
            if chunks_run == 1 { "" } else { "s" },
            scan_start,
            scanned_end_sec,
            total_detections_found,
            events.len(),
            compute_ms
        )
    } else {
        format!(
            "{} scan ({} chunk{}: {:.2}-{:.2}s): {} detections in {:.1} ms",
            mode_lc,
            chunks_run,
            if chunks_run == 1 { "" } else { "s" },
            scan_start,
            scanned_end_sec,
            total_detections_found,
            compute_ms
        )
    };

    let channel_1based =
        u16::try_from(ch + 1).map_err(|_| format!("channel {} is too large", ch))?;
    let src_name = file.display().to_string();
    let records: Vec<SelectionRecord> = events
        .iter()
        .map(|ev| SelectionRecord::from_detection(deployment, &src_name, channel_1based, ev))
        .collect();

    let requested_dbpp = matches!(p_str("threshold_mode"), Some("db_pp") | Some("dbpp"));
    let sanity_report = compute_detector_sanity_report(
        &mode_lc,
        (scanned_end_sec - scan_start).max(1e-3),
        total_detections_found,
        &events,
        &density_histogram,
        duration_sec,
        total_vetoed,
        shrimp_veto,
        requested_dbpp,
        &cal,
        None,
    );
    for w in &sanity_report.warnings {
        if w.severity != soniclet_detect::SanitySeverity::Info {
            eprintln!(
                "[SANITY {:?}] {}: {} ({})",
                w.severity, w.code, w.title, w.suggested_action
            );
        }
    }

    if !json_stdout {
        println!("{}", summary);
        if let Some(ref note) = diagnostic_note {
            println!("Diagnostic: {}", note);
        }
        for r in records.iter().take(20) {
            println!(
                "  {:.3}-{:.3} s  {:.0}-{:.0} Hz  {}  conf={:.2}",
                r.begin_time_sec,
                r.end_time_sec,
                r.low_freq_hz,
                r.high_freq_hz,
                r.label,
                r.confidence
            );
        }
        if records.len() > 20 {
            println!("  ... and {} more (export to see all)", records.len() - 20);
        }
    }

    if let Some(p) = db_out {
        ensure_parent_dir(p)?;
        let mut db = ProjectDatabase::open(p).map_err(|e| e.to_string())?;
        db.insert_batch(&records).map_err(|e| e.to_string())?;
        if !json_stdout {
            println!("Saved to SQLite DB -> {}", p.display());
        }
    }
    if let Some(p) = raven_out {
        ensure_parent_dir(p)?;
        export_raven_tsv(&records, p).map_err(|e| e.to_string())?;
        if !json_stdout {
            println!("Saved Raven TSV -> {}", p.display());
        }
    }
    if let Some(p) = audacity_out {
        ensure_parent_dir(p)?;
        export_audacity_labels(&records, p).map_err(|e| e.to_string())?;
        if !json_stdout {
            println!("Saved Audacity labels -> {}", p.display());
        }
    }
    if let Some(p) = csv_out {
        ensure_parent_dir(p)?;
        if matches!(mode_lc.as_str(), "reef_snap" | "reef" | "shrimp") {
            if let Some(ref eco) = last_reef {
                std::fs::write(p, reef_ecology_to_csv(eco))
                    .map_err(|e| format!("could not write '{}': {}", p.display(), e))?;
            }
        } else {
            export_csv(&records, p).map_err(|e| e.to_string())?;
        }
        if !json_stdout {
            println!("Saved CSV -> {}", p.display());
        }
    }
    if let Some(p) = tethys_out {
        ensure_parent_dir(p)?;
        export_tethys_xml(&records, deployment, src.meta.start_utc, p)
            .map_err(|e| e.to_string())?;
        if !json_stdout {
            println!("Saved Tethys XML -> {}", p.display());
        }
    }
    if let Some(p) = json_out {
        let payload = serde_json::json!({
            "file": src_name,
            "detector": mode_lc,
            "sample_rate_hz": src.meta.sample_rate,
            "num_channels": num_ch,
            "duration_sec": duration_sec,
            "scanned_start_sec": scan_start,
            "scanned_end_sec": scanned_end_sec,
            "chunks_run": chunks_run,
            "detections_count": events.len(),
            "total_detections_found": total_detections_found,
            "downsampled_for_display": downsampled_for_display,
            "density_histogram": density_histogram,
            "detections": events,
            "diagnostic_note": diagnostic_note,
            "summary": summary,
            "compute_ms": compute_ms,
            "reef_ecology": last_reef,
            "sperm_ipi": last_sperm,
            "fish_chorus": last_fish,
            "bearings_count": bearings_count,
            "localization_2d": last_loc,
            "sanity_report": sanity_report,
        });
        let text = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("could not serialize detect JSON: {}", e))?;
        if json_stdout {
            println!("{}", text);
        } else {
            ensure_parent_dir(p)?;
            std::fs::write(p, text)
                .map_err(|e| format!("could not write '{}': {}", p.display(), e))?;
            println!("Saved JSON -> {}", p.display());
        }
    }

    if xlsx_out.is_some() || pdf_out.is_some() {
        let bundle = AnalysisReportBundle {
            title: "Detection Analysis Report".into(),
            source_file: src_name,
            container_name: src.meta.container.display_name().into(),
            sample_rate: src.meta.sample_rate,
            num_channels: src.meta.num_channels,
            duration_sec: src.meta.duration_sec,
            is_lossy: src.meta.is_lossy,
            unit_label: cal.psd_unit_label(src.meta.sample_repr).into(),
            overall_metrics: None,
            eco_indices: None,
            decidecades: Vec::new(),
            selections: records,
        };
        if let Some(p) = xlsx_out {
            ensure_parent_dir(p)?;
            export_excel_xlsx(&bundle, p).map_err(|e| e.to_string())?;
            if !json_stdout {
                println!("Saved Excel report -> {}", p.display());
            }
        }
        if let Some(p) = pdf_out {
            ensure_parent_dir(p)?;
            export_pdf_report(&bundle, p).map_err(|e| e.to_string())?;
            if !json_stdout {
                println!("Saved PDF report -> {}", p.display());
            }
        }
    }
    Ok(())
}

fn cmd_verify(
    pdf_out: Option<&Path>,
    json_out: Option<&Path>,
    bib_out: Option<&Path>,
) -> Result<(), String> {
    let cert = run_live_gold_standard_self_test();
    let json_stdout = is_stdout_path(json_out);

    if !json_stdout {
        println!(
            "=== Soniclet v{} — Gold-Standard Scientific Verification ===",
            cert.soniclet_version
        );
        println!("Author:    {} (ORCID: {})", cert.author, cert.orcid);
        println!("Zenodo:    https://doi.org/{}", cert.zenodo_doi);
        println!("Platform:  {}", cert.platform);
        println!("Timestamp: {}", cert.timestamp_utc);
        println!();
        println!(
            "{:<3} {:<6} {:<22} {:<44} {:<26} {:<24} {:>8}",
            "#", "STATUS", "CATEGORY", "CHECK", "MEASURED", "THRESHOLD", "TIME"
        );
        println!("{}", "-".repeat(139));
        for c in &cert.checks {
            let status = if c.passed { "PASS" } else { "FAIL" };
            println!(
                "{:<3} {:<6} {:<22} {:<44} {:<26} {:<24} {:>6.2}ms",
                c.id,
                status,
                truncate_col(&c.category, 22),
                truncate_col(&c.name, 44),
                truncate_col(&c.measured, 26),
                truncate_col(&c.threshold, 24),
                c.elapsed_ms
            );
        }
        println!("{}", "-".repeat(139));
        println!(
            "RESULT: {} ({}/{} checks passed in {:.2} ms)",
            if cert.all_passed {
                "VERIFIED PASS"
            } else {
                "VERIFICATION FAILED"
            },
            cert.passed_count,
            cert.total_count,
            cert.total_elapsed_ms
        );
    }

    if let Some(p) = pdf_out {
        ensure_parent_dir(p)?;
        export_verification_certificate_pdf(&cert, p).map_err(|e| e.to_string())?;
        if !json_stdout {
            println!("Saved Verification Certificate PDF -> {}", p.display());
        }
    }
    if let Some(p) = json_out {
        if json_stdout {
            let text = serde_json::to_string_pretty(&cert)
                .map_err(|e| format!("could not serialize verification JSON: {}", e))?;
            println!("{}", text);
        } else {
            ensure_parent_dir(p)?;
            export_verification_certificate_json(&cert, p).map_err(|e| e.to_string())?;
            println!("Saved Verification Certificate JSON -> {}", p.display());
        }
    }
    if let Some(p) = bib_out {
        ensure_parent_dir(p)?;
        let prov = load_gold_standard_provenance();
        let bib = format_references_bibtex(&prov.references);
        export_references_file(&bib, p).map_err(|e| e.to_string())?;
        if !json_stdout {
            println!(
                "Saved Scientific References BibTeX ({} entries) -> {}",
                prov.references.len(),
                p.display()
            );
        }
    }

    if cert.all_passed {
        Ok(())
    } else {
        Err(format!(
            "Gold-Standard verification failed ({}/{} checks passed)",
            cert.passed_count, cert.total_count
        ))
    }
}

fn truncate_col(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(2)).collect();
        out.push_str("..");
        out
    }
}

fn collect_audio_files(input: &Path) -> Result<Vec<PathBuf>, String> {
    if input.is_file() {
        return Ok(vec![input.to_path_buf()]);
    }
    if input.is_dir() {
        let mut files = Vec::new();
        for entry in std::fs::read_dir(input).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.is_file() {
                match sniff_file(&p) {
                    Ok(kind)
                        if !matches!(
                            kind,
                            ContainerKind::Unknown | ContainerKind::Ltsa | ContainerKind::Ltsa64
                        ) =>
                    {
                        files.push(p);
                    }
                    Ok(kind) => {
                        eprintln!(
                            "[WARN] skipping '{}' in BatchLTSA: sniffed as {} (not audio)",
                            p.display(),
                            kind.display_name()
                        );
                    }
                    Err(e) => {
                        eprintln!("[WARN] skipping '{}' in BatchLTSA: {}", p.display(), e);
                    }
                }
            }
        }
        files.sort();
        return Ok(files);
    }
    Err(format!("Path does not exist: '{}'", input.display()))
}

fn cmd_trihyb(
    input: &Path,
    output: &Path,
    nfft: usize,
    channel: usize,
    tf: Option<&Path>,
    log: &DiagnosticLog,
) -> Result<(), String> {
    let cal = load_calibration(tf, AcousticMedium::Water)?;
    let files = collect_audio_files(input)?;
    if files.is_empty() {
        return Err(format!("No audio files found at '{}'", input.display()));
    }
    let cfg = SpectrogramConfig {
        nfft,
        overlap_pct: 50.0,
        window: WindowKind::TritonHanning,
        detrend_mean: true,
        window_len: None,
    };
    let mut labeled = Vec::with_capacity(files.len());
    for path in &files {
        ensure_output_not_input(path, output)?;
        let src = Arc::new(UniversalAudioSource::open(path, log).map_err(|e| e.to_string())?);
        let (freqs_hz, psd_db) = compute_chunked_welch_psd(
            &src,
            channel,
            src.meta.total_frames,
            &cfg,
            &cal,
            WelchAveraging::Mean,
        )?;
        let label = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        labeled.push((label, freqs_hz, psd_db));
    }
    let rows = compute_trihyb_hms_batch(&labeled);
    ensure_parent_dir(output)?;
    export_trihyb_csv(&rows, output).map_err(|e| e.to_string())?;
    println!(
        "Wrote TriHyb HMS batch CSV ({} files, {} bands) -> {}",
        rows.len(),
        rows.first().map(|r| r.bins.len()).unwrap_or(0),
        output.display()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_clips(
    file: &Path,
    out_dir: &Path,
    channel: usize,
    low_hz: f64,
    high_hz: f64,
    snr_db: f64,
    pad_sec: f64,
    log: &DiagnosticLog,
) -> Result<(), String> {
    if !low_hz.is_finite() || low_hz < 0.0 || !high_hz.is_finite() || low_hz >= high_hz {
        return Err(format!(
            "invalid frequency band [{}, {}] Hz (must be finite with 0 <= low_hz < high_hz)",
            low_hz, high_hz
        ));
    }
    if !snr_db.is_finite() || snr_db < 0.0 {
        return Err(format!("--snr-db must be finite and >= 0, got {}", snr_db));
    }
    if !pad_sec.is_finite() || pad_sec < 0.0 {
        return Err(format!(
            "--pad-sec must be finite and >= 0, got {}",
            pad_sec
        ));
    }
    let src = Arc::new(UniversalAudioSource::open(file, log).map_err(|e| e.to_string())?);
    if channel >= src.meta.num_channels as usize {
        return Err(format!(
            "Channel {} out of range (file has {} channel(s))",
            channel, src.meta.num_channels
        ));
    }
    let pager = PagedAudioEngine::with_default_budgets(Arc::clone(&src));
    let fs = src.meta.sample_rate as f64;
    let total_frames = src.meta.total_frames;
    let overlap_frames = ((2.0 * fs) as u64).min(CLI_CHUNK_FRAMES / 4);
    let step_frames = CLI_CHUNK_FRAMES.saturating_sub(overlap_frames).max(1);
    let mut cursor = 0u64;
    let mut events: Vec<soniclet_detect::DetectionEvent> = Vec::new();
    while cursor < total_frames {
        let take = (total_frames - cursor).min(CLI_CHUNK_FRAMES) as usize;
        if take < 512 {
            break;
        }
        let t_off = cursor as f64 / fs;
        let samples = pager
            .read_cached_window(channel, cursor, take)
            .map_err(|e| e.to_string())?;
        let spec = compute_spectrogram(
            &samples,
            fs,
            &SpectrogramConfig::default(),
            &CalibrationMode::Uncalibrated,
            src.meta.sample_repr,
        )
        .map_err(|e| e.to_string())?;
        for mut ev in run_bled(
            &spec,
            &BledConfig {
                low_freq_hz: low_hz,
                high_freq_hz: high_hz,
                snr_threshold_db: snr_db,
                ..Default::default()
            },
        ) {
            ev.start_sec += t_off;
            ev.end_sec += t_off;
            let is_dup = events.iter().rev().take(32).any(|p| {
                p.label == ev.label
                    && (p.start_sec - ev.start_sec).abs() < 0.15
                    && (p.end_sec - ev.end_sec).abs() < 0.25
            });
            if !is_dup {
                events.push(ev);
            }
        }
        if cursor + take as u64 >= total_frames {
            break;
        }
        cursor += step_frames;
    }
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("could not create '{}': {}", out_dir.display(), e))?;
    let mut written_count = 0usize;
    for (idx, ev) in events.iter().enumerate() {
        let s_sec = (ev.start_sec - pad_sec).max(0.0);
        let e_sec = (ev.end_sec + pad_sec).min(src.meta.duration_sec);
        let s_frame = (s_sec * fs).floor() as u64;
        let count =
            (((e_sec - s_sec).max(0.05) * fs).ceil() as usize).min(CLI_CHUNK_FRAMES as usize);
        let clip_samples = pager
            .read_cached_window(channel, s_frame, count)
            .map_err(|e| e.to_string())?;
        let mut local_ev = ev.clone();
        local_ev.start_sec = (ev.start_sec - s_sec).max(0.0);
        local_ev.end_sec = (ev.end_sec - s_sec).max(local_ev.start_sec + 0.01);
        local_ev.label = format!("{}_{:04}", ev.label, idx + 1);
        let w = export_detection_clips(&clip_samples, fs, &[local_ev], out_dir, 0.0)
            .map_err(|e| e.to_string())?;
        written_count += w.len();
    }
    println!(
        "Exported {} WAV detection clip(s) -> {}",
        written_count,
        out_dir.display()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_spice_batch(
    file: &Path,
    channel: usize,
    tf: Option<&Path>,
    params_path: Option<&Path>,
    guided_csv: Option<&Path>,
    save_tpws: Option<&Path>,
    raven_out: Option<&Path>,
    json_out: Option<&Path>,
    dbpp: Option<f64>,
    snr: Option<f64>,
    low_hz: Option<f64>,
    high_hz: Option<f64>,
    rm_loners: bool,
    rm_echos: bool,
    max_sec: Option<f64>,
    log: &DiagnosticLog,
) -> Result<(), String> {
    if let Some(ms) = max_sec {
        if !ms.is_finite() || ms <= 0.0 {
            return Err(format!("--max-sec must be finite and > 0, got {}", ms));
        }
    }
    if let Some(l) = low_hz {
        if !l.is_finite() || l < 0.0 {
            return Err(format!("--low-hz must be finite and >= 0, got {}", l));
        }
    }
    if let Some(h) = high_hz {
        if !h.is_finite() || h <= 0.0 {
            return Err(format!("--high-hz must be finite and > 0, got {}", h));
        }
    }
    if let (Some(l), Some(h)) = (low_hz, high_hz) {
        if l >= h {
            return Err(format!(
                "--low-hz ({}) must be strictly less than --high-hz ({})",
                l, h
            ));
        }
    }
    let json_stdout = is_stdout_path(json_out);
    for out in [save_tpws, raven_out, json_out].into_iter().flatten() {
        ensure_output_not_input(file, out)?;
    }
    let cal = load_calibration(tf, AcousticMedium::Water)?;
    let mut cfg = if let Some(pp) = params_path {
        let text = std::fs::read_to_string(pp)
            .map_err(|e| format!("could not read params '{}': {}", pp.display(), e))?;
        serde_json::from_str::<SpiceBatchConfig>(&text)
            .map_err(|e| format!("invalid SPICE params JSON '{}': {}", pp.display(), e))?
    } else {
        SpiceBatchConfig::default()
    };
    if let Some(d) = dbpp {
        cfg.threshold_mode = SpiceThresholdMode::DbPp;
        cfg.db_pp_threshold = d;
    } else if let Some(s) = snr {
        cfg.threshold_mode = SpiceThresholdMode::SnrDb;
        cfg.snr_threshold_db = s;
    } else if tf.is_none() && params_path.is_none() {
        cfg.threshold_mode = SpiceThresholdMode::SnrDb;
    }
    if let Some(lo) = low_hz {
        cfg.bp_low_hz = lo;
    }
    if let Some(hi) = high_hz {
        cfg.bp_high_hz = hi;
    }
    if !cfg.bp_low_hz.is_finite()
        || !cfg.bp_high_hz.is_finite()
        || cfg.bp_low_hz < 0.0
        || cfg.bp_low_hz >= cfg.bp_high_hz
    {
        return Err(format!(
            "invalid SPICE frequency band [{}, {}] Hz (must be finite with 0 <= low < high)",
            cfg.bp_low_hz, cfg.bp_high_hz
        ));
    }
    if rm_loners {
        cfg.rm_loner_clicks = true;
    }
    if rm_echos {
        cfg.rm_echos = true;
    }
    if let Some(gpath) = guided_csv {
        let txt = std::fs::read_to_string(gpath)
            .map_err(|e| format!("could not read guided CSV '{}': {}", gpath.display(), e))?;
        let mut wins = Vec::new();
        for line in txt.lines() {
            let parts: Vec<&str> = line
                .split([',', '\t', ' '])
                .filter(|s| !s.is_empty())
                .collect();
            if parts.len() >= 2 {
                if let (Ok(s), Ok(e)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) {
                    if s.is_finite() && e.is_finite() && e > s {
                        wins.push((s, e));
                    }
                }
            }
        }
        cfg.guided_windows = Some(wins);
    }

    let src = Arc::new(UniversalAudioSource::open(file, log).map_err(|e| e.to_string())?);
    if channel >= src.meta.num_channels as usize {
        return Err(format!(
            "Channel {} out of range (file has {} channel(s))",
            channel, src.meta.num_channels
        ));
    }
    let total_frames = bounded_total_frames(&src, max_sec);
    let pager = PagedAudioEngine::with_default_budgets(Arc::clone(&src));
    let fs = src.meta.sample_rate as f64;

    // Stream chunk-by-chunk (O(1) RAM <= 12 MB/chunk) with 0.25 s overlap & deduplication
    let overlap_frames = ((0.25 * fs).round() as u64).min(CLI_CHUNK_FRAMES / 8);
    let step_frames = CLI_CHUNK_FRAMES.saturating_sub(overlap_frames).max(1);
    let mut cursor = 0u64;
    let mut all_mtt = Vec::new();
    let mut all_mpp = Vec::new();
    let mut all_msn = Vec::new();
    let mut all_msp = Vec::new();
    let mut all_noise_msp = Vec::new();
    let mut f_khz = Vec::new();
    let mut all_events = Vec::new();
    let mut total_clipped = 0usize;
    let mut total_postproc = 0usize;
    let mut total_clicks_seen = 0usize;
    let mut cap_reached = false;

    while cursor < total_frames {
        let take = (total_frames - cursor).min(CLI_CHUNK_FRAMES) as usize;
        if take < 64 {
            break;
        }
        let t_off = cursor as f64 / fs;
        let samples = pager
            .read_cached_window(channel, cursor, take)
            .map_err(|e| e.to_string())?;
        let mut chunk_cfg = cfg.clone();
        if let Some(ref wins) = cfg.guided_windows {
            let c_end = t_off + take as f64 / fs;
            let local_wins: Vec<(f64, f64)> = wins
                .iter()
                .filter_map(|&(ws, we)| {
                    if we < t_off || ws > c_end {
                        None
                    } else {
                        Some(((ws - t_off).max(0.0), (we - t_off).min(c_end - t_off)))
                    }
                })
                .collect();
            chunk_cfg.guided_windows = Some(local_wins);
        }
        let bout = run_spice_batch_detector(&samples, fs, &cal, src.meta.sample_repr, &chunk_cfg)
            .map_err(|e| e.to_string())?;
        if f_khz.is_empty() && !bout.f_khz.is_empty() {
            f_khz = bout.f_khz;
        }
        total_clipped += bout.clipped_rejected;
        total_postproc += bout.postproc_removed;
        for nm in bout.noise_msp {
            if all_noise_msp.len() < 128 {
                all_noise_msp.push(nm);
            }
        }
        for ck in bout.clicks {
            let s_abs = ck.start_sec + t_off;
            let e_abs = ck.end_sec + t_off;
            let dup = all_mtt
                .last()
                .map(|prev: &[f64; 2]| (s_abs - prev[0]).abs() < 0.0005)
                .unwrap_or(false);
            if dup {
                continue;
            }
            total_clicks_seen += 1;
            if all_mtt.len() >= CLI_MAX_SPICE_BATCH_CLICKS {
                cap_reached = true;
                continue;
            }
            all_mtt.push([s_abs, e_abs]);
            all_mpp.push(ck.pp_signal_db);
            all_msn.push(ck.msn_waveform);
            all_msp.push(ck.msp_spectrum_db);
            let mut ev = ck.event;
            ev.start_sec = s_abs;
            ev.end_sec = e_abs;
            all_events.push(ev);
        }
        if cursor + take as u64 >= total_frames {
            break;
        }
        cursor += step_frames;
    }

    if cap_reached {
        eprintln!(
            "[WARN] SPICE batch retention cap ({} clicks) reached; {} total clicks detected across recording, retaining {} clicks for TPWS/Raven export.",
            CLI_MAX_SPICE_BATCH_CLICKS,
            total_clicks_seen,
            all_mtt.len()
        );
    }

    if !json_stdout {
        println!(
            "SPICE v1.0 Batch: {} clicks detected in '{}' ({:.2} s; {} clipped rejected, {} post-pruned)",
            all_mtt.len(),
            file.display(),
            total_frames as f64 / fs,
            total_clipped,
            total_postproc
        );
    }

    if let Some(tpws_path) = save_tpws {
        ensure_parent_dir(tpws_path)?;
        let payload = TpwsPayload {
            mtt: all_mtt.clone(),
            mpp: all_mpp.clone(),
            msn: all_msn,
            msp: all_msp,
            f_khz: f_khz.clone(),
            noise_msp: all_noise_msp,
        };
        let nbytes = export_tpws_mat(&payload, tpws_path).map_err(|e| e.to_string())?;
        if !json_stdout {
            println!(
                "Saved MATLAB Level-5 TPWS1.mat ({} clicks, {} bytes) -> {}",
                all_mtt.len(),
                nbytes,
                tpws_path.display()
            );
        }
    }

    let ch1 = u16::try_from(channel + 1).unwrap_or(1);
    let src_name = file.display().to_string();
    let records: Vec<SelectionRecord> = all_events
        .iter()
        .map(|ev| SelectionRecord::from_detection("SPICE_Batch", &src_name, ch1, ev))
        .collect();
    if let Some(p) = raven_out {
        ensure_parent_dir(p)?;
        export_raven_tsv(&records, p).map_err(|e| e.to_string())?;
        if !json_stdout {
            println!("Saved Raven Pro TSV -> {}", p.display());
        }
    }
    if let Some(p) = json_out {
        let out = serde_json::json!({
            "file": src_name,
            "sample_rate_hz": src.meta.sample_rate,
            "analyzed_sec": total_frames as f64 / fs,
            "click_count": all_mtt.len(),
            "clipped_rejected": total_clipped,
            "postproc_removed": total_postproc,
            "mtt_sec": all_mtt,
            "mpp_db": all_mpp,
            "f_khz": f_khz,
        });
        let text = serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?;
        if json_stdout {
            println!("{}", text);
        } else {
            ensure_parent_dir(p)?;
            std::fs::write(p, text).map_err(|e| e.to_string())?;
            println!("Saved SPICE JSON -> {}", p.display());
        }
    }
    Ok(())
}

fn cmd_presets(id: Option<&str>, as_json: bool) -> Result<(), String> {
    if let Some(target_id) = id {
        let preset = find_preset_by_id(target_id).ok_or_else(|| {
            format!(
                "Unknown preset ID '{}'. Run `soniclet-cli presets` to list all.",
                target_id
            )
        })?;
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&preset).map_err(|e| e.to_string())?
            );
        } else {
            println!("ID:          {}", preset.id);
            println!(
                "Name:        {} ({})",
                preset.common_name, preset.scientific_name
            );
            println!("Region:      {}", preset.region);
            println!(
                "Band:        {:.0}-{:.0} Hz",
                preset.low_freq_hz, preset.high_freq_hz
            );
            println!(
                "Sample Rate: {} Hz (NFFT {})",
                preset.recommended_sample_rate_hz, preset.recommended_nfft
            );
            println!("Detector:    {}", preset.recommended_detector);
            println!("Shrimp Veto: {}", preset.recommend_shrimp_veto);
            println!("Notes:       {}", preset.notes);
            println!("Citation:    {}", preset.citation);
        }
        return Ok(());
    }

    let packs = list_regional_presets();
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&packs).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    println!("=== Soniclet v1.0.0 (2027) — Literature-Backed Regional Preset Packs ===");
    for pack in packs {
        println!(
            "\n[{}] {} ({} presets)",
            pack.pack_id,
            pack.name,
            pack.presets.len()
        );
        for p in pack.presets {
            println!(
                "  {:<26} {:<38} {:>7.0}-{:<7.0} Hz  {}",
                p.id, p.common_name, p.low_freq_hz, p.high_freq_hz, p.recommended_detector
            );
        }
    }
    Ok(())
}

fn cmd_import_pgdf(path: &Path, sr: u32, as_json: bool) -> Result<(), String> {
    let parsed = parse_pgdf_file(path, Some(sr)).map_err(|e| format!("{e}"))?;
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&parsed).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    println!(
        "PAMGuard .pgdf (format v{}, PAMGuard {} {})",
        parsed.header.header_format, parsed.header.pamguard_version, parsed.header.pamguard_branch
    );
    println!(
        "Module: {} / {} / {} (moduleVersion={})",
        parsed.header.module_type,
        parsed.header.module_name,
        parsed.header.stream_name,
        parsed.module_version
    );
    println!(
        "Detections: {} (skipped: {}, footer: {}, SR: {} Hz)",
        parsed.detections.len(),
        parsed.skipped_records,
        parsed.has_file_footer,
        parsed.sample_rate_used
    );
    for d in parsed.detections.iter().take(25) {
        println!(
            "  UID {:<10} {:>7.3}-{:<7.3}s  {:>7.0}-{:<7.0} Hz  {:>6.1} dB  {} ({})",
            d.uid,
            d.start_sec,
            d.end_sec,
            d.low_freq_hz,
            d.high_freq_hz,
            d.amplitude_db,
            d.label,
            d.detector
        );
    }
    if parsed.detections.len() > 25 {
        println!(
            "  ... and {} more detections (use --json for full dump)",
            parsed.detections.len() - 25
        );
    }
    Ok(())
}

fn cmd_pcen_check() -> Result<(), String> {
    // 1. Deterministic 4x8 magnitude matrix for exact librosa.pcen comparison
    let nfreq = 4usize;
    let ntime = 8usize;
    let mut mag_col_major = vec![0.0_f64; ntime * nfreq];
    for t in 0..ntime {
        for f in 0..nfreq {
            mag_col_major[t * nfreq + f] = ((t * 17 + f * 31 + 5) as f64).powi(2) * 10.0
                + if t == 4 && f == 2 { 50_000.0 } else { 0.0 };
        }
    }
    let pcen_cfg = soniclet_dsp::PcenConfig::default();
    let pcen_out =
        soniclet_dsp::compute_pcen_matrix(&mag_col_major, ntime, nfreq, 22_050.0, 512, &pcen_cfg);

    // 2. Deterministic binary labels & tied scores for exact sklearn average_precision_score comparison
    let pr_y = [
        true, false, true, true, false, true, false, false, true, false,
    ];
    let pr_s = [
        0.95f32, 0.85, 0.85, 0.72, 0.72, 0.55, 0.55, 0.30, 0.25, 0.05,
    ];
    let (pr_auc, _) = soniclet_ai::compute_binary_average_precision(&pr_y, &pr_s);

    // 3. Deterministic 2D ONNX Conv+Sigmoid segmentation mask for tract-onnx vs onnxruntime comparison
    let h = 6usize;
    let w = 8usize;
    let kernel: [f32; 9] = [-0.25, 0.5, -0.25, 0.5, 1.5, 0.5, -0.25, 0.5, -0.25];
    let bias = -0.35_f32;
    let onnx_bytes = soniclet_ai::encode_conv2d_sigmoid_mask_onnx(&kernel, bias, h, w);
    let sess = soniclet_ai::OnnxSession::load_from_bytes(&onnx_bytes, Some(&[1, 1, h, w]))
        .map_err(|e| format!("{e}"))?;
    let patch: Vec<f32> = (0..(h * w))
        .map(|i| ((i as f32 * 0.37).sin()) * 1.5)
        .collect();
    let mask = soniclet_ai::run_segmentation_mask_2d(&sess, &patch, h, w, false)
        .map_err(|e| format!("{e}"))?;

    let payload = serde_json::json!({
        "pcen": {
            "nfreq": nfreq,
            "ntime": ntime,
            "sr": 22050.0,
            "hop": 512,
            "mag_col_major": mag_col_major,
            "pcen_col_major": pcen_out,
        },
        "pr_auc": {
            "y_true": pr_y,
            "scores": pr_s,
            "ap": pr_auc,
        },
        "seg_onnx": {
            "height": h,
            "width": w,
            "kernel": kernel,
            "bias": bias,
            "patch": patch,
            "mask_tract": mask,
            "onnx_bytes": onnx_bytes,
        }
    });
    println!(
        "{}",
        serde_json::to_string(&payload).map_err(|e| e.to_string())?
    );
    Ok(())
}
