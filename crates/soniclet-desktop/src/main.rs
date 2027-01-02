#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio_thread;
use soniclet_engine as engine;

use audio_thread::{AudioWorker, StreamPlayRequest};
use engine::SonicletEngine;
use serde::Serialize;
use soniclet_audio::PlaybackSettings;
use soniclet_detect::DetectionEvent;
use soniclet_io::UniversalAudioSource;
use soniclet_store::{export_detection_clips, SelectionRecord};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use tauri::{ipc::Response, Emitter, Manager, State, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_opener::OpenerExt;

type FastMipmapSnapshot = Option<(Arc<soniclet_cache::WaveformMipmap>, u32, f64, u64)>;
type FastVetoIntervals = Arc<Vec<(f64, f64)>>;

struct AppState {
    engine: Arc<Mutex<SonicletEngine>>,
    cancel_flag: Arc<AtomicBool>,
    audio: AudioWorker,
    last_recording: Mutex<Option<(Vec<f64>, u32)>>,
    fast_mipmap: Arc<RwLock<FastMipmapSnapshot>>,
    fast_telemetry: Arc<RwLock<engine::TelemetrySnapshot>>,
    fast_snapshot: Arc<RwLock<Option<engine::ReadOnlyAudioSnapshot>>>,
    fast_veto_intervals: Arc<RwLock<FastVetoIntervals>>,
}

impl AppState {
    fn new() -> Self {
        let eng = SonicletEngine::new(format!(
            "Native Desktop Tauri v2 ({}-{})",
            std::env::consts::OS,
            std::env::consts::ARCH
        ));
        let cancel_flag = Arc::clone(&eng.cancel_flag);
        let init_telemetry = eng.build_telemetry_snapshot();
        Self {
            engine: Arc::new(Mutex::new(eng)),
            cancel_flag,
            audio: AudioWorker::spawn(),
            last_recording: Mutex::new(None),
            fast_mipmap: Arc::new(RwLock::new(None)),
            fast_telemetry: Arc::new(RwLock::new(init_telemetry)),
            fast_snapshot: Arc::new(RwLock::new(None)),
            fast_veto_intervals: Arc::new(RwLock::new(Arc::new(Vec::new()))),
        }
    }
}

fn sync_fast_snapshots(
    eng: &SonicletEngine,
    fast_mipmap: &RwLock<FastMipmapSnapshot>,
    fast_telemetry: &RwLock<engine::TelemetrySnapshot>,
    fast_snapshot: &RwLock<Option<engine::ReadOnlyAudioSnapshot>>,
    fast_veto_intervals: &RwLock<FastVetoIntervals>,
) {
    if let Ok(mut w) = fast_mipmap.write() {
        *w = eng.fast_mipmap_tuple();
    }
    if let Ok(mut w) = fast_telemetry.write() {
        *w = eng.build_telemetry_snapshot();
    }
    if let Ok(mut w) = fast_snapshot.write() {
        *w = eng.snapshot().ok();
    }
    if let Ok(mut w) = fast_veto_intervals.write() {
        *w = Arc::new(eng.last_veto_intervals.clone());
    }
}

fn clone_fast_snapshot(
    state: &State<'_, AppState>,
) -> Result<engine::ReadOnlyAudioSnapshot, String> {
    let guard = state
        .fast_snapshot
        .read()
        .map_err(|_| "Audio snapshot lock poisoned".to_string())?;
    guard
        .as_ref()
        .cloned()
        .ok_or_else(|| "No audio file loaded. Open a recording first.".to_string())
}

async fn run_engine_blocking_and_sync<T, F>(state: &State<'_, AppState>, f: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce(&mut SonicletEngine) -> Result<T, String> + Send + 'static,
{
    let arc = Arc::clone(&state.engine);
    let fm = Arc::clone(&state.fast_mipmap);
    let ft = Arc::clone(&state.fast_telemetry);
    let fs = Arc::clone(&state.fast_snapshot);
    let fv = Arc::clone(&state.fast_veto_intervals);
    tauri::async_runtime::spawn_blocking(move || {
        let mut guard = arc
            .lock()
            .map_err(|_| "Engine state lock poisoned".to_string())?;
        let res = f(&mut guard);
        sync_fast_snapshots(&guard, &fm, &ft, &fs, &fv);
        res
    })
    .await
    .map_err(|e| format!("Background DSP task failed: {e}"))?
}

fn lock_engine<'a>(
    state: &'a State<'a, AppState>,
) -> Result<std::sync::MutexGuard<'a, SonicletEngine>, String> {
    state
        .engine
        .lock()
        .map_err(|_| "Engine state lock poisoned".to_string())
}

async fn run_engine_blocking<T, F>(state: &State<'_, AppState>, f: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce(&mut SonicletEngine) -> Result<T, String> + Send + 'static,
{
    let arc = Arc::clone(&state.engine);
    tauri::async_runtime::spawn_blocking(move || {
        let mut guard = arc
            .lock()
            .map_err(|_| "Engine state lock poisoned".to_string())?;
        f(&mut guard)
    })
    .await
    .map_err(|e| format!("Background DSP task failed: {e}"))?
}

// ============================================================================
// SHARED CONTRACT COMMANDS (100% parity with soniclet-wasm)
// ============================================================================

#[tauri::command]
async fn open_audio_bytes(
    state: State<'_, AppState>,
    name: String,
    bytes: Vec<u8>,
) -> Result<String, String> {
    run_engine_blocking_and_sync(&state, move |eng| eng.open_audio_bytes(name, bytes)).await
}

#[tauri::command]
async fn open_audio_path(state: State<'_, AppState>, path: String) -> Result<String, String> {
    run_engine_blocking_and_sync(&state, move |eng| {
        let p = PathBuf::from(&path);
        let src = UniversalAudioSource::open(&p, &eng.log)
            .map_err(|e| format!("Failed to open '{}': {e}", p.display()))?;
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&path)
            .to_string();
        eng.load_source(name, src)
    })
    .await
}

#[tauri::command]
async fn load_demo_clip(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    demo_index: usize,
) -> Result<String, String> {
    let filename = match demo_index {
        1 => "01_bottlenose_dolphin_dclde2011.wav",
        2 => "02_cape_cod_whale_stereo_dclde2027.flac",
        3 => "03_forest_bird_chorus_maad.ogg",
        other => {
            return Err(format!(
                "Unknown demo clip index {other} (expected 1, 2, or 3)"
            ))
        }
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(res_dir) = app.path().resource_dir() {
        candidates.push(res_dir.join("assets").join("demo").join(filename));
        candidates.push(res_dir.join("demo").join(filename));
        candidates.push(res_dir.join(filename));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(Path::to_path_buf);
        for _ in 0..5 {
            if let Some(dir) = cur {
                candidates.push(dir.join("assets").join("demo").join(filename));
                candidates.push(
                    dir.join("ui")
                        .join("public")
                        .join("assets")
                        .join("demo")
                        .join(filename),
                );
                cur = dir.parent().map(Path::to_path_buf);
            } else {
                break;
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd);
        for _ in 0..4 {
            if let Some(dir) = cur {
                candidates.push(dir.join("assets").join("demo").join(filename));
                candidates.push(
                    dir.join("ui")
                        .join("public")
                        .join("assets")
                        .join("demo")
                        .join(filename),
                );
                cur = dir.parent().map(Path::to_path_buf);
            } else {
                break;
            }
        }
    }

    let found = candidates
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            format!("Bundled demo clip '{filename}' not found in resource or workspace directories")
        })?;

    let fname_owned = filename.to_string();
    run_engine_blocking_and_sync(&state, move |eng| {
        let src = UniversalAudioSource::open(&found, &eng.log)
            .map_err(|e| format!("Failed to open demo clip '{}': {e}", found.display()))?;
        eng.load_source(fname_owned, src)
    })
    .await
}

#[tauri::command]
async fn get_waveform_window(
    state: State<'_, AppState>,
    channel: usize,
    start_sec: f64,
    end_sec: f64,
    bins: usize,
) -> Result<String, String> {
    let snap = clone_fast_snapshot(&state)?;
    tauri::async_runtime::spawn_blocking(move || {
        snap.compute_waveform_window(channel, start_sec, end_sec, bins)
    })
    .await
    .map_err(|e| format!("Waveform task failed: {e}"))?
}

#[tauri::command]
async fn close_audio(state: State<'_, AppState>) -> Result<String, String> {
    let _ = state.audio.stop_playback();
    run_engine_blocking_and_sync(&state, move |eng| eng.close_audio()).await
}

#[tauri::command]
async fn set_calibration(
    state: State<'_, AppState>,
    enabled: bool,
    sensitivity_db: f64,
    preamp_gain_db: f64,
    adc_v_peak: f64,
    medium: Option<String>,
) -> Result<String, String> {
    run_engine_blocking_and_sync(&state, move |eng| {
        eng.set_calibration(enabled, sensitivity_db, preamp_gain_db, adc_v_peak, medium)
    })
    .await
}

#[tauri::command]
async fn load_tf_text(
    state: State<'_, AppState>,
    name: String,
    text: String,
    medium: Option<String>,
) -> Result<String, String> {
    run_engine_blocking_and_sync(&state, move |eng| eng.load_tf_text(name, text, medium)).await
}

#[tauri::command]
async fn clear_calibration(state: State<'_, AppState>) -> Result<String, String> {
    run_engine_blocking_and_sync(&state, move |eng| eng.clear_calibration()).await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn compute_spectrogram_tile(
    state: State<'_, AppState>,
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
) -> Result<Response, String> {
    let snap = clone_fast_snapshot(&state)?;
    let engine_arc = Arc::clone(&state.engine);
    let ft = Arc::clone(&state.fast_telemetry);
    let bytes = tauri::async_runtime::spawn_blocking(move || {
        let cache_key = snap.spectrogram_tile_cache_key(
            channel,
            start_sec,
            span_sec,
            nfft,
            window_len,
            overlap_pct,
            &window_kind,
            &filter_mode,
            filter_low_hz,
            filter_high_hz,
            shrimp_veto,
            denoise_enabled,
            denoise_strength,
            ab_bypass,
            interactive,
        );
        if let Ok(mut eng) = engine_arc.try_lock() {
            if let Some(hit) = eng.get_tile_lru(&cache_key) {
                return Ok::<Vec<u8>, String>(hit);
            }
        }
        let (bytes, compute_ms) = snap.compute_spectrogram_tile_uncached(
            channel,
            start_sec,
            span_sec,
            nfft,
            window_len,
            overlap_pct,
            &window_kind,
            &filter_mode,
            filter_low_hz,
            filter_high_hz,
            shrimp_veto,
            denoise_enabled,
            denoise_strength,
            ab_bypass,
            interactive,
        )?;
        if let Ok(mut eng) = engine_arc.try_lock() {
            eng.last_dsp_ms = compute_ms;
            eng.store_tile_lru(cache_key, &bytes);
            if let Ok(mut w) = ft.write() {
                *w = eng.build_telemetry_snapshot();
            }
        }
        Ok(bytes)
    })
    .await
    .map_err(|e| format!("Spectrogram tile task failed: {e}"))??;
    Ok(Response::new(bytes))
}

#[tauri::command]
async fn compute_transform_tile(
    state: State<'_, AppState>,
    kind: String,
    channel: usize,
    start_sec: f64,
    span_sec: f64,
    nfft: usize,
) -> Result<Response, String> {
    let snap = clone_fast_snapshot(&state)?;
    let engine_arc = Arc::clone(&state.engine);
    let bytes = tauri::async_runtime::spawn_blocking(move || {
        let cache_key = snap.transform_tile_cache_key(&kind, channel, start_sec, span_sec, nfft);
        if let Ok(mut eng) = engine_arc.try_lock() {
            if let Some(hit) = eng.get_tile_lru(&cache_key) {
                return Ok::<Vec<u8>, String>(hit);
            }
        }
        let (bytes, compute_ms) =
            snap.compute_transform_tile_uncached(&kind, channel, start_sec, span_sec, nfft)?;
        if let Ok(mut eng) = engine_arc.try_lock() {
            eng.last_dsp_ms = compute_ms;
            eng.store_tile_lru(cache_key, &bytes);
        }
        Ok(bytes)
    })
    .await
    .map_err(|e| format!("Transform tile task failed: {e}"))??;
    Ok(Response::new(bytes))
}

#[tauri::command]
async fn compute_full_ltsa_streaming(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    channel: usize,
    nfft: usize,
    tave_sec: Option<f64>,
) -> Result<Response, String> {
    let snap = clone_fast_snapshot(&state)?;
    let engine_arc = Arc::clone(&state.engine);
    let app_handle = app.clone();
    let bytes = tauri::async_runtime::spawn_blocking(move || {
        let (bytes, ms) =
            snap.compute_full_ltsa_streaming_with_progress(channel, nfft, tave_sec, move |ev| {
                let _ = app_handle.emit("soniclet-progress", &ev);
            })?;
        if let Ok(mut eng) = engine_arc.try_lock() {
            eng.last_dsp_ms = ms;
        }
        Ok::<Vec<u8>, String>(bytes)
    })
    .await
    .map_err(|e| format!("LTSA task failed: {e}"))??;
    Ok(Response::new(bytes))
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn get_playback_pcm(
    state: State<'_, AppState>,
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
) -> Result<Response, String> {
    let snap = clone_fast_snapshot(&state)?;
    let bytes = tauri::async_runtime::spawn_blocking(move || {
        snap.get_playback_pcm_uncached(
            channel,
            start_sec,
            span_sec,
            speed_factor,
            heterodyne,
            carrier_hz,
            &filter_mode,
            filter_low_hz,
            filter_high_hz,
            shrimp_veto,
            denoise_enabled,
            ab_bypass,
            volume,
        )
    })
    .await
    .map_err(|e| format!("Playback PCM task failed: {e}"))??;
    Ok(Response::new(bytes))
}

#[tauri::command]
fn list_regional_presets(state: State<'_, AppState>) -> Result<String, String> {
    lock_engine(&state)?.list_regional_presets()
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn run_detector(
    state: State<'_, AppState>,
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
    let snap = clone_fast_snapshot(&state)?;
    let engine_arc = Arc::clone(&state.engine);
    let fm = Arc::clone(&state.fast_mipmap);
    let ft = Arc::clone(&state.fast_telemetry);
    let fs = Arc::clone(&state.fast_snapshot);
    let fv = Arc::clone(&state.fast_veto_intervals);
    tauri::async_runtime::spawn_blocking(move || {
        let sr = snap.source.meta.sample_rate as f64;
        let num_ch = snap.source.meta.num_channels;
        let (mut resp, peak_db, rms_db, tpws, vetos) = snap.run_detector_single_window_with_stats(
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
            resp.diagnostic_note = Some(SonicletEngine::build_zero_detection_diagnostic(
                &method,
                low_hz,
                high_hz,
                snr_db,
                None,
                sr,
                num_ch,
                peak_db,
                rms_db,
                &snap.calibration,
            ));
        }
        let clicks = resp.classified_clicks.clone();
        let freqs = resp.click_freqs_khz.clone();
        let ms = resp.compute_ms;
        let json = engine::to_safe_json(&resp)?;
        if let Ok(mut eng) = engine_arc.lock() {
            eng.apply_detector_artifacts(tpws, clicks, freqs, vetos, ms);
            sync_fast_snapshots(&eng, &fm, &ft, &fs, &fv);
        }
        Ok(json)
    })
    .await
    .map_err(|e| format!("Detector task failed: {e}"))?
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn run_detector_chunked(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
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
    let snap = clone_fast_snapshot(&state)?;
    let engine_arc = Arc::clone(&state.engine);
    let fm = Arc::clone(&state.fast_mipmap);
    let ft = Arc::clone(&state.fast_telemetry);
    let fs = Arc::clone(&state.fast_snapshot);
    let fv = Arc::clone(&state.fast_veto_intervals);
    let app_handle = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let (json, tpws, clicks, freqs, vetos, ms) = snap.run_detector_chunked_with_progress(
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
            move |ev| {
                let _ = app_handle.emit("soniclet-progress", &ev);
            },
        )?;
        if let Ok(mut eng) = engine_arc.lock() {
            eng.apply_detector_artifacts(tpws, clicks, freqs, vetos, ms);
            sync_fast_snapshots(&eng, &fm, &ft, &fs, &fv);
        }
        Ok(json)
    })
    .await
    .map_err(|e| format!("Chunked detector task failed: {e}"))?
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn get_viewport_telemetry(
    state: State<'_, AppState>,
    channel: usize,
    start_sec: f64,
    end_sec: f64,
    method: String,
    low_hz: f64,
    high_hz: f64,
    snr_db: f64,
    shrimp_veto: bool,
) -> Result<String, String> {
    let snap = clone_fast_snapshot(&state)?;
    let vetos = state
        .fast_veto_intervals
        .read()
        .map(|g| Arc::clone(&*g))
        .unwrap_or_else(|_| Arc::new(Vec::new()));
    tauri::async_runtime::spawn_blocking(move || {
        snap.compute_viewport_telemetry(
            channel,
            start_sec,
            end_sec,
            &method,
            low_hz,
            high_hz,
            snr_db,
            shrimp_veto,
            Some(vetos.as_slice()),
        )
    })
    .await
    .map_err(|e| format!("Viewport telemetry task failed: {e}"))?
}

#[tauri::command]
async fn export_tpws_mat_bytes(state: State<'_, AppState>) -> Result<Response, String> {
    let bytes = run_engine_blocking(&state, move |eng| eng.export_tpws_mat_bytes()).await?;
    Ok(Response::new(bytes))
}

#[tauri::command]
fn cancel_active_operation(state: State<'_, AppState>) -> Result<String, String> {
    state.cancel_flag.store(true, Ordering::SeqCst);
    Ok("cancelled".into())
}

#[tauri::command]
async fn decimate_audio_wav_bytes(
    state: State<'_, AppState>,
    channel: usize,
    factor: usize,
) -> Result<Response, String> {
    let bytes = run_engine_blocking(&state, move |eng| {
        eng.decimate_audio_wav_bytes(channel, factor)
    })
    .await?;
    Ok(Response::new(bytes))
}

#[tauri::command]
async fn run_live_detector_smoke_test(state: State<'_, AppState>) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| eng.run_live_detector_smoke_test()).await
}

#[tauri::command]
async fn compute_selection_metrics(
    state: State<'_, AppState>,
    channel: usize,
    start_sec: f64,
    end_sec: f64,
    low_hz: f64,
    high_hz: f64,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        eng.compute_selection_metrics(channel, start_sec, end_sec, low_hz, high_hz)
    })
    .await
}

#[tauri::command]
async fn compute_soundscape_and_diel(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    channel: usize,
    selections_json: String,
    welch_mode: Option<String>,
) -> Result<String, String> {
    let snap = clone_fast_snapshot(&state)?;
    let engine_arc = Arc::clone(&state.engine);
    let app_handle = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let (json, ms) = snap.compute_soundscape_and_diel_with_progress(
            channel,
            selections_json,
            welch_mode,
            move |ev| {
                let _ = app_handle.emit("soniclet-progress", &ev);
            },
        )?;
        if let Ok(mut eng) = engine_arc.try_lock() {
            eng.last_dsp_ms = ms;
        }
        Ok(json)
    })
    .await
    .map_err(|e| format!("Soundscape task failed: {e}"))?
}

#[tauri::command]
fn list_flowchart_presets(state: State<'_, AppState>) -> Result<String, String> {
    lock_engine(&state)?.list_flowchart_presets()
}

#[tauri::command]
async fn run_flowchart(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    graph_json: String,
    channel: usize,
    start_sec: f64,
    span_sec: f64,
) -> Result<String, String> {
    let snap = clone_fast_snapshot(&state)?;
    let engine_arc = Arc::clone(&state.engine);
    let app_handle = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let (json, ms) = snap.run_flowchart_with_progress(
            &graph_json,
            channel,
            start_sec,
            span_sec,
            move |ev| {
                let _ = app_handle.emit("soniclet-progress", &ev);
            },
        )?;
        if let Ok(mut eng) = engine_arc.try_lock() {
            eng.last_dsp_ms = ms;
        }
        Ok(json)
    })
    .await
    .map_err(|e| format!("Flowchart task failed: {e}"))?
}

#[tauri::command]
async fn train_ai_model(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    arch: String,
    selections_json: String,
    channel: usize,
    epochs: usize,
    opts_json: Option<String>,
) -> Result<String, String> {
    let app_handle = app.clone();
    run_engine_blocking(&state, move |eng| {
        eng.train_ai_model_with_progress(
            arch,
            selections_json,
            channel,
            epochs,
            opts_json,
            move |ev| {
                let _ = app_handle.emit("soniclet-progress", &ev);
            },
        )
    })
    .await
}

#[tauri::command]
async fn build_similarity_and_pca(
    state: State<'_, AppState>,
    selections_json: String,
    channel: usize,
    k: usize,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        eng.build_similarity_and_pca(selections_json, channel, k)
    })
    .await
}

#[tauri::command]
async fn search_similar(
    state: State<'_, AppState>,
    start_sec: f64,
    end_sec: f64,
    channel: usize,
    top_k: usize,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        eng.search_similar(start_sec, end_sec, channel, top_k)
    })
    .await
}

#[tauri::command]
fn get_provenance_json(state: State<'_, AppState>) -> Result<String, String> {
    Ok(lock_engine(&state)?.get_provenance_json())
}

#[tauri::command]
async fn run_live_self_test(state: State<'_, AppState>) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| eng.run_live_self_test()).await
}

#[tauri::command]
async fn export_certificate_pdf_bytes(state: State<'_, AppState>) -> Result<Response, String> {
    let bytes =
        run_engine_blocking(&state, move |eng| Ok(eng.export_certificate_pdf_bytes())).await?;
    Ok(Response::new(bytes))
}

#[tauri::command]
fn export_references_text(state: State<'_, AppState>, format: String) -> Result<String, String> {
    Ok(lock_engine(&state)?.export_references_text(format))
}

#[tauri::command]
async fn build_repro_pack_zip_bytes(
    state: State<'_, AppState>,
    selections_json: String,
    settings_json: String,
) -> Result<Response, String> {
    let bytes = run_engine_blocking(&state, move |eng| {
        eng.build_repro_pack_zip_bytes(selections_json, settings_json)
    })
    .await?;
    Ok(Response::new(bytes))
}

#[tauri::command]
async fn export_selections_text(
    state: State<'_, AppState>,
    format: String,
    selections_json: String,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        eng.export_selections_text(format, selections_json)
    })
    .await
}

#[tauri::command]
fn get_telemetry(state: State<'_, AppState>) -> Result<String, String> {
    if let Ok(eng) = state.engine.try_lock() {
        let snap = eng.build_telemetry_snapshot();
        if let Ok(mut w) = state.fast_telemetry.write() {
            *w = snap.clone();
        }
        return engine::to_safe_json(&snap);
    }
    let snap = state
        .fast_telemetry
        .read()
        .map_err(|_| "Telemetry snapshot lock poisoned".to_string())?;
    engine::to_safe_json(&*snap)
}

#[tauri::command]
async fn set_memory_budget(state: State<'_, AppState>, budget_mb: usize) -> Result<String, String> {
    run_engine_blocking_and_sync(&state, move |eng| eng.set_memory_budget(budget_mb)).await
}

#[tauri::command]
async fn clear_caches(state: State<'_, AppState>) -> Result<String, String> {
    run_engine_blocking_and_sync(&state, move |eng| eng.clear_caches()).await
}

#[tauri::command]
async fn set_hpss_mode(state: State<'_, AppState>, mode: String) -> Result<String, String> {
    run_engine_blocking_and_sync(&state, move |eng| eng.set_hpss_mode(mode)).await
}

#[tauri::command]
async fn set_pcen_params(
    state: State<'_, AppState>,
    time_constant_sec: f64,
    gain: f64,
    bias: f64,
    power: f64,
) -> Result<String, String> {
    run_engine_blocking_and_sync(&state, move |eng| {
        eng.set_pcen_params(time_constant_sec, gain, bias, power)
    })
    .await
}

#[tauri::command]
async fn run_segmentation_scan(
    state: State<'_, AppState>,
    channel: Option<usize>,
    start_sec: f64,
    span_sec: f64,
    threshold: f64,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        eng.run_segmentation_scan(channel, start_sec, span_sec, threshold)
    })
    .await
}

#[tauri::command]
async fn import_pgdf_bytes(
    state: State<'_, AppState>,
    bytes: Vec<u8>,
    fallback_sr: Option<u32>,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| eng.import_pgdf_bytes(bytes, fallback_sr)).await
}

#[tauri::command]
async fn compute_pitch_contour(
    state: State<'_, AppState>,
    channel: Option<usize>,
    start_sec: f64,
    span_sec: f64,
    min_f0_hz: f64,
    max_f0_hz: f64,
) -> Result<String, String> {
    let ch = channel.unwrap_or(0);
    run_engine_blocking(&state, move |eng| {
        eng.compute_pitch_contour(ch, start_sec, span_sec, min_f0_hz, max_f0_hz)
    })
    .await
}

#[tauri::command]
async fn analyze_traced_contour(
    state: State<'_, AppState>,
    channel: Option<usize>,
    points_json: String,
) -> Result<String, String> {
    let ch = channel.unwrap_or(0);
    run_engine_blocking(&state, move |eng| {
        eng.analyze_traced_contour(ch, points_json)
    })
    .await
}

#[tauri::command]
fn localize_3d_tdoa(
    state: State<'_, AppState>,
    hydrophones_json: String,
    tdoas_json: String,
    sound_speed: f64,
) -> Result<String, String> {
    lock_engine(&state)?.localize_3d_tdoa(hydrophones_json, tdoas_json, sound_speed)
}

#[tauri::command]
fn solve_tma_bearings(
    state: State<'_, AppState>,
    observations_json: String,
) -> Result<String, String> {
    lock_engine(&state)?.solve_tma_bearings(observations_json)
}

#[tauri::command]
async fn estimate_multipath_range(
    state: State<'_, AppState>,
    channel: Option<usize>,
    start_sec: f64,
    span_sec: f64,
    hydrophone_depth_m: f64,
    water_depth_m: f64,
    sound_speed: f64,
) -> Result<String, String> {
    let ch = channel.unwrap_or(0);
    run_engine_blocking(&state, move |eng| {
        eng.estimate_multipath_range(
            ch,
            start_sec,
            span_sec,
            hydrophone_depth_m,
            water_depth_m,
            sound_speed,
        )
    })
    .await
}

#[tauri::command]
fn compute_sonar_range(state: State<'_, AppState>, req_json: String) -> Result<String, String> {
    lock_engine(&state)?.compute_sonar_range(req_json)
}

#[tauri::command]
fn compute_presence_bouts(
    state: State<'_, AppState>,
    times_json: String,
    total_duration_sec: f64,
    bin_sec: f64,
    max_bout_gap_sec: f64,
) -> Result<String, String> {
    lock_engine(&state)?.compute_presence_bouts(
        times_json,
        total_duration_sec,
        bin_sec,
        max_bout_gap_sec,
    )
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn inspect_detection_microscope(
    state: State<'_, AppState>,
    channel: Option<usize>,
    start_sec: f64,
    end_sec: f64,
    low_hz: f64,
    high_hz: f64,
    label: String,
    detector: String,
    snr_db: f64,
) -> Result<String, String> {
    let ch = channel.unwrap_or(0);
    run_engine_blocking(&state, move |eng| {
        eng.inspect_detection_microscope(
            ch, start_sec, end_sec, low_hz, high_hz, label, detector, snr_db,
        )
    })
    .await
}

#[tauri::command]
async fn load_synthetic_proof_scene(
    state: State<'_, AppState>,
    scene_id: String,
    snr_db: f64,
) -> Result<String, String> {
    run_engine_blocking_and_sync(&state, move |eng| {
        eng.load_synthetic_proof_scene(scene_id, snr_db)
    })
    .await
}

#[tauri::command]
async fn reclassify_clicks_offline(
    state: State<'_, AppState>,
    mode: String,
    params_json: Option<String>,
) -> Result<String, String> {
    run_engine_blocking(&state, move |eng| {
        eng.reclassify_clicks_offline(mode, params_json)
    })
    .await
}

fn resolve_crash_log_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("soniclet_logs")))
        .unwrap_or_else(|| PathBuf::from("soniclet_logs"))
}

fn resolve_user_settings_path(app: &tauri::AppHandle) -> PathBuf {
    app.path()
        .app_config_dir()
        .ok()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("soniclet_settings.json")
}

fn is_crash_log_filename(name: &str) -> bool {
    name.starts_with("crash-") && name.ends_with(".log")
}

#[tauri::command]
fn get_storage_stats(app: tauri::AppHandle) -> Result<String, String> {
    let log_dir = resolve_crash_log_dir();
    let mut crash_log_count: usize = 0;
    let mut crash_log_bytes: u64 = 0;
    if let Ok(entries) = std::fs::read_dir(&log_dir) {
        for entry in entries.flatten() {
            let is_file = entry.file_type().map(|ft| ft.is_file()).unwrap_or(false);
            if !is_file {
                continue;
            }
            let matches = entry
                .file_name()
                .to_str()
                .map(is_crash_log_filename)
                .unwrap_or(false);
            if matches {
                crash_log_count += 1;
                if let Ok(meta) = entry.metadata() {
                    crash_log_bytes = crash_log_bytes.saturating_add(meta.len());
                }
            }
        }
    }

    let settings_path = resolve_user_settings_path(&app);
    let settings_bytes = std::fs::metadata(&settings_path)
        .ok()
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .unwrap_or(0);

    serde_json::to_string(&serde_json::json!({
        "crash_log_count": crash_log_count,
        "crash_log_kb": crash_log_bytes as f64 / 1024.0,
        "settings_path": settings_path.to_string_lossy().to_string(),
        "settings_kb": settings_bytes as f64 / 1024.0,
    }))
    .map_err(|e| format!("JSON encode error: {e}"))
}

#[tauri::command]
fn clear_crash_logs() -> Result<String, String> {
    let log_dir = resolve_crash_log_dir();
    let mut deleted_count: usize = 0;
    let mut freed_bytes: u64 = 0;
    if let Ok(entries) = std::fs::read_dir(&log_dir) {
        for entry in entries.flatten() {
            let is_file = entry.file_type().map(|ft| ft.is_file()).unwrap_or(false);
            if !is_file {
                continue;
            }
            let matches = entry
                .file_name()
                .to_str()
                .map(is_crash_log_filename)
                .unwrap_or(false);
            if matches {
                let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                if std::fs::remove_file(entry.path()).is_ok() {
                    deleted_count += 1;
                    freed_bytes = freed_bytes.saturating_add(sz);
                }
            }
        }
    }

    serde_json::to_string(&serde_json::json!({
        "deleted_count": deleted_count,
        "freed_kb": freed_bytes as f64 / 1024.0,
    }))
    .map_err(|e| format!("JSON encode error: {e}"))
}

#[tauri::command]
fn save_user_settings_file(app: tauri::AppHandle, json: String) -> Result<String, String> {
    serde_json::from_str::<serde_json::Value>(&json)
        .map_err(|e| format!("Invalid settings JSON: {e}"))?;
    let settings_path = resolve_user_settings_path(&app);
    if let Some(parent) = settings_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            format!(
                "Failed to create settings directory '{}': {e}",
                parent.display()
            )
        })?;
    }
    let bytes = json.len();
    std::fs::write(&settings_path, json.as_bytes()).map_err(|e| {
        format!(
            "Failed to write settings '{}': {e}",
            settings_path.display()
        )
    })?;
    serde_json::to_string(&serde_json::json!({
        "path": settings_path.to_string_lossy().to_string(),
        "bytes": bytes,
    }))
    .map_err(|e| format!("JSON encode error: {e}"))
}

#[tauri::command]
fn load_user_settings_file(app: tauri::AppHandle) -> Result<String, String> {
    let settings_path = resolve_user_settings_path(&app);
    if !settings_path.is_file() {
        return Ok("{}".into());
    }
    std::fs::read_to_string(&settings_path)
        .map_err(|e| format!("Failed to read settings '{}': {e}", settings_path.display()))
}

// ============================================================================
// DESKTOP-ONLY EXTRAS (cpal, Pop-out OS Windows, Workspace/Batch/Clips, Live)
// ============================================================================

#[tauri::command]
#[allow(clippy::too_many_arguments)]
fn play_range(
    state: State<'_, AppState>,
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
    loop_playback: Option<bool>,
) -> Result<String, String> {
    let snap = clone_fast_snapshot(&state)?;
    let source = Arc::clone(&snap.source);
    let end_sec = (start_sec + span_sec.max(0.05)).min(source.meta.duration_sec);
    let settings = PlaybackSettings {
        speed_factor,
        heterodyne_enabled: heterodyne,
        heterodyne_carrier_hz: carrier_hz,
        volume: volume.unwrap_or(0.85),
        ab_bypass,
    };
    state.audio.play_stream(StreamPlayRequest {
        source,
        channel,
        start_sec: start_sec.max(0.0),
        end_sec,
        filter_mode,
        filter_low_hz,
        filter_high_hz,
        shrimp_veto,
        denoise_enabled,
        ab_bypass,
        loop_playback: loop_playback.unwrap_or(false),
        settings,
    })?;
    Ok("playing".into())
}

#[tauri::command]
fn set_playback_volume(state: State<'_, AppState>, volume: f32) -> Result<String, String> {
    state.audio.set_volume(volume)?;
    Ok("ok".into())
}

#[tauri::command]
fn get_playback_state(state: State<'_, AppState>) -> Result<String, String> {
    let snap = state.audio.playback_state()?;
    serde_json::to_string(&snap).map_err(|e| format!("JSON error: {e}"))
}

#[tauri::command]
fn stop_playback(state: State<'_, AppState>) -> Result<String, String> {
    state.audio.stop_playback()?;
    Ok("stopped".into())
}

#[tauri::command]
fn open_popout_window(
    app: tauri::AppHandle,
    kind: String,
    title: String,
    view: Option<String>,
    submode: Option<String>,
    theme: Option<String>,
) -> Result<String, String> {
    let safe_kind: String = kind
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(32)
        .collect();
    if safe_kind.is_empty() {
        return Err("Invalid pop-out window kind".into());
    }
    let label = format!("popout-{safe_kind}");
    if let Some(existing) = app.get_webview_window(&label) {
        let _ = existing.set_focus();
        return Ok(label);
    }

    let mut qs = format!("index.html?popout={safe_kind}");
    if let Some(v) = view {
        let sv: String = v.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if !sv.is_empty() {
            qs.push_str(&format!("&view={sv}"));
        }
    }
    if let Some(sm) = submode {
        let ssm: String = sm.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if !ssm.is_empty() {
            qs.push_str(&format!("&submode={ssm}"));
        }
    }
    if let Some(th) = theme {
        let sth: String = th.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if !sth.is_empty() {
            qs.push_str(&format!("&theme={sth}"));
        }
    }

    let url = WebviewUrl::App(PathBuf::from(qs));
    WebviewWindowBuilder::new(&app, &label, url)
        .title(if title.trim().is_empty() {
            format!("Soniclet — {safe_kind}")
        } else {
            title
        })
        .inner_size(1100.0, 720.0)
        .min_inner_size(640.0, 420.0)
        .resizable(true)
        .build()
        .map_err(|e| format!("Failed to open pop-out window '{label}': {e}"))?;
    Ok(label)
}

#[tauri::command]
fn open_bundled_pdf(app: tauri::AppHandle, filename: String) -> Result<String, String> {
    // Reject path traversal components strictly
    let clean = Path::new(&filename)
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "Invalid PDF filename".to_string())?;
    if !clean.to_ascii_lowercase().ends_with(".pdf") {
        return Err("Only .pdf documents may be opened via open_bundled_pdf".into());
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(Path::to_path_buf);
        for _ in 0..4 {
            if let Some(dir) = cur {
                candidates.push(dir.join("docs").join(clean));
                candidates.push(dir.join("ui").join("public").join("docs").join(clean));
                candidates.push(dir.join(clean));
                cur = dir.parent().map(Path::to_path_buf);
            } else {
                break;
            }
        }
    }
    if let Ok(res_dir) = app.path().resource_dir() {
        candidates.push(res_dir.join("docs").join(clean));
        candidates.push(res_dir.join(clean));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("docs").join(clean));
        candidates.push(cwd.join("ui").join("public").join("docs").join(clean));
        candidates.push(cwd.join(clean));
    }

    let found = candidates
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            format!("Bundled PDF '{clean}' not found in executable, resource, or docs directories")
        })?;
    let path_str = found.to_string_lossy().to_string();
    app.opener()
        .open_path(&path_str, None::<&str>)
        .map_err(|e| format!("Failed to open PDF '{path_str}': {e}"))?;
    Ok(path_str)
}

#[tauri::command]
fn save_workspace_file(path: String, json: String) -> Result<String, String> {
    std::fs::write(&path, json).map_err(|e| format!("Failed to write workspace '{path}': {e}"))?;
    Ok(path)
}

#[tauri::command]
fn load_workspace_file(path: String) -> Result<String, String> {
    std::fs::read_to_string(&path).map_err(|e| format!("Failed to read workspace '{path}': {e}"))
}

#[derive(Debug, Serialize, serde::Deserialize)]
struct BatchFileResult {
    file: String,
    duration_sec: f64,
    detections_count: usize,
    summary: String,
    error: Option<String>,
}

#[tauri::command]
async fn batch_process_folder(folder: String, method: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let dir = PathBuf::from(&folder);
        if !dir.is_dir() {
            return Err(format!("Folder does not exist: '{folder}'"));
        }
        let exts = [
            "wav", "xwav", "flac", "mp3", "ogg", "m4a", "aac", "aiff", "aif",
        ];
        let mut files: Vec<PathBuf> = Vec::new();
        let entries = std::fs::read_dir(&dir)
            .map_err(|e| format!("Failed to read directory '{folder}': {e}"))?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                let ok = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| exts.contains(&e.to_ascii_lowercase().as_str()))
                    .unwrap_or(false);
                if ok {
                    files.push(p);
                }
            }
        }
        files.sort();
        run_batch_paths(files, method)
    })
    .await
    .map_err(|e| format!("Batch task failed: {e}"))?
}

#[tauri::command]
async fn batch_process_files(paths: Vec<String>, method: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let files: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
        run_batch_paths(files, method)
    })
    .await
    .map_err(|e| format!("Batch task failed: {e}"))?
}

fn run_batch_paths(files: Vec<PathBuf>, method: String) -> Result<String, String> {
    let mut results = Vec::with_capacity(files.len());
    for file_path in files {
        let fname = file_path.display().to_string();
        let mut temp = SonicletEngine::new("BatchProcessor");
        match UniversalAudioSource::open(&file_path, &temp.log) {
            Ok(src) => {
                let dur = src.meta.duration_sec;
                let nyq = (src.meta.sample_rate as f64) * 0.5;
                if let Err(e) = temp.load_source(fname.clone(), src) {
                    results.push(BatchFileResult {
                        file: fname,
                        duration_sec: dur,
                        detections_count: 0,
                        summary: String::new(),
                        error: Some(e),
                    });
                    continue;
                }
                let op = method.trim().to_ascii_lowercase();
                match op.as_str() {
                    "ltsa" | "batchltsa" => match temp.compute_full_ltsa_streaming(0, 1024, None) {
                        Ok(bytes) => {
                            let (cols, rows) = if bytes.len() >= 8 {
                                (
                                    u32::from_le_bytes(bytes[0..4].try_into().unwrap_or([0; 4]))
                                        as usize,
                                    u32::from_le_bytes(bytes[4..8].try_into().unwrap_or([0; 4]))
                                        as usize,
                                )
                            } else {
                                (0, 0)
                            };
                            results.push(BatchFileResult {
                                file: fname,
                                duration_sec: dur,
                                detections_count: cols,
                                summary: format!("LTSA {cols}×{rows} ({dur:.1} s)"),
                                error: None,
                            });
                        }
                        Err(e) => results.push(BatchFileResult {
                            file: fname,
                            duration_sec: dur,
                            detections_count: 0,
                            summary: String::new(),
                            error: Some(e),
                        }),
                    },
                    "trihyb" | "hms" | "soundscape" => {
                        match temp.compute_soundscape_and_diel_with_progress(
                            0,
                            "[]".into(),
                            Some("median".into()),
                            |_| {},
                        ) {
                            Ok(json) => {
                                let parsed: Result<engine::SoundscapeDielResponse, _> =
                                    serde_json::from_str(&json);
                                match parsed {
                                    Ok(sc) => results.push(BatchFileResult {
                                        file: fname,
                                        duration_sec: dur,
                                        detections_count: sc.hms_bins.len(),
                                        summary: format!(
                                            "TriHyb HMS {} bands · ACI {:.1}",
                                            sc.hms_bins.len(),
                                            sc.ecoacoustic.aci
                                        ),
                                        error: None,
                                    }),
                                    Err(e) => results.push(BatchFileResult {
                                        file: fname,
                                        duration_sec: dur,
                                        detections_count: 0,
                                        summary: String::new(),
                                        error: Some(e.to_string()),
                                    }),
                                }
                            }
                            Err(e) => results.push(BatchFileResult {
                                file: fname,
                                duration_sec: dur,
                                detections_count: 0,
                                summary: String::new(),
                                error: Some(e),
                            }),
                        }
                    }
                    "flowchart" => {
                        let preset_json = temp
                            .list_flowchart_presets()
                            .ok()
                            .and_then(|arr| {
                                serde_json::from_str::<Vec<serde_json::Value>>(&arr).ok()
                            })
                            .and_then(|mut v| {
                                if v.is_empty() {
                                    None
                                } else {
                                    Some(v.remove(0).to_string())
                                }
                            });
                        match preset_json {
                            Some(gjson) => match temp.run_flowchart(gjson, 0, 0.0, dur) {
                                Ok(json) => {
                                    let parsed: Result<engine::FlowchartRunResponse, _> =
                                        serde_json::from_str(&json);
                                    match parsed {
                                        Ok(r) => results.push(BatchFileResult {
                                            file: fname,
                                            duration_sec: dur,
                                            detections_count: r.detections.len(),
                                            summary: format!(
                                                "Flowchart {} stages · {} detections ({:.1} ms)",
                                                r.node_reports.len(),
                                                r.detections.len(),
                                                r.compute_ms
                                            ),
                                            error: None,
                                        }),
                                        Err(e) => results.push(BatchFileResult {
                                            file: fname,
                                            duration_sec: dur,
                                            detections_count: 0,
                                            summary: String::new(),
                                            error: Some(e.to_string()),
                                        }),
                                    }
                                }
                                Err(e) => results.push(BatchFileResult {
                                    file: fname,
                                    duration_sec: dur,
                                    detections_count: 0,
                                    summary: String::new(),
                                    error: Some(e),
                                }),
                            },
                            None => results.push(BatchFileResult {
                                file: fname,
                                duration_sec: dur,
                                detections_count: 0,
                                summary: String::new(),
                                error: Some("No flowchart presets available".into()),
                            }),
                        }
                    }
                    "decimate" => match temp.decimate_audio_wav_bytes(0, 4) {
                        Ok(bytes) => results.push(BatchFileResult {
                            file: fname,
                            duration_sec: dur,
                            detections_count: 1,
                            summary: format!(
                                "Decimated 4× WAV ready ({:.1} KB @ {:.1} kHz)",
                                bytes.len() as f64 / 1024.0,
                                (nyq * 2.0) / 4000.0
                            ),
                            error: None,
                        }),
                        Err(e) => results.push(BatchFileResult {
                            file: fname,
                            duration_sec: dur,
                            detections_count: 0,
                            summary: String::new(),
                            error: Some(e),
                        }),
                    },
                    _ => {
                        let det_method = if op == "clips" {
                            "bled".to_string()
                        } else {
                            method.clone()
                        };
                        match temp.run_detector_chunked(
                            det_method,
                            0,
                            0.0,
                            dur,
                            50.0_f64.min(nyq * 0.2),
                            (nyq * 0.9).max(500.0),
                            6.0,
                            false,
                            false,
                            true,
                            None,
                        ) {
                            Ok(json) => {
                                let parsed: Result<engine::DetectorRunResponse, _> =
                                    serde_json::from_str(&json);
                                match parsed {
                                    Ok(r) => results.push(BatchFileResult {
                                        file: fname,
                                        duration_sec: dur,
                                        detections_count: r.detections.len(),
                                        summary: if op == "clips" {
                                            format!(
                                                "{} clip candidate(s) detected across {dur:.1} s",
                                                r.detections.len()
                                            )
                                        } else {
                                            r.summary
                                        },
                                        error: None,
                                    }),
                                    Err(e) => results.push(BatchFileResult {
                                        file: fname,
                                        duration_sec: dur,
                                        detections_count: 0,
                                        summary: String::new(),
                                        error: Some(e.to_string()),
                                    }),
                                }
                            }
                            Err(e) => results.push(BatchFileResult {
                                file: fname,
                                duration_sec: dur,
                                detections_count: 0,
                                summary: String::new(),
                                error: Some(e),
                            }),
                        }
                    }
                }
            }
            Err(e) => results.push(BatchFileResult {
                file: fname,
                duration_sec: 0.0,
                detections_count: 0,
                summary: String::new(),
                error: Some(e.to_string()),
            }),
        }
    }
    serde_json::to_string(&results).map_err(|e| e.to_string())
}

#[tauri::command]
async fn generate_clips_to_dir(
    state: State<'_, AppState>,
    out_dir: String,
    selections_json: String,
    pad_sec: f64,
) -> Result<String, String> {
    let snap = clone_fast_snapshot(&state)?;
    tauri::async_runtime::spawn_blocking(move || {
        let selections: Vec<SelectionRecord> = serde_json::from_str(&selections_json)
            .map_err(|e| format!("Invalid selections JSON: {e}"))?;
        let sr = snap.source.meta.sample_rate as f64;
        let total_dur = snap.source.meta.duration_sec;
        let pad = pad_sec.clamp(0.0, 5.0);

        let mut out_paths: Vec<String> = Vec::with_capacity(selections.len());
        for s in &selections {
            let w_start = (s.begin_time_sec - pad).max(0.0);
            let w_end = (s.end_time_sec + pad).min(total_dur).max(w_start + 0.02);
            let start_frame = (w_start * sr).floor() as u64;
            let frame_count = (((w_end - w_start) * sr).ceil() as usize).clamp(1, 1_500_000);
            let samples = snap
                .source
                .read_channel_page(0, start_frame, frame_count)
                .map_err(|e| format!("Failed reading clip window: {e}"))?;
            let rel_ev = DetectionEvent {
                start_sec: (s.begin_time_sec - w_start).max(0.0),
                end_sec: (s.end_time_sec - w_start).max(0.02),
                low_freq_hz: s.low_freq_hz,
                high_freq_hz: s.high_freq_hz,
                peak_freq_hz: s.peak_freq_hz,
                snr_db: 0.0,
                confidence: s.confidence,
                label: s.label.clone(),
                detector: s.detector_source.clone(),
                notes: s.notes.clone(),
            };
            let paths = export_detection_clips(&samples, sr, &[rel_ev], Path::new(&out_dir), 0.0)
                .map_err(|e| format!("Clip export failed: {e}"))?;
            for p in paths {
                out_paths.push(p.display().to_string());
            }
        }
        serde_json::to_string(&out_paths).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("Clip export task failed: {e}"))?
}

#[tauri::command]
fn start_live_capture(state: State<'_, AppState>) -> Result<String, String> {
    state.audio.start_live_capture(15)
}

#[tauri::command]
fn stop_live_capture(state: State<'_, AppState>) -> Result<String, String> {
    state.audio.stop_live_capture()?;
    Ok("stopped".into())
}

#[tauri::command]
fn poll_live_frame(state: State<'_, AppState>) -> Result<String, String> {
    let snap = state.audio.poll_live_frame()?;
    serde_json::to_string(&snap).map_err(|e| e.to_string())
}

#[tauri::command]
fn start_live_recording(state: State<'_, AppState>) -> Result<String, String> {
    state.audio.start_live_recording()?;
    Ok("recording".into())
}

#[tauri::command]
fn stop_live_recording(state: State<'_, AppState>) -> Result<String, String> {
    let (samples, sr) = state.audio.stop_live_recording_and_take()?;
    let dur_sec = samples.len() as f64 / sr.max(1) as f64;
    let count = samples.len();
    *state
        .last_recording
        .lock()
        .map_err(|_| "Recording lock poisoned".to_string())? = Some((samples, sr));
    serde_json::to_string(&serde_json::json!({
        "sample_rate": sr,
        "samples": count,
        "duration_sec": dur_sec,
    }))
    .map_err(|e| e.to_string())
}

#[tauri::command]
fn save_live_recording_wav(state: State<'_, AppState>, path: String) -> Result<String, String> {
    let guard = state
        .last_recording
        .lock()
        .map_err(|_| "Recording lock poisoned".to_string())?;
    let (samples, sr) = guard
        .as_ref()
        .ok_or_else(|| "No recorded audio buffer available to save".to_string())?;
    state
        .audio
        .save_recorded_wav(PathBuf::from(&path), samples.clone(), *sr)?;
    Ok(path)
}

#[tauri::command]
async fn load_live_recording_to_workspace(
    state: State<'_, AppState>,
    name: Option<String>,
) -> Result<String, String> {
    let wav = {
        let guard = state
            .last_recording
            .lock()
            .map_err(|_| "Recording lock poisoned".to_string())?;
        let (samples, sr) = guard
            .as_ref()
            .ok_or_else(|| "No recorded audio buffer available".to_string())?;
        let n = samples.len();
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
        for &v in samples {
            let q = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            wav.extend_from_slice(&q.to_le_bytes());
        }
        wav
    };
    let clip_name = name.unwrap_or_else(|| "live_capture.wav".into());
    run_engine_blocking_and_sync(&state, move |eng| eng.open_audio_bytes(clip_name, wav)).await
}

fn install_crash_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let log_dir = resolve_crash_log_dir();
        let _ = std::fs::create_dir_all(&log_dir);
        let ts = chrono::Utc::now().format("%Y%m%d-%H%M%S");
        let path = log_dir.join(format!("crash-{ts}.log"));
        let msg = format!(
            "Soniclet v1.0.0 Panic Report ({})\n{}\n",
            chrono::Utc::now().to_rfc3339(),
            info
        );
        let _ = std::fs::write(&path, msg);
    }));
}

fn main() {
    install_crash_panic_hook();
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_opener::init())
        .manage(AppState::new())
        .invoke_handler(tauri::generate_handler![
            open_audio_bytes,
            open_audio_path,
            load_demo_clip,
            get_waveform_window,
            close_audio,
            set_calibration,
            load_tf_text,
            clear_calibration,
            compute_spectrogram_tile,
            compute_transform_tile,
            compute_full_ltsa_streaming,
            get_playback_pcm,
            list_regional_presets,
            run_detector,
            run_detector_chunked,
            get_viewport_telemetry,
            export_tpws_mat_bytes,
            cancel_active_operation,
            decimate_audio_wav_bytes,
            run_live_detector_smoke_test,
            compute_selection_metrics,
            compute_soundscape_and_diel,
            list_flowchart_presets,
            run_flowchart,
            train_ai_model,
            build_similarity_and_pca,
            search_similar,
            get_provenance_json,
            run_live_self_test,
            export_certificate_pdf_bytes,
            export_references_text,
            build_repro_pack_zip_bytes,
            export_selections_text,
            get_telemetry,
            set_memory_budget,
            clear_caches,
            set_hpss_mode,
            set_pcen_params,
            run_segmentation_scan,
            import_pgdf_bytes,
            compute_pitch_contour,
            analyze_traced_contour,
            localize_3d_tdoa,
            solve_tma_bearings,
            estimate_multipath_range,
            compute_sonar_range,
            compute_presence_bouts,
            inspect_detection_microscope,
            load_synthetic_proof_scene,
            reclassify_clicks_offline,
            get_storage_stats,
            clear_crash_logs,
            save_user_settings_file,
            load_user_settings_file,
            play_range,
            set_playback_volume,
            get_playback_state,
            stop_playback,
            open_popout_window,
            open_bundled_pdf,
            save_workspace_file,
            load_workspace_file,
            batch_process_folder,
            batch_process_files,
            generate_clips_to_dir,
            start_live_capture,
            stop_live_capture,
            poll_live_frame,
            start_live_recording,
            stop_live_recording,
            save_live_recording_wav,
            load_live_recording_to_workspace,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Soniclet desktop application");
}

#[cfg(test)]
mod batch_dispatch_tests {
    use super::*;

    #[test]
    fn batch_process_paths_dispatches_ltsa_trihyb_flowchart_and_bled() {
        let sr = 16_000u32;
        let n = (sr * 2) as usize;
        let mut pcm = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / sr as f64;
            pcm.push((0.25 * (2.0 * std::f64::consts::PI * 1000.0 * t).sin() * 32767.0) as i16);
        }
        let dir = std::env::temp_dir().join(format!("soniclet_batch_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let wav_path = dir.join("batch_probe.wav");
        soniclet_io::xwav::write_xwav_i16(&wav_path, sr, 1, &pcm, None).unwrap();

        for (op, expected_token) in [
            ("ltsa", "LTSA"),
            ("trihyb", "TriHyb HMS"),
            ("flowchart", "Flowchart"),
            ("decimate", "Decimated"),
            ("bled", "BLED"),
        ] {
            let out = run_batch_paths(vec![wav_path.clone()], op.to_string()).unwrap();
            let parsed: Vec<BatchFileResult> = serde_json::from_str(&out).unwrap();
            assert_eq!(parsed.len(), 1);
            assert!(
                parsed[0].error.is_none(),
                "Batch op '{op}' failed: {:?}",
                parsed[0].error
            );
            assert!(
                parsed[0].summary.contains(expected_token)
                    || op == "bled" && !parsed[0].summary.is_empty(),
                "Batch op '{op}' summary '{}' did not match expected '{expected_token}'",
                parsed[0].summary
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
