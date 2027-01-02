pub use soniclet_engine as engine;

use engine::SonicletEngine;
use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;

/// Browser WebAssembly bridge for Soniclet v1.0.0 (2027) — exact contract parity with Tauri v2 IPC.
#[wasm_bindgen]
pub struct SonicletWasmEngine {
    inner: SonicletEngine,
}

impl Default for SonicletWasmEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl SonicletWasmEngine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: SonicletEngine::new("WebAssembly (soniclet-wasm)"),
        }
    }

    pub fn open_audio_bytes(&mut self, name: String, bytes: Vec<u8>) -> Result<String, JsValue> {
        self.inner
            .open_audio_bytes(name, bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn get_waveform_window(
        &self,
        channel: usize,
        start_sec: f64,
        end_sec: f64,
        bins: usize,
    ) -> Result<String, JsValue> {
        self.inner
            .get_waveform_window(channel, start_sec, end_sec, bins)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn close_audio(&mut self) -> Result<String, JsValue> {
        self.inner.close_audio().map_err(|e| JsValue::from_str(&e))
    }

    pub fn set_calibration(
        &mut self,
        enabled: bool,
        sensitivity_db: f64,
        preamp_gain_db: f64,
        adc_v_peak: f64,
        medium: Option<String>,
    ) -> Result<String, JsValue> {
        self.inner
            .set_calibration(enabled, sensitivity_db, preamp_gain_db, adc_v_peak, medium)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn load_tf_text(
        &mut self,
        name: String,
        text: String,
        medium: Option<String>,
    ) -> Result<String, JsValue> {
        self.inner
            .load_tf_text(name, text, medium)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn clear_calibration(&mut self) -> Result<String, JsValue> {
        self.inner
            .clear_calibration()
            .map_err(|e| JsValue::from_str(&e))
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
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .compute_spectrogram_tile(
                channel,
                start_sec,
                span_sec,
                nfft,
                window_len,
                overlap_pct,
                window_kind,
                filter_mode,
                filter_low_hz,
                filter_high_hz,
                shrimp_veto,
                denoise_enabled,
                denoise_strength,
                ab_bypass,
                interactive,
            )
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    pub fn compute_transform_tile(
        &mut self,
        kind: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
        nfft: usize,
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .compute_transform_tile(kind, channel, start_sec, span_sec, nfft)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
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
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .get_playback_pcm(
                channel,
                start_sec,
                span_sec,
                speed_factor,
                heterodyne,
                carrier_hz,
                filter_mode,
                filter_low_hz,
                filter_high_hz,
                shrimp_veto,
                denoise_enabled,
                ab_bypass,
                volume,
            )
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    pub fn list_regional_presets(&self) -> Result<String, JsValue> {
        self.inner
            .list_regional_presets()
            .map_err(|e| JsValue::from_str(&e))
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
    ) -> Result<String, JsValue> {
        self.inner
            .run_detector(
                method,
                channel,
                start_sec,
                span_sec,
                low_hz,
                high_hz,
                snr_db,
                shrimp_veto,
                denoise_enabled,
            )
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn compute_selection_metrics(
        &mut self,
        channel: usize,
        start_sec: f64,
        end_sec: f64,
        low_hz: f64,
        high_hz: f64,
    ) -> Result<String, JsValue> {
        self.inner
            .compute_selection_metrics(channel, start_sec, end_sec, low_hz, high_hz)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn compute_soundscape_and_diel(
        &mut self,
        channel: usize,
        selections_json: String,
        welch_mode: Option<String>,
    ) -> Result<String, JsValue> {
        self.inner
            .compute_soundscape_and_diel(channel, selections_json, welch_mode)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn list_flowchart_presets(&self) -> Result<String, JsValue> {
        self.inner
            .list_flowchart_presets()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn run_flowchart(
        &mut self,
        graph_json: String,
        channel: usize,
        start_sec: f64,
        span_sec: f64,
    ) -> Result<String, JsValue> {
        self.inner
            .run_flowchart(graph_json, channel, start_sec, span_sec)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn train_ai_model(
        &mut self,
        arch: String,
        selections_json: String,
        channel: usize,
        epochs: usize,
        opts_json: Option<String>,
    ) -> Result<String, JsValue> {
        self.inner
            .train_ai_model(arch, selections_json, channel, epochs, opts_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn build_similarity_and_pca(
        &mut self,
        selections_json: String,
        channel: usize,
        k: usize,
    ) -> Result<String, JsValue> {
        self.inner
            .build_similarity_and_pca(selections_json, channel, k)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn search_similar(
        &mut self,
        start_sec: f64,
        end_sec: f64,
        channel: usize,
        top_k: usize,
    ) -> Result<String, JsValue> {
        self.inner
            .search_similar(start_sec, end_sec, channel, top_k)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn get_provenance_json(&self) -> String {
        self.inner.get_provenance_json()
    }

    pub fn run_live_self_test(&mut self) -> Result<String, JsValue> {
        self.inner
            .run_live_self_test()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn export_certificate_pdf_bytes(&mut self) -> Uint8Array {
        let bytes = self.inner.export_certificate_pdf_bytes();
        Uint8Array::from(bytes.as_slice())
    }

    pub fn export_references_text(&self, format: String) -> String {
        self.inner.export_references_text(format)
    }

    pub fn build_repro_pack_zip_bytes(
        &mut self,
        selections_json: String,
        settings_json: String,
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .build_repro_pack_zip_bytes(selections_json, settings_json)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    pub fn export_selections_text(
        &self,
        format: String,
        selections_json: String,
    ) -> Result<String, JsValue> {
        self.inner
            .export_selections_text(format, selections_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn get_telemetry(&self) -> Result<String, JsValue> {
        self.inner
            .get_telemetry()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn set_memory_budget(&mut self, budget_mb: usize) -> Result<String, JsValue> {
        self.inner
            .set_memory_budget(budget_mb)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn clear_caches(&mut self) -> Result<String, JsValue> {
        self.inner.clear_caches().map_err(|e| JsValue::from_str(&e))
    }

    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .get_playback_pcm_chunk(
                channel,
                start_sec,
                span_sec,
                speed_factor,
                heterodyne,
                carrier_hz,
                filter_mode,
                filter_low_hz,
                filter_high_hz,
                shrimp_veto,
                denoise_enabled,
                ab_bypass,
                volume,
                locked_dc,
                locked_peak,
            )
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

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
    ) -> Result<String, JsValue> {
        self.inner
            .run_detector_chunked(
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
            )
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn export_tpws_mat_bytes(&self) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .export_tpws_mat_bytes()
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    pub fn cancel_active_operation(&self) {
        self.inner.cancel_active_operation();
    }

    pub fn decimate_audio_wav_bytes(
        &mut self,
        channel: usize,
        factor: usize,
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .decimate_audio_wav_bytes(channel, factor)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    pub fn run_live_detector_smoke_test(&mut self) -> Result<String, JsValue> {
        self.inner
            .run_live_detector_smoke_test()
            .map_err(|e| JsValue::from_str(&e))
    }

    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<String, JsValue> {
        self.inner
            .start_detector_job(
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
            )
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn step_detector_chunk(&mut self) -> Result<String, JsValue> {
        self.inner
            .step_detector_chunk()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn cancel_detector_job(&mut self) -> Result<String, JsValue> {
        self.inner
            .cancel_detector_job()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn finish_detector_job(&mut self) -> Result<String, JsValue> {
        self.inner
            .finish_detector_job()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn compute_full_ltsa_streaming(
        &mut self,
        channel: usize,
        nfft: usize,
        tave_sec: Option<f64>,
    ) -> Result<Uint8Array, JsValue> {
        let bytes = self
            .inner
            .compute_full_ltsa_streaming(channel, nfft, tave_sec)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    pub fn set_hpss_mode(&mut self, mode: String) -> Result<String, JsValue> {
        self.inner
            .set_hpss_mode(mode)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn set_pcen_params(
        &mut self,
        time_constant_sec: f64,
        gain: f64,
        bias: f64,
        power: f64,
    ) -> Result<String, JsValue> {
        self.inner
            .set_pcen_params(time_constant_sec, gain, bias, power)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn run_segmentation_scan(
        &mut self,
        channel: Option<usize>,
        start_sec: f64,
        span_sec: f64,
        threshold: f64,
    ) -> Result<String, JsValue> {
        self.inner
            .run_segmentation_scan(channel, start_sec, span_sec, threshold)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn import_pgdf_bytes(
        &self,
        bytes: Vec<u8>,
        fallback_sr: Option<u32>,
    ) -> Result<String, JsValue> {
        self.inner
            .import_pgdf_bytes(bytes, fallback_sr)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn compute_pitch_contour(
        &mut self,
        channel: Option<usize>,
        start_sec: f64,
        span_sec: f64,
        min_f0_hz: f64,
        max_f0_hz: f64,
    ) -> Result<String, JsValue> {
        self.inner
            .compute_pitch_contour(
                channel.unwrap_or(0),
                start_sec,
                span_sec,
                min_f0_hz,
                max_f0_hz,
            )
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn analyze_traced_contour(
        &mut self,
        channel: Option<usize>,
        points_json: String,
    ) -> Result<String, JsValue> {
        self.inner
            .analyze_traced_contour(channel.unwrap_or(0), points_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn localize_3d_tdoa(
        &self,
        hydrophones_json: String,
        tdoas_json: String,
        sound_speed: f64,
    ) -> Result<String, JsValue> {
        self.inner
            .localize_3d_tdoa(hydrophones_json, tdoas_json, sound_speed)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn solve_tma_bearings(&self, observations_json: String) -> Result<String, JsValue> {
        self.inner
            .solve_tma_bearings(observations_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn estimate_multipath_range(
        &mut self,
        channel: Option<usize>,
        start_sec: f64,
        span_sec: f64,
        hydrophone_depth_m: f64,
        water_depth_m: f64,
        sound_speed: f64,
    ) -> Result<String, JsValue> {
        self.inner
            .estimate_multipath_range(
                channel.unwrap_or(0),
                start_sec,
                span_sec,
                hydrophone_depth_m,
                water_depth_m,
                sound_speed,
            )
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn compute_sonar_range(&self, req_json: String) -> Result<String, JsValue> {
        self.inner
            .compute_sonar_range(req_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn compute_presence_bouts(
        &self,
        times_json: String,
        total_duration_sec: f64,
        bin_sec: f64,
        max_bout_gap_sec: f64,
    ) -> Result<String, JsValue> {
        self.inner
            .compute_presence_bouts(times_json, total_duration_sec, bin_sec, max_bout_gap_sec)
            .map_err(|e| JsValue::from_str(&e))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inspect_detection_microscope(
        &mut self,
        channel: Option<usize>,
        start_sec: f64,
        end_sec: f64,
        low_hz: f64,
        high_hz: f64,
        label: String,
        detector: String,
        snr_db: f64,
    ) -> Result<String, JsValue> {
        self.inner
            .inspect_detection_microscope(
                channel.unwrap_or(0),
                start_sec,
                end_sec,
                low_hz,
                high_hz,
                label,
                detector,
                snr_db,
            )
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn load_synthetic_proof_scene(
        &mut self,
        scene_id: String,
        snr_db: f64,
    ) -> Result<String, JsValue> {
        self.inner
            .load_synthetic_proof_scene(scene_id, snr_db)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn reclassify_clicks_offline(
        &mut self,
        mode: String,
        params_json: Option<String>,
    ) -> Result<String, JsValue> {
        self.inner
            .reclassify_clicks_offline(mode, params_json)
            .map_err(|e| JsValue::from_str(&e))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_viewport_telemetry(
        &self,
        channel: usize,
        start_sec: f64,
        end_sec: f64,
        method: String,
        low_hz: f64,
        high_hz: f64,
        snr_db: f64,
        shrimp_veto: bool,
    ) -> Result<String, JsValue> {
        self.inner
            .get_viewport_telemetry(
                channel,
                start_sec,
                end_sec,
                method,
                low_hz,
                high_hz,
                snr_db,
                shrimp_veto,
            )
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn start_soundscape_job(
        &mut self,
        channel: usize,
        selections_json: String,
        welch_mode: Option<String>,
    ) -> Result<String, JsValue> {
        self.inner
            .start_soundscape_job(channel, selections_json, welch_mode)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn step_soundscape_chunk(&mut self) -> Result<String, JsValue> {
        self.inner
            .step_soundscape_chunk()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn cancel_soundscape_job(&mut self) -> Result<String, JsValue> {
        self.inner
            .cancel_soundscape_job()
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn finish_soundscape_job(&mut self) -> Result<String, JsValue> {
        self.inner
            .finish_soundscape_job()
            .map_err(|e| JsValue::from_str(&e))
    }
}
