use crate::types::{merge_spans, DetectionEvent};
use serde::{Deserialize, Serialize};
use soniclet_dsp::LtsaResult;

/// Scripps Triton `Ship-Detector` inspired low-frequency vessel transit detector over LTSA data.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShipDetectorConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Minimum dB rise above rolling ambient median in the vessel band.
    pub snr_threshold_db: f64,
    /// Rolling ambient background window (seconds; typically 1800–7200 s for ships).
    pub background_window_sec: f64,
    /// Minimum sustained transit duration (seconds; typically 120–600 s).
    pub min_duration_sec: f64,
    pub max_duration_sec: f64,
    pub merge_gap_sec: f64,
}

impl Default for ShipDetectorConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 20.0,
            high_freq_hz: 500.0,
            snr_threshold_db: 5.0,
            background_window_sec: 3600.0,
            min_duration_sec: 120.0,
            max_duration_sec: 14_400.0,
            merge_gap_sec: 60.0,
        }
    }
}

/// Detect sustained low-frequency vessel/ship transits across an LTSA matrix.
pub fn run_ship_detector(ltsa: &LtsaResult, cfg: &ShipDetectorConfig) -> Vec<DetectionEvent> {
    if ltsa.ntime < 3
        || ltsa.nfreq < 2
        || ltsa.freqs_hz.len() < ltsa.nfreq
        || ltsa.times_sec.len() < ltsa.ntime
        || ltsa.data_db_f32.len() < ltsa.ntime.saturating_mul(ltsa.nfreq)
        || !cfg.low_freq_hz.is_finite()
        || !cfg.high_freq_hz.is_finite()
        || cfg.low_freq_hz < 0.0
        || cfg.high_freq_hz <= cfg.low_freq_hz
        || !cfg.snr_threshold_db.is_finite()
        || cfg.snr_threshold_db < 0.0
        || !cfg.background_window_sec.is_finite()
        || cfg.background_window_sec <= 0.0
    {
        return Vec::new();
    }

    let k_lo = ltsa
        .freqs_hz
        .partition_point(|&f| f < cfg.low_freq_hz)
        .min(ltsa.nfreq - 1);
    let k_hi = ltsa
        .freqs_hz
        .partition_point(|&f| f <= cfg.high_freq_hz)
        .clamp(k_lo + 1, ltsa.nfreq);

    let dt = (ltsa.times_sec[1] - ltsa.times_sec[0]).max(1e-3);
    let max_freq = ltsa.freqs_hz.last().copied().unwrap_or(0.0);

    let compute_band_db = |f_lo: f64, f_hi: f64| -> Vec<f64> {
        let bl = ltsa
            .freqs_hz
            .partition_point(|&f| f < f_lo)
            .min(ltsa.nfreq - 1);
        let bh = ltsa
            .freqs_hz
            .partition_point(|&f| f <= f_hi)
            .clamp(bl + 1, ltsa.nfreq);
        let mut out = Vec::with_capacity(ltsa.ntime);
        for t in 0..ltsa.ntime {
            let base = t * ltsa.nfreq;
            let mut p_sum = 0.0;
            for k in bl..bh {
                let db = ltsa.data_db_f32[base + k] as f64;
                // Non-finite bins (e.g. NaN-masked disk noise upstream) count
                // as silence, never as infinite power.
                p_sum += if db.is_finite() {
                    10.0_f64.powf(db.clamp(-300.0, 300.0) / 10.0)
                } else {
                    0.0
                };
            }
            out.push(10.0 * (p_sum / (bh - bl) as f64).max(1e-300).log10());
        }
        out
    };

    // Average linear power across the vessel frequency band per LTSA column
    let band_db = compute_band_db(cfg.low_freq_hz, cfg.high_freq_hz);

    let half_win =
        (((cfg.background_window_sec / dt) * 0.5).round().max(2.0) as usize).min(ltsa.ntime);

    // Rolling 20th-percentile ambient floor (Solsona-Berga et al. 2020) so a sustained
    // vessel transit occupying 30-45% of a recording does not bias its own baseline upward,
    // followed by 3-column median smoothing to reject isolated transient wave/flow spikes.
    let compute_smoothed_snr = |series: &[f64]| -> Vec<f64> {
        let mut raw = Vec::with_capacity(series.len());
        let mut buf = Vec::with_capacity((2 * half_win + 1).min(series.len()));
        for t in 0..series.len() {
            let lo = t.saturating_sub(half_win);
            let hi = (t + half_win + 1).min(series.len());
            buf.clear();
            buf.extend_from_slice(&series[lo..hi]);
            buf.sort_by(|a, b| a.total_cmp(b));
            let ambient = buf[buf.len() / 5];
            raw.push(series[t] - ambient);
        }
        if raw.len() < 3 {
            return raw;
        }
        let mut smooth = vec![0.0_f64; raw.len()];
        smooth[0] = raw[0];
        smooth[raw.len() - 1] = raw[raw.len() - 1];
        for i in 1..(raw.len() - 1) {
            let mut tri = [raw[i - 1], raw[i], raw[i + 1]];
            tri.sort_by(|a, b| a.total_cmp(b));
            smooth[i] = tri[1];
        }
        smooth
    };

    let snr_lo = compute_smoothed_snr(&band_db);

    // For broadband recordings (>= 1.5 kHz Nyquist), apply Solsona-Berga (2020) 3-band
    // vessel signature: Band 1 (20-500 Hz), Band 2 (100-500 Hz blade-rate), Band 3
    // (500-3000 Hz propeller cavitation). Rejects pure <80 Hz surf/flow surges while
    // cleanly capturing shallow-water coastal vessels whose low-freq waveguide cuts off.
    let snr: Vec<f64> = if max_freq >= 1500.0 && cfg.high_freq_hz >= 200.0 {
        let mid_db = compute_band_db(100.0, cfg.high_freq_hz.min(500.0));
        let cav_db = compute_band_db(500.0, max_freq.min(3000.0));
        let snr_mid = compute_smoothed_snr(&mid_db);
        let snr_cav = compute_smoothed_snr(&cav_db);
        (0..ltsa.ntime)
            .map(|t| {
                if snr_mid[t] < 1.2 && snr_cav[t] < 2.2 {
                    0.0
                } else {
                    let cav_eff = if snr_mid[t] >= 1.0 && snr_cav[t] >= 2.2 {
                        snr_cav[t] * 1.75
                    } else {
                        0.0
                    };
                    snr_lo[t].max(cav_eff)
                }
            })
            .collect()
    } else {
        snr_lo
    };

    let mut spans = Vec::new();
    let mut active = false;
    let mut s_idx = 0usize;
    let mut peak = 0.0f64;

    for t in 0..ltsa.ntime {
        if snr[t] >= cfg.snr_threshold_db {
            if !active {
                active = true;
                s_idx = t;
                peak = snr[t];
            } else {
                peak = peak.max(snr[t]);
            }
        } else if active {
            spans.push((
                (ltsa.times_sec[s_idx] - 0.5 * dt).max(0.0),
                ltsa.times_sec[t - 1] + 0.5 * dt,
                peak,
            ));
            active = false;
        }
    }
    if active {
        spans.push((
            (ltsa.times_sec[s_idx] - 0.5 * dt).max(0.0),
            ltsa.times_sec[ltsa.ntime - 1] + 0.5 * dt,
            peak,
        ));
    }

    merge_spans(
        spans,
        cfg.min_duration_sec,
        cfg.max_duration_sec,
        cfg.merge_gap_sec,
    )
    .into_iter()
    .map(|(start_sec, end_sec, snr_db)| {
        // Loudest in-band bin inside the span, not the band midpoint.
        let t0 = ltsa
            .times_sec
            .partition_point(|&t| t < start_sec)
            .min(ltsa.ntime - 1);
        let t1 = ltsa
            .times_sec
            .partition_point(|&t| t <= end_sec)
            .clamp(t0 + 1, ltsa.ntime);
        let mut peak_hz = 0.5 * (cfg.low_freq_hz + cfg.high_freq_hz);
        let mut peak_db = f32::NEG_INFINITY;
        for tt in t0..t1 {
            for k in k_lo..k_hi {
                let db = ltsa.data_db_f32[tt * ltsa.nfreq + k];
                if db.is_finite() && db > peak_db {
                    peak_db = db;
                    peak_hz = ltsa.freqs_hz[k];
                }
            }
        }
        DetectionEvent {
            start_sec,
            end_sec,
            low_freq_hz: cfg.low_freq_hz,
            high_freq_hz: cfg.high_freq_hz,
            peak_freq_hz: Some(peak_hz),
            snr_db,
            confidence: (snr_db / (cfg.snr_threshold_db + 10.0)).clamp(0.0, 1.0),
            label: "Vessel_Transit".into(),
            detector: "ShipDetector".into(),
            notes: format!(
                "Duration {:.0} s, +{:.1} dB above ambient",
                end_sec - start_sec,
                snr_db
            ),
        }
    })
    .collect()
}
