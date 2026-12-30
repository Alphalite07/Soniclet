use crate::types::{merge_spans, DetectionEvent};
use soniclet_dsp::SpectrogramResult;
use serde::{Deserialize, Serialize};

/// Raven Pro Band-Limited Energy Detector (BLED) configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BledConfig {
    pub low_freq_hz: f64,
    pub high_freq_hz: f64,
    /// Minimum signal-to-noise ratio (dB above rolling median background) to trigger.
    pub snr_threshold_db: f64,
    /// Rolling background window duration in seconds.
    pub background_window_sec: f64,
    /// Minimum event duration (seconds).
    pub min_duration_sec: f64,
    /// Maximum event duration (seconds).
    pub max_duration_sec: f64,
    /// Merge consecutive triggers separated by <= this gap (seconds).
    pub merge_gap_sec: f64,
    pub label: String,
}

impl Default for BledConfig {
    fn default() -> Self {
        Self {
            low_freq_hz: 500.0,
            high_freq_hz: 4000.0,
            snr_threshold_db: 6.0,
            background_window_sec: 10.0,
            min_duration_sec: 0.05,
            max_duration_sec: 30.0,
            merge_gap_sec: 0.15,
            label: "BLED_Event".into(),
        }
    }
}

/// Run Raven-style Band-Limited Energy Detector on a computed spectrogram.
pub fn run_bled(spec: &SpectrogramResult, cfg: &BledConfig) -> Vec<DetectionEvent> {
    if spec.ntime < 2
        || spec.nfreq < 2
        || spec.freqs_hz.len() < spec.nfreq
        || spec.times_sec.len() < spec.ntime
        || spec.psd_linear.len() < spec.ntime.saturating_mul(spec.nfreq)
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

    let k_lo = spec
        .freqs_hz
        .partition_point(|&f| f < cfg.low_freq_hz)
        .min(spec.nfreq - 1);
    let k_hi = spec
        .freqs_hz
        .partition_point(|&f| f <= cfg.high_freq_hz)
        .clamp(k_lo + 1, spec.nfreq);

    let dt = (spec.times_sec[1] - spec.times_sec[0]).max(1e-6);

    // Integrate linear band power per spectrogram column + track peak frequency bin
    let mut band_db = Vec::with_capacity(spec.ntime);
    let mut col_peak_hz = Vec::with_capacity(spec.ntime);
    for t in 0..spec.ntime {
        let base = t * spec.nfreq;
        let mut p_sum = 0.0;
        let mut best_k = k_lo;
        let mut best_p = -1.0;
        for k in k_lo..k_hi {
            let raw_p = spec.psd_linear[base + k];
            let p = if raw_p.is_finite() {
                raw_p.clamp(0.0, 1e300)
            } else if raw_p > 0.0 {
                1e300
            } else {
                0.0 // NaN / -inf -> no power
            };
            p_sum += p;
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }
        band_db.push(10.0 * p_sum.max(1e-300).log10());
        col_peak_hz.push(spec.freqs_hz[best_k]);
    }

    // Split-window guard-band OS-CFAR anchored by bimodal-aware global lower floor
    // (eliminates self-masking on long 8+ s baleen calls without false-positive inflation on noise).
    let k_bins = (k_hi - k_lo).max(1);
    let mut global_sorted = band_db.clone();
    global_sorted.sort_by(|a, b| a.total_cmp(b));
    let g_len = global_sorted.len();
    let global_q10 = global_sorted[(g_len / 10).min(g_len - 1)];
    let global_q50 = global_sorted[g_len / 2];
    let expected_spread_db = if k_bins == 1 {
        8.18
    } else {
        (1.2816 * 4.3429 / (k_bins as f64).sqrt()).min(8.18)
    };
    let high_occupancy = (global_q50 - global_q10) > (expected_spread_db + 2.5);
    let global_anchor = if high_occupancy {
        global_q10 + 0.5
    } else {
        global_q50
    };

    let half_win =
        (((cfg.background_window_sec / dt) * 0.5).round().max(4.0) as usize).min(spec.ntime);
    let guard_half = (((cfg.min_duration_sec.max(0.5) / dt) * 0.5).round() as usize)
        .min(half_win / 2);
    let mut snr_series = Vec::with_capacity(spec.ntime);
    let mut scratch = Vec::with_capacity((2 * half_win + 1).min(spec.ntime));

    for t in 0..spec.ntime {
        let lo = t.saturating_sub(half_win);
        let hi = (t + half_win + 1).min(spec.ntime);
        scratch.clear();
        let g_lo = t.saturating_sub(guard_half);
        let g_hi = (t + guard_half + 1).min(spec.ntime);
        if g_lo > lo {
            scratch.extend_from_slice(&band_db[lo..g_lo]);
        }
        if hi > g_hi {
            scratch.extend_from_slice(&band_db[g_hi..hi]);
        }
        if scratch.len() < 4 {
            scratch.clear();
            scratch.extend_from_slice(&band_db[lo..hi]);
        }
        scratch.sort_by(|a, b| a.total_cmp(b));
        let local_ref = if high_occupancy {
            scratch[scratch.len() / 5]
        } else {
            scratch[scratch.len() / 2]
        };
        let bg = local_ref.min(global_anchor + 1.5);
        snr_series.push(band_db[t] - bg);
    }

    // Schmitt-trigger hysteresis extraction (prevents mid-call dropout on fading whale calls)
    let on_thresh = cfg.snr_threshold_db;
    let off_thresh = (cfg.snr_threshold_db - 2.0).max(0.5 * cfg.snr_threshold_db);
    let mut raw_spans = Vec::new();
    let mut in_event = false;
    let mut start_idx = 0usize;
    let mut peak_snr = 0.0f64;

    for t in 0..spec.ntime {
        if !in_event {
            if snr_series[t] >= on_thresh {
                in_event = true;
                start_idx = t;
                peak_snr = snr_series[t];
            }
        } else if snr_series[t] >= off_thresh {
            peak_snr = peak_snr.max(snr_series[t]);
        } else {
            let s = (spec.times_sec[start_idx] - 0.5 * dt).max(0.0);
            let e = spec.times_sec[t - 1] + 0.5 * dt;
            raw_spans.push((s, e, peak_snr));
            in_event = false;
        }
    }
    if in_event {
        let s = (spec.times_sec[start_idx] - 0.5 * dt).max(0.0);
        let e = spec.times_sec[spec.ntime - 1] + 0.5 * dt;
        raw_spans.push((s, e, peak_snr));
    }

    let merged = merge_spans(
        raw_spans,
        cfg.min_duration_sec,
        cfg.max_duration_sec,
        cfg.merge_gap_sec,
    );

    merged
        .into_iter()
        .map(|(start_sec, end_sec, snr_db)| {
            // Find dominant frequency inside the merged detection span
            let t0 = spec
                .times_sec
                .partition_point(|&t| t < start_sec)
                .min(spec.ntime - 1);
            let t1 = spec
                .times_sec
                .partition_point(|&t| t <= end_sec)
                .clamp(t0 + 1, spec.ntime);
            let best_t = (t0..t1)
                .max_by(|&a, &b| snr_series[a].total_cmp(&snr_series[b]))
                .unwrap_or(t0);
            let conf = (snr_db / (cfg.snr_threshold_db + 12.0)).clamp(0.0, 1.0);

            DetectionEvent {
                start_sec,
                end_sec,
                low_freq_hz: cfg.low_freq_hz,
                high_freq_hz: cfg.high_freq_hz,
                peak_freq_hz: Some(col_peak_hz[best_t]),
                snr_db,
                confidence: conf,
                label: cfg.label.clone(),
                detector: "BLED".into(),
                notes: format!("Band {:.0}-{:.0} Hz", cfg.low_freq_hz, cfg.high_freq_hz),
            }
        })
        .collect()
}
