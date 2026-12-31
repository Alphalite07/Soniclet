use crate::types::{merge_spans, DetectionEvent};
use serde::{Deserialize, Serialize};
use soniclet_dsp::LtsaResult;

/// Scripps Triton `FinWhaleIndex` remora config (20 Hz call band vs. flanking noise bands).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinWhaleConfig {
    pub call_low_hz: f64,
    pub call_high_hz: f64,
    pub lower_flank_hz: (f64, f64),
    pub upper_flank_hz: (f64, f64),
    /// Minimum index (dB above flanking ambient bands) to flag a Fin Whale 20 Hz chorus bout.
    pub threshold_db: f64,
    pub min_bout_sec: f64,
}

impl Default for FinWhaleConfig {
    fn default() -> Self {
        Self {
            call_low_hz: 15.0,
            call_high_hz: 30.0,
            lower_flank_hz: (10.0, 15.0),
            upper_flank_hz: (30.0, 40.0),
            threshold_db: 2.5,
            min_bout_sec: 15.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinWhaleIndexResult {
    pub times_sec: Vec<f64>,
    /// Fin Whale Acoustic Index in dB (`10*log10(P_call / P_flank)`).
    pub index_db: Vec<f64>,
    pub bouts: Vec<DetectionEvent>,
}

/// Compute Scripps Triton's 20 Hz Fin Whale Acoustic Index across an LTSA.
pub fn run_fin_whale_index(ltsa: &LtsaResult, cfg: &FinWhaleConfig) -> FinWhaleIndexResult {
    if ltsa.ntime == 0 || ltsa.nfreq < 2 {
        return FinWhaleIndexResult {
            times_sec: Vec::new(),
            index_db: Vec::new(),
            bouts: Vec::new(),
        };
    }
    let has_call_bins = ltsa
        .freqs_hz
        .iter()
        .any(|&f| f >= cfg.call_low_hz && f <= cfg.call_high_hz);
    if !has_call_bins {
        return FinWhaleIndexResult {
            times_sec: ltsa.times_sec.clone(),
            index_db: vec![0.0; ltsa.ntime],
            bouts: Vec::new(),
        };
    }

    let mean_band_power = |col: usize, lo: f64, hi: f64| -> f64 {
        let base = col * ltsa.nfreq;
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for (k, &f) in ltsa.freqs_hz.iter().enumerate() {
            if f >= lo && f <= hi {
                sum += 10.0_f64.powf((ltsa.data_db_f32[base + k] as f64) / 10.0);
                cnt += 1;
            }
        }
        if cnt > 0 {
            sum / cnt as f64
        } else {
            0.0
        }
    };

    let mut index_db = Vec::with_capacity(ltsa.ntime);
    for t in 0..ltsa.ntime {
        let p_call = mean_band_power(t, cfg.call_low_hz, cfg.call_high_hz);
        let p_lo = mean_band_power(t, cfg.lower_flank_hz.0, cfg.lower_flank_hz.1);
        let p_hi = mean_band_power(t, cfg.upper_flank_hz.0, cfg.upper_flank_hz.1);
        let p_flank = match (p_lo > 0.0, p_hi > 0.0) {
            (true, true) => 0.5 * (p_lo + p_hi),
            (true, false) => p_lo,
            (false, true) => p_hi,
            (false, false) => 1e-300,
        };
        let ratio = (p_call.max(1e-300) / p_flank.max(1e-300)).max(1e-6);
        index_db.push(10.0 * ratio.log10());
    }

    let dt = if ltsa.times_sec.len() > 1 {
        (ltsa.times_sec[1] - ltsa.times_sec[0]).max(0.1)
    } else {
        1.0
    };
    let mut spans = Vec::new();
    let mut active = false;
    let mut s0 = 0usize;
    let mut peak = 0.0f64;
    for t in 0..ltsa.ntime {
        if index_db[t] >= cfg.threshold_db {
            if !active {
                active = true;
                s0 = t;
                peak = index_db[t];
            } else {
                peak = peak.max(index_db[t]);
            }
        } else if active {
            spans.push((
                (ltsa.times_sec[s0] - 0.5 * dt).max(0.0),
                ltsa.times_sec[t - 1] + 0.5 * dt,
                peak,
            ));
            active = false;
        }
    }
    if active {
        spans.push((
            (ltsa.times_sec[s0] - 0.5 * dt).max(0.0),
            ltsa.times_sec[ltsa.ntime - 1] + 0.5 * dt,
            peak,
        ));
    }

    let bouts = merge_spans(spans, cfg.min_bout_sec, 86_400.0, dt * 3.0)
        .into_iter()
        .map(|(start_sec, end_sec, snr_db)| {
            // Measure actual in-band peak frequency inside the detected bout
            let t0 = ltsa
                .times_sec
                .partition_point(|&t| t < start_sec)
                .min(ltsa.ntime - 1);
            let t1 = ltsa
                .times_sec
                .partition_point(|&t| t <= end_sec)
                .clamp(t0 + 1, ltsa.ntime);
            let peak_col = (t0..t1)
                .max_by(|&a, &b| index_db[a].total_cmp(&index_db[b]))
                .unwrap_or(t0);
            let base = peak_col * ltsa.nfreq;
            let peak_freq_hz = ltsa
                .freqs_hz
                .iter()
                .enumerate()
                .filter(|&(_, &f)| f >= cfg.call_low_hz && f <= cfg.call_high_hz)
                .max_by(|&(ka, _), &(kb, _)| {
                    (ltsa.data_db_f32[base + ka] as f64)
                        .total_cmp(&(ltsa.data_db_f32[base + kb] as f64))
                })
                .map(|(_, &f)| f)
                .unwrap_or(0.5 * (cfg.call_low_hz + cfg.call_high_hz));

            DetectionEvent {
                start_sec,
                end_sec,
                low_freq_hz: cfg.call_low_hz,
                high_freq_hz: cfg.call_high_hz,
                peak_freq_hz: Some(peak_freq_hz),
                snr_db,
                confidence: (snr_db / (cfg.threshold_db + 8.0)).clamp(0.0, 1.0),
                label: "FinWhale_20Hz".into(),
                detector: "FinWhaleIndex".into(),
                notes: format!(
                    "FinWhaleIndex peak +{:.2} dB (fpk={:.1} Hz)",
                    snr_db, peak_freq_hz
                ),
            }
        })
        .collect();

    FinWhaleIndexResult {
        times_sec: ltsa.times_sec.clone(),
        index_db,
        bouts,
    }
}
