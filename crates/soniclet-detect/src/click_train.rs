//! PAMGuard v2.02.13+ Adaptive Multi-Hypothesis Tracking (MHT) Click Train Detector,
//! Multipath/Shrimp Pre-Classifier, and Offline Train-Level Species Re-Classifier.

use crate::pamguard::ClassifiedClick;
use serde::{Deserialize, Serialize};

/// Configuration for the Adaptive MHT Click Train Detector.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct MhtClickTrainConfig {
    /// Maximum active partial-assignment hypotheses retained in the beam (default `8`).
    pub max_hypotheses: usize,
    /// Maximum allowed inter-click interval within a train in milliseconds (default `2000.0`).
    pub max_ici_ms: f64,
    /// Minimum allowed inter-click interval within a train in milliseconds (default `2.0`).
    pub min_ici_ms: f64,
    /// Minimum clicks required to confirm a valid click train (default `5`).
    pub min_train_clicks: usize,
    /// Maximum missed clicks tolerated inside a train before closing it (default `3`).
    pub max_missed_clicks: usize,
    /// Reject irregular broadband snapping-shrimp clicks prior to tracking (default `true`).
    pub pre_filter_shrimp: bool,
    /// Reject trailing multipath echoes within `pre_filter_echo_ms` after a louder click (default `2.0` ms).
    pub pre_filter_echo_ms: f64,
    /// Mahalanobis chi-squared association gate (default `12.0`).
    pub chi2_gate: f64,
}

impl Default for MhtClickTrainConfig {
    fn default() -> Self {
        Self {
            max_hypotheses: 8,
            max_ici_ms: 2_000.0,
            min_ici_ms: 2.0,
            min_train_clicks: 5,
            max_missed_clicks: 3,
            pre_filter_shrimp: true,
            pre_filter_echo_ms: 2.0,
            chi2_gate: 12.0,
        }
    }
}

/// Summary of a single MHT-tracked click train.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClickTrainSummary {
    pub train_id: usize,
    pub click_indices: Vec<usize>,
    pub start_sec: f64,
    pub end_sec: f64,
    pub mean_ici_ms: f64,
    pub ici_cv: f64,
    pub mean_peak_freq_khz: f64,
    pub mean_bearing_deg: Option<f64>,
    pub species_class: String,
    pub confidence: f64,
    pub chi2_score: f64,
}

/// Full output of the Adaptive MHT Click Train Detector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MhtClickTrainResult {
    pub trains: Vec<ClickTrainSummary>,
    pub rejected_shrimp_indices: Vec<usize>,
    pub rejected_echo_indices: Vec<usize>,
    pub summary: String,
}

#[derive(Clone)]
struct OpenTrain {
    click_indices: Vec<usize>,
    last_time_sec: f64,
    est_ici_ms: Option<f64>,
    ici_var_ms2: f64,
    last_amp_db: f64,
    mean_peak_khz: f64,
    mean_spec: Vec<f64>,
    last_bearing_deg: Option<f64>,
    cost_sum: f64,
}

use std::sync::Arc;

#[derive(Clone)]
struct FinishedNode {
    train: OpenTrain,
    prev: Option<Arc<FinishedNode>>,
}

#[derive(Clone)]
struct BeamHypothesis {
    trains: Vec<OpenTrain>,
    finished_head: Option<Arc<FinishedNode>>,
    total_cost: f64,
}

fn click_amp_db(c: &ClassifiedClick) -> f64 {
    20.0 * c.click.pk_pk_amplitude.max(1e-12).log10()
}

fn normalize_spec(spec: &[f32]) -> Vec<f64> {
    if spec.is_empty() {
        return Vec::new();
    }
    let vals: Vec<f64> = spec
        .iter()
        .map(|&v| if v.is_finite() { v as f64 } else { -100.0 })
        .collect();
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let centered: Vec<f64> = vals.iter().map(|&v| v - mean).collect();
    let norm = centered.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        centered.into_iter().map(|v| v / norm).collect()
    } else {
        vec![0.0; spec.len()]
    }
}

fn cosine_distance(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (1.0 - (dot / denom).clamp(-1.0, 1.0)).clamp(0.0, 2.0)
    }
}

/// Evaluate self-calibrating chi-squared association cost between click `c` and `train`.
/// Returns `None` if outside physical ICI bounds or exceeds `chi2_gate`.
fn association_chi2(
    train: &OpenTrain,
    c: &ClassifiedClick,
    c_spec: &[f64],
    cfg: &MhtClickTrainConfig,
) -> Option<(f64, f64)> {
    let dt_ms = (c.click.peak_time_sec - train.last_time_sec) * 1000.0;
    let max_span_ms = match train.est_ici_ms {
        Some(ici) => (ici * (cfg.max_missed_clicks as f64 + 1.5)).min(cfg.max_ici_ms),
        None => cfg.max_ici_ms,
    };
    if dt_ms < cfg.min_ici_ms || dt_ms > max_span_ms {
        return None;
    }

    // 1. ICI consistency (allowing 1..=max_missed_clicks integer multiples when train is established)
    let (ici_cost, eff_ici_ms) = if let Some(ici) = train.est_ici_ms {
        let mut best_k = 1usize;
        let mut best_err = f64::INFINITY;
        for k in 1..=(cfg.max_missed_clicks + 1) {
            let err = (dt_ms / k as f64 - ici).abs();
            if err < best_err {
                best_err = err;
                best_k = k;
            }
        }
        let sigma_ici = train.ici_var_ms2.sqrt().max(ici * 0.10).max(1.5);
        let z = best_err / sigma_ici;
        let miss_pen = (best_k - 1) as f64 * 1.25;
        (z * z + miss_pen, dt_ms / best_k as f64)
    } else {
        // First interval seeds the ICI with small prior penalty
        (0.5, dt_ms)
    };

    // 2. Spectral similarity (1 - cos(MSP)) + peak-frequency proximity
    let spec_dist = if !train.mean_spec.is_empty() && !c_spec.is_empty() {
        cosine_distance(&train.mean_spec, c_spec)
    } else {
        0.0
    };
    let spec_cost = (spec_dist / 0.20).powi(2);

    let pk_khz = c.click.peak_freq_hz / 1000.0;
    let freq_sigma = (train.mean_peak_khz * 0.14).max(3.0);
    let freq_cost = ((pk_khz - train.mean_peak_khz) / freq_sigma).powi(2);

    // 3. Amplitude continuity
    let amp_db = click_amp_db(c);
    let amp_cost = ((amp_db - train.last_amp_db) / 8.0).powi(2);

    // 4. Bearing continuity (when stereo/array bearings are populated)
    let brg_cost = match (train.last_bearing_deg, c.bearing_deg) {
        (Some(b0), Some(b1)) => ((b1 - b0) / 10.0).powi(2),
        _ => 0.0,
    };

    let total = ici_cost + spec_cost + freq_cost + 0.35 * amp_cost + brg_cost;
    if total <= cfg.chi2_gate {
        Some((total, eff_ici_ms))
    } else {
        None
    }
}

/// Run the Adaptive Multi-Hypothesis Tracking (MHT) Click Train Detector + Pre-Classifier +
/// Train-Level Offline Species Classifier on a chronologically ordered slice of `ClassifiedClick`.
pub fn run_mht_click_train_detector(
    clicks: &mut [ClassifiedClick],
    cfg: &MhtClickTrainConfig,
) -> MhtClickTrainResult {
    // Clear previous train IDs
    for c in clicks.iter_mut() {
        c.train_id = None;
    }
    if clicks.is_empty() {
        return MhtClickTrainResult {
            trains: Vec::new(),
            rejected_shrimp_indices: Vec::new(),
            rejected_echo_indices: Vec::new(),
            summary: "No clicks supplied to MHT Click Train Detector".into(),
        };
    }

    // Build chronological index order without mutating input ordering
    let mut order: Vec<usize> = (0..clicks.len()).collect();
    order.sort_by(|&a, &b| {
        clicks[a]
            .click
            .peak_time_sec
            .total_cmp(&clicks[b].click.peak_time_sec)
    });

    // Stage 1: Pre-Classifier (Multipath echo lockout + optional broadband shrimp rejection)
    let mut rejected_echo_indices = Vec::new();
    let mut rejected_shrimp_indices = Vec::new();
    let mut eligible: Vec<usize> = Vec::with_capacity(order.len());
    let mut last_kept: Option<(f64, f64)> = None; // (time_sec, amp_db)

    for &idx in &order {
        let c = &clicks[idx];
        let t = c.click.peak_time_sec;
        let amp = click_amp_db(c);

        if cfg.pre_filter_echo_ms > 0.0 {
            if let Some((lt, lamp)) = last_kept {
                let dt_ms = (t - lt) * 1000.0;
                if dt_ms > 0.0 && dt_ms <= cfg.pre_filter_echo_ms && amp < lamp - 2.0 {
                    rejected_echo_indices.push(idx);
                    continue;
                }
            }
        }

        if cfg.pre_filter_shrimp {
            let l = c.species_class.to_ascii_lowercase();
            let is_shrimp_tagged = l.contains("shrimp") || l.contains("alpheidae");
            // Broadband low-ratio transient with peak < 8 kHz and negative test/control ratio
            let is_shrimp_spectral = c.click.peak_freq_hz < 8_000.0
                && c.test_control_ratio_db < -3.0
                && c.sweep_rate_khz_per_ms.abs() < 1.0;
            if is_shrimp_tagged || is_shrimp_spectral {
                rejected_shrimp_indices.push(idx);
                continue;
            }
        }

        eligible.push(idx);
        last_kept = Some((t, amp));
    }

    if eligible.len() < cfg.min_train_clicks {
        return MhtClickTrainResult {
            trains: Vec::new(),
            rejected_shrimp_indices,
            rejected_echo_indices,
            summary: format!(
                "MHT: {} eligible clicks (< min_train_clicks={}); 0 trains",
                eligible.len(),
                cfg.min_train_clicks
            ),
        };
    }

    // Precompute normalized MSP vectors for fast cosine similarity
    let norm_specs: Vec<Vec<f64>> = clicks
        .iter()
        .map(|c| normalize_spec(&c.spectrum_db))
        .collect();

    // Stage 2: Beam-Search Multi-Hypothesis Tracking (MHT) with O(1) expired-train retirement
    let k_beam = cfg.max_hypotheses.clamp(1, 24);
    let new_train_penalty = cfg.chi2_gate * 0.75;
    let max_gap_ms = cfg.max_ici_ms * (cfg.max_missed_clicks.max(1) + 1) as f64;
    const MAX_ACTIVE_TRAINS: usize = 24;
    let mut beam = vec![BeamHypothesis {
        trains: Vec::new(),
        finished_head: None,
        total_cost: 0.0,
    }];

    for &idx in &eligible {
        let c = &clicks[idx];
        let c_t = c.click.peak_time_sec;
        let c_spec = &norm_specs[idx];
        let mut next_beam: Vec<BeamHypothesis> = Vec::new();

        for hyp in &mut beam {
            // Retire expired trains into O(1)-cloned persistent list before branching -> strict O(N)!
            let mut active = Vec::with_capacity(hyp.trains.len());
            for tr in hyp.trains.drain(..) {
                let dt_ms = (c_t - tr.last_time_sec) * 1000.0;
                if dt_ms > max_gap_ms {
                    if tr.click_indices.len() >= cfg.min_train_clicks {
                        hyp.finished_head = Some(Arc::new(FinishedNode {
                            train: tr,
                            prev: hyp.finished_head.clone(),
                        }));
                    }
                } else {
                    active.push(tr);
                }
            }
            if active.len() > MAX_ACTIVE_TRAINS {
                // Keep the most recently updated trains active and retire the oldest
                active.sort_by(|a, b| b.last_time_sec.total_cmp(&a.last_time_sec));
                for tr in active.drain(MAX_ACTIVE_TRAINS..) {
                    if tr.click_indices.len() >= cfg.min_train_clicks {
                        hyp.finished_head = Some(Arc::new(FinishedNode {
                            train: tr,
                            prev: hyp.finished_head.clone(),
                        }));
                    }
                }
            }
            hyp.trains = active;

            // Find top-2 compatible open trains in this hypothesis
            let mut candidates: Vec<(usize, f64, f64)> = Vec::new();
            for (ti, tr) in hyp.trains.iter().enumerate() {
                if let Some((cost, eff_ici)) = association_chi2(tr, c, c_spec, cfg) {
                    candidates.push((ti, cost, eff_ici));
                }
            }
            candidates.sort_by(|a, b| a.1.total_cmp(&b.1));

            for &(ti, cost, eff_ici) in candidates.iter().take(2) {
                let mut child = hyp.clone();
                let tr = &mut child.trains[ti];
                let old_n = tr.click_indices.len() as f64;
                tr.click_indices.push(idx);
                tr.last_time_sec = c.click.peak_time_sec;
                tr.last_amp_db = click_amp_db(c);
                tr.mean_peak_khz =
                    (tr.mean_peak_khz * old_n + c.click.peak_freq_hz / 1000.0) / (old_n + 1.0);
                if let Some(prev_ici) = tr.est_ici_ms {
                    let err = eff_ici - prev_ici;
                    tr.est_ici_ms = Some(0.75 * prev_ici + 0.25 * eff_ici);
                    tr.ici_var_ms2 =
                        (0.75 * tr.ici_var_ms2 + 0.25 * err * err).clamp(1.0, 250_000.0);
                } else {
                    tr.est_ici_ms = Some(eff_ici);
                    tr.ici_var_ms2 = (eff_ici * 0.12).powi(2).max(2.0);
                }
                if !tr.mean_spec.is_empty() && tr.mean_spec.len() == c_spec.len() {
                    for (dst, &src) in tr.mean_spec.iter_mut().zip(c_spec.iter()) {
                        *dst = 0.8 * (*dst) + 0.2 * src;
                    }
                }
                if c.bearing_deg.is_some() {
                    tr.last_bearing_deg = c.bearing_deg;
                }
                tr.cost_sum += cost;
                child.total_cost += cost;
                next_beam.push(child);
            }

            // Spawn-new-train branch (only when no near-exact match exists or beam has headroom)
            let best_existing_cost = candidates.first().map(|x| x.1).unwrap_or(f64::INFINITY);
            if best_existing_cost > 1.5 {
                let mut child = hyp.clone();
                child.trains.push(OpenTrain {
                    click_indices: vec![idx],
                    last_time_sec: c.click.peak_time_sec,
                    est_ici_ms: None,
                    ici_var_ms2: 25.0,
                    last_amp_db: click_amp_db(c),
                    mean_peak_khz: c.click.peak_freq_hz / 1000.0,
                    mean_spec: c_spec.clone(),
                    last_bearing_deg: c.bearing_deg,
                    cost_sum: 0.0,
                });
                child.total_cost += new_train_penalty;
                next_beam.push(child);
            }
        }

        next_beam.sort_by(|a, b| a.total_cost.total_cmp(&b.total_cost));
        next_beam.truncate(k_beam);
        if !next_beam.is_empty() {
            beam = next_beam;
        }
    }

    let best_hyp = match beam.into_iter().next() {
        Some(h) => h,
        None => {
            return MhtClickTrainResult {
                trains: Vec::new(),
                rejected_shrimp_indices,
                rejected_echo_indices,
                summary: "MHT beam empty".into(),
            }
        }
    };

    // Collect both retired finished trains and remaining active trains in chronological order
    let mut all_trains: Vec<OpenTrain> = Vec::new();
    let mut cur = best_hyp.finished_head;
    while let Some(node) = cur {
        all_trains.push(node.train.clone());
        cur = node.prev.clone();
    }
    all_trains.reverse();
    all_trains.extend(best_hyp.trains);

    // Convert surviving trains with >= min_train_clicks into compact numbered summaries
    let mut trains: Vec<ClickTrainSummary> = Vec::new();
    let mut compact_id = 1usize;
    for tr in all_trains {
        if tr.click_indices.len() < cfg.min_train_clicks {
            continue;
        }
        let mut icis = Vec::with_capacity(tr.click_indices.len().saturating_sub(1));
        for w in tr.click_indices.windows(2) {
            let dt_ms =
                (clicks[w[1]].click.peak_time_sec - clicks[w[0]].click.peak_time_sec) * 1000.0;
            if dt_ms > 0.0 {
                icis.push(dt_ms);
            }
        }
        let mean_ici = if icis.is_empty() {
            0.0
        } else {
            icis.iter().sum::<f64>() / icis.len() as f64
        };
        let std_ici = if icis.len() > 1 {
            (icis.iter().map(|&v| (v - mean_ici).powi(2)).sum::<f64>() / icis.len() as f64).sqrt()
        } else {
            0.0
        };
        let ici_cv = if mean_ici > 1e-6 {
            std_ici / mean_ici
        } else {
            1.0
        };

        let bearings: Vec<f64> = tr
            .click_indices
            .iter()
            .filter_map(|&i| clicks[i].bearing_deg)
            .collect();
        let mean_bearing_deg = if bearings.is_empty() {
            None
        } else {
            Some(bearings.iter().sum::<f64>() / bearings.len() as f64)
        };

        let start_sec = clicks[*tr.click_indices.first().unwrap()]
            .click
            .peak_time_sec;
        let end_sec = clicks[*tr.click_indices.last().unwrap()]
            .click
            .peak_time_sec;
        let mean_chi2 = tr.cost_sum / tr.click_indices.len().max(1) as f64;
        let conf = (1.0 / (1.0 + 0.25 * mean_chi2 + ici_cv)).clamp(0.05, 0.99);

        for &ci in &tr.click_indices {
            clicks[ci].train_id = Some(compact_id);
        }
        trains.push(ClickTrainSummary {
            train_id: compact_id,
            click_indices: tr.click_indices,
            start_sec,
            end_sec,
            mean_ici_ms: mean_ici,
            ici_cv,
            mean_peak_freq_khz: tr.mean_peak_khz,
            mean_bearing_deg,
            species_class: "Unclassified_Train".into(),
            confidence: conf,
            chi2_score: mean_chi2,
        });
        compact_id += 1;
    }

    // Stage 3: Offline Train-Level Species Classification
    reclassify_click_trains_offline(clicks, &mut trains);

    let summary = format!(
        "MHT tracked {} click train(s) across {} clicks (echoes rejected: {}, shrimp rejected: {})",
        trains.len(),
        clicks.len(),
        rejected_echo_indices.len(),
        rejected_shrimp_indices.len()
    );

    MhtClickTrainResult {
        trains,
        rejected_shrimp_indices,
        rejected_echo_indices,
        summary,
    }
}

/// Offline Train-Level Species Re-Classifier (PAMGuard Offline Click Train Classifier parity).
/// Classifies every tracked click train from aggregate train-level ICI, peak frequency, sweep rate,
/// and test-vs-control ratio without needing to re-read raw audio.
pub fn reclassify_click_trains_offline(
    clicks: &mut [ClassifiedClick],
    trains: &mut [ClickTrainSummary],
) {
    for tr in trains.iter_mut() {
        if tr.click_indices.is_empty() {
            continue;
        }
        let n = tr.click_indices.len() as f64;
        let mean_sweep: f64 = tr
            .click_indices
            .iter()
            .map(|&i| clicks[i].sweep_rate_khz_per_ms)
            .sum::<f64>()
            / n;
        let mean_tc: f64 = tr
            .click_indices
            .iter()
            .map(|&i| clicks[i].test_control_ratio_db)
            .sum::<f64>()
            / n;
        let fpk = tr.mean_peak_freq_khz;
        let ici = tr.mean_ici_ms;

        let species = if (105.0..=155.0).contains(&fpk) {
            "NBHF_Porpoise_Kogia"
        } else if (24.0..=60.0).contains(&fpk)
            && mean_sweep >= 2.5
            && (120.0..=700.0).contains(&ici)
        {
            "BeakedWhale_FM"
        } else if (1.5..=16.0).contains(&fpk) && (300.0..=2_500.0).contains(&ici) {
            "SpermWhale_Train"
        } else if (15.0..=90.0).contains(&fpk) && mean_tc >= 0.0 {
            "Delphinid_Train"
        } else {
            "Odontocete_Train"
        };

        tr.species_class = species.into();
        for &ci in &tr.click_indices {
            clicks[ci].species_class = species.into();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spice::ClickDetection;
    use crate::types::DetectionEvent;

    fn make_click(t_sec: f64, peak_khz: f64, amp: f64, bearing: Option<f64>) -> ClassifiedClick {
        // Synthesize Gaussian spectral envelope peaked at `peak_khz` across 0..96 kHz (32 bins)
        let spectrum_db: Vec<f32> = (0..32)
            .map(|k| {
                let f = k as f64 * 3.0;
                let d = (f - peak_khz) / 5.5;
                (-4.0 * d * d) as f32
            })
            .collect();
        ClassifiedClick {
            click: ClickDetection {
                peak_time_sec: t_sec,
                pk_pk_amplitude: amp,
                peak_freq_hz: peak_khz * 1000.0,
                ici_ms: None,
                snr_db: 18.0,
                event: DetectionEvent {
                    start_sec: t_sec - 0.0002,
                    end_sec: t_sec + 0.0002,
                    low_freq_hz: 10_000.0,
                    high_freq_hz: 90_000.0,
                    peak_freq_hz: Some(peak_khz * 1000.0),
                    snr_db: 18.0,
                    confidence: 0.9,
                    label: "Click".into(),
                    detector: "SPICE".into(),
                    notes: String::new(),
                },
            },
            species_class: "Unclassified_Click".into(),
            test_control_ratio_db: 8.0,
            sweep_rate_khz_per_ms: 0.0,
            waveform_snippet: Vec::new(),
            spectrum_db,
            train_id: None,
            cluster_id: None,
            bearing_deg: bearing,
        }
    }

    #[test]
    fn mht_separates_two_interleaved_trains_and_rejects_multipath_echoes() {
        let mut clicks = Vec::new();
        // Animal A: 10 clicks @ 40 ms ICI, 35 kHz, bearing 42 deg
        for k in 0..10usize {
            clicks.push(make_click(0.100 + k as f64 * 0.040, 35.0, 0.80, Some(42.0)));
        }
        // Animal B: 8 clicks @ 65 ms ICI, 58 kHz, bearing 125 deg (interleaved in time with Animal A!)
        for k in 0..8usize {
            clicks.push(make_click(
                0.115 + k as f64 * 0.065,
                58.0,
                0.65,
                Some(125.0),
            ));
        }
        // 3 trailing multipath echoes 0.9 ms after Animal A clicks #0, #3, #6 (-8 dB quieter)
        for &k in &[0usize, 3, 6] {
            clicks.push(make_click(
                0.100 + k as f64 * 0.040 + 0.0009,
                35.0,
                0.25,
                Some(42.0),
            ));
        }

        let res = run_mht_click_train_detector(&mut clicks, &MhtClickTrainConfig::default());
        assert_eq!(
            res.rejected_echo_indices.len(),
            3,
            "Expected 3 multipath echoes rejected, got {}",
            res.rejected_echo_indices.len()
        );
        assert_eq!(
            res.trains.len(),
            2,
            "Expected MHT to separate exact 2 interleaved click trains, got {}",
            res.trains.len()
        );

        let mut train_icis: Vec<f64> = res.trains.iter().map(|t| t.mean_ici_ms).collect();
        train_icis.sort_by(|a, b| a.total_cmp(b));
        assert!(
            (train_icis[0] - 40.0).abs() < 2.0,
            "Train A ICI expected ~40 ms, got {:.2} ms",
            train_icis[0]
        );
        assert!(
            (train_icis[1] - 65.0).abs() < 2.5,
            "Train B ICI expected ~65 ms, got {:.2} ms",
            train_icis[1]
        );

        // Verify >= 95% purity (no mixing of 35 kHz and 58 kHz clicks within a train)
        let mut pure_clicks = 0usize;
        let mut total_assigned = 0usize;
        for tr in &res.trains {
            let target_f = if tr.mean_peak_freq_khz < 46.0 {
                35.0
            } else {
                58.0
            };
            for &ci in &tr.click_indices {
                total_assigned += 1;
                if (clicks[ci].click.peak_freq_hz / 1000.0 - target_f).abs() < 5.0 {
                    pure_clicks += 1;
                }
            }
        }
        let purity = pure_clicks as f64 / total_assigned.max(1) as f64;
        assert!(
            purity >= 0.95,
            "Expected >= 95% MHT train assignment purity, got {:.1}%",
            purity * 100.0
        );
    }
}
