//! PAMGuard `delphinID`-Style Encounter Classifier & Contact Collator Fusion.
//!
//! Aggregates heterogeneous detections (clicks, MHT click trains, whistles/ROCCA, GPL, NLP, ONNX)
//! over sliding encounter windows (default `4.0 s`) via Bayesian weighted log-odds fusion with
//! explicit veto suppression (e.g., snapping-shrimp or seismic veto flags).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Configuration for sliding-window encounter classification & contact collation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct EncounterWindowConfig {
    /// Sliding encounter aggregation window duration in seconds (default `4.0` s, matching delphinID).
    pub window_sec: f64,
    /// Hop between consecutive encounter windows in seconds (default `2.0` s).
    pub hop_sec: f64,
    /// Minimum non-veto corroborating contacts required to emit an encounter decision (default `2`).
    pub min_events: usize,
}

impl Default for EncounterWindowConfig {
    fn default() -> Self {
        Self {
            window_sec: 4.0,
            hop_sec: 2.0,
            min_events: 2,
        }
    }
}

/// Single detector contact fed into the multi-detector Contact Collator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectorContact {
    pub start_sec: f64,
    pub end_sec: f64,
    pub detector: String,
    pub species_hint: String,
    /// Calibrated probability/confidence in `(0.0, 1.0)`.
    pub confidence: f64,
    /// Relative evidence weight for this detector modality (default `1.0`).
    pub weight: f64,
    /// When `true`, marks an active environmental/impulse veto (e.g., snapping shrimp or seismic blast).
    #[serde(default)]
    pub is_veto: bool,
}

/// Group-level fused species decision for one sliding encounter window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncounterDecision {
    pub start_sec: f64,
    pub end_sec: f64,
    pub predicted_species: String,
    pub posterior_probs: Vec<(String, f64)>,
    pub supporting_detectors: Vec<String>,
    pub vetoed: bool,
    pub event_count: usize,
}

/// Collate contacts across sliding encounter windows and fuse species posteriors via
/// weighted log-odds aggregation with multi-detector corroboration and explicit veto handling.
pub fn collate_and_classify_encounters(
    contacts: &[DetectorContact],
    cfg: &EncounterWindowConfig,
) -> Vec<EncounterDecision> {
    if contacts.is_empty() || cfg.window_sec <= 0.0 || cfg.hop_sec <= 0.0 {
        return Vec::new();
    }

    let t_min = contacts
        .iter()
        .map(|c| c.start_sec)
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    let t_max = contacts
        .iter()
        .map(|c| c.end_sec.max(c.start_sec))
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !t_min.is_finite() || !t_max.is_finite() {
        return Vec::new();
    }

    let win = cfg.window_sec.max(0.25);
    let hop = cfg.hop_sec.max(0.10);

    // Sort contacts once by start_sec so each sliding window scans only O(k_active) contacts
    // instead of O(N), turning 2-hour 50k-contact logs from O(W*N) into O(N log N + W).
    let mut sorted: Vec<&DetectorContact> = contacts
        .iter()
        .filter(|c| c.start_sec.is_finite() && c.end_sec.is_finite())
        .collect();
    sorted.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
    let max_dur = sorted
        .iter()
        .map(|c| (c.end_sec - c.start_sec).max(0.0))
        .fold(0.0_f64, f64::max);

    let mut decisions = Vec::new();
    let mut w_start = t_min;

    loop {
        let w_end = w_start + win;
        let lo_bound = w_start - max_dur;
        let idx_start = sorted.partition_point(|c| c.start_sec < lo_bound);
        let idx_end = sorted.partition_point(|c| c.start_sec <= w_end);
        let overlapping: Vec<&DetectorContact> = sorted[idx_start..idx_end]
            .iter()
            .copied()
            .filter(|c| c.end_sec >= w_start && c.start_sec <= w_end)
            .collect();

        let vetoed = overlapping.iter().any(|c| c.is_veto);
        let non_veto: Vec<&DetectorContact> =
            overlapping.into_iter().filter(|c| !c.is_veto).collect();

        if non_veto.len() >= cfg.min_events.max(1) || (vetoed && !non_veto.is_empty()) {
            let mut log_odds: BTreeMap<String, f64> = BTreeMap::new();
            let mut detectors_seen: BTreeSet<String> = BTreeSet::new();

            for c in &non_veto {
                detectors_seen.insert(c.detector.clone());
                let p = c.confidence.clamp(0.02, 0.98);
                let lo = (p / (1.0 - p)).ln();
                let w = c.weight.clamp(0.05, 10.0);
                *log_odds.entry(c.species_hint.clone()).or_insert(0.0) += w * lo;
            }

            // Corroboration bonus when >= 2 distinct detector modalities agree on a species
            let distinct_mods = detectors_seen.len();
            if distinct_mods >= 2 && !vetoed {
                for score in log_odds.values_mut() {
                    if *score > 0.0 {
                        *score += 0.35 * (distinct_mods - 1) as f64;
                    }
                }
            }

            // Softmax / logistic conversion into normalized posterior probabilities
            let mut probs: Vec<(String, f64)> = if log_odds.len() == 1 {
                let (sp, lo) = log_odds.into_iter().next().unwrap();
                let p = if vetoed {
                    (1.0 / (1.0 + (-lo).exp())) * 0.15
                } else {
                    1.0 / (1.0 + (-lo).exp())
                };
                vec![(sp, p.clamp(0.0, 1.0))]
            } else {
                let max_lo = log_odds.values().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<(String, f64)> = log_odds
                    .into_iter()
                    .map(|(sp, lo)| (sp, (lo - max_lo).exp()))
                    .collect();
                let sum: f64 = exps.iter().map(|(_, e)| *e).sum::<f64>().max(1e-12);
                let scale = if vetoed { 0.25 } else { 1.0 };
                let mut out: Vec<(String, f64)> = exps
                    .into_iter()
                    .map(|(sp, e)| (sp, (e / sum) * scale))
                    .collect();
                out.sort_by(|a, b| b.1.total_cmp(&a.1));
                out
            };
            probs.sort_by(|a, b| b.1.total_cmp(&a.1));

            let predicted_species = if vetoed {
                "Vetoed_Noise".into()
            } else {
                probs
                    .first()
                    .map(|(s, _)| s.clone())
                    .unwrap_or_else(|| "Unclassified".into())
            };

            decisions.push(EncounterDecision {
                start_sec: w_start,
                end_sec: w_end,
                predicted_species,
                posterior_probs: probs,
                supporting_detectors: detectors_seen.into_iter().collect(),
                vetoed,
                event_count: non_veto.len(),
            });
        }

        if w_end >= t_max {
            break;
        }
        w_start += hop;
    }

    decisions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encounter_collator_boosts_corroborated_species_and_respects_veto() {
        let contacts = vec![
            // Encounter 1 (0..4 s): Corroborated Tursiops across Click + ROCCA + ONNX
            DetectorContact {
                start_sec: 0.5,
                end_sec: 0.6,
                detector: "MHT_ClickTrain".into(),
                species_hint: "Tursiops_aduncus".into(),
                confidence: 0.72,
                weight: 1.0,
                is_veto: false,
            },
            DetectorContact {
                start_sec: 1.2,
                end_sec: 1.9,
                detector: "ROCCA_RF".into(),
                species_hint: "Tursiops_aduncus".into(),
                confidence: 0.80,
                weight: 1.2,
                is_veto: false,
            },
            DetectorContact {
                start_sec: 2.0,
                end_sec: 3.0,
                detector: "ONNX_Classifier".into(),
                species_hint: "Tursiops_aduncus".into(),
                confidence: 0.76,
                weight: 1.0,
                is_veto: false,
            },
            // Encounter 2 (10..14 s): Click + active Snapping-Shrimp Veto -> vetoed!
            DetectorContact {
                start_sec: 10.5,
                end_sec: 10.6,
                detector: "SPICE".into(),
                species_hint: "Delphinid".into(),
                confidence: 0.65,
                weight: 1.0,
                is_veto: false,
            },
            DetectorContact {
                start_sec: 10.4,
                end_sec: 11.0,
                detector: "Shrimp_Veto".into(),
                species_hint: "Alpheidae".into(),
                confidence: 0.95,
                weight: 1.0,
                is_veto: true,
            },
        ];

        let decs = collate_and_classify_encounters(&contacts, &EncounterWindowConfig::default());
        assert!(!decs.is_empty());
        let enc1 = decs
            .iter()
            .find(|d| d.start_sec <= 1.0 && !d.vetoed)
            .unwrap();
        assert_eq!(enc1.predicted_species, "Tursiops_aduncus");
        assert_eq!(enc1.supporting_detectors.len(), 3);
        assert!(
            enc1.posterior_probs[0].1 > 0.95,
            "Multi-detector corroboration should boost posterior >0.95, got {:.3}",
            enc1.posterior_probs[0].1
        );

        let enc2 = decs
            .iter()
            .find(|d| d.start_sec >= 8.0 && d.vetoed)
            .unwrap();
        assert!(enc2.vetoed);
        assert_eq!(enc2.predicted_species, "Vetoed_Noise");
    }
}
