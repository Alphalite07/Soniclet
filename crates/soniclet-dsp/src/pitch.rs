//! YIN Pitch Contour Tracker (de Cheveigné & Kawahara 2002), Autocorrelation HNR (Boersma 1993),
//! and Traced Whistle Contour Analyzer (ROCCA 50-feature + NLP diagnostics).

use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Output of YIN pitch contour tracking with autocorrelation Harmonics-to-Noise Ratio (HNR).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PitchContourResult {
    pub times_sec: Vec<f64>,
    pub f0_hz: Vec<f64>,
    pub hnr_db: Vec<f64>,
    pub voiced: Vec<bool>,
    pub median_f0_hz: f64,
    pub mean_hnr_db: f64,
}

/// Complete acoustic, ROCCA 50-feature, species, and NLP analysis of a user-traced contour.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TracedContourAnalysis {
    pub point_count: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration_sec: f64,
    pub min_freq_hz: f64,
    pub max_freq_hz: f64,
    pub mean_freq_hz: f64,
    pub bandwidth_hz: f64,
    pub slope_hz_s: f64,
    pub inflection_count: usize,
    pub rocca_50_features: Vec<f64>,
    pub species: String,
    pub species_confidence: f64,
    pub shr_db: f64,
    pub hnr_db: f64,
    pub max_jump_hz: f64,
    pub chaos_entropy: f64,
    pub nlp_flags: Vec<String>,
}

#[inline]
fn sanitize(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// Track fundamental frequency `f0` using the YIN algorithm (difference function + CMNDF +
/// parabolic interpolation) and compute autocorrelation HNR (dB) per frame.
pub fn compute_pitch_contour(
    samples: &[f64],
    sr: f64,
    min_f0_hz: f64,
    max_f0_hz: f64,
) -> PitchContourResult {
    if samples.len() < 64 || !sr.is_finite() || sr <= 0.0 {
        return PitchContourResult {
            times_sec: Vec::new(),
            f0_hz: Vec::new(),
            hnr_db: Vec::new(),
            voiced: Vec::new(),
            median_f0_hz: 0.0,
            mean_hnr_db: 0.0,
        };
    }

    let f_min = if min_f0_hz.is_finite() && min_f0_hz > 0.0 {
        min_f0_hz.clamp(20.0, (sr * 0.4).max(21.0))
    } else {
        80.0
    };
    let f_max = if max_f0_hz.is_finite() && max_f0_hz > f_min {
        max_f0_hz.clamp(f_min + 1.0, (sr * 0.45).max(f_min + 1.0))
    } else {
        (sr * 0.4).max(f_min + 1.0)
    };

    let tau_min = (sr / f_max).floor().max(2.0) as usize;
    let raw_tau_max = (sr / f_min).ceil().max((tau_min + 2) as f64) as usize;
    let frame_len = (2 * raw_tau_max).clamp(128, 4096).min(samples.len());
    let half = (frame_len / 2).max(2);
    let tau_max = raw_tau_max.min(half.saturating_sub(1)).max(tau_min + 1);
    if tau_max >= half {
        return PitchContourResult {
            times_sec: Vec::new(),
            f0_hz: Vec::new(),
            hnr_db: Vec::new(),
            voiced: Vec::new(),
            median_f0_hz: 0.0,
            mean_hnr_db: 0.0,
        };
    }

    // Target ~10 ms hop, capped to at most 1200 frames for interactive responsiveness
    let base_hop = ((sr * 0.01).round() as usize).clamp(32, (half / 2).max(32));
    let span_frames = samples.len().saturating_sub(frame_len);
    let min_hop_for_cap = (span_frames / 1200).max(1);
    let hop = base_hop.max(min_hop_for_cap);

    let mut times_sec = Vec::new();
    let mut f0_hz = Vec::new();
    let mut hnr_db = Vec::new();
    let mut voiced = Vec::new();

    let mut diff = vec![0.0_f64; tau_max + 1];
    let mut cmndf = vec![0.0_f64; tau_max + 1];

    // Scale-relative silence floor so raw 16-bit ADC counts and quiet float32 audio behave identically
    let global_mean = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .sum::<f64>()
        / samples.len().max(1) as f64;
    let global_rms = (samples
        .iter()
        .map(|&v| {
            let d = if v.is_finite() { v - global_mean } else { 0.0 };
            d * d
        })
        .sum::<f64>()
        / samples.len().max(1) as f64)
        .sqrt();
    let min_frame_rms = (global_rms * 0.025).max(1e-7);

    let mut start = 0usize;
    while start + frame_len <= samples.len() {
        let frame = &samples[start..start + frame_len];
        let t_center = (start as f64 + 0.5 * frame_len as f64) / sr;

        // Frame RMS & DC removal
        let mean = frame.iter().copied().filter(|v| v.is_finite()).sum::<f64>() / frame_len as f64;
        let rms = (frame
            .iter()
            .map(|&v| {
                let d = if v.is_finite() { v - mean } else { 0.0 };
                d * d
            })
            .sum::<f64>()
            / frame_len as f64)
            .sqrt();

        if rms < min_frame_rms {
            times_sec.push(t_center);
            f0_hz.push(0.0);
            hnr_db.push(-40.0);
            voiced.push(false);
            start += hop;
            continue;
        }

        // YIN difference function d(tau)
        diff[0] = 0.0;
        cmndf[0] = 1.0;
        let mut running_sum = 0.0_f64;
        for tau in 1..=tau_max {
            let mut acc = 0.0_f64;
            for j in 0..half {
                let a = frame[j] - mean;
                let b = frame[j + tau] - mean;
                let d = a - b;
                acc += d * d;
            }
            diff[tau] = acc;
            running_sum += acc;
            cmndf[tau] = if running_sum > 1e-18 {
                acc * (tau as f64) / running_sum
            } else {
                1.0
            };
        }

        // YIN absolute threshold search (0.15) with local-minimum descent
        let yin_thresh = 0.15_f64;
        let mut best_tau = tau_min;
        let mut found_below = false;
        let mut tau = tau_min;
        while tau <= tau_max {
            if cmndf[tau] < yin_thresh {
                while tau < tau_max && cmndf[tau + 1] < cmndf[tau] {
                    tau += 1;
                }
                best_tau = tau;
                found_below = true;
                break;
            }
            tau += 1;
        }
        if !found_below {
            let mut min_val = f64::INFINITY;
            for (k, &v) in cmndf.iter().enumerate().take(tau_max + 1).skip(tau_min) {
                if v < min_val {
                    min_val = v;
                    best_tau = k;
                }
            }
        }

        // Parabolic interpolation around best_tau
        let tau_interp = if best_tau > tau_min && best_tau < tau_max {
            let y0 = cmndf[best_tau - 1];
            let y1 = cmndf[best_tau];
            let y2 = cmndf[best_tau + 1];
            let denom = 2.0 * (y0 - 2.0 * y1 + y2);
            if denom.abs() > 1e-12 {
                (best_tau as f64 + (y0 - y2) / denom).clamp(tau_min as f64, tau_max as f64)
            } else {
                best_tau as f64
            }
        } else {
            best_tau as f64
        };

        // Autocorrelation HNR at best_tau
        let mut r_num = 0.0_f64;
        let mut e0 = 0.0_f64;
        let mut e1 = 0.0_f64;
        for j in 0..half {
            let a = frame[j] - mean;
            let b = frame[j + best_tau] - mean;
            r_num += a * b;
            e0 += a * a;
            e1 += b * b;
        }
        let r_norm = if e0 > 1e-18 && e1 > 1e-18 {
            (r_num / (e0 * e1).sqrt()).clamp(-0.9999, 0.9999)
        } else {
            0.0
        };
        let frame_hnr = if r_norm > 0.0 {
            (10.0 * (r_norm / (1.0 - r_norm)).log10()).clamp(-40.0, 40.0)
        } else {
            -40.0
        };

        let is_voiced = cmndf[best_tau] < 0.22 && r_norm > 0.45;
        let f0 = if is_voiced && tau_interp > 0.0 {
            sr / tau_interp
        } else {
            0.0
        };

        times_sec.push(sanitize(t_center));
        f0_hz.push(sanitize(f0));
        hnr_db.push(sanitize(frame_hnr));
        voiced.push(is_voiced);
        start += hop;
    }

    // 3-frame continuity & isolated-glitch filter:
    // 1) Suppress isolated 1-frame voiced spikes surrounded by unvoiced frames
    // 2) Suppress single-frame subharmonic/octave/outlier drops where neighbors agree
    if f0_hz.len() >= 3 {
        let raw_voiced = voiced.clone();
        for i in 1..(voiced.len() - 1) {
            if raw_voiced[i] && !raw_voiced[i - 1] && !raw_voiced[i + 1] {
                voiced[i] = false;
                f0_hz[i] = 0.0;
            }
        }
        let raw_f0 = f0_hz.clone();
        for i in 1..(f0_hz.len() - 1) {
            if voiced[i - 1]
                && voiced[i]
                && voiced[i + 1]
                && raw_f0[i - 1] > 0.0
                && raw_f0[i + 1] > 0.0
            {
                let neigh_avg = 0.5 * (raw_f0[i - 1] + raw_f0[i + 1]);
                let neigh_agree = (raw_f0[i - 1] - raw_f0[i + 1]).abs() / neigh_avg.max(1.0) < 0.15;
                let ratio = raw_f0[i] / neigh_avg.max(1.0);
                if neigh_agree && (ratio < 0.55 || ratio > 1.85) {
                    f0_hz[i] = neigh_avg;
                }
            }
        }
    }

    let mut voiced_f0s: Vec<f64> = f0_hz
        .iter()
        .zip(voiced.iter())
        .filter_map(|(&f, &v)| if v && f > 0.0 { Some(f) } else { None })
        .collect();
    voiced_f0s.sort_by(|a, b| a.total_cmp(b));
    let median_f0_hz = quantile_sorted(&voiced_f0s, 0.5);

    let voiced_hnrs: Vec<f64> = hnr_db
        .iter()
        .zip(voiced.iter())
        .filter_map(|(&h, &v)| if v { Some(h) } else { None })
        .collect();
    let mean_hnr_db = if !voiced_hnrs.is_empty() {
        voiced_hnrs.iter().sum::<f64>() / voiced_hnrs.len() as f64
    } else if !hnr_db.is_empty() {
        hnr_db.iter().sum::<f64>() / hnr_db.len() as f64
    } else {
        0.0
    };

    PitchContourResult {
        times_sec,
        f0_hz,
        hnr_db,
        voiced,
        median_f0_hz: sanitize(median_f0_hz),
        mean_hnr_db: sanitize(mean_hnr_db),
    }
}

/// Analyze a manually traced time-frequency contour `points: &[[t_sec, freq_hz]]` over `samples`.
///
/// Computes geometric contour stats, 50 ROCCA-style features (Oswald et al. 2007/2013),
/// odontocete/cetacean species classification + confidence, and NLP metrics (`shr_db`, `hnr_db`,
/// `max_jump_hz`, `chaos_entropy`, `nlp_flags`) on the exact traced region.
pub fn analyze_traced_contour(
    samples: &[f64],
    sr: f64,
    points: &[[f64; 2]],
) -> TracedContourAnalysis {
    let mut pts: Vec<[f64; 2]> = points
        .iter()
        .copied()
        .filter(|p| p[0].is_finite() && p[1].is_finite() && p[1] >= 0.0)
        .collect();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));

    if pts.is_empty() {
        return TracedContourAnalysis {
            point_count: 0,
            start_sec: 0.0,
            end_sec: 0.0,
            duration_sec: 0.0,
            min_freq_hz: 0.0,
            max_freq_hz: 0.0,
            mean_freq_hz: 0.0,
            bandwidth_hz: 0.0,
            slope_hz_s: 0.0,
            inflection_count: 0,
            rocca_50_features: vec![0.0; 50],
            species: "Unclassified".into(),
            species_confidence: 0.0,
            shr_db: -40.0,
            hnr_db: 0.0,
            max_jump_hz: 0.0,
            chaos_entropy: 0.0,
            nlp_flags: Vec::new(),
        };
    }

    let n = pts.len();
    let t0 = pts[0][0];
    let t1 = pts[n - 1][0];
    let dur = (t1 - t0).max(1e-6);

    let freqs: Vec<f64> = pts.iter().map(|p| p[1]).collect();
    let f_beg = freqs[0];
    let f_end = freqs[n - 1];

    let mut min_idx = 0usize;
    let mut max_idx = 0usize;
    let mut f_min = f64::INFINITY;
    let mut f_max = f64::NEG_INFINITY;
    for (i, &f) in freqs.iter().enumerate() {
        if f < f_min {
            f_min = f;
            min_idx = i;
        }
        if f > f_max {
            f_max = f;
            max_idx = i;
        }
    }
    let f_mean = freqs.iter().sum::<f64>() / n as f64;
    let f_std = (freqs.iter().map(|&f| (f - f_mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    let mut sorted_f = freqs.clone();
    sorted_f.sort_by(|a, b| a.total_cmp(b));
    let q1 = quantile_sorted(&sorted_f, 0.25);
    let q2 = quantile_sorted(&sorted_f, 0.50);
    let q3 = quantile_sorted(&sorted_f, 0.75);
    let f_range = (f_max - f_min).max(0.0);

    let mut slopes = Vec::with_capacity(n.saturating_sub(1));
    let mut pos_slopes = Vec::new();
    let mut neg_slopes = Vec::new();
    let mut n_up = 0usize;
    let mut n_down = 0usize;
    let mut n_flat = 0usize;
    let mut step_up = 0usize;
    let mut step_down = 0usize;
    let mut step_up_dur = 0.0_f64;
    let mut step_down_dur = 0.0_f64;
    let mut infl_times = Vec::new();
    let mut prev_sign = 0i8;
    let mut max_jump_hz = 0.0_f64;

    let flat_thresh = 100.0;
    let step_thresh = 5_000.0;

    for i in 1..n {
        let dt = (pts[i][0] - pts[i - 1][0]).max(1e-6);
        let df = pts[i][1] - pts[i - 1][1];
        if df.abs() > max_jump_hz {
            max_jump_hz = df.abs();
        }
        let sl = df / dt;
        slopes.push(sl);
        if sl > flat_thresh {
            n_up += 1;
            pos_slopes.push(sl);
        } else if sl < -flat_thresh {
            n_down += 1;
            neg_slopes.push(sl);
        } else {
            n_flat += 1;
        }
        if sl > step_thresh {
            step_up += 1;
            step_up_dur += dt;
        } else if sl < -step_thresh {
            step_down += 1;
            step_down_dur += dt;
        }
        let sign = if sl > flat_thresh {
            1i8
        } else if sl < -flat_thresh {
            -1i8
        } else {
            0i8
        };
        if sign != 0 {
            if prev_sign != 0 && sign != prev_sign {
                infl_times.push(pts[i][0]);
            }
            prev_sign = sign;
        }
    }

    let n_sl = slopes.len().max(1) as f64;
    let sl_mean = slopes.iter().sum::<f64>() / n_sl;
    let sl_abs_mean = slopes.iter().map(|s| s.abs()).sum::<f64>() / n_sl;
    let sl_pos_mean = if !pos_slopes.is_empty() {
        pos_slopes.iter().sum::<f64>() / pos_slopes.len() as f64
    } else {
        0.0
    };
    let sl_neg_mean = if !neg_slopes.is_empty() {
        neg_slopes.iter().sum::<f64>() / neg_slopes.len() as f64
    } else {
        0.0
    };
    let sl_max = slopes.iter().copied().fold(0.0_f64, f64::max);
    let sl_min = slopes.iter().copied().fold(0.0_f64, f64::min);
    let sl_std = (slopes.iter().map(|s| (s - sl_mean).powi(2)).sum::<f64>() / n_sl).sqrt();
    let sl_beg = slopes.first().copied().unwrap_or(0.0);
    let sl_end = slopes.last().copied().unwrap_or(0.0);

    let quarter_slope = |q_idx: usize| -> f64 {
        if slopes.is_empty() {
            return 0.0;
        }
        let a = (q_idx * slopes.len()) / 4;
        let b = (((q_idx + 1) * slopes.len()) / 4)
            .max(a + 1)
            .min(slopes.len());
        slopes[a..b].iter().sum::<f64>() / (b - a).max(1) as f64
    };

    let mut infl_dts = Vec::new();
    for i in 1..infl_times.len() {
        infl_dts.push((infl_times[i] - infl_times[i - 1]).max(0.0));
    }
    infl_dts.sort_by(|a, b| a.total_cmp(b));
    let infl_dt_min = infl_dts.first().copied().unwrap_or(0.0);
    let infl_dt_max = infl_dts.last().copied().unwrap_or(0.0);
    let infl_dt_mean = if !infl_dts.is_empty() {
        infl_dts.iter().sum::<f64>() / infl_dts.len() as f64
    } else {
        0.0
    };
    let infl_dt_std = if !infl_dts.is_empty() {
        (infl_dts
            .iter()
            .map(|d| (d - infl_dt_mean).powi(2))
            .sum::<f64>()
            / infl_dts.len() as f64)
            .sqrt()
    } else {
        0.0
    };
    let infl_dt_med = quantile_sorted(&infl_dts, 0.5);

    let safe_div = |a: f64, b: f64| if b.abs() > 1e-6 { a / b } else { 0.0 };
    let rocca = vec![
        f_beg,
        f_end,
        f_min,
        f_max,
        f_mean,
        q2,
        f_std,
        q1,
        q2,
        q3,
        q3 - q1,
        f_range,
        safe_div(f_max, f_min),
        safe_div(f_beg, f_end),
        safe_div(f_beg, f_min),
        safe_div(f_end, f_min),
        safe_div(f_max, f_beg),
        safe_div(f_max, f_end),
        dur,
        sl_mean,
        sl_abs_mean,
        sl_pos_mean,
        sl_neg_mean,
        safe_div(sl_pos_mean, sl_neg_mean.abs()),
        sl_max,
        sl_min,
        sl_std,
        sl_beg,
        sl_end,
        quarter_slope(0),
        quarter_slope(1),
        quarter_slope(2),
        quarter_slope(3),
        100.0 * n_up as f64 / n_sl,
        100.0 * n_down as f64 / n_sl,
        100.0 * n_flat as f64 / n_sl,
        infl_times.len() as f64,
        infl_times.len() as f64 / dur,
        infl_dt_min,
        infl_dt_max,
        infl_dt_mean,
        infl_dt_std,
        infl_dt_med,
        step_up as f64,
        step_down as f64,
        (step_up + step_down) as f64,
        step_up_dur / dur,
        step_down_dur / dur,
        min_idx as f64 / (n.saturating_sub(1).max(1)) as f64,
        max_idx as f64 / (n.saturating_sub(1).max(1)) as f64,
    ]
    .into_iter()
    .map(sanitize)
    .collect::<Vec<f64>>();

    // Odontocete / Cetacean prior species classification from ROCCA contour features
    let (species, species_confidence) = classify_contour_species(
        f_mean,
        f_min,
        f_max,
        f_range,
        dur,
        infl_times.len(),
        sl_mean,
    );

    // Extract audio slice over traced time span for exact NLP metrics
    let (shr_db, hnr_db, tracked_jump_hz, chaos_entropy, mut nlp_flags) =
        compute_region_nlp_metrics(samples, sr, t0, t1, f_min, f_max, &pts);
    max_jump_hz = max_jump_hz.max(tracked_jump_hz);
    if max_jump_hz >= 250.0 && !nlp_flags.iter().any(|f| f == "frequency_jump") {
        nlp_flags.push("frequency_jump".into());
    }

    TracedContourAnalysis {
        point_count: n,
        start_sec: sanitize(t0),
        end_sec: sanitize(t1),
        duration_sec: sanitize(dur),
        min_freq_hz: sanitize(f_min),
        max_freq_hz: sanitize(f_max),
        mean_freq_hz: sanitize(f_mean),
        bandwidth_hz: sanitize(f_range),
        slope_hz_s: sanitize(sl_mean),
        inflection_count: infl_times.len(),
        rocca_50_features: rocca,
        species,
        species_confidence: sanitize(species_confidence),
        shr_db: sanitize(shr_db),
        hnr_db: sanitize(hnr_db),
        max_jump_hz: sanitize(max_jump_hz),
        chaos_entropy: sanitize(chaos_entropy),
        nlp_flags,
    }
}

fn classify_contour_species(
    f_mean: f64,
    f_min: f64,
    f_max: f64,
    bw: f64,
    dur: f64,
    infl: usize,
    slope: f64,
) -> (String, f64) {
    // Literature-backed cetacean whistle/call priors (Oswald et al. 2007/2013; Sims et al. 2012)
    if f_max <= 400.0 && dur >= 0.4 {
        if slope > 20.0 && f_min >= 40.0 && f_max <= 300.0 {
            return (
                "North Atlantic Right Whale (Eubalaena glacialis)".into(),
                0.82,
            );
        }
        return ("Baleen Whale Low-Freq Call (Mysticeti)".into(), 0.78);
    }
    if f_mean < 2_500.0 && f_max < 5_000.0 {
        return (
            "Killer Whale / Pilot Whale (Orcinus / Globicephala)".into(),
            0.74,
        );
    }
    if (3_500.0..=8_500.0).contains(&f_mean) && bw <= 4_500.0 {
        return ("Indo-Pacific Humpback Dolphin (Sousa plumbea)".into(), 0.76);
    }
    if (6_000.0..=14_500.0).contains(&f_mean) {
        if infl >= 2 {
            return ("Bottlenose Dolphin (Tursiops truncatus)".into(), 0.84);
        }
        return ("Common Dolphin (Delphinus delphis)".into(), 0.79);
    }
    if f_mean > 14_500.0 {
        return (
            "Pantropical Spotted / Spinner Dolphin (Stenella spp.)".into(),
            0.81,
        );
    }
    ("Odontocete Whistle (Unclassified)".into(), 0.60)
}

fn compute_region_nlp_metrics(
    samples: &[f64],
    sr: f64,
    t0: f64,
    t1: f64,
    f_min: f64,
    f_max: f64,
    pts: &[[f64; 2]],
) -> (f64, f64, f64, f64, Vec<String>) {
    if samples.len() < 64 || !sr.is_finite() || sr <= 0.0 {
        return (-40.0, 0.0, 0.0, 0.0, Vec::new());
    }
    let i0 = ((t0 * sr).floor().max(0.0) as usize).min(samples.len());
    let i1 = ((t1 * sr).ceil().max((i0 + 64) as f64) as usize).min(samples.len());
    let slice = if i1 > i0 + 64 {
        &samples[i0..i1]
    } else {
        samples
    };

    let min_f0 = (f_min * 0.4).clamp(40.0, (sr * 0.35).max(41.0));
    let max_f0 = (f_max * 1.3).clamp(min_f0 + 10.0, (sr * 0.45).max(min_f0 + 10.0));
    let pitch = compute_pitch_contour(slice, sr, min_f0, max_f0);
    let hnr_db = pitch.mean_hnr_db;

    let mut tracked_jump = 0.0_f64;
    for i in 1..pitch.f0_hz.len() {
        if pitch.voiced[i] && pitch.voiced[i - 1] {
            let df = (pitch.f0_hz[i] - pitch.f0_hz[i - 1]).abs();
            if df > tracked_jump {
                tracked_jump = df;
            }
        }
    }

    // Compute FFT-based SHR & normalized Wiener spectral entropy over the traced region
    let mut nfft = 1024usize;
    while nfft > slice.len() && nfft > 64 {
        nfft /= 2;
    }
    if nfft > slice.len() {
        return (-40.0, hnr_db, tracked_jump, 0.0, Vec::new());
    }
    let hop = (nfft / 2).max(32);
    let win: Vec<f64> = (0..nfft)
        .map(|i| 0.5 * (1.0 - (TAU * i as f64 / nfft as f64).cos()))
        .collect();
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nfft);
    let mut scratch = r2c.make_scratch_vec();
    let mut buf = vec![0.0_f64; nfft];
    let mut spec = r2c.make_output_vec();

    let df_hz = sr / nfft as f64;
    let mut shr_vals = Vec::new();
    let mut ent_vals = Vec::new();
    let mut pos = 0usize;
    let mut frame_idx = 0usize;

    while pos + nfft <= slice.len() {
        for i in 0..nfft {
            buf[i] = slice[pos + i] * win[i];
        }
        if r2c
            .process_with_scratch(&mut buf, &mut spec, &mut scratch)
            .is_ok()
        {
            let power: Vec<f64> = spec.iter().map(|c| c.norm_sqr().max(1e-24)).collect();
            let n_bins = power.len();

            // Interpolate traced f0 at this frame center
            let t_frame = t0 + (pos as f64 + 0.5 * nfft as f64) / sr;
            let f0 = interp_traced_freq(pts, t_frame);
            if f0 > 2.0 * df_hz && f0 < sr * 0.45 {
                let sample_peak = |freq: f64| -> f64 {
                    if freq <= df_hz || freq >= sr * 0.49 {
                        return 0.0;
                    }
                    let c = (freq / df_hz).round() as usize;
                    let lo = c.saturating_sub(1);
                    let hi = (c + 1).min(n_bins - 1);
                    power[lo..=hi].iter().copied().fold(0.0_f64, f64::max)
                };
                let harm = sample_peak(f0) + sample_peak(2.0 * f0) + sample_peak(3.0 * f0);
                let sub = sample_peak(0.5 * f0) + sample_peak(f0 / 3.0);
                if harm > 1e-18 {
                    shr_vals.push((10.0 * (sub / harm).max(1e-6).log10()).clamp(-60.0, 20.0));
                }
            }

            // Normalized Shannon spectral entropy over active band
            let b_lo = ((f_min * 0.5 / df_hz).floor() as usize).clamp(1, n_bins - 1);
            let b_hi = ((f_max * 1.5 / df_hz).ceil() as usize).clamp(b_lo + 1, n_bins);
            let band = &power[b_lo..b_hi];
            let sum_p: f64 = band.iter().sum();
            if sum_p > 1e-20 && band.len() > 1 {
                let h: f64 = band
                    .iter()
                    .map(|&p| {
                        let pn = (p / sum_p).max(1e-24);
                        -pn * pn.ln()
                    })
                    .sum();
                let norm_h = (h / (band.len() as f64).ln()).clamp(0.0, 1.0);
                ent_vals.push(norm_h);
            }
        }
        pos += hop;
        frame_idx += 1;
        if frame_idx >= 512 {
            break;
        }
    }

    let shr_db = if !shr_vals.is_empty() {
        shr_vals.sort_by(|a, b| a.total_cmp(b));
        quantile_sorted(&shr_vals, 0.75)
    } else {
        -40.0
    };
    let chaos_entropy = if !ent_vals.is_empty() {
        ent_vals.iter().sum::<f64>() / ent_vals.len() as f64
    } else {
        0.0
    };

    let mut flags = Vec::new();
    if shr_db >= -6.0 {
        flags.push("subharmonics".into());
    }
    if tracked_jump >= 250.0 {
        flags.push("frequency_jump".into());
    }
    if chaos_entropy >= 0.72 && hnr_db < 4.0 {
        flags.push("deterministic_chaos".into());
    }

    (shr_db, hnr_db, tracked_jump, chaos_entropy, flags)
}

fn interp_traced_freq(pts: &[[f64; 2]], t: f64) -> f64 {
    if pts.is_empty() {
        return 0.0;
    }
    if t <= pts[0][0] {
        return pts[0][1];
    }
    if t >= pts[pts.len() - 1][0] {
        return pts[pts.len() - 1][1];
    }
    for w in pts.windows(2) {
        if t >= w[0][0] && t <= w[1][0] {
            let dt = (w[1][0] - w[0][0]).max(1e-9);
            let frac = (t - w[0][0]) / dt;
            return w[0][1] + (w[1][1] - w[0][1]) * frac;
        }
    }
    pts[pts.len() - 1][1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yin_tracks_pure_sine_within_1_percent_and_high_hnr() {
        let sr = 16_000.0;
        let f_true = 440.0;
        let n = 8000;
        let sig: Vec<f64> = (0..n)
            .map(|i| 0.5 * (TAU * f_true * i as f64 / sr).sin())
            .collect();
        let res = compute_pitch_contour(&sig, sr, 100.0, 2000.0);
        assert!(!res.times_sec.is_empty());
        assert!(
            (res.median_f0_hz - f_true).abs() < 4.0,
            "Expected f0 near 440 Hz, got {:.2} Hz",
            res.median_f0_hz
        );
        assert!(
            res.mean_hnr_db > 15.0,
            "Expected high HNR > 15 dB on pure sine, got {:.2} dB",
            res.mean_hnr_db
        );
    }

    #[test]
    fn analyze_traced_contour_computes_50_rocca_features_and_stats() {
        let sr = 48_000.0;
        let n = 24_000;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                let f = 8000.0 + 2000.0 * (TAU * 2.0 * t).sin();
                0.4 * (TAU * f * t).sin()
            })
            .collect();
        let pts = vec![
            [0.05, 8000.0],
            [0.15, 9800.0],
            [0.25, 8000.0],
            [0.35, 6200.0],
            [0.45, 8000.0],
        ];
        let res = analyze_traced_contour(&sig, sr, &pts);
        assert_eq!(res.rocca_50_features.len(), 50);
        assert!((res.duration_sec - 0.40).abs() < 1e-6);
        assert!((res.min_freq_hz - 6200.0).abs() < 1e-6);
        assert!((res.max_freq_hz - 9800.0).abs() < 1e-6);
        assert!(res.inflection_count >= 2);
        assert!(res.species_confidence > 0.5);
    }
}
