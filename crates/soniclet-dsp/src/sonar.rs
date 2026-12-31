//! Passive Sonar Range Modeling (Francois & Garrison 1982 Seawater Absorption)
//! and Acoustic Presence / Call-Bout Effort Analysis.

use serde::{Deserialize, Serialize};

fn default_sl() -> f64 {
    180.0
}
fn default_nl() -> f64 {
    75.0
}
fn default_di() -> f64 {
    0.0
}
fn default_dt() -> f64 {
    10.0
}
fn default_freq_khz() -> f64 {
    10.0
}
fn default_spreading_k() -> f64 {
    2.0
}
fn default_temp_c() -> f64 {
    15.0
}
fn default_salinity_psu() -> f64 {
    35.0
}
fn default_ph() -> f64 {
    8.0
}
fn default_depth_m() -> f64 {
    50.0
}

/// Request parameters for the Passive Sonar Equation with Francois & Garrison (1982) absorption.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SonarRangeRequest {
    /// Source Level (dB re 1 uPa @ 1 m).
    #[serde(default = "default_sl")]
    pub source_level_db: f64,
    /// Ambient Noise Level (dB re 1 uPa).
    #[serde(default = "default_nl")]
    pub noise_level_db: f64,
    /// Receiving Array Directivity Index (dB).
    #[serde(default = "default_di")]
    pub directivity_index_db: f64,
    /// Detection Threshold (dB).
    #[serde(default = "default_dt")]
    pub detection_threshold_db: f64,
    /// Signal frequency in kHz.
    #[serde(default = "default_freq_khz")]
    pub freq_khz: f64,
    /// Geometric spreading exponent `k` in `k * 10 * log10(R_m)` (1.0 cylindrical, 1.5 practical, 2.0 spherical).
    /// Values > 4.0 (e.g., 10.0, 15.0, 20.0) are treated as `k * 10` directly.
    #[serde(default = "default_spreading_k")]
    pub spreading_k: f64,
    /// Seawater temperature in °C.
    #[serde(default = "default_temp_c")]
    pub temp_c: f64,
    /// Seawater salinity in PSU.
    #[serde(default = "default_salinity_psu")]
    pub salinity_psu: f64,
    /// Seawater pH.
    #[serde(default = "default_ph")]
    pub ph: f64,
    /// Depth in meters.
    #[serde(default = "default_depth_m")]
    pub depth_m: f64,
    /// Optional shallow-water spherical-to-cylindrical spreading transition range `R_t` (meters).
    /// When `Some(r_t)` with `r_t > 1.0`, TL uses `20*log10(R)` for `R <= r_t` and
    /// `20*log10(r_t) + 10*log10(R / r_t)` for `R > r_t` (Marsh-Schulkin / coastal waveguide).
    #[serde(default)]
    pub transition_range_m: Option<f64>,
}

impl Default for SonarRangeRequest {
    fn default() -> Self {
        Self {
            source_level_db: default_sl(),
            noise_level_db: default_nl(),
            directivity_index_db: default_di(),
            detection_threshold_db: default_dt(),
            freq_khz: default_freq_khz(),
            spreading_k: default_spreading_k(),
            temp_c: default_temp_c(),
            salinity_psu: default_salinity_psu(),
            ph: default_ph(),
            depth_m: default_depth_m(),
            transition_range_m: None,
        }
    }
}

/// Passive sonar detection range & transmission-loss curve result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SonarRangeResult {
    pub fom_db: f64,
    pub absorption_db_per_km: f64,
    pub sound_speed_mps: f64,
    pub max_range_m: f64,
    pub max_range_km: f64,
    pub range_curve_km: Vec<f64>,
    pub tl_curve_db: Vec<f64>,
}

#[inline]
fn sanitize(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Mackenzie (1981) 9-term seawater sound-speed equation `c(T, S, z)` in m/s
/// (valid for `T in [-2, 30] C`, `S in [25, 40] PSU`, `z in [0, 8000] m`, accuracy `±0.07 m/s`).
pub fn mackenzie_sound_speed_mps(temp_c: f64, salinity_psu: f64, depth_m: f64) -> f64 {
    let t = sanitize(temp_c).clamp(-2.0, 40.0);
    let s = sanitize(salinity_psu).clamp(0.0, 45.0);
    let d = sanitize(depth_m).max(0.0);
    let c = 1448.96 + 4.591 * t - 5.304e-2 * t * t
        + 2.374e-4 * t * t * t
        + 1.340 * (s - 35.0)
        + 1.630e-2 * d
        + 1.675e-7 * d * d
        - 1.025e-2 * t * (s - 35.0)
        - 7.139e-13 * t * d * d * d;
    sanitize(c)
}

/// Exact Francois & Garrison (1982) seawater acoustic absorption `α` in dB/km
/// (boric acid + magnesium sulfate + pure water viscous terms) and sound speed `c` (m/s).
pub fn francois_garrison_absorption(
    freq_khz: f64,
    temp_c: f64,
    salinity_psu: f64,
    ph: f64,
    depth_m: f64,
) -> (f64, f64) {
    let f = freq_khz.max(1e-4);
    let t = temp_c.clamp(-2.0, 40.0);
    let s = salinity_psu.clamp(0.0, 45.0);
    let ph_v = ph.clamp(6.0, 9.5);
    let d = depth_m.max(0.0);

    // Sound speed (Francois & Garrison 1982 Eq. 6)
    let c = 1412.0 + 3.21 * t + 1.19 * s + 0.0167 * d;
    let f2_sq = f * f;

    // 1. Boric acid contribution
    let a1 = (8.86 / c) * 10.0_f64.powf(0.78 * ph_v - 5.0);
    let p1 = 1.0_f64;
    let f1 = 2.8 * (s / 35.0).max(0.0).sqrt() * 10.0_f64.powf(4.0 - 1245.0 / (t + 273.0));
    let alpha_boric = a1 * p1 * f1 * f2_sq / (f2_sq + f1 * f1);

    // 2. Magnesium sulfate (MgSO4) contribution
    let a2 = 21.44 * (s / c) * (1.0 + 0.025 * t);
    let p2 = (1.0 - 1.37e-4 * d + 6.2e-9 * d * d).max(0.0);
    let f2 = (8.17 * 10.0_f64.powf(8.0 - 1990.0 / (t + 273.0))) / (1.0 + 0.0018 * (s - 35.0));
    let alpha_mgso4 = a2 * p2 * f2 * f2_sq / (f2_sq + f2 * f2);

    // 3. Pure water contribution
    let a3 = if t <= 20.0 {
        4.937e-4 - 2.59e-5 * t + 9.11e-7 * t * t - 1.50e-8 * t * t * t
    } else {
        3.964e-4 - 1.146e-5 * t + 1.45e-7 * t * t - 6.5e-10 * t * t * t
    };
    let p3 = (1.0 - 3.83e-5 * d + 4.9e-10 * d * d).max(0.0);
    let alpha_water = a3 * p3 * f2_sq;

    let alpha_total = (alpha_boric + alpha_mgso4 + alpha_water).max(0.0);
    (alpha_total, c)
}

/// Solve the passive sonar range equation `k * 10 * log10(R_m) + α * R_km = FOM`
/// via bisection to `< 0.1 m` precision and generate a 60-point transmission-loss curve.
pub fn compute_sonar_range(req: &SonarRangeRequest) -> SonarRangeResult {
    let sl = sanitize(req.source_level_db);
    let nl = sanitize(req.noise_level_db);
    let di = sanitize(req.directivity_index_db);
    let dt = sanitize(req.detection_threshold_db);
    let fom_db = sl - nl + di - dt;

    let (alpha_db_per_km, _fg_c) = francois_garrison_absorption(
        sanitize(req.freq_khz).max(0.001),
        sanitize(req.temp_c),
        sanitize(req.salinity_psu),
        sanitize(req.ph),
        sanitize(req.depth_m),
    );
    let sound_speed_mps = mackenzie_sound_speed_mps(req.temp_c, req.salinity_psu, req.depth_m);

    let k_raw = sanitize(req.spreading_k).max(0.1);
    let spread_coeff = if k_raw > 4.0 { k_raw } else { k_raw * 10.0 };
    let r_trans = req.transition_range_m.filter(|v| v.is_finite() && *v > 1.0);

    let tl_at_m = |r_m: f64| -> f64 {
        let r = r_m.max(1.0);
        let spread = match r_trans {
            Some(rt) if r > rt => 20.0 * rt.log10() + 10.0 * (r / rt).log10(),
            Some(_) => 20.0 * r.log10(),
            None => spread_coeff * r.log10(),
        };
        spread + alpha_db_per_km * (r * 0.001)
    };

    let max_range_m = if fom_db <= 0.0 {
        0.0
    } else {
        let mut lo = 1.0_f64;
        let mut hi = 100.0_f64;
        let cap = 1.0e8_f64; // 100,000 km upper safety bound
        while tl_at_m(hi) < fom_db && hi < cap {
            hi *= 2.0;
        }
        hi = hi.min(cap);
        if tl_at_m(hi) < fom_db {
            hi
        } else {
            // Bisection to < 0.05 m precision
            for _ in 0..100 {
                let mid = 0.5 * (lo + hi);
                if tl_at_m(mid) < fom_db {
                    lo = mid;
                } else {
                    hi = mid;
                }
                if (hi - lo) < 0.05 {
                    break;
                }
            }
            0.5 * (lo + hi)
        }
    };

    let max_range_km = max_range_m * 0.001;
    let curve_n = 60usize;
    let r_min_km = (max_range_km * 0.02).clamp(0.001, 1.0);
    let r_max_km = (max_range_km * 1.5).max(r_min_km + 0.5);

    let mut range_curve_km = Vec::with_capacity(curve_n);
    let mut tl_curve_db = Vec::with_capacity(curve_n);
    for i in 0..curve_n {
        let frac = i as f64 / (curve_n - 1) as f64;
        let r_km = r_min_km + frac * (r_max_km - r_min_km);
        range_curve_km.push(sanitize(r_km));
        tl_curve_db.push(sanitize(tl_at_m(r_km * 1000.0)));
    }

    SonarRangeResult {
        fom_db: sanitize(fom_db),
        absorption_db_per_km: sanitize(alpha_db_per_km),
        sound_speed_mps: sanitize(sound_speed_mps),
        max_range_m: sanitize(max_range_m),
        max_range_km: sanitize(max_range_km),
        range_curve_km,
        tl_curve_db,
    }
}

/// Single fixed-duration acoustic effort bin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffortBin {
    pub bin_idx: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub count: usize,
    pub present: bool,
}

/// Merged vocalization bout where consecutive calls are separated by `<= max_bout_gap_sec`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallBout {
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration_sec: f64,
    pub call_count: usize,
}

/// Presence/absence effort bins and merged vocalization bouts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresenceBoutResult {
    pub total_duration_sec: f64,
    pub bin_sec: f64,
    pub max_bout_gap_sec: f64,
    pub total_calls: usize,
    pub bins_present: usize,
    pub total_bins: usize,
    pub presence_pct: f64,
    pub bins: Vec<EffortBin>,
    pub bouts: Vec<CallBout>,
}

/// Compute presence/absence effort bins and merged call bouts from detection timestamps.
pub fn compute_presence_bouts(
    times_sec: &[f64],
    total_duration_sec: f64,
    bin_sec: f64,
    max_bout_gap_sec: f64,
) -> PresenceBoutResult {
    let mut times: Vec<f64> = times_sec
        .iter()
        .copied()
        .filter(|t| t.is_finite() && *t >= 0.0)
        .collect();
    times.sort_by(|a, b| a.total_cmp(b));

    let max_t = times.last().copied().unwrap_or(0.0);
    let dur = if total_duration_sec.is_finite() && total_duration_sec > 0.0 {
        total_duration_sec
    } else {
        max_t.max(1.0)
    };
    let bin_w = if bin_sec.is_finite() && bin_sec > 0.0 {
        bin_sec
    } else {
        60.0
    };
    let gap = if max_bout_gap_sec.is_finite() && max_bout_gap_sec >= 0.0 {
        max_bout_gap_sec
    } else {
        30.0
    };

    let n_bins = ((dur / bin_w).ceil() as usize).clamp(1, 100_000);
    let mut counts = vec![0usize; n_bins];
    for &t in &times {
        if t <= dur {
            let idx = ((t / bin_w).floor() as usize).min(n_bins - 1);
            counts[idx] += 1;
        }
    }

    let mut bins = Vec::with_capacity(n_bins);
    let mut bins_present = 0usize;
    for (idx, &count) in counts.iter().enumerate() {
        let start = idx as f64 * bin_w;
        let end = ((idx + 1) as f64 * bin_w).min(dur);
        let present = count > 0;
        if present {
            bins_present += 1;
        }
        bins.push(EffortBin {
            bin_idx: idx,
            start_sec: sanitize(start),
            end_sec: sanitize(end),
            count,
            present,
        });
    }

    let mut bouts: Vec<CallBout> = Vec::new();
    for &t in &times {
        if let Some(last) = bouts.last_mut() {
            if t - last.end_sec <= gap {
                last.end_sec = t;
                last.duration_sec = (last.end_sec - last.start_sec).max(0.0);
                last.call_count += 1;
                continue;
            }
        }
        bouts.push(CallBout {
            start_sec: sanitize(t),
            end_sec: sanitize(t),
            duration_sec: 0.0,
            call_count: 1,
        });
    }

    let presence_pct = if n_bins > 0 {
        100.0 * bins_present as f64 / n_bins as f64
    } else {
        0.0
    };

    PresenceBoutResult {
        total_duration_sec: sanitize(dur),
        bin_sec: sanitize(bin_w),
        max_bout_gap_sec: sanitize(gap),
        total_calls: times.len(),
        bins_present,
        total_bins: n_bins,
        presence_pct: sanitize(presence_pct),
        bins,
        bouts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn francois_garrison_matches_literature_10khz_and_100khz() {
        // Standard seawater: T=10 C, S=35 PSU, pH=8.0, D=0 m
        // Francois & Garrison (1982): ~0.8-1.1 dB/km at 10 kHz, ~30-38 dB/km at 100 kHz
        let (a10, c) = francois_garrison_absorption(10.0, 10.0, 35.0, 8.0, 0.0);
        let (a100, _) = francois_garrison_absorption(100.0, 10.0, 35.0, 8.0, 0.0);
        assert!((c - 1485.75).abs() < 2.0, "Unexpected sound speed {c}");
        assert!(
            a10 > 0.6 && a10 < 1.3,
            "Expected ~0.85 dB/km at 10 kHz, got {a10}"
        );
        assert!(
            a100 > 25.0 && a100 < 42.0,
            "Expected ~33 dB/km at 100 kHz, got {a100}"
        );
    }

    #[test]
    fn sonar_range_bisection_achieves_sub_10cm_precision() {
        let req = SonarRangeRequest {
            source_level_db: 185.0,
            noise_level_db: 75.0,
            directivity_index_db: 3.0,
            detection_threshold_db: 13.0,
            freq_khz: 12.0,
            spreading_k: 2.0,
            temp_c: 15.0,
            salinity_psu: 35.0,
            ph: 8.0,
            depth_m: 100.0,
            transition_range_m: None,
        };
        let res = compute_sonar_range(&req);
        assert_eq!(res.range_curve_km.len(), 60);
        assert_eq!(res.tl_curve_db.len(), 60);
        assert!((res.fom_db - 100.0).abs() < 1e-9);
        // Verify Mackenzie sound speed at T=15 C, S=35 PSU, D=100 m (~1508.3 m/s)
        assert!((res.sound_speed_mps - 1508.3).abs() < 0.5);
        // Verify two-regime spreading gives longer range than pure spherical when R > R_t
        let req_tr = SonarRangeRequest {
            transition_range_m: Some(100.0),
            ..req
        };
        let res_tr = compute_sonar_range(&req_tr);
        assert!(res_tr.max_range_m > res.max_range_m);
        // Verify TL(max_range_m) == FOM to high precision
        let tl_check = 20.0 * res.max_range_m.log10() + res.absorption_db_per_km * res.max_range_km;
        assert!(
            (tl_check - res.fom_db).abs() < 1e-3,
            "TL({:.2} m) = {:.6} dB != FOM {:.6} dB",
            res.max_range_m,
            tl_check,
            res.fom_db
        );
    }

    #[test]
    fn presence_bouts_bins_and_merges_correctly() {
        let times = [5.0, 12.0, 20.0, 150.0, 165.0];
        let res = compute_presence_bouts(&times, 300.0, 60.0, 30.0);
        assert_eq!(res.total_bins, 5);
        assert_eq!(res.bins_present, 2); // bin 0 (0..60) and bin 2 (120..180)
        assert!((res.presence_pct - 40.0).abs() < 1e-6);
        assert_eq!(res.bouts.len(), 2);
        assert_eq!(res.bouts[0].call_count, 3);
        assert!((res.bouts[0].duration_sec - 15.0).abs() < 1e-6);
        assert_eq!(res.bouts[1].call_count, 2);
    }
}
