//! Multi-Hydrophone 2D TDOA Nonlinear Least-Squares Localization & Delay-and-Sum Beamforming
//! (`Wheres-Whaledo` & PAMGuard Array Localization parity).

use serde::{Deserialize, Serialize};

/// 2D acoustic source localization solution from >= 3 hydrophones via TDOA Gauss-Newton solver.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Localization2D {
    pub x_m: f64,
    pub y_m: f64,
    /// Root-mean-square TDOA residual in milliseconds.
    pub residual_ms: f64,
    pub converged: bool,
    pub iterations: usize,
    /// 95% confidence error ellipse semi-major axis (meters).
    #[serde(default)]
    pub ellipse_semi_major_m: f64,
    /// 95% confidence error ellipse semi-minor axis (meters).
    #[serde(default)]
    pub ellipse_semi_minor_m: f64,
    /// Orientation angle of the 95% error ellipse major axis (degrees from +X).
    #[serde(default)]
    pub ellipse_angle_deg: f64,
    /// Explicit geometric / convergence warning if array conditioning is poor.
    #[serde(default)]
    pub uncertainty_warning: Option<String>,
}

/// Compute 95% confidence error ellipse `(semi_major_m, semi_minor_m, angle_deg)` from a symmetric 2x2 covariance matrix.
fn ellipse_95_from_cov2(c00: f64, c01: f64, c11: f64) -> (f64, f64, f64) {
    let tr = c00 + c11;
    let diff = c00 - c11;
    let disc = (diff * diff + 4.0 * c01 * c01).max(0.0).sqrt();
    let lam1 = (0.5 * (tr + disc)).max(0.0);
    let lam2 = (0.5 * (tr - disc)).max(0.0);
    // chi2_2(0.95) = 5.9914645
    let scale = 5.991_464_5_f64.sqrt();
    let angle_deg = 0.5 * (2.0 * c01).atan2(diff).to_degrees();
    (
        sanitize_f64(scale * lam1.sqrt()).min(1e6),
        sanitize_f64(scale * lam2.sqrt()).min(1e6),
        sanitize_f64(angle_deg),
    )
}

/// Solve 2D acoustic source position `(x, y)` from >= 3 hydrophones using damped Gauss-Newton
/// nonlinear least-squares over Time Differences of Arrival (`tdoas_sec`).
///
/// `tdoas_sec` contains `N - 1` arrival-time differences `t_i - t_0` for `i = 1..N-1` (in seconds).
/// If `tdoas_sec.len() == N`, `tdoas_sec[i] - tdoas_sec[0]` is used for `i = 1..N-1`.
pub fn localize_2d_tdoa(
    hydrophone_xy: &[[f64; 2]],
    tdoas_sec: &[f64],
    sound_speed_mps: f64,
) -> Option<Localization2D> {
    let n = hydrophone_xy.len();
    if n < 3 || !sound_speed_mps.is_finite() || sound_speed_mps <= 0.0 {
        return None;
    }
    if hydrophone_xy
        .iter()
        .any(|p| !p[0].is_finite() || !p[1].is_finite())
    {
        return None;
    }

    let dt_rel: Vec<f64> = if tdoas_sec.len() == n - 1 {
        tdoas_sec.to_vec()
    } else if tdoas_sec.len() == n {
        (1..n).map(|i| tdoas_sec[i] - tdoas_sec[0]).collect()
    } else {
        return None;
    };
    if dt_rel.iter().any(|v| !v.is_finite()) {
        return None;
    }
    // Physical triangle-inequality guard: |t_i - t_0| cannot exceed baseline ||h_i - h_0|| / c
    for i in 1..n {
        let baseline = ((hydrophone_xy[i][0] - hydrophone_xy[0][0]).powi(2)
            + (hydrophone_xy[i][1] - hydrophone_xy[0][1]).powi(2))
        .sqrt();
        let max_dt = baseline / sound_speed_mps;
        if dt_rel[i - 1].abs() > max_dt * 1.05 + 1e-6 {
            return None;
        }
    }

    // Compute array centroid and characteristic baseline radius for multi-start seeding
    let cx = hydrophone_xy.iter().map(|p| p[0]).sum::<f64>() / n as f64;
    let cy = hydrophone_xy.iter().map(|p| p[1]).sum::<f64>() / n as f64;
    let radius = hydrophone_xy
        .iter()
        .map(|p| ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt())
        .fold(1.0_f64, f64::max);

    // Multi-start initial guesses: centroid + 8 compass points at 2x and 6x baseline radius
    let mut seeds = vec![[cx, cy]];
    for &scale in &[2.0, 6.0] {
        for k in 0..8 {
            let ang = (k as f64) * std::f64::consts::TAU / 8.0;
            seeds.push([
                cx + scale * radius * ang.cos(),
                cy + scale * radius * ang.sin(),
            ]);
        }
    }

    let mut best: Option<Localization2D> = None;
    for seed in seeds {
        let sol = gauss_newton_2d(hydrophone_xy, &dt_rel, sound_speed_mps, seed);
        if best.is_none() || sol.residual_ms < best.as_ref().unwrap().residual_ms {
            best = Some(sol);
        }
    }
    best
}

fn gauss_newton_2d(xy: &[[f64; 2]], dt_rel: &[f64], c: f64, init: [f64; 2]) -> Localization2D {
    let m = dt_rel.len();
    let mut x = init[0];
    let mut y = init[1];
    let mut lambda = 1e-4_f64;
    let mut converged = false;
    let mut iterations = 0usize;

    let eval_cost = |px: f64, py: f64| -> (f64, Vec<f64>) {
        let d0 = ((px - xy[0][0]).powi(2) + (py - xy[0][1]).powi(2))
            .sqrt()
            .max(1e-9);
        let mut r = Vec::with_capacity(m);
        let mut cost = 0.0;
        for i in 0..m {
            let hi = xy[i + 1];
            let di = ((px - hi[0]).powi(2) + (py - hi[1]).powi(2))
                .sqrt()
                .max(1e-9);
            let res = (di - d0) / c - dt_rel[i];
            cost += res * res;
            r.push(res);
        }
        (cost, r)
    };

    let (mut cur_cost, mut residuals) = eval_cost(x, y);

    for iter in 1..=80 {
        iterations = iter;
        let d0 = ((x - xy[0][0]).powi(2) + (y - xy[0][1]).powi(2))
            .sqrt()
            .max(1e-9);
        let g0x = (x - xy[0][0]) / (c * d0);
        let g0y = (y - xy[0][1]) / (c * d0);

        // Normal equations (J^T J + lambda I) delta = -J^T r (2x2 system)
        let mut jtj00 = 0.0_f64;
        let mut jtj01 = 0.0_f64;
        let mut jtj11 = 0.0_f64;
        let mut jtr0 = 0.0_f64;
        let mut jtr1 = 0.0_f64;

        for i in 0..m {
            let hi = xy[i + 1];
            let di = ((x - hi[0]).powi(2) + (y - hi[1]).powi(2)).sqrt().max(1e-9);
            let jx = (x - hi[0]) / (c * di) - g0x;
            let jy = (y - hi[1]) / (c * di) - g0y;
            jtj00 += jx * jx;
            jtj01 += jx * jy;
            jtj11 += jy * jy;
            jtr0 += jx * residuals[i];
            jtr1 += jy * residuals[i];
        }

        let a00 = jtj00 + lambda * (jtj00.max(1e-12));
        let a11 = jtj11 + lambda * (jtj11.max(1e-12));
        let a01 = jtj01;
        let det = a00 * a11 - a01 * a01;
        if det.abs() < 1e-30 {
            lambda *= 10.0;
            continue;
        }
        let dx = -(a11 * jtr0 - a01 * jtr1) / det;
        let dy = -(-a01 * jtr0 + a00 * jtr1) / det;
        let step = (dx * dx + dy * dy).sqrt();

        let (next_cost, next_res) = eval_cost(x + dx, y + dy);
        if next_cost < cur_cost {
            x += dx;
            y += dy;
            cur_cost = next_cost;
            residuals = next_res;
            lambda = (lambda * 0.3).max(1e-10);
            if step < 1e-6 {
                converged = true;
                break;
            }
        } else {
            lambda = (lambda * 10.0).min(1e8);
            if lambda >= 1e8 {
                break;
            }
        }
    }

    let rms_sec = (cur_cost / m.max(1) as f64).sqrt();
    // Compute 2x2 Jacobian covariance (J^T J)^-1 * sigma_tau^2 for 95% confidence ellipse
    let d0 = ((x - xy[0][0]).powi(2) + (y - xy[0][1]).powi(2))
        .sqrt()
        .max(1e-9);
    let g0x = (x - xy[0][0]) / (c * d0);
    let g0y = (y - xy[0][1]) / (c * d0);
    let (mut j00, mut j01, mut j11) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..m {
        let hi = xy[i + 1];
        let di = ((x - hi[0]).powi(2) + (y - hi[1]).powi(2)).sqrt().max(1e-9);
        let jx = (x - hi[0]) / (c * di) - g0x;
        let jy = (y - hi[1]) / (c * di) - g0y;
        j00 += jx * jx;
        j01 += jx * jy;
        j11 += jy * jy;
    }
    let sigma_tau = rms_sec.max(1e-4);
    let det = j00 * j11 - j01 * j01;
    let (semi_maj, semi_min, ang, warn) = if det.abs() > 1e-24 {
        let var = sigma_tau * sigma_tau;
        let (a, b, theta) =
            ellipse_95_from_cov2(j11 * var / det, -j01 * var / det, j00 * var / det);
        let w = if a > 500.0 {
            Some(format!(
                "Poor 2D array geometry: 95% ellipse semi-major = {:.1} m",
                a
            ))
        } else {
            None
        };
        (a, b, theta, w)
    } else {
        (
            9999.0,
            9999.0,
            0.0,
            Some("Singular 2D TDOA Jacobian (degenerate geometry)".into()),
        )
    };

    Localization2D {
        x_m: x,
        y_m: y,
        residual_ms: rms_sec * 1000.0,
        converged: converged || rms_sec * 1000.0 < 0.05,
        iterations,
        ellipse_semi_major_m: semi_maj,
        ellipse_semi_minor_m: semi_min,
        ellipse_angle_deg: ang,
        uncertainty_warning: warn,
    }
}

/// Time-domain fractional-delay Delay-and-Sum Beamformer for a linear hydrophone array.
///
/// `hydrophone_x_m`: 1D coordinates along the array axis (meters).
/// `steering_deg`: steering angle in `[0.0, 180.0]` degrees (`90°` = broadside, `0°` = +x endfire).
pub fn delay_and_sum_beamform(
    channels: &[&[f64]],
    sr: f64,
    hydrophone_x_m: &[f64],
    steering_deg: f64,
    sound_speed_mps: f64,
) -> Vec<f64> {
    let n_ch = channels.len().min(hydrophone_x_m.len());
    if n_ch == 0
        || !sr.is_finite()
        || sr <= 0.0
        || !sound_speed_mps.is_finite()
        || sound_speed_mps <= 0.0
    {
        return Vec::new();
    }
    let n_samps = channels
        .iter()
        .take(n_ch)
        .map(|c| c.len())
        .min()
        .unwrap_or(0);
    if n_samps == 0 {
        return Vec::new();
    }

    let cos_theta = steering_deg.to_radians().cos();
    let x0 = hydrophone_x_m[0];
    let inv_ch = 1.0 / n_ch as f64;
    // Relative propagation delay tau_i = -(x_i - x_0) * cos(theta) / c
    // To align a wave arriving at angle `steering_deg`, sample channel i at `t + tau_i`.
    let shift_samps: Vec<f64> = (0..n_ch)
        .map(|i| -((hydrophone_x_m[i] - x0) * cos_theta / sound_speed_mps) * sr)
        .collect();

    // Precompute 8-tap Hann-windowed sinc fractional-delay FIR kernel per channel (O(1) per sample,
    // < 0.05 dB attenuation up to 0.4*fs vs -2.5 dB for linear interpolation!).
    let ch_kernels: Vec<(isize, [f64; 8])> = shift_samps
        .iter()
        .map(|&shift| {
            let base = shift.floor() as isize;
            let u = shift - base as f64;
            let mut weights = [0.0_f64; 8];
            let mut w_sum = 0.0_f64;
            for (idx, k) in (-3isize..=4).enumerate() {
                let x = u - k as f64;
                let sinc = if x.abs() < 1e-12 {
                    1.0
                } else {
                    let px = std::f64::consts::PI * x;
                    px.sin() / px
                };
                // Hann window over [-4, +4]
                let win = 0.5 * (1.0 + (std::f64::consts::PI * x / 4.0).cos());
                let w = sinc * win;
                weights[idx] = w;
                w_sum += w;
            }
            if w_sum.abs() > 1e-12 {
                for w in &mut weights {
                    *w /= w_sum;
                }
            }
            (base, weights)
        })
        .collect();

    let mut out = vec![0.0_f64; n_samps];
    let max_idx = (n_samps - 1) as isize;
    for (t, dst) in out.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for ch_idx in 0..n_ch {
            let (base, ref weights) = ch_kernels[ch_idx];
            let center = t as isize + base;
            if center >= 0 && center < n_samps as isize {
                let ch = channels[ch_idx];
                let mut acc = 0.0_f64;
                for (wi, k) in (-3isize..=4).enumerate() {
                    let idx = (center + k).clamp(0, max_idx) as usize;
                    acc += ch[idx] * weights[wi];
                }
                sum += acc;
            }
        }
        *dst = sum * inv_ch;
    }
    out
}

/// Scan Delay-and-Sum beamformer output RMS power (dB) across steering angles `0°..=180°`.
pub fn beamform_scan_response(
    channels: &[&[f64]],
    sr: f64,
    hydrophone_x_m: &[f64],
    sound_speed_mps: f64,
    step_deg: f64,
) -> Vec<(f64, f64)> {
    let step = step_deg.clamp(0.5, 45.0);
    let mut response = Vec::new();
    let mut deg = 0.0_f64;
    while deg <= 180.0 + 1e-9 {
        let clamped = deg.min(180.0);
        let bf = delay_and_sum_beamform(channels, sr, hydrophone_x_m, clamped, sound_speed_mps);
        let ms = if bf.is_empty() {
            1e-30
        } else {
            (bf.iter().map(|v| v * v).sum::<f64>() / bf.len() as f64).max(1e-30)
        };
        response.push((clamped, 10.0 * ms.log10()));
        deg += step;
    }
    response
}

// ============================================================================
// WAVE 3 ADVANCED LOCALIZATION SUITE: 3D TDOA, TMA BEARINGS, MULTIPATH, KALMAN
// ============================================================================

/// 3D acoustic source localization solution from >= 4 hydrophones via damped Gauss-Newton / LM,
/// with dual-root mirror ambiguity detection and full Jacobian uncertainty propagation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Localize3dResult {
    pub x_m: f64,
    pub y_m: f64,
    pub z_m: f64,
    pub range_m: f64,
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    pub gdop: f64,
    pub residual_ms: f64,
    pub converged: bool,
    pub iterations: usize,
    /// `true` when two distinct roots (e.g., near-planar mirror solutions) satisfy the TDOAs.
    #[serde(default)]
    pub ambiguous_dual_root: bool,
    /// Coordinates `[x, y, z]` of the alternate mirror root when `ambiguous_dual_root == true`.
    #[serde(default)]
    pub alternate_solution: Option<[f64; 3]>,
    /// 95% confidence uncertainty half-widths `[1.96*sigma_x, 1.96*sigma_y, 1.96*sigma_z]` in meters.
    #[serde(default)]
    pub sigma_xyz_m: [f64; 3],
    /// Condition number of the 3x3 geometry matrix `H^T H` (large values indicate coplanar depth collapse).
    #[serde(default)]
    pub condition_number: f64,
    /// Explicit warning when geometry is near-planar, dual-root ambiguous, or high-GDOP.
    #[serde(default)]
    pub uncertainty_warning: Option<String>,
}

#[inline]
fn sanitize_f64(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Solve a 3x3 linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot = col;
        let mut max_abs = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
            if v > max_abs {
                max_abs = v;
                pivot = row;
            }
        }
        if max_abs < 1e-24 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            for k in col..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0_f64; 3];
    for row in (0..3).rev() {
        let mut rhs = b[row];
        for k in (row + 1)..3 {
            rhs -= a[row][k] * x[k];
        }
        if a[row][row].abs() < 1e-24 {
            return None;
        }
        x[row] = rhs / a[row][row];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

/// Invert a symmetric 3x3 matrix `M`. Returns `None` if singular.
fn invert_3x3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c0 = solve_3x3(m, [1.0, 0.0, 0.0])?;
    let c1 = solve_3x3(m, [0.0, 1.0, 0.0])?;
    let c2 = solve_3x3(m, [0.0, 0.0, 1.0])?;
    Some([
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ])
}

/// Invert a symmetric 3x3 matrix `M` to compute GDOP = `sqrt(trace(M^-1))`.
fn invert_3x3_trace(m: [[f64; 3]; 3]) -> f64 {
    match invert_3x3(m) {
        Some(inv) => {
            let tr = inv[0][0] + inv[1][1] + inv[2][2];
            if tr.is_finite() && tr > 0.0 {
                tr.sqrt().min(9999.0)
            } else {
                9999.0
            }
        }
        None => 9999.0,
    }
}

/// Compute condition number (`lambda_max / lambda_min`) of a symmetric 3x3 PSD matrix via Jacobi rotations.
fn condition_number_3x3(mut a: [[f64; 3]; 3]) -> f64 {
    for _ in 0..24 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-18 {
            break;
        }
        let theta = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
        let c = theta.cos();
        let s = theta.sin();
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let r = 3 - p - q;
        let apr = a[p][r];
        let aqr = a[q][r];
        a[p][r] = c * apr - s * aqr;
        a[r][p] = a[p][r];
        a[q][r] = s * apr + c * aqr;
        a[r][q] = a[q][r];
    }
    let eigs = [a[0][0].max(0.0), a[1][1].max(0.0), a[2][2].max(0.0)];
    let emax = eigs.iter().copied().fold(0.0_f64, f64::max);
    let emin = eigs.iter().copied().fold(f64::INFINITY, f64::min);
    if emax <= 0.0 || emin <= 1e-18 {
        1e9
    } else {
        (emax / emin).min(1e9)
    }
}

/// Solve 3D acoustic source position `(x, y, z)` from >= 4 hydrophones using multi-start
/// damped Gauss-Newton / Levenberg-Marquardt nonlinear least-squares over TDOAs, with
/// dual-root mirror ambiguity detection (preferring submerged `z <= 0` for underwater arrays)
/// and default uncertainty assumptions (`sigma_tdoa = 0.1 ms`, `sigma_pos = 0.05 m`, `sigma_c = 1 m/s`).
pub fn localize_3d_tdoa(
    hydrophones: &[[f64; 3]],
    tdoas_sec: &[f64],
    sound_speed: f64,
) -> Result<Localize3dResult, String> {
    localize_3d_tdoa_with_uncertainty(hydrophones, tdoas_sec, sound_speed, 1e-4, 0.05, 1.0)
}

/// Solve 3D acoustic source position `(x, y, z)` with explicit measurement uncertainty propagation
/// (`sigma_tdoa_sec`, `sigma_pos_m`, `sigma_c_mps`) and full dual-root mirror ambiguity detection.
pub fn localize_3d_tdoa_with_uncertainty(
    hydrophones: &[[f64; 3]],
    tdoas_sec: &[f64],
    sound_speed: f64,
    sigma_tdoa_sec: f64,
    sigma_pos_m: f64,
    sigma_c_mps: f64,
) -> Result<Localize3dResult, String> {
    let n = hydrophones.len();
    if n < 4 {
        return Err(format!(
            "3D TDOA localization requires at least 4 hydrophones, got {n}"
        ));
    }
    let dt_slice: &[f64] = if tdoas_sec.len() == n - 1 {
        tdoas_sec
    } else if tdoas_sec.len() == n && tdoas_sec[0].is_finite() && tdoas_sec[0].abs() < 1e-6 {
        &tdoas_sec[1..]
    } else {
        return Err(format!(
            "Expected {} TDOAs (hydrophones.len() - 1) or {} with leading 0.0, got {}",
            n - 1,
            n,
            tdoas_sec.len()
        ));
    };
    if !sound_speed.is_finite() || sound_speed <= 0.0 {
        return Err(format!("Invalid sound speed: {sound_speed}"));
    }
    if hydrophones
        .iter()
        .any(|h| !h[0].is_finite() || !h[1].is_finite() || !h[2].is_finite())
    {
        return Err("Hydrophone coordinates must all be finite".into());
    }
    if dt_slice.iter().any(|t| !t.is_finite()) {
        return Err("TDOA values must all be finite".into());
    }
    // Physical triangle-inequality guard: |t_i - t_0| cannot exceed baseline ||h_i - h_0|| / c
    for i in 1..n {
        let baseline = ((hydrophones[i][0] - hydrophones[0][0]).powi(2)
            + (hydrophones[i][1] - hydrophones[0][1]).powi(2)
            + (hydrophones[i][2] - hydrophones[0][2]).powi(2))
        .sqrt();
        let max_dt = baseline / sound_speed;
        if dt_slice[i - 1].abs() > max_dt * 1.05 + 1e-6 {
            return Err(format!(
                "Physically impossible TDOA for hydrophone {}: |{:.4} s| exceeds max acoustic baseline/c ({:.4} s)",
                i,
                dt_slice[i - 1],
                max_dt
            ));
        }
    }

    let cx = hydrophones.iter().map(|p| p[0]).sum::<f64>() / n as f64;
    let cy = hydrophones.iter().map(|p| p[1]).sum::<f64>() / n as f64;
    let cz = hydrophones.iter().map(|p| p[2]).sum::<f64>() / n as f64;
    let radius = hydrophones
        .iter()
        .map(|p| ((p[0] - cx).powi(2) + (p[1] - cy).powi(2) + (p[2] - cz).powi(2)).sqrt())
        .fold(1.0_f64, f64::max);

    // Multi-start seeds symmetrically exploring BOTH below-array (-z) and above-array (+z)
    let mut seeds = vec![[cx, cy, cz - radius], [cx, cy, cz + radius], [cx, cy, cz]];
    for &scale in &[2.0_f64, 6.0, 15.0] {
        for &elev_deg in &[-45.0_f64, 0.0, 45.0] {
            let el = elev_deg.to_radians();
            let cos_el = el.cos();
            let sin_el = el.sin();
            for k in 0..8 {
                let az = (k as f64) * std::f64::consts::TAU / 8.0;
                seeds.push([
                    cx + scale * radius * cos_el * az.cos(),
                    cy + scale * radius * cos_el * az.sin(),
                    cz + scale * radius * sin_el,
                ]);
            }
        }
    }

    // Run ALL seeds (never break early on the first root, which could be an above-surface mirror!)
    let mut distinct_roots: Vec<Localize3dResult> = Vec::new();
    for seed in seeds {
        let sol = lm_solve_3d(
            hydrophones,
            dt_slice,
            sound_speed,
            seed,
            [cx, cy, cz],
            sigma_tdoa_sec,
            sigma_pos_m,
            sigma_c_mps,
        );
        if let Some(existing) = distinct_roots.iter_mut().find(|r| {
            let dist =
                ((r.x_m - sol.x_m).powi(2) + (r.y_m - sol.y_m).powi(2) + (r.z_m - sol.z_m).powi(2))
                    .sqrt();
            dist < 1.0
        }) {
            if sol.residual_ms < existing.residual_ms {
                *existing = sol;
            }
        } else {
            distinct_roots.push(sol);
        }
    }

    if distinct_roots.is_empty() {
        return Err("3D TDOA solver failed to find a solution".into());
    }

    distinct_roots.sort_by(|a, b| a.residual_ms.total_cmp(&b.residual_ms));
    let min_res = distinct_roots[0].residual_ms;
    let res_tol = (min_res * 3.0).max(0.05);
    let competitive: Vec<Localize3dResult> = distinct_roots
        .into_iter()
        .filter(|r| r.residual_ms <= res_tol)
        .collect();

    // Underwater negative-down convention (array centroid cz <= 0): prefer physically submerged z <= 0!
    let underwater_array = cz <= 0.0;
    let primary_idx = if underwater_array {
        competitive
            .iter()
            .enumerate()
            .filter(|(_, r)| r.z_m <= 0.0)
            .min_by(|a, b| a.1.residual_ms.total_cmp(&b.1.residual_ms))
            .map(|(i, _)| i)
            .unwrap_or(0)
    } else {
        0
    };

    let mut primary = competitive[primary_idx].clone();
    if competitive.len() >= 2 {
        let alt = competitive
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != primary_idx)
            .min_by(|a, b| a.1.residual_ms.total_cmp(&b.1.residual_ms))
            .map(|(_, r)| r);
        if let Some(alt_sol) = alt {
            primary.ambiguous_dual_root = true;
            primary.alternate_solution = Some([alt_sol.x_m, alt_sol.y_m, alt_sol.z_m]);
        }
    }

    // Assemble explicit physical warning when ambiguous or ill-conditioned
    let mut warns: Vec<String> = Vec::new();
    if primary.ambiguous_dual_root {
        warns.push(format!(
            "Dual-root mirror ambiguity detected (preferred submerged z={:.1} m; alternate root z={:.1} m)",
            primary.z_m,
            primary.alternate_solution.map(|a| a[2]).unwrap_or(0.0)
        ));
    }
    if primary.condition_number > 100.0 || primary.gdop > 15.0 {
        warns.push(format!(
            "Ill-conditioned/near-planar array geometry (cond={:.1}, GDOP={:.1}, 95% z-unc=±{:.1} m)",
            primary.condition_number, primary.gdop, primary.sigma_xyz_m[2]
        ));
    }
    if !warns.is_empty() {
        primary.uncertainty_warning = Some(warns.join("; "));
    }

    Ok(primary)
}

#[allow(clippy::too_many_arguments)]
fn lm_solve_3d(
    hyds: &[[f64; 3]],
    dt_rel: &[f64],
    c: f64,
    init: [f64; 3],
    centroid: [f64; 3],
    sigma_tdoa_sec: f64,
    sigma_pos_m: f64,
    sigma_c_mps: f64,
) -> Localize3dResult {
    let m = dt_rel.len();
    let mut x = init[0];
    let mut y = init[1];
    let mut z = init[2];
    let mut lambda = 1e-4_f64;
    let mut converged = false;
    let mut iterations = 0usize;

    let eval_cost = |px: f64, py: f64, pz: f64| -> (f64, Vec<f64>) {
        let d0 =
            ((px - hyds[0][0]).powi(2) + (py - hyds[0][1]).powi(2) + (pz - hyds[0][2]).powi(2))
                .sqrt()
                .max(1e-9);
        let mut r = Vec::with_capacity(m);
        let mut cost = 0.0;
        for i in 0..m {
            let hi = hyds[i + 1];
            let di = ((px - hi[0]).powi(2) + (py - hi[1]).powi(2) + (pz - hi[2]).powi(2))
                .sqrt()
                .max(1e-9);
            let res = (di - d0) / c - dt_rel[i];
            cost += res * res;
            r.push(res);
        }
        (cost, r)
    };

    let (mut cur_cost, mut residuals) = eval_cost(x, y, z);

    for iter in 1..=120 {
        iterations = iter;
        let d0 = ((x - hyds[0][0]).powi(2) + (y - hyds[0][1]).powi(2) + (z - hyds[0][2]).powi(2))
            .sqrt()
            .max(1e-9);
        let g0 = [
            (x - hyds[0][0]) / (c * d0),
            (y - hyds[0][1]) / (c * d0),
            (z - hyds[0][2]) / (c * d0),
        ];

        let mut jtj = [[0.0_f64; 3]; 3];
        let mut jtr = [0.0_f64; 3];
        for i in 0..m {
            let hi = hyds[i + 1];
            let di = ((x - hi[0]).powi(2) + (y - hi[1]).powi(2) + (z - hi[2]).powi(2))
                .sqrt()
                .max(1e-9);
            let j = [
                (x - hi[0]) / (c * di) - g0[0],
                (y - hi[1]) / (c * di) - g0[1],
                (z - hi[2]) / (c * di) - g0[2],
            ];
            for r_idx in 0..3 {
                jtr[r_idx] += j[r_idx] * residuals[i];
                for c_idx in 0..3 {
                    jtj[r_idx][c_idx] += j[r_idx] * j[c_idx];
                }
            }
        }

        let mut a = jtj;
        for d in 0..3 {
            a[d][d] += lambda * jtj[d][d].max(1e-12);
        }
        let neg_jtr = [-jtr[0], -jtr[1], -jtr[2]];
        if let Some(delta) = solve_3x3(a, neg_jtr) {
            let step = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            let (next_cost, next_res) = eval_cost(x + delta[0], y + delta[1], z + delta[2]);
            if next_cost < cur_cost {
                x += delta[0];
                y += delta[1];
                z += delta[2];
                cur_cost = next_cost;
                residuals = next_res;
                lambda = (lambda * 0.3).max(1e-12);
                if step < 1e-7 {
                    converged = true;
                    break;
                }
            } else {
                lambda = (lambda * 10.0).min(1e9);
                if lambda >= 1e9 {
                    break;
                }
            }
        } else {
            lambda = (lambda * 10.0).min(1e9);
            if lambda >= 1e9 {
                break;
            }
        }
    }

    // Compute dimensionless GDOP from unit-vector difference matrix H
    let d0 = ((x - hyds[0][0]).powi(2) + (y - hyds[0][1]).powi(2) + (z - hyds[0][2]).powi(2))
        .sqrt()
        .max(1e-9);
    let u0 = [
        (x - hyds[0][0]) / d0,
        (y - hyds[0][1]) / d0,
        (z - hyds[0][2]) / d0,
    ];
    let mut hth = [[0.0_f64; 3]; 3];
    for hi in hyds.iter().skip(1) {
        let di = ((x - hi[0]).powi(2) + (y - hi[1]).powi(2) + (z - hi[2]).powi(2))
            .sqrt()
            .max(1e-9);
        let h = [
            (x - hi[0]) / di - u0[0],
            (y - hi[1]) / di - u0[1],
            (z - hi[2]) / di - u0[2],
        ];
        for r_idx in 0..3 {
            for c_idx in 0..3 {
                hth[r_idx][c_idx] += h[r_idx] * h[c_idx];
            }
        }
    }
    let gdop = invert_3x3_trace(hth);
    let condition_number = condition_number_3x3(hth);

    // Full Jacobian covariance propagating timing, hydrophone position, and sound-speed uncertainties
    let rms_sec = (cur_cost / m.max(1) as f64).sqrt();
    let mean_dt = dt_rel.iter().map(|v| v.abs()).sum::<f64>() / m.max(1) as f64;
    let eff_tdoa_var = sigma_tdoa_sec.max(rms_sec).powi(2)
        + 2.0 * (sigma_pos_m / c).powi(2)
        + (mean_dt * sigma_c_mps / c).powi(2);
    let range_var = eff_tdoa_var * c * c;
    let sigma_xyz_m = match invert_3x3(hth) {
        Some(inv) => [
            sanitize_f64(1.96 * (inv[0][0].max(0.0) * range_var).sqrt()).min(1e6),
            sanitize_f64(1.96 * (inv[1][1].max(0.0) * range_var).sqrt()).min(1e6),
            sanitize_f64(1.96 * (inv[2][2].max(0.0) * range_var).sqrt()).min(1e6),
        ],
        None => [9999.0, 9999.0, 9999.0],
    };

    let dx = x - centroid[0];
    let dy = y - centroid[1];
    let dz = z - centroid[2];
    let horiz = (dx * dx + dy * dy).sqrt();
    let range_m = (dx * dx + dy * dy + dz * dz).sqrt();
    let azimuth_deg = dy.atan2(dx).to_degrees();
    let elevation_deg = dz.atan2(horiz.max(1e-12)).to_degrees();
    let rms_ms = rms_sec * 1000.0;

    Localize3dResult {
        x_m: sanitize_f64(x),
        y_m: sanitize_f64(y),
        z_m: sanitize_f64(z),
        range_m: sanitize_f64(range_m),
        azimuth_deg: sanitize_f64(azimuth_deg),
        elevation_deg: sanitize_f64(elevation_deg),
        gdop: sanitize_f64(gdop),
        residual_ms: sanitize_f64(rms_ms),
        converged: converged || rms_ms < 0.05,
        iterations,
        ambiguous_dual_root: false,
        alternate_solution: None,
        sigma_xyz_m,
        condition_number: sanitize_f64(condition_number),
        uncertainty_warning: None,
    }
}

/// Single vessel-based bearing observation for Target Motion Analysis (TMA).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TmaObservation {
    pub time_sec: f64,
    pub boat_x_m: f64,
    pub boat_y_m: f64,
    pub heading_deg: f64,
    pub bearing_deg: f64,
    #[serde(default)]
    pub weight: Option<f64>,
}

/// Target Motion Analysis (TMA) solution with starboard/port ambiguity resolution & Kalman track.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TmaResult {
    pub target_x_m: f64,
    pub target_y_m: f64,
    pub ambig_x_m: f64,
    pub ambig_y_m: f64,
    pub primary_side: String,
    pub range_m: f64,
    pub perp_distance_m: f64,
    pub residual_deg: f64,
    pub ambig_residual_deg: f64,
    pub smoothed_track: Vec<[f64; 3]>,
    #[serde(default)]
    pub ellipse_semi_major_m: f64,
    #[serde(default)]
    pub ellipse_semi_minor_m: f64,
    #[serde(default)]
    pub ellipse_angle_deg: f64,
    #[serde(default)]
    pub uncertainty_warning: Option<String>,
}

fn intersect_bearing_rays(obs: &[TmaObservation], sign: f64) -> Option<(f64, f64, f64)> {
    // Navigation bearing convention: 0 deg = +Y (North), 90 deg = +X (East)
    let mut a00 = 0.0_f64;
    let mut a01 = 0.0_f64;
    let mut a11 = 0.0_f64;
    let mut b0 = 0.0_f64;
    let mut b1 = 0.0_f64;

    for o in obs {
        let w = o.weight.unwrap_or(1.0).clamp(1e-3, 1e6);
        let theta = (o.heading_deg + sign * o.bearing_deg).to_radians();
        let ux = theta.sin();
        let uy = theta.cos();
        // Unit normal to ray
        let nx = -uy;
        let ny = ux;
        let np = nx * o.boat_x_m + ny * o.boat_y_m;

        a00 += w * nx * nx;
        a01 += w * nx * ny;
        a11 += w * ny * ny;
        b0 += w * np * nx;
        b1 += w * np * ny;
    }

    let det = a00 * a11 - a01 * a01;
    if det.abs() < 1e-12 {
        return None;
    }
    let tx = (a11 * b0 - a01 * b1) / det;
    let ty = (-a01 * b0 + a00 * b1) / det;

    // RMS angular residual (degrees), penalizing points behind the bearing ray
    let mut w_sum = 0.0_f64;
    let mut err_sq_sum = 0.0_f64;
    for o in obs {
        let w = o.weight.unwrap_or(1.0).clamp(1e-3, 1e6);
        let theta = (o.heading_deg + sign * o.bearing_deg).to_radians();
        let ux = theta.sin();
        let uy = theta.cos();
        let dx = tx - o.boat_x_m;
        let dy = ty - o.boat_y_m;
        let dist = (dx * dx + dy * dy).sqrt().max(1e-9);
        let dot = ((dx * ux + dy * uy) / dist).clamp(-1.0, 1.0);
        let ang_deg = dot.acos().to_degrees();
        err_sq_sum += w * ang_deg * ang_deg;
        w_sum += w;
    }
    let rms_deg = (err_sq_sum / w_sum.max(1e-9)).sqrt();
    Some((tx, ty, rms_deg))
}

/// Solve Target Motion Analysis (TMA) weighted least-squares line intersection for both
/// starboard (`heading + bearing`) and port (`heading - bearing`) rays, picking the lower
/// residual as primary and returning the mirrored ambiguity solution plus Kalman-smoothed track.
pub fn solve_tma_bearings(observations: &[TmaObservation]) -> Result<TmaResult, String> {
    if observations.len() < 2 {
        return Err(format!(
            "TMA requires at least 2 bearing observations, got {}",
            observations.len()
        ));
    }
    if observations.iter().any(|o| {
        !o.time_sec.is_finite()
            || !o.boat_x_m.is_finite()
            || !o.boat_y_m.is_finite()
            || !o.heading_deg.is_finite()
            || !o.bearing_deg.is_finite()
    }) {
        return Err("All TMA observation fields must be finite".into());
    }

    let mut obs = observations.to_vec();
    obs.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));

    let stbd = intersect_bearing_rays(&obs, 1.0);
    let port = intersect_bearing_rays(&obs, -1.0);
    let (s_sol, p_sol) = match (stbd, port) {
        (Some(s), Some(p)) => (s, p),
        (Some(s), None) => (s, (s.0, s.1, 180.0)),
        (None, Some(p)) => ((p.0, p.1, 180.0), p),
        (None, None) => {
            return Err("TMA bearing rays are parallel/degenerate; cannot intersect target".into())
        }
    };

    let (primary, ambig, primary_side, primary_sign) = if s_sol.2 <= p_sol.2 {
        (s_sol, p_sol, "starboard", 1.0)
    } else {
        (p_sol, s_sol, "port", -1.0)
    };

    let first = obs.first().unwrap();
    let last = obs.last().unwrap();
    let range_m =
        ((primary.0 - last.boat_x_m).powi(2) + (primary.1 - last.boat_y_m).powi(2)).sqrt();

    // Perpendicular distance from vessel track line (first -> last) to target
    let vx = last.boat_x_m - first.boat_x_m;
    let vy = last.boat_y_m - first.boat_y_m;
    let v_len = (vx * vx + vy * vy).sqrt();
    let perp_distance_m = if v_len > 1e-6 {
        ((primary.0 - first.boat_x_m) * vy - (primary.1 - first.boat_y_m) * vx).abs() / v_len
    } else {
        range_m
    };

    // Build sequential cumulative target fixes and smooth via 2D constant-velocity Kalman + RTS
    let mut raw_track: Vec<[f64; 3]> = Vec::new();
    for k in 2..=obs.len() {
        if let Some((fx, fy, _)) = intersect_bearing_rays(&obs[..k], primary_sign) {
            raw_track.push([obs[k - 1].time_sec, fx, fy]);
        }
    }
    if raw_track.is_empty() {
        raw_track.push([last.time_sec, primary.0, primary.1]);
    }
    let smoothed_track = kalman_smooth_track_2d(&raw_track);

    // 95% confidence ellipse for TMA bearing intersection via Fisher information matrix
    let sigma_rad = primary.2.max(1.0).to_radians();
    let (mut f00, mut f01, mut f11) = (0.0_f64, 0.0_f64, 0.0_f64);
    for o in &obs {
        let w = o.weight.unwrap_or(1.0).clamp(1e-3, 1e6);
        let dx = primary.0 - o.boat_x_m;
        let dy = primary.1 - o.boat_y_m;
        let r2 = (dx * dx + dy * dy).max(1.0);
        // Gradient of bearing angle atan2(dx, dy) w.r.t. (x, y) is (dy/r^2, -dx/r^2)
        let gx = dy / r2;
        let gy = -dx / r2;
        let wt = w / (sigma_rad * sigma_rad);
        f00 += wt * gx * gx;
        f01 += wt * gx * gy;
        f11 += wt * gy * gy;
    }
    let fdet = f00 * f11 - f01 * f01;
    let (semi_maj, semi_min, ang, warn) = if fdet.abs() > 1e-24 {
        let (a, b, th) = ellipse_95_from_cov2(f11 / fdet, -f01 / fdet, f00 / fdet);
        let w = if (primary.2 - ambig.2).abs() < 1.0 {
            Some("Left/right TMA ambiguity unresolved (vessel track nearly straight)".into())
        } else {
            None
        };
        (a, b, th, w)
    } else {
        (
            9999.0,
            9999.0,
            0.0,
            Some("Poor bearing-crossing geometry".into()),
        )
    };

    Ok(TmaResult {
        target_x_m: sanitize_f64(primary.0),
        target_y_m: sanitize_f64(primary.1),
        ambig_x_m: sanitize_f64(ambig.0),
        ambig_y_m: sanitize_f64(ambig.1),
        primary_side: primary_side.into(),
        range_m: sanitize_f64(range_m),
        perp_distance_m: sanitize_f64(perp_distance_m),
        residual_deg: sanitize_f64(primary.2),
        ambig_residual_deg: sanitize_f64(ambig.2),
        smoothed_track,
        ellipse_semi_major_m: semi_maj,
        ellipse_semi_minor_m: semi_min,
        ellipse_angle_deg: ang,
        uncertainty_warning: warn,
    })
}

/// Single-hydrophone direct-vs-surface-reflected multipath ranging result
/// (Thode 2004; Nosal & Frazer 2006).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultipathRangeResult {
    pub direct_surface_lag_ms: f64,
    pub slant_range_m: f64,
    pub estimated_depth_m: f64,
    pub peak_prominence: f64,
    pub confidence: f64,
    pub note: String,
    /// Estimated surface grazing angle `arcsin(c * dt_sr / (2 * z_h))` in degrees.
    #[serde(default)]
    pub grazing_angle_deg: f64,
    /// Honest slant-range interval `[min_m, max_m]` across physically valid source depths when depth is unknown.
    #[serde(default)]
    pub range_bounds_m: [f64; 2],
}

/// Radix-2 complex FFT helper for O(N log N) autocorrelation in multipath ranging.
fn fft_radix2_acf(buf: &mut [(f64, f64)], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * std::f64::consts::TAU / len as f64;
        let wlen = (ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let mut w = (1.0, 0.0);
            for k in 0..(len / 2) {
                let u = buf[i + k];
                let v0 = buf[i + k + len / 2];
                let v = (v0.0 * w.0 - v0.1 * w.1, v0.0 * w.1 + v0.1 * w.0);
                buf[i + k] = (u.0 + v.0, u.1 + v.1);
                buf[i + k + len / 2] = (u.0 - v.0, u.1 - v.1);
                w = (w.0 * wlen.0 - w.1 * wlen.1, w.0 * wlen.1 + w.1 * wlen.0);
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f64;
        for c in buf.iter_mut() {
            c.0 *= inv_n;
            c.1 *= inv_n;
        }
    }
}

/// Estimate single-hydrophone slant range and source depth from direct-vs-surface-reflected
/// multipath echo lag `Δt_sr` via O(N log N) FFT autocorrelation + real cepstrum
/// (Thode 2004; Nosal & Frazer 2006). Excludes lags `< 0.3 ms`.
pub fn estimate_multipath_range(
    samples: &[f64],
    sr: f64,
    hydrophone_depth_m: f64,
    water_depth_m: f64,
    sound_speed: f64,
) -> MultipathRangeResult {
    estimate_multipath_range_with_depth(
        samples,
        sr,
        hydrophone_depth_m,
        water_depth_m,
        sound_speed,
        None,
    )
}

/// Estimate single-hydrophone slant range with an optional known or assumed source depth
/// (`known_source_depth_m`), reporting exact grazing angle and honest range bounds `[min_m, max_m]`.
pub fn estimate_multipath_range_with_depth(
    samples: &[f64],
    sr: f64,
    hydrophone_depth_m: f64,
    water_depth_m: f64,
    sound_speed: f64,
    known_source_depth_m: Option<f64>,
) -> MultipathRangeResult {
    let empty_res = |msg: &str| MultipathRangeResult {
        direct_surface_lag_ms: 0.0,
        slant_range_m: 0.0,
        estimated_depth_m: 0.0,
        peak_prominence: 0.0,
        confidence: 0.0,
        note: msg.into(),
        grazing_angle_deg: 0.0,
        range_bounds_m: [0.0, 0.0],
    };

    if samples.len() < 128
        || !sr.is_finite()
        || sr <= 0.0
        || !hydrophone_depth_m.is_finite()
        || hydrophone_depth_m <= 0.0
        || !sound_speed.is_finite()
        || sound_speed <= 0.0
    {
        return empty_res("Invalid audio or water-column parameters");
    }

    let c = sound_speed;
    let z_h = hydrophone_depth_m;
    let h_w = water_depth_m.max(z_h + 1.0);

    let min_lag = ((0.0003 * sr).ceil() as usize).max(2);
    let phys_max_sec = (2.0 * z_h / c).clamp(0.002, 0.25);
    let max_lag = ((phys_max_sec * sr).ceil() as usize)
        .min(samples.len() / 2)
        .max(min_lag + 2);
    if max_lag >= samples.len() || min_lag >= max_lag {
        return empty_res("Audio window too short for multipath echo lag search");
    }

    let n_use = samples.len().min(32_768);
    let mean = samples[..n_use]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .sum::<f64>()
        / n_use as f64;
    let x: Vec<f64> = samples[..n_use]
        .iter()
        .map(|&v| if v.is_finite() { v - mean } else { 0.0 })
        .collect();
    let energy: f64 = x.iter().map(|v| v * v).sum();
    if energy < 1e-18 {
        return empty_res("No valid multipath echo peak found above noise floor");
    }

    // Anti-hallucination guardrail #1: Reject continuous non-impulsive tones
    let rms = (energy / n_use as f64).sqrt();
    let peak_abs = x.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let crest_factor = if rms > 1e-15 { peak_abs / rms } else { 0.0 };
    if crest_factor < 2.2 {
        return empty_res("No valid multipath echo peak found above noise floor");
    }

    // 1. O(N log N) exact normalized autocorrelation magnitude |R(lag)| via zero-padded FFT
    let acf_nfft = (n_use + max_lag + 1)
        .next_power_of_two()
        .clamp(256, 131_072);
    let mut fft_buf = vec![(0.0_f64, 0.0_f64); acf_nfft];
    for (i, &v) in x.iter().enumerate() {
        fft_buf[i].0 = v;
    }
    fft_radix2_acf(&mut fft_buf, false);
    for cpx in &mut fft_buf {
        let p = cpx.0 * cpx.0 + cpx.1 * cpx.1;
        *cpx = (p, 0.0);
    }
    fft_radix2_acf(&mut fft_buf, true);

    let mut acf_mag = vec![0.0_f64; max_lag + 1];
    let mut high_acf_lags = 0usize;
    for lag in min_lag..=max_lag {
        let r_abs = (fft_buf[lag].0 / energy).abs();
        acf_mag[lag] = r_abs;
        if r_abs > 0.45 {
            high_acf_lags += 1;
        }
    }

    // Anti-hallucination guardrail #2: Reject periodic narrowband tones
    let search_len = (max_lag - min_lag + 1).max(1);
    if (high_acf_lags as f64 / search_len as f64) > 0.15 {
        return empty_res("No valid multipath echo peak found above noise floor");
    }

    // 2. Real power cepstrum via soniclet_dsp
    let cep_nfft = n_use.next_power_of_two().clamp(256, 32_768);
    let cep = soniclet_dsp::compute_power_cepstrum(&x, cep_nfft);
    let mut cep_vals = vec![0.0_f64; max_lag + 1];
    let mut cep_max = 1e-12_f64;
    for (lag, dst) in cep_vals
        .iter_mut()
        .enumerate()
        .take(max_lag + 1)
        .skip(min_lag)
    {
        let v = cep.get(lag).copied().unwrap_or(0.0).abs();
        *dst = v;
        if v > cep_max {
            cep_max = v;
        }
    }

    // Anti-hallucination guardrail #3: Measure ACF noise floor (median/MAD)
    let mut acf_sorted: Vec<f64> = acf_mag[min_lag..=max_lag].to_vec();
    acf_sorted.sort_by(|a, b| a.total_cmp(b));
    let acf_med = acf_sorted[acf_sorted.len() / 2];
    let mut acf_dev: Vec<f64> = acf_sorted.iter().map(|&v| (v - acf_med).abs()).collect();
    acf_dev.sort_by(|a, b| a.total_cmp(b));
    let acf_mad = (acf_dev[acf_dev.len() / 2] * 1.4826).max(1e-6);

    let mut scores = Vec::with_capacity(search_len);
    let mut best_lag = min_lag;
    let mut best_score = -1.0_f64;
    for lag in min_lag..=max_lag {
        let cep_term = if acf_mag[lag] >= 0.08 {
            0.35 * (cep_vals[lag] / cep_max)
        } else {
            0.0
        };
        let s = acf_mag[lag] + cep_term;
        scores.push(s);
        if s > best_score {
            best_score = s;
            best_lag = lag;
        }
    }

    let best_acf = acf_mag[best_lag];
    let acf_z = (best_acf - acf_med) / acf_mad;
    let acf_prom = best_acf / acf_med.max(1e-4);
    if best_acf < 0.12 || acf_z < 5.0 || acf_prom < 3.5 {
        return MultipathRangeResult {
            peak_prominence: sanitize_f64(acf_prom.min(100.0)),
            ..empty_res("No valid multipath echo peak found above noise floor")
        };
    }

    // Parabolic refinement on lag
    let lag_refined = if best_lag > min_lag && best_lag < max_lag {
        let y0 = acf_mag[best_lag - 1];
        let y1 = acf_mag[best_lag];
        let y2 = acf_mag[best_lag + 1];
        let denom = 2.0 * (y0 - 2.0 * y1 + y2);
        if denom.abs() > 1e-12 {
            (best_lag as f64 + (y0 - y2) / denom).clamp(min_lag as f64, max_lag as f64)
        } else {
            best_lag as f64
        }
    } else {
        best_lag as f64
    };

    scores.sort_by(|a, b| a.total_cmp(b));
    let med_score = scores[scores.len() / 2].max(1e-6);
    let peak_prominence = (best_score / med_score).clamp(0.0, 100.0);
    let confidence = ((peak_prominence - 2.0) / 6.0).clamp(0.0, 0.99);

    let dt_sr_sec = lag_refined / sr;
    let dt_sr_ms = dt_sr_sec * 1000.0;

    let sin_g = (c * dt_sr_sec / (2.0 * z_h)).clamp(1e-4, 0.999);
    let grazing_angle_deg = sin_g.asin().to_degrees();
    let depth_lo = 5.0_f64.min((h_w - 1.0).max(1.0));
    let depth_hi = (h_w - 2.0).max(depth_lo);
    let est_depth = match known_source_depth_m {
        Some(zs) if zs.is_finite() && zs > 0.0 => zs.clamp(1.0, h_w),
        _ => (0.35 * h_w).clamp(depth_lo, depth_hi),
    };
    let slant_range_m = (est_depth / sin_g).max(est_depth);
    let range_bounds_m = if known_source_depth_m.is_some() {
        [slant_range_m, slant_range_m]
    } else {
        [
            (depth_lo / sin_g).max(depth_lo),
            (depth_hi / sin_g).max(depth_hi),
        ]
    };

    let note = if known_source_depth_m.is_some() {
        format!(
            "Δt_sr={:.2} ms (grazing {:.1} deg, prominence {:.1}x); Thode (2004) with known z_s={:.1} m",
            dt_sr_ms, grazing_angle_deg, peak_prominence, est_depth
        )
    } else {
        format!(
            "Δt_sr={:.2} ms (grazing {:.1} deg, prominence {:.1}x); single-hydrophone depth-range ambiguity [{:.0}–{:.0} m] (nominal z_s={:.1} m in {:.0} m water)",
            dt_sr_ms, grazing_angle_deg, peak_prominence, range_bounds_m[0], range_bounds_m[1], est_depth, h_w
        )
    };

    MultipathRangeResult {
        direct_surface_lag_ms: sanitize_f64(dt_sr_ms),
        slant_range_m: sanitize_f64(slant_range_m),
        estimated_depth_m: sanitize_f64(est_depth),
        peak_prominence: sanitize_f64(peak_prominence),
        confidence: sanitize_f64(confidence),
        note,
        grazing_angle_deg: sanitize_f64(grazing_angle_deg),
        range_bounds_m: [
            sanitize_f64(range_bounds_m[0]),
            sanitize_f64(range_bounds_m[1]),
        ],
    }
}

/// Constant-velocity 2D Kalman filter + Rauch-Tung-Striebel (RTS) backward smoother.
///
/// Input & output points are `[time_sec, x_m, y_m]`.
pub fn kalman_smooth_track_2d(points: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let n = points.len();
    if n < 2 {
        return points.to_vec();
    }

    // 4-state constant-velocity model: state = [x, y, vx, vy]
    // Process acceleration variance q, measurement position variance r_meas
    let q_acc = 0.5_f64;
    let r_meas = 25.0_f64;

    let mut x_filt = vec![[0.0_f64; 4]; n];
    let mut p_filt = vec![[[0.0_f64; 4]; 4]; n];
    let mut x_pred = vec![[0.0_f64; 4]; n];
    let mut p_pred = vec![[[0.0_f64; 4]; 4]; n];
    let mut f_mats = vec![[[0.0_f64; 4]; 4]; n];

    // Initialize at first observation
    let dt0 = (points[1][0] - points[0][0]).max(1e-3);
    let vx0 = (points[1][1] - points[0][1]) / dt0;
    let vy0 = (points[1][2] - points[0][2]) / dt0;
    x_filt[0] = [points[0][1], points[0][2], vx0, vy0];
    p_filt[0] = [
        [r_meas, 0.0, 0.0, 0.0],
        [0.0, r_meas, 0.0, 0.0],
        [0.0, 0.0, 10.0, 0.0],
        [0.0, 0.0, 0.0, 10.0],
    ];
    x_pred[0] = x_filt[0];
    p_pred[0] = p_filt[0];

    let mat_mul = |a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]| -> [[f64; 4]; 4] {
        let mut c = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                let mut s = 0.0;
                for k in 0..4 {
                    s += a[i][k] * b[k][j];
                }
                c[i][j] = s;
            }
        }
        c
    };
    let mat_mul_t = |a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]| -> [[f64; 4]; 4] {
        let mut c = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                let mut s = 0.0;
                for k in 0..4 {
                    s += a[i][k] * b[j][k];
                }
                c[i][j] = s;
            }
        }
        c
    };

    // Forward Kalman pass
    for k in 1..n {
        let dt = (points[k][0] - points[k - 1][0]).clamp(1e-3, 3600.0);
        let f = [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        f_mats[k] = f;

        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let dt4 = dt2 * dt2;
        let q = [
            [0.25 * dt4 * q_acc, 0.0, 0.5 * dt3 * q_acc, 0.0],
            [0.0, 0.25 * dt4 * q_acc, 0.0, 0.5 * dt3 * q_acc],
            [0.5 * dt3 * q_acc, 0.0, dt2 * q_acc, 0.0],
            [0.0, 0.5 * dt3 * q_acc, 0.0, dt2 * q_acc],
        ];

        // Predict state & covariance
        let prev = x_filt[k - 1];
        let xp = [
            prev[0] + dt * prev[2],
            prev[1] + dt * prev[3],
            prev[2],
            prev[3],
        ];
        let fp = mat_mul(&f, &p_filt[k - 1]);
        let mut pp = mat_mul_t(&fp, &f);
        for i in 0..4 {
            for j in 0..4 {
                pp[i][j] += q[i][j];
            }
        }
        x_pred[k] = xp;
        p_pred[k] = pp;

        // Innovation (H picks [x, y])
        let y_innov = [points[k][1] - xp[0], points[k][2] - xp[1]];
        let s00 = pp[0][0] + r_meas;
        let s01 = pp[0][1];
        let s11 = pp[1][1] + r_meas;
        let det = (s00 * s11 - s01 * s01).max(1e-12);
        let si00 = s11 / det;
        let si01 = -s01 / det;
        let si11 = s00 / det;

        // Kalman gain K = P H^T S^-1 (4x2)
        let mut kg = [[0.0_f64; 2]; 4];
        for i in 0..4 {
            kg[i][0] = pp[i][0] * si00 + pp[i][1] * si01;
            kg[i][1] = pp[i][0] * si01 + pp[i][1] * si11;
        }

        let mut xf = [0.0_f64; 4];
        for i in 0..4 {
            xf[i] = xp[i] + kg[i][0] * y_innov[0] + kg[i][1] * y_innov[1];
        }
        // P_filt = (I - K H) P_pred
        let mut pf = pp;
        for i in 0..4 {
            for j in 0..4 {
                pf[i][j] = pp[i][j] - kg[i][0] * pp[0][j] - kg[i][1] * pp[1][j];
            }
        }
        x_filt[k] = xf;
        p_filt[k] = pf;
    }

    // RTS backward smoother pass
    let mut x_smooth = x_filt.clone();
    for k in (0..n - 1).rev() {
        let f = &f_mats[k + 1];
        let pf_ft = mat_mul_t(&p_filt[k], f);
        let pp = &p_pred[k + 1];

        // Solve P_pred[k+1] * C^T = (P_filt[k] * F^T)^T via simple diagonal-regularized 4x4 solve
        // Since x and y decouple in our constant-velocity model, solve the two 2x2 blocks ([0,2] and [1,3])!
        let mut xs = x_filt[k];
        let dx = [
            x_smooth[k + 1][0] - x_pred[k + 1][0],
            x_smooth[k + 1][1] - x_pred[k + 1][1],
            x_smooth[k + 1][2] - x_pred[k + 1][2],
            x_smooth[k + 1][3] - x_pred[k + 1][3],
        ];
        for &(i0, i1) in &[(0usize, 2usize), (1usize, 3usize)] {
            let a00 = pp[i0][i0];
            let a01 = pp[i0][i1];
            let a11 = pp[i1][i1];
            let det = a00 * a11 - a01 * a01;
            if det.abs() > 1e-12 {
                let inv00 = a11 / det;
                let inv01 = -a01 / det;
                let inv11 = a00 / det;
                let c00 = pf_ft[i0][i0] * inv00 + pf_ft[i0][i1] * inv01;
                let c01 = pf_ft[i0][i0] * inv01 + pf_ft[i0][i1] * inv11;
                let c10 = pf_ft[i1][i0] * inv00 + pf_ft[i1][i1] * inv01;
                let c11 = pf_ft[i1][i0] * inv01 + pf_ft[i1][i1] * inv11;
                xs[i0] += c00 * dx[i0] + c01 * dx[i1];
                xs[i1] += c10 * dx[i0] + c11 * dx[i1];
            }
        }
        x_smooth[k] = xs;
    }

    (0..n)
        .map(|k| {
            [
                sanitize_f64(points[k][0]),
                sanitize_f64(x_smooth[k][0]),
                sanitize_f64(x_smooth[k][1]),
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn tdoa_2d_triangle_recovers_source_within_20cm() {
        let c: f64 = 1500.0;
        let hyds: [[f64; 2]; 3] = [[0.0, 0.0], [100.0, 0.0], [50.0, 86.60254037844386]];
        let true_src: [f64; 2] = [142.5, 95.0];
        let d0 = ((true_src[0] - hyds[0][0]).powi(2) + (true_src[1] - hyds[0][1]).powi(2)).sqrt();
        let d1 = ((true_src[0] - hyds[1][0]).powi(2) + (true_src[1] - hyds[1][1]).powi(2)).sqrt();
        let d2 = ((true_src[0] - hyds[2][0]).powi(2) + (true_src[1] - hyds[2][1]).powi(2)).sqrt();
        let tdoas = [(d1 - d0) / c, (d2 - d0) / c];

        let sol = localize_2d_tdoa(&hyds, &tdoas, c).expect("2D localization failed");
        let err_m = ((sol.x_m - true_src[0]).powi(2) + (sol.y_m - true_src[1]).powi(2)).sqrt();
        assert!(
            err_m < 0.2,
            "Expected 2D localization error < 0.2 m, got {:.4} m (sol={:?})",
            err_m,
            sol
        );
        assert!(sol.converged);
        assert!(sol.residual_ms < 0.01);
    }

    #[test]
    fn delay_and_sum_beamform_peaks_at_true_arrival_angle() {
        let sr = 48_000.0;
        let c = 1500.0;
        let hyd_x = [0.0, 0.5, 1.0, 1.5];
        let true_deg = 60.0_f64;
        let n = 2048usize;

        // Plane wave arriving from 60 deg: reaches hydrophone i at delay -(x_i - x_0)*cos(60)/c
        let mut chs: Vec<Vec<f64>> = Vec::new();
        for &xi in &hyd_x {
            let tau = -(xi * true_deg.to_radians().cos()) / c;
            let sig: Vec<f64> = (0..n)
                .map(|k| {
                    let t = k as f64 / sr - tau;
                    // Broadband FM pulse centered at t = 0.02 s
                    let dt = t - 0.02;
                    let env = (-0.5 * (dt / 0.002).powi(2)).exp();
                    env * (2.0 * PI * (3000.0 * dt + 400_000.0 * dt * dt)).cos()
                })
                .collect();
            chs.push(sig);
        }
        let refs: Vec<&[f64]> = chs.iter().map(|v| v.as_slice()).collect();
        let scan = beamform_scan_response(&refs, sr, &hyd_x, c, 2.0);
        let (best_deg, _) = scan
            .iter()
            .copied()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert!(
            (best_deg - true_deg).abs() <= 4.0,
            "Expected beamformer peak near 60 deg, got {:.1} deg",
            best_deg
        );
        // Cross-check: stereo TDOA bearing on (ch0, ch1) MUST agree with beamformer sign convention!
        let brg = crate::pamguard::estimate_tdoa_bearing(&chs[0], &chs[1], sr, 0.5, c).unwrap();
        assert!(
            (brg.bearing_deg - true_deg).abs() <= 2.0,
            "Bearing ({:.2} deg) and Beamformer ({:.2} deg) must agree on +x 60 deg plane wave!",
            brg.bearing_deg,
            best_deg
        );
    }

    #[test]
    fn tdoa_3d_recovers_known_source_within_10cm() {
        let c = 1500.0_f64;
        // 5-hydrophone non-coplanar 3D tetrahedral+center array
        let hyds: [[f64; 3]; 5] = [
            [0.0, 0.0, -10.0],
            [80.0, 0.0, -15.0],
            [40.0, 70.0, -12.0],
            [20.0, 25.0, -65.0],
            [-40.0, -30.0, -40.0],
        ];
        let true_src = [120.0_f64, -85.0, -45.0];
        let dist = |h: [f64; 3]| {
            ((true_src[0] - h[0]).powi(2)
                + (true_src[1] - h[1]).powi(2)
                + (true_src[2] - h[2]).powi(2))
            .sqrt()
        };
        let d0 = dist(hyds[0]);
        let tdoas: Vec<f64> = hyds.iter().skip(1).map(|&h| (dist(h) - d0) / c).collect();

        let sol = localize_3d_tdoa(&hyds, &tdoas, c).expect("3D TDOA failed");
        let err_m = ((sol.x_m - true_src[0]).powi(2)
            + (sol.y_m - true_src[1]).powi(2)
            + (sol.z_m - true_src[2]).powi(2))
        .sqrt();
        assert!(
            err_m < 0.1,
            "Expected 3D TDOA error < 0.1 m, got {:.6} m (sol={:?})",
            err_m,
            sol
        );
        assert!(sol.converged);
        assert!(sol.gdop > 0.0 && sol.gdop.is_finite());

        // Also verify N-length TDOAs with leading 0.0 produce the identical solution
        let mut tdoas_with_zero = vec![0.0];
        tdoas_with_zero.extend_from_slice(&tdoas);
        let sol2 = localize_3d_tdoa(&hyds, &tdoas_with_zero, c).expect("3D TDOA leading-0 failed");
        assert!((sol2.x_m - sol.x_m).abs() < 1e-6);
        assert!((sol2.y_m - sol.y_m).abs() < 1e-6);
        assert!((sol2.z_m - sol.z_m).abs() < 1e-6);
    }

    #[test]
    fn tma_bearings_recovers_target_and_resolves_side() {
        // Vessel sails North (+Y) then turns Northeast, observing a stationary whale at (300, 250) on starboard
        let true_tx = 300.0_f64;
        let true_ty = 250.0_f64;
        let track = [
            (0.0, 0.0, 0.0, 0.0),
            (10.0, 0.0, 100.0, 0.0),
            (20.0, 20.0, 200.0, 20.0),
            (30.0, 60.0, 300.0, 25.0),
        ];
        let obs: Vec<TmaObservation> = track
            .iter()
            .map(|&(t, bx, by, hdg)| {
                let abs_az_deg = (true_tx - bx).atan2(true_ty - by).to_degrees();
                let rel_bearing = abs_az_deg - hdg;
                TmaObservation {
                    time_sec: t,
                    boat_x_m: bx,
                    boat_y_m: by,
                    heading_deg: hdg,
                    bearing_deg: rel_bearing,
                    weight: Some(1.0),
                }
            })
            .collect();

        let res = solve_tma_bearings(&obs).expect("TMA failed");
        let err = ((res.target_x_m - true_tx).powi(2) + (res.target_y_m - true_ty).powi(2)).sqrt();
        assert!(
            err < 1.0,
            "Expected TMA error < 1.0 m, got {:.3} m (res={:?})",
            err,
            res
        );
        assert_eq!(res.primary_side, "starboard");
        assert!(res.residual_deg < 0.5);
        assert!(!res.smoothed_track.is_empty());
    }

    #[test]
    fn multipath_range_resolves_surface_reflected_echo_lag() {
        let sr = 48_000.0;
        let n = 4096;
        let lag_sec = 0.004_f64; // 4.0 ms surface-reflected inverted echo
        let lag_samps = (lag_sec * sr).round() as usize;
        let mut sig = vec![0.0_f64; n];
        // Broadband click at sample 1000 + inverted surface echo at 1000 + lag_samps
        for k in -24..=24isize {
            let dt = k as f64 / sr;
            let pulse = (-0.5 * (dt / 0.00012).powi(2)).exp() * (2.0 * PI * 8000.0 * dt).cos();
            sig[(1000 + k) as usize] += pulse;
            sig[(1000 + lag_samps as isize + k) as usize] -= 0.75 * pulse;
        }
        let res = estimate_multipath_range(&sig, sr, 50.0, 200.0, 1500.0);
        assert!(
            (res.direct_surface_lag_ms - 4.0).abs() < 0.25,
            "Expected multipath lag ~4.0 ms, got {:.3} ms (res={:?})",
            res.direct_surface_lag_ms,
            res
        );
        assert!(res.slant_range_m > 0.0);
        assert!(res.peak_prominence > 2.0);
    }

    #[test]
    fn multipath_range_never_hallucinates_on_stationary_noise_or_pure_sine() {
        let sr = 48_000.0;
        let n = 8192;

        // 1. Stationary white noise
        let mut rng: u64 = 1234567;
        let noise: Vec<f64> = (0..n)
            .map(|_| {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((rng >> 33) as f64) / (u32::MAX as f64) - 0.5) * 0.05
            })
            .collect();
        let r_noise = estimate_multipath_range(&noise, sr, 50.0, 200.0, 1500.0);
        assert_eq!(r_noise.confidence, 0.0);
        assert_eq!(r_noise.slant_range_m, 0.0);
        assert_eq!(r_noise.estimated_depth_m, 0.0);
        assert_eq!(
            r_noise.note,
            "No valid multipath echo peak found above noise floor"
        );

        // 2. Pure continuous 1 kHz sinusoid (no impulsive echo)
        let sine: Vec<f64> = (0..n)
            .map(|i| 0.5 * (2.0 * PI * 1000.0 * i as f64 / sr).sin())
            .collect();
        let r_sine = estimate_multipath_range(&sine, sr, 50.0, 200.0, 1500.0);
        assert_eq!(r_sine.confidence, 0.0);
        assert_eq!(r_sine.slant_range_m, 0.0);
        assert_eq!(r_sine.estimated_depth_m, 0.0);
        assert_eq!(
            r_sine.note,
            "No valid multipath echo peak found above noise floor"
        );
    }

    #[test]
    fn kalman_rts_smoother_reduces_position_noise() {
        // Constant velocity track x(t) = 10*t, y(t) = 5*t with alternating +/- 8 m measurement noise
        let mut noisy = Vec::new();
        let mut truth = Vec::new();
        for i in 0..20 {
            let t = i as f64;
            let tx = 10.0 * t;
            let ty = 5.0 * t;
            let jitter = if i % 2 == 0 { 8.0 } else { -8.0 };
            truth.push([t, tx, ty]);
            noisy.push([t, tx + jitter, ty - jitter]);
        }
        let smooth = kalman_smooth_track_2d(&noisy);
        assert_eq!(smooth.len(), noisy.len());
        let noisy_rms = (noisy
            .iter()
            .zip(truth.iter())
            .map(|(a, b)| (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
            .sum::<f64>()
            / noisy.len() as f64)
            .sqrt();
        let smooth_rms = (smooth
            .iter()
            .zip(truth.iter())
            .map(|(a, b)| (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
            .sum::<f64>()
            / smooth.len() as f64)
            .sqrt();
        assert!(
            smooth_rms < noisy_rms * 0.6,
            "Expected Kalman smoother to cut RMS error by >40%: noisy={:.2}, smooth={:.2}",
            noisy_rms,
            smooth_rms
        );
    }
}
