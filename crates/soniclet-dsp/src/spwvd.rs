//! Analytic-Signal Smoothed Pseudo-Wigner-Ville Distribution (SPWVD).
//!
//! Provides alias-free high-resolution time-frequency portraits for single-click and short-call
//! verification (PAMGuard Wigner Plot parity) with separable time (`g`) and frequency/lag (`h`)
//! smoothing windows that suppress bilinear Wigner cross-terms by >12 dB.

use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

/// Configuration for Analytic-Signal SPWVD computation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SpwvdConfig {
    /// Number of frequency bins spanning `[0, fs/2)` (power of two, default `128`).
    pub n_freq: usize,
    /// Time smoothing kernel length `g` in samples (odd integer, default `7`; `1` disables time smoothing).
    pub time_smooth_bins: usize,
    /// Frequency/lag smoothing kernel half-width `h` in samples (default `15`; `1` disables lag smoothing).
    pub freq_smooth_bins: usize,
}

impl Default for SpwvdConfig {
    fn default() -> Self {
        Self {
            n_freq: 128,
            time_smooth_bins: 7,
            freq_smooth_bins: 15,
        }
    }
}

/// Output of Analytic-Signal SPWVD time-frequency transform.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpwvdResult {
    pub cols: usize,
    pub rows: usize,
    pub times_ms: Vec<f64>,
    pub freqs_khz: Vec<f64>,
    /// Row-major (`col * rows + row`) power in dB (clamped to `[peak_db - 60, peak_db]`).
    pub power_db: Vec<f32>,
    pub peak_time_ms: f64,
    pub peak_freq_khz: f64,
}

/// Radix-2 complex FFT (`inverse = false` forward, `true` inverse scaled by `1/N`).
fn fft_radix2(buf: &mut [(f64, f64)], inverse: bool) {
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
        let ang = sign * TAU / len as f64;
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
        let inv = 1.0 / n as f64;
        for c in buf.iter_mut() {
            c.0 *= inv;
            c.1 *= inv;
        }
    }
}

/// Compute exact Hilbert analytic signal `z[n] = x[n] + j * H{x[n]}` (zero negative frequencies).
fn analytic_signal(x: &[f64]) -> Vec<(f64, f64)> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let nfft = n.next_power_of_two().max(16);
    let mean = x.iter().copied().filter(|v| v.is_finite()).sum::<f64>() / n as f64;
    let mut buf = vec![(0.0_f64, 0.0_f64); nfft];
    for (i, &v) in x.iter().enumerate() {
        buf[i].0 = if v.is_finite() { v - mean } else { 0.0 };
    }
    fft_radix2(&mut buf, false);
    // Double strictly positive frequencies, keep DC & Nyquist unchanged, zero negative frequencies
    for c in buf.iter_mut().take(nfft / 2).skip(1) {
        c.0 *= 2.0;
        c.1 *= 2.0;
    }
    for c in buf.iter_mut().skip(nfft / 2 + 1) {
        *c = (0.0, 0.0);
    }
    fft_radix2(&mut buf, true);
    buf.truncate(n);
    buf
}

/// Compute the Analytic-Signal Smoothed Pseudo-Wigner-Ville Distribution (SPWVD).
///
/// Using the Hilbert analytic signal `z[n]` makes the discrete Wigner kernel
/// `R(n, tau) = z[n + tau] * conj(z[n - tau])` completely alias-free across `[0, fs/2)`,
/// mapping DFT bin `k` directly to `f_k = k * (fs / 2) / n_freq`.
pub fn compute_spwvd(samples: &[f64], sr: f64, cfg: &SpwvdConfig) -> SpwvdResult {
    let n = samples.len();
    if n < 8 || !sr.is_finite() || sr <= 0.0 {
        return SpwvdResult {
            cols: 0,
            rows: 0,
            times_ms: Vec::new(),
            freqs_khz: Vec::new(),
            power_db: Vec::new(),
            peak_time_ms: 0.0,
            peak_freq_khz: 0.0,
        };
    }

    let n_freq = cfg.n_freq.clamp(32, 512).next_power_of_two();
    let z = analytic_signal(samples);

    // Select <= 96 evenly-spaced time centers for crisp interactive rendering
    let max_cols = 96usize;
    let cols = n.min(max_cols);
    let mut centers = Vec::with_capacity(cols);
    if cols == 1 {
        centers.push(n / 2);
    } else {
        for c in 0..cols {
            let idx = ((c as f64) * (n - 1) as f64 / (cols - 1) as f64).round() as usize;
            centers.push(idx.min(n - 1));
        }
    }

    // Time smoothing window g[m] (normalized Hann over [-tg..=tg])
    let tg = (cfg.time_smooth_bins.max(1) / 2).min(n / 4);
    let mut g_win = Vec::with_capacity(2 * tg + 1);
    if tg == 0 {
        g_win.push(1.0);
    } else {
        let mut g_sum = 0.0_f64;
        for m in -(tg as isize)..=(tg as isize) {
            let w = 0.5 * (1.0 + (PI * m as f64 / (tg as f64 + 1.0)).cos());
            g_win.push(w);
            g_sum += w;
        }
        for w in &mut g_win {
            *w /= g_sum.max(1e-12);
        }
    }

    // Lag (frequency) smoothing window h[tau] (symmetric Hann over [-tau_max..=tau_max])
    let tau_max = if cfg.freq_smooth_bins <= 1 {
        (n_freq / 2 - 1).min(n / 2)
    } else {
        (cfg.freq_smooth_bins / 2).clamp(1, (n_freq / 2 - 1).min(n / 2).max(1))
    };
    let use_lag_window = cfg.freq_smooth_bins > 1;
    let mut h_win = vec![1.0_f64; tau_max + 1];
    if use_lag_window {
        for (tau, slot) in h_win.iter_mut().enumerate() {
            let u = tau as f64 / (tau_max as f64 + 1.0);
            *slot = 0.5 * (1.0 + (PI * u).cos());
        }
    }

    let times_ms: Vec<f64> = centers
        .iter()
        .map(|&idx| (idx as f64 / sr) * 1000.0)
        .collect();
    let freqs_khz: Vec<f64> = (0..n_freq)
        .map(|k| (k as f64 * (sr * 0.5) / n_freq as f64) / 1000.0)
        .collect();

    let mut raw_power = vec![0.0_f64; cols * n_freq];
    let mut max_pow = 1e-30_f64;
    let mut peak_col = 0usize;
    let mut peak_row = 0usize;
    let mut fft_buf = vec![(0.0_f64, 0.0_f64); n_freq];

    for (c_idx, &n0) in centers.iter().enumerate() {
        fft_buf.fill((0.0, 0.0));
        // tau = 0 term (purely real)
        let mut r0 = 0.0_f64;
        for (gi, &gw) in g_win.iter().enumerate() {
            let m = gi as isize - tg as isize;
            let idx = n0 as isize + m;
            if idx >= 0 && (idx as usize) < n {
                let zv = z[idx as usize];
                r0 += gw * (zv.0 * zv.0 + zv.1 * zv.1);
            }
        }
        fft_buf[0] = (r0 * h_win[0], 0.0);

        // Symmetric lags +tau and -tau (Hermitian symmetry guarantees real DFT)
        for tau in 1..=tau_max {
            let mut acc_re = 0.0_f64;
            let mut acc_im = 0.0_f64;
            for (gi, &gw) in g_win.iter().enumerate() {
                let m = gi as isize - tg as isize;
                let ip = n0 as isize + m + tau as isize;
                let im = n0 as isize + m - tau as isize;
                if ip >= 0 && (ip as usize) < n && im >= 0 && (im as usize) < n {
                    let zp = z[ip as usize];
                    let zm = z[im as usize];
                    // z[n+m+tau] * conj(z[n+m-tau])
                    let re = zp.0 * zm.0 + zp.1 * zm.1;
                    let im_v = zp.1 * zm.0 - zp.0 * zm.1;
                    acc_re += gw * re;
                    acc_im += gw * im_v;
                }
            }
            let hw = h_win[tau];
            fft_buf[tau] = (acc_re * hw, acc_im * hw);
            fft_buf[n_freq - tau] = (acc_re * hw, -acc_im * hw);
        }

        fft_radix2(&mut fft_buf, false);
        let base = c_idx * n_freq;
        for (k, &(re, _)) in fft_buf.iter().enumerate() {
            let p = re.max(0.0);
            raw_power[base + k] = p;
            if p > max_pow {
                max_pow = p;
                peak_col = c_idx;
                peak_row = k;
            }
        }
    }

    let peak_db = 10.0 * max_pow.log10();
    let floor_db = peak_db - 60.0;
    let power_db: Vec<f32> = raw_power
        .into_iter()
        .map(|p| {
            let db = if p > 1e-30 {
                10.0 * p.log10()
            } else {
                floor_db
            };
            db.clamp(floor_db, peak_db) as f32
        })
        .collect();

    SpwvdResult {
        cols,
        rows: n_freq,
        times_ms: times_ms.clone(),
        freqs_khz: freqs_khz.clone(),
        power_db,
        peak_time_ms: times_ms.get(peak_col).copied().unwrap_or(0.0),
        peak_freq_khz: freqs_khz.get(peak_row).copied().unwrap_or(0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spwvd_tracks_beaked_whale_fm_upsweep_ridge() {
        let sr = 192_000.0_f64;
        let dur = 0.0005_f64; // 500 us beaked whale click sweeping 25 -> 55 kHz
        let n = (sr * dur).round() as usize;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                let u = t / dur;
                let phase = TAU * (25_000.0 * t + 0.5 * (30_000.0 / dur) * t * t);
                let env = (PI * u).sin().powf(0.5);
                env * phase.cos()
            })
            .collect();

        let res = compute_spwvd(&sig, sr, &SpwvdConfig::default());
        assert!(res.cols >= 32);
        assert_eq!(res.rows, 128);

        let peak_f_at_col = |c: usize| -> f64 {
            let base = c * res.rows;
            let (best_k, _) = res.power_db[base..base + res.rows]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            res.freqs_khz[best_k]
        };

        let f_early = peak_f_at_col(res.cols / 4);
        let f_late = peak_f_at_col((res.cols * 3) / 4);
        assert!(
            (f_early - 32.5).abs() < 4.5,
            "Early chirp freq expected ~32.5 kHz, got {f_early:.2} kHz"
        );
        assert!(
            (f_late - 47.5).abs() < 4.5,
            "Late chirp freq expected ~47.5 kHz, got {f_late:.2} kHz"
        );
        assert!(f_late > f_early + 10.0);
    }

    #[test]
    fn spwvd_suppresses_two_tone_cross_term_by_over_12_db() {
        let sr = 192_000.0;
        let n = 256usize;
        // Two simultaneous tones at 20 kHz and 60 kHz -> unsmoothed WVD spawns a huge cross-term at 40 kHz!
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                (TAU * 20_000.0 * t).cos() + (TAU * 60_000.0 * t).cos()
            })
            .collect();

        let unsmoothed = compute_spwvd(
            &sig,
            sr,
            &SpwvdConfig {
                n_freq: 128,
                time_smooth_bins: 1,
                freq_smooth_bins: 1,
            },
        );
        let smoothed = compute_spwvd(
            &sig,
            sr,
            &SpwvdConfig {
                n_freq: 128,
                time_smooth_bins: 25,
                freq_smooth_bins: 31,
            },
        );

        let mid_col = smoothed.cols / 2;
        let k_auto = smoothed.freqs_khz.partition_point(|&f| f < 20.0);
        let k_cross = smoothed.freqs_khz.partition_point(|&f| f < 40.0);

        let unsm_ratio = unsmoothed.power_db[mid_col * 128 + k_auto]
            - unsmoothed.power_db[mid_col * 128 + k_cross];
        let sm_ratio =
            smoothed.power_db[mid_col * 128 + k_auto] - smoothed.power_db[mid_col * 128 + k_cross];
        assert!(
            sm_ratio - unsm_ratio > 12.0,
            "Expected >12 dB cross-term suppression vs unsmoothed WVD: unsmoothed={unsm_ratio:.1} dB, smoothed={sm_ratio:.1} dB"
        );
    }
}
