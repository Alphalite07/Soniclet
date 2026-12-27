//! Harmonic-Percussive Source Separation (HPSS — Fitzgerald 2010).
//!
//! Computes an STFT, applies horizontal (time) median filtering to isolate sustained
//! harmonic components and vertical (frequency) median filtering to isolate broadband
//! percussive transients, forms Wiener-style soft masks `M_H = H^2 / (H^2 + P^2 + eps)`
//! and `M_P = P^2 / (H^2 + P^2 + eps)`, and reconstructs via overlap-add ISTFT.

use realfft::num_complex::Complex;
use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// HPSS separation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum HpssMode {
    #[default]
    Off,
    Harmonic,
    Percussive,
}

impl HpssMode {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "harmonic" | "h" | "tonal" => Self::Harmonic,
            "percussive" | "p" | "transient" | "clicks" => Self::Percussive,
            _ => Self::Off,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Harmonic => "harmonic",
            Self::Percussive => "percussive",
        }
    }
}

#[inline]
fn median_in_place(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        buf[mid]
    } else {
        let hi = buf[mid];
        let lo = buf[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

/// Separate harmonic (tonal) or percussive (impulsive) components using Fitzgerald (2010)
/// median-filtering HPSS with Wiener soft masking and overlap-add ISTFT reconstruction.
pub fn separate_hpss(samples: &[f64], nfft: usize, hop: usize, mode: HpssMode) -> Vec<f64> {
    if mode == HpssMode::Off || samples.is_empty() {
        return samples.to_vec();
    }
    let n_samples = samples.len();
    if n_samples < 64 {
        return samples.to_vec();
    }

    // Ensure power-of-two FFT size fitting within the signal
    let mut fft_len = nfft.clamp(64, 16_384).next_power_of_two();
    while fft_len > n_samples && fft_len > 64 {
        fft_len /= 2;
    }
    if fft_len > n_samples {
        return samples.to_vec();
    }

    let hop_len = if hop == 0 {
        (fft_len / 4).max(1)
    } else {
        hop.clamp(1, (fft_len / 2).max(1))
    };

    // Periodic Hann window (COLA for 50% and 75% overlap)
    let win: Vec<f64> = (0..fft_len)
        .map(|i| 0.5 * (1.0 - (TAU * i as f64 / fft_len as f64).cos()))
        .collect();

    // Pad with fft_len/2 reflection/zeros on both ends so edge frames reconstruct cleanly
    let pad = fft_len / 2;
    let padded_len = n_samples + 2 * pad;
    let mut padded = vec![0.0_f64; padded_len];
    for (i, &s) in samples.iter().enumerate() {
        padded[pad + i] = if s.is_finite() { s } else { 0.0 };
    }

    let n_frames = if padded_len >= fft_len {
        (padded_len - fft_len) / hop_len + 1
    } else {
        1
    };
    let n_bins = fft_len / 2 + 1;

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(fft_len);
    let c2r = planner.plan_fft_inverse(fft_len);
    let mut scratch_fwd = r2c.make_scratch_vec();
    let mut scratch_inv = c2r.make_scratch_vec();

    // Forward STFT
    let mut stft: Vec<Vec<Complex<f64>>> = Vec::with_capacity(n_frames);
    let mut mag: Vec<Vec<f64>> = Vec::with_capacity(n_frames);
    let mut frame_buf = vec![0.0_f64; fft_len];

    for f_idx in 0..n_frames {
        let start = f_idx * hop_len;
        for i in 0..fft_len {
            let v = padded.get(start + i).copied().unwrap_or(0.0);
            frame_buf[i] = v * win[i];
        }
        let mut spec = r2c.make_output_vec();
        if r2c
            .process_with_scratch(&mut frame_buf, &mut spec, &mut scratch_fwd)
            .is_err()
        {
            return samples.to_vec();
        }
        let m: Vec<f64> = spec.iter().map(|c| c.norm()).collect();
        mag.push(m);
        stft.push(spec);
    }

    // Median filter kernel half-widths (odd sizes, Fitzgerald 2010 standard 17)
    let lh_half = (17usize.min(n_frames) / 2).max(1).min(n_frames.saturating_sub(1));
    let lp_half = (17usize.min(n_bins) / 2).max(1).min(n_bins.saturating_sub(1));

    let mut h_med = vec![vec![0.0_f64; n_bins]; n_frames];
    let mut p_med = vec![vec![0.0_f64; n_bins]; n_frames];

    // Horizontal (time) median filter -> Harmonic estimate H
    let mut tmp = Vec::with_capacity(2 * lh_half + 1);
    for b in 0..n_bins {
        for (t, h_row) in h_med.iter_mut().enumerate().take(n_frames) {
            tmp.clear();
            let t0 = t.saturating_sub(lh_half);
            let t1 = (t + lh_half).min(n_frames - 1);
            for frame_mag in &mag[t0..=t1] {
                tmp.push(frame_mag[b]);
            }
            h_row[b] = median_in_place(&mut tmp);
        }
    }

    // Vertical (frequency) median filter -> Percussive estimate P
    let mut tmp_f = Vec::with_capacity(2 * lp_half + 1);
    for (t, p_row) in p_med.iter_mut().enumerate().take(n_frames) {
        let row = &mag[t];
        for (b, dst) in p_row.iter_mut().enumerate().take(n_bins) {
            tmp_f.clear();
            let b0 = b.saturating_sub(lp_half);
            let b1 = (b + lp_half).min(n_bins - 1);
            tmp_f.extend_from_slice(&row[b0..=b1]);
            *dst = median_in_place(&mut tmp_f);
        }
    }

    // Apply Wiener soft masks & ISTFT overlap-add
    let eps = 1e-12_f64;
    let inv_scale = 1.0 / fft_len as f64;
    let mut out_padded = vec![0.0_f64; padded_len];
    let mut win_sum = vec![0.0_f64; padded_len];
    let mut masked_spec = c2r.make_input_vec();
    let mut time_out = c2r.make_output_vec();

    for t in 0..n_frames {
        for b in 0..n_bins {
            let h2 = h_med[t][b] * h_med[t][b];
            let p2 = p_med[t][b] * p_med[t][b];
            let denom = h2 + p2 + eps;
            let mask = match mode {
                HpssMode::Harmonic => h2 / denom,
                HpssMode::Percussive => p2 / denom,
                HpssMode::Off => 1.0,
            };
            masked_spec[b] = stft[t][b] * mask;
        }
        // Real FFT inverse requires DC and Nyquist imaginary parts to be zero
        masked_spec[0].im = 0.0;
        if let Some(last) = masked_spec.last_mut() {
            last.im = 0.0;
        }
        if c2r
            .process_with_scratch(&mut masked_spec, &mut time_out, &mut scratch_inv)
            .is_err()
        {
            return samples.to_vec();
        }

        let start = t * hop_len;
        for i in 0..fft_len {
            let idx = start + i;
            if idx < padded_len {
                out_padded[idx] += time_out[i] * inv_scale * win[i];
                win_sum[idx] += win[i] * win[i];
            }
        }
    }

    let mut out = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let idx = pad + i;
        let denom = win_sum[idx];
        let v = if denom > 1e-8 {
            out_padded[idx] / denom
        } else {
            out_padded[idx]
        };
        out.push(if v.is_finite() { v } else { 0.0 });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snr_db(target: &[f64], estimate: &[f64]) -> f64 {
        let sig_pow: f64 = target.iter().map(|v| v * v).sum();
        let err_pow: f64 = target
            .iter()
            .zip(estimate.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        10.0 * (sig_pow / err_pow.max(1e-18)).log10()
    }

    #[test]
    fn hpss_separates_tone_and_impulse_clicks_by_at_least_8db() {
        let sr = 16_000.0;
        let n = 16_000usize; // 1.0 s
        let mut tone = vec![0.0_f64; n];
        let mut clicks = vec![0.0_f64; n];
        let mut mix = vec![0.0_f64; n];

        for (i, dst) in tone.iter_mut().enumerate().take(n) {
            let t = i as f64 / sr;
            *dst = 0.4 * (TAU * 1000.0 * t).sin() + 0.2 * (TAU * 2000.0 * t).sin();
        }
        // Add crisp broadband impulse clicks every 80 ms
        let step = (0.08 * sr) as usize;
        for idx in (step / 2..n).step_by(step) {
            clicks[idx] = 2.5;
            if idx + 1 < n {
                clicks[idx + 1] = -1.2;
            }
        }
        for i in 0..n {
            mix[i] = tone[i] + clicks[i];
        }

        let harm = separate_hpss(&mix, 512, 128, HpssMode::Harmonic);
        let perc = separate_hpss(&mix, 512, 128, HpssMode::Percussive);

        // Evaluate on interior [1024..n-1024] away from edges
        let sl = 1024..(n - 1024);
        let input_harm_snr = snr_db(&tone[sl.clone()], &mix[sl.clone()]);
        let out_harm_snr = snr_db(&tone[sl.clone()], &harm[sl.clone()]);
        let harm_gain = out_harm_snr - input_harm_snr;

        let input_perc_snr = snr_db(&clicks[sl.clone()], &mix[sl.clone()]);
        let out_perc_snr = snr_db(&clicks[sl.clone()], &perc[sl.clone()]);
        let perc_gain = out_perc_snr - input_perc_snr;

        assert!(
            harm_gain >= 8.0,
            "Expected Harmonic SNR gain >= 8 dB, got {:.2} dB (in={:.2}, out={:.2})",
            harm_gain,
            input_harm_snr,
            out_harm_snr
        );
        assert!(
            perc_gain >= 8.0,
            "Expected Percussive SNR gain >= 8 dB, got {:.2} dB (in={:.2}, out={:.2})",
            perc_gain,
            input_perc_snr,
            out_perc_snr
        );
    }

    #[test]
    fn hpss_off_mode_is_identity() {
        let sig = vec![0.1, -0.2, 0.3, -0.4];
        assert_eq!(separate_hpss(&sig, 512, 128, HpssMode::Off), sig);
    }
}
