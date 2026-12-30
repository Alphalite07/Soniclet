use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Window functions supported across Triton, Raven Pro, PAMGuard, and Bioacoustics-Suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindowKind {
    /// Exact MATLAB `hanning(N)` used in Scripps Triton `mkspecgram.m` & `plot_spectra.m`
    /// (omits endpoint zeros: denominator `N + 1`).
    TritonHanning,
    /// Symmetric Hann (`hann(N)` in MATLAB/SciPy: denominator `N - 1`).
    HannSymmetric,
    /// Periodic Hann (denominator `N`).
    HannPeriodic,
    /// Hamming window.
    Hamming,
    /// 4-term Blackman-Harris window (ultra-low -92 dB sidelobes).
    BlackmanHarris,
    /// Rectangular (unweighted).
    Rectangular,
}

/// Generate an exact double-precision (`f64`) window of length `n` and its power sum `U = sum(w^2)`.
pub fn generate_window(kind: WindowKind, n: usize) -> (Vec<f64>, f64) {
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    if n == 1 {
        return (vec![1.0], 1.0);
    }

    let nf = n as f64;
    let w: Vec<f64> = match kind {
        WindowKind::TritonHanning => (0..n)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * (i + 1) as f64 / (nf + 1.0)).cos()))
            .collect(),
        WindowKind::HannSymmetric => (0..n)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / (nf - 1.0)).cos()))
            .collect(),
        WindowKind::HannPeriodic => (0..n)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / nf).cos()))
            .collect(),
        WindowKind::Hamming => (0..n)
            .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / (nf - 1.0)).cos())
            .collect(),
        WindowKind::BlackmanHarris => (0..n)
            .map(|i| {
                let x = 2.0 * PI * i as f64 / (nf - 1.0);
                0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos() - 0.01168 * (3.0 * x).cos()
            })
            .collect(),
        WindowKind::Rectangular => vec![1.0; n],
    };

    let energy: f64 = w.iter().map(|&v| v * v).sum();
    (w, energy)
}

/// Exact spectral scaling metrics of a window function (ISO 18405 / Harris 1978).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindowMetrics {
    /// Coherent amplitude gain `S1 / N = (1/N) * sum(w[n])`.
    pub coherent_gain: f64,
    /// Incoherent power gain `S2 / N = (1/N) * sum(w[n]^2)`.
    pub power_gain: f64,
    /// Equivalent Noise Bandwidth in FFT bins: `ENBW = N * sum(w^2) / (sum(w))^2`.
    pub enbw_bins: f64,
}

/// Compute exact Coherent Gain, Power Gain, and Equivalent Noise Bandwidth (ENBW in bins) for a window.
pub fn window_metrics(kind: WindowKind, n: usize) -> WindowMetrics {
    if n == 0 {
        return WindowMetrics {
            coherent_gain: 0.0,
            power_gain: 0.0,
            enbw_bins: 0.0,
        };
    }
    let (w, s2) = generate_window(kind, n);
    let s1: f64 = w.iter().sum();
    let nf = n as f64;
    let enbw_bins = if s1.abs() > 1e-30 {
        (nf * s2) / (s1 * s1)
    } else {
        0.0
    };
    WindowMetrics {
        coherent_gain: s1 / nf,
        power_gain: s2 / nf,
        enbw_bins,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_enbw_matches_harris_1978() {
        let rect = window_metrics(WindowKind::Rectangular, 1024);
        assert!((rect.enbw_bins - 1.0).abs() < 1e-12);
        assert!((rect.coherent_gain - 1.0).abs() < 1e-12);

        let hann = window_metrics(WindowKind::HannPeriodic, 1024);
        assert!((hann.enbw_bins - 1.5).abs() < 1e-6);
        assert!((hann.coherent_gain - 0.5).abs() < 1e-6);

        let bh = window_metrics(WindowKind::BlackmanHarris, 1024);
        assert!((bh.enbw_bins - 2.0044).abs() < 0.01);
    }
}
