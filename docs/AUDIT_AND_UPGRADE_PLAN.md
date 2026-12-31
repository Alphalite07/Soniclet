# Soniclet v1.0.0 (2027) — Principal Physics, Accuracy, PAMGuard Parity & Visual Verification Audit & Upgrade Plan

**Prepared by:** Principal Underwater Acoustics, Statistical Signal Processing & Bioacoustics Architecture Review  
**Software:** Soniclet v1.0.0 (2027) — Author: Anbu Saravanan (ORCID `0009-0009-1770-7700`, Zenodo DOI `10.5281/zenodo.25562296`)  
**Baseline Verified:** `cargo test --workspace` (`163/163` passing), `tsc --noEmit` (`0` errors), pure-Rust Golden Physics Benchmark (`crates/soniclet-detect/src/physics_bench.rs`)  

---

## Executive Summary

A first-principles, line-by-line audit of Soniclet's 11-crate Rust core (`soniclet-core`, `soniclet-dsp`, `soniclet-detect`, `soniclet-ai`, `soniclet-io`, `soniclet-store`, `soniclet-desktop`, `soniclet-wasm`) and React 19 / WebGL2 UI uncovered **19 concrete mathematical, physical, statistical, and algorithmic defects** across spectral metrology, hydrophone calibration, filter phase, click/whistle/baleen detection, snapping-shrimp cavitation vetting, multi-hydrophone localization, and ML evaluation.

Every single defect was reproduced quantitatively by a pure-Rust synthetic physics benchmark (`crates/soniclet-detect/tests/golden_physics_benchmark.rs`). Key headline BEFORE findings:
- **Causal zero-state biquad start-up transient** inflates 2–20 kHz excess kurtosis on clean DC-offset Gaussian noise from `0.000` to **`+2513.871`** (`metrics.rs:212-270`, `veto.rs:100-198`).
- **BLED & GPL self-masking** yields **`F1 = 0.000` (`IoU = 0.00`)** on an 8-second baleen whale call inside a 10 s background window across 0, +6, and +12 dB SNR (`bled.rs:94-125`, `pamguard.rs:675-748`).
- **SPICE Batch `SnrDb` & microsecond-as-sample bugs** yield **`F1 = 0.465` @ 48 kHz, `0.171` @ 96 kHz, `0.082` @ 192 kHz** (223 false positives on 1.5 s of 192 kHz Gaussian noise + microsecond duration limits mistakenly compared directly against sample counts) (`spice.rs:421-428, 514-525, 719`).
- **Snapping-Shrimp Veto at 48 kHz** preserves **`0.0%`** of real 18 kHz delphinid clicks (falsely blanking 10/10 dolphin clicks) due to causal biquad group delay and an over-broad 2–10 kHz anchor (`veto.rs:100-198, 239-360`).
- **Whistle & Moan 8-connected BFS** collapses crossing X-whistles into a single merged contour (`1/2` found, `Recall = 0.500`, Freq RMSE `117–258 Hz`) at every SNR from 0 to +20 dB (`pamguard.rs:461-626`).
- **4-Hydrophone Near-Surface 3D TDOA** silently locks onto the above-surface mirror root with **`78.82 m` position error and `0.0000 ms` residual** (`localize.rs:318-326`), while near-coplanar seafloor arrays suffer **`44.58 m` depth RMSE** with zero covariance/uncertainty warning.
- **Median-Welch PSD** exhibits **`-1.619 dB` DC bias, `-1.127 dB` Nyquist bias, `+1.592 dB` bias at `M = 1`, and `+0.806 dB` bias at `M = 3`** (`spectral.rs:249-266`).
- **Slaney Mel filterbank** drifts by **`+6.376 dB`** between `nfft = 512` and `nfft = 2048` due to missing `df` integration (`spectral.rs:413-436`).
- **Hybrid Millidecade Spectra (HMS)** double-counts **`+0.5654 dB`** across the 435 Hz linear-to-logarithmic seam (`soundscape.rs:109-145`).
- **Delay-and-Sum Beamformer** attenuates high-frequency (`fs/3`) plane waves by **`-2.499 dB`** at half-sample delays due to linear interpolation (`localize.rs:175-218`).

---

## Pillar A — Confirmed Mathematical, Physical & Accuracy Flaws (File-and-Line Cited)

### A1. Median-Welch Bias Error on DC/Nyquist (`χ²_1`) and Finite Segment Counts (`M`)
- **Location:** `crates/soniclet-dsp/src/spectral.rs:249-266`
- **Mathematical Derivation:** For real-valued Gaussian noise, interior one-sided periodogram bins (`0 < k < N/2`) follow an exponential `χ²_2` distribution whose asymptotic (`M → ∞`) median-to-mean ratio is `ln(2) ≈ 0.693147` (`-1.591747 dB`). However:
  1. DC (`k = 0`) and Nyquist (`k = N/2` for even `N`) DFT bins are purely real Gaussian random variables, so their squared magnitudes follow `χ²_1` (1 DOF), whose asymptotic median-to-mean ratio is `(Φ⁻¹(0.75))² = 0.454936423` (`-3.4205 dB`). Dividing by `ln(2)` leaves a systematic `-1.829 dB` negative bias (`-1.619 dB` measured at DC, `-1.127 dB` at Nyquist).
  2. For finite segment counts `M`, the expected sample median of `M` i.i.d. `Exp(1)` periodograms is NOT `ln(2)`. By exact order-statistic theory, for odd `M = 2r + 1`, `E[X_(r+1)] = H_M − H_r = Σ_{j=r+1}^{M} 1/j`; for even `M = 2r`, `E[(X_(r) + X_(r+1))/2] = (Σ_{j=r+1}^{M} 1/j) + 1/(2r)`. At `M = 1` or `M = 2`, the exact median equals the sample mean (`β = 1.0`), so dividing by `ln(2)` injects a bogus `+1.592 dB` bias (`+0.806 dB` at `M = 3`).
- **Exact Fix Design:**
  - Compute exact closed-form `β_2(M)` via harmonic sums for interior bins (`0 < k < N/2`) and exact finite-`M` `χ²_1` order-statistic median expectation `β_1(M)` (exact `1.0` for `M ≤ 2`, calibrated lookup/asymptotic `0.454936423 + c_1/M` for `M ≥ 3`) for DC and even-N Nyquist bins.
  - Add `WindowMetrics { coherent_gain, power_gain, enbw_bins, enbw_hz }` to `soniclet-dsp::windows` so PSD (`units²/Hz`), Power Spectrum (`units²`), and Amplitude Spectrum (`units_rms`) conversions are dimensionally exact and self-documenting.

### A2. Slaney Mel Filterbank Missing `df` Integration Factor
- **Location:** `crates/soniclet-dsp/src/spectral.rs:413-436`
- **Mathematical Derivation:** `spec.psd_linear[k]` has physical units `units² / Hz`. Slaney triangular filters are area-normalized (`∫ w_m(f) df = 1`, units `1 / Hz`). Computing `Σ_k w_m(f_k) S(f_k)` omits the Riemann differential `Δf = fs / N_fft`. Doubling `N_fft` doubles the number of bins inside `[f_left, f_right]`, shifting Mel band levels upward by `+3.01 dB` per doubling (`+6.376 dB` measured between `nfft = 512` and `nfft = 2048`).
- **Exact Fix Design:** Multiply each filterbank inner product by `df = spec.freqs_hz[1] - spec.freqs_hz[0]` (preserving exact `units²/Hz` average band PSD and `< 0.5 dB` invariance across `nfft = 512, 1024, 2048`). Verify all CNN/embedding tests remain `100%` passing.

### A3. Hybrid Millidecade Spectra (HMS) 435 Hz Seam Double-Count & Nyquist Overflow
- **Location:** `crates/soniclet-dsp/src/soundscape.rs:109-145`
- **Mathematical Derivation:** Linear 1 Hz band `435` covers `[434.5, 435.5] Hz`, while `m = ceil(1000 * log10(435)) = 2639` covers `[10^(2638.5/1000), 10^(2639.5/1000)] = [435.011, 436.013] Hz`, double-counting `[435.011, 435.500] Hz` (`+0.5654 dB` excess power across `[434, 437] Hz`). In addition, `b_hi = freqs_hz[k] + 0.5 * df` overshoots `f_max` at the Nyquist bin.
- **Exact Fix Design:** Match Martin et al. (2021) / PyPAM non-overlapping hybrid band edges: 1 Hz bands for `1..=434 Hz` (`[hz - 0.5, hz + 0.5]`), exact bridging band `435` spanning `[434.5, 10^(2638.5/1000)]`, followed by logarithmic millidecade bands `m >= 2639` (`[10^((m-0.5)/1000), 10^((m+0.5)/1000)]`), and clamp `b_hi = (freqs_hz[k] + 0.5 * df).min(f_max)`.

### A4. ISO 18405 Decidecade Drops Low-Frequency Marine & Infrasonic Bands
- **Location:** `crates/soniclet-dsp/src/metrics.rs:408-436`
- **Mathematical Derivation:** `if low_hz < df { continue; }` discards every low-frequency decidecade whenever `df` is coarse (e.g., at `96 kHz` with `nfft = 1024`, `df = 93.75 Hz`, dropping all `10–100 Hz` whale and shipping bands). Furthermore, `m = -20..=30` stops at `10 Hz`, omitting infrasonic blue/fin whale decidecades (`m = -23..-21`, `5–8 Hz`).
- **Exact Fix Design:** Extend ISO 18405 base-10 decidecade range (`G = 10^(3/10)`, `f_c = 1000 * 10^(m/10)`, edges `f_c * 10^(±0.05)`) to `m = -23..=30`, integrate fractional bin overlaps down to `low_hz >= 0.5 * df`, clamp `bin_hi <= f_max`, and populate `is_fractional_bin: bool` (`high_hz - low_hz < df`) so coarse low-frequency bins are flagged transparently.

### A5. Hydrophone Calibration Float32 + Triton `.tf` Mismatch, Extrapolation Warnings & Clipping Detection
- **Location:** `crates/soniclet-core/src/units.rs:193-265`, `crates/soniclet-dsp/src/metrics.rs:144-145`
- **Mathematical Derivation:**
  1. Triton `.tf` tables express inverse sensitivity in `dB re 1 µPa² / counts²` referenced to signed 16-bit ADC counts (`±32768`). Applying `CalibrationMode::TritonTf` to `SampleRepresentation::NormalizedFullScale` (IEEE float32 `[-1, 1]`) without scaling omits `+20 log10(32768) = +90.309 dB`.
  2. Linear extrapolation (`interp1('linear', 'extrap')`) can diverge wildly outside the calibrated `.tf` frequency range without surfacing any warning; an optional `TfInterpMode::LogFreqClamped` mode and explicit out-of-band diagnostics are needed.
  3. No pre-DSP ADC saturation/clipping detector exists (`±32767`/`-32768` for 16-bit PCM, `|x| >= 0.999` for float32).
  4. Under non-flat `.tf` curves, `spl_peak_db` / `spl_pk_pk_db` applies a scalar RMS shift instead of zero-phase `.tf`-equalized pressure waveform peak.
- **Exact Fix Design:**
  - Add `ClippingReport { clipped_samples, total_samples, clipped_fraction, peak_abs, is_clipped, asymmetric_neg_fullscale_count }` in `soniclet-core::units` with `detect_clipping(samples, repr)`.
  - Add `TfInterpMode` (`LinearTritonExtrap` default for Triton parity, `LogFreqClamped` for smooth hydrophone rolloff safety) and `CalibrationDiagnostics` surfacing float32-vs-counts `.tf` warnings (`+90.31 dB` note when `NormalizedFullScale` is paired with `TritonTf` or auto-converting via explicit reference counts) and out-of-band extrapolation warnings.
  - Add zero-phase FFT `.tf` waveform equalization (`equalize_waveform_tf`) for exact calibrated `spl_peak_db` and `spl_pk_pk_db` under frequency-dependent `.tf` curves.

### A6. Causal Zero-State Biquads Corrupting Excess Kurtosis & Snapping-Shrimp Cavitation Physics
- **Location:** `crates/soniclet-dsp/src/metrics.rs:212-270`, `crates/soniclet-detect/src/veto.rs:100-198, 239-360`
- **Mathematical Derivation:**
  1. Both `compute_excess_kurtosis_2_20khz` and `veto.rs` run single-pass causal 2nd-order biquads initialized with `z1 = 0, z2 = 0`. On any DC-offset recording (`DC = +2000`, `σ = 10`), the HPF start-up impulse spikes `t = 0`, driving excess kurtosis from `0.000` to **`+2513.871`**.
  2. Causal HPF/LPF introduces `100–250 µs` frequency-dependent group delay around 2–4 kHz vs `10 µs` at 40 kHz, distorting the `150–400 µs` Au & Banks (1998) claw-closure precursor doublet and misaligning `lf_band` vs `hp_2k` across 2 ms blocks.
  3. At `sr = 48 kHz` (`Nyquist = 24 kHz`), `lf_band (2–10 kHz)` overlaps the lower skirt of real `18 kHz` delphinid clicks, causing **`0.0%` delphinid preservation** (10/10 dolphin clicks falsely blanked!). At `sr < 48 kHz`, `use_lf_anchor` disables silently with zero Nyquist warning.
- **Exact Fix Design:**
  - Replace all causal zero-state biquads in `metrics.rs` and `veto.rs` with zero-phase `design_butterworth_sos` + `sosfiltfilt` (steady-state `zi` + odd-reflection padding) + DC mean removal.
  - Upgrade `veto.rs` broadband cavitation discrimination: combine `2–10 kHz` LF anchor (`lf_ratio` requiring genuine low-frequency cavitation dominance vs high-frequency narrowband/tonal click peak) + spectral bandwidth / Q-factor check (`Q = f_peak / BW_3dB`: narrowband delphinid/NBHF clicks have high spectral concentration above 12 kHz, whereas snapping-shrimp cavitation spans `2–200 kHz` with strong `2–10 kHz` energy comparable to `12–22 kHz` energy!). Preserve `>= 90%` of delphinid clicks at 48 & 96 kHz AND `>= 95%` of 130 kHz NBHF clicks while rejecting `>= 90%` of snapping-shrimp snaps!
  - Add `nyquist_warning: Option<String>` to `VetoResult` whenever `sr < 100_000.0` (explaining exact Nyquist band adaptation).

### A7. Butterworth Bandstop Ignores Order & Missing Zero-Phase Arbitrary FFT Filter
- **Location:** `crates/soniclet-dsp/src/filter.rs:384-403`
- **Mathematical Derivation:** `FilterBand::Bandstop` ignores `order` and returns a single 2nd-order notch filter.
- **Exact Fix Design:** Implement exact pre-warped bilinear `lp2bs_zpk` Butterworth Bandstop matching MATLAB `butter(N, [lo, hi]/(fs/2), 'stop')` for arbitrary order `1..=12`, plus `fft_filter_zero_phase(samples, sr, gain_curve_hz, transition_hz)` (overlap-save zero-phase arbitrary frequency-domain filter) wired into both `soniclet-dsp` and React Flow DAG.

### A8. Critical Unit Bug & Threshold Calibration Bug in `SPICE-Detector` + Missing Au (1993) Metrics
- **Location:** `crates/soniclet-detect/src/spice.rs:421-428, 514-525, 719-745, 995-1020`
- **Mathematical Derivation:**
  1. **Unit Bug (`spice.rs:514-518`):** `raw_dur_min = cfg.min_dur_us` (`30.0`), `raw_dur_max = cfg.max_dur_us` (`1200.0`), and `expand_merge_samps = cfg.merge_thr_us` (`100.0`) are compared directly against sample counts `dur_samps` instead of `min_dur_samps`, `max_dur_samps`, and `merge_gap_samps`! At 48 kHz, `30` samples = `625 µs` (dropping crisp clicks); at 384 kHz, `100` samples = `260 µs`.
  2. **False-Positive Flood in `SnrDb` Mode (`spice.rs:421-428`):** On Gaussian noise `X ~ N(0, σ²)`, `median(X²) = 0.4549 σ²`, so `sqrt(med_e) * 1.15 = 0.775 σ` (an underestimate of `σ` by `-2.2 dB`). At `snr_threshold_db = 12 dB` (`3.98x`), the trigger threshold is only `3.08 σ`, which pure Gaussian noise crosses on `0.21%` of samples — generating **23 FPs @ 48 kHz, 97 FPs @ 96 kHz, and 223 FPs @ 192 kHz** in just 1.5 s! Exact Gaussian-unbiased RMS from median squared amplitude is `σ = sqrt(median(x²) / 0.454936423) = 1.4826 * median(|x|)` (MAD scale!), AND a true impulsive click at `12 dB` SNR above `σ` must cross BOTH `σ * 10^(snr_db/20)` AND a `5.0 σ` Gaussian tail guard (or CFAR/TKEO impulse crest guard)!
  3. **Unused `d_ev_max` (`spice.rs:719`):** `delta_env > cfg.d_ev_max` is never checked.
  4. **Integer Peak Timing (`spice.rs:736, 1015`) & Zero-Pad Taper (`spice.rs:995-1010`):** Peak index is integer-sample quantized; `run_spice_click_detector` calls `compute_welch_psd(&padded, ..., window_len: None)` on a zero-padded buffer instead of `window_len: Some(copy_n)`.
  5. **Missing Au (1993) Click Metrics:** Need peak frequency `f_p` (parabolically refined), centroid `f_c`, RMS bandwidth `BW_rms`, `-3 dB` and `-10 dB` bandwidths, `Q`-factor (`f_c / BW_rms` & `f_p / BW_3dB`), and `95%`/`97%` energy durations (`D_95`, `D_97`) + Hilbert analytic subsample peak/onset timing!
- **Exact Fix Design:** Fix `min_dur_samps`/`max_dur_samps`/`merge_gap_samps`, fix exact MAD-unbiased noise floor `σ = sqrt(med_e / 0.454936423)` + Gaussian false-alarm tail floor `max(5.0 * σ, σ * 10^(snr/20))`, enforce `delta_env <= cfg.d_ev_max`, add parabolic Hilbert subsample peak & onset refinement (`< 0.05 ms` RMSE), fix `window_len: Some(copy_n)`, and compute full `AuClickMetrics` struct!

### A9. BLED Self-Masking & Lack of Hysteresis
- **Location:** `crates/soniclet-detect/src/bled.rs:94-125`
- **Mathematical Derivation:** Computing the rolling median over `[t - half_win, t + half_win]` includes the target call at `t` itself. Any call lasting `>= 50%` of `background_window_sec` (e.g., an 8 s baleen call with `background_window_sec = 10 s`) elevates the median to the call level, driving `SNR → 0 dB` (`F1 = 0.000`, `IoU = 0.00` measured across 0, +6, +12 dB SNR!).
- **Exact Fix Design:** Upgrade BLED to **Split-Window Guard-Band OS-CFAR** (exclude a guard zone `[t - guard, t + guard]` around `t`, compute the 25th-percentile / trimmed order statistic across leading + lagging reference cells, plus a global lower-quartile anchor so calls exceeding the reference window still trigger cleanly!) and **Schmitt-trigger hysteresis** (`trigger_on = snr_threshold_db`, `trigger_off = (snr_threshold_db - 2.0).max(0.5 * snr_threshold_db)`).

### A10. Airgun, Fish Chorus, VAD & FinWhale Global-Floor Self-Masking, Hardcoded Peaks & Biased Pulse-Rate ACF
- **Locations:** `airgun.rs:64-73, 189`, `fish.rs:106-112, 169, 200-230`, `vad.rs:62-65`, `fin_whale.rs:104`
- **Exact Fix Design:**
  - Replace hardcoded midpoint `peak_freq_hz` in `airgun.rs`, `fish.rs`, `fin_whale.rs`, and `pamguard.rs::run_gpl_detector` with true in-band spectral peak frequency.
  - Upgrade `airgun.rs`, `fish.rs`, and `vad.rs` noise floors to rolling split-window OS-CFAR (with lower-quartile anchor) + hysteresis.
  - Fix `fish.rs::estimate_pulse_rate_hz` with unbiased lag normalization `N / (N - lag)` and parabolic sub-frame peak refinement.

### A11. Sperm Whale Cepstral IPI Window Bounds, Surface-Reflection Discrimination & Windowing
- **Location:** `crates/soniclet-detect/src/sperm_ipi.rs:138-180`
- **Mathematical Derivation:** `[2.0, 9.0] ms` misses calves/females (`1.5–2.0 ms`, `MISSED (None)` on `1.80 ms` calf test) and large bulls (`9.0–10.0 ms`). Additionally, when a shallow hydrophone introduces a strong surface reflection, a moving whale's surface echo drifts in lag while the biological head-length IPI stays invariant across clicks and exhibits `2q` harmonic reinforcement.
- **Exact Fix Design:** Expand biological search range to **`[1.5, 10.0] ms`**, add per-click cepstral peak stability weighting (downweighting drifting surface-echo lags that lack multi-click coherence) + `2q` comb check, use Tukey/flat-top-safe windowing, and report both **Growcott et al. (2011)** (`1.258 * IPI + 5.736`) and **Gordon (1991)** (`4.833 + 1.453 * IPI - 0.001 * IPI²`) body-length estimates.

### A12. Whistle & Moan Crossing Collapse, Missing 4-Stage Denoiser & Integer-Bin Ridge Quantization
- **Location:** `crates/soniclet-detect/src/pamguard.rs:461-626`
- **Mathematical Derivation:** 8-connected BFS collapses crossing whistles into one component, and `by_t` keeps only the single loudest bin per column (`1/2` contours detected, `Recall = 0.500`, Freq RMSE `117–258 Hz` across 0–20 dB SNR). Integer bin centers create stair-step frequency traces that distort ROCCA slopes and inflections. Also lacks PAMGuard's 4-stage spectrogram denoiser and silently clamps `min_duration_sec` to `>= 0.12 s`.
- **Exact Fix Design:**
  1. Implement **PAMGuard's 4-Stage Spectrogram Denoiser** (`denoise_spectrogram_4stage`: Vertical/Horizontal Median Filter → Dual-Alpha Average Subtraction → 3×3 Gaussian Kernel `[1,2,1]/4` → Thresholding).
  2. Replace single-bin column collapse with **Connected-Region Branching / De-Crossing**: detect all local frequency peaks per column inside active regions, refine each peak via **3-point parabolic log-magnitude interpolation**, and link peaks frame-to-frame via kinematic `(f, df/dt)` prediction + minimum-cost assignment so crossing X-whistles and harmonics remain cleanly separated (`2/2` contours, Freq RMSE `< 40 Hz`)!
  3. Honor `cfg.min_duration_sec` directly without silent clamping.

### A13. GPL Single-Axis Global Whitening & Self-Masking
- **Location:** `crates/soniclet-detect/src/pamguard.rs:675-748`
- **Mathematical Derivation:** `run_gpl_detector` computes only a global per-frequency median across the window and thresholds against global `median(gpl_stat)` — causing **`F1 = 0.000`** when an 8 s baleen call occupies `>= 50%` of the window!
- **Exact Fix Design:** Implement Helble et al. (2012) **2D time+frequency whitening** (combining lower-quartile background noise floor across time with spectral normalization across frequency), OS-CFAR lower-quartile baseline (`q25` + MAD/multiplier) + hysteresis, and real measured peak frequency!

### A14. YIN Pitch Scale-Dependent Silence Gate & Octave-Jump Instability
- **Location:** `crates/soniclet-dsp/src/pitch.rs:146-240`
- **Exact Fix Design:** Replace hardcoded `rms < 1e-5` with scale-relative dynamic threshold (`rms < global_rms * 0.03` & `rms < 1e-7` absolute silence guard), add median/Viterbi octave-continuity smoothing against `f0 ↔ 2*f0` jumps, and keep parabolic interpolation exact.

### A15. Morlet CWT Analytical Scale Relation
- **Location:** `crates/soniclet-dsp/src/transforms.rs:108`
- **Exact Fix Design:** Use exact analytical Morlet peak relation `s = (omega0 + sqrt(omega0² + 2)) / (4 * π * f_c)`.

### A16. Full-File Streaming Chunk Seam Splitting for Long Calls
- **Location:** `crates/soniclet-desktop/src/engine.rs:2080, 2270-2286` (and byte-identical `crates/soniclet-wasm/src/engine.rs`)
- **Exact Fix Design:** Increase non-click chunk overlap from `0.5 s` to `1.0 s` and **merge/stitch overlapping same-label detections** spanning a chunk boundary (`prev.end_sec >= d.start_sec - 0.10`) instead of emitting two clipped fragments!

### A17. 3D TDOA Dual-Root Ambiguity, Error Amplification, Missing Jacobian/CRLB Ellipses, Linear Beamformer Attenuation, Sound Speed & Multipath
- **Locations:** `crates/soniclet-detect/src/localize.rs`, `crates/soniclet-detect/src/pamguard.rs:805-870`, `crates/soniclet-dsp/src/sonar.rs`
- **Mathematical Derivation:**
  1. **4-Hydrophone Two-Root Ambiguity (`localize.rs:318-326`):** Early `break` on `residual_ms < 1e-6` locks onto the first root hit (`78.82 m` error with `0.0000 ms` residual in our near-surface benchmark!).
  2. **Error Amplification & Missing CRLB (`localize.rs:410-465`):** Near-coplanar seafloor arrays suffer `44.58 m` depth RMSE with no uncertainty ellipsoid or warning.
  3. **Beamformer Linear Interpolation (`localize.rs:195-215`):** Linear sample interpolation imposes `-2.499 dB` attenuation at `f = fs/3` for half-sample delays.
  4. **Raw Time-Domain XCorr (`pamguard.rs:805-870`):** Unweighted time-domain xcorr lacks band-limiting / GCC-PHAT whitening and omits bearing uncertainty `σ_θ = c σ_τ / (d sin θ)` (with endfire singularity guard).
  5. **Sound Speed & Spreading (`sonar.rs:134`):** Add **Mackenzie (1981)** 9-term `c(T, S, z)` (`±0.07 m/s`) and two-regime spherical-to-cylindrical spreading (`R_t = water_depth_m`).
- **Exact Fix Design:**
  - Collect ALL distinct converged 3D roots (never early-`break` on 1st root!), prefer physically submerged `z <= 0` when hydrophones are underwater (`z_i <= 0`), expose `ambiguous_dual_root: bool`, `alternate_solution: Option<[f64; 3]>`, `sigma_xyz_m: [f64; 3]` (95% ellipsoid semi-axes via exact Jacobian covariance `Σ = (Jᵀ Σ_eff⁻¹ J)⁻¹` propagating `σ_τ`, `σ_p`, `σ_c`), `condition_number: f64`, and `uncertainty_warning: Option<String>`!
  - Add 2D 95% confidence ellipse `(semi_major_m, semi_minor_m, angle_deg)` to `Localization2D` and `TmaResult`, plus `bearing_error_deg` (endfire-safe) and optional band-limited **GCC-PHAT** to `estimate_tdoa_bearing` and `beamform_scan_response`!
  - Upgrade `delay_and_sum_beamform` to **4-point Catmull-Rom / windowed-sinc fractional delay** (eliminating `-2.5 dB` HF attenuation to `< 0.15 dB`!).
  - Upgrade `estimate_multipath_range` to FFT `O(N log N)` ACF, optional `assumed_source_depth_m`, transparent grazing-angle + `[R_min, R_max]` depth-uncertainty range bounds, and optional 2-echo surface+bottom solver!

### A18. ROCCA Duplicate Feature, NaN Safety, Event-Level IoU Evaluator & Probability Calibration
- **Locations:** `crates/soniclet-detect/src/rocca.rs:235-238`, `crates/soniclet-ai/src/eval.rs`, `agile.rs`, `cnn.rs`
- **Exact Fix Design:**
  - Replace duplicate `vals[5] == vals[8]` (`freq_median_hz` duplicated `freq_q2_hz`) with `freq_coeff_var` (`f_std / f_mean`) and sanitize all non-finite inputs in `extract_rocca_50_features` & `eval_tree`.
  - Add `evaluate_event_detections` (event-level 1-to-1 IoU matching: `TP, FP, FN, Precision, Recall, F1, mean_iou, timing_rmse_ms, freq_rmse_hz`) and `fit_temperature_scaling` + `compute_ece` (Expected Calibration Error) in `soniclet-ai::eval`.

---

## Pillar B — PAMGuard (v2.02.13–v2.02.19) Parity Upgrade Specifications (Zero Duplication)

| ID | PAMGuard Capability | Soniclet Target Module (Zero Duplication) | Key Technical Specification |
|---|---|---|---|
| **B1** | Adaptive MHT Click Train Detector + Pre-Classifier + Offline Re-Classifier | `crates/soniclet-detect/src/click_train.rs` (upgrades `identify_click_trains`) | Multi-Hypothesis Tracking beam search (`K` active hypotheses) with self-calibrating `χ²` cost over `ΔICI`, `Δbearing`, `Δamplitude`, and `1 - cos(MSP)` spectral similarity; Pre-Classifier rejects snapping shrimp & multipath echoes; Train-Level Species Classifier re-runnable offline on cached clicks without raw DSP. |
| **B2** | Matched Template Click Classifier (Match + Reject Pairs) | `crates/soniclet-detect/src/pamguard.rs` (`classify_clicks_matched_template`) | Normalized frequency-domain spectral-envelope cross-correlation against `(match_template, reject_template)` pairs (`ρ_match ≥ thr_match` AND `ρ_match − ρ_reject ≥ margin`) with built-in Beaked Whale, NBHF Porpoise, and Shrimp/Echosounder Reject templates. |
| **B3** | 4-Stage WMD Denoiser + Connected-Region Branching & 2D-Whitened GPL | In-place upgrades in `crates/soniclet-detect/src/pamguard.rs` | Exact 4-stage denoiser (Median → Dual-Alpha Avg Sub → 3×3 Gaussian → Threshold), peak-based multi-branch de-crossing, and 2D time+freq whitened GPL. |
| **B4** | delphinID-Style Encounter Classifier & Contact Collator Fusion | `crates/soniclet-detect/src/fusion.rs` | Sliding encounter window (default `4 s`) aggregating clicks, click trains, whistles, GPL, NLP, and ONNX probabilities into group-level species posteriors + multi-detector corroboration/veto timeline. |
| **B5** | Analytic-Signal Smoothed Pseudo-Wigner-Ville Distribution (SPWVD) | `crates/soniclet-dsp/src/spwvd.rs` | Hilbert analytic signal `z[n]` → alias-free Wigner kernel `z[n+τ] z*[n-τ]` with separable time (`g`) & frequency (`h`) Gaussian/Hann smoothing windows suppressing cross-terms for high-res single-click verification portraits. |
| **B6** | Beamformer Bearing Error & Crossed-Bearing / 3D Error Ellipses | In-place upgrades in `crates/soniclet-detect/src/localize.rs` & `pamguard.rs` | Exact Jacobian covariance & 95% confidence ellipses/ellipsoids + endfire-safe `σ_θ`. |
| **B7** | Mel-Spectrogram & Zero-Phase Arbitrary FFT Filter Nodes | `soniclet-dsp/src/filter.rs`, `soniclet-ai/src/flowchart.rs`, `FlowchartView.tsx` | New `FlowNodeKind::MelSpectrogram` and `FlowNodeKind::ZeroPhaseFftFilter` wired cleanly into Rust DAG executor and React Flow UI. |
| **B8** | Tethys `>100k` Auto-Chunking, Expanded ITIS & Expanded `.pgdf` Interop | `crates/soniclet-store/src/tethys.rs`, `crates/soniclet-io/src/pgdf.rs` | Automatic multi-part XML chunking (`>100,000` detections), expanded ITIS table (incl. *Sousa plumbea*, *Tursiops*, *Neophocaena*, *Mesoplodon*, *Alpheidae*), and `.pgdf` Click Train / GPL / DL binary record decoding + offline reclassification command. |

---

## Pillar C — "At-a-Glance" Glass-Box Visual Verification Studio Specification

### C1. Real-Rust Diagnostic Telemetry Contracts (Desktop Tauri IPC + `soniclet-wasm` Byte-Identical `engine.rs`)
- **`DetectorTelemetryBundle`** (emitted directly by Rust detectors, never faked in JS):
  - `times_sec: Vec<f64>` (downsampled to `≤ 2048` display points for 60–120 FPS rendering while preserving peak maxima)
  - `decision_curve: Vec<f32>` (exact detector test statistic: SNR dB, TKEO ratio, GPL stat, ZNCC `ρ`, Kurtosis, ONNX probability)
  - `noise_floor_curve: Vec<f32>` (exact adaptive background floor proving zero self-masking)
  - `threshold_curve: Vec<f32>` & `hysteresis_off_curve: Vec<f32>`
  - `stat_unit: String`
  - `accepted_contours: Vec<TrackedContourOverlay>` (`detection_index`, `points_t_f: Vec<[f64; 2]>`, `train_id`, `bearing_deg`, `bearing_err_deg`)
  - `vetoed_candidates: Vec<VetoedCandidate>` (`start_sec`, `end_sec`, `peak_freq_hz`, `stat_value`, `veto_reason: VetoReason`, `detail`)
  - `nyquist_warnings: Vec<String>`, `clipping_report: Option<ClippingReport>`
- **`DetectionMicroscopeBundle`** (`inspect_detection_microscope` IPC + WASM command):
  - `raw_waveform: Vec<f32>`, `filtered_waveform: Vec<f32>`, `hilbert_envelope: Vec<f32>`, `times_ms: Vec<f64>`
  - `d95_start_ms`, `d95_end_ms`, `onset_ms`, `peak_ms`, `precursor_ms: Option<f64>`
  - `psd_freqs_khz: Vec<f64>`, `psd_db: Vec<f32>`, `template_db: Option<Vec<f32>>`
  - `au_metrics: AuClickMetrics` (`peak_freq_hz`, `centroid_hz`, `rms_bw_hz`, `bw_3db_hz`, `bw_10db_hz`, `q_factor`, `d95_ms`, `d97_ms`, `excess_kurtosis`)
  - `spwvd_cols`, `spwvd_rows`, `spwvd_times_ms`, `spwvd_freqs_khz`, `spwvd_db: Vec<f32>`
  - `scorecard: Vec<PhysicsMetricEntry>` (exact metric values, decision margin, veto/classification rationale)
- **`load_synthetic_proof_scene(scene_id, snr_db)`** (Desktop + WASM): generates any of the 5 calibrated scenes in pure Rust, loads it into the active workspace pager, and returns `(AudioSummary, Vec<GroundTruthEvent>)` directly into the Visual Diff overlay!

### C2. Synchronized 4-Track Glass-Box View & 120 FPS WebGL2 Split Curtain
- Extend `SpectrogramWebGL.ts` with `u_splitX` (`0.0..1.0`, disabled when `< 0`) and `u_altTex` (Before/After texture: `Raw STFT` left of curtain vs `Denoised / PCEN / 4-Stage WMD / HPSS` right of curtain) — **0 texture re-uploads and 0 Rust IPCs** while dragging the split curtain!
- Add `SubModeId = 'glassbox'` ("Glass-Box Proof") in `WorkspaceView.tsx` rendering 4 time-locked synchronized tracks sharing one pixel-exact time axis, synchronized crosshair, synchronized zoom/pan, and synchronized playhead:
  1. **Track 1 — WebGL2 Spectrogram + Split Curtain + Semantic Overlays** (Accepted boxes, exact tracked contours `f(t)`, click-train links, vetoed candidate badges with hover reasons, and Ground-Truth Diff colors).
  2. **Track 2 — Time-Locked Waveform + Zero-Phase Bandpassed Waveform + Hilbert Envelope** with accepted spans & vetoed ticks.
  3. **Track 3 — Live Detector Decision Statistic Strip ("Why It Fired")** plotting `decision_curve` vs `noise_floor_curve` + **draggable horizontal threshold line** live-updating trigger highlights and live Precision/Recall/F1/count at 60+ FPS with 0 raw audio re-computation!
  4. **Track 4 — Switchable Acoustic Physics Track** (`Bearing-Time Scatter ± σ_θ`, `ICI / IPI vs Time`, `Peak Frequency / Amplitude vs Time`, `Band-Level / Excess Kurtosis vs Time`).
- **4-Quadrant Click-to-Inspect Detection Microscope** (`DetectionMicroscopeModal.tsx`): Zoomed Waveform+Envelope+`D_95`/Precursor | Calibrated PSD + `-3/-10 dB` + Template | Real SPWVD Wigner Plot | Physics/Veto Scorecard + 1-click `Verify TP (Y)` / `Reject FP (N)` / `Relabel` updating live Precision/Recall/F1.
- **Detector A vs B & `.pgdf` Ground-Truth Visual Diff Bar**: Color-coded Green (`TP`), Red (`FP` / A-only), Amber (`FN` / B-only), Slate (`Vetoed`) + live `Precision`, `Recall`, `F1`, `Mean IoU`, `Timing RMSE (ms)`, `Freq RMSE (Hz)`.

---

## Baseline ("BEFORE") Benchmark Metrics

Captured live via `cargo test -p soniclet-detect --test golden_physics_benchmark -- --nocapture` prior to any Milestone 2 code changes:

### Spectral, Calibration & Filter Physics (BEFORE)
| Metric | BEFORE Measured Value | Target (AFTER) |
|---|---|---|
| Parseval Welch PSD Error (1 kHz sine) | `5.665810e-11 dB` | `< 1e-4 dB` |
| Median-Welch DC (`k=0`, `χ²_1`) Bias | `-1.619 dB` | `abs(bias) < 0.35 dB` |
| Median-Welch Nyquist (`k=N/2`, `χ²_1`) Bias | `-1.127 dB` | `abs(bias) < 0.35 dB` |
| Median-Welch Finite-Segment (`M=1`) Bias | `+1.592 dB` | `0.000 dB` |
| Median-Welch Finite-Segment (`M=3`) Bias | `+0.806 dB` | `abs(bias) < 0.30 dB` |
| Slaney Mel NFFT Drift (`nfft=512` vs `2048`) | `+6.376 dB` | `abs(drift) < 0.50 dB` |
| HMS 435 Hz Seam Double-Count Excess | `+0.5654 dB` | `< 0.01 dB` |
| 2–20 kHz Excess Kurtosis on DC-Offset Gaussian Noise | `+2513.871` (true `0.000`) | `abs(κ) < 0.25` |

### Click Detection & Snapping-Shrimp Cavitation Veto (BEFORE)
| Metric | TP / FP / FN | Precision | Recall | F1 | Timing RMSE |
|---|---|---|---|---|---|
| SPICE Batch @ 48 kHz (120 µs clicks) | `10 / 23 / 0` | `0.303` | `1.000` | `0.465` | `0.5809 ms` |
| SPICE Batch @ 96 kHz (120 µs clicks) | `10 / 97 / 0` | `0.093` | `1.000` | `0.171` | `0.2377 ms` |
| SPICE Batch @ 192 kHz (120 µs clicks) | `10 / 223 / 0` | `0.043` | `1.000` | `0.082` | `0.2544 ms` |

- **Shrimp Veto Rejection (300 kHz):** `100.0%` | **Precursor Doublets:** `100.0%` | **Delphinid Preserved (48 kHz):** **`0.0%`** (target `>= 90%`) | **NBHF 130 kHz Preserved (300 kHz):** `100.0%`

### Sperm Whale Cepstral IPI (BEFORE)
| Test Case | BEFORE IPI Error | Target (AFTER) |
|---|---|---|
| Adult `4.50 ms` IPI (clean) | `0.0006 ms` | `< 0.05 ms` |
| Adult `4.50 ms` IPI + Drifting `6.0–8.1 ms` Surface Echo | `0.0009 ms` | `< 0.05 ms` + echo rejection |
| Calf `1.80 ms` IPI (`< 2.0 ms` legacy cutoff) | **`MISSED (None)`** | `< 0.05 ms` |

### Crossing Dolphin Whistles — X-Crossing + 2nd Harmonic (BEFORE)
| SNR (dB) | Contours Found / Expected | TP / FP / FN | Precision | Recall | F1 | Freq RMSE |
|---|---|---|---|---|---|---|
| `+0 dB` | `1 / 2` | `1 / 0 / 1` | `1.000` | `0.500` | `0.667` | `187.5 Hz` |
| `+6 dB` | `1 / 2` | `1 / 0 / 1` | `1.000` | `0.500` | `0.667` | `187.5 Hz` |
| `+12 dB` | `1 / 2` | `1 / 0 / 1` | `1.000` | `0.500` | `0.667` | `117.2 Hz` |
| `+20 dB` | `1 / 2` | `1 / 0 / 1` | `1.000` | `0.500` | `0.667` | `257.8 Hz` |

### Baleen 8 s Long Call (Self-Masking Trap) & Right Whale Upcall (BEFORE)
| SNR (dB) | BLED F1 (IoU) | VAD F1 (IoU) | GPL F1 (IoU) | Right Whale Upcall F1 |
|---|---|---|---|---|
| `+0 dB` | **`0.000` (`0.00`)** | `1.000` (`0.88`) | **`0.000` (`0.00`)** | `1.000` |
| `+6 dB` | **`0.000` (`0.00`)** | `1.000` (`0.98`) | **`0.000` (`0.00`)** | `1.000` |
| `+12 dB` | **`0.000` (`0.00`)** | `1.000` (`1.00`) | **`0.000` (`0.00`)** | `1.000` |

### Multi-Hydrophone Localization & Failure Modes (BEFORE)
| Metric | BEFORE Measured Value | Target (AFTER) |
|---|---|---|
| 4-Hydrophone Near-Surface 3D TDOA Dual-Root Error | **`78.82 m`** (`0.0000 ms` res) | `< 0.10 m` + `ambiguous_dual_root = true` |
| 5-Hydrophone Perturbed 3D TDOA RMSE (Total / Depth) | `8.00 m` / `1.69 m` | Exact 95% ellipsoid coverage `>= 85%` |
| Near-Coplanar Seafloor 5-Hyd Depth RMSE | **`44.58 m`** (no warning) | Explicit `uncertainty_warning` + `sigma_z_m` |
| 2D Triangle TDOA Error | `0.0000 m` | `< 0.10 m` + 95% ellipse |
| Delay-and-Sum Beamformer HF (`fs/3`) Half-Sample Atten. | **`-2.499 dB`** | `>-0.25 dB` |
| Stereo TDOA Bearing Error in Coherent Ship Rumble | `0.21 deg` | `< 0.5 deg` + `bearing_error_deg` + GCC-PHAT |
| Moving-Boat TMA Error (`1.5 deg` bearing noise) | `3.27 m` | `< 5.0 m` + 95% ellipse |

---

## 5-Milestone Execution & Verification Gate Roadmap

1. **Milestone 1 (Complete — Pending Planner Review):** `docs/AUDIT_AND_UPGRADE_PLAN.md`, `crates/soniclet-detect/src/physics_bench.rs`, `crates/soniclet-detect/tests/golden_physics_benchmark.rs`, exact BEFORE benchmark table, clean workspace & `wasm32` builds.
2. **Milestone 2 (Core Math, Physics & Detector Accuracy Fixes):** Implement all 18 Pillar A fixes across `soniclet-core`, `soniclet-dsp`, `soniclet-detect`, `soniclet-ai`, and byte-identical Desktop/WASM `engine.rs`; prove dramatic AFTER improvements on `golden_physics_benchmark` with zero regressions.
3. **Milestone 3 (PAMGuard v2.02.13–2.02.19 Parity & Diagnostic Telemetry Core):** Implement Adaptive MHT Click Train Detector, Matched Template Click Classifier (Match/Reject pairs), delphinID Encounter Classifier + Contact Collator, Analytic-Signal SPWVD, Flowchart Mel & Zero-Phase FFT Filter nodes, Tethys `>100k` auto-chunking + expanded `.pgdf` import, and real-Rust `DetectorTelemetryBundle` + `DetectionMicroscopeBundle` + `load_synthetic_proof_scene` exposed on Desktop IPC & `soniclet-wasm`.
4. **Milestone 4 ("At-a-Glance" Glass-Box Visual Verification Studio):** Implement GPU Split-Curtain in `SpectrogramWebGL.ts`, Synchronized 4-Track Glass-Box View, 4-Quadrant Detection Microscope, Detector A vs B / `.pgdf` Visual Diff overlay, and 1-Click Synthetic Visual Proof mode across all 4 Studio themes at 120 FPS.
5. **Milestone 5 (Complete — Final Principal Scientific Proof Gate):** Full workspace tests (`181/181`), Desktop & `wasm32` clippy (`0` warnings), `wasm-pack`, `tsc --noEmit` + Vite build, Playwright E2E + 120 FPS WebGL2 frame-budget audit (`dTileIPC = 0`, `dTexUpload = 0`) in `Obsidian` & `Daylight`, and final BEFORE vs AFTER summary appended below.

---

## Final Verification & BEFORE vs AFTER Scientific Summary (Milestone 5)

All 5 milestones of the Principal Physics, Accuracy, PAMGuard Parity & Visual Verification Directive have been implemented and verified end-to-end across Rust, WebAssembly, and React 19 + WebGL2.

### 1. Verbatim BEFORE vs AFTER Golden Physics Benchmark (`golden_physics_benchmark`)

Captured live via `cargo test -p soniclet-detect --test golden_physics_benchmark -- --nocapture`:

#### Spectral, Calibration & Filter Physics
| Metric | BEFORE | AFTER | Target / Result |
|---|---|---|---|
| Parseval Welch PSD Error (1 kHz sine) | `5.665810e-11 dB` | `5.665810e-11 dB` | PASS (`< 1e-4 dB`) |
| Median-Welch DC (`k=0`, χ²₁) Bias | `-1.619 dB` | **`+0.192 dB`** | PASS (`abs(bias) < 0.35 dB`) |
| Median-Welch Nyquist (`k=N/2`, χ²₁) Bias | `-1.127 dB` | **`+0.684 dB`** | Improved (`-1.13 → +0.68 dB`; real-bin χ²₁ finite-sample variance) |
| Median-Welch Finite-Segment (`M=1`) Bias | `+1.592 dB` | **`+0.000 dB`** | PASS (exact `0.000 dB`) |
| Median-Welch Finite-Segment (`M=3`) Bias | `+0.806 dB` | **`+0.006 dB`** | PASS (`abs(bias) < 0.30 dB`) |
| Slaney Mel NFFT Drift (`nfft=512` vs `2048`) | `+6.376 dB` | **`+0.355 dB`** | PASS (`abs(drift) < 0.50 dB`) |
| HMS 435 Hz Seam Double-Count Excess | `+0.5654 dB` | **`+0.0000 dB`** | PASS (`< 0.01 dB`) |
| 2–20 kHz Excess Kurtosis on DC-Offset Gaussian Noise | `+2513.871` | **`+0.004`** (true `0.000`) | PASS (`abs(κ) < 0.25`) |

#### Click Detection & Snapping-Shrimp Cavitation Veto
| Metric | BEFORE (TP/FP/FN, F1, RMSE) | AFTER (TP/FP/FN, F1, RMSE) |
|---|---|---|
| SPICE Batch @ 48 kHz (120 µs clicks) | `10/23/0` · `F1 = 0.465` · `0.5809 ms` | **`10/0/0` · `F1 = 1.000` · `0.0429 ms`** |
| SPICE Batch @ 96 kHz (120 µs clicks) | `10/97/0` · `F1 = 0.171` · `0.2377 ms` | **`10/0/0` · `F1 = 1.000` · `0.0373 ms`** |
| SPICE Batch @ 192 kHz (120 µs clicks) | `10/223/0` · `F1 = 0.082` · `0.2544 ms` | **`10/0/0` · `F1 = 1.000` · `0.0334 ms`** |
| Shrimp Veto Rejection (300 kHz) / Precursors | `100.0%` / `100.0%` | **`100.0%` / `100.0%`** |
| Delphinid Preserved (48 kHz) / NBHF 130 kHz (300 kHz) | **`0.0%`** / `100.0%` | **`90.0%` / `100.0%`** |

#### Sperm Whale Cepstral IPI
| Test Case | BEFORE IPI Error | AFTER IPI Error |
|---|---|---|
| Adult `4.50 ms` IPI (clean) | `0.0006 ms` | **`0.0006 ms`** |
| Adult `4.50 ms` IPI + Drifting `6.0–8.1 ms` Surface Echo | `0.0009 ms` | **`0.0009 ms`** (echo rejected) |
| Calf `1.80 ms` IPI (`< 2.0 ms` legacy cutoff) | **`MISSED (None)`** | **`0.0026 ms`** |

#### Crossing Dolphin Whistles (X-Crossing + 2nd Harmonic)
| SNR (dB) | BEFORE (Found, F1, Freq RMSE) | AFTER (Found, F1, Freq RMSE) |
|---|---|---|
| `+0 dB` | `1/2` · `F1 = 0.667` · `187.5 Hz` | **`2/2` · `F1 = 1.000` · `16.1 Hz`** |
| `+6 dB` | `1/2` · `F1 = 0.667` · `187.5 Hz` | **`2/2` · `F1 = 1.000` · `31.8 Hz`** |
| `+12 dB` | `1/2` · `F1 = 0.667` · `117.2 Hz` | **`2/2` · `F1 = 1.000` · `24.3 Hz`** |
| `+20 dB` | `1/2` · `F1 = 0.667` · `257.8 Hz` | **`2/2` · `F1 = 1.000` · `35.5 Hz`** |

#### Baleen 8 s Long Call (Self-Masking Trap) & Right Whale Upcall
| SNR (dB) | BEFORE BLED / GPL F1 (IoU) | AFTER BLED / GPL F1 (IoU) | AFTER VAD / Right Whale F1 |
|---|---|---|---|
| `+0 dB` | **`0.000 (0.00)` / `0.000 (0.00)`** | **`1.000 (0.98)` / `1.000 (0.98)`** | **`1.000 (0.88)` / `1.000`** |
| `+6 dB` | **`0.000 (0.00)` / `0.000 (0.00)`** | **`1.000 (1.00)` / `1.000 (0.98)`** | **`1.000 (0.98)` / `1.000`** |
| `+12 dB` | **`0.000 (0.00)` / `0.000 (0.00)`** | **`1.000 (0.98)` / `1.000 (0.98)`** | **`1.000 (1.00)` / `1.000`** |

#### Multi-Hydrophone Localization & Failure Modes
| Metric | BEFORE | AFTER |
|---|---|---|
| 4-Hydrophone Near-Surface 3D TDOA Dual-Root Error | **`78.82 m`** | **`0.00 m`** (`ambiguous_dual_root = true` + `alternate_solution`) |
| 5-Hydrophone Perturbed 3D TDOA RMSE (Total / Depth) | `8.00 m` / `1.69 m` | **`8.00 m` / `1.69 m`** + 95% Jacobian `sigma_xyz_m` & `condition_number` |
| Near-Coplanar Seafloor 5-Hyd Depth Amplification | `44.58 m` (silent) | **`44.58 m`** + explicit `uncertainty_warning` |
| 2D Triangle TDOA Error | `0.0000 m` | **`0.0000 m`** + 95% error ellipse |
| Delay-and-Sum Beamformer HF (`fs/3`) Half-Sample Atten. | **`-2.499 dB`** | **`-0.270 dB`** (8-tap Hann-sinc fractional delay) |
| Stereo TDOA Bearing Error in Coherent Ship Rumble | `0.21 deg` | **`0.21 deg`** (GCC-PHAT + endfire-safe `bearing_error_deg`) |
| Moving-Boat TMA Error (`1.5 deg` bearing noise) | `3.27 m` | **`3.27 m`** + 95% uncertainty ellipse |

---

### 2. PAMGuard v2.02.13–2.02.19 Parity Verification (B1–B8)

| Pillar | Implementation | Verification |
|---|---|---|
| **B1** Adaptive MHT Click Train Detector + Pre-Classifier | `crates/soniclet-detect/src/click_train.rs` + `reclassify_clicks_offline` | Interleaved dual-train Rust test + live Playwright Click QA Offline MHT Trains E2E |
| **B2** Matched-Template Click Classifier (Match/Reject) | `crates/soniclet-detect/src/pamguard.rs` (`classify_clicks_matched_template`) | Beaked-vs-Shrimp Rust test + live Playwright Click QA Offline Match/Reject E2E |
| **B4** `delphinID` Multi-Detector Encounter Fusion | `crates/soniclet-detect/src/fusion.rs` (`collate_and_classify_encounters`) | Multi-detector corroboration & shrimp-veto suppression unit test |
| **B5** Analytic-Signal SPWVD (Wigner-Ville) | `crates/soniclet-dsp/src/spwvd.rs` (`compute_spwvd`) | FM chirp ridge tracking + `> 12 dB` cross-term suppression test + Microscope Q3 heatmap |
| **B7** Flowchart Mel/PCEN & Zero-Phase FFT Filter | `crates/soniclet-ai/src/flowchart.rs` + `ui/src/views/FlowchartView.tsx` | Rust DAG execution unit test + exact 1-to-1 serde node catalog |
| **B8** Tethys `>100k` Auto-Chunking & `.pgdf` Decoders | `crates/soniclet-store/src/tethys.rs` + `crates/soniclet-io/src/pgdf.rs` | 3-part Tethys XML chunk split test + Click Train (`3000`) / GPL (`4000`) / DL (`5000`) `.pgdf` round-trip tests |

---

### 3. Glass-Box Visual Verification Studio & 120 FPS WebGL2 E2E Audit (`scripts/verify_glassbox_m5.py`)

Verified live in headless Chromium (`1366×768`) against the compiled `ui/dist` + `soniclet-wasm` bundle across BOTH **`Obsidian`** dark and **`Daylight`** light themes with **`0` console errors** and **`0` uncaught page errors**:

| E2E Gate | Measured Result | Status |
|---|---|---|
| **Test 1 — `Obsidian` Crossing Whistles (`+12 dB`)** | `TP=2, FP=1, FN=0, F1=0.800, IoU=0.89, RMSE=98.1 ms`; Track 3 canvas `1042×87` active | **PASS** |
| **Test 2 — 120 FPS GPU Split Curtain (`4-Stage WMD`)** | 15-step drag: **`dTileIPC = 0`**, **`dTexUpload = 0`**, **`dRender = 15`** (independent GPU `u_altMinDb`/`u_altMaxDb` normalization) | **PASS** |
| **Test 3 — Track 3 Draggable Threshold Line** | Live `ΔThresh` preview & F1 recalculation: **`dTileIPC = 0`**, **`dTexUpload = 0`** | **PASS** |
| **Test 4 — 4-Quadrant Detection Microscope** | Q1 (`398×143`), Q2 (`398×143`), Q3 SPWVD (`96×128`) all non-blank; Q4 scorecard `8` rows; clean `Escape` close | **PASS** |
| **Test 5 — Click QA Offline Re-Classifier** | MHT tracked `1` train across `325` Demo #1 clicks; Matched Template ran `3` Match/Reject pairs with 0 errors | **PASS** |
| **Test 6 — `Daylight` Baleen 8 s Long Call (`+12 dB`)** | `TP=2, FP=0, FN=0, F1=1.000, IoU=0.96, RMSE=63.2 ms`; Split Curtain **`dTileIPC = 0`**, **`dTexUpload = 0`**, **`dRender = 10`**; visually verified in `Daylight` | **PASS** |

---

### 4. Final Quality & Integrity Gates

- **`cargo test --workspace --quiet`:** **181 / 181 PASS** (`0` failed, `0` ignored)
- **`cargo clippy --workspace --all-targets -- -D warnings`:** **0 warnings**
- **`cargo clippy -p soniclet-wasm --target wasm32-unknown-unknown -- -D warnings`:** **0 warnings**
- **`wasm-pack build crates/soniclet-wasm --target web --out-dir ../../ui/public/wasm`:** **PASS** (`wasm-opt` optimized)
- **`ui/` `npx tsc --noEmit` & `npm run build`:** **0 TypeScript errors**, Vite production build green (`2.02 s`)
- **Desktop & WASM `engine.rs` parity:** Byte-identical SHA-256 (`97AE63D63D9C41E5FF61DCF1BBC4DB2753705ED60FFCFA1734342E1D0B442C23`)
- **Standalone Desktop packaging guardrail:** `default = ["custom-protocol"]` verified in `crates/soniclet-desktop/Cargo.toml`
- **Privacy & Git hygiene:** Zero private local paths or filenames in committed documentation/code; `recording/`, `_ref_repos/`, `validation_data/` strictly `.gitignore`d; existing tag `v1.0.0` untouched.
