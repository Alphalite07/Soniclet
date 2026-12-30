# Soniclet v1.0.0 (2027) — Full-System Real-World Robustness, False-Positive & Saturation Audit

**Software:** Soniclet v1.0.0 (2027)  
**Author:** Anbu Saravanan · ORCID `0009-0009-1770-7700` · Zenodo DOI `10.5281/zenodo.25562296`  
**Audit Scope:** Full 11-crate Rust DSP/Detection/AI/IO/Store core, Desktop & WASM `engine.rs`, `soniclet-cli`, and React 19 + WebGL2 Studio UI  
**Baseline Commit:** `85b7b0d` (clean 181/181 Rust tests, 0 clippy warnings, 6/6 Playwright Glass-Box E2E)

---

## 1. Phase 0 Smoking-Gun Forensics — Reproducing the 352,145 SPICE Saturation

Running `soniclet-cli detect --full-file` against a real 30-minute (`1798.95 s`), 96 kHz coastal reef SoundTrap recording immediately reproduced the exact real-world failure mode reported in the field:

| CLI Command (Real 30-min 96 kHz Coastal Reef Recording) | Total Detections | Mean Rate (det/s) | Mean Spacing (ms) | Wall Time |
|---|---:|---:|---:|---:|
| `--mode spice --full-file` (shrimp veto OFF) | **342,008** | 190.1 | 5.26 | 30.2 s |
| `--mode spice --full-file --shrimp-veto` (shrimp veto **ON**) | **352,089** | 195.7 | 5.11 | 43.4 s |
| `--mode click_classifier --full-file` (Delphinid) | **56,427** | 31.4 | 31.9 | 8.5 s |

Two shocking forensic facts stand out immediately:
1. Enabling `--shrimp-veto` **increased** SPICE detections from `342,008` to `352,089` (matching the reported `352,145` within `0.016%`, sitting at `~97.8%` of a `5 ms` lockout ceiling).
2. `click_classifier` labeled `56,427` coastal snapping-shrimp snaps/noise impulses as `Delphinid_Click`.

### The 3 Interlocking Mathematical Root Causes

#### Root Cause 1 — `crates/soniclet-detect/src/spice.rs:562-580` (`run_spice_batch_detector`)
- **Silent threshold override & low `5σ` floor:** In `SnrDb` mode (`use_snr_mode == true`), line 577 computes:
  `ct = rms_noise * lin_ratio.max(5.0)`
  Because `20 · log₁₀(5.0) = 13.98 dB`, every user setting below `14 dB` (including the UI default `8.0 dB` in `ui/src/views/WorkspaceView.tsx:417`) is silently overridden to a fixed `5σ` threshold. At `96 kHz` (`1.73 × 10⁸` samples per 30 min), a `5σ` Gaussian tail alone leaks ~100 false triggers per 30 min, and on coastal reefs it fires on every snapping-shrimp impulse and reverberation tail (`merge_thr_us = 100 µs`, `rm_echos = false` in `crates/soniclet-desktop/src/engine.rs:3258`).
- **Noise-floor collapse under `--shrimp-veto` (`342,008 → 352,089`):** Line 574 estimates `med_e = samp_e[samp_e.len() / 2]` over all samples including `-40 dB` (`0.01×`) muted blocks produced by `veto.rs`. When `veto.rs` blanks 30–45% of 2 ms blocks to near-zero, the 50th percentile `med_e` collapses downward by `2×–10×`, lowering `rms_noise` and making SPICE trigger on **more** residual shrimp tails and noise peaks than without veto.
- **Uncapped `DbPp` ambient saturation:** When `use_snr_mode == false` (calibrated `.tf` / `SensorChain` or uncalibrated `db_pp_threshold ≤ 100`), line 567 sets `ct` strictly from absolute `dBpp` with **zero relative-SNR floor above ambient noise**. Whenever coastal ambient noise exceeds `db_pp_threshold`, SPICE saturates every lockout slot.

#### Root Cause 2 — `crates/soniclet-detect/src/spice.rs:1166-1230` (`run_spice_click_detector`)
- Used by `click_classifier`, `beaked`, `nbhf`, `cti`, `chinese_whispers`, `click_template`, `sperm_ipi`, and `Flowchart`.
- Lines 1166–1199 estimate `sigma_amp = (q25_amp - q10_amp) / 0.6071` under the mathematically invalid assumption that non-negative, right-skewed `√|TKEO|` follows a symmetric Gaussian distribution (`z(0.25) - z(0.10) = 0.6071σ`).
- Because `q10` and `q25` of `√|TKEO|` cluster tightly near `0`, `thresh_amp` collapses down to the fallback floor `median_amp * 2.8` (`~8.9 dB`) even when `tkeo_mad_multiplier = 8..12`.
- At `96 kHz` (`480` samples per `5 ms` `min_ici_ms` lockout slot), stationary white Gaussian noise alone exceeds `thresh_amp` with probability `~99.9%` per 5 ms slot (`~195 det/s`, `~352,000` FPs/30 min), flooding `classify_clicks_pamguard` and generating `56,427` false `Delphinid_Click` labels.

#### Root Cause 3 — `crates/soniclet-detect/src/veto.rs:176,250-355` (`detect_and_mask_impulses`)
- **Dense-reef median/MAD self-masking:** Lines 254–258 compute `med` (50th percentile) and `MAD` over `2.0 ms` blocks (`500` blocks/s). On dense coastal reefs (`150–400 snaps/s`), `40–70%` of 2 ms blocks contain a shrimp snap, inflating `med` and `MAD` by `10×–30×` so `hf_thresh = med + 6.0 * mad` **self-masks the shrimp veto itself**.
- **Destructive `-40 dB` silence holes:** Line 344 attenuates flagged blocks to `0.01×` amplitude (`-40 dB`), creating near-zero gaps that poison downstream median noise-floor estimators (`spice.rs`, `pamguard.rs`, `bled.rs`) and induce ringing in downstream IIR filters.
- **Missing non-finite guard:** Line 176 passes raw samples directly into biquad filters without sanitizing `NaN`/`Inf`, allowing a single corrupt sample to poison the entire buffer.

---

## 2. Exhaustive 7-Category Codebase Audit Findings

### Category 1 — All 25+ Detectors & PAMGuard Engines
| ID | File : Line | Defect | Impact |
|---|---|---|---|
| D1 | `crates/soniclet-detect/src/spice.rs:562-580` | `run_spice_batch_detector`: `lin_ratio.max(5.0)` overrides `<14 dB`, `med_e` collapses on muted veto gaps, `DbPp` lacks relative-SNR guard, missing `NaN`/`Inf` guard | 342k–352k FPs on coastal reefs; ambient saturation in calibrated `DbPp` mode |
| D2 | `crates/soniclet-detect/src/spice.rs:1166-1230` | `run_spice_click_detector`: Gaussian `(q25-q10)/0.6071` applied to non-negative `√\|TKEO\|` collapses threshold to `~2.8× median` | ~195 det/s saturation even on stationary white Gaussian noise |
| D3 | `crates/soniclet-detect/src/veto.rs:176,250-355` | 2 ms median+MAD self-masks at `150–400 snaps/s`; `-40 dB` blanking poisons downstream medians; missing `NaN`/`Inf` guard | Shrimp veto leaks dense choruses and worsens downstream SPICE FPs |
| D4 | `crates/soniclet-detect/src/pamguard.rs:73,163` | `Delphinid` click preset checks only `P(15–80 kHz)/P(1–10 kHz) ≥ 3 dB` without LF cavitation-anchor / duration discrimination | `56,427` false `Delphinid_Click` detections on coastal snapping shrimp |
| D5 | `crates/soniclet-detect/src/nonlinear.rs:224,310,602,680` | Hardcoded absolute `-58/-55/-50 dBFS` and `env_max < 1e-3` thresholds | Breaks scale invariance: blind to quiet (`0.001×`) calls, noisy on loud (`-18 dBFS`) noise |
| D6 | `crates/soniclet-desktop/src/engine.rs:4134-4163` (+ `soniclet-wasm`, `soniclet-cli`) | `xcorr` auto-template mode extracts peak-energy patch from noise and self-correlates to `1.000` | Guaranteed false positive on stationary Gaussian noise |
| D7 | `crates/soniclet-desktop/src/engine.rs:3443-3485` (+ `soniclet-wasm`, `soniclet-cli`) | `click_template` self-matches highest-SNR candidate without noise-floor SNR gate | Self-match FPs whenever candidate click stream contains noise/shrimp |
| D8 | `crates/soniclet-detect/src/airgun.rs:53`, `fish.rs:62,75`, `sperm_ipi.rs:64`, `fin_whale.rs:54`, `pamguard.rs` (`run_gpl_detector`, `run_right_whale_upsweep_detector`) | Missing `NaN`/`Inf` input sanitization and/or silent low-frequency clamping when `low_freq_hz ≥ Nyquist` | `NaN` propagation into detections or silent cross-band false triggers on low-SR files |

### Category 2 — Classifiers & AI Studio
| ID | File : Line | Defect | Impact |
|---|---|---|---|
| C1 | `crates/soniclet-detect/src/rocca.rs:425` | `predict_whistle` always outputs a closed-world dolphin species even on extreme OOD noise/shrimp contours | Hallucinates high-confidence species labels on non-whistle contours |
| C2 | `crates/soniclet-ai/src/agile.rs:71`, `cnn.rs:189` | Closed-world `softmax` without calibrated OOD / silence / low-margin confidence guard helper | Overconfident predictions on out-of-distribution silence or broadband noise |

### Category 3 — All 5 Localizers
| ID | File : Line | Defect | Impact |
|---|---|---|---|
| L1 | `crates/soniclet-detect/src/localize.rs:47` | `localize_2d_tdoa` does not check `hydrophone_xy` for `NaN`/`Inf` and does not reject physically impossible TDOAs (`\|dtᵢ\| > ‖hᵢ - h₀‖ / c`) | Returns non-finite or bogus far-field coordinates on impossible TDOAs |
| L2 | `crates/soniclet-detect/src/localize.rs:593` | `localize_3d_tdoa_with_uncertainty` does not check physically impossible TDOAs (`\|dtᵢ\| > ‖hᵢ - h₀‖ / c`) | Converges to unphysical boundary points without impossible-TDOA rejection/warning |
| L3 | `crates/soniclet-detect/src/pamguard.rs:1330,1415` | `estimate_tdoa_bearing_gcc_phat` & `estimate_tdoa_bearing` lack `NaN`/`Inf` sample guards and accept near-zero coherence noise peaks | Emits `Some(NaN)` or arbitrary bearings on corrupt/uncorrelated noise |

### Category 4 — DSP, Spectral, Calibration & Playback
| ID | File : Line | Defect | Impact |
|---|---|---|---|
| S1 | `crates/soniclet-dsp/src/denoise.rs:67` | `spectral_gate_wiener` feeds raw samples into FFT without `NaN`/`Inf` sanitization | Single corrupt sample turns entire denoised STFT frame to `NaN` |
| S2 | `crates/soniclet-core/src/units.rs:170` | `.tf` parser accepts negative frequency rows (`f < 0`) | Physically invalid negative frequencies can skew linear extrapolation |
| S3 | `crates/soniclet-desktop/src/engine.rs:4447` | `compute_soundscape_and_diel` caps span to `60.0 s` without streaming or transparency note | Multi-hour files only summarize first 60 s in Soundscape panel |
| S4 | `crates/soniclet-audio/src/lib.rs:212` | Streaming boxcar downsampler (`avg_window`) has first-sidelobe attenuation of only `-13 dB` on ultrasonic recordings | High-frequency aliasing bleed during fast ultrasonic playback |

### Category 5 — Long-File Scalability (30–120 min, 50k–350k Detections) & Export Safety
| ID | File : Line | Defect | Impact |
|---|---|---|---|
| P1 | `crates/soniclet-detect/src/click_train.rs:285-350` | `run_mht_click_train_detector` never retires expired `OpenTrain` entries from `hyp.trains` | Catastrophic `O(N²)` CPU & RAM blowup on 10k–100k clicks |
| P2 | `crates/soniclet-detect/src/fusion.rs:78-84` | `collate_and_classify_encounters` scans all `contacts` per sliding window (`O(W · N)`) | Multi-hundred-million ops on 2-hour dense contact logs |
| P3 | `crates/soniclet-store/src/tpws.rs:64` | `append_double_matrix` casts `(col_major.len() * 8) as u32` without overflow check | Silent `u32` truncation / corrupt MAT-v5 header on huge click tables |
| P4 | `ui/src/components/GlassBoxPanel.tsx:51` | `computeEventDiff` uses nested `O(H · G)` loop over all hits and ground truth | UI stall when comparing 20k hits against dense reference tables |

### Category 6 — Flowchart DAG & Batch Processing
| ID | File : Line | Defect | Impact |
|---|---|---|---|
| F1 | `crates/soniclet-ai/src/flowchart.rs:490,509,552` | `BandpassFilter` silently clamps `low_hz ≥ Nyquist`; `Spectrogram` hardcodes `RawAdcCounts(16)`; `SpiceClick` lacks Nyquist block guard | Silent cross-band filtering or wrong dB reference inside DAG pipelines |

### Category 7 — Runtime Sanity & Saturation Guard Architecture (New)
Add a first-class Rust runtime diagnostic layer attached to `DetectorTelemetryBundle` (and serialized across Desktop Tauri IPC, `soniclet-wasm`, `soniclet-cli --json`, WorkspaceView, and GlassBoxPanel):

```rust
pub enum SanitySeverity { Info, Warn, Critical }

pub struct SanityWarning {
    pub code: String,              // e.g. "SATURATION_LOCKOUT", "SHRIMP_DOMINATED", "UNCALIBRATED_DBPP", "CLIPPING_HIGH", "OOD_CLASSIFICATION"
    pub severity: SanitySeverity,
    pub title: String,
    pub detail: String,
    pub suggested_action: String,  // e.g. "Enable Snapping-Shrimp Veto", "Switch to Relative SNR Mode", "Raise Threshold +4 dB"
    pub action_param: Option<String>,
}

pub struct DetectorSanityReport {
    pub detections_per_sec: f64,
    pub peak_rate_per_sec: f64,
    pub lockout_saturation_pct: f64,
    pub clipping_pct: f64,
    pub is_calibrated: bool,
    pub median_snr_db: f64,
    pub p10_snr_db: f64,
    pub veto_rate_pct: f64,
    pub warnings: Vec<SanityWarning>,
}
```

Trigger conditions:
- **Critical (`SATURATION_LOCKOUT`)**: `lockout_saturation_pct ≥ 40%` or `detections_per_sec ≥ 50.0` for click detectors (or `≥ 5.0` for tonal detectors).
- **Warn (`SHRIMP_DOMINATED`)**: `veto_rate_pct ≥ 25%` or high coastal snap rate with shrimp veto OFF.
- **Warn (`UNCALIBRATED_DBPP`)**: `is_calibrated == false` while an absolute `dBpp` mode was requested.
- **Warn (`CLIPPING_HIGH`)**: `clipping_pct ≥ 0.5%`.
- **Info/Warn (`LOW_SNR_MARGIN`)**: `p10_snr_db < 3.0 dB` with high detection volume.

#### Root Cause 4 — Non-Stationary Global Median Threshold in SPICE (`spice.rs:568-580` & `1166-1230`)
- Discovered during the Phase 2 Hostile Ocean Gauntlet (`H0_4_Vessel`): a smooth modulated vessel passage (`+8 dB` broadband cavitation swell with 12 Hz propeller blade-rate AM) caused **`1,383` SPICE batch clicks** and **`250` SPICE TKEO clicks** in just **8 seconds** (`173 det/s`)!
- Both `run_spice_batch_detector` and `run_spice_click_detector` compute a **single global noise floor across the entire 8–15 s chunk**. Whenever ambient broadband vessel/surf noise rises temporarily above the chunk median, continuous stationary cavitation sits permanently above the global threshold and fires on every click slot. Switching to a **local sliding noise floor** (`~0.25–0.50 s` local median/RMS floor) eliminates non-stationary vessel cavitation click floods completely.

---

## 3. BEFORE-Fix Baseline Results (Phase 2 Hostile Real-World Gauntlet)

Executed `cargo test --package soniclet-detect --test realworld_hostile_gauntlet -- --nocapture` against untouched baseline `85b7b0d` (`soniclet-detect --lib`: `43/43` PASS; Hostile Gauntlet: **`0/7` PASS, `7/7` FAILED** in `3.37 s`):

| Gauntlet Test | Status (BEFORE) | Exact Measured Failure Numbers | Confirmed Root Cause(s) |
|---|---|---|---|
| `gauntlet_h0_stationary_gaussian_and_scale_invariance` | **FAIL** | `spice_batch(8 dB) = [1, 1, 1, 0]`, `spice_batch(12 dB) = [1, 1, 1, 0]` across `[0.001×, 0.01×, 0.1×, 1.0×]`; `whistle = [1, 1, 1, 1]` | `5σ` floor leaks Gaussian tail FPs & `1.0×` scale clipped at `0.98` (breaks scale invariance); 1 false whistle contour on 10 s white noise |
| `gauntlet_h0_colored_ocean_and_vessel_noise` | **FAIL** | `H0_4_Vessel` (8 s): **`spice_batch = 1,383`** (`173 det/s`), **`spice_click = 250`** (`31 det/s`), `gpl = 2`, `whistle = 1` | Single global chunk median floor saturates during smooth vessel cavitation swell (Root Cause 4) |
| `gauntlet_h0_dense_coastal_shrimp_chorus_and_joint_roc` | **FAIL** | `1,100` shrimp snaps: `veto_blanked = 548 (49.8%)`; **`spice_raw = 677 → spice_vetoed = 4,592` (`-578.3%` — 6.8× WORSE!)**; `delph_preserved = 2/20 (10.0%)`; `delph_fp_after_veto = 14` | Dense-reef median/MAD self-masking + `-40 dB` silence holes collapsing SPICE `med_e` + 2 ms block overlap blanking embedded dolphin clicks (Root Causes 1 & 3) |
| `gauntlet_h0_pathological_edge_inputs_and_dbpp_saturation` | **FAIL** | `NaN` poison: **`veto_nans = 4`**, **`denoise_nans = 4,607`**; **`H0_10_DbPp_loud_ambient_hits = 43` in 1 s** (`2,580 det/min`) | Missing `NaN`/`Inf` sanitization in `veto.rs` & `denoise.rs`; missing relative-SNR guard in calibrated `DbPp` mode |
| `gauntlet_multirate_sweep_and_chunk_stitching` | **FAIL** | `FishChorus` returned **`1` hit above Nyquist** at both `sr = 8 kHz` and `sr = 16 kHz` (requested `10–40 kHz`) | Silent out-of-band frequency clamping in `fish.rs:75` |
| `gauntlet_scalability_o_n_mht_and_fusion` | **FAIL** | MHT: `400` clicks = `2.2 ms` → `2,000` clicks = `46.2 ms` (**ratio = `20.90×` for `5×` input → `O(N²)`**); Fusion 50k contacts / 2 h = **`518.5 ms`** | Expired `OpenTrain`s never retired in `click_train.rs`; linear `O(W·N)` window scan in `fusion.rs` |
| `gauntlet_localizer_and_classifier_adversarial` | **FAIL** | `loc2_nan_is_none = false`, `loc2_imp_ok = false`, `loc3_imp_ok = false`, `brg_xcorr_nan = false`; ROCCA OOD contour hallucinated **`'Tursiops_truncatus'`** (`rejected = false`) | Missing NaN/impossible-TDOA guards in `localize.rs` & `pamguard.rs`; closed-world `predict_whistle` in `rocca.rs` |

---

## 4. AFTER-Fix Verification Matrix (Phase 4 Final Gate)

### 4.1 Real 30-Minute (1798.95 s) 96 kHz Coastal Reef SoundTrap Recording (BEFORE vs AFTER)

Executed `soniclet-cli detect` in release mode across all 119 bounded O(1)-RAM chunks (`0.00–1798.95 s`) on the same real 30-minute tropical coastal snapping-shrimp reef recording:

| CLI Command (Real 30-min 96 kHz Coastal Reef Recording) | BEFORE Count (Rate) | AFTER Count (Rate) | Delta | Wall Time | Runtime Sanity Guard Telemetry |
|---|---:|---:|---:|---:|---|
| `--mode spice --full-file` (shrimp veto OFF) | `342,008` (`190.1 det/s`) | **`201,513`** (`112.0 det/s`) | **−41.1%** | 21.7 s | `[SANITY Critical] SATURATION_LOCKOUT (56% lockout) → Enable Snapping-Shrimp Veto` |
| `--mode spice --full-file --shrimp-veto` (shrimp veto ON) | `352,089` (`195.7 det/s`, **+10,081 worse**) | **`81,857`** (`45.5 det/s`, **−59.4% vs raw**) | **−76.8%** | 41.4 s | `SATURATION_LOCKOUT` **CLEARED**; `[SANITY Warn] SHRIMP_DOMINATED (81% vetoed) → Raise Threshold +4 dB` |
| `--mode click_classifier --full-file` (Delphinid, RAW) | `56,427` (`31.4 det/s`) | **`9,892`** (`5.5 det/s`) | **−82.5%** | 7.3 s | Below saturation ceiling |
| `--mode click_classifier --full-file --shrimp-veto` | — | **`9,745`** (`5.4 det/s`, monotonic `≤ raw`) | **−82.7%** | 23.3 s | `[SANITY Warn] SHRIMP_DOMINATED (97% vetoed) → Raise Threshold +4 dB` |
| `--mode whistle --start-sec 0 --end-sec 120` | — | **`0`** (`0.00 det/s`) | Zero reef FP | 0.9 s | Clean diagnostic note (peak / RMS dBFS) |
| `--mode beaked --shrimp-veto --start-sec 0 --end-sec 120` | — | **`3`** (`0.025 det/s`) | High specificity | 1.7 s | `[SANITY Warn] SHRIMP_DOMINATED (100% vetoed)` |

Key scientific proof: switching click detectors (`SPICE`, `click_classifier`, `beaked`, `nbhf`, `click_template`, `cti`, `chinese_whispers`) to monotonic timestamp-interval vetoing (`VetoResult::blanked_intervals_sec` + `time_overlaps_veto_intervals`) eliminated the adaptive noise-floor depression paradox completely: `--shrimp-veto` now strictly guarantees `N_vetoed ≤ N_raw` and dropped full-file coastal reef SPICE detections by **−59.4%** vs raw (**−76.8%** vs baseline `352,089`), clearing `SATURATION_LOCKOUT` outright.

---

### 4.2 Phase 2 Hostile Real-World Gauntlet (`crates/soniclet-detect/tests/realworld_hostile_gauntlet.rs`: `0/7` → `7/7` PASS)

| Gauntlet Test | BEFORE | AFTER | Exact Measured AFTER Numbers |
|---|---|---|---|
| `gauntlet_h0_stationary_gaussian_and_scale_invariance` | FAIL | **PASS** | `spice_batch(8 dB) = [0, 0, 0, 0]`, `spice_batch(12 dB) = [0, 0, 0, 0]`, `spice_click = [0, 0, 0, 0]`, `whistle = [0, 0, 0, 0]`, `nlp = [0, 0, 0, 0]`, `bled / gpl / airgun / fish / vad / right_whale = [0, 0, 0, 0]`, `sperm / fin / ship / xcorr = 0` across `[0.001×, 0.01×, 0.1×, 1.0×]` |
| `gauntlet_h0_colored_ocean_and_vessel_noise` | FAIL | **PASS** | `H0_2_Colored`: `0` FPs across all detectors; `H0_4_Vessel` (8 s modulated cavitation): `spice_batch`: `1,383 → 0`, `spice_click`: `250 → 0`, `whistle`: `1 → 0`, `beaked / rw / airgun / nlp = 0`, `gpl = 2` |
| `gauntlet_h0_dense_coastal_shrimp_chorus_and_joint_roc` | FAIL | **PASS** | `1,100` shrimp snaps @ 96 kHz: `veto_blanked = 826 (75.1%)`; `spice_raw = 677 → spice_vetoed = 48` (**92.9% reduction**); `beaked_fp = 0`, `delphinid_fp_after_veto = 0`; Joint `H1+Clutter`: **`delph_preserved = 20/20 (100.0%)`**, `spice_vetoed_recovered = 16/20 (80.0%)` |
| `gauntlet_h0_pathological_edge_inputs_and_dbpp_saturation` | FAIL | **PASS** | `sil = 0`, `dc = 0`, `dither = 0`, `glitch = 1`, `clipped = 0`; `NaN` poison: `veto_nans = 0`, `denoise_nans = 0`, all detector hits = `0`; `H0_10_DbPp_loud_ambient_hits`: `43 → 0` |
| `gauntlet_multirate_sweep_and_chunk_stitching` | FAIL | **PASS** | `8–384 kHz` multi-rate sweep `issues = []` (`FishChorus` Nyquist guard fixed); chunk seam stitching `single_pass = 1`, `stitched_chunks = 1` |
| `gauntlet_scalability_o_n_mht_and_fusion` | FAIL | **PASS** | MHT `400` clicks = `1.0 ms` → `2,000` clicks = `6.2 ms` (**ratio `6.09×` for `5×` input**, down from `46.2 ms` / `20.90×` `O(N²)`); Fusion `50k` contacts / 2 h = **`33.7 ms`** (down from `518.5 ms`, **15.4× faster**) |
| `gauntlet_localizer_and_classifier_adversarial` | FAIL | **PASS** | `loc2_nan_is_none = true`, `loc2_imp_ok = true`, `loc3_imp_ok = true`, `brg_xcorr_nan = true`, `brg_gcc_nan = true`; ROCCA OOD contour returns **`"Unknown_OOD"`** (`rejected = true`); NLP subharmonics scale-invariant (`0.2×` = `2`, `0.002×` = `2`) |

---

### 4.3 Golden Physics Benchmark Preservation (`crates/soniclet-detect/tests/golden_physics_benchmark.rs`)

| Physics Pillar | Metric | Measured AFTER Value |
|---|---|---|
| Spectral & Calibration | Parseval Welch PSD Error (1 kHz sine) | `5.665810e-11 dB` |
| Spectral & Calibration | HMS 435 Hz Seam Double-Count / Kurtosis Bias | `+0.0000 dB` / `+0.004` |
| SPICE Batch Clicks | `48 / 96 / 192 kHz` (120 µs clicks) | **`F1 = 1.000`** (`10/0/0`, Timing RMSE `0.033–0.043 ms`) |
| Snapping-Shrimp Veto | 300 kHz Reject / Precursor / 48 kHz Delphinid / 300 kHz NBHF | **`100.0%` / `100.0%` / `100.0%` / `100.0%`** |
| Sperm Whale IPI | Clean Adult / Drifting Surface Echo / Calf 1.8 ms | `0.0006 ms` / `0.0009 ms` / `0.0026 ms` |
| Crossing Dolphin Whistles | `+0 / +6 / +12 / +20 dB` SNR (X-crossing + 2nd harmonic) | **`F1 = 1.000`** across all 4 SNRs (`+0 dB` RMSE improved `16.1 Hz → 2.7 Hz`) |
| Baleen 8 s Long Call & Right Whale | `+0 / +6 / +12 dB` BLED / VAD / GPL / Right Whale | **`F1 = 1.000`** across all 4 detectors & SNRs |
| 2D/3D TDOA, Beamformer & TMA | 4-Hyd 3D Dual-Root / 2D Triangle / Stereo Bearing / TMA | `0.00 m` / `0.0000 m` / `0.21°` / `3.27 m` |

---

### 4.4 Milestone 3 UI Runtime Sanity Guard & 120 FPS WebGL2 E2E (`scripts/verify_glassbox_m5.py`: `7/7` PASS)

Executed against compiled production `ui/dist` + release `soniclet-wasm` (`0` console errors, `0` page errors):

| E2E Gate | Result | Measured Proof |
|---|---|---|
| Test 1 — Obsidian Glass-Box Crossing Whistles (`+12 dB`) | **PASS** | `TP = 2, FP = 0, FN = 0, F1 = 1.000, IoU = 0.90`; Track 3 canvas active |
| Test 2 — 120 FPS WebGL2 Split Curtain (`4-Stage WMD`) | **PASS** | `dTileIPC = 0`, `dTexUpload = 0`, `dRender = 15` |
| Test 3 — 0-IPC Draggable Track 3 Threshold Line | **PASS** | `dTileIPC = 0`, `dTexUpload = 0`, live `ΔThresh` preview confirmed |
| Test 4 — 4-Quadrant Detection Microscope | **PASS** | `3/3` non-blank canvases (`span = 150.7 / 150.7 / 230.3`), `8` scorecard rows |
| Test 5 — Click QA Offline Re-Classifier (Real 96 kHz Clicks) | **PASS** | `MHT tracked 2 click train(s) across 27 clicks` + `Offline Matched Template` |
| Test 6 — Daylight Light Mode (`baleen_sweep_shipping`, `+12 dB`) | **PASS** | `TP = 2, FP = 0, FN = 0, F1 = 1.000, IoU = 0.96`; `dTileIPC = 0`, `dTexUpload = 0`, `dRender = 10` |
| Test 7 — Runtime Sanity Guard Banner + 1-Click Action | **PASS** | Real WASM emitted `SHRIMP_DOMINATED (68% impulses vetoed)` → clicked `sanity-action-raise_threshold_4db` → threshold raised `8.0 → 12.0 dB` and re-ran cleanly |

---

### 4.5 Final Workspace Build, Lint & Invariant Gates

- **`cargo test --workspace`:** 100% PASS (including `43/43` `soniclet-detect` unit tests, `7/7` `realworld_hostile_gauntlet`, `golden_physics_benchmark`, `16/16` `soniclet-wasm`, `14/14` `torture_and_parity`).
- **`cargo clippy --workspace --all-targets -- -D warnings`:** 0 warnings.
- **`cargo clippy --target wasm32-unknown-unknown --package soniclet-wasm -- -D warnings`:** 0 warnings.
- **Desktop ↔ WASM `engine.rs` Byte-Identity (SHA-256):** `6E50DBA9F2910845D5B4BEE710404BBECD34E7338E8C5BA5F0997E0106EFA527` (identical).
- **`wasm-pack build --release` + `tsc --noEmit` + `vite build`:** 0 errors.
- **Invariants:** `Soniclet v1.0.0 (2027)`, Author `Anbu Saravanan`, ORCID `0009-0009-1770-7700`, Zenodo DOI `10.5281/zenodo.25562296`, `default = ["custom-protocol"]` preserved, zero private filenames/local paths in committed files, and Git tag `v1.0.0` untouched.
