# Soniclet v1.0.0 (2027) — Visual Truth, Pixel-to-Physics Registration & Cross-Surface Verification Dossier

- **Software:** Soniclet `v1.0.0` (2027)
- **Author:** Anbu Saravanan · ORCID [`0009-0009-1770-7700`](https://orcid.org/0009-0009-1770-7700)
- **Archival DOI:** [`10.5281/zenodo.25562296`](https://doi.org/10.5281/zenodo.25562296)
- **Verification Harness:** `scripts/verify_visual_truth.py --strict`, `scripts/verify_glassbox_m5.py`, `cargo test --workspace` (**198/198** passing)
- **Data Policy:** All pixel-registration benchmarks, screenshots, and parity tests in this report use strictly deterministic pure-Rust synthetic proof scenes and public bundled demo recordings.

---

## 1. Executive Summary

Backend numerical tests prove DSP equations hold in memory; this dossier proves **perceptual, pixel-level, cross-surface, and round-trip fidelity** end to end across the rendered WebGL2 spectrogram, synced Glass-Box tracks, 4-Quadrant Detection Microscope, Localization Studio, all 4 Studio Themes, Desktop Tauri, `soniclet-wasm`, `soniclet-cli`, and the Flowchart DAG.

An automated headless Chromium visual audit (`scripts/verify_visual_truth.py`) captured **28 high-resolution screenshots** across all 14 Workspace submodes, all 10 top-level views, HiDPI (`device_scale_factor = 2.0`), and all 4 Studio Themes (`Obsidian`, `Ocean`, `Daylight`, `Night`). Every baseline screenshot was inspected both programmatically (direct WebGL2 + 2D overlay pixel readback) and visually, exposing **14 visual, coordinate, physics, and UX defects (V1–V14)**. Every defect was fixed at the root cause, verified with `--strict` automated tolerances, and visually re-audited across all 28 screenshots.

---

## 2. Pixel-to-Physics Registration & Visual Defect Ledger (BEFORE → AFTER)

| ID | Subsystem / Check | Baseline (BEFORE) | Root Cause | Verified Result (AFTER) | Status |
|---|---|---|---|---|---|
| **V1** | Glass-Box Track 1–4 Horizontal Gutters (`Spectrogram` / `Waveform` / `Decision` / `Physics`) | Track 3 & 4 plot rect offset `+8.25 px` left, `-9.00 px` right vs Track 1 | Root `html` font-size (`13 px`) scales `rem` gutters (`w-11`/`w-12`) to `35.75 px`/`39 px`, while Track 3 & 4 hardcoded `padL=44, padR=48` inside a full-width canvas | Exact 3-column flex gutters (`w-11` / `flex-1` / `w-12`) with `padL=0, padR=0` → **`0.00 px` left & `0.00 px` right mismatch across all 4 tracks** | **PASS** |
| **V2** | STFT Half-Window & Edge-Column Horizontal Registration (`Clicks Zoom` & `Baleen 8 s Call`) | Click zoom `dx = +10.60 px`; Baleen onset `+13.75 px`, offset `-7.25 px` | Un-padded STFT wrote raw buffer `[t_start, t_end]` instead of OpenGL texel-edge bounds `[t_first - 0.5*dt, t_last + 0.5*dt]`; strided STFT lacked centered windows | Symmetric half-window reflection halo + exact texel-center bounds (`engine.rs`) → **Clicks zoom `dx = -0.28 px`; Baleen center shift `0.75 px` (onset `+5.75`, offset `-4.25` symmetric Hann width)** | **PASS** |
| **V3** | Mel-64 Spectrogram Y-Axis & Overlay Alignment | Whistle boxes offset `+288 / +198 / +187 px` from bright Mel ridges | `compute_mel_spectrogram` uses 64 Slaney triangular filters centered at `(m+1)/(n_mels+1)` in Mel space while renderer mapped Y linearly in Hz | Added `u_texYScale = 1` + exact Slaney inverse `(yNorm*(rows+1) - 0.5)/rows` in `SpectrogramWebGL.ts` and `yAxisScale="mel"` in `SpectrogramCanvas.tsx` → **`dy = +0.17 / -0.53 / -0.56 px` (median `0.53 px`)** | **PASS** |
| **V4** | Morlet Wavelet Scalogram Contrast & Log-Voice Axis | Entire scalogram clipped pure white (`contrastLum = 0.0`) under linear Hz Y-axis | Raw CWT `abs(W)^2` scaled by `s * fs` (+35–50 dB above STFT PSD); log-spaced voices drawn under linear axis; strided path triggered at `> 32k` frames | Normalized CWT dB by `-10*log10(sr)` + calibration offset, raised continuous CWT limit to `262,144` frames, wired `yAxisScale="log"` + auto-range → **Smooth continuous CWT, `dy = +1.38 / -1.31 / +1.47 px` (median `1.38 px`), `contrastLum = 47.8`** | **PASS** |
| **V5** | Calibrated Amplitude Unit Labels (`dBFS` vs `dB re 1 µPa²/Hz`) | Bare `dB` on Colorbar, hover readout pill, and Microscope Q2 | `calibration.enabled` unit label not propagated into canvas/modal | Wired `dbUnitLabel` across Colorbar, hover pill (`dBFS` / `µPa²/Hz`), and Microscope Q2 header & Y-axis | **PASS** |
| **V6** | Linear & Log-Freq Crossing Whistles + GPU Split Curtain | Linear `<= 0.5 px`; Log-Freq `08` still had Split Curtain open due to unscoped `Off` selector | Unscoped Playwright selector clicked HPSS `Off` instead of Glass-Box Curtain `Off` | Linear median **`0.28 px` (`F1 = 1.000`)**; Log-Freq X-crossing **`0.07 px`**, separated **`0.21 px`** (median `1.88 px`); Split Curtain **`dTileIPC = 0, dTexUpload = 0`** | **PASS** |
| **V7** | 3D Volumetric TDOA Confidence Ellipse & CRLB Readout | Top-down SVG showed only a point; omitted `sigma_xyz_m` and `condition_number` | Rust `Localize3dResult` already computed `sigma_xyz_m`, `condition_number`, `uncertainty_warning`, but UI omitted them | Rendered dashed emerald **95% CRLB confidence `<ellipse>`**, `±σx / ±σy / ±σz` card, `cond(HᵀH)`, and ill-conditioned geometry warning | **PASS** |
| **V8** | Sperm Whale Cepstral IPI Detection (`sperm_whale_ipi_echoes`) | **`TP = 0, FN = 7, F1 = 0.000`**; `14_microscope_sperm_ipi.png` skipped | `sperm_ipi.rs` LF/HF spectral check sliced `clk[0..256]` (pre-click background noise at `96 kHz` where `p0` starts at sample 600!), rejecting all valid clicks; `engine.rs` emitted 1 span instead of per-click hits | Centered LF/HF spectral window on click peak (`sperm_ipi.rs`), enforced `min_ici_ms = 25.0`, emitted per-click IPI hits → **`TP = 7, FP = 0, FN = 0, F1 = 1.000, IoU = 1.00, RMSE = 1.0 ms`** + Microscope Q1–Q4 verified | **PASS** |
| **V9** | Built-In 4-Hydrophone HARP TDOA Example | Red error banner: `Physically impossible TDOA` (`abs(-0.0724 s) > 0.0657 s`) | Hardcoded example TDOA violated acoustic baseline triangle inequality `norm(H4 - H1) / c` | Replaced with exact forward travel-time differences `[-0.043472, -0.051732, -0.062586]` for `(240, 180, -320) m` → **Residual `0.00 ms`, `0` errors** | **PASS** |
| **V10** | Detector Hz Input Clipping & Shrimp Veto Telemetry Overlay | `10000` clipped as `100`, `47040` as `4704`; Track 3 showed `Vetoed: 0` | Narrow `w-14`/`w-15` inputs; `shrimp_veto_intervals` not pushed into `telemetry.vetoed_candidates` | Widened inputs to `w-[68px] tabular-nums`; populated `VetoedCandidate` (`ShrimpCavitation`) in `engine.rs` → **`Vetoed: 21` + dashed amber `Veto:Shrimp` badges on Track 1** | **PASS** |
| **V11** | 4-Quadrant Detection Microscope (Q1–Q4) | Q3 SPWVD showed horizontal stripes across full width; Q1/Q2 labels collided; Q4 cut off at row 3.5; no TP/FP triage from Glass-Box | `DetectionMicroscopeModal.tsx` indexed `spwvd_db[srcRow * cols + col]` instead of `spwvd.rs`'s `col * rows + srcRow`; missing `selectionId` from Glass-Box | Fixed Q3 stride to `col * rows + srcRow` + added kHz/ms axes & peak crosshair; pill-backed auto-flipped Q1/Q2 callouts; right-clamped X ticks; compact Q4 shows **all 8/8 metrics** + `Verify TP (Y)` / `Reject FP (N)` / `Relabel` | **PASS** |
| **V12** | Synchronized `Compare A \| B` Channel Feedback | Secondary pane appeared dark on mono-active multi-channel files without explanation | Channel 2+ in some multi-channel files are silent (`-140 dBFS`) | Added `Ch A vs Ch B` / `Active vs Raw` mode toggle + automatic silent-channel indicator banner; verified live Ch 1 vs Ch 2 on 4-ch `multi_hydrophone_moving_whale` | **PASS** |
| **V13** | Live `f₀ / HNR` Pitch Contour Spikes | Vertical cyan streaks dropped to `0 Hz` across unvoiced/crossing frames | Loose voiced gate (`cmndf < 0.30`) + unbroken `lineTo` across jumps | Tightened YIN voiced gate (`cmndf < 0.22, r_norm > 0.45`), added 1-frame isolated glitch filter in `pitch.rs`, and broke canvas polyline across time gaps `> 80 ms` or frequency jumps `> 1.35×` | **PASS** |
| **V14** | Moving-Boat TMA Bearing Rays & Fisher Ellipse | Blue bearing rays pointed toward `L/R Mirror` instead of `Target` | `ClickQaView.tsx` hardcoded starboard `+bearing_deg`, ignoring `tmaResult.primary_side` | Driven by `tmaResult.primary_side`, added subtle mirror rays + **95% Fisher confidence `<ellipse>`**, exact turning-track example (`250, 220 m`), widened `w-[72px]` inputs → **Residual `0.00°`, rays converge directly on `Target`** | **PASS** |

---

## 3. Milestone 3 — Cross-Surface Parity, Export Round-Trip, Calibration & Live Self-Test Proofs

### 3.1 Four-Way Execution Surface Parity (`Desktop ↔ WASM ↔ CLI ↔ Flowchart DAG`)
- **Desktop ↔ WebAssembly Engine Sync:** Both `soniclet-desktop` and `soniclet-wasm` compile against the single-source-of-truth shared **`crates/soniclet-engine`** workspace crate (`24/24` engine unit tests, zero duplicated `engine.rs` files, enforced by `scripts/verify_repo_gates.py` Gate 1).
- **Engine ↔ Flowchart DAG Parity (`milestone3_engine_flowchart_tf_calibration_and_ultrasonic_playback`):** Running `whistle` (`2500–14000 Hz`, `SNR = 6 dB`, `NFFT = 1024`, `overlap = 50%`) on the Crossing Whistles synthetic scene via `SonicletEngine::run_detector` vs `SonicletEngine::run_flowchart` (`AudioInput -> Spectrogram -> WhistleMoan -> SelectionSink`) yields **1-to-1 identical detection counts (`2 == 2`)** and matching timestamps/frequencies.
- **CLI Binary ↔ Core Engine Parity (`milestone3_four_way_surface_parity_cli_matches_core_engine`):** Spawning the compiled `soniclet-cli detect --mode bled --low-hz 20 --high-hz 900 --snr-db 6 --json -` binary on a quantized 16-bit WAV of `baleen_sweep_and_long_call` matches `soniclet_detect::run_bled` 1-to-1 (`2 == 2` events, timestamps within `<= 0.15 s`).

### 3.2 Five-Format Export ↔ Re-Import Round-Trip Proof (`milestone3_export_reimport_roundtrip_all_five_formats`)
1. **Raven Pro TSV:** `export_raven_tsv` → `import_raven_tsv` preserves exact row count (`5/5`), begin/end times (`< 1e-3 s`), frequency bounds (`< 1 Hz`), and species labels.
2. **Soniclet Workspace (`.soniclet.json`):** `save_workspace` → `load_workspace` preserves selections, NFFT (`2048`), independent window length (`1024`), preset ID, and shrimp-veto state losslessly.
3. **MATLAB Level-5 `TPWS1.mat`:** `encode_tpws_mat_bytes` emits a valid 128-byte Level-5 header (`MATLAB 5.0 MAT-file`, `0x0100`, `IM` endian tag) containing exact Fortran-order `MTT`, `MPP`, `MSN`, and `MSP` `miMATRIX` variables.
4. **NOAA/SDSU Tethys XML Multi-Part Chunking (`> 100,000` Detections):** Exporting `105,000` detections via `export_tethys_xml_chunked(..., DEFAULT_TETHYS_CHUNK_LIMIT = 100_000)` cleanly splits into 2 well-formed XML files (`100,000` + `5,000`) with verified ITIS TSN lookup (`Tursiops truncatus -> 180426`, `Sousa plumbea -> 180421`).
5. **PAMGuard Binary (`.pgdf`):** Both Whistle & Moan (`2` contours) and Click Detector (`3` clicks with bearing angles & `waveMax`) big-endian `fileFormat = 6` streams parse back cleanly via `parse_pgdf_bytes` with exact timestamps, frequencies, and angles.

### 3.3 End-to-End `.tf` Calibration Units & `192/384 kHz` Ultrasonic Playback
- **Triton `.tf` Calibration Shift:** Loading a 3-point `.tf` table (`100 Hz: 70 dB`, `1 kHz: 72 dB`, `10 kHz: 76 dB`) into `SonicletEngine::load_tf_text` shifts the rendered `1 kHz` spectrogram tile bin by exact `+72.0 dB` (plus 16-bit ADC reference offset, `< 0.05 dB` error).
- **Ultrasonic `384 kHz` Playback:** Verified `encode_playback_pcm_bytes` on a `384 kHz` signal containing a `130 kHz` NBHF porpoise pulse in both **`0.1×` Time-Expansion** (output `<= 48 kHz`, finite & bounded) and **`127 kHz` Heterodyne** (output `<= 48 kHz`, Welch PSD peak verified within `±400 Hz` of exact `|130 - 127| = 3.0 kHz`).

### 3.4 Upgraded 20-Check Live In-App Metrology & Physics Self-Test
`crates/soniclet-ai/src/self_test.rs` (`run_live_gold_standard_self_test`) was expanded from 10 to **20 live in-memory verification checks** (executing in `< 400 ms` identically on Desktop and WebAssembly, surfaced in Proof Hub Tab 1 and exported to Verification Certificate PDF/JSON):
1–10. Existing core metrology checks (Parseval Welch PSD, Triton `.tf` interp/extrap, ISO 18405 sensor chain, Zero-Phase FIR, Extreme Marine Butterworth SOS `sosfiltfilt`, Stereo TDOA 60° bearing, SPICE + Beaked Sweep + CTI + DAG cycle guard, Agile MLP ONNX `tract-onnx` round-trip, ROCCA 50-Feat RF + Shrimp Veto + Fish Chorus + Wiener Denoise, Sperm Whale 5.0 ms IPI + 2D TDOA).
11. **Crossing Whistles 4-Stage De-Crossing (`F1 = 1.000`)** — recovers both crossing contours while suppressing the 2nd harmonic.
12. **Coastal Shrimp Veto Monotonicity & Click Preservation** — verifies `with_veto <= without_veto`, `>= 14` shrimp snaps masked, and `10/10` dolphin clicks preserved at `96 kHz`.
13. **3D TDOA CRLB Uncertainty & TMA L/R Ambiguity** — verifies `< 0.25 m` 3D error with positive finite `sigma_xyz_m` and TMA starboard resolution (`< 0.2°` residual vs `> 5°` mirror).
14. **Analytic SPWVD Chirp Tracking & Scale-Invariant Uncalibrated Guard** — verifies `25 → 55 kHz` FM upsweep ridge tracking in `compute_spwvd` and `0.01×` vs `1.0×` gain-invariant BLED detection count.

---

## 4. Verification Gate Summary

| Verification Gate | Result |
|---|---|
| `cargo test --workspace` (all 12 crates + CLI parity/roundtrip + shared `soniclet-engine`) | **198/198 PASSED** (`0` failed) |
| `cargo clippy --workspace --all-targets -- -D warnings` | **0 warnings** |
| `cargo clippy -p soniclet-wasm --target wasm32-unknown-unknown -- -D warnings` | **0 warnings** |
| Desktop ↔ WASM shared `soniclet-engine` single-source-of-truth check | **Verified (0 duplicates)** |
| `wasm-pack build crates/soniclet-wasm --target web --release` | **PASS** |
| `ui`: `npx tsc --noEmit && npm run build` | **0 errors** |
| `python scripts/verify_visual_truth.py --strict` (28 screenshots, 4 themes, HiDPI `dpr=2`) | **ALL STRICT GATES PASSED** (`0` console/page errors) |
| `python scripts/verify_glassbox_m5.py` (7 Glass-Box + 120 FPS + Sanity Guard E2E tests) | **7/7 PASSED** (`dTileIPC=0, dTexUpload=0`, `0` console/page errors) |

> **Companion Literature Compendium:** See [Literature_Validation_and_Paper_Proof.pdf](Literature_Validation_and_Paper_Proof.pdf) (`docs/Literature_Validation_and_Paper_Proof.md`) for the complete 44/44 peer-reviewed paper 1-on-1 verification tables across all AI/ML, DSP, detector, localizer, and archival I/O modules.
