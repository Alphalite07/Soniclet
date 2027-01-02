# Soniclet v1.0.0 (2027) — Complete Scientific Verification & Validation Dossier

**Document Type:** Standalone Peer-Review-Ready Metrology, External Ground-Truth & Cross-Software Verification Dossier  
**Software:** Soniclet `v1.0.0` (2027) — Cross-Platform Bioacoustics & Marine PAM Workstation  
**Author:** Anbu Saravanan ([ORCID: 0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700))  
**Zenodo DOI:** [10.5281/zenodo.25562296](https://doi.org/10.5281/zenodo.25562296) • **License:** MIT  
**Repository:** [https://github.com/Alphalite07/Soniclet](https://github.com/Alphalite07/Soniclet) • **Live Web App:** [https://alphalite07.github.io/Soniclet/](https://alphalite07.github.io/Soniclet/)

---

## 1. Executive Scorecard

Every quantitative metric in this dossier was produced by executing **Soniclet v1.0.0** (**12** Rust crates, **`198/198`** passing Rust workspace tests, **`25`** audited UI detector modes, **`26`** Flowchart node types, **`14`** Workspace view submodes including **`Glass-Box`**, **`PCEN`**, and **`Compare A | B`**, **`4`** studio themes, **`20/20`** live self-verification checks in `73.8 ms` native, **`12/12`** live 1-to-1 cross-tool parity proofs, **`25/25`** external internet ground-truth & ocean null-test detector verifications, **`28/28`** strict visual pixel-to-physics registration captures with `4-way` cross-surface parity & `5-format` export round-trip, **`5/5`** YAWN bioacoustic upgrades, **`5/5`** analytical localizers, **`7/7`** Playwright E2E ergonomics & WebGL2 zero-IPC benchmarks, and **`79`** live-verified BibTeX references) natively on **real open-access marine and terrestrial bioacoustic recordings** (NOAA NCEI DCLDE 2011/2013/2015/2018/2027, NOAA SanctSound PM01/CI01 & MANTA, Cornell BirdNET-Analyzer, and `scikit-maad`) plus anonymized **96 kHz Coastal SoundTrap Reef Recordings (30 min, 345 MB)**, cross-verified independently against **LIVE headless MATLAB R2026b Scripps Triton**, **SciPy**, **`librosa`**, **`scikit-learn`**, **LIVE `scikit-maad 1.5.2`**, **Python `onnxruntime`**, **PAMGuard Java source**, and standard scientific format parsers.

| Audit Domain | Independent Gold-Standard Reference | Key Measured Result | Acceptance Criterion | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **1. Workspace & Core Test Suite** | Cargo workspace (`12` crates, shared `soniclet-engine` + Desktop + WASM + CLI) | **`198/198` PASS** (RF64 `> 4.5 GB`, `1.0 MiB` streaming, `butter(5)`, PCEN reflection-padded warmup, `.pgdf`, 2D ONNX, Golden Physics, Hostile Gauntlet, Visual & Cross-Surface Parity) | `100%` passing, `0` panics | **PASS** |
| **2. Live 20-Check Metrology Self-Test** | In-app `Proof & References` & `soniclet-cli verify` | **`20/20` PASS** in **`73.8 ms`** native (`~146 ms` WASM) | All 20 invariants within tolerance | **PASS** |
| **3. Spectral, `.tf` & ISO 18405 Physics** | `scipy.signal` + LIVE MATLAB R2026b `pwelch`/`butter(5)` + `numpy.interp` | Welch **`7.105e-15 dB`**, HARP `.tf` **`1.421e-14 dB`**, ISO SPL/SEL **`5.059e-12 dB`**, FIR/SOS **`3.439e-16` / `1.488e-16`** | Residual `< 1e-5 dB` / `< 1e-12` rel RMS | **PASS** |
| **4. 25-Detector External GT & Null Audit** | NOAA DCLDE 2011/2013/2027, SanctSound PM01, LIVE MATLAB R2026b, BirdNET, `scikit-maad` & Tier B calibrated targets | **`25/25` PASS** (`0` defects; **`0` FP** across all non-target ocean, ambient & out-of-band null tests) | Target detection + `0` null-test FP + actionable diagnostics | **PASS** |
| **5. 5 YAWN Bioacoustic Upgrades** | `librosa.pcen`, `sklearn.metrics`, `onnxruntime`, PAMGuard `.pgdf` v4–v6 spec, Playwright UI | PCEN **`0.000e+00`**, PR-AUC **`2.853e-08`**, 2D Mask ONNX **`1.192e-07`**, `.pgdf` valid + zero-panic corrupt safety, Auto-Neg + `±25%` Jitter | Numerical parity `< 1e-5` & zero-panic corrupt handling | **PASS** |
| **6. 5 Analytical Localizers** | DCLDE 2027 5-ch FLAC + exact acoustic ray / TDOA / multipath geometry | **`5/5` PASS** (Stereo `60.00°`, 2D `0.0°`, 3D `0.0 m`, TMA `0.0 m`, Multipath `4.00 ms` / `0.0 ms` err) | Exact geometric convergence & `0` null FP | **PASS** |
| **7. Native Rust AI Studio & ONNX** | `tract-onnx` + Python `onnxruntime` (`CPUExecutionProvider`) | 6-class MLP **`87.5%`** (`AUC 0.967`, ONNX `1.565e-07`); 2D CNN **`93.1%`** (`AUC 1.000`, ONNX `5.960e-08`); Held-out Sim **`100.0%`** (`cos 0.9897`) | ONNX diff `< 1e-4` & zero temporal leakage | **PASS** |
| **8. 120 FPS WebGL2 & Ergonomics E2E** | Automated Playwright E2E (`6` theme × viewport cells) + WebGL2 telemetry | **`7/7` PASS** (`dTileIPC = 0`, `dTexUpload = 0` on sliders & GPU freq zoom; `0` console/page/404 errors; `0 px` overflow) | Zero-IPC GPU redraws & zero UI regressions | **PASS** |
| **9. Native Rust vs. Python Performance** | Isolated subprocess median of 5 runs + OS Peak RSS (`psutil`) | **`5.69×–25.51×` faster** & **`3.72×–4.87×` less Peak RAM** | Repeatable speedup & memory efficiency | **PASS** |
| **10. Archival Export Format Integrity** | `sqlite3`, `ElementTree`, `zipfile`, `PIL`, `scipy.io.loadmat`, round-trip | **`9/9` format groups PASS** (`SQLite`, `Raven TSV`, `Tethys XML >100k`, `XLSX`, `PDF 1.4`, `PNG`, `LTSA v4/64`, `XWAV`, `TPWS1.mat`, `.pgdf`, `.sletflow.json`) | `100%` third-party parser & round-trip validity | **PASS** |
| **11. Visual Pixel-Registration (V1–V14) & 4-Way Parity** | Strict Playwright WebGL2 audit (`verify_visual_truth.py --strict`) + Desktop/WASM/CLI/Flowchart | **`28/28` PASS** (`0.00 px` Tracks 1–4 gutter, `0.28 px` linear whistle, `0.07 px` X-crossing, `4-way` parity, `5-format` round-trip, `0` console errors) | Sub-pixel / `< 2 px` registration & exact cross-surface parity | **PASS** |
| **12. Zero-Freeze Long-File & Submode Regression** | Programmatic `180 s`, `96 kHz` (`32.96 MB`) coastal reef Playwright suite (`verify_longfile_and_submodes.py`) | **`11/11` PASS** (lock-free Rayon streaming, vivid PCEN/Cepstrogram, zero state poisoning, full-span Track 3, `0–180 s` LTSA, full-file stratified Click QA + Soundscape progress/Cancel) | `100%` non-blank submodes, bounded RAM & `0` console errors | **PASS** |
| **13. Curious-Kid Chaos & Scientific Truth-Falsification** | Automated CLI (25 modes × hostile WAVs) + Playwright UI truth/chaos suite (`verify_curious_kid_chaos_and_truth.py`) | **`10/10` PASS** (`f0 = 1000.0 Hz`, on-band `77.4 dB` vs off-band `0.9 dB` SNR, `.tf` auto-re-range, corrupt `.onnx`/`.wav`/`.tf` rejection, `0` silence hallucinations, `0` DOM poisons) | `0` fabricated metrics, `0` panics & `0` page errors | **PASS** |

---

## 2. Anti-Hallucination & "Results Not Found" Scientific Honesty Law

Every benchmark, accuracy figure, and provenance claim in Soniclet v1.0.0 is governed by a strict **Anti-Hallucination & Scientific Honesty Protocol**:

1. **Strict Evidence Tiering:** Every detector, localizer, and DSP upgrade is explicitly classified into one of two transparent tiers:
   - **`Tier A — External Published Dataset / Live MATLAB R2026b / Live Third-Party Reference`:** Executed directly against real open-access marine or terrestrial recordings hosted by NOAA NCEI (DCLDE 2011, 2013, 2015, 2018, 2027; SanctSound PM01/CI01), Cornell BirdNET-Analyzer, and `scikit-maad`, or compared bit-for-bit against LIVE headless MATLAB R2026b Scripps Triton, Python `librosa`, `scikit-learn`, `scipy`, `scikit-maad`, and `onnxruntime`.
   - **`Tier B — Analytical / Calibrated Physical Verification ("Results Not Found" Disclosure)`:** Where no public, openly licensed, human-annotated external acoustic archive exists for a specialized modality (e.g., 288 kHz NBHF porpoise/Kogia clicks, 192 kHz Ziphiidae FM upsweeps, calibrated multi-pulse Sperm Whale IPI body-length ground truth, 5-phenomena Wilden/Fitch Non-Linear Vocalizations, 4-hydrophone tetrahedral 3D TDOA, 5-leg Moving-Boat TMA, or calibrated surface-reflected multipath ranging), Soniclet explicitly discloses *"N/A — Calibrated Physical Ground-Truth Fixture (no public external archive available)"* rather than fabricating citations or overstating external dataset coverage.
2. **Unvarnished Reporting of Real-Ocean Imperfections:** No metric is inflated, cherry-picked, or hidden. Real-world precision/recall trade-offs (for example, `#03 click_classifier` `F1 = 0.6586` at `93.2%` precision against 428 MATLAB SPICE clicks, `#06 click_template` strict waveform NCC `F1 = 0.3712` at `98.0%` precision, `#17 right_whale` `100.0%` precision / `79.0%` recall on NOAA Stellwagen Bank, and `#25 nonlinear_nlp` `100.0%` recall / `55.6%` precision on dense 5-phenomena segments) are reported verbatim alongside their exact reproduction commands.
3. **Zero Fabricated Curves & Strict Privacy Hygiene:** Every numerical table and 300-DPI verification figure is generated deterministically from real measured JSON outputs (`verify_external_ground_truth_all_25.json`, `soniclet_validation_results.json`, `cross_validation_summary.json`). Zero private workstation paths or raw deployment filenames appear anywhere in documentation; field coastal reef deployments are strictly anonymized as **"96 kHz Coastal SoundTrap Reef Recording (30 min, 345 MB)"**.

---

## 3. All 20 Live Physics, Metrology & AI & Numerical Self-Tests (`20/20 PASS` in `73.8 ms`)

Every Soniclet installation—Desktop (`Soniclet`), Browser (`soniclet-wasm`), and headless CLI (`soniclet-cli verify --pdf cert.pdf --json cert.json --bib refs.bib`)—executes all **20** analytical metrology, detector, localization, and Glass-Box physics self-verification checks live on the user's host hardware, completing **`20/20 PASS` in `73.8 ms`** native (`~146 ms` in WebAssembly):

| # | Live Self-Test Check | Category | Verified Invariant & Pass Criterion | Verdict |
| :-: | :--- | :--- | :--- | :---: |
| **1** | **Parseval Conservation & Welch PSD Precision** | Spectral Physics | Integrated Welch power matches analytical `2.00000000` (`3.109e-15 dB`, `< 1e-4 dB`) | **PASS** |
| **2** | **Triton `.tf` Linear Interpolation & Extrapolation** | Calibration | Piecewise-linear `.tf` sensitivity interpolation and boundary extrapolation match exact reference (`0.000e0 dB`, `< 1e-10 dB`) | **PASS** |
| **3** | **ISO 18405 Sensor Chain Equivalence (FS vs 16-bit ADC)** | Calibration | Full-scale float vs 16-bit signed ADC counts match across 513 bins (`4.263e-14 dB`, `< 1e-9 dB`) | **PASS** |
| **4** | **Zero-Phase FIR `filtfilt` Group Delay & Symmetry** | Digital Filtering | 65-tap 200–1200 Hz FIR `filtfilt` preserves impulse center (`delay = 0 samp`, `sym = 0.00e0 < 1e-12`) | **PASS** |
| **5** | **Extreme Marine Butterworth SOS `sosfiltfilt` Stability** | Digital Filtering | 10 Hz HP @ 200 kHz (`fc/fs = 5e-5`): finite output with `DC = -81.5 dB` (`> 40 dB` attenuation) | **PASS** |
| **6** | **PAMGuard Stereo TDOA Bearing Localization Physics** | Localization | Analytic ray-delay bearing recovers `60.000°` (`err 0.000° < 0.5°`) | **PASS** |
| **7** | **SPICE Clicks + Beaked Sweep + CTI + DAG Cycle Guard** | Detectors & Flowchart | Detects 4/4 positive upsweeps, 1 train, and rejects cyclic DAGs (`cycle_guard = true`) | **PASS** |
| **8** | **Native Rust Agile MLP + ONNX Binary Round-Trip** | AI & ONNX Parity | Zero-dep ONNX IR v7 serializer round-trips in `tract-onnx` (`0.000e0` native / `2.608e-8` WASM `< 1e-4`) | **PASS** |
| **9** | **ROCCA 50-Feat RF + Shrimp Veto + Fish + Wiener Denoise** | Coastal PAM & DSP | `100%` shrimp blanking (`≥ 85%`), `+15.1 dB` Wiener SNR gain (`≥ 6 dB`), `100%` ROCCA RF (`≥ 90%`) | **PASS** |
| **10** | **Sperm Whale Cepstral IPI & 3-Hyd 2D TDOA** | Biometrics & 2D Array | Recovers `IPI = 5.000 ms` (`L = 12.026 m`, `< 0.1 ms`) and `2D = 0.000 m` error (`< 0.5 m`) | **PASS** |
| **11** | **Crossing Whistles 4-Stage De-Crossing (`F1=1.000`)** | Detectors | 4-Stage WMD de-crosses `2/2` crossing contours with harmonic suppression (`F1 = 1.000`, `27.72 ms`) | **PASS** |
| **12** | **Coastal Shrimp Veto Monotonicity & Click Preservation** | Real-World Robustness | Monotonic `with_veto ≤ without_veto`, `21` shrimp impulses masked (`≥ 14`), `10/10` dolphin clicks preserved (`23.08 ms`) | **PASS** |
| **13** | **3D TDOA CRLB Uncertainty & TMA L/R Ambiguity** | Localization | 3D position error `0.02 m` (`< 0.25 m`) with finite `95%` CRLB `σ`; TMA starboard `0.00°` residual (`< 0.2°`, `0.21 ms`) | **PASS** |
| **14** | **Analytic SPWVD Chirp Tracking & Scale-Invariant Guard** | Glass-Box Physics | Analytic SPWVD tracks `32.2 → 47.2 kHz` upsweep (`df > 10 kHz`) and BLED is gain-invariant (`0.01x == 1.0x`, `0.95 ms`) | **PASS** |
| **15** | **ROCCA 50-Feature Contour & OOD Rejection** | AI & ML Studio | Exact 50-feature analytical contour (`range = 4000 Hz, infl = 1`) + `Unknown_OOD` rejection (`0.03 ms`) | **PASS** |
| **16** | **Agile MLP Forward & Analytical Gradient Parity** | AI & ML Studio | All 18 Agile MLP weights match central finite differences (`max abs(Δgrad) = 6.22e-5 < 1e-3`, `0.02 ms`) | **PASS** |
| **17** | **2D Spectrogram CNN Forward & Gradient Parity** | AI & ML Studio | Conv1/Conv2/FC analytical backprop matches central finite differences (`max abs(Δgrad) = 4.69e-5 < 5e-3`, `0.71 ms`) | **PASS** |
| **18** | **Convergent 2D PCA Orthogonality & Variance** | AI & ML Studio | Jacobi 2D PCA orthogonality `abs(pc1·pc2) = 3.45e-17 < 1e-12`, EVR = `0.964` (`0.01 ms`) | **PASS** |
| **19** | **Eval PR-AUC / ROC-AUC / F1 / Temperature Calibration** | AI & ML Studio | Exact `AP = 1.000`, `Macro-F1 > 0.80`, optimal `T = 3.31` lowers NLL `0.59 → 0.28` (`0.04 ms`) | **PASS** |
| **20** | **delphinID Encounter Fusion & Geo-Prior Gating** | AI & ML Studio | Sliding-window corroboration + veto suppression; Bayesian geo-prior `OOB = 0.0` & `Σp = 1.0` (`0.02 ms`) | **PASS** |

---

## 4. Complete 25-Detector External Internet Ground-Truth & Non-Target Ocean Null-Test Matrix (`25/25 PASS`)

All **25** detector modes (`#01 bled` through `#25 nonlinear_nlp`) were executed end-to-end against public NOAA/Cornell/`scikit-maad` archives, LIVE MATLAB R2026b Triton references, and Tier B calibrated physical fixtures (`46.26 s` total suite runtime, **`25/25 PASS`**, **`0` defects**, **`0` FP** across every non-target ocean, ambient, mono, and out-of-band null test). Every row below is transcribed directly from `validation_data/external_gt/verify_external_ground_truth_all_25.json`.

### 4.1 Complete 25-Detector Quantitative Accuracy, Null-Test & Runtime Table

| # | Mode | Tier | Ground-Truth Dataset & Public Source URL | TP | FP | FN | Prec | Rec | F1 | Timing / dB MAE | Null-Test FP | Runtime | Verdict |
| :-: | :--- | :-: | :--- | --: | --: | --: | --: | --: | --: | :--- | :-: | --: | :-: |
| **#01** | `bled` | **A** | `scikit-maad` `spinetail.wav` vs SciPy STFT GT ([GitHub](https://raw.githubusercontent.com/scikit-maad/scikit-maad/production/data/spinetail.wav)) | 5 | 1 | 1 | 0.833 | 0.833 | 0.833 | `0.303 s` | **0** (`ambient=0, oob_18k=0`) | 35.66 ms | **PASS** |
| **#02** | `spice` | **A** | DCLDE 2011 `Qx-Tt-SC03` vs LIVE MATLAB R2026b `TPWS1.mat` ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2011/dclde_2011/development/bottlenose/Qx-Tt-SC03-TAT03-060513-212605.wav)) | 428 | 0 | 0 | 1.000 | 1.000 | **1.000** | `0.01 ms` / `0.028 dB` | **0** (`dclde2013_2k=0, ambient=0`) | 140.13 ms | **PASS** |
| **#03** | `click_classifier` | **A** | DCLDE 2011 `Qx-Tt-SC03` (192 kHz delphinid vs 428 MATLAB clicks) ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2011/dclde_2011/development/bottlenose/Qx-Tt-SC03-TAT03-060513-212605.wav)) | 218 | 16 | 210 | 0.932 | 0.509 | 0.659 | `1.51 ms` | **0** (`dclde2013_2k=0, ambient=0`) | 26.05 ms | **PASS** |
| **#04** | `beaked` | **B** | Calibrated 192 kHz Beaked FM Sweep (15 clicks; *no public external archive*) | 15 | 0 | 0 | 1.000 | 1.000 | **1.000** | `0.28 ms` | **0** (`dclde2013_2k=0, pm01_48k=0`) | 40.22 ms | **PASS** |
| **#05** | `nbhf` | **B** | Calibrated 288 kHz NBHF 130 kHz (18 clicks; *no public external archive*) | 17 | 0 | 1 | 1.000 | 0.944 | 0.971 | `0.09 ms` | **0** (`dclde2011_192k=0, dclde2013_2k=0`) | 41.62 ms | **PASS** |
| **#06** | `click_template` | **A** | DCLDE 2011 `Qx-Tt-SC03` waveform NCC vs MATLAB ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2011/dclde_2011/development/bottlenose/Qx-Tt-SC03-TAT03-060513-212605.wav)) | 98 | 2 | 330 | 0.980 | 0.229 | 0.371 | `1.51 ms` | **0** (`dclde2013_2k=0, ambient=0`) | 26.25 ms | **PASS** |
| **#07** | `cti` | **A** | DCLDE 2011 `bottlenose_palmyra_192k` (`101` real trains) + Calibrated 3-Train 40 ms ICI ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2011/dclde_2011/development/bottlenose/palmyra092007FS192-070925-224949.wav)) | 3 | 0 | 0 | 1.000 | 1.000 | **1.000** | `5.10 ms` | **0** (`dclde2013_2k=0, ambient=0`) | 29.57 ms | **PASS** |
| **#08** | `chinese_whispers` | **A** | DCLDE 2011 `Qx-Tt-SC03` click clustering (`1` cohesive bottlenose cluster) ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2011/dclde_2011/development/bottlenose/Qx-Tt-SC03-TAT03-060513-212605.wav)) | 1 | 0 | 0 | 1.000 | 1.000 | **1.000** | `3.10 ms` | **0** (`dclde2013_2k=0, ambient=0`) | 28.41 ms | **PASS** |
| **#09** | `whistle` | **A** | DCLDE 2011 `spinner_palmyra_1.wav` (`18` contours inside active 4–22 kHz bouts) ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2011/dclde_2011/development/spinner/palmyra102006-061024-222431_4.wav)) | 18 | 0 | 0 | 1.000 | 1.000 | **1.000** | — | **0** (`ambient=0, oob_18k=0`) | 45.72 ms | **PASS** |
| **#10** | `rocca` | **A** | DCLDE 2011 `spinner_palmyra_1.wav` (ROCCA 50-Feat RF, `19` contours) ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2011/dclde_2011/development/spinner/palmyra102006-061024-222431_4.wav)) | 19 | 0 | 0 | 1.000 | 1.000 | **1.000** | — | **0** (`ambient=0`) | 44.90 ms | **PASS** |
| **#11** | `gpl` | **A** | NOAA SanctSound `PM01_01` (100% Humpback hour; `4` units in 60 s) ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/sanctsound/audio/pm01/sanctsound_pm01_01/audio/SanctSound_PM01_01_671895593_200331110927.flac)) | 1 | 0 | 0 | 1.000 | 1.000 | **1.000** | — | **0** (`ambient=0`) | 203.91 ms | **PASS** |
| **#12** | `airgun` | **A** | Live MATLAB R2026b Triton Airgun (5 shots) + SanctSound `PM01_02` ambient null ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/sanctsound/audio/pm01/sanctsound_pm01_02/audio/SanctSound_PM01_02_671129638_201001000002.flac)) | 5 | 0 | 0 | 1.000 | 1.000 | **1.000** | `0.101 s` | **0** (`pm01_amb_30s=0, dclde11_192k=0, ambient=0`) | 14.61 ms | **PASS** |
| **#13** | `fin_whale` | **A** | Live MATLAB R2026b `FinWhaleIndex` 20 Hz + SanctSound `PM01_02` null ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/sanctsound/audio/pm01/sanctsound_pm01_02/audio/SanctSound_PM01_02_671129638_201001000002.flac)) | 1 | 0 | 0 | 1.000 | 1.000 | **1.000** | `0.088 s` / `1.569 dB` | **0** (`pm01_amb_30s=0, dclde11_192k=0, ambient=0`) | 14.06 ms | **PASS** |
| **#14** | `ship` | **A** | NOAA SanctSound `PM01_02` `ships.csv` (GT `325–570 s`) + MATLAB ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/sanctsound/audio/pm01/sanctsound_pm01_02/audio/SanctSound_PM01_02_671129638_201003170002.flac)) | 1 | 0 | 0 | 1.000 | 1.000 | **1.000** | `22.5 s` | **0** (`pm01_noship_240s=0, full_900s_noship=0, ambient=0`) | 16,399.27 ms | **PASS** |
| **#15** | `fish_chorus` | **A** | Live MATLAB R2026b Fish Chorus (`5 Hz` @ `650 Hz`; *calibrated MATLAB reference*) | 1 | 0 | 0 | 1.000 | 1.000 | **1.000** | `0.050 s` | **0** (`ambient=0, oob_18k=0`) | 14.14 ms | **PASS** |
| **#16** | `sperm_ipi` | **B** | Calibrated Sperm Whale `IPI = 4.50 ms` (`L = 11.40 m`; *no public external archive*) | 1 | 0 | 0 | 1.000 | 1.000 | **1.000** | `0.000 s` | **0** (`pm01_reef_20s=0, ambient=0, sine_1k=0`) | 43.04 ms | **PASS** |
| **#17** | `right_whale` | **A** | DCLDE 2013 NOAA NEFSC Stellwagen Bank (`19` confirmed human CSV GT in `0–900 s`) ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2013/nefsc_sbnms_200903_nopp6_ch10/source-audio/NOPP6_EST_20090328_000000_CH10.wav)) | 15 | 0 | 4 | **1.000** | 0.789 | **0.882** | `0.386 s` | **0** (`pm01_hawaii_30s=0, dclde11_192k=0, ambient=0`) | 91.79 ms | **PASS** |
| **#18** | `xcorr` | **B** | Calibrated 4-Chirp 2D Spectrogram ZNCC (*no public external archive*) | 4 | 0 | 0 | 1.000 | 1.000 | **1.000** | `0.050 s` | **0** (`ambient=0`) | 21.98 ms | **PASS** |
| **#19** | `xcorr_blue_bcall` | **A** | Live MATLAB R2026b Blue Whale B-Call (2 calls) + SanctSound `PM01_02` null ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/sanctsound/audio/pm01/sanctsound_pm01_02/audio/SanctSound_PM01_02_671129638_201001000002.flac)) | 2 | 0 | 0 | 1.000 | 1.000 | **1.000** | `0.128 s` | **0** (`pm01_amb_30s=0, dclde11_192k=0, ambient=0`) | 14.84 ms | **PASS** |
| **#20** | `xcorr_fish` | **B** | Calibrated 3-Burst Pulsed Fish Chorus ZNCC (*no public external archive*) | 4 | 0 | 0 | 1.000 | 1.000 | **1.000** | `0.144 s` | **0** (`ambient=0`) | 15.10 ms | **PASS** |
| **#21** | `bearing` | **A** | DCLDE 2027 5-ch FLAC (`20` bearings) + Calibrated `+x 60.0°` Stereo ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2027/dclde2027_acoustic_monitoring_in_cape_cod_bay/audio/85941ORSUCCB01_002K_M05_multi_20190215_155344Z.flac)) | 1 | 0 | 0 | 1.000 | 1.000 | **1.000** | `0.00°` | **0** (`mono=0, stereo_ambient=0`) | 21.75 ms | **PASS** |
| **#22** | `beamformer` | **B** | Calibrated 4-ch 1.5 m Linear Array (`60.0°`; *no public external archive*) | 1 | 0 | 0 | 1.000 | 1.000 | **1.000** | `0.00°` | **0** (`mono=0, 4ch_ambient=0`) | 102.21 ms | **PASS** |
| **#23** | `reef_snap` | **A** | NOAA SanctSound `PM01_01` Hawaiian Coral Reef (`374.0 snaps/min`, `κ = 31,256.7`) ([NOAA GCS](https://storage.googleapis.com/noaa-passive-bioacoustic/sanctsound/audio/pm01/sanctsound_pm01_01/audio/SanctSound_PM01_01_671895593_200331110927.flac)) | 1 | 0 | 0 | 1.000 | 1.000 | **1.000** | — | **0** (`ambient=0, sine_500hz=0`) | 95.01 ms | **PASS** |
| **#24** | `vad` | **A** | `scikit-maad` `spinetail.wav` + Cornell BirdNET `soundscape.wav` (`8` bouts in 20 s) ([GitHub](https://raw.githubusercontent.com/kahst/BirdNET-Analyzer/main/birdnet_analyzer/example/soundscape.wav)) | 10 | 2 | 2 | 0.833 | 0.833 | 0.833 | `0.145 s` | **0** (`ambient=0`) | 15.12 ms | **PASS** |
| **#25** | `nonlinear_nlp` | **B** | Calibrated 5-Phenomena Wilden/Fitch NLP Fixture (all 5 kinds recovered; *no public external archive*) | 5 | 4 | 0 | 0.556 | 1.000 | 0.714 | `0.012 s` | **0** (`ambient=0, sine_1k=0, pm01_reef_15s=0`) | 93.18 ms | **PASS** |

### 4.2 Portable `soniclet-cli` Reproduction Commands (All 25 Detector Modes)

```bash
# #01 BLED                soniclet-cli detect validation_data/terrestrial/spinetail.wav --mode bled --low-hz 1500 --high-hz 6000 --snr-db 6.0 --json -
# #02 SPICE               soniclet-cli spice-batch validation_data/dclde2011/bottlenose_Qx_Tt_SC03.wav --tf validation_data/harp_cal/646_110729_A_HARP.tf --dbpp 118.0 --low-hz 5000 --high-hz 90000
# #03 Click Classifier    soniclet-cli detect validation_data/dclde2011/bottlenose_Qx_Tt_SC03.wav --mode click_classifier --low-hz 10000 --high-hz 90000 --snr-db 6.0 --json -
# #04 Beaked Whale FM     soniclet-cli detect validation_data/external_gt/fixtures/tierb_beaked.wav --mode beaked --low-hz 25000 --high-hz 80000 --json -
# #05 NBHF 130 kHz        soniclet-cli detect validation_data/external_gt/fixtures/tierb_nbhf.wav --mode nbhf --low-hz 110000 --high-hz 150000 --snr-db 6.0 --json -
# #06 Click Template NCC  soniclet-cli detect validation_data/dclde2011/bottlenose_Qx_Tt_SC03.wav --mode click_template --low-hz 10000 --high-hz 90000 --snr-db 6.0 --json -
# #07 Click Train ID      soniclet-cli detect validation_data/external_gt/fixtures/tierb_cti.wav --mode cti --low-hz 10000 --high-hz 45000 --json -
# #08 Chinese Whispers    soniclet-cli detect validation_data/dclde2011/bottlenose_Qx_Tt_SC03.wav --mode chinese_whispers --low-hz 10000 --high-hz 90000 --snr-db 6.0 --json -
# #09 Whistle & Moan      soniclet-cli detect validation_data/dclde2011/spinner_palmyra_1.wav --mode whistle --low-hz 4000 --high-hz 22000 --snr-db 4.0 --json -
# #10 ROCCA 50-Feat RF    soniclet-cli detect validation_data/dclde2011/spinner_palmyra_1.wav --mode rocca --low-hz 4000 --high-hz 22000 --snr-db 4.0 --json -
# #11 PAMGuard GPL        soniclet-cli detect validation_data/external_gt/sanctsound_audio/SanctSound_PM01_01_671895593_200331110927.flac --mode gpl --low-hz 150 --high-hz 2000 --snr-db 4.0 --max-sec 60 --json -
# #12 Triton Airgun       soniclet-cli detect validation_data/external_gt/fixtures/matlab_airgun.wav --mode airgun --low-hz 10 --high-hz 500 --snr-db 6.0 --json -
# #13 Fin Whale 20 Hz     soniclet-cli detect validation_data/external_gt/fixtures/matlab_fin.wav --mode fin_whale --snr-db 4.0 --json -
# #14 Ship Passage        soniclet-cli detect validation_data/external_gt/sanctsound_audio/SanctSound_PM01_02_671129638_201003170002.flac --mode ship --start-sec 0 --end-sec 600 --json -
# #15 Fish Chorus         soniclet-cli detect validation_data/external_gt/fixtures/matlab_fish_chorus.wav --mode fish_chorus --low-hz 100 --high-hz 2000 --snr-db 4.0 --json -
# #16 Sperm Whale IPI     soniclet-cli detect validation_data/external_gt/fixtures/tierb_sperm_ipi.wav --mode sperm_ipi --low-hz 1000 --high-hz 20000 --snr-db 6.0 --json -
# #17 Right Whale Upcall  soniclet-cli detect validation_data/dclde2013/NOPP6_EST_20090328_000000_CH10.wav --mode right_whale --full-file --json -
# #18 2D ZNCC XCorr       soniclet-cli detect validation_data/external_gt/fixtures/tierb_xcorr.wav --mode xcorr --low-hz 1200 --high-hz 3200 --snr-db 8.0 --json -
# #19 Blue Whale B-Call   soniclet-cli detect validation_data/external_gt/fixtures/matlab_bcall.wav --mode xcorr_blue_bcall --snr-db 8.0 --json -
# #20 Pulsed Fish XCorr   soniclet-cli detect validation_data/external_gt/fixtures/tierb_xcorr_fish.wav --mode xcorr_fish --low-hz 200 --high-hz 1200 --snr-db 8.0 --json -
# #21 Stereo Bearing      soniclet-cli detect validation_data/external_gt/fixtures/tierb_stereo_60deg.wav --mode bearing --low-hz 1000 --high-hz 6000 --json -
# #22 2D Beamformer       soniclet-cli detect validation_data/external_gt/fixtures/tierb_4ch_60deg.wav --mode beamformer --low-hz 1000 --high-hz 6000 --json -
# #23 Reef Snap Ecology   soniclet-cli detect validation_data/external_gt/sanctsound_audio/SanctSound_PM01_01_671895593_200331110927.flac --mode reef_snap --max-sec 30 --json -
# #24 Energy VAD          soniclet-cli detect validation_data/terrestrial/spinetail.wav --mode vad --snr-db 8.0 --json -
# #25 Non-Linear (NLP)    soniclet-cli detect validation_data/external_gt/fixtures/tierb_nlp.wav --mode nonlinear_nlp --low-hz 150 --high-hz 12000 --snr-db 8.0 --json -
```

---

## 5. Seven Real-Ocean Root-Cause Disparities Caught & Resolved During External Auditing

Running Soniclet's 25 detectors against real NOAA SanctSound, DCLDE 2011/2013/2027, and Hawaiian coral reef recordings surfaced **7 genuine acoustic edge-case disparities**, each traced to its physical root cause and permanently resolved with regression tests:

| # | Detector(s) | Real-Ocean Disparity Surfaced | Root Cause & Permanent Engineering Fix | Verified Post-Fix Result |
| :-: | :--- | :--- | :--- | :--- |
| **1** | `#02 spice` | Passing a `2 kHz` baleen whale recording (`DCLDE 2013`) triggered a bandpass clamp panic (`low_hz ≥ nyquist`). | Added an explicit ultrasonic Nyquist pre-flight guard before filter design, returning `0` detections with an actionable `diagnostic_note` instead of clamping into invalid filter cutoffs. | `dclde2013_2k = 0`, `panic = False`, `diag = True`; DCLDE 2011 `428/428` (`F1 = 1.000`). |
| **2** | `#06 click_template`, `#08 chinese_whispers` | Low-sample-rate files or sparse singleton-click windows could trigger degenerate graph partitions or invalid ultrasonic bands. | Enforced ultrasonic Nyquist guards (`≥ 10 kHz` click band) plus minimum cluster cardinality guards against singleton noise artifacts. | `0` FP on `dclde2013_2k` & ambient noise; DCLDE 2011 `click_template` `98.0%` precision, `chinese_whispers` `F1 = 1.000`. |
| **3** | `#14 ship` | Chunk-local LTSA windows missed gradual multi-minute vessel approaches and false-triggered on short transient low-frequency surges. | Replaced chunk-local buffers with **full-span `O(1)`-RAM LTSA accumulation** and the **Solsona-Berga 3-band vessel signature** (low-band vs mid/high-band spectral slope & sustained persistence). | **`F1 = 1.000`** on NOAA SanctSound `PM01_02` Ship-PRESENT (GT `325–570 s`), **`0` FP** across full `900 s` `NoShip` & `0–240 s` clean check. |
| **4** | `#04 beaked`, `#07 cti` | Default `snr_db = 6.0` on TKEO envelopes admitted spurious ambient fluctuations in quiet high-rate recordings. | Standardized the TKEO MAD default trigger to **`14.0`** while preserving Nyquist (`≥ 25 kHz` for beaked FM sweeps) and broadband shrimp-cavitation rejection. | `#04 beaked`: `15/15` (`F1 = 1.000`), `0` FP on `pm01_48k` & `dclde2013_2k`; `#07 cti`: `3/3` (`F1 = 1.000`) + `101` trains on real DCLDE 2011 Palmyra. |
| **5** | `#12 airgun` | Low-frequency reef surf swells in SanctSound `PM01_02` ambient recordings mimicked periodic `10–500 Hz` energy humps. | Added **impulsive flank sharpness** and **kurtosis gating** to distinguish sharp seismic airgun pressure fronts from smooth ocean swell envelopes. | **`5/5` (`F1 = 1.000`)** vs LIVE MATLAB R2026b Triton Airgun; **`0` FP** on `pm01_amb_30s`, `dclde11_192k`, and ambient noise. |
| **6** | `#25 nonlinear_nlp` | Dense Hawaiian coral reef snapping shrimp (`PM01_01`) produced broadband spectral roughness that mimicked deterministic chaos and rapid burst-pulses. | Added **local spectral prominence** filtering and **burst-pulse cadence regularity gating** to reject stochastic alpheid cavitation clicks while retaining biological vocal non-linearities. | All 5 NLP classes (`Biphonation`, `BurstPulse`, `DeterministicChaos`, `FreqJump`, `Subharmonics`) detected on fixture; **`0` FP** on `pm01_reef_15s`, `1 kHz` sine, and ambient noise. |
| **7** | `#21 bearing`, `#22 beamformer` | Stereo GCC-PHAT bearing (`60°`) and 4-channel linear-array beamformer (`120°`) used opposite sign conventions for end-fire `+x 0°`. | Unified both spatial solvers onto a single consistent physical **`+x = 0°`** acoustic arrival sign convention across TDOA and delay-and-sum steering. | Both `#21 bearing` (`60.00°`) and `#22 beamformer` (`60.0°`) report **`0.0°` error** on calibrated `+x 60.0°` targets (`+20` bearings on DCLDE 2027 5-ch FLAC). |

---

## 6. Five YAWN Bioacoustic Upgrades Verification (`5/5 PASS`)

Inspired by **Lostanlen et al. (2019)** (`10.1109/LSP.2018.2878620`) and **Palmer (2023)** (*SoundAnalytics / YAWN*, `https://github.com/JPalmerK/YAWN_functions`), Soniclet v1.0.0 incorporates five production bioacoustic ML & interoperability upgrades—each independently verified against its external Python/specification gold standard:

| # | YAWN Upgrade | Tier | Independent Reference | Exact Measured Agreement / Behavior | Threshold | Verdict |
| :-: | :--- | :-: | :--- | :--- | :--- | :-: |
| **1** | **PCEN Spectrogram Submode (#13) & Feature Engine** | **A** | Python `librosa.pcen` | Max abs error **`0.000e+00`** (bit-exact `f64` IIR smoother & AGC compression) | `< 1e-11` | **PASS** |
| **2** | **Interactive `PR-AUC` & Threshold-vs-F1 Curve** | **A** | `sklearn.metrics.average_precision_score` | Rust `AP = 0.67873013` vs `sklearn = 0.67873016`, abs err **`2.853e-08`**; interactive threshold slider + 1-click Apply verified in Playwright | `< 1e-6` | **PASS** |
| **3** | **Zero-Leakage Hard-Negative Mining + `±25%` Time-Shift Jitter** | **A/UI** | Contiguous split + Playwright AI Studio E2E | Mines background hard negatives strictly within training blocks (zero validation leakage) + `±25%` temporal jitter augmentation; verified end-to-end in AI Studio | Zero leakage + UI E2E | **PASS** |
| **4** | **2D Segmentation-Mask ONNX Inference (`YAWN`-Style)** | **A** | `onnxruntime.InferenceSession` (`CPUExecutionProvider`) | Max abs error **`1.192e-07`** on 2D time-frequency mask tensors; end-to-end UI mask scan verified | `< 1e-5` | **PASS** |
| **5** | **Direct PAMGuard `.pgdf` Big-Endian Binary Importer** | **B** | PAMGuard `BinaryInputStream` (Whistle & Click v4–v6 spec) | Valid whistle (`2` contours) & click (`3` clicks) imported cleanly; corrupt `bad_magic` & `truncated` fixtures return typed `Err` (`panicked = False`, inline UI error banner visible) | Valid parse + zero panics | **PASS** |

---

## 7. Five Analytical Localizers Verification (`5/5 PASS`)

| # | Localizer | Tier | Ground-Truth Test Case | Exact Measured Result | Null-Test FP | Verdict |
| :-: | :--- | :-: | :--- | :--- | :-: | :-: |
| **1** | **Stereo TDOA Bearing (`GCC-PHAT`)** | **A** | DCLDE 2027 5-ch Cape Cod Bay FLAC + Calibrated `+x 60.0°` Stereo | Measured **`60.00°`** (`err 0.00°`); **`20`** real bearings on DCLDE 2027 multi-ch FLAC | **0** | **PASS** |
| **2** | **2D Localizer (Beamformer + Gauss-Newton)** | **B** | Calibrated 4-ch `1.5 m` Linear Array (`60.0°`) | Beam peak **`60.0°`** (`err 0.0°`); `localize_2d_converged = True` | **0** | **PASS** |
| **3** | **3D Volumetric TDOA + GDOP** | **B** | 4-Hydrophone Tetrahedral Array (exact source `[42.0, -18.5, -25.0] m`) | Position error **`0.0 m`**, residual **`0.0 ms`**, `converged = True` | **0** | **PASS** |
| **4** | **Moving-Boat TMA (Kalman-RTS)** | **B** | 5-Leg Towed-Array Bearing Track (exact target `[150.0, 220.0] m`) | Position error **`0.0 m`**, residual **`0.0°`**, `primary_side = starboard` | **0** | **PASS** |
| **5** | **Single-Hydrophone Multipath Ranging** | **B** | Calibrated `4.00 ms` Phase-Inverted Surface Echo (`z_h = 15 m`, `H = 100 m`) | Measured lag **`4.00 ms`** (`err 0.0 ms`), slant range **`175.0 m`**, `confidence = 0.99`; noise & sine null confidence **`0`** | **0** | **PASS** |

---

## 8. 120 FPS WebGL2 LTSA-Underlay, 2× Buffered Panning & Human-First Ergonomics E2E Benchmarks (`7/7 PASS`)

Automated Playwright end-to-end verification (`part3_playwright_e2e` in `verify_external_ground_truth_all_25.json`) audited Soniclet's Wave 1–2 WebGL2 graphics pipeline, human-first workstation ergonomics, PCEN submode (#13), `.pgdf` UI import, and YAWN AI Studio across **6** theme × viewport cells (`1280×720`, `1366×768`, `1600×960` × `Obsidian` and `Daylight`):

| E2E Verification Check | Measured Telemetry & Assertions | Verdict |
| :--- | :--- | :---: |
| **1. Initial Demo Load & LTSA Underlay** | `tileIpcCount = 1`, `texUploadCount = 1`, `renderCount = 2` (instantaneous LTSA underlay + `2×` buffered panning canvas ready) | **PASS** |
| **2. Zero-IPC Sliders & GPU Frequency Zoom** | Across Brightness/Contrast/Min-Max dB/Colormap drags and GPU `Alt+Scroll` / Y-ruler frequency zoom: **`dTileIPC = 0`**, **`dTexUpload = 0`**, `dRender = 7` | **PASS** |
| **3. Wave 1–2 Human-First Ergonomics** | 4-tool pill (`Select (S) / Pan (P) / Zoom (Z) / Trace (C)`), minimap drag, `Auto-dB (A)`, `Ctrl+G` Go To Time popover, and right-click context menu all verified live | **PASS** |
| **4. PCEN Workspace Submode (#13 of 14)** | `PCEN` submode visible, selectable among all 14 Workspace submodes (incl. `Glass-Box`), and parameter-adjustable in real time | **PASS** |
| **5. Direct `.pgdf` Binary Import in UI** | Valid whistle & click `.pgdf` binaries imported cleanly; corrupt `.pgdf` displays typed inline error without crashing UI | **PASS** |
| **6. AI Studio YAWN Suite** | Interactive `PR-AUC` badge, `Threshold-vs-F1` SVG curve, interactive threshold slider, 1-click Apply Threshold, and 2D Segmentation-Mask ONNX scan all verified | **PASS** |
| **7. Responsive Theme Matrix (`6/6` Cells)** | `0 px` horizontal overflow across `1280×720`, `1366×768`, and `1600×960` in both `Obsidian` and `Daylight`; **`0` unexpected console errors**, **`0` page errors**, **`0` HTTP 404s** | **PASS** |

---

## 9. Core Metrology, 300-DPI Verification Charts & 1-to-1 Cross-Tool Proofs

### 9.1 Gold-Standard Metrology Pillars & Real-World Dataset Catalog
1. **Double-Precision (`f64`) Parseval-Calibrated Spectral Physics:** All Welch PSD estimates, `.tf` hydrophone transfer interpolations, ISO 18405 broadband metrics, IEC 61260-1 decidecade bands, MANTA Hybrid Millidecade Spectra (HMS), PCEN AGC smoothing, Wiener denoising, Morlet wavelet/cepstrograms, and zero-phase `filtfilt`/`sosfiltfilt` filters execute in IEEE 754 `f64`. WebGL2 `R32F` display tiles store `f32` strictly for GPU rendering (`9.388e-07 dB` max residual against `f64` SciPy).
2. **Exact Dual Calibration Modes & Lossy Codec Guardrails:** Supports **Scripps Triton Parity Mode** (raw ADC counts + MATLAB interior symmetric `hanning(N)` + `.tf` linear/extrapolated sensitivity) and **ISO 18405:2017 (Water, p₀ = 1 µPa) / ISO 1683:2015 (Air, p₀ = 20 µPa)**, while magic-byte sniffing flags lossy codecs (`.ogg`, `.mp3`, `.m4a`) with `calibration_reliable = false`.

| Real File / Artifact | Provenance | Container | Sample Rate | Ch | Duration | Open Time | Diagnostics |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `dclde2011/bottlenose_Qx_Tt_SC03.wav` | DCLDE 2011 / NOAA NCEI | WAV (RIFF) | 192,000 Hz | 1 | 1.96 s | 1.43 ms | Clean (`0` warnings) |
| `dclde2011/bottlenose_palmyra_192k.wav` | DCLDE 2011 / NOAA NCEI | WAV (RIFF) | 192,000 Hz | 1 | 10.48 s | 1.24 ms | Clean (`0` warnings) |
| `dclde2011/melonheaded_palmyra_192k.wav` | DCLDE 2011 / NOAA NCEI | WAV (RIFF) | 192,000 Hz | 1 | 2.34 s | 1.39 ms | Clean (`0` warnings) |
| `dclde2011/spinner_palmyra_1.wav` | DCLDE 2011 / NOAA NCEI | WAV (RIFF) | 192,000 Hz | 1 | 8.00 s | 1.34 ms | Clean (`0` warnings) |
| `dclde2011/spinner_palmyra_192k.wav` | DCLDE 2011 / NOAA NCEI | WAV (RIFF) | 192,000 Hz | 1 | 12.00 s | 1.26 ms | Clean (`0` warnings) |
| `dclde2013/NOPP6_EST_20090328_000000_CH10.wav` | DCLDE 2013 / NOAA NEFSC SBNMS | WAV (RIFF) | 2,000 Hz | 1 | 900.00 s | 0.20 ms | Clean (`0` warnings) |
| `dclde2027/ccb_multi_20190215_155344Z.flac` | DCLDE 2027 / NOAA Cape Cod Bay | FLAC | 2,000 Hz | 5 | 375.16 s | 0.34 ms | Clean (`0` warnings) |
| `dclde2027/ccb_multi_20190215_160000Z.flac` | DCLDE 2027 / NOAA Cape Cod Bay | FLAC | 2,000 Hz | 5 | 900.00 s | 0.23 ms | Clean (`0` warnings) |
| `SanctSound_PM01_01_671895593_200331110927.flac` | NOAA SanctSound PM01 (Hawaiian Reef/Humpback) | FLAC | 48,000 Hz | 1 | 3,600.00 s | Streamed | Clean (`0` warnings) |
| `SanctSound_PM01_02_671129638_201003170002.flac` | NOAA SanctSound PM01 (`ships.csv` Vessel/NoShip) | FLAC | 48,000 Hz | 1 | 3,600.00 s | Streamed | Clean (`0` warnings) |
| `terrestrial/birdnet_soundscape.wav` | Cornell BirdNET-Analyzer | WAV (RIFF) | 48,000 Hz | 1 | 120.00 s | 0.41 ms | Clean (`0` warnings) |
| `terrestrial/cold_forest_daylight.wav` | `scikit-maad` | WAV (RIFF) | 44,100 Hz | 1 | 59.99 s | 0.29 ms | Clean (`0` warnings) |
| `terrestrial/spinetail.wav` | `scikit-maad` | WAV (RIFF) | 44,100 Hz | 1 | 19.54 s | 0.44 ms | Clean (`0` warnings) |
| `terrestrial/avian dawn chorus (site α) #1 [48k].ogg` | Transcoded from BirdNET WAV | OGG (Vorbis) | 48,000 Hz | 1 | 15.01 s | 1.81 ms | Lossy cal warning emitted |

- **Ancillary Calibration & Reference Artifacts:** `646_110729_A_HARP.tf` (`448` pts), `638_110701_B_HARP.tf` (`380` pts), `upcall_detection_log.csv`, NOAA SanctSound `PM01_02_ships.csv`, and `SanctSound_CI01_01_BB_1h.csv` / `OL_1h.csv`.

### 9.2 Spectral, Calibration & Zero-Phase Filter Parity (DCLDE 2013 Real Marine WAV)

| Physics Quantity | Independent Reference | Max Residual | Status |
| :--- | :--- | ---: | :--- |
| **Welch PSD (Triton `hanning(1024)`, raw ADC counts)** | `scipy.signal.welch` + exact MATLAB `hanning(N)` | `7.105e-15 dB` (RMS `1.614e-15 dB`) | **PASS (< 1e-5 dB)** |
| **Welch PSD (Periodic Hann)** | `scipy.signal.welch` (`hann(1024, sym=False)`) | `7.105e-15 dB` | **PASS (< 1e-5 dB)** |
| **Welch PSD + Real Scripps HARP `.tf` (`646_110729_A_HARP.tf`)** | `scipy.signal.welch` + `numpy.interp` | `1.421e-14 dB` | **PASS (< 1e-5 dB)** |
| **Spectrogram Tile Column (`f32` WebGL2 storage)** | `scipy.signal.spectrogram` (`f64`) | `9.388e-07 dB` | **PASS (< 1e-4 dB)** |
| **ISO 18405 `SPL_rms` / `SPL_peak` / `SPL_pk-pk` / `SEL`** | Exact ISO 18405:2017 definitions | `5.059e-12 dB` | **PASS (< 1e-5 dB)** |
| **Zero-Phase FIR `filtfilt` (65-tap 80–400 Hz BP)** | `scipy.signal.filtfilt` (odd reflection) | `3.439e-16` rel RMS diff | **PASS** |
| **Zero-Phase Butterworth `sosfiltfilt` (4th-order 400 Hz LP)** | `scipy.signal.sosfiltfilt` | `1.488e-16` rel RMS diff | **PASS** |
| **IEC 61260 Decidecade & MANTA Hybrid Millidecades** | ISO 18405 / Martin et al. (2021) | `20` decidecades, `796` HMS bins | **PASS** |

![Figure 9.1 — Welch PSD & Real Scripps HARP .tf Calibration Overlay (Soniclet vs. SciPy / MATLAB Triton)](../assets/validation_charts/fig1_psd_tf_overlay.png)

![Figure 9.2 — Zero-Phase FIR filtfilt & Butterworth sosfiltfilt Waveform Comparison (Soniclet vs. SciPy)](../assets/validation_charts/fig2_zerophase_filter_comparison.png)

![Figure 9.3 — ISO 18405 Soundscape Spectrum: IEC 61260-1 Decidecade Bands & MANTA Hybrid Millidecade Spectra (HMS)](../assets/validation_charts/fig3_soundscape_hms_decidecade.png)

### 9.3 Ecoacoustic Indices, 6-Class AI Studio & Native Rust vs. Python Performance

| Real Terrestrial Recording | ACI (SL / maad) | ADI (SL / maad) | AEI (SL / maad) | BI (SL / maad) | NDSI (SL / maad) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `terrestrial/cold_forest_daylight.wav` | 149.83 / 149.02 | 2.261 / 2.262 | 0.161 / 0.159 | 55.75 / 5.62 | 0.989 / 0.914 |
| `terrestrial/spinetail.wav` | 184.44 / 183.62 | 1.919 / 1.912 | 0.475 / 0.479 | 106.37 / 9.22 | 0.999 / 0.998 |
| `terrestrial/birdnet_soundscape.wav` | 151.78 / 151.38 | 1.858 / 1.858 | 0.504 / 0.504 | 27.94 / 2.59 | -0.233 / -0.247 |

![Figure 9.4 — Ecoacoustic Biodiversity Indices (ACI, ADI, AEI, NDSI) Comparison: Soniclet vs. scikit-maad across 3 Real Terrestrial Soundscapes](../assets/validation_charts/fig4_ecoacoustic_indices_comparison.png)

| Model Architecture | Train Time | Val Accuracy | Macro-F1 | Macro ROC-AUC | `tract-onnx` Max Diff | Python `onnxruntime` Max Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Agile Few-Shot MLP (64-unit ReLU)** | `226.8 ms` | **`87.5%`** | `0.875` | `0.967` | `2.682e-07` | `1.565e-07` |
| **2D Spectrogram CNN (32×32 Mel)** | `1645.1 ms` | **`93.1%`** | `0.931` | `1.000` | `7.451e-07` | `5.960e-08` |

![Figure 9.5 — 6-Class Real Bioacoustic AI Studio Benchmark: Confusion Matrices, Macro-F1 / ROC-AUC, Held-Out Similarity (cos = 0.9897) & ONNX Parity](../assets/validation_charts/fig5_ai_benchmark_and_onnx_parity.png)

| Real-Data Workload (Median of 5 Isolated Runs) | Soniclet Rust | Python / SciPy | Speedup | Rust Peak RAM | Python Peak RAM | RAM Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LTSA (DCLDE 2013, 900 s @ 2 kHz)** | `169.86 ms` | `967.11 ms` | **`5.69×`** | `33.11 MB` | `161.19 MB` | **`4.87×`** |
| **LTSA (DCLDE 2011, 192 kHz Odontocete)** | `53.79 ms` | `901.57 ms` | **`16.76×`** | `36.16 MB` | `167.90 MB` | **`4.64×`** |
| **Calibrated Metrics (DCLDE 2013, 900 s)** | `69.40 ms` | `1668.90 ms` | **`24.05×`** | `52.30 MB` | `224.02 MB` | **`4.28×`** |
| **Calibrated Metrics (DCLDE 2011, 192 kHz)** | `76.81 ms` | `1776.17 ms` | **`23.12×`** | `58.65 MB` | `279.53 MB` | **`4.77×`** |
| **BLED Detector (DCLDE 2013, 900 s)** | `36.51 ms` | `931.27 ms` | **`25.51×`** | `52.39 MB` | `202.27 MB` | **`3.86×`** |
| **BLED Detector (DCLDE 2011, 192 kHz)** | `147.79 ms` | `924.57 ms` | **`6.26×`** | `57.48 MB` | `214.02 MB` | **`3.72×`** |

![Figure 9.6 — Native Rust vs. Python/SciPy Wall-Clock Speedup (5.69x–25.51x) & OS Peak RAM Reduction (3.72x–4.87x)](../assets/validation_charts/fig6_rust_speed_and_ram_benchmark.png)

### 9.4 1-to-1 Cross-Tool Differential Proof (`12/12 PASS`), Full-File Coverage (A1) & Coastal Reef Physics

Soniclet v1.0.0 is cross-verified directly against **LIVE headless MATLAB R2026b** running Scripps Triton's `SPICE-Detector` (`TPWS1.mat`: `428 vs 428`, `F1 = 1.0000`, `5.2 μs` timing MAE on DCLDE 2011; `121 vs 122`, `F1 = 0.9959`, `10.5 μs` timing MAE on anonymized 96 kHz Coastal SoundTrap Reef), Welch PSD + HARP `.tf` (`1.354e-14 dB` / `2.842e-14 dB`), and exact 5th-order `butter(5, ...)` (`1.426e-12 dB` BP5 / `2.154e-13 dB` LP5), plus **LIVE `scikit-maad 1.5.2`**, **PAMGuard**, **Raven Pro / BirdNET**, and **PyPAM** (full ledger in [`docs/One_to_One_Cross_Tool_Proof.md`](One_to_One_Cross_Tool_Proof.md)):

- **100% Full-File Detection Coverage (A1):** Verified across **6/6 five-minute bins** (`0–30 min`) on anonymized **96 kHz Coastal SoundTrap Reef Recording (30 min, 345 MB)** (`153,884` SPICE clicks and `57,185` classified clicks), backed by a 500-bin `density_histogram`, progressive uniform temporal-stratified `20,000`-box UI display cap, and lossless scientific TPWS export (`500,000` engine / `1,000,000` CLI).
- **2–200 kHz Snapping-Shrimp Cavitation Veto & Unbiased Median-Welch (`+1.5917 dB`):** Opens 345 MB high-rate files in `< 200 ms`, rejects `≥ 85%` of broadband alpheid cavitation snaps while preserving `≥ 90%` of `130 kHz` NBHF porpoise clicks, removes **`2.29–9.89 dB`** of impulsive PSD upward bias on coastal reef baselines, and quantifies `427–491 snaps/min` reef ecology (Everest et al. 1948; Au & Banks 1998; Versluis et al. 2000; Lillis et al. 2017).

![Figure 9.7 — All 19 Core Acoustic Detectors Cross-Validated (19/19 PASS) & Native Rust Runtime](../assets/validation_charts/fig7_all_19_detectors_validation.png)

![Figure 9.8 — 1-to-1 Cross-Tool Differential Proof vs Live MATLAB R2026b Triton, PAMGuard, Raven/BirdNET, PyPAM & scikit-maad 1.5.2](../assets/validation_charts/fig8_one_to_one_cross_tool_proof.png)

---

## 10. Visual Truth, Pixel-to-Physics Registration (V1–V14), 4-Way Cross-Surface Parity & 5-Format Round-Trip

To guarantee that every visual overlay sits pixel-accurately on top of the true acoustic energy in WebGL2—and that Desktop, WebAssembly, CLI, and Flowchart DAG agree 1-to-1—Soniclet was audited end-to-end via [`scripts/verify_visual_truth.py`](../scripts/verify_visual_truth.py) (`--strict`, **28/28 captures PASS**, **`0` console/page errors**) and dedicated Rust cross-surface / round-trip integration tests (complete ledger in [`docs/VISUAL_AND_SYSTEM_VERIFICATION.md`](VISUAL_AND_SYSTEM_VERIFICATION.md)):

| Visual / System Defect Audited | Root-Cause Engineering Fix | Measured Post-Fix Verification | Verdict |
| :--- | :--- | :--- | :---: |
| **V2 — Half-Window STFT Shift** | Symmetric half-window reflection halo + exact OpenGL texel-edge bounds (`exact_stft_tile_bounds`) in `engine.rs` | Linear whistle median **`0.28 px`**, Clicks Zoom **`-0.28 px`**, Baleen center shift **`0.75 px`** | **PASS** |
| **V3 — Slaney Mel & Log-Freq Mapping** | WebGL2 shader `u_texYScale` (`0=linear, 1=mel, 2=log`) + exact Slaney inverse `(yNorm*(rows+1)-0.5)/rows` | Mel whistle median **`0.53 px`**; Log-Freq X-crossing **`0.07 px`** (median **`1.88 px`**) | **PASS** |
| **V4 — Wavelet Scale & Chunk Seams** | Continuous CWT threshold raised to `262,144` frames + `-10*log10(sr)` calibrated dB normalization | Smooth continuous Morlet Wavelet scalogram; ridge alignment median **`1.38 px`** | **PASS** |
| **V5 — Glass-Box Track 1–4 Alignment** | Exact `w-11` / `flex-1` / `w-12` flex gutters (`padL=0, padR=0`) across Tracks 1–4 + calibrated `dbUnitLabel` | Track 1–4 horizontal gutter mismatch **`0.00 px`**; Split Curtain **`dTileIPC = 0`, `dTexUpload = 0`** | **PASS** |
| **V6 — Detection Microscope SPWVD & Q4** | Corrected Q3 SPWVD column-major stride (`col * rows + srcRow`), peak crosshair, pill-backed Q1/Q2 markers & compact Q4 | All **8/8** Au 1993 metrics visible; Q3 tracks chirp ridge cleanly; HiDPI `dpr = 2` double-click verified | **PASS** |
| **V8 & V10 — Sperm IPI & Shrimp Veto Telemetry** | Centered 256-sample LF/HF spectral check on click peak (`sperm_ipi.rs`) + populated `telemetry.vetoed_candidates` | Sperm IPI **`TP = 7/7, F1 = 1.000`** (`4.50 ms` IPI); Coastal Reef emits **`21` vetoed shrimp markers** | **PASS** |
| **V11 & V13 — 3D CRLB / TMA Ellipses & YIN `f₀`** | Rendered 3D TDOA 95% CRLB + TMA Fisher ellipses (`ClickQaView.tsx`); tightened YIN voiced gate (`cmndf < 0.22`) | 3D err **`0.02 m`** with `±σ` ellipse; TMA starboard **`0.00°`** residual; clean voiced `f₀` contours | **PASS** |
| **4-Way Cross-Surface & 5-Format Round-Trip** | `milestone3_four_way_surface_parity_cli_matches_core_engine`, `milestone3_export_reimport_roundtrip_all_five_formats`, `milestone3_engine_flowchart_tf_calibration_and_ultrasonic_playback` | Shared `soniclet-engine` crate (Desktop + WASM single source of truth), CLI ↔ Core exact, Engine ↔ Flowchart exact; `5/5` formats (`Raven TSV`, `JSON`, `TPWS1.mat`, `Tethys XML 105k`, `.pgdf`), `.tf +72.0 dB` shift, `384 kHz` `0.1x` & `127 kHz` heterodyne | **PASS** |

![Figure 10.1 — Glass-Box 4-Track Verification (0.00 px alignment) with GPU Split Curtain comparing Raw STFT vs 4-Stage WMD Denoised audio](../assets/screenshots/glassbox_split_curtain.png)

![Figure 10.2 — 4-Quadrant Detection Microscope: Q1 Waveform/Hilbert, Q2 Calibrated PSD, Q3 Analytic SPWVD portrait, and Q4 Au 1993 8-metric scorecard](../assets/screenshots/detection_microscope_4q.png)

![Figure 10.3 — 3D Volumetric TDOA (95% CRLB ellipse) & Moving-Boat TMA (crossing rays & Fisher uncertainty ellipse)](../assets/screenshots/localization_3d_tma.png)

---

## 11. Complete Categorized Bibliography Summary (`79` Live-Verified References)

All **79** live-verified BibTeX references (`Soniclet`, `Standards`, `Papers`, `Datasets`, `Software & Crates`) are stored in the Single Source of Truth registry [`crates/soniclet-core/data/gold_standard_provenance.json`](../crates/soniclet-core/data/gold_standard_provenance.json) and synchronized byte-for-byte into [`docs/REFERENCES.bib`](REFERENCES.bib) (verified by `scripts/sync_provenance_registry.py --check`):

- **Standards (`4`):** ISO 18405:2017 Underwater Acoustics; ISO 1683:2015 Preferred Reference Values; IEC 61260-1:2014 Fractional-Octave Filters; ANSI/ASA S1.11-2014.
- **Peer-Reviewed Bioacoustics, DSP & Ocean Physics Papers (`36`, incl. `lostanlen2019pcen`):** Welch (1967), Gustafsson (1996), Lostanlen et al. (2019, *Per-Channel Energy Normalization: Why and How*, IEEE SPL 26(1), 39–43, `10.1109/LSP.2018.2878620`), Wiggins & Hildebrand (2007), Gillespie et al. (2008), Martin et al. (2021) HMS, Helble et al. (2012) GPL, Solsona-Berga et al. (2020) DetEdit, Oswald et al. (2007) ROCCA, Gordon (1991) & Growcott et al. (2011) Sperm Whale IPI, Everest et al. (1948), Au & Banks (1998), Versluis et al. (2000), Lillis et al. (2017) Snapping Shrimp, Wilden et al. (1998), Fitch et al. (2002), Tyson et al. (2007), Sun (2002) NLP/SHR, Thode (2004), Nosal & Frazer (2006) Multipath/TMA, FitzGerald (2010) HPSS, Francois & Garrison (1982) Seawater Absorption, Kahl et al. (2021) BirdNET, Pieretti et al. (2011) ACI, Villanueva-Rivera et al. (2011) ADI/AEI, Boelman et al. (2007) BI, Kasten et al. (2012) NDSI, Biemann (2006) Chinese Whispers, Bergler et al. (2019), Kirsebom et al. (2020), Cortopassi (2006), Mikhalev (1997), D'Souza et al. (2023), Cannam et al. (2010), Cornell Raven Pro.
- **Open-Access Datasets (`9`):** NOAA NCEI Passive Acoustic Data Collection (`10.25921/PF0H-SQ72`), DCLDE 2011–2027, NOAA SanctSound, MANTA (`10.3389/fmars.2021.703650`), WHOI Watkins, Orcasound, DOSITS, Xeno-canto, Macaulay Library.
- **Reference Bioacoustic Software & Rust Crates (`29`, incl. `palmer2023yawn`):** Scripps Triton, PAMGuard, Palmer (2023, *SoundAnalytics / YAWN*, `https://github.com/JPalmerK/YAWN_functions`), BirdNET-Analyzer, Sonic Visualiser, PyPAM, `scikit-maad`, SciPy, ONNX Runtime, Tauri v2, React Flow, `tract-onnx`, `Symphonia`, `realfft`, `rayon`, `cpal`, `rusqlite`, and core Rust/font dependencies.
- **Soniclet Software Citation (`1`):** Saravanan, A. (2027), *Soniclet v1.0.0*, Zenodo DOI [`10.5281/zenodo.25562296`](https://doi.org/10.5281/zenodo.25562296).

---

## 12. Complete 1-on-1 Cross-Tool Proof Matrix — All AI & All Features (44/44 PASS)

Reproducibly generated by [`scripts/verify_one_to_one_all_features.py`](../scripts/verify_one_to_one_all_features.py) against live external reference packages (`NumPy 2.5.5`, `SciPy 1.18.1`, `scikit-learn 1.10.0`, `librosa 1.0.1`, `onnxruntime 1.32.0`, `scipy.io.loadmat`, `scipy.io.wavfile`, and Python `xml.etree.ElementTree` / `struct.unpack`), synchronized into `crates/soniclet-core/data/gold_standard_provenance.json` and surfaced interactively in the in-app **Gold-Standard Proof Hub (Tab 5)**.

### Four Real-World Rust Defects Caught & Fixed First (Golden Rule of 1-on-1 Proof)

| # | Module & File | Defect Exposed by 1-on-1 External Proof | Permanent Fix & Verified Post-Fix Parity |
| :-: | :--- | :--- | :--- |
| **1** | **STFT Wiener Denoise** (`crates/soniclet-dsp/src/denoise.rs`) | Unpadded periodic Hann (`win[0]=0`, `win[1]^2≈8e-11`) caused a `1802.5×` edge spike at sample index `1`, collapsing full-file SNR to `-37.1 dB`. | Added `nfft/2` odd-reflection padding before STFT/ISTFT overlap-add + full-signal regression test; now matches NumPy STFT Wiener within **`5.55e-16`** across all `32,000` samples (`+9.02 dB` SNR gain). |
| **2** | **Tethys ITIS Lookup** (`crates/soniclet-store/src/tethys.rs`) | Scientific binomial `"Ziphius cavirostris"` fell through to generic `180403` instead of Cuvier's beaked whale (`180498`). | Added scientific genus/binomial aliases (`ziphius`, `cavirostris`, `physeter`, `eubalaena`, `megaptera`, `phocoena`, `orcinus`) + unit test; `ElementTree` verifies exact `180426`/`180498` across `105,000` rows. |
| **3** | **WMD X-Crossing Tracker** (`crates/soniclet-detect/src/pamguard.rs`) | Steep `±6.7 kHz/s` crossing whistles swapped IDs because Pass 1 damped the first track's slope on merged crossing bins while Pass 2 froze only the second track. | Froze kinematic `slope_hz_s` symmetrically for **both** opposing-slope tracks inside shared crossing zones (`consec_shared < 6`); recovers `2/2` unswapped X-crossing whistles (`F1 = 1.000`). |
| **4** | **Nonlinear Frequency Jump** (`crates/soniclet-detect/src/nonlinear.rs`) | Instantaneous pitch jumps landing inside a single YIN frame window were missed when that lone straddling frame lost voicing. | Added `gap in 0..=1` straddling-frame tolerance + shift-invariance unit test; detects all `5/5` NLP phenomena with `0` null-sine & `0` null-noise FPs. |

### AI & Machine Learning Studio (11/11 Modules)

| ID | Module | Soniclet Measured | External Reference Tool | Delta / Error | Tolerance | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :-: |
| `ai-rocca-50` | ROCCA 50-Feature Contour Extractor | 50 features (infl=3, steps=12) | Independent Python Oswald (2007/2013) + NumPy 2.5.5 | `max abs(Δ) = 7.11e-15` | `<= 1e-6 & exact integer counts` | **PASS** (0.0 ms) |
| `ai-rocca-rf-ood` | ROCCA Random Forest & OOD Rejection | Acc=100.0%, OOD=10/10 (100%) | scikit-learn 1.10.0 RandomForestClassifier | `abs(ΔAcc)=0.0%, Σp err=2.2e-16` | `abs(ΔAcc) <= 10%, Σp err < 1e-9, 100% OOD` | **PASS** (1.4 ms) |
| `ai-agile-mlp-math` | Agile MLP Forward, Backprop & Convergence | Val Acc=100.0%, fwd/grad verified | NumPy 2.5.5 + scikit-learn 1.10.0 MLPClassifier | `fwd=6.00e-08, grad=4.16e-08` | `fwd < 1e-6, grad < 1e-5, Acc >= 95%` | **PASS** (6.3 ms) |
| `ai-hard-negative-mining` | Zero-Leakage Hard-Negative Mining & Jitter | 0% overlap, F1 0.576->1.000, AP 1.000->1.000 | Independent Interval Guard & PR-AUC Verifier (NumPy 2.5.5) | `ΔF1=+0.424, ΔAP=+0.000` | `0% leakage, ΔF1 > +0.05` | **PASS** (2.2 ms) |
| `ai-spec-cnn-math` | 2D Spectrogram CNN Forward, Gradients & Convergence | 4-Class Val Acc=100.0%, Conv2D/Pool/GAP | SciPy 1.18.1 correlate2d + NumPy 2.5.5 central FD | `fwd=5.36e-08, grad=1.27e-07` | `fwd < 1e-5, grad < 1e-4, Acc >= 90%` | **PASS** (20.1 ms) |
| `ai-onnx-classifiers` | ONNX Runtime Classifiers (Agile MLP & 2D CNN) | tract-onnx MLP/CNN exact match | Microsoft ONNX Runtime 1.32.0 | `MLP=1.19e-07, CNN=2.56e-09` | `max abs(Δ) < 1e-5` | **PASS** (13.8 ms) |
| `ai-onnx-seg2d-mask` | ONNX 2D Segmentation Mask & Contour Extractor | 1 contour, IoU=1.000, 50 ROCCA feats, null=0 | ONNX Runtime 1.32.0 + SciPy 1.18.1 ndimage.label | `mask abs(Δ)=5.96e-08, IoU=1.0000` | `mask < 1e-5, IoU = 1.000, null = 0` | **PASS** (1.3 ms) |
| `ai-pca-similarity-cw` | Convergent 2D PCA, Similarity Index & Chinese Whispers | EVR=[0.8000,0.1438], CW ARI=1.000 | scikit-learn 1.10.0 PCA & adjusted_rand_score + NumPy | `PCA max abs(Δ)=6.66e-16, cos=1.23e-07` | `PCA < 1e-7, cos < 1e-6, ARI >= 0.95` | **PASS** (0.4 ms) |
| `ai-eval-metrics` | AI Evaluation Metrics (PR-AUC, ROC-AUC, F1, ECE, Temp) | F1=0.8381, ROC=1.0000, AP=0.8529 | scikit-learn 1.10.0 metrics + NumPy ECE | `max abs(Δ)=2.96e-08` | `max abs(Δ) < 1e-6 & NLL strictly drops` | **PASS** (0.1 ms) |
| `ai-encounter-fusion` | delphinID Encounter Fusion & Contact Collator | Encounter Acc=75.0% vs single 61.0% | Independent Python Bayesian Log-Odds Verifier | `posterior abs(Δ)=0.00e+00, gain=+14.0%` | `posterior < 1e-9, gain > +8%, veto active` | **PASS** (0.1 ms) |
| `ai-geo-prior` | Bioacoustic Geo-Temporal Species Prior | Reweighted=[0.762,0.000,0.238,0.000] | Independent Bayesian Prior Math (NumPy 2.5.5) | `meta=1.21e-08, prob=1.42e-08` | `max abs(Δ) < 1e-6, OOB=0.0, Σp=1.0` | **PASS** (0.0 ms) |

### Localization & Underwater Sonar Physics (6/6 Modules)

| ID | Module | Soniclet Measured | External Reference Tool | Delta / Error | Tolerance | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :-: |
| `loc-stereo-gcc-phat` | Stereo TDOA GCC-PHAT Bearing Localizer | TDOA=-0.5000 ms, θ=67.976° | SciPy 1.18.1 / NumPy FFT GCC-PHAT | `abs(Δt)=0.00 µs, abs(Δθ)=0.0000°` | `< 100 µs & < 0.05°` | **PASS** (0.3 ms) |
| `loc-2d-tdoa-beamformer` | 2D TDOA Gauss-Newton & Delay-and-Sum Beamformer | (180.00,140.00) m, BF=68.0° | SciPy 1.18.1 optimize.least_squares | `pos=1.381e-10 m, BF abs(Δθ)=0.02°` | `pos < 0.05 m, BF < 1.0°` | **PASS** (2.2 ms) |
| `loc-3d-tdoa-crlb` | 3D Volumetric TDOA, CRLB Uncertainty & 4-Hyd Dual-Root | pos err=1.33e-12m, MC95=96.5% | SciPy 1.18.1 least_squares + Analytic Fisher CRLB | `pos=1.33e-12 m, σ95 rel=0.000%` | `pos < 0.05m, σ95 < 5%, MC95 in [90,99]%` | **PASS** (33.7 ms) |
| `loc-tma-kalman-rts` | Moving-Boat TMA Bearings-Only & Kalman-RTS Smoother | TMA=(250.00,220.00) m, side=starboard | Independent NumPy 2.5.5 RTS Smoother & TMA Geometry | `TMA=0.000 m, RTS abs(Δ)=2.49e-14` | `TMA < 0.5 m, RTS < 1e-5, L/R disambiguated` | **PASS** (0.0 ms) |
| `loc-multipath-range` | Single-Hydrophone Multipath Image-Source Ranging | R=2532.56 m, Δt=50.542 ms | Exact Lloyd-Mirror Image-Source Slant-Range Equations | `ΔR=1.527%, Δt=0.0036 ms` | `ΔR < 2.0%, Δt < 0.10 ms` | **PASS** (2.6 ms) |
| `phys-sonar-absorption-speed` | Francois-Garrison (1982), Mackenzie (1981) & Sonar TL | 5 α(f,T,S,pH,z) + 4 c(T,S,z) + 3 TL regimes | Exact Francois-Garrison (1982) & Mackenzie (1981) Equations | `α=0.00e+00 dB/km, c=0.00e+00 m/s, TL=9.24e-06 dB` | `α < 1e-4, c < 1e-3, TL < 1e-3` | **PASS** (0.0 ms) |

### Detectors & PAMGuard Engines (6/6 Modules)

| ID | Module | Soniclet Measured | External Reference Tool | Delta / Error | Tolerance | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :-: |
| `det-mht-click-train` | PAMGuard Adaptive MHT Click Train Detector | 2 trains (ICIs=[80.0, 140.0] ms), rej 5 shrimp / 6 echo | Calibrated 2-Train Interleaved Ground Truth (80 & 140 ms) | `ICI max abs(Δ) = 0.00 ms` | `2 trains, ICI < 2.0 ms, shrimp & echo rejected` | **PASS** (0.1 ms) |
| `det-matched-template` | PAMGuard Matched Template Click Classifier | r_match=0.998460, r_rej=0.055470 | Independent NumPy 2.5.5 Normalized Cross-Correlation | `max abs(Δ) = 2.22e-16` | `max abs(Δ) < 1e-9 & ratio passed` | **PASS** (0.0 ms) |
| `det-wmd-4stage-crossing` | PAMGuard 4-Stage Whistle Denoiser & X-Crossing Tracker | 2/2 tracks (up+down unswapped), F1=1.000 | Calibrated X-Crossing Whistle GT (5<->13 kHz) + SciPy | `TP=2, FP=0, FN=0 (Δbg=-80.8 dB)` | `F1 = 1.000, 2/2 unswapped tracks` | **PASS** (20.5 ms) |
| `det-gpl-bled` | GPL (Helble 2012) & Band-Limited Energy Detector (BLED) | GPL=2/2 (null=0), BLED=2/2 (null=0) | Calibrated 2-Call Chirp GT + Null Noise Floor | `F1=1.000 (0 FP, 0 FN)` | `F1 = 1.000 & 0 null FP` | **PASS** (2.9 ms) |
| `det-nonlinear-nlp` | Nonlinear Vocalizations Detector (NLP #25) | 5/5 phenomena, null_sine=0, null_noise=0 | Wilden (1998) / Fitch (2002) 5-Phenomena Calibrated GT | `5/5 TP, 0 null FP` | `5/5 phenomena & 0 null FP` | **PASS** (28.3 ms) |
| `det-specialized-suite` | Specialized Suite (Sperm IPI, Shrimp Tilt/Veto, Fin/Airgun/Ship/Fish/VAD/XCorr) | 8/8 PASS (IPI=4.50ms, shrimp_veto=True, dolphin_kept=True) | SciPy 1.18.1 Welch + Gordon (1991) + 6-Detector Null GT | `ΔIPI=0.000ms, ΔGordon=0.00e+00m` | `8/8 active TP & 0/6 null FP` | **PASS** (76.8 ms) |

### Core DSP & Pro Bioacoustics Toolkit (7/7 Modules)

| ID | Module | Soniclet Measured | External Reference Tool | Delta / Error | Tolerance | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :-: |
| `dsp-spwvd-analytic` | Analytic-Signal SPWVD (PAMGuard Wigner Plot) | FM chirp 33.0->48.0 kHz | SciPy 1.18.1 signal.hilbert + NumPy SPWVD | `max abs(Δ) = 1.90e-06 dB` | `max abs(Δ) < 1e-3 dB & Δf > 10 kHz` | **PASS** (0.1 ms) |
| `dsp-mel-librosa` | Slaney-Normalized Mel Spectrogram Filterbank | 32-band Mel (15x32 frames) | librosa 1.0.1 filters.mel(htk=True, norm='slaney') | `max abs(Δ) = 3.85e-06 dB` | `max abs(Δ) < 1e-4 dB` | **PASS** (0.6 ms) |
| `dsp-zero-phase-fft-filter` | Zero-Phase Arbitrary FFT Filter (PAMGuard Parity) | lag=0 samp, stopband=-181.2 dB | SciPy 1.18.1 / NumPy FFT Spectral Reference | `interior RMS=2.75e-06, lag=0` | `lag == 0, RMS < 0.01, stopband < -60 dB` | **PASS** (0.6 ms) |
| `dsp-hpss` | Harmonic-Percussive Source Separation (Fitzgerald 2010) | r_H=1.0000, P-click SNR=52.6 dB | Fitzgerald (2010) Partition-of-Unity + SciPy 1.18.1 | `recon abs(Δ)=3.44e-11, r_H=1.0000` | `recon < 1e-4, r_H > 0.95, sep >= 10 dB` | **PASS** (9.3 ms) |
| `dsp-pitch-yin-hnr` | YIN Pitch Tracker (f0) & Autocorrelation HNR | f0 MAE=0.91 Hz, HNR=24.4 dB | de Cheveigné (2002) YIN + Analytical Vibrato f0(t) | `f0 MAE=0.91 Hz` | `f0 MAE < 3.0 Hz, HNR > 18 dB` | **PASS** (2.7 ms) |
| `dsp-cwt-cepstrogram` | Morlet Wavelet CWT & Power Cepstrum / Cepstrogram | CWT pk=987.7 Hz, Cepstrum lag=4.000 ms | NumPy 2.5.5 FFT Real Cepstrum + Exact 1 kHz / 4.0 ms GT | `CWT=1.23%, Δq=0.0000 ms` | `CWT < 5%, Δq < 0.05 ms` | **PASS** (0.8 ms) |
| `dsp-wiener-denoise` | STFT Wiener Spectral-Gating Denoiser | SNR 7.6->16.6 dB (+9.0 dB), r=0.9962 | NumPy 2.5.5 STFT Wiener Reference + Exact SNR | `wave abs(Δ)=5.55e-16, ΔSNR=+9.02 dB` | `wave < 1e-6, ΔSNR >= +6 dB, r > 0.90` | **PASS** (2.4 ms) |

### External Third-Party Archival I/O & Cross-Surface Parity (6/6 Modules)

| ID | Module | Soniclet Measured | External Reference Tool | Delta / Error | Tolerance | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :-: |
| `io-tpws-matlab` | MATLAB Level-5 TPWS1.mat Exporter | MTT/MPP/MSN/MSP/f binary Level-5 .mat | SciPy 1.18.1 scipy.io.loadmat | `max abs(Δ) = 0.00e+00` | `max abs(Δ) < 1e-12` | **PASS** (0.5 ms) |
| `io-tethys-xml-multipart` | NOAA/SDSU Tethys XML (>100k Multi-Part Auto-Chunking) | 2 parts (100000+5000=105000) | Python stdlib xml.etree.ElementTree Parser | `Δrows = 0` | `exact 105,000 rows across 2 valid XML parts` | **PASS** (226.0 ms) |
| `io-pgdf-binary` | PAMGuard .pgdf Binary Spec Parser (fileFormat 6) | 3 clicks + 2 whistles parsed (UIDs 2001/1001) | Python stdlib struct.unpack('>iii') Big-Endian Spec Checker | `0 byte/field discrepancies` | `exact magic, format=6, 3+2 round-trip` | **PASS** (0.5 ms) |
| `io-raven-tf-wav` | Raven Pro TSV & External PCM16/F32 WAV Parity | 2/2 TSV rows, PCM16/F32 exact sample match | Python csv.DictReader + SciPy 1.18.1 scipy.io.wavfile | `PCM16=0.0e+00, F32=0.0e+00` | `max abs(Δ) == 0.0 & 0 TSV field loss` | **PASS** (2.3 ms) |
| `surf-flowchart-dag-parity` | Flowchart DAG Pipeline vs Direct Rust Core Parity | 6 nodes -> 2 events (FFT->Spec->BLED+Mel) | Direct Rust Core API Execution | `max abs(Δt) = 0.00e+00 s` | `exact count & abs(Δt) < 1e-9 s` | **PASS** (10.8 ms) |
| `surf-cli-core-parity` | Compiled soniclet-cli vs Direct Rust Core Parity | CLI detect=2/2, verify=20/20 | Direct Rust Core API + Pure JSON stdout Parser | `max abs(Δt) = 0.00e+00 s` | `exact count, abs(Δt) < 1e-6 s, 100% pure JSON` | **PASS** (360.0 ms) |

### Published-Paper Core Metrology & Bioacoustic Benchmark Proofs (#37–#44, 8/8 Modules)

| ID | Module | Peer-Reviewed Paper & Verified DOI | Soniclet Measured | External Reference & Residual | Tolerance | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `dsp-welch-iso18405` | Welch PSD, ISO 18405 SPL/SEL & Unbiased Median-Welch | Welch (1967), IEEE Trans. Audio; ISO 18405:2017; Merchant et al. (2015), MEE 6(3) (ISO 18405:2017 / DOI: 10.1111/2041-210X.12330) | Parseval=2.05e-12 dB, chi2_2=+1.5917 dB | SciPy 1.18.1 signal.welch + ISO 18405:2017 + chi^2_2 Exact — `PSD=2.18e-10 dB, ISO=1.78e-15 dB` | `PSD < 1e-9 dB, ISO < 1e-12 dB, med bias < 0.25 dB` | **PASS** (3.5 ms) |
| `dsp-hms-martin2021` | Hybrid Millidecade Spectra (HMS) & IEC 61260-1 Decidecades | Martin et al. (2021), JASA 149(1), 241-251; IEC 61260-1:2014 (DOI: 10.1121/10.0003324) | 1398 HMS bins, 29 decidecades | Martin et al. (2021) JASA Eq. & IEC 61260-1:2014 Base-10 Ratio — `HMS=1.42e-14 dB, Dec=1.42e-14 dB` | `level < 1e-9 dB, seam < 1e-9 Hz, ratio < 1e-12` | **PASS** (0.3 ms) |
| `dsp-pcen-lostanlen2019` | Per-Channel Energy Normalization (PCEN) | Wang et al. (2017), IEEE ICASSP; Lostanlen et al. (2019), IEEE SPL 26(1), 39-43 (DOI: 10.1109/LSP.2018.2878620) | 32x24 matrix, burst enhanced vs flat bg | librosa 1.0.1 librosa.pcen (Wang 2017 / Lostanlen 2019) — `max abs(Δ) = 1.33e-15` | `max abs(Δ) < 1e-10` | **PASS** (0.0 ms) |
| `dsp-ecoacoustic-indices` | Ecoacoustic Biodiversity Suite (ACI, ADI, AEI, BI, NDSI) | Pieretti et al. (2011), Ecol. Indic.; Villanueva-Rivera (2011); Boelman (2007); Kasten (2012) (DOI: 10.1016/j.ecolind.2010.11.005) | ACI=141.91, ADI=1.692, NDSI=0.958 | Independent Python Equations (Pieretti/Villanueva-Rivera/Boelman/Kasten) — `ΔACI=0.00e+00, ΔNDSI=2.22e-16` | `ΔACI < 1e-6, ΔNDSI < 1e-6, valid ADI/AEI/BI` | **PASS** (2.2 ms) |
| `det-spice-au1993-metrics` | SPICE Click Detector & Au (1993) Click Biometrics | Frasier et al. (2017), PLOS Comput. Biol. 13(12); Au (1993), The Sonar of Dolphins (DOI: 10.1371/journal.pcbi.1005823) | 4/4 clicks, fc=42.00 kHz, Q=16.47, D95=125.0 us | Independent Au (1993) Moment & SciPy Hilbert D95 Equations — `Δfc=2.13e-14 kHz, ΔQ=7.11e-15` | `4/4 TP, Δfc < 1e-6 kHz, ΔQ < 1e-6, ΔD95 < 15 us` | **PASS** (6.5 ms) |
| `det-shrimp-cavitation-veto` | Snapping-Shrimp Cavitation Physics & Monotonic Veto | Au & Banks (1998), JASA 103(1); Versluis et al. (2000), Science 289; Lillis et al. (2017) (DOI: 10.1126/science.289.5487.2114) | κ_gauss=-0.01, κ_reef=620.0, veto 26->6, dolph 6/6 | Au & Banks (1998) LF-Anchor + Versluis (2000) Excess Kurtosis κ — `33 blanked windows (20 snaps), 100% HF kept` | `abs(κ_g)<0.35, κ_r>15, monotonic, 6/6 dolphin kept` | **PASS** (35.5 ms) |
| `det-beaked-nbhf-clicks` | Beaked Whale FM Upsweep & NBHF Porpoise Click Classifiers | Zimmer et al. (2005), JASA; Baumann-Pickering et al. (2013), JASA; Kyhn et al. (2013), PLOS ONE (DOI: 10.1121/1.4817832) | Beaked=4/4 (192k), NBHF=4/4 (288k), 96k guard=0 | Zimmer (2005) / Baumann-Pickering (2013) & Kyhn (2013) Criteria — `0 FN, 0 Nyquist FP` | `4/4 Beaked, 4/4 NBHF, 0/1 at 96 kHz Nyquist` | **PASS** (3.4 ms) |
| `det-sperm-ipi-gordon-growcott` | Sperm Whale Cepstral IPI & Multi-Point Length Table | Gordon (1991), J. Zool. 224(2), 301-314; Growcott et al. (2011), JASA 130(1), 568-574 (DOI: 10.1121/1.3578455) | 5 IPIs [2.5..7.0 ms] -> Growcott [8.88..14.54 m] | Gordon (1991) J. Zool. & Growcott et al. (2011) JASA Equations — `ΔIPI=0.0009 ms, ΔL=0.00e+00 m` | `ΔIPI < 0.05 ms, ΔL < 1e-12 m across all 5 points` | **PASS** (3.7 ms) |

> See the dedicated companion publication PDF **[Literature_Validation_and_Paper_Proof.pdf](Literature_Validation_and_Paper_Proof.pdf)** (`docs/Literature_Validation_and_Paper_Proof.md`) for the complete 44-module peer-reviewed paper compendium and multi-point Francois-Garrison, Mackenzie, Gordon/Growcott, and Merchant verification tables.

---

## 11. Independent Scientific Peer-Review & Hostile Falsification Audit (`10/10` Benchmarks + `10/10` Chaos Suite)

Beyond internal unit tests, Soniclet v1.0.0 is audited by two standalone hostile-reviewer suites that treat the compiled `soniclet-cli` binary and built `ui/dist` WebAssembly studio as a black box (`python scripts/verify_peer_review_published_benchmarks.py` and `python scripts/verify_curious_kid_chaos_and_truth.py`):

| # | Independent Peer-Review / Falsification Check | Published Standard / Stress Vector | Live Measured Result | Verdict |
| :---: | :--- | :--- | :--- | :---: |
| 01 | **Broadband RMS SPL vs. NumPy** | ISO 18405:2017 `10 log10(mean(x^2))` | `81.448087` vs `81.448087 dB` (`abs(Δ) = 0.0 dB`) | **PASS** |
| 02 | **Parseval & `+170.0 dB` `.tf` Invariance** | ISO 18405:2017 + Triton `.tf` chain | `parseval = 7.54e-4 dB`; `ΔWelch = 170.000000 dB` (`err = 0.0`) | **PASS** |
| 03 | **Unbiased Median-Welch & Kurtosis** | `+10 log10(1/ln 2)` & Versluis et al. (2000) | Gaussian `Δ = 0.005 dB` (`κ = 0.005`); Impulsive reject `0.733 dB` (`κ = 2.835`) | **PASS** |
| 04 | **NDSI Exact Boundary Laws** | Kasten et al. (2012) *Ecol. Inform.* | Pure 4 kHz bio `+1.000000`; Pure 1.5 kHz anthro `-1.000000` | **PASS** |
| 05 | **ACI Modulation Contrast** | Pieretti et al. (2011) *Ecol. Indic.* | Modulated bio-chorus `306.63` vs steady tone `144.73` | **PASS** |
| 06 | **Hybrid Millidecade Spectra (`trihyb`)** | Martin et al. (2021) *JASA* 149 | Valid CSV (`2,177` columns, `0` non-finite values) | **PASS** |
| 07 | **PCEN & YAWN Cross-Check (`pcen-check`)** | Lostanlen et al. (2019) *IEEE SPL* | Valid finite JSON (`pcen`, `pr_auc`, `seg_onnx`) | **PASS** |
| 08 | **Live Metrology & AI Self-Test** | `soniclet-cli verify --json` | **`20/20 PASS`** (`72.97 ms` native clean-unpack) | **PASS** |
| 09 | **7-Format Archival Export Integrity** | Raven, Audacity, CSV, JSON, Tethys XML, XLSX, PDF 1.4 | All `7/7` exports parse cleanly (`%PDF-1.4`, valid XML/ZIP) | **PASS** |
| 10 | **Provenance Registry & Chaos Matrix** | `sync_provenance_registry.py --check` + 25-mode CLI/UI chaos | `44/44` zero-drift proofs; `10/10` chaos (`0` panics, `0` silence FP, `0` DOM poisons) | **PASS** |
