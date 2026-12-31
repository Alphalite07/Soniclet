# Soniclet v1.0.0 (2027) — Human-Eyes Product, Physics, Real-World UX & CI Audit

**Author:** Anbu Saravanan (ORCID: [0009-0009-1770-7700](https://orcid.org/0009-0009-1770-7700))  
**DOI:** [10.5281/zenodo.25562296](https://doi.org/10.5281/zenodo.25562296)  
**Verification Scope:** Live multimodal visual walkthrough at `1366×768` across all Studio Views, all 14 Workspace submodes, all 4 Studio Themes, real anonymized **96 kHz Coastal Reef SoundTrap Recordings (30 min, 345 MB)**, DCLDE 2011 / NOAA SanctSound / synthetic ground-truth scenes, and live cross-platform GitHub Actions CI (`ubuntu-latest`, `macos-latest`, `windows-latest`, GitHub Pages).

---

## 1. Executive Summary

Passing unit tests and sub-pixel coordinate checks is necessary but not sufficient for a world-class scientific instrument. A disciplined **Human-Eyes Product & Field Bioacoustics Audit** uncovered **14 real-world usability, visual clarity, and coastal-reef physics flaws** that degraded real researcher workflows, alongside cross-platform GitHub Actions CI hazards. Every single item was diagnosed from first principles, fixed across Rust (`soniclet-detect`, `soniclet-desktop`, `soniclet-wasm`, `soniclet-cli`) and React/WebGL2 (`ui/src/`), locked with automated Playwright visual & Rust regression tests (**`208/208`** passing Rust workspace tests, **`0`** warnings), and verified green on live cross-platform GitHub Actions CI.

---

## 2. Coastal Reef Snapping-Shrimp Physics Upgrade (BEFORE → AFTER)

### Root Cause
On real tropical/coastal reef recordings dominated by snapping shrimp (*Alpheidae* cavitation, `2–200 kHz`), `detect_and_mask_impulses` previously used an unnormalized `±100 µs` amplitude ratio (`lf_ratio >= 0.28`). Because `±100 µs` spans less than half of a `2 kHz` cycle and did not normalize `8 kHz` (`2–10 kHz`) against `26–128 kHz` ultrasonic bandwidths, **~42% of real coastal reef snaps escaped Gate B**, leaving `~81,854` residual shrimp triggers over a 30-minute recording even with Shrimp Veto enabled.

### First-Principles Fix (`CavitationTiltFilter` in `crates/soniclet-detect/src/veto.rs`)
We measured a **`39.3 dB` separation gap** in bandwidth-normalized per-Hz PSD tilt $\Delta_{\text{tilt}} = 10\log_{10}\!\left(\frac{\text{PSD}_{2\text{--}10\text{ kHz}}}{\text{PSD}_{f_{\text{hi}}\text{--}0.96 f_{\text{Nyq}}}}\right)$ over a full `±250 µs` core window (with $f_{\text{hi}} = \min(22\text{ kHz}, 0.65 f_{\text{Nyq}})$ using a 4th-order zero-phase Butterworth highpass so `24–130 kHz` odontocete/NBHF clicks experience zero roll-off):
- **Real 96 kHz Coastal Reef Snapping Shrimp:** 10th pct `-7.8 dB`, **median `+2.1 dB`**, 90th pct `+11.8 dB`
- **Odontocete Echolocation Clicks (`24–130 kHz`):** 10th pct `-41.9 dB`, **median `-37.2 dB`**, 90th pct `-27.5 dB`

Evaluating `tilt_db >= -11.0 && lf_peak_snr_db >= 4.0` monotonically post-SPICE (and inside `detect_and_mask_impulses`) guarantees **strict monotonicity** ($N_{\text{vetoed}} \le N_{\text{raw}}$, zero paradox) while preserving **`100%`** of `24 / 35 / 45 / 60 / 130 kHz` odontocete clicks.

| Metric (Anonymized 96 kHz Coastal Reef SoundTrap Recording, 30 s window, SNR 12 dB) | BEFORE | AFTER | Improvement |
|---|---:|---:|---|
| Raw SPICE Clicks (`shrimp_veto = OFF`) | `3,185` | `3,185` | Unchanged baseline |
| Residual Clicks (`shrimp_veto = ON`) | `~1,366` (`57.1%` rej.) | **`220`** (**`93.09%`** rej.) | **`-83.9%` residual clutter**, strict monotonicity |
| Median SPICE Spectrogram Box Frequency Span | `37,000 Hz` (full passband) | **`15,000 Hz`** (measured `-10 dB` BW; `< 18 kHz` on narrowband clicks) | **`-59.5%` box height**, eliminates cyan barcode |
| Multi-Species Odontocete Click Preservation (`24–130 kHz`) | `>= 90%` | **`100%`** (`5/5` species bands) | Zero regression across `48 / 96 / 192 / 300 kHz` |
| One-Click MHT Regular Click-Train Isolation | Manual switch to Click QA | **Inline Sanity Guard action** (`isolate_mht_trains`) | 1-click isolation of regular trains vs stochastic snaps |

---

## 3. Complete 14-Defect Human-Eyes UX & Visual Clarity Ledger

| # | Defect Observed with Human Eyes | Root Cause | Permanent Fix & Automated Regression Gate |
|---|---|---|---|
| **1** | **"Cyan Barcode" Clutter on Dense Clicks** | `spice.rs` emitted full passband `[lo, hi]` boxes + `SpectrogramCanvas.tsx` drew thick boxes and colliding text labels for up to 80 clicks. | Measured `-10 dB` spectral bandwidth in Rust (`spice.rs`, `engine.rs`, `cli/main.rs`) + **Overlay Mode Pill** (`Auto \| Boxes \| Ticks \| Contours \| Hide`) auto-switching to translucent vertical ticks + peak dots (`> 35` short clicks) + 2D collision-free label placement + colormap-proof dual-stroke contrast halos. |
| **2** | **Nearly Flat `AMP` Waveform Strip** | `WaveformStrip.tsx` divided visible window (`±0.059 FS`) by global full-scale peak with no scale badge. | Default visible-window **Auto-Gain** + inline `AUTO` / `1.0` toggle inside `w-11` gutter (preserving exact `0.00 px` Glass-Box alignment) + crisp peak scale badge (`±cnt (% FS)` for raw PCM, `±FS` for normalized float). |
| **3** | **Top Submode Bar Clipping & Hidden `Glass-Box`** | At `1366×768`, Row 1 had `437 px` horizontal overflow, hiding `Welch PSD`, `Triton 4-Panel`, `Compare A \| B`, and `Glass-Box` while Row 2 had `~500 px` blank space. | Promoted **`Glass-Box` to #2**, organized 10 primary tabs + `More ▾` dropdown (`Multi-Line`, `Cepstrogram`, `Waveform`, `Raven Pro`), and moved Overlay Mode + Tool Switcher + `f₀/HNR` to Row 2. Enforced `overflowPx <= 2` & `glassBoxVisible` in `verify_visual_truth.py --strict`. |
| **4** | **Coastal Reef Shrimp Leakage (`19–43%`)** | Unnormalized `±100 µs` LF ratio in `veto.rs`. | `CavitationTiltFilter` (`±250 µs` bandwidth-normalized per-Hz tilt) → **`93.09%`** real coastal reef rejection + `100%` odontocete preservation + 1-click `Isolate Regular Click Trains (MHT)` action. |
| **5** | **Cross-File Stale Selections on Boot** | `App.tsx` restored `soniclet.session.v1` selections without checking if the loaded filename matched. | Tagged `SavedSessionSnapshot` with `fileName`; selections restore on reload **only** when `savedSession.fileName === summary.name`. |
| **6** | **False Yellow Reef Warning on Non-Reef Audio** | `InspectorDrawer.tsx` triggered the yellow Coastal Reef Impulse Advisor whenever `activeSpecies?.recommend_shrimp_veto` was true, even when measured snaps/min = `0.0`. | Triggered strictly from measured audio telemetry `summary?.recommendedShrimpVeto === true`. |
| **7** | **Uncalibrated `+47 / +50 dBFS` Labels on Raw PCM** | Raw 16/24-bit integer WAVs (`RawAdcCounts`) displayed `dBFS` instead of `dB re cnt²/Hz`. | Unified unit labeling (`dB re 1 µPa²/Hz` calibrated, `dB re cnt²/Hz` raw PCM, `dBFS/Hz` normalized float) across Workspace, Glass-Box, Microscope, Soundscape, and Footer. |
| **8** | **Microscope Missing Prev/Next & Keyboard Triage** | `DetectionMicroscopeModal.tsx` only bound `Escape` despite footer advertising `Y`/`N` triage. | Added `◀ Prev \| i / N \| Next ▶` header navigation + full keyboard triage (`←`/`→`, `Y`/`A`, `N`/`R`, `Space`, `Esc`, safely ignoring input fields). Locked in `verify_visual_truth.py --strict`. |
| **9** | **Thin `MAP` Bar Without Hotspot Navigation** | `h-2.5` overview bar lacked quick jumps to acoustic hotspots on 30–120 min files. | Upgraded `MAP` bar to `h-6` (`h-3.5` heatstrip) + **`◀ Hot` / `Hot ▶`** hotspot cluster jumpers on both `SpectrogramCanvas` and `SharedOverviewMinimap`. |
| **10** | **Missing Nyquist / Mono Compatibility Advisors** | Ultrasonic click detectors & stereo bearing/beamformer gave no upfront warning on low-SR or mono files, and 0-detection notes vanished with the toast. | Added `minNyqHz` on all ultrasonic detectors + `minChannels: 2` on `bearing`/`beamformer` with proactive inline advisor + 1-click switch, plus a dismissible 0-detection diagnostic banner. |
| **11** | **Missing Y-Axis Ticks (Triton) & Track 3 Hover (Glass-Box)** | Triton Panel 2 Welch PSD lacked dB tick labels; Glass-Box Track 3 had no numeric hover readout. | Added explicit dB axis ticks to Triton Panel 2 and a zero-IPC Track 3 mouse-hover pill (`t · Stat · Thresh · Floor`). |
| **12** | **Static Compare A\|B Hint & Cluttered Click QA Bar** | Compare A\|B silent-channel hint was non-clickable; Click QA `Offline Match/Reject` wrapped awkwardly and left empty black SVGs at 0 clicks. | Made Compare A\|B hint a 1-click `Switch to Active vs Raw` button; tightened Click QA toolbar onto one clean row and added informative diagnostic empty states for Panels 2–4. |
| **13** | **Unlabeled BirdNET Geo-Filter Inputs** | AI Studio showed `15.4`, `73.8`, `12` with zero visible labels. | Added explicit `Lat`, `Lon`, and `Week` labels + ARIA attributes. |
| **14** | **Proof Hub Tab 4 Showing `(69)` Instead of `(79)`** | `SonicBackend.getProvenanceReferences()` checked `this.wasmEngine` before `await this.init()`, falling back to `REFERENCES_69`. | Added `await this.init()` in `getProvenanceReferences()`. Locked `(79)` check in `verify_visual_truth.py --strict`. |

---

## 4. Cross-Platform CI, IPC Contract & Packaging Hardening Summary

- **GitHub Actions CI (`ubuntu-latest`, `macos-latest`, `windows-latest`, GitHub Pages):**
  - Repaired `wasm-pack` cross-platform installation, macOS MHT timer jitter, Windows LRU hit flake, case-sensitive Linux Markdown/workflow paths, and `clippy::large_enum_variant`.
  - Wired permanent automated cross-layer gates via [`scripts/verify_repo_gates.py`](../scripts/verify_repo_gates.py) (Desktop↔WASM LF-normalized `engine.rs` SHA-256 parity, `default = ["custom-protocol"]`, `71/71` Tauri IPC ↔ `58` UI `invoke()` 1-to-1 verification, case-exact links vs `git ls-files`, `0` privacy/local-path leaks, synchronized identity & **`208/208`** workspace test count).
- **Standalone Windows Bundle (`Soniclet-v1.0.0-windows-x86_64.zip`):**
  - Verified from an isolated temp directory outside the git repo: `soniclet-cli.exe` (`--version`, `verify --json -`, `presets`, `detect` across modes), bundled PDFs in `docs/`, and clean exit with zero external runtime dependencies.
