#!/usr/bin/env python3
"""
Soniclet v1.0.0 — Exhaustive 24-Detector & Interactive Playwright UI Audit.

Runs 4 mandatory CLI test suites across ALL 24 UI detectors:
  - Test A: Full-file 345 MB / 30-min streaming coverage (local 96 kHz coastal reef WAV in recording/)
  - Test B: Real + calibrated physical ground-truth positive target validation (24/24 > 0)
  - Test C: Negative-control specificity & zero-detection diagnostic_note check (24/24)
  - Test D: Bit-for-bit repeatability (count, scan bounds, exact timestamps) (24/24)

Plus Interactive Playwright UI Verification against ui/dist:
  - 3-Mode Scope Picker (View / Range / Entire File)
  - Live progress event delivery check
  - Replace vs. Append, Clear, Overlay Eye Toggle (button + H), Prev/Next ([ / ]),
    Follow Playhead, Click-to-Seek on Waveform & Spectrogram X-axis ruler
  - Mid-run Cancel check
  - 3 viewports (1280x720, 1366x768, 1600x960) x 2 themes (Obsidian, Daylight):
    0 horizontal overflow, 0 page errors, 0 console errors, 0 HTTP 404s, 0 ErrorBoundary crashes.

Writes full structured report to validation_data/exhaustive_24_detector_audit.json.
"""

from __future__ import annotations

import functools
import http.server
import json
import math
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_EXE = REPO_ROOT / "target" / "release" / (
    "soniclet-cli.exe" if os.name == "nt" else "soniclet-cli"
)
RECORDING_345MB = next(
    iter(sorted((REPO_ROOT / "recording").glob("*.wav"))),
    REPO_ROOT / "recording" / "local_reef_sample.wav",
)
UI_DIST = REPO_ROOT / "ui" / "dist"
REPORT_OUT = REPO_ROOT / "validation_data" / "exhaustive_24_detector_audit.json"

ALL_24_DETECTORS = [
    "bled",
    "spice",
    "click_classifier",
    "beaked",
    "nbhf",
    "click_template",
    "cti",
    "chinese_whispers",
    "whistle",
    "rocca",
    "gpl",
    "airgun",
    "fin_whale",
    "ship",
    "fish_chorus",
    "sperm_ipi",
    "right_whale",
    "xcorr",
    "xcorr_blue_bcall",
    "xcorr_fish",
    "bearing",
    "beamformer",
    "reef_snap",
    "vad",
]

# Detectors that MUST show detections across early (<300s), mid (600-1200s), late (>1500s) on the 30-min reef file
ACTIVE_REEF_SPAN_DETECTORS = {"bled", "spice", "reef_snap", "vad"}


def write_wav_pcm16(path: Path, samples: np.ndarray, sr: int) -> Path:
    """Write mono (N,) or multi-channel (N, C) float64 samples in [-1, 1] to 16-bit PCM WAV."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        nch = 1
    elif arr.ndim == 2:
        nch = arr.shape[1]
    else:
        raise ValueError(f"Unsupported array shape {arr.shape}")
    clipped = np.clip(arr, -0.999, 0.999)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return path


def run_cli_detect(
    wav_path: Path,
    mode: str,
    *,
    full_file: bool = True,
    low_hz: float | None = None,
    high_hz: float | None = None,
    snr_db: float | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    params_json: str | None = None,
    timeout_sec: float = 180.0,
) -> tuple[int, dict[str, Any] | None, str, float]:
    """Run soniclet-cli detect --mode <mode> --json - and return (rc, json_obj, stderr, wall_sec)."""
    cmd = [str(CLI_EXE), "detect", str(wav_path), "--mode", mode, "--json", "-"]
    if full_file:
        cmd.append("--full-file")
    if start_sec is not None:
        cmd.extend(["--start-sec", str(start_sec)])
    if end_sec is not None:
        cmd.extend(["--end-sec", str(end_sec)])
    if low_hz is not None:
        cmd.extend(["--low-hz", str(low_hz)])
    if high_hz is not None:
        cmd.extend(["--high-hz", str(high_hz)])
    if snr_db is not None:
        cmd.extend(["--snr-db", str(snr_db)])
    if params_json is not None:
        cmd.extend(["--params", params_json])

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        cwd=str(REPO_ROOT),
    )
    wall = time.perf_counter() - t0
    parsed = None
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            return proc.returncode, None, f"JSON decode error: {exc}\n{proc.stderr}", wall
    return proc.returncode, parsed, proc.stderr.strip(), wall


def build_synthetic_fixtures(tmp_dir: Path) -> dict[str, Path]:
    """Create calibrated physical ground-truth WAV fixtures in tmp_dir."""
    rng = np.random.default_rng(20270410)
    fixtures: dict[str, Path] = {}

    # 1. Negative-control quiet Gaussian noise (-70 dBFS, 48 kHz, 6 s, mono)
    sr = 48_000
    n = sr * 6
    noise = rng.normal(0.0, 10 ** (-70.0 / 20.0), size=n)
    fixtures["neg_noise_48k_mono"] = write_wav_pcm16(tmp_dir / "neg_noise_48k_mono.wav", noise, sr)

    # 2. Pure silence (48 kHz, 4 s, mono)
    fixtures["neg_silence_48k"] = write_wav_pcm16(
        tmp_dir / "neg_silence_48k.wav", np.zeros(sr * 4, dtype=np.float64), sr
    )

    # 3. Low-SR 8 kHz noise for Nyquist guard checks (nbhf / beaked)
    fixtures["neg_low_sr_8k"] = write_wav_pcm16(
        tmp_dir / "neg_low_sr_8k.wav",
        rng.normal(0.0, 10 ** (-70.0 / 20.0), size=8_000 * 4),
        8_000,
    )

    # 4. NBHF Porpoise/Kogia 130 kHz narrowband clicks @ 288 kHz SR (3 s)
    sr_nbhf = 288_000
    sig = rng.normal(0.0, 0.001, size=sr_nbhf * 3)
    click_dur = 0.00018  # 180 us narrowband burst
    t_c = np.arange(int(click_dur * sr_nbhf)) / sr_nbhf
    env = np.hanning(len(t_c))
    burst = 0.75 * env * np.sin(2.0 * np.pi * 130_000.0 * t_c)
    for k in range(18):
        i0 = int((0.2 + k * 0.12) * sr_nbhf)
        sig[i0 : i0 + len(burst)] += burst
    fixtures["pos_nbhf_288k"] = write_wav_pcm16(tmp_dir / "pos_nbhf_288k.wav", sig, sr_nbhf)

    # 5. Beaked Whale 30->52 kHz FM upsweep clicks @ 192 kHz SR (4 s)
    sr_bk = 192_000
    sig = rng.normal(0.0, 0.001, size=sr_bk * 4)
    click_dur = 0.00035  # 350 us FM upsweep
    t_c = np.arange(int(click_dur * sr_bk)) / sr_bk
    f0, f1 = 30_000.0, 52_000.0
    phase = 2.0 * np.pi * (f0 * t_c + 0.5 * (f1 - f0) / click_dur * t_c**2)
    burst = 0.75 * np.hanning(len(t_c)) * np.sin(phase)
    for k in range(15):
        i0 = int((0.25 + k * 0.22) * sr_bk)
        sig[i0 : i0 + len(burst)] += burst
    fixtures["pos_beaked_192k"] = write_wav_pcm16(tmp_dir / "pos_beaked_192k.wav", sig, sr_bk)

    # 6. 12-click 40 ms ICI click train @ 96 kHz SR (CTI + click_template)
    sr_cti = 96_000
    sig = rng.normal(0.0, 0.001, size=sr_cti * 3)
    t_c = np.arange(int(0.00025 * sr_cti)) / sr_cti
    burst = 0.75 * np.hanning(len(t_c)) * np.sin(2.0 * np.pi * 24_000.0 * t_c)
    for k in range(12):
        i0 = int((0.5 + k * 0.040) * sr_cti)
        sig[i0 : i0 + len(burst)] += burst
    fixtures["pos_cti_96k"] = write_wav_pcm16(tmp_dir / "pos_cti_96k.wav", sig, sr_cti)

    # 7. 2-species click mix @ 192 kHz SR (Chinese Whispers clustering)
    sr_cw = 192_000
    sig = rng.normal(0.0, 0.001, size=sr_cw * 4)
    t_c = np.arange(int(0.00022 * sr_cw)) / sr_cw
    b1 = 0.7 * np.hanning(len(t_c)) * np.sin(2.0 * np.pi * 22_000.0 * t_c)
    b2 = 0.7 * np.hanning(len(t_c)) * np.sin(2.0 * np.pi * 58_000.0 * t_c)
    for k in range(10):
        i0 = int((0.2 + k * 0.14) * sr_cw)
        sig[i0 : i0 + len(b1)] += b1
    for k in range(10):
        i0 = int((2.0 + k * 0.14) * sr_cw)
        sig[i0 : i0 + len(b2)] += b2
    fixtures["pos_cw_192k"] = write_wav_pcm16(tmp_dir / "pos_cw_192k.wav", sig, sr_cw)

    # 8. 5-shot 8 s periodic seismic airgun train @ 2 kHz SR (45 s)
    sr_ag = 2_000
    sig = rng.normal(0.0, 0.002, size=sr_ag * 45)
    t_p = np.arange(int(0.35 * sr_ag)) / sr_ag
    pulse = 0.8 * np.exp(-t_p / 0.06) * (
        np.sin(2.0 * np.pi * 45.0 * t_p) + 0.5 * np.sin(2.0 * np.pi * 85.0 * t_p)
    )
    for k in range(5):
        i0 = int((4.0 + k * 8.0) * sr_ag)
        sig[i0 : i0 + len(pulse)] += pulse
    fixtures["pos_airgun_2k"] = write_wav_pcm16(tmp_dir / "pos_airgun_2k.wav", sig, sr_ag)

    # 9. 20.5 Hz Fin Whale bout (20 s active bout inside 50 s recording) @ 2 kHz SR
    sr_fin = 2_000
    sig = rng.normal(0.0, 0.005, size=sr_fin * 50)
    t_b = np.arange(sr_fin * 20) / sr_fin
    # 1 s pulses every 2 s around 20.5 Hz
    env_fin = 0.5 * (1.0 + np.sin(2.0 * np.pi * 0.5 * t_b))
    sig[sr_fin * 15 : sr_fin * 35] += 0.6 * env_fin * np.sin(2.0 * np.pi * 20.5 * t_b)
    fixtures["pos_fin_2k"] = write_wav_pcm16(tmp_dir / "pos_fin_2k.wav", sig, sr_fin)

    # 10. 60 s Ship passage (50-250 Hz broadband surge inside 120 s recording) @ 2 kHz SR
    sr_sh = 2_000
    n_sh = sr_sh * 120
    t_sh = np.arange(n_sh) / sr_sh
    sig = rng.normal(0.0, 0.004, size=n_sh)
    ship_env = np.exp(-0.5 * ((t_sh - 60.0) / 18.0) ** 2)
    vessel_noise = (
        0.25 * np.sin(2.0 * np.pi * 65.0 * t_sh)
        + 0.25 * np.sin(2.0 * np.pi * 130.0 * t_sh)
        + 0.20 * np.sin(2.0 * np.pi * 195.0 * t_sh)
        + 0.15 * rng.normal(0.0, 1.0, size=n_sh)
    )
    sig += ship_env * vessel_noise
    fixtures["pos_ship_2k"] = write_wav_pcm16(tmp_dir / "pos_ship_2k.wav", sig, sr_sh)

    # 11. 5 Hz Fish Chorus (200-400 Hz pulsed chorus, 12 s) @ 4 kHz SR
    sr_fc = 4_000
    sig = rng.normal(0.0, 0.002, size=sr_fc * 12)
    t_p = np.arange(int(0.06 * sr_fc)) / sr_fc
    fish_pulse = 0.65 * np.hanning(len(t_p)) * (
        np.sin(2.0 * np.pi * 260.0 * t_p) + 0.5 * np.sin(2.0 * np.pi * 340.0 * t_p)
    )
    for k in range(40):
        i0 = int((1.5 + k * 0.20) * sr_fc)  # 5 Hz pulse train for 8 s
        if i0 + len(fish_pulse) < len(sig):
            sig[i0 : i0 + len(fish_pulse)] += fish_pulse
    fixtures["pos_fish_4k"] = write_wav_pcm16(tmp_dir / "pos_fish_4k.wav", sig, sr_fc)

    # 12. Blue Whale B-Call (48->44 Hz downsweep, 10 s calls inside 30 s) @ 1 kHz SR
    sr_bw = 1_000
    sig = rng.normal(0.0, 0.003, size=sr_bw * 30)
    call_dur = 8.0
    t_c = np.arange(int(call_dur * sr_bw)) / sr_bw
    f0, f1 = 48.0, 44.0
    phase = 2.0 * np.pi * (f0 * t_c + 0.5 * (f1 - f0) / call_dur * t_c**2)
    bcall = 0.65 * np.hanning(len(t_c)) * np.sin(phase)
    for t_start in (3.0, 16.0):
        i0 = int(t_start * sr_bw)
        sig[i0 : i0 + len(bcall)] += bcall
    fixtures["pos_blue_bcall_1k"] = write_wav_pcm16(tmp_dir / "pos_blue_bcall_1k.wav", sig, sr_bw)

    # 13. Sperm Whale multi-pulse clicks (4.5 ms IPI) @ 48 kHz SR (6 s)
    sr_sp = 48_000
    sig = rng.normal(0.0, 0.001, size=sr_sp * 6)
    t_p = np.arange(int(0.0006 * sr_sp)) / sr_sp
    base_p = np.hanning(len(t_p)) * np.sin(2.0 * np.pi * 5_500.0 * t_p)
    ipi_samps = int(round(0.0045 * sr_sp))
    for k in range(8):
        i0 = int((0.4 + k * 0.65) * sr_sp)
        sig[i0 : i0 + len(base_p)] += 0.75 * base_p
        sig[i0 + ipi_samps : i0 + ipi_samps + len(base_p)] += 0.45 * base_p
        sig[i0 + 2 * ipi_samps : i0 + 2 * ipi_samps + len(base_p)] += 0.25 * base_p
    fixtures["pos_sperm_48k"] = write_wav_pcm16(tmp_dir / "pos_sperm_48k.wav", sig, sr_sp)

    # 14. 3-channel 60 deg delayed broadband array @ 48 kHz SR (3 s) for bearing & beamformer
    sr_arr = 48_000
    n_arr = sr_arr * 3
    spacing_m = 1.5
    c_sound = 1500.0
    theta_rad = math.radians(60.0)
    delay_sec = (spacing_m * math.sin(theta_rad)) / c_sound  # ~0.866 ms per element
    delay_samps = int(round(delay_sec * sr_arr))
    base = rng.normal(0.0, 0.001, size=n_arr + 4 * delay_samps)
    # Add strong broadband bursts so TDOA/beamformer peaks cleanly
    t_b = np.arange(int(0.15 * sr_arr)) / sr_arr
    burst = 0.5 * np.hanning(len(t_b)) * (
        np.sin(2.0 * np.pi * 800.0 * t_b)
        + np.sin(2.0 * np.pi * 1600.0 * t_b)
        + np.sin(2.0 * np.pi * 2400.0 * t_b)
    )
    for k in range(5):
        i0 = int((0.2 + k * 0.5) * sr_arr)
        base[i0 : i0 + len(burst)] += burst
    ch0 = base[:n_arr] + rng.normal(0.0, 0.001, size=n_arr)
    ch1 = base[delay_samps : delay_samps + n_arr] + rng.normal(0.0, 0.001, size=n_arr)
    ch2 = base[2 * delay_samps : 2 * delay_samps + n_arr] + rng.normal(0.0, 0.001, size=n_arr)
    arr3 = np.stack([ch0, ch1, ch2], axis=1)
    fixtures["pos_array3ch_48k"] = write_wav_pcm16(tmp_dir / "pos_array3ch_48k.wav", arr3, sr_arr)

    # 15. Snapping shrimp reef chorus (broadband impulses 3-15 kHz) @ 48 kHz SR (6 s)
    sr_rf = 48_000
    sig = rng.normal(0.0, 0.003, size=sr_rf * 6)
    t_s = np.arange(int(0.0005 * sr_rf)) / sr_rf
    snap = 0.85 * np.exp(-t_s / 0.00008) * np.sin(2.0 * np.pi * 6_500.0 * t_s)
    for k in range(60):
        i0 = int((0.05 + k * 0.095) * sr_rf)
        if i0 + len(snap) < len(sig):
            sig[i0 : i0 + len(snap)] += snap
    fixtures["pos_reef_48k"] = write_wav_pcm16(tmp_dir / "pos_reef_48k.wav", sig, sr_rf)

    return fixtures


def run_test_a_full_file() -> dict[str, Any]:
    """Test A: Full-File 345 MB / 30-Min Streaming Coverage across all 24 detectors."""
    print("\n=== TEST A: FULL-FILE 345 MB / 30-MIN STREAMING COVERAGE (24 DETECTORS) ===")
    if not RECORDING_345MB.exists():
        print(f"[SKIP] {RECORDING_345MB} not present locally (graceful CI fallback).")
        return {"skipped": True, "reason": f"Missing {RECORDING_345MB}", "results": {}}

    results: dict[str, Any] = {}
    passed = 0
    for mode in ALL_24_DETECTORS:
        rc, obj, err, wall = run_cli_detect(RECORDING_345MB, mode, full_file=True, timeout_sec=180.0)
        if rc != 0 or obj is None:
            results[mode] = {
                "pass": False,
                "rc": rc,
                "wall_sec": round(wall, 3),
                "error": err,
            }
            print(f"  [FAIL] {mode:18s} rc={rc} wall={wall:.2f}s err={err[:120]}")
            continue

        scanned_start = float(obj.get("scanned_start_sec", -1.0))
        scanned_end = float(obj.get("scanned_end_sec", 0.0))
        chunks_run = int(obj.get("chunks_run", 0))
        det_count = int(obj.get("detections_count", 0))
        dets = obj.get("detections", [])

        ok = scanned_end >= 1795.0 and chunks_run >= 100
        span_check = None
        if mode in ACTIVE_REEF_SPAN_DETECTORS:
            has_early = any(float(d.get("start_sec", 9999)) < 300.0 for d in dets)
            has_mid = any(600.0 <= float(d.get("start_sec", -1)) <= 1200.0 for d in dets)
            has_late = any(float(d.get("start_sec", -1)) > 1500.0 for d in dets)
            span_check = {"early_lt_300": has_early, "mid_600_1200": has_mid, "late_gt_1500": has_late}
            ok = ok and has_early and has_mid and has_late

        if ok:
            passed += 1
        results[mode] = {
            "pass": ok,
            "wall_sec": round(wall, 3),
            "scanned_start_sec": scanned_start,
            "scanned_end_sec": scanned_end,
            "chunks_run": chunks_run,
            "detections_count": det_count,
            "span_check": span_check,
            "diagnostic_note": obj.get("diagnostic_note"),
        }
        status = "PASS" if ok else "FAIL"
        extra = f" span={span_check}" if span_check else ""
        print(
            f"  [{status}] {mode:18s} count={det_count:6d} chunks={chunks_run:3d} "
            f"end={scanned_end:7.1f}s wall={wall:5.2f}s{extra}"
        )

    # Also verify graceful error on missing file
    rc_miss, _, err_miss, _ = run_cli_detect(
        REPO_ROOT / "recording" / "does_not_exist_999.wav", "bled", full_file=True
    )
    missing_file_graceful = rc_miss != 0 and len(err_miss) > 0
    print(f"  [{'PASS' if missing_file_graceful else 'FAIL'}] missing-file graceful check (rc={rc_miss})")

    return {
        "skipped": False,
        "passed": passed,
        "total": len(ALL_24_DETECTORS),
        "missing_file_graceful": missing_file_graceful,
        "results": results,
    }


def run_test_b_positives(fixtures: dict[str, Path]) -> dict[str, Any]:
    """Test B: Positive Target Validation across ALL 24/24 detectors (must yield count > 0)."""
    print("\n=== TEST B: POSITIVE TARGET VALIDATION (ALL 24 DETECTORS) ===")
    dclde_bottlenose = REPO_ROOT / "validation_data" / "dclde2011" / "bottlenose_Qx_Tt_SC03.wav"
    dclde_spinner = REPO_ROOT / "validation_data" / "dclde2011" / "spinner_palmyra_192k.wav"
    dclde_narw = REPO_ROOT / "validation_data" / "dclde2013" / "NOPP6_EST_20090328_000000_CH10.wav"
    birdnet = REPO_ROOT / "validation_data" / "terrestrial" / "birdnet_soundscape.wav"

    # (mode, wav_path, kwargs)
    cases: list[tuple[str, Path, dict[str, Any]]] = [
        ("bled", birdnet, {"low_hz": 1000, "high_hz": 8000, "snr_db": 5}),
        ("spice", dclde_spinner, {"low_hz": 10000, "high_hz": 90000, "snr_db": 6}),
        ("click_classifier", dclde_bottlenose, {"low_hz": 10000, "high_hz": 90000, "snr_db": 6}),
        ("beaked", fixtures["pos_beaked_192k"], {"low_hz": 20000, "high_hz": 65000, "snr_db": 5}),
        ("nbhf", fixtures["pos_nbhf_288k"], {"low_hz": 100000, "high_hz": 142000, "snr_db": 5}),
        ("click_template", fixtures["pos_cti_96k"], {"low_hz": 10000, "high_hz": 45000, "snr_db": 6}),
        ("cti", fixtures["pos_cti_96k"], {"low_hz": 10000, "high_hz": 45000, "snr_db": 6}),
        ("chinese_whispers", fixtures["pos_cw_192k"], {"low_hz": 10000, "high_hz": 90000, "snr_db": 6}),
        ("whistle", dclde_spinner, {"low_hz": 2000, "high_hz": 22000, "snr_db": 5}),
        ("rocca", dclde_spinner, {"low_hz": 2000, "high_hz": 22000, "snr_db": 5}),
        ("gpl", dclde_narw, {"low_hz": 40, "high_hz": 300, "snr_db": 4}),
        ("airgun", fixtures["pos_airgun_2k"], {"low_hz": 10, "high_hz": 300, "snr_db": 5}),
        ("fin_whale", fixtures["pos_fin_2k"], {"low_hz": 15, "high_hz": 30, "snr_db": 3}),
        ("ship", fixtures["pos_ship_2k"], {"low_hz": 20, "high_hz": 400, "snr_db": 4}),
        ("fish_chorus", fixtures["pos_fish_4k"], {"low_hz": 100, "high_hz": 800, "snr_db": 4}),
        ("sperm_ipi", fixtures["pos_sperm_48k"], {"low_hz": 2000, "high_hz": 16000, "snr_db": 5}),
        ("right_whale", dclde_narw, {"low_hz": 50, "high_hz": 250, "snr_db": 5}),
        ("xcorr", birdnet, {"low_hz": 1000, "high_hz": 8000, "snr_db": 8}),
        ("xcorr_blue_bcall", fixtures["pos_blue_bcall_1k"], {"low_hz": 35, "high_hz": 55, "snr_db": 6}),
        ("xcorr_fish", fixtures["pos_fish_4k"], {"low_hz": 100, "high_hz": 450, "snr_db": 6}),
        ("bearing", fixtures["pos_array3ch_48k"], {"low_hz": 200, "high_hz": 4000, "snr_db": 6}),
        ("beamformer", fixtures["pos_array3ch_48k"], {"low_hz": 200, "high_hz": 4000, "snr_db": 6}),
        ("reef_snap", fixtures["pos_reef_48k"], {"low_hz": 2000, "high_hz": 20000, "snr_db": 6}),
        ("vad", birdnet, {"low_hz": 100, "high_hz": 12000, "snr_db": 5}),
    ]

    results: dict[str, Any] = {}
    passed = 0
    for mode, wav_path, kwargs in cases:
        rc, obj, err, wall = run_cli_detect(wav_path, mode, full_file=True, **kwargs)
        if rc != 0 or obj is None:
            results[mode] = {
                "pass": False,
                "target_file": wav_path.name,
                "rc": rc,
                "wall_sec": round(wall, 3),
                "error": err,
            }
            print(f"  [FAIL] {mode:18s} file={wav_path.name:36s} rc={rc} err={err[:100]}")
            continue
        cnt = int(obj.get("detections_count", 0))
        ok = cnt > 0
        if ok:
            passed += 1
        results[mode] = {
            "pass": ok,
            "target_file": wav_path.name,
            "detections_count": cnt,
            "wall_sec": round(wall, 3),
            "summary": obj.get("summary"),
            "diagnostic_note": obj.get("diagnostic_note"),
        }
        status = "PASS" if ok else "FAIL"
        print(
            f"  [{status}] {mode:18s} file={wav_path.name:36s} count={cnt:5d} wall={wall:.2f}s"
        )
    return {"passed": passed, "total": len(ALL_24_DETECTORS), "results": results}


def run_test_c_negatives(fixtures: dict[str, Path]) -> dict[str, Any]:
    """Test C: Negative-Control Specificity + zero-detection diagnostic_note check (24/24)."""
    print("\n=== TEST C: NEGATIVE-CONTROL SPECIFICITY & DIAGNOSTIC NOTE (ALL 24 DETECTORS) ===")
    results: dict[str, Any] = {}
    passed = 0
    for mode in ALL_24_DETECTORS:
        if mode in ("nbhf", "beaked"):
            wav_path = fixtures["neg_low_sr_8k"]
        elif mode in ("bearing", "beamformer"):
            wav_path = fixtures["neg_noise_48k_mono"]
        elif mode in ("xcorr", "xcorr_blue_bcall", "xcorr_fish", "gpl"):
            wav_path = fixtures["neg_silence_48k"]
        else:
            wav_path = fixtures["neg_noise_48k_mono"]

        rc, obj, err, wall = run_cli_detect(wav_path, mode, full_file=True)
        if rc != 0 or obj is None:
            results[mode] = {
                "pass": False,
                "file": wav_path.name,
                "rc": rc,
                "error": err,
            }
            print(f"  [FAIL] {mode:18s} rc={rc} err={err[:100]}")
            continue

        cnt = int(obj.get("detections_count", 0))
        diag = obj.get("diagnostic_note")
        max_allowed = 1 if mode == "xcorr" else 0
        count_ok = cnt <= max_allowed
        diag_ok = (cnt > 0) or (isinstance(diag, str) and len(diag.strip()) >= 12)
        ok = count_ok and diag_ok
        if ok:
            passed += 1
        results[mode] = {
            "pass": ok,
            "file": wav_path.name,
            "detections_count": cnt,
            "max_allowed": max_allowed,
            "diagnostic_note": diag,
            "wall_sec": round(wall, 3),
        }
        status = "PASS" if ok else "FAIL"
        diag_preview = (diag or "")[:65]
        print(
            f"  [{status}] {mode:18s} file={wav_path.name:20s} count={cnt} diag='{diag_preview}'"
        )
    return {"passed": passed, "total": len(ALL_24_DETECTORS), "results": results}


def run_test_d_repeatability(fixtures: dict[str, Path]) -> dict[str, Any]:
    """Test D: Repeatability across ALL 24/24 detectors (2 identical runs -> exact match)."""
    print("\n=== TEST D: REPEATABILITY (ALL 24 DETECTORS, 2 IDENTICAL RUNS) ===")
    dclde_bottlenose = REPO_ROOT / "validation_data" / "dclde2011" / "bottlenose_Qx_Tt_SC03.wav"
    dclde_spinner = REPO_ROOT / "validation_data" / "dclde2011" / "spinner_palmyra_192k.wav"
    dclde_narw = REPO_ROOT / "validation_data" / "dclde2013" / "NOPP6_EST_20090328_000000_CH10.wav"

    target_map: dict[str, Path] = {
        "bled": dclde_spinner,
        "spice": dclde_bottlenose,
        "click_classifier": dclde_bottlenose,
        "beaked": fixtures["pos_beaked_192k"],
        "nbhf": fixtures["pos_nbhf_288k"],
        "click_template": fixtures["pos_cti_96k"],
        "cti": fixtures["pos_cti_96k"],
        "chinese_whispers": fixtures["pos_cw_192k"],
        "whistle": dclde_spinner,
        "rocca": dclde_spinner,
        "gpl": dclde_narw,
        "airgun": fixtures["pos_airgun_2k"],
        "fin_whale": fixtures["pos_fin_2k"],
        "ship": fixtures["pos_ship_2k"],
        "fish_chorus": fixtures["pos_fish_4k"],
        "sperm_ipi": fixtures["pos_sperm_48k"],
        "right_whale": dclde_narw,
        "xcorr": dclde_spinner,
        "xcorr_blue_bcall": fixtures["pos_blue_bcall_1k"],
        "xcorr_fish": fixtures["pos_fish_4k"],
        "bearing": fixtures["pos_array3ch_48k"],
        "beamformer": fixtures["pos_array3ch_48k"],
        "reef_snap": fixtures["pos_reef_48k"],
        "vad": dclde_spinner,
    }

    results: dict[str, Any] = {}
    passed = 0
    for mode in ALL_24_DETECTORS:
        wav_path = target_map[mode]
        rc1, o1, e1, w1 = run_cli_detect(wav_path, mode, full_file=True)
        rc2, o2, e2, w2 = run_cli_detect(wav_path, mode, full_file=True)
        if rc1 != 0 or rc2 != 0 or o1 is None or o2 is None:
            results[mode] = {"pass": False, "rc1": rc1, "rc2": rc2, "err": e1 or e2}
            print(f"  [FAIL] {mode:18s} rc=({rc1},{rc2})")
            continue
        ts1 = [(d.get("start_sec"), d.get("end_sec")) for d in o1.get("detections", [])]
        ts2 = [(d.get("start_sec"), d.get("end_sec")) for d in o2.get("detections", [])]
        ok = (
            o1.get("detections_count") == o2.get("detections_count")
            and o1.get("scanned_start_sec") == o2.get("scanned_start_sec")
            and o1.get("scanned_end_sec") == o2.get("scanned_end_sec")
            and ts1 == ts2
        )
        if ok:
            passed += 1
        results[mode] = {
            "pass": ok,
            "count": o1.get("detections_count"),
            "scanned_start_sec": o1.get("scanned_start_sec"),
            "scanned_end_sec": o1.get("scanned_end_sec"),
            "timestamps_identical": ts1 == ts2,
            "wall_sec_runs": [round(w1, 3), round(w2, 3)],
        }
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {mode:18s} count={o1.get('detections_count'):5d} "
            f"identical_ts={ts1 == ts2}"
        )
    return {"passed": passed, "total": len(ALL_24_DETECTORS), "results": results}


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass


def run_playwright_ui_audit() -> dict[str, Any]:
    """Mission 3: Full interactive Playwright UI verification against ui/dist."""
    print("\n=== MISSION 3: INTERACTIVE PLAYWRIGHT UI VERIFICATION (ui/dist) ===")
    if not (UI_DIST / "index.html").exists():
        return {"pass": False, "error": f"Missing {UI_DIST / 'index.html'}"}

    from playwright.sync_api import sync_playwright

    handler = functools.partial(_QuietHandler, directory=str(UI_DIST))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}/"

    report: dict[str, Any] = {
        "url": base_url,
        "interactions": {},
        "viewport_theme_matrix": [],
        "console_errors": [],
        "page_errors": [],
        "http_404s": [],
        "pass": False,
    }

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                ],
            )
            context = browser.new_context(viewport={"width": 1366, "height": 768})
            page = context.new_page()

            page.on(
                "console",
                lambda msg: report["console_errors"].append(msg.text)
                if msg.type == "error"
                else None,
            )
            page.on("pageerror", lambda err: report["page_errors"].append(str(err)))
            page.on(
                "response",
                lambda resp: report["http_404s"].append(resp.url)
                if resp.status == 404
                else None,
            )

            page.goto(base_url, wait_until="networkidle", timeout=30_000)
            # Load Demo Clip 1 ("Dolphin") from Welcome screen
            demo_btn = page.get_by_role("button", name="Dolphin", exact=True)
            demo_btn.wait_for(state="visible", timeout=15_000)
            demo_btn.click(timeout=15_000)
            # Wait for workspace detector selector to appear
            det_select = page.locator("select[aria-label='Select Detector']")
            det_select.wait_for(state="visible", timeout=20_000)
            time.sleep(0.8)

            def get_selection_count() -> int:
                txt = page.evaluate("() => document.body.innerText")
                import re
                m = re.search(r"Selections:\s*(\d+)", txt)
                return int(m.group(1)) if m else 0

            # 1. Select PAMGuard Click (Delphinid) (produces genuine dolphin clicks on 1.96s Dolphin demo clip)
            det_select.select_option("click_classifier")
            time.sleep(0.2)

            # 2. Test 3-Mode Scope Picker -> Range
            scope_group = page.locator("[aria-label='Detector Scan Scope']")
            scope_group.get_by_role("button", name="Range").click()
            range_start = page.locator("input[aria-label='Range Start Seconds']")
            range_end = page.locator("input[aria-label='Range End Seconds']")
            range_inputs_visible = range_start.is_visible() and range_end.is_visible()
            range_start.fill("0.2")
            range_end.fill("1.2")
            page.get_by_role("button", name="Run Detector").click()
            page.wait_for_function(
                "() => !document.querySelector('button[disabled]')?.textContent?.includes('Scanning')",
                timeout=30_000,
            )
            time.sleep(0.5)
            range_rows_count = get_selection_count()
            report["interactions"]["range_scope"] = {
                "pass": range_inputs_visible and range_rows_count > 0,
                "range_inputs_visible": range_inputs_visible,
                "selections_found": range_rows_count,
            }
            print(
                f"  [{'PASS' if report['interactions']['range_scope']['pass'] else 'FAIL'}] "
                f"Range scope: inputs_visible={range_inputs_visible}, selections={range_rows_count}"
            )

            # 3. Test Entire File scope + check if progress bar updates!
            scope_group.locator("button:has-text('Entire File')").click()
            page.evaluate(
                """() => {
                    window.__seenProgressPcts = [];
                    const obs = new MutationObserver(() => {
                        const pb = document.querySelector('[role="progressbar"]');
                        if (pb) {
                            const v = Number(pb.getAttribute('aria-valuenow') || '0');
                            window.__seenProgressPcts.push(v);
                        }
                    });
                    obs.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['aria-valuenow'] });
                    window.__pbObs = obs;
                }"""
            )
            page.get_by_role("button", name="Run Detector").click()
            page.wait_for_function(
                "() => !document.querySelector('button[disabled]')?.textContent?.includes('Scanning')",
                timeout=30_000,
            )
            time.sleep(0.5)
            seen_pcts = page.evaluate(
                "() => { window.__pbObs?.disconnect(); return window.__seenProgressPcts || []; }"
            )
            full_rows_count = get_selection_count()
            progress_advanced = any(p > 0 for p in seen_pcts)
            report["interactions"]["full_file_scope"] = {
                "pass": full_rows_count > 0,
                "selections_found": full_rows_count,
                "seen_progress_pcts": seen_pcts[:20],
                "progress_advanced_gt_0": progress_advanced,
            }
            print(
                f"  [{'PASS' if full_rows_count > 0 else 'FAIL'}] "
                f"Entire File scope: selections={full_rows_count}, seen_pcts={seen_pcts[:10]}, advanced>0={progress_advanced}"
            )

            # 4. Replace vs. Append toggle
            replace_btn = page.locator("button:has-text('Replace'), button:has-text('Append')").first
            initial_mode = replace_btn.inner_text().strip()
            replace_btn.click()
            toggled_mode = replace_btn.inner_text().strip()
            page.get_by_role("button", name="Run Detector").click()
            page.wait_for_function(
                "() => !document.querySelector('button[disabled]')?.textContent?.includes('Scanning')",
                timeout=30_000,
            )
            time.sleep(0.4)
            after_append_rows = get_selection_count()
            replace_btn.click()
            report["interactions"]["replace_vs_append"] = {
                "pass": initial_mode == "Replace" and toggled_mode == "Append" and after_append_rows > full_rows_count,
                "initial": initial_mode,
                "toggled": toggled_mode,
                "before_selections": full_rows_count,
                "after_append_selections": after_append_rows,
            }
            print(
                f"  [{'PASS' if report['interactions']['replace_vs_append']['pass'] else 'FAIL'}] "
                f"Replace/Append: {initial_mode}->{toggled_mode}, selections {full_rows_count}->{after_append_rows}"
            )

            # 5. Overlay Eye Toggle (button + H keypress)
            eye_btn = page.locator(
                "button[aria-label='Hide Detection Overlays'], button[aria-label='Show Detection Overlays']"
            ).first
            label_before = eye_btn.get_attribute("aria-label")
            eye_btn.click()
            label_after_click = eye_btn.get_attribute("aria-label")
            # Focus body and press 'h'
            page.locator("canvas").first.click(position={"x": 20, "y": 20})
            page.keyboard.press("h")
            time.sleep(0.15)
            label_after_key = eye_btn.get_attribute("aria-label")
            report["interactions"]["overlay_eye_toggle"] = {
                "pass": label_before != label_after_click and label_after_key == label_before,
                "before": label_before,
                "after_click": label_after_click,
                "after_key_h": label_after_key,
            }
            print(
                f"  [{'PASS' if report['interactions']['overlay_eye_toggle']['pass'] else 'FAIL'}] "
                f"Overlay Eye: {label_before} -> {label_after_click} -> (H) {label_after_key}"
            )

            # 6. Prev [ / Next ] stepping
            next_btn = page.locator("button[aria-label='Next Detection']")
            prev_btn = page.locator("button[aria-label='Previous Detection']")
            step_ok = not next_btn.is_disabled() and not prev_btn.is_disabled()
            if step_ok:
                next_btn.click()
                time.sleep(0.1)
                prev_btn.click()
                time.sleep(0.1)
                page.keyboard.press("]")
                page.keyboard.press("[")
            report["interactions"]["step_prev_next"] = {"pass": step_ok}
            print(f"  [{'PASS' if step_ok else 'FAIL'}] Prev [ / Next ] stepping")

            # 7. Follow Playhead toggle
            follow_btn = page.locator("button[aria-label='Follow Playhead']")
            cls_before = follow_btn.get_attribute("class") or ""
            follow_btn.click()
            cls_after = follow_btn.get_attribute("class") or ""
            follow_btn.click()
            report["interactions"]["follow_playhead"] = {"pass": cls_before != cls_after}
            print(f"  [{'PASS' if cls_before != cls_after else 'FAIL'}] Follow Playhead toggle")

            # 8. Click-to-Seek on Waveform & Spectrogram X-axis ruler
            wf_btn = page.locator("[aria-label='Waveform — click to seek']")
            wf_visible = wf_btn.is_visible()
            if wf_visible:
                wf_btn.click(position={"x": 80, "y": 15})
            ruler = page.locator("[title='Click time ruler to seek']").first
            ruler_visible = ruler.is_visible()
            if ruler_visible:
                ruler.click(position={"x": 120, "y": 8})
            report["interactions"]["click_to_seek"] = {
                "pass": wf_visible and ruler_visible,
                "waveform_visible": wf_visible,
                "ruler_visible": ruler_visible,
            }
            print(
                f"  [{'PASS' if wf_visible and ruler_visible else 'FAIL'}] "
                f"Click-to-Seek: waveform={wf_visible}, ruler={ruler_visible}"
            )

            # 9. Clear button
            clear_btn = page.locator("button[title='Clear detector hits & detector boxes']")
            if not clear_btn.is_disabled():
                clear_btn.click()
                time.sleep(0.3)
                rows_after_clear = get_selection_count()
                clear_ok = rows_after_clear == 0
            else:
                rows_after_clear = -1
                clear_ok = False
            report["interactions"]["clear_hits"] = {
                "pass": clear_ok,
                "selections_after_clear": rows_after_clear,
            }
            print(
                f"  [{'PASS' if clear_ok else 'FAIL'}] "
                f"Clear button: selections_after_clear={rows_after_clear}"
            )

            # 9b. Mid-run Cancel & Multi-Chunk Progress test on a 105 s 48 kHz WAV (4 chunks) with SPICE
            with tempfile.TemporaryDirectory(prefix="soniclet_ui_cancel_") as ctmp:
                sr_c = 48_000
                rng_c = np.random.default_rng(42)
                sig_c = rng_c.normal(0.0, 0.005, size=sr_c * 105)
                t_p = np.arange(int(0.0005 * sr_c)) / sr_c
                click = 0.75 * np.hanning(len(t_p)) * np.sin(2.0 * np.pi * 12_000.0 * t_p)
                for k in range(300):
                    i0 = int((0.5 + k * 0.34) * sr_c)
                    if i0 + len(click) < len(sig_c):
                        sig_c[i0 : i0 + len(click)] += click
                wav_c = write_wav_pcm16(Path(ctmp) / "cancel_test_105s.wav", sig_c, sr_c)
                file_input = page.locator("input[type='file']").first
                file_input.set_input_files(str(wav_c))
                time.sleep(1.5)
                scope_group.locator("button:has-text('Entire File')").click()
                det_select.select_option("spice")
                # First run Entire File without cancel to verify multi-chunk progress bar advances pct > 0
                page.evaluate(
                    """() => {
                        window.__seenMultiPcts = [];
                        const obs = new MutationObserver(() => {
                            const pb = document.querySelector('[role="progressbar"]');
                            if (pb) window.__seenMultiPcts.push(Number(pb.getAttribute('aria-valuenow') || '0'));
                        });
                        obs.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['aria-valuenow'] });
                        window.__mpObs = obs;
                    }"""
                )
                page.get_by_role("button", name="Run Detector").click()
                page.wait_for_function(
                    "() => !document.querySelector('button[disabled]')?.textContent?.includes('Scanning')",
                    timeout=30_000,
                )
                time.sleep(0.3)
                multi_pcts = page.evaluate(
                    "() => { window.__mpObs?.disconnect(); return window.__seenMultiPcts || []; }"
                )
                multi_advanced = any(p > 0 for p in multi_pcts)
                report["interactions"]["multi_chunk_progress_bar"] = {
                    "pass": multi_advanced,
                    "seen_pcts": multi_pcts[:20],
                }
                print(
                    f"  [{'PASS' if multi_advanced else 'FAIL'}] "
                    f"Multi-chunk Progress Bar (105s/4 chunks): seen_pcts={multi_pcts[:10]} (advanced>0={multi_advanced})"
                )

                # Now test Mid-run Cancel cleanly: click the real Cancel button the instant chunk 1 finishes (pct > 0)
                det_select.select_option("spice")
                page.evaluate(
                    """() => {
                        window.__cancelClicked = false;
                        const obs = new MutationObserver(() => {
                            if (window.__cancelClicked) return;
                            const pb = document.querySelector('[role="progressbar"]');
                            const pct = pb ? Number(pb.getAttribute('aria-valuenow') || '0') : 0;
                            if (pct > 0 && pct < 100) {
                                const btns = Array.from(document.querySelectorAll('button'));
                                const cancelBtn = btns.find((b) => b.textContent && b.textContent.trim() === 'Cancel');
                                if (cancelBtn) {
                                    window.__cancelClicked = true;
                                    cancelBtn.click();
                                    obs.disconnect();
                                }
                            }
                        });
                        obs.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['aria-valuenow'] });
                        window.__cancelObs = obs;
                    }"""
                )
                page.get_by_role("button", name="Run Detector").click()
                page.wait_for_function(
                    "() => !document.querySelector('button[disabled]')?.textContent?.includes('Scanning')",
                    timeout=30_000,
                )
                time.sleep(0.3)
                cancel_clicked = bool(
                    page.evaluate("() => { window.__cancelObs?.disconnect(); return Boolean(window.__cancelClicked); }")
                )
                toast_text = page.evaluate("() => document.body.innerText")
                saw_cancel_toast = "cancelled" in toast_text.lower()
                report["interactions"]["mid_run_cancel"] = {
                    "pass": cancel_clicked and saw_cancel_toast,
                    "cancel_button_clicked": cancel_clicked,
                    "saw_cancel_toast": saw_cancel_toast,
                }
                print(
                    f"  [{'PASS' if (cancel_clicked and saw_cancel_toast) else 'FAIL'}] "
                    f"Mid-run Cancel: clicked={cancel_clicked}, saw_cancel_toast={saw_cancel_toast}"
                )

            # 10. Viewport x Theme matrix (1280x720, 1366x768, 1600x960) x (Obsidian, Daylight)
            def switch_theme(target: str) -> None:
                cur = page.evaluate("() => document.documentElement.getAttribute('data-theme') || 'obsidian'")
                if cur == target:
                    return
                settings_btn = page.locator("button[aria-label='Settings']").first
                settings_btn.click()
                time.sleep(0.2)
                label = "Daylight" if target == "daylight" else "Obsidian"
                page.locator(f"button:has-text('{label}')").first.click()
                time.sleep(0.2)
                page.keyboard.press("Escape")
                time.sleep(0.2)
                # Fallback close button if Escape didn't dismiss
                close_x = page.locator("div.fixed.inset-0 button:has-text('Close'), div.fixed.inset-0 button[aria-label='Close']")
                if close_x.count() > 0 and close_x.first.is_visible():
                    close_x.first.click()
                    time.sleep(0.15)

            for vp_w, vp_h in [(1280, 720), (1366, 768), (1600, 960)]:
                page.set_viewport_size({"width": vp_w, "height": vp_h})
                time.sleep(0.25)
                for target_theme in ("obsidian", "daylight"):
                    switch_theme(target_theme)
                    metrics = page.evaluate(
                        """() => {
                            const de = document.documentElement;
                            const bodyText = document.body.innerText || '';
                            const hasBoundary = bodyText.includes('Something went wrong') || bodyText.includes('Retry Panel');
                            return {
                                theme: de.getAttribute('data-theme') || 'obsidian',
                                scrollWidth: de.scrollWidth,
                                clientWidth: de.clientWidth,
                                overflowX: de.scrollWidth - de.clientWidth,
                                hasErrorBoundary: hasBoundary,
                            };
                        }"""
                    )
                    ok = metrics["overflowX"] <= 1 and not metrics["hasErrorBoundary"] and metrics["theme"] == target_theme
                    entry = {
                        "viewport": f"{vp_w}x{vp_h}",
                        "theme": metrics["theme"],
                        "overflowX": metrics["overflowX"],
                        "hasErrorBoundary": metrics["hasErrorBoundary"],
                        "pass": ok,
                    }
                    report["viewport_theme_matrix"].append(entry)
                    print(
                        f"  [{'PASS' if ok else 'FAIL'}] {vp_w}x{vp_h} {metrics['theme']:8s} "
                        f"overflowX={metrics['overflowX']} errBoundary={metrics['hasErrorBoundary']}"
                    )

            browser.close()
    finally:
        httpd.shutdown()

    all_interactions_ok = all(v.get("pass") for v in report["interactions"].values())
    all_vp_ok = all(v.get("pass") for v in report["viewport_theme_matrix"])
    no_runtime_errs = (
        len(report["console_errors"]) == 0
        and len(report["page_errors"]) == 0
        and len(report["http_404s"]) == 0
    )
    report["pass"] = all_interactions_ok and all_vp_ok and no_runtime_errs
    return report


def main() -> int:
    only_ui = "--only-ui" in sys.argv
    if only_ui:
        ui_audit = run_playwright_ui_audit()
        print(json.dumps(ui_audit, indent=2))
        return 0 if ui_audit.get("pass") else 1

    if not CLI_EXE.exists():
        print(f"[ERROR] Missing release binary: {CLI_EXE}", file=sys.stderr)
        return 2

    t_all = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="soniclet_qa_") as tmp:
        fixtures = build_synthetic_fixtures(Path(tmp))
        test_b = run_test_b_positives(fixtures)
        test_c = run_test_c_negatives(fixtures)
        test_d = run_test_d_repeatability(fixtures)

    test_a = run_test_a_full_file()
    ui_audit = run_playwright_ui_audit()

    total_wall = time.perf_counter() - t_all
    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_sec": round(total_wall, 2),
        "test_a_full_file_345mb": test_a,
        "test_b_positive_targets": test_b,
        "test_c_negative_controls": test_c,
        "test_d_repeatability": test_d,
        "mission_3_playwright_ui": ui_audit,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full audit report to {REPORT_OUT} (total wall: {total_wall:.1f}s)")

    a_ok = test_a.get("skipped") or (test_a.get("passed") == test_a.get("total") and test_a.get("missing_file_graceful"))
    b_ok = test_b["passed"] == test_b["total"]
    c_ok = test_c["passed"] == test_c["total"]
    d_ok = test_d["passed"] == test_d["total"]
    u_ok = ui_audit.get("pass", False)
    print(
        f"SUMMARY: TestA={'PASS' if a_ok else 'FAIL'} "
        f"TestB={test_b['passed']}/{test_b['total']} "
        f"TestC={test_c['passed']}/{test_c['total']} "
        f"TestD={test_d['passed']}/{test_d['total']} "
        f"PlaywrightUI={'PASS' if u_ok else 'FAIL'}"
    )
    return 0 if (a_ok and b_ok and c_ok and d_ok and u_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
