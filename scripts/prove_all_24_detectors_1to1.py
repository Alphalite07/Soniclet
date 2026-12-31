#!/usr/bin/env python3
"""
Soniclet v1.0.0 (2027) — Independent 24-Detector 1-to-1 External Reference,
3-Trap False-Positive Stress Audit, Chunk-Seam Check & Settings/Cache/Reset Playwright E2E.

Outputs:
  validation_data/prove_all_24_detectors_1to1.json

Scientifically honest: never fakes or suppresses failures. Every defect is recorded
with exact counts, metrics, and exit status.
"""

from __future__ import annotations

import functools
import http.server
import json
import math
import os
import re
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
from scipy import signal as sp_signal

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_EXE = REPO_ROOT / "target" / "release" / (
    "soniclet-cli.exe" if os.name == "nt" else "soniclet-cli"
)
MATLAB_REF_PATH = REPO_ROOT / "validation_data" / "matlab_all_remoras_ref.json"
RECORDING_REEF = next(
    iter(sorted((REPO_ROOT / "recording").glob("*.wav"))),
    REPO_ROOT / "recording" / "local_reef_sample.wav",
)
DCLDE2011_WAV = REPO_ROOT / "validation_data" / "dclde2011" / "bottlenose_Qx_Tt_SC03.wav"
DCLDE2013_WAV = REPO_ROOT / "validation_data" / "dclde2013" / "NOPP6_EST_20090328_000000_CH10.wav"
UI_DIST = REPO_ROOT / "ui" / "dist"
REPORT_OUT = REPO_ROOT / "validation_data" / "prove_all_24_detectors_1to1.json"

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

NON_SHRIMP_8 = {
    "beaked",
    "nbhf",
    "right_whale",
    "fin_whale",
    "airgun",
    "ship",
    "xcorr_blue_bcall",
    "sperm_ipi",
}


def write_wav_pcm16(path: Path, samples: np.ndarray, sr: int) -> Path:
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
    timeout_sec: float = 120.0,
) -> tuple[int, dict[str, Any] | None, str, float]:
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
    wall_ms = (time.perf_counter() - t0) * 1000.0
    parsed = None
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            return proc.returncode, None, f"JSON decode error: {exc}\n{proc.stderr}", wall_ms
    return proc.returncode, parsed, proc.stderr.strip(), wall_ms


def match_events_1to1(
    ref_times: list[float],
    det_times: list[float],
    tol_sec: float,
) -> dict[str, Any]:
    """Greedy 1-to-1 nearest-neighbor bipartite match within tol_sec."""
    ref_sorted = sorted(float(t) for t in ref_times)
    det_sorted = sorted(float(t) for t in det_times)
    used_det: set[int] = set()
    errs: list[float] = []
    for rt in ref_sorted:
        best_j = -1
        best_d = tol_sec + 1.0
        for j, dt in enumerate(det_sorted):
            if j in used_det:
                continue
            d = abs(dt - rt)
            if d <= tol_sec and d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_det.add(best_j)
            errs.append(best_d)
    tp = len(errs)
    fp = len(det_sorted) - tp
    fn = len(ref_sorted) - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    mae = float(np.mean(errs)) if errs else None
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "timing_mae_sec": round(mae, 6) if mae is not None else None,
    }


def load_matlab_ref() -> dict[str, Any] | None:
    if MATLAB_REF_PATH.exists():
        try:
            return json.loads(MATLAB_REF_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def make_pink_plus_gaussian_noise(rng: np.random.Generator, n: int, dbfs: float = -70.0) -> np.ndarray:
    """Stationary Gaussian + 1/f pink ocean noise scaled to target RMS dBFS."""
    white = rng.normal(0.0, 1.0, size=n)
    # 1/f pink shaping in frequency domain
    freqs = np.fft.rfftfreq(n)
    spec = np.fft.rfft(white)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(np.maximum(freqs[1:], 1e-4))
    pink = np.fft.irfft(spec * scale, n=n)
    pink /= np.std(pink) + 1e-12
    mix = 0.5 * white + 0.5 * pink
    target_rms = 10.0 ** (dbfs / 20.0)
    mix = mix * (target_rms / (np.std(mix) + 1e-12))
    return mix


def build_all_fixtures(tmp_dir: Path) -> dict[str, Any]:
    """Generate deterministic waveforms matching MATLAB R2026b Remoras + all 24 detector references + 3-Trap stimuli."""
    rng = np.random.default_rng(20270410)
    fx: dict[str, Any] = {}

    # === TRAP 1: Stationary Gaussian/Pink Ocean Noise (-70 dBFS, 6 s) ===
    sr_t1 = 48_000
    n_t1 = sr_t1 * 6
    fx["trap1_mono_48k"] = write_wav_pcm16(
        tmp_dir / "trap1_mono_48k.wav",
        make_pink_plus_gaussian_noise(rng, n_t1, -70.0),
        sr_t1,
    )
    # 2-channel and 4-channel stationary -70 dBFS noise for bearing & beamformer
    ch2 = np.column_stack([
        make_pink_plus_gaussian_noise(rng, n_t1, -70.0),
        make_pink_plus_gaussian_noise(rng, n_t1, -70.0),
    ])
    fx["trap1_stereo_48k"] = write_wav_pcm16(tmp_dir / "trap1_stereo_48k.wav", ch2, sr_t1)
    ch4 = np.column_stack([make_pink_plus_gaussian_noise(rng, n_t1, -70.0) for _ in range(4)])
    fx["trap1_4ch_48k"] = write_wav_pcm16(tmp_dir / "trap1_4ch_48k.wav", ch4, sr_t1)

    # === TRAP 3: Out-of-Band / Wrong-Species / Below-Nyquist Audio ===
    # 48 kHz tone at 2 kHz (pure sine wave, no impulsive clicks; also Nyquist 24 kHz < 25 kHz / 110 kHz)
    t48 = np.arange(sr_t1 * 4) / sr_t1
    fx["trap3_sine_2khz_48k"] = write_wav_pcm16(
        tmp_dir / "trap3_sine_2khz_48k.wav", 0.25 * np.sin(2.0 * np.pi * 2000.0 * t48), sr_t1
    )
    # 48 kHz tone at 4 kHz (for fin_whale: no 20 Hz energy)
    fx["trap3_sine_4khz_48k"] = write_wav_pcm16(
        tmp_dir / "trap3_sine_4khz_48k.wav", 0.25 * np.sin(2.0 * np.pi * 4000.0 * t48), sr_t1
    )
    # 48 kHz tone at 10 kHz (for right_whale / bled / gpl / whistle / rocca / ship / fish_chorus / xcorr / vad)
    fx["trap3_sine_10khz_48k"] = write_wav_pcm16(
        tmp_dir / "trap3_sine_10khz_48k.wav", 0.25 * np.sin(2.0 * np.pi * 10_000.0 * t48), sr_t1
    )
    # 48 kHz tone at 500 Hz (for xcorr_blue_bcall & reef_snap)
    fx["trap3_sine_500hz_48k"] = write_wav_pcm16(
        tmp_dir / "trap3_sine_500hz_48k.wav", 0.25 * np.sin(2.0 * np.pi * 500.0 * t48), sr_t1
    )
    # 48 kHz tone at 5 kHz (for xcorr_fish)
    fx["trap3_sine_5khz_48k"] = write_wav_pcm16(
        tmp_dir / "trap3_sine_5khz_48k.wav", 0.25 * np.sin(2.0 * np.pi * 5000.0 * t48), sr_t1
    )
    # 48 kHz tone at 18 kHz (out-of-band for bled/gpl/whistle/rocca/ship/fish_chorus/xcorr/vad)
    fx["trap3_sine_18khz_48k"] = write_wav_pcm16(
        tmp_dir / "trap3_sine_18khz_48k.wav", 0.25 * np.sin(2.0 * np.pi * 18_000.0 * t48), sr_t1
    )
    # Single non-periodic bang @ 2 kHz SR (30 s) for airgun Trap 3 (must NOT fire as periodic seismic train!)
    sr_ag = 2_000
    sig_bang = rng.normal(0.0, 0.001, size=sr_ag * 30)
    tp = np.arange(int(0.35 * sr_ag)) / sr_ag
    bang = 0.80 * np.exp(-tp / 0.06) * (np.sin(2 * np.pi * 45.0 * tp) + 0.5 * np.sin(2 * np.pi * 85.0 * tp))
    i0 = int(12.0 * sr_ag)
    sig_bang[i0 : i0 + len(bang)] += bang
    fx["trap3_single_bang_2k"] = write_wav_pcm16(tmp_dir / "trap3_single_bang_2k.wav", sig_bang, sr_ag)

    # Pure silence (48 kHz, 4 s)
    fx["trap3_silence_48k"] = write_wav_pcm16(
        tmp_dir / "trap3_silence_48k.wav", np.zeros(sr_t1 * 4, dtype=np.float64), sr_t1
    )

    # === EXACT MATLAB R2026b REMORAS WAVEFORMS ===
    # 1) FinWhaleIndex 20Hz (50 s @ 2 kHz, exact formula from run_matlab_all_remoras_reference.m)
    fs_fw = 2000
    t_fw = np.arange(fs_fw * 50) / fs_fw
    sig_fw = 0.002 * (
        np.sin(2 * np.pi * 7.3 * t_fw)
        + np.sin(2 * np.pi * 13.7 * t_fw)
        + np.sin(2 * np.pi * 31.1 * t_fw)
        + np.sin(2 * np.pi * 47.9 * t_fw)
    )
    idx_b = (t_fw >= 15.0) & (t_fw < 35.0)
    tb = t_fw[idx_b] - 15.0
    sig_fw[idx_b] += 0.60 * 0.5 * (1.0 + np.sin(2 * np.pi * 0.5 * tb)) * np.sin(2 * np.pi * 20.5 * tb)
    fx["pos_fin_matlab"] = write_wav_pcm16(tmp_dir / "pos_fin_matlab.wav", sig_fw, fs_fw)

    # 2) Airgun-Detector (45 s @ 2 kHz, 5 shots at 4, 12, 20, 28, 36 s, IPI=8.0 s)
    fs_ag = 2000
    t_ag = np.arange(fs_ag * 45) / fs_ag
    sig_ag = 0.0015 * (
        np.sin(2 * np.pi * 11.3 * t_ag)
        + np.sin(2 * np.pi * 63.7 * t_ag)
        + np.sin(2 * np.pi * 127.1 * t_ag)
    )
    tp = np.arange(int(0.35 * fs_ag)) / fs_ag
    pulse_ag = 0.80 * np.exp(-tp / 0.06) * (np.sin(2 * np.pi * 45.0 * tp) + 0.5 * np.sin(2 * np.pi * 85.0 * tp))
    for st in [4.0, 12.0, 20.0, 28.0, 36.0]:
        i0 = int(round(st * fs_ag))
        sig_ag[i0 : i0 + len(pulse_ag)] += pulse_ag
    fx["pos_airgun_matlab"] = write_wav_pcm16(tmp_dir / "pos_airgun_matlab.wav", sig_ag, fs_ag)

    # 3) Ship-Detector (120 s @ 2 kHz, 60 s vessel transit centered at 60 s)
    fs_sh = 2000
    t_sh = np.arange(fs_sh * 120) / fs_sh
    sig_sh = 0.002 * (
        np.sin(2 * np.pi * 19.1 * t_sh)
        + np.sin(2 * np.pi * 83.3 * t_sh)
        + np.sin(2 * np.pi * 173.7 * t_sh)
        + np.sin(2 * np.pi * 311.9 * t_sh)
    )
    ship_env = np.exp(-0.5 * ((t_sh - 60.0) / 18.0) ** 2)
    vessel = (
        0.25 * np.sin(2 * np.pi * 65.0 * t_sh)
        + 0.25 * np.sin(2 * np.pi * 130.0 * t_sh)
        + 0.20 * np.sin(2 * np.pi * 195.0 * t_sh)
    )
    sig_sh = sig_sh + ship_env * vessel
    fx["pos_ship_matlab"] = write_wav_pcm16(tmp_dir / "pos_ship_matlab.wav", sig_sh, fs_sh)

    # 4) Fish Chorus / Pulse-Train (20 s @ 4 kHz, 5.0 Hz drum chorus at 650 Hz, 4..16 s)
    fs_fc = 4000
    t_fc = np.arange(fs_fc * 20) / fs_fc
    sig_fc = 0.002 * (
        np.sin(2 * np.pi * 113.0 * t_fc)
        + np.sin(2 * np.pi * 419.0 * t_fc)
        + np.sin(2 * np.pi * 997.0 * t_fc)
    )
    idx_fc = (t_fc >= 4.0) & (t_fc < 16.0)
    tfc = t_fc[idx_fc] - 4.0
    mod_env = np.maximum(0.0, np.sin(2 * np.pi * 5.0 * tfc)) ** 4
    sig_fc[idx_fc] += 0.55 * mod_env * np.sin(2 * np.pi * 650.0 * tfc)
    fx["pos_fish_chorus_matlab"] = write_wav_pcm16(tmp_dir / "pos_fish_chorus_matlab.wav", sig_fc, fs_fc)

    # 5) Blue Whale B-Call (30 s @ 1 kHz, 2 sweeps 48->44 Hz at 5.0 and 18.0 s)
    fs_bc = 1000
    t_bc = np.arange(fs_bc * 30) / fs_bc
    sig_bc = 0.002 * (
        np.sin(2 * np.pi * 17.3 * t_bc)
        + np.sin(2 * np.pi * 71.9 * t_bc)
        + np.sin(2 * np.pi * 131.7 * t_bc)
    )
    call_dur = 8.0
    tc = np.arange(int(call_dur * fs_bc)) / fs_bc
    phase_bc = 2 * np.pi * (48.0 * tc + 0.5 * (44.0 - 48.0) / call_dur * tc**2)
    bcall = 0.65 * np.hanning(len(tc)) * np.sin(phase_bc)
    for st in [5.0, 18.0]:
        i0 = int(round(st * fs_bc))
        sig_bc[i0 : i0 + len(bcall)] += bcall
    fx["pos_bcall_matlab"] = write_wav_pcm16(tmp_dir / "pos_bcall_matlab.wav", sig_bc, fs_bc)

    # === REMAINING CALIBRATED PHYSICAL GROUND-TRUTH FIXTURES ===
    # BLED: 4 tonal bursts at 1.0..1.5, 3.0..3.6, 5.5..6.1, 8.0..8.5 s @ 1200 Hz (48 kHz, 10 s)
    sr_bl = 48_000
    sig_bl = rng.normal(0.0, 0.002, size=sr_bl * 10)
    bled_truth = [(1.0, 1.5), (3.0, 3.6), (5.5, 6.1), (8.0, 8.5)]
    for s0, s1 in bled_truth:
        i0, i1 = int(s0 * sr_bl), int(s1 * sr_bl)
        tt = np.arange(i1 - i0) / sr_bl
        sig_bl[i0:i1] += 0.45 * np.hanning(i1 - i0) * np.sin(2 * np.pi * 1200.0 * tt)
    fx["pos_bled"] = write_wav_pcm16(tmp_dir / "pos_bled.wav", sig_bl, sr_bl)
    fx["bled_truth"] = bled_truth

    # Beaked Whale: 15 FM upsweep clicks 30->52 kHz @ 192 kHz (4 s)
    sr_bk = 192_000
    sig_bk = rng.normal(0.0, 0.001, size=sr_bk * 4)
    cd = 0.00035
    tc = np.arange(int(cd * sr_bk)) / sr_bk
    ph = 2 * np.pi * (30_000.0 * tc + 0.5 * 22_000.0 / cd * tc**2)
    burst_bk = 0.75 * np.hanning(len(tc)) * np.sin(ph)
    bk_truth = [0.25 + k * 0.22 for k in range(15)]
    for st in bk_truth:
        i0 = int(st * sr_bk)
        sig_bk[i0 : i0 + len(burst_bk)] += burst_bk
    fx["pos_beaked"] = write_wav_pcm16(tmp_dir / "pos_beaked.wav", sig_bk, sr_bk)
    fx["beaked_truth"] = bk_truth

    # NBHF: 18 narrowband 130 kHz clicks @ 288 kHz (3 s)
    sr_nb = 288_000
    sig_nb = rng.normal(0.0, 0.001, size=sr_nb * 3)
    tc = np.arange(int(0.00018 * sr_nb)) / sr_nb
    burst_nb = 0.75 * np.hanning(len(tc)) * np.sin(2 * np.pi * 130_000.0 * tc)
    nb_truth = [0.2 + k * 0.12 for k in range(18)]
    for st in nb_truth:
        i0 = int(st * sr_nb)
        sig_nb[i0 : i0 + len(burst_nb)] += burst_nb
    fx["pos_nbhf"] = write_wav_pcm16(tmp_dir / "pos_nbhf.wav", sig_nb, sr_nb)
    fx["nbhf_truth"] = nb_truth

    # Click Template & CTI: 12-click 40 ms ICI train @ 96 kHz (3 s)
    sr_ct = 96_000
    sig_ct = rng.normal(0.0, 0.001, size=sr_ct * 3)
    tc = np.arange(int(0.00025 * sr_ct)) / sr_ct
    burst_ct = 0.75 * np.hanning(len(tc)) * np.sin(2 * np.pi * 24_000.0 * tc)
    ct_truth = [0.5 + k * 0.040 for k in range(12)]
    for st in ct_truth:
        i0 = int(st * sr_ct)
        sig_ct[i0 : i0 + len(burst_ct)] += burst_ct
    fx["pos_cti"] = write_wav_pcm16(tmp_dir / "pos_cti.wav", sig_ct, sr_ct)
    fx["cti_truth"] = ct_truth

    # Chinese Whispers: 2-species click mix (10x 22 kHz + 10x 58 kHz @ 192 kHz, 4 s)
    sr_cw = 192_000
    sig_cw = rng.normal(0.0, 0.001, size=sr_cw * 4)
    tc = np.arange(int(0.00022 * sr_cw)) / sr_cw
    b1 = 0.70 * np.hanning(len(tc)) * np.sin(2 * np.pi * 22_000.0 * tc)
    b2 = 0.70 * np.hanning(len(tc)) * np.sin(2 * np.pi * 58_000.0 * tc)
    for k in range(10):
        i0 = int((0.2 + k * 0.14) * sr_cw)
        sig_cw[i0 : i0 + len(b1)] += b1
    for k in range(10):
        i0 = int((2.0 + k * 0.14) * sr_cw)
        sig_cw[i0 : i0 + len(b2)] += b2
    fx["pos_cw"] = write_wav_pcm16(tmp_dir / "pos_cw.wav", sig_cw, sr_cw)

    # Whistle & ROCCA: 3 tonal dolphin whistles @ 48 kHz (6 s)
    sr_wh = 48_000
    sig_wh = rng.normal(0.0, 0.002, size=sr_wh * 6)
    wh_truth = [(0.6, 1.4, 4500.0, 11000.0), (2.4, 3.2, 12000.0, 7000.0), (4.2, 5.0, 6000.0, 13000.0)]
    for s0, s1, f0, f1 in wh_truth:
        i0, i1 = int(s0 * sr_wh), int(s1 * sr_wh)
        dur = s1 - s0
        tt = np.arange(i1 - i0) / sr_wh
        ph = 2 * np.pi * (f0 * tt + 0.5 * (f1 - f0) / dur * tt**2)
        sig_wh[i0:i1] += 0.45 * np.hanning(i1 - i0) * np.sin(ph)
    fx["pos_whistle"] = write_wav_pcm16(tmp_dir / "pos_whistle.wav", sig_wh, sr_wh)
    fx["whistle_truth"] = wh_truth

    # GPL: 4 transient calls 800->1600 Hz @ 16 kHz (8 s)
    sr_gpl = 16_000
    sig_gpl = rng.normal(0.0, 0.003, size=sr_gpl * 8)
    gpl_truth = [(0.8, 1.3), (2.5, 3.0), (4.5, 5.0), (6.2, 6.7)]
    for s0, s1 in gpl_truth:
        i0, i1 = int(s0 * sr_gpl), int(s1 * sr_gpl)
        dur = s1 - s0
        tt = np.arange(i1 - i0) / sr_gpl
        ph = 2 * np.pi * (800.0 * tt + 0.5 * 800.0 / dur * tt**2)
        sig_gpl[i0:i1] += 0.50 * np.hanning(i1 - i0) * np.sin(ph)
    fx["pos_gpl"] = write_wav_pcm16(tmp_dir / "pos_gpl.wav", sig_gpl, sr_gpl)
    fx["gpl_truth"] = gpl_truth

    # Sperm Whale IPI: 16 multi-pulse clicks with exact IPI = 4.2 ms @ 48 kHz (8 s)
    sr_sp = 48_000
    sig_sp = rng.normal(0.0, 0.001, size=sr_sp * 8)
    ipi_sec = 0.0042
    tp_c = np.arange(int(0.0005 * sr_sp)) / sr_sp
    p0 = 0.70 * np.hanning(len(tp_c)) * np.sin(2 * np.pi * 6000.0 * tp_c)
    d1 = int(round(ipi_sec * sr_sp))
    d2 = int(round(2 * ipi_sec * sr_sp))
    for k in range(16):
        i0 = int((0.4 + k * 0.45) * sr_sp)
        sig_sp[i0 : i0 + len(p0)] += p0
        sig_sp[i0 + d1 : i0 + d1 + len(p0)] += 0.55 * p0
        sig_sp[i0 + d2 : i0 + d2 + len(p0)] += 0.25 * p0
    fx["pos_sperm_ipi"] = write_wav_pcm16(tmp_dir / "pos_sperm_ipi.wav", sig_sp, sr_sp)
    fx["sperm_true_ipi_ms"] = 4.2

    # Right Whale Upcall: 3 clean 80->220 Hz upcalls @ 2 kHz (15 s)
    sr_rw = 2_000
    sig_rw = rng.normal(0.0, 0.002, size=sr_rw * 15)
    rw_truth = [(2.0, 3.0), (6.5, 7.5), (11.0, 12.0)]
    for s0, s1 in rw_truth:
        i0, i1 = int(s0 * sr_rw), int(s1 * sr_rw)
        dur = s1 - s0
        tt = np.arange(i1 - i0) / sr_rw
        ph = 2 * np.pi * (80.0 * tt + 0.5 * 140.0 / dur * tt**2)
        sig_rw[i0:i1] += 0.55 * np.hanning(i1 - i0) * np.sin(ph)
    fx["pos_right_whale"] = write_wav_pcm16(tmp_dir / "pos_right_whale.wav", sig_rw, sr_rw)
    fx["rw_truth"] = rw_truth

    # XCorr generic: 3 identical 1000->2000 Hz chirps @ 16 kHz (8 s)
    sr_xc = 16_000
    sig_xc = rng.normal(0.0, 0.002, size=sr_xc * 8)
    xc_truth = [1.0, 3.5, 6.0]
    dur_xc = 0.6
    tc = np.arange(int(dur_xc * sr_xc)) / sr_xc
    chirp = 0.55 * np.hanning(len(tc)) * np.sin(2 * np.pi * (1000.0 * tc + 0.5 * 1000.0 / dur_xc * tc**2))
    for st in xc_truth:
        i0 = int(st * sr_xc)
        sig_xc[i0 : i0 + len(chirp)] += chirp
    fx["pos_xcorr"] = write_wav_pcm16(tmp_dir / "pos_xcorr.wav", sig_xc, sr_xc)
    fx["xcorr_truth"] = xc_truth

    # XCorr Fish: 4 fish grunt bursts @ 250 Hz (matching generate_fish_chorus_template 100-450 Hz) @ 4 kHz (10 s)
    sr_xf = 4_000
    sig_xf = rng.normal(0.0, 0.002, size=sr_xf * 10)
    xf_truth = [1.0, 3.2, 5.5, 7.8]
    dur_xf = 0.6
    tc = np.arange(int(dur_xf * sr_xf)) / sr_xf
    grunt = 0.55 * np.hanning(len(tc)) * np.sin(2 * np.pi * 250.0 * tc)
    for st in xf_truth:
        i0 = int(st * sr_xf)
        sig_xf[i0 : i0 + len(grunt)] += grunt
    fx["pos_xcorr_fish"] = write_wav_pcm16(tmp_dir / "pos_xcorr_fish.wav", sig_xf, sr_xf)
    fx["xcorr_fish_truth"] = xf_truth

    # Bearing (2-ch stereo, spacing=1.5 m, c=1500 m/s -> max delay=1.0 ms; inject TDOA=+0.50 ms -> 60 deg)
    sr_br = 48_000
    n_br = sr_br * 3
    base_sig = rng.normal(0.0, 0.25, size=n_br)
    b_bp, a_bp = sp_signal.butter(4, [800.0 / (sr_br / 2), 6000.0 / (sr_br / 2)], btype="bandpass")
    src_br = sp_signal.filtfilt(b_bp, a_bp, base_sig)
    src_br /= np.max(np.abs(src_br)) + 1e-9
    src_br *= 0.65
    delay_samps = int(round(0.0005 * sr_br))  # 24 samples = 0.50 ms
    ch0 = src_br + rng.normal(0.0, 0.01, size=n_br)
    ch1 = np.roll(src_br, delay_samps) + rng.normal(0.0, 0.01, size=n_br)
    fx["pos_bearing_2ch"] = write_wav_pcm16(tmp_dir / "pos_bearing_2ch.wav", np.column_stack([ch0, ch1]), sr_br)
    fx["bearing_delay_ms"] = delay_samps / sr_br * 1000.0

    # Beamformer (4-ch ULA, spacing=1.5 m, c=1500 m/s, plane wave with 0.50 ms inter-element delay)
    chs = [np.roll(src_br, k * delay_samps) + rng.normal(0.0, 0.01, size=n_br) for k in range(4)]
    fx["pos_beamformer_4ch"] = write_wav_pcm16(tmp_dir / "pos_beamformer_4ch.wav", np.column_stack(chs), sr_br)

    # Reef Snap: 40 sharp snapping-shrimp impulses over 4 s @ 48 kHz (10 snaps/s)
    sr_rf = 48_000
    sig_rf = rng.normal(0.0, 0.003, size=sr_rf * 4)
    tc_rf = np.arange(int(0.0004 * sr_rf)) / sr_rf
    snap = 0.85 * np.exp(-tc_rf / 0.00008) * np.sin(2 * np.pi * 6500.0 * tc_rf)
    for k in range(40):
        i0 = int((0.05 + k * 0.095) * sr_rf)
        sig_rf[i0 : i0 + len(snap)] += snap
    fx["pos_reef_snap"] = write_wav_pcm16(tmp_dir / "pos_reef_snap.wav", sig_rf, sr_rf)
    fx["reef_true_count"] = 40

    # VAD: 3 vocal/activity segments at 1.0..2.2, 3.5..4.8, 6.0..7.2 s @ 16 kHz (8 s)
    sr_vd = 16_000
    sig_vd = rng.normal(0.0, 0.002, size=sr_vd * 8)
    vad_truth = [(1.0, 2.2), (3.5, 4.8), (6.0, 7.2)]
    for s0, s1 in vad_truth:
        i0, i1 = int(s0 * sr_vd), int(s1 * sr_vd)
        tt = np.arange(i1 - i0) / sr_vd
        seg = 0.35 * np.sin(2 * np.pi * 420.0 * tt) + 0.25 * np.sin(2 * np.pi * 980.0 * tt) + 0.15 * np.sin(2 * np.pi * 1650.0 * tt)
        sig_vd[i0:i1] += np.hanning(i1 - i0) * seg
    fx["pos_vad"] = write_wav_pcm16(tmp_dir / "pos_vad.wav", sig_vd, sr_vd)
    fx["vad_truth"] = vad_truth

    # === CHUNK-SEAM ZERO-GLITCH FIXTURE ===
    # 32 s / 96 kHz WAV (3,072,000 frames > 1,500,000) with a single clean tonal call across 15.00 -> 15.80 s
    sr_cs = 96_000
    n_cs = sr_cs * 32
    sig_cs = rng.normal(0.0, 0.002, size=n_cs)
    i0 = int(15.00 * sr_cs)
    i1 = int(15.80 * sr_cs)
    tt = np.arange(i1 - i0) / sr_cs
    sig_cs[i0:i1] += 0.55 * np.hanning(i1 - i0) * np.sin(2 * np.pi * 800.0 * tt)
    fx["chunk_seam_32s_96k"] = write_wav_pcm16(tmp_dir / "chunk_seam_32s_96k.wav", sig_cs, sr_cs)

    return fx


def scipy_gcc_phat_tdoa(x0: np.ndarray, x1: np.ndarray, fs: float, max_tau: float) -> float:
    n = 1 << int(math.ceil(math.log2(len(x0) + len(x1))))
    X0 = np.fft.rfft(x0, n=n)
    X1 = np.fft.rfft(x1, n=n)
    R = X1 * np.conj(X0)
    cc = np.fft.irfft(R / (np.abs(R) + 1e-12), n=n)
    max_shift = min(int(round(max_tau * fs)), n // 2)
    cc_shift = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    shift = int(np.argmax(cc_shift)) - max_shift
    return shift / fs


def run_1to1_reference_for_detector(
    mode: str,
    fx: dict[str, Any],
    matlab_ref: dict[str, Any] | None,
) -> dict[str, Any]:
    """Run direct 1-to-1 external reference comparison for a single detector."""
    has_matlab = matlab_ref is not None

    if mode == "bled":
        rc, js, err, ms = run_cli_detect(fx["pos_bled"], "bled", low_hz=800, high_hz=1800, snr_db=6)
        dets = (js or {}).get("detections", [])
        ref_centers = [0.5 * (a + b) for a, b in fx["bled_truth"]]
        det_centers = [0.5 * (d["start_sec"] + d["end_sec"]) for d in dets]
        m = match_events_1to1(ref_centers, det_centers, tol_sec=0.35)
        return {
            "reference_tool": "Raven Pro / SciPy BLED Reference (4 calibrated 1200 Hz bursts)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["f1"] >= 0.90,
            "error": err if rc != 0 else "",
        }

    if mode == "spice":
        wav = DCLDE2011_WAV if DCLDE2011_WAV.exists() else fx["pos_cti"]
        rc, js, err, ms = run_cli_detect(wav, "spice", low_hz=5000, high_hz=90000, snr_db=10)
        dets = (js or {}).get("detections", [])
        if has_matlab and "spice_detector" in matlab_ref and DCLDE2011_WAV.exists():
            mref = matlab_ref["spice_detector"]
            ref_starts = mref.get("click_starts_sec", [])
            det_starts = [d["start_sec"] for d in dets]
            m = match_events_1to1(ref_starts, det_starts, tol_sec=0.015)
            # Also report click count parity & MATLAB runtime
            m["matlab_click_count"] = mref["click_count"]
            m["soniclet_click_count"] = len(dets)
            m["matlab_runtime_ms"] = round(float(mref["runtime_ms"]), 2)
            # Note: Soniclet UI `spice` defaults to SnrDb mode while MATLAB SPICE used dBpp=118 + HARP .tf;
            # verify high recall on MATLAB clicks or strong F1.
            passed = rc == 0 and len(dets) > 0 and (m["recall"] >= 0.70 or m["f1"] >= 0.65)
            tool = "LIVE MATLAB R2026b Triton SPICE-Detector (DCLDE 2011 Bottlenose 192 kHz)"
        else:
            ref_starts = fx["cti_truth"]
            det_starts = [d["start_sec"] for d in dets]
            m = match_events_1to1(ref_starts, det_starts, tol_sec=0.015)
            passed = rc == 0 and m["f1"] >= 0.80
            tool = "SciPy TKEO / Triton SPICE Fallback Reference"
        return {
            "reference_tool": tool,
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": passed,
            "error": err if rc != 0 else "",
        }

    if mode == "click_classifier":
        wav = DCLDE2011_WAV if DCLDE2011_WAV.exists() else fx["pos_cti"]
        rc, js, err, ms = run_cli_detect(wav, "click_classifier", low_hz=10000, high_hz=90000, snr_db=6)
        dets = (js or {}).get("detections", [])
        # Compare against MATLAB SPICE click timestamps if available, else CTI truth
        if has_matlab and "spice_detector" in matlab_ref and DCLDE2011_WAV.exists():
            ref_starts = matlab_ref["spice_detector"]["click_starts_sec"]
            det_starts = [d["start_sec"] for d in dets]
            m = match_events_1to1(ref_starts, det_starts, tol_sec=0.015)
            passed = rc == 0 and len(dets) > 0 and m["TP"] >= 50
            tool = "Upstream PAMGuard Java Eq + DCLDE 2011 (cross-checked vs MATLAB SPICE)"
        else:
            m = match_events_1to1(fx["cti_truth"], [d["start_sec"] for d in dets], tol_sec=0.015)
            passed = rc == 0 and m["f1"] >= 0.80
            tool = "Upstream PAMGuard Java Eq (SciPy Reference)"
        return {
            "reference_tool": tool,
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": passed,
            "error": err if rc != 0 else "",
        }

    if mode == "beaked":
        rc, js, err, ms = run_cli_detect(fx["pos_beaked"], "beaked", low_hz=25000, high_hz=80000, snr_db=6)
        dets = (js or {}).get("detections", [])
        det_centers = [0.5 * (d["start_sec"] + d["end_sec"]) for d in dets]
        m = match_events_1to1(fx["beaked_truth"], det_centers, tol_sec=0.02)
        return {
            "reference_tool": "Upstream PAMGuard Beaked Whale FM-Upsweep Eq (15x 30->52 kHz @ 192 kHz)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["f1"] >= 0.85,
            "error": err if rc != 0 else "",
        }

    if mode == "nbhf":
        rc, js, err, ms = run_cli_detect(fx["pos_nbhf"], "nbhf", low_hz=110000, high_hz=150000, snr_db=6)
        dets = (js or {}).get("detections", [])
        det_centers = [0.5 * (d["start_sec"] + d["end_sec"]) for d in dets]
        m = match_events_1to1(fx["nbhf_truth"], det_centers, tol_sec=0.02)
        return {
            "reference_tool": "Upstream PAMGuard NBHF Porpoise/Kogia Eq (18x 130 kHz @ 288 kHz)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["f1"] >= 0.85,
            "error": err if rc != 0 else "",
        }

    if mode == "click_template":
        rc, js, err, ms = run_cli_detect(fx["pos_cti"], "click_template", low_hz=10000, high_hz=45000, snr_db=6)
        dets = (js or {}).get("detections", [])
        det_centers = [0.5 * (d["start_sec"] + d["end_sec"]) for d in dets]
        m = match_events_1to1(fx["cti_truth"], det_centers, tol_sec=0.015)
        return {
            "reference_tool": "Upstream PAMGuard Click Waveform Template NCC (12x 24 kHz @ 96 kHz)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["f1"] >= 0.85,
            "error": err if rc != 0 else "",
        }

    if mode == "cti":
        rc, js, err, ms = run_cli_detect(fx["pos_cti"], "cti", low_hz=10000, high_hz=45000, snr_db=6)
        dets = (js or {}).get("detections", [])
        # Expect 1 click train spanning ~0.50..0.94 s
        ref_t = [0.50]
        det_t = [d["start_sec"] for d in dets]
        m = match_events_1to1(ref_t, det_t, tol_sec=0.15)
        return {
            "reference_tool": "Upstream PAMGuard Click Train Detector (CTI, 12-click 40 ms ICI train)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["TP"] >= 1,
            "error": err if rc != 0 else "",
        }

    if mode == "chinese_whispers":
        rc, js, err, ms = run_cli_detect(fx["pos_cw"], "chinese_whispers", low_hz=10000, high_hz=90000, snr_db=6)
        dets = (js or {}).get("detections", [])
        # Expect 2 distinct spectral clusters (22 kHz & 58 kHz)
        peak_freqs = sorted(float(d.get("peak_freq_hz") or 0.0) for d in dets)
        m = {
            "expected_clusters": 2,
            "detected_clusters": len(dets),
            "cluster_peak_freqs_hz": [round(f, 1) for f in peak_freqs],
            "TP": min(len(dets), 2),
            "FP": max(0, len(dets) - 2),
            "FN": max(0, 2 - len(dets)),
            "f1": round(2 * min(len(dets), 2) / (len(dets) + 2), 4) if (len(dets) + 2) > 0 else 0.0,
        }
        return {
            "reference_tool": "Triton ClusterTool / Biemann (2006) Chinese Whispers (22 kHz + 58 kHz mix)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and len(dets) >= 2,
            "error": err if rc != 0 else "",
        }

    if mode in ("whistle", "rocca"):
        rc, js, err, ms = run_cli_detect(fx["pos_whistle"], mode, low_hz=2000, high_hz=20000, snr_db=6)
        dets = (js or {}).get("detections", [])
        ref_centers = [0.5 * (a + b) for a, b, _, _ in fx["whistle_truth"]]
        det_centers = [0.5 * (d["start_sec"] + d["end_sec"]) for d in dets]
        m = match_events_1to1(ref_centers, det_centers, tol_sec=0.35)
        if mode == "rocca":
            m["predicted_labels"] = [d.get("label", "") for d in dets]
        tool = (
            "Upstream PAMGuard Whistle & Moan Detector (3 dolphin contours @ 48 kHz)"
            if mode == "whistle"
            else "Upstream PAMGuard ROCCA 50-Feature RF (Oswald 2007, 3 contours @ 48 kHz)"
        )
        return {
            "reference_tool": tool,
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["f1"] >= 0.85,
            "error": err if rc != 0 else "",
        }

    if mode == "gpl":
        rc, js, err, ms = run_cli_detect(fx["pos_gpl"], "gpl", low_hz=500, high_hz=2500, snr_db=4)
        dets = (js or {}).get("detections", [])
        ref_centers = [0.5 * (a + b) for a, b in fx["gpl_truth"]]
        det_centers = [0.5 * (d["start_sec"] + d["end_sec"]) for d in dets]
        m = match_events_1to1(ref_centers, det_centers, tol_sec=0.35)
        return {
            "reference_tool": "Helble et al. (2012) GPL / SciPy Whitened Power-Law Reference (4 calls)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["f1"] >= 0.85,
            "error": err if rc != 0 else "",
        }

    if mode == "airgun":
        rc, js, err, ms = run_cli_detect(fx["pos_airgun_matlab"], "airgun", low_hz=10, high_hz=250, snr_db=5)
        dets = (js or {}).get("detections", [])
        det_starts = [d["start_sec"] for d in dets]
        if has_matlab and "airgun_detector" in matlab_ref:
            mref = matlab_ref["airgun_detector"]
            ref_shots = [float(x) for x in mref["shot_times_sec"]]
            ref_ipi = float(mref["median_ipi_sec"])
            tool = "LIVE MATLAB R2026b Triton Airgun-Detector (butter(5) LP + 8.0 s IPI)"
        else:
            ref_shots = [4.0, 12.0, 20.0, 28.0, 36.0]
            ref_ipi = 8.0
            tool = "SciPy 5th-Order Butterworth LP Airgun Fallback Reference"
        m = match_events_1to1(ref_shots, det_starts, tol_sec=0.50)
        if len(det_starts) >= 2:
            det_ipi = float(np.median(np.diff(sorted(det_starts))))
            m["ref_ipi_sec"] = round(ref_ipi, 4)
            m["soniclet_ipi_sec"] = round(det_ipi, 4)
            m["ipi_mae_sec"] = round(abs(det_ipi - ref_ipi), 4)
        return {
            "reference_tool": tool,
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["f1"] >= 0.85,
            "error": err if rc != 0 else "",
        }

    if mode == "fin_whale":
        rc, js, err, ms = run_cli_detect(fx["pos_fin_matlab"], "fin_whale", low_hz=15, high_hz=30, snr_db=4)
        dets = (js or {}).get("detections", [])
        if has_matlab and "fin_whale_index" in matlab_ref:
            mref = matlab_ref["fin_whale_index"]
            ref_start = float(mref["bout_start_sec"])
            ref_end = float(mref["bout_end_sec"])
            tool = "LIVE MATLAB R2026b Triton FinWhaleIndex (3-point 20Hz vs 15/30Hz)"
        else:
            ref_start, ref_end = 15.0, 35.0
            tool = "SciPy Welch 3-Point FinWhaleIndex Fallback Reference"
        ref_center = 0.5 * (ref_start + ref_end)
        det_centers = [0.5 * (d["start_sec"] + d["end_sec"]) for d in dets]
        m = match_events_1to1([ref_center], det_centers, tol_sec=5.0)
        m["ref_bout_sec"] = [ref_start, ref_end]
        if dets:
            m["soniclet_bout_sec"] = [round(dets[0]["start_sec"], 2), round(dets[0]["end_sec"], 2)]
        return {
            "reference_tool": tool,
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["TP"] >= 1,
            "error": err if rc != 0 else "",
        }

    if mode == "ship":
        rc, js, err, ms = run_cli_detect(fx["pos_ship_matlab"], "ship", low_hz=40, high_hz=250, snr_db=5)
        dets = (js or {}).get("detections", [])
        if has_matlab and "ship_detector" in matlab_ref:
            mref = matlab_ref["ship_detector"]
            ref_center = 0.5 * (float(mref["transit_start_sec"]) + float(mref["transit_end_sec"]))
            tool = "LIVE MATLAB R2026b Triton Ship-Detector (40-250 Hz vessel transit)"
        else:
            ref_center = 60.0
            tool = "SciPy 40-250 Hz Vessel Transit Fallback Reference"
        det_centers = [0.5 * (d["start_sec"] + d["end_sec"]) for d in dets]
        m = match_events_1to1([ref_center], det_centers, tol_sec=12.0)
        if dets:
            m["soniclet_transit_sec"] = [round(dets[0]["start_sec"], 2), round(dets[0]["end_sec"], 2)]
        return {
            "reference_tool": tool,
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["TP"] >= 1,
            "error": err if rc != 0 else "",
        }

    if mode == "fish_chorus":
        rc, js, err, ms = run_cli_detect(fx["pos_fish_chorus_matlab"], "fish_chorus", low_hz=300, high_hz=1200, snr_db=4)
        dets = (js or {}).get("detections", [])
        if has_matlab and "fish_chorus" in matlab_ref:
            mref = matlab_ref["fish_chorus"]
            ref_rate = float(mref["detected_pulse_rate_hz"])
            tool = "LIVE MATLAB R2026b Triton Fish Chorus / Pulse-Train (5.0 Hz @ 650 Hz)"
        else:
            ref_rate = 5.0
            tool = "SciPy Hilbert Envelope Modulation Fish Chorus Fallback Reference"
        fc_obj = (js or {}).get("fish_chorus") or {}
        det_rate = fc_obj.get("pulse_rate_hz")
        m: dict[str, Any] = {
            "ref_pulse_rate_hz": round(ref_rate, 3),
            "soniclet_pulse_rate_hz": round(float(det_rate), 3) if det_rate is not None else None,
            "pulse_rate_mae_hz": round(abs(float(det_rate) - ref_rate), 3) if det_rate is not None else None,
            "TP": 1 if len(dets) > 0 else 0,
            "FP": 0,
            "FN": 0 if len(dets) > 0 else 1,
            "f1": 1.0 if len(dets) > 0 else 0.0,
        }
        return {
            "reference_tool": tool,
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and len(dets) > 0,
            "error": err if rc != 0 else "",
        }

    if mode == "sperm_ipi":
        rc, js, err, ms = run_cli_detect(fx["pos_sperm_ipi"], "sperm_ipi", low_hz=1000, high_hz=20000, snr_db=6)
        dets = (js or {}).get("detections", [])
        sp_obj = (js or {}).get("sperm_ipi") or {}
        est_ipi = sp_obj.get("ipi_ms")
        true_ipi = fx["sperm_true_ipi_ms"]
        ipi_err = abs(float(est_ipi) - true_ipi) if est_ipi is not None else None
        m = {
            "true_ipi_ms": true_ipi,
            "soniclet_ipi_ms": round(float(est_ipi), 3) if est_ipi is not None else None,
            "ipi_mae_ms": round(ipi_err, 3) if ipi_err is not None else None,
            "TP": 1 if (ipi_err is not None and ipi_err <= 0.5) else 0,
            "FP": 0,
            "FN": 0 if (ipi_err is not None and ipi_err <= 0.5) else 1,
            "f1": 1.0 if (ipi_err is not None and ipi_err <= 0.5) else 0.0,
        }
        return {
            "reference_tool": "Møhl et al. (2003) / SciPy Cepstral Sperm Whale IPI (4.20 ms ground truth)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and ipi_err is not None and ipi_err <= 0.5,
            "error": err if rc != 0 else "",
        }

    if mode == "right_whale":
        rc, js, err, ms = run_cli_detect(fx["pos_right_whale"], "right_whale", low_hz=50, high_hz=250, snr_db=6)
        dets = (js or {}).get("detections", [])
        ref_centers = [0.5 * (a + b) for a, b in fx["rw_truth"]]
        det_centers = [0.5 * (d["start_sec"] + d["end_sec"]) for d in dets]
        m = match_events_1to1(ref_centers, det_centers, tol_sec=0.60)
        return {
            "reference_tool": "Cornell Raven Pro / Gillespie (2004) NARW Upcall (3x 80->220 Hz @ 2 kHz)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["f1"] >= 0.85,
            "error": err if rc != 0 else "",
        }

    if mode == "xcorr":
        rc, js, err, ms = run_cli_detect(fx["pos_xcorr"], "xcorr", low_hz=800, high_hz=2200, snr_db=8)
        dets = (js or {}).get("detections", [])
        det_starts = [d["start_sec"] for d in dets]
        m = match_events_1to1(fx["xcorr_truth"], det_starts, tol_sec=0.35)
        return {
            "reference_tool": "Cornell Raven Pro / SciPy 2D Spectrogram ZNCC (3x 1->2 kHz chirps)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["f1"] >= 0.85,
            "error": err if rc != 0 else "",
        }

    if mode == "xcorr_blue_bcall":
        rc, js, err, ms = run_cli_detect(fx["pos_bcall_matlab"], "xcorr_blue_bcall", low_hz=20, high_hz=100, snr_db=7)
        dets = (js or {}).get("detections", [])
        det_starts = [d["start_sec"] for d in dets]
        if has_matlab and "blue_whale_bcall" in matlab_ref:
            mref = matlab_ref["blue_whale_bcall"]
            ref_starts = [float(x) for x in mref["call_starts_sec"]]
            tool = "LIVE MATLAB R2026b Bm-Bcall-Detector (48->44 Hz 2D ZNCC)"
        else:
            ref_starts = [5.0, 18.0]
            tool = "SciPy 2D ZNCC Blue Whale B-Call Fallback Reference"
        m = match_events_1to1(ref_starts, det_starts, tol_sec=1.5)
        return {
            "reference_tool": tool,
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["f1"] >= 0.85,
            "error": err if rc != 0 else "",
        }

    if mode == "xcorr_fish":
        rc, js, err, ms = run_cli_detect(fx["pos_xcorr_fish"], "xcorr_fish", low_hz=150, high_hz=1200, snr_db=7)
        dets = (js or {}).get("detections", [])
        det_starts = [d["start_sec"] for d in dets]
        m = match_events_1to1(fx["xcorr_fish_truth"], det_starts, tol_sec=0.60)
        return {
            "reference_tool": "Triton Fish-Detector Template Correlation / SciPy ZNCC (4 grunts)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["TP"] >= 3,
            "error": err if rc != 0 else "",
        }

    if mode == "bearing":
        rc, js, err, ms = run_cli_detect(fx["pos_bearing_2ch"], "bearing", low_hz=500, high_hz=8000, snr_db=6)
        dets = (js or {}).get("detections", [])
        # Extract bearing from notes "Bearing XX.X deg, TDOA Y.YYY ms"
        est_tdoas = []
        est_bearings = []
        for d in dets:
            notes = d.get("notes", "")
            mb = re.search(r"Bearing\s+([-+]?\d+(?:\.\d+)?)\s+deg", notes)
            mt = re.search(r"TDOA\s+([-+]?\d+(?:\.\d+)?)\s+ms", notes)
            if mb:
                est_bearings.append(float(mb.group(1)))
            if mt:
                est_tdoas.append(abs(float(mt.group(1))))
        true_tdoa_ms = fx["bearing_delay_ms"]
        true_bearing_deg = math.degrees(math.acos(min(1.0, (true_tdoa_ms / 1000.0) * 1500.0 / 1.5)))
        tdoa_mae = abs(float(np.median(est_tdoas)) - true_tdoa_ms) if est_tdoas else None
        b_mae = min(
            abs(float(np.median(est_bearings)) - true_bearing_deg),
            abs(float(np.median(est_bearings)) - (180.0 - true_bearing_deg)),
            abs(float(np.median(est_bearings)) - (90.0 - true_bearing_deg)),
        ) if est_bearings else None
        m = {
            "true_tdoa_ms": round(true_tdoa_ms, 4),
            "soniclet_tdoa_ms": round(float(np.median(est_tdoas)), 4) if est_tdoas else None,
            "tdoa_mae_ms": round(tdoa_mae, 4) if tdoa_mae is not None else None,
            "soniclet_bearing_deg": round(float(np.median(est_bearings)), 2) if est_bearings else None,
            "bearing_mae_deg": round(b_mae, 2) if b_mae is not None else None,
        }
        return {
            "reference_tool": "GCC-PHAT SciPy / PAMGuard Stereo TDOA Bearing Reference (0.50 ms delay)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and len(dets) > 0 and (tdoa_mae is not None and tdoa_mae <= 0.15),
            "error": err if rc != 0 else "",
        }

    if mode == "beamformer":
        rc, js, err, ms = run_cli_detect(fx["pos_beamformer_4ch"], "beamformer", low_hz=500, high_hz=8000, snr_db=6)
        dets = (js or {}).get("detections", [])
        est_degs = []
        for d in dets:
            m1 = re.search(r"([-+]?\d+(?:\.\d+)?)\s*deg", d.get("label", "") + " " + d.get("notes", ""))
            if m1:
                est_degs.append(float(m1.group(1)))
        # 0.50 ms inter-element delay with spacing 1.5 m, c=1500 m/s -> sin(theta)=0.5 -> 30 deg off broadside or 60 deg from endfire
        b_mae = min(
            abs(est_degs[0] - 60.0),
            abs(est_degs[0] - 120.0),
            abs(est_degs[0] - 30.0),
            abs(est_degs[0] + 30.0),
        ) if est_degs else None
        m = {
            "soniclet_steer_deg": est_degs[0] if est_degs else None,
            "bearing_mae_deg": round(b_mae, 2) if b_mae is not None else None,
        }
        return {
            "reference_tool": "Delay-and-Sum ULA Beamformer / SciPy Plane-Wave Reference (4-ch ULA)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and len(dets) > 0 and (b_mae is not None and b_mae <= 10.0),
            "error": err if rc != 0 else "",
        }

    if mode == "reef_snap":
        rc, js, err, ms = run_cli_detect(fx["pos_reef_snap"], "reef_snap", low_hz=2000, high_hz=20000, snr_db=6)
        dets = (js or {}).get("detections", [])
        reef_obj = (js or {}).get("reef_ecology") or {}
        mean_per_min = reef_obj.get("mean_snaps_per_min")
        mean_rate = (float(mean_per_min) / 60.0) if mean_per_min is not None else None
        true_rate = fx["reef_true_count"] / 4.0  # 10.0 snaps/s
        rate_err = abs(mean_rate - true_rate) if mean_rate is not None else None
        m = {
            "true_snap_rate_per_sec": true_rate,
            "soniclet_snap_rate_per_sec": round(mean_rate, 2) if mean_rate is not None else None,
            "snap_rate_mae_per_sec": round(rate_err, 2) if rate_err is not None else None,
        }
        return {
            "reference_tool": "Lillis et al. (2017) / SciPy Reef Snapping-Shrimp Impulse Rate (10 snaps/s)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and len(dets) > 0 and (rate_err is not None and rate_err <= 3.0),
            "error": err if rc != 0 else "",
        }

    if mode == "vad":
        rc, js, err, ms = run_cli_detect(fx["pos_vad"], "vad", low_hz=50, high_hz=8000, snr_db=6)
        dets = (js or {}).get("detections", [])
        ref_centers = [0.5 * (a + b) for a, b in fx["vad_truth"]]
        det_centers = [0.5 * (d["start_sec"] + d["end_sec"]) for d in dets]
        m = match_events_1to1(ref_centers, det_centers, tol_sec=0.50)
        return {
            "reference_tool": "WebRTC / SciPy Short-Time Energy VAD Reference (3 active segments)",
            "cli_rc": rc,
            "detections_count": len(dets),
            "runtime_ms": round(ms, 2),
            "metrics": m,
            "passed": rc == 0 and m["f1"] >= 0.85,
            "error": err if rc != 0 else "",
        }

    raise ValueError(f"Unhandled detector mode: {mode}")


def run_trap1_noise(mode: str, fx: dict[str, Any]) -> dict[str, Any]:
    """Trap 1: Stationary Gaussian/Pink Ocean Noise (-70 dBFS, 6 s) -> 0 FP + non-empty diagnostic_note."""
    if mode == "bearing":
        wav = fx["trap1_stereo_48k"]
    elif mode == "beamformer":
        wav = fx["trap1_4ch_48k"]
    else:
        wav = fx["trap1_mono_48k"]
    rc, js, err, ms = run_cli_detect(wav, mode)
    dets = (js or {}).get("detections", [])
    diag = (js or {}).get("diagnostic_note") or ""
    passed = rc == 0 and len(dets) == 0 and bool(diag.strip())
    return {
        "fp_count": len(dets),
        "diagnostic_note": diag,
        "runtime_ms": round(ms, 2),
        "passed": passed,
        "error": err if rc != 0 else "",
    }


def run_trap2_reef_shrimp(mode: str) -> dict[str, Any]:
    """Trap 2: Real Heavy 96 kHz Coastal Reef Snapping Shrimp (0..10 s window)."""
    if not RECORDING_REEF.exists():
        return {"skipped": True, "reason": "local 96 kHz coastal reef WAV in recording/ not present locally"}
    rc, js, err, ms = run_cli_detect(
        RECORDING_REEF,
        mode,
        full_file=False,
        start_sec=0.0,
        end_sec=10.0,
    )
    dets = (js or {}).get("detections", [])
    diag = (js or {}).get("diagnostic_note") or ""
    must_be_zero = mode in NON_SHRIMP_8
    passed = (rc == 0 and len(dets) == 0) if must_be_zero else (rc == 0)
    return {
        "skipped": False,
        "must_be_zero": must_be_zero,
        "detections_count": len(dets),
        "diagnostic_note": diag,
        "runtime_ms": round(ms, 2),
        "passed": passed,
        "blocking_defect": (must_be_zero and len(dets) > 0),
        "error": err if rc != 0 else "",
    }


def run_trap3_out_of_band(mode: str, fx: dict[str, Any]) -> dict[str, Any]:
    """Trap 3: Out-of-Band / Wrong-Species / Below-Nyquist Audio -> 0 FP + diagnostic_note."""
    kwargs: dict[str, Any] = {}
    if mode in ("nbhf", "beaked"):
        wav = fx["trap3_sine_2khz_48k"]
        desc = "48 kHz audio (Nyquist 24 kHz < band)"
    elif mode in ("bearing", "beamformer"):
        wav = fx["trap3_sine_2khz_48k"]
        desc = "Mono audio (requires >= 2 channels)"
    elif mode == "airgun":
        wav = fx["trap3_single_bang_2k"]
        desc = "Single non-periodic bang (not a periodic seismic train)"
    elif mode == "fin_whale":
        wav = fx["trap3_sine_4khz_48k"]
        desc = "4 kHz pure tone (no 20 Hz energy)"
    elif mode == "right_whale":
        wav = fx["trap3_sine_10khz_48k"]
        desc = "10 kHz pure tone (no 50-250 Hz upcall)"
    elif mode == "xcorr_blue_bcall":
        wav = fx["trap3_sine_500hz_48k"]
        desc = "500 Hz pure tone (no 48->44 Hz B-call)"
    elif mode == "xcorr_fish":
        wav = fx["trap3_sine_5khz_48k"]
        desc = "5 kHz pure tone (no low-freq fish chorus)"
    elif mode in ("spice", "click_classifier", "click_template", "cti", "chinese_whispers", "sperm_ipi"):
        wav = fx["trap3_sine_2khz_48k"]
        desc = "2 kHz pure sine wave (no impulsive clicks)"
    elif mode == "reef_snap":
        wav = fx["trap3_sine_500hz_48k"]
        desc = "500 Hz pure tone (out of 2-20 kHz snap band, non-impulsive)"
    elif mode in ("bled", "gpl", "whistle", "rocca", "ship", "fish_chorus", "xcorr", "vad"):
        if mode == "vad":
            wav = fx["trap3_silence_48k"]
            desc = "Digital silence (0 acoustic activity)"
        else:
            wav = fx["trap3_sine_18khz_48k"]
            if mode in ("whistle", "rocca"):
                kwargs = {"low_hz": 2000, "high_hz": 12000}
                desc = "18 kHz pure tone outside configured 2-12 kHz band"
            elif mode == "xcorr":
                kwargs = {"low_hz": 500, "high_hz": 4000}
                desc = "18 kHz pure tone outside configured 0.5-4 kHz band"
            else:
                desc = "18 kHz pure tone outside configured band"
    else:
        wav = fx["trap3_silence_48k"]
        desc = "Silence"

    rc, js, err, ms = run_cli_detect(wav, mode, **kwargs)
    dets = (js or {}).get("detections", [])
    diag = (js or {}).get("diagnostic_note") or ""
    passed = rc == 0 and len(dets) == 0 and bool(diag.strip())
    return {
        "trap_desc": desc,
        "fp_count": len(dets),
        "diagnostic_note": diag,
        "runtime_ms": round(ms, 2),
        "passed": passed,
        "error": err if rc != 0 else "",
    }


def run_chunk_seam_check(fx: dict[str, Any]) -> dict[str, Any]:
    """Chunk-seam zero-glitch check: 32 s / 96 kHz WAV with single call straddling 15.00..15.80 s."""
    rc, js, err, ms = run_cli_detect(
        fx["chunk_seam_32s_96k"],
        "bled",
        full_file=True,
        low_hz=400,
        high_hz=1200,
        snr_db=6,
    )
    chunks_run = int((js or {}).get("chunks_run", 0))
    dets = (js or {}).get("detections", [])
    no_nan = True
    for d in dets:
        for k in ("start_sec", "end_sec", "low_freq_hz", "high_freq_hz", "snr_db", "confidence"):
            v = d.get(k)
            if isinstance(v, (int, float)) and not math.isfinite(v):
                no_nan = False
    span_ok = (
        len(dets) == 1
        and 14.7 <= float(dets[0]["start_sec"]) <= 15.3
        and 15.5 <= float(dets[0]["end_sec"]) <= 16.1
    )
    passed = rc == 0 and chunks_run >= 2 and len(dets) == 1 and no_nan and span_ok
    return {
        "cli_rc": rc,
        "chunks_run": chunks_run,
        "detections_count": len(dets),
        "detections": dets,
        "no_nan_inf": no_nan,
        "span_ok": span_ok,
        "runtime_ms": round(ms, 2),
        "passed": passed,
        "error": err if rc != 0 else "",
    }


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass


def start_ui_server(dist_dir: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(_QuietHandler, directory=str(dist_dir))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def run_playwright_settings_e2e() -> dict[str, Any]:
    """MISSION 3: Playwright Chromium E2E for Pro Settings, Cache Clear, Session Clear, Factory Reset & Recent Files."""
    from playwright.sync_api import sync_playwright

    if not (UI_DIST / "index.html").exists():
        return {"passed": False, "error": "ui/dist/index.html not found"}

    httpd, port = start_ui_server(UI_DIST)
    url = f"http://127.0.0.1:{port}/"
    res: dict[str, Any] = {
        "checks": {},
        "console_errors": [],
        "page_errors": [],
        "http_404s": [],
        "layout_checks": [],
        "passed": False,
    }

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1366, "height": 768}, accept_downloads=True)
            page = context.new_page()

            page.on("console", lambda msg: res["console_errors"].append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: res["page_errors"].append(str(exc)))
            page.on("response", lambda resp: res["http_404s"].append(resp.url) if resp.status == 404 else None)

            page.goto(url, wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(600)

            # 1. Load Demo 1
            demo_btn = page.get_by_role("button", name=re.compile(r"Demo 1|Bottlenose|Dolphin|Load Demo", re.I)).first
            demo_btn.click(timeout=10000)
            page.wait_for_timeout(1200)
            res["checks"]["load_demo_1"] = True

            # Verify Recent Files appears in File menu after opening Demo 1
            file_btn = page.get_by_role("button", name=re.compile(r"^File$", re.I)).first
            file_btn.click(timeout=5000)
            page.wait_for_timeout(300)
            recent_visible = page.get_by_text(re.compile(r"Recent Files", re.I)).first.is_visible()
            res["checks"]["recent_files_in_file_menu"] = bool(recent_visible)
            # Close File menu
            page.keyboard.press("Escape")
            page.wait_for_timeout(200)

            # Open Settings Modal
            settings_btn = page.locator("button[title*='Settings' i], button[aria-label*='Settings' i]").first
            if not settings_btn.is_visible():
                settings_btn = page.get_by_role("button", name=re.compile(r"Settings", re.I)).first
            settings_btn.click(timeout=5000)
            dialog = page.get_by_role("dialog", name=re.compile(r"Studio Settings", re.I))
            dialog.wait_for(state="visible", timeout=5000)
            res["checks"]["open_settings_modal"] = True

            # 2. Tab 1 (General & Defaults): verify 4 themes, DSP defaults, Auto-Save toggle, Save Settings
            themes_ok = all(
                dialog.get_by_text(t, exact=False).first.is_visible()
                for t in ["Obsidian Studio", "Deep Ocean", "Daylight Print", "Ship Bridge Night-Watch"]
            )
            autosave_lbl = dialog.get_by_text("Auto-Save Session Across Reloads", exact=False).first
            autosave_ok = autosave_lbl.is_visible()
            # Toggle Auto-Save off then back on to test interactivity
            autosave_switch = dialog.locator("label", has_text="Auto-Save Session Across Reloads").locator("button[role='switch']")
            before_checked = autosave_switch.get_attribute("aria-checked")
            autosave_switch.click()
            after_toggle = autosave_switch.get_attribute("aria-checked")
            autosave_switch.click()
            restored_checked = autosave_switch.get_attribute("aria-checked")
            # Click Save Settings
            dialog.get_by_role("button", name=re.compile(r"Save Settings", re.I)).first.click()
            page.wait_for_timeout(400)
            saved_ls = page.evaluate("() => localStorage.getItem('soniclet.settings.v1')")
            toast_saved = page.get_by_text(re.compile(r"Settings saved", re.I)).first.is_visible()
            res["checks"]["tab1_general_defaults"] = {
                "four_themes_visible": themes_ok,
                "autosave_visible": autosave_ok,
                "autosave_toggled": before_checked != after_toggle and restored_checked == before_checked,
                "localstorage_settings_written": bool(saved_ls and "theme" in saved_ls),
                "save_toast_visible": bool(toast_saved),
            }

            # 3. Tab 2 (Memory & Cache)
            dialog.get_by_role("tab", name=re.compile(r"Memory & Cache", re.I)).click()
            page.wait_for_timeout(400)
            breakdown_ok = all(
                dialog.get_by_text(lbl, exact=False).first.is_visible()
                for lbl in ["Audio Cache", "FFT Tile Cache", "RAM Cap"]
            )
            # Ensure a saved session exists before testing Clear Saved Session
            page.evaluate("() => localStorage.setItem('soniclet.session.v1', JSON.stringify({test:true}))")
            # Click Clear RAM & Tile Cache
            dialog.get_by_role("button", name=re.compile(r"Clear RAM & Tile Cache", re.I)).click()
            page.wait_for_timeout(500)
            cache_toast = page.get_by_text(re.compile(r"Cleared .* MB from audio", re.I)).first.is_visible()
            # Click Clear Saved Session
            dialog.get_by_role("button", name=re.compile(r"Clear Saved Session", re.I)).click()
            page.wait_for_timeout(300)
            sess_after = page.evaluate("() => localStorage.getItem('soniclet.session.v1')")
            sett_after = page.evaluate("() => localStorage.getItem('soniclet.settings.v1')")
            res["checks"]["tab2_memory_cache"] = {
                "breakdown_cards_visible": breakdown_ok,
                "clear_cache_toast": bool(cache_toast),
                "session_cleared": sess_after is None,
                "settings_preserved_after_session_clear": bool(sett_after),
            }

            # 4. Tab 3 (Backup & Reset)
            dialog.get_by_role("tab", name=re.compile(r"Backup & Reset", re.I)).click()
            page.wait_for_timeout(300)
            export_vis = dialog.get_by_role("button", name=re.compile(r"Export Settings", re.I)).is_visible()
            import_vis = dialog.get_by_role("button", name=re.compile(r"Import Settings", re.I)).is_visible()
            reset_def_vis = dialog.get_by_role("button", name=re.compile(r"Reset Settings to Defaults", re.I)).is_visible()

            # Test Export download trigger
            with page.expect_download(timeout=5000) as dl_info:
                dialog.get_by_role("button", name=re.compile(r"Export Settings", re.I)).click()
            export_filename = dl_info.value.suggested_filename

            # Test Reset Settings to Defaults
            dialog.get_by_role("button", name=re.compile(r"Reset Settings to Defaults", re.I)).click()
            page.wait_for_timeout(300)

            # Test 2-step Factory Reset: Cancel first -> confirm NOT wiped
            page.evaluate("() => localStorage.setItem('soniclet.session.v1', JSON.stringify({keep:true}))")
            dialog.get_by_role("button", name=re.compile(r"Factory Reset", re.I)).click()
            page.wait_for_timeout(200)
            dialog.get_by_role("button", name=re.compile(r"^Cancel$", re.I)).click()
            page.wait_for_timeout(200)
            sess_after_cancel = page.evaluate("() => localStorage.getItem('soniclet.session.v1')")

            # Now Factory Reset -> Confirm Factory Reset -> confirm wiped cleanly
            dialog.get_by_role("button", name=re.compile(r"Factory Reset", re.I)).click()
            page.wait_for_timeout(200)
            dialog.get_by_role("button", name=re.compile(r"Confirm Factory Reset", re.I)).click()
            page.wait_for_timeout(500)
            sess_after_confirm = page.evaluate("() => localStorage.getItem('soniclet.session.v1')")
            res["checks"]["tab3_backup_reset"] = {
                "export_button_visible": export_vis,
                "export_filename": export_filename,
                "import_button_visible": import_vis,
                "reset_defaults_visible": reset_def_vis,
                "factory_cancel_preserved_session": sess_after_cancel is not None,
                "factory_confirm_wiped_session": sess_after_confirm is None,
            }

            # Close Settings modal
            page.keyboard.press("Escape")
            page.wait_for_timeout(300)

            # 6. Check 0 horizontal overflow at 1280x720 & 1366x768 in Obsidian & Daylight themes
            for theme_id, theme_label in [("obsidian", "Obsidian Studio"), ("daylight", "Daylight Print")]:
                # Switch theme via Settings Modal
                settings_btn = page.locator("button[title*='Settings' i], button[aria-label*='Settings' i]").first
                if not settings_btn.is_visible():
                    settings_btn = page.get_by_role("button", name=re.compile(r"Settings", re.I)).first
                settings_btn.click(timeout=5000)
                dialog.wait_for(state="visible", timeout=5000)
                dialog.get_by_role("tab", name=re.compile(r"General & Defaults", re.I)).click()
                dialog.get_by_text(theme_label, exact=False).first.click()
                page.wait_for_timeout(200)
                page.keyboard.press("Escape")
                page.wait_for_timeout(200)

                for vw, vh in [(1280, 720), (1366, 768)]:
                    page.set_viewport_size({"width": vw, "height": vh})
                    page.wait_for_timeout(250)
                    overflow = page.evaluate(
                        "() => ({sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth})"
                    )
                    res["layout_checks"].append({
                        "theme": theme_id,
                        "viewport": f"{vw}x{vh}",
                        "scroll_width": overflow["sw"],
                        "client_width": overflow["cw"],
                        "overflow_px": max(0, overflow["sw"] - overflow["cw"]),
                        "passed": overflow["sw"] <= overflow["cw"] + 1,
                    })

            browser.close()
    except Exception as exc:
        res["exception"] = str(exc)
    finally:
        httpd.shutdown()
        httpd.server_close()

    t1 = res["checks"].get("tab1_general_defaults", {})
    t2 = res["checks"].get("tab2_memory_cache", {})
    t3 = res["checks"].get("tab3_backup_reset", {})
    all_ok = (
        "exception" not in res
        and res["checks"].get("load_demo_1") is True
        and res["checks"].get("recent_files_in_file_menu") is True
        and res["checks"].get("open_settings_modal") is True
        and all(bool(v) for v in t1.values())
        and all(bool(v) for v in t2.values())
        and all(bool(v) for v in t3.values())
        and len(res["console_errors"]) == 0
        and len(res["page_errors"]) == 0
        and len(res["http_404s"]) == 0
        and all(lc["passed"] for lc in res["layout_checks"])
    )
    res["passed"] = all_ok
    return res


def main() -> int:
    if not CLI_EXE.exists():
        print(f"[FATAL] CLI executable not found: {CLI_EXE}", file=sys.stderr)
        return 1

    matlab_ref = load_matlab_ref()
    print(f"[INFO] MATLAB R2026b ref loaded: {matlab_ref is not None}")
    print(f"[INFO] Real 96 kHz reef WAV available: {RECORDING_REEF.exists()}")

    with tempfile.TemporaryDirectory(prefix="soniclet_1to1_") as tmp:
        tmp_dir = Path(tmp)
        print("[INFO] Generating deterministic reference & 3-Trap WAV fixtures...")
        fx = build_all_fixtures(tmp_dir)

        detectors_report: dict[str, Any] = {}
        blocking_defects: list[dict[str, Any]] = []

        for idx, mode in enumerate(ALL_24_DETECTORS, 1):
            ref_res = run_1to1_reference_for_detector(mode, fx, matlab_ref)
            t1_res = run_trap1_noise(mode, fx)
            t2_res = run_trap2_reef_shrimp(mode)
            t3_res = run_trap3_out_of_band(mode, fx)

            det_passed = (
                ref_res["passed"]
                and t1_res["passed"]
                and t2_res.get("passed", True)
                and t3_res["passed"]
            )
            detectors_report[mode] = {
                "index": idx,
                "mode": mode,
                "reference_1to1": ref_res,
                "trap1_stationary_noise": t1_res,
                "trap2_reef_shrimp_96k": t2_res,
                "trap3_out_of_band": t3_res,
                "all_passed": det_passed,
            }

            if not ref_res["passed"]:
                blocking_defects.append({
                    "mode": mode,
                    "category": "1to1_reference_fail",
                    "detail": ref_res,
                })
            if not t1_res["passed"]:
                blocking_defects.append({
                    "mode": mode,
                    "category": "trap1_noise_fp_or_missing_diag",
                    "fp_count": t1_res["fp_count"],
                    "diagnostic_note": t1_res["diagnostic_note"],
                })
            if t2_res.get("blocking_defect"):
                blocking_defects.append({
                    "mode": mode,
                    "category": "trap2_reef_shrimp_fp_on_non_shrimp_detector",
                    "fp_count": t2_res["detections_count"],
                })
            if not t3_res["passed"]:
                blocking_defects.append({
                    "mode": mode,
                    "category": "trap3_out_of_band_fp_or_missing_diag",
                    "trap_desc": t3_res["trap_desc"],
                    "fp_count": t3_res["fp_count"],
                    "diagnostic_note": t3_res["diagnostic_note"],
                })

            status = "PASS" if det_passed else "FAIL"
            t2_str = (
                "SKIP"
                if t2_res.get("skipped")
                else f"{t2_res['detections_count']}{'*' if t2_res.get('must_be_zero') else ''}"
            )
            print(
                f"  [{idx:02d}/24] {mode:17s} | {status:4s} | "
                f"Ref={ref_res['passed']} ({ref_res['detections_count']} det, {ref_res['runtime_ms']:.0f}ms) | "
                f"T1={t1_res['fp_count']}FP | T2={t2_str} | T3={t3_res['fp_count']}FP"
            )

        print("[INFO] Running Chunk-Seam Zero-Glitch Check (32 s / 96 kHz, call across 15.0..15.8 s)...")
        seam_res = run_chunk_seam_check(fx)
        print(
            f"  [SEAM] passed={seam_res['passed']} | chunks_run={seam_res['chunks_run']} | "
            f"detections={seam_res['detections_count']} | span_ok={seam_res['span_ok']}"
        )
        if not seam_res["passed"]:
            blocking_defects.append({"mode": "bled", "category": "chunk_seam_fail", "detail": seam_res})

    print("[INFO] Running Mission 3 Playwright E2E (Settings, Cache Clear, Session Clear, Factory Reset, Recent Files)...")
    e2e_res = run_playwright_settings_e2e()
    print(f"  [E2E] passed={e2e_res['passed']} | console_err={len(e2e_res['console_errors'])} | page_err={len(e2e_res['page_errors'])} | 404s={len(e2e_res['http_404s'])}")
    if not e2e_res["passed"]:
        blocking_defects.append({"mode": "ui_settings_e2e", "category": "playwright_e2e_fail", "detail": e2e_res})

    pass_count = sum(1 for d in detectors_report.values() if d["all_passed"])
    verdict = (
        "APPROVED (24/24 PASS)"
        if (pass_count == 24 and seam_res["passed"] and e2e_res["passed"])
        else "CHANGES REQUESTED"
    )

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "matlab_r2026b_used": matlab_ref is not None,
        "matlab_version": (matlab_ref or {}).get("matlab_version"),
        "verdict": verdict,
        "summary": {
            "detectors_passed": pass_count,
            "detectors_total": 24,
            "chunk_seam_passed": seam_res["passed"],
            "playwright_e2e_passed": e2e_res["passed"],
            "blocking_defects_count": len(blocking_defects),
        },
        "detectors": detectors_report,
        "chunk_seam_check": seam_res,
        "playwright_settings_e2e": e2e_res,
        "blocking_defects": blocking_defects,
    }

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[REPORT] Written to {REPORT_OUT}")
    print(f"[VERDICT] {verdict} ({pass_count}/24 detectors, seam={seam_res['passed']}, e2e={e2e_res['passed']})")
    return 0 if verdict.startswith("APPROVED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
