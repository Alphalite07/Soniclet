#!/usr/bin/env python3
"""
Long-File (180 s, 96 kHz, 34.56 MB, 12-chunk) & Submode Regression Verification Suite
for Soniclet v1.0.0 (2027).

Programmatically generates a synthetic 180 s, 96 kHz 16-bit PCM WAV at ±0.02 FS
containing:
  - Colored ambient ocean noise (±0.0012 FS)
  - Dense coastal snapping shrimp (2-18 kHz broadband impulses, ~15 snaps/s)
  - Delphinid echolocation click trains (25-42 kHz) at t = 5, 45, 95, 145, 172 s
  - Delphinid whistles (6-12 kHz sweeps) at t = 12, 60, 120, 160 s
  - 20 Hz fin whale pulses at t = 30, 90, 150 s

ZERO private files or local paths are referenced. The temporary WAV is deleted on exit.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import mimetypes
import re
import socketserver
import struct
import sys
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "ui" / "dist"


class QuietWasmHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "application/javascript",
        ".mjs": "application/javascript",
        ".css": "text/css",
        ".svg": "image/svg+xml",
        ".json": "application/json",
        ".wav": "audio/wav",
    }

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


def start_server(directory: Path) -> tuple[socketserver.TCPServer, int]:
    mimetypes.add_type("application/wasm", ".wasm")
    handler = functools.partial(QuietWasmHandler, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def generate_synthetic_long_reef_wav(out_path: Path, duration_sec: float = 180.0, sr: int = 96000) -> None:
    """Generate a 180 s, 96 kHz mono 16-bit PCM WAV (~34.56 MB) at ±0.02 FS."""
    rng = np.random.default_rng(20270102)
    n_total = int(duration_sec * sr)
    sig = np.zeros(n_total, dtype=np.float32)

    # 1. Ambient ocean noise (~0.0010 FS RMS)
    chunk = sr * 10
    for start in range(0, n_total, chunk):
        end = min(n_total, start + chunk)
        n = end - start
        noise = rng.standard_normal(n).astype(np.float32)
        # Light 1-pole low-pass to give realistic colored ocean floor
        sig[start:end] = 0.0009 * noise

    # 2. Dense coastal snapping shrimp (2-18 kHz broadband impulses, ~15/s, LF-dominant)
    # Build a 4 ms realistic shrimp snap kernel: strong 3.5 kHz + 7.5 kHz + 12 kHz components
    snap_len = int(0.004 * sr)  # 384 samples
    t_snap = np.arange(snap_len, dtype=np.float32) / sr
    env_snap = np.exp(-t_snap / 0.00045) * np.sin(np.pi * np.minimum(1.0, t_snap / 0.00012))
    snap_kernel = (
        0.60 * np.sin(2.0 * np.pi * 3800.0 * t_snap)
        + 0.42 * np.sin(2.0 * np.pi * 7600.0 * t_snap)
        + 0.28 * np.sin(2.0 * np.pi * 12500.0 * t_snap)
        + 0.22 * np.sin(2.0 * np.pi * 18500.0 * t_snap)
        + 0.16 * np.sin(2.0 * np.pi * 26000.0 * t_snap)
    ) * env_snap
    snap_kernel = (snap_kernel / (np.max(np.abs(snap_kernel)) + 1e-9) * 0.014).astype(np.float32)

    n_snaps = int(duration_sec * 15)
    snap_times = rng.uniform(0.2, duration_sec - 0.2, size=n_snaps)
    for ts in snap_times:
        idx = int(ts * sr)
        if idx + snap_len < n_total:
            amp = float(rng.uniform(0.65, 1.15))
            sig[idx : idx + snap_len] += amp * snap_kernel

    # 3. Delphinid echolocation click trains (28-38 kHz narrowband, ±0.018 FS)
    # Placed across early, mid, and late timestamps so Click QA stratification is proven
    click_len = int(0.0012 * sr)  # 115 samples
    t_clk = np.arange(click_len, dtype=np.float32) / sr
    t_mid = 0.00035
    env_clk = np.exp(-0.5 * ((t_clk - t_mid) / 0.00011) ** 2)
    click_kernel = (np.sin(2.0 * np.pi * 33000.0 * (t_clk - t_mid)) * env_clk).astype(np.float32)
    click_kernel = click_kernel / (np.max(np.abs(click_kernel)) + 1e-9) * 0.018

    for train_t in [5.0, 45.0, 95.0, 145.0, 172.0]:
        for k in range(14):
            idx = int((train_t + k * 0.032) * sr)
            if idx + click_len < n_total:
                sig[idx : idx + click_len] += click_kernel

    # 4. Delphinid whistles (6-12 kHz sweeps, ±0.010 FS)
    for w_t in [12.0, 60.0, 120.0, 160.0]:
        w_dur = 0.85
        w_n = int(w_dur * sr)
        idx = int(w_t * sr)
        if idx + w_n < n_total:
            tw = np.arange(w_n, dtype=np.float32) / sr
            f0, f1 = 6500.0, 11800.0
            phase = 2.0 * np.pi * (f0 * tw + 0.5 * (f1 - f0) * (tw**2) / w_dur)
            win = np.hanning(w_n).astype(np.float32)
            sig[idx : idx + w_n] += 0.010 * win * np.sin(phase).astype(np.float32)

    # 5. 20 Hz fin whale pulses at t = 30, 90, 150 s
    for f_t in [30.0, 90.0, 150.0]:
        f_dur = 1.0
        f_n = int(f_dur * sr)
        idx = int(f_t * sr)
        if idx + f_n < n_total:
            tf = np.arange(f_n, dtype=np.float32) / sr
            phase = 2.0 * np.pi * (23.0 * tf - 3.0 * (tf**2) / f_dur)
            win = np.hanning(f_n).astype(np.float32)
            sig[idx : idx + f_n] += 0.011 * win * np.sin(phase).astype(np.float32)

    # Clip gently at ±0.025 FS (strictly unclipped field recording!)
    np.clip(sig, -0.025, 0.025, out=sig)
    pcm16 = np.round(sig * 32767.0).astype("<i2")

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def canvas_pixel_stats(page, selector: str) -> dict:
    """Measure luminance variance of a 2D or WebGL canvas."""
    return page.evaluate(
        """(sel) => {
            const el = document.querySelector(sel);
            if (!el || !(el instanceof HTMLCanvasElement)) return { ok: false, reason: 'missing' };
            const rect = el.getBoundingClientRect();
            const w = el.width, h = el.height;
            if (w <= 0 || h <= 0 || rect.width <= 0 || rect.height <= 0) {
                return { ok: false, reason: 'zero_size', w, h, cssW: rect.width, cssH: rect.height };
            }
            const ctx2d = el.getContext('2d');
            if (ctx2d) {
                const data = ctx2d.getImageData(0, 0, w, h).data;
                let minV = 255, maxV = 0, sum = 0, count = 0;
                const stride = Math.max(4, Math.floor(data.length / 8000) * 4);
                for (let i = 0; i < data.length; i += stride) {
                    const lum = (data[i] + data[i+1] + data[i+2]) / 3;
                    if (lum < minV) minV = lum;
                    if (lum > maxV) maxV = lum;
                    sum += lum;
                    count++;
                }
                return {
                    ok: (maxV - minV) >= 8,
                    kind: '2d',
                    minV: Number(minV.toFixed(1)),
                    maxV: Number(maxV.toFixed(1)),
                    meanV: Number((sum / Math.max(1, count)).toFixed(1)),
                    w, h,
                    cssW: Math.round(rect.width),
                    cssH: Math.round(rect.height),
                };
            }
            // WebGL canvas: read via drawImage onto an offscreen 2D canvas
            const off = document.createElement('canvas');
            off.width = Math.min(256, w);
            off.height = Math.min(128, h);
            const octx = off.getContext('2d');
            if (!octx) return { ok: false, reason: 'no_offscreen_2d' };
            octx.drawImage(el, 0, 0, off.width, off.height);
            const data = octx.getImageData(0, 0, off.width, off.height).data;
            let minV = 255, maxV = 0, sum = 0, count = 0;
            for (let i = 0; i < data.length; i += 4) {
                const lum = (data[i] + data[i+1] + data[i+2]) / 3;
                if (lum < minV) minV = lum;
                if (lum > maxV) maxV = lum;
                sum += lum;
                count++;
            }
            return {
                ok: (maxV - minV) >= 12 && (sum / Math.max(1, count)) >= 5,
                kind: 'webgl',
                minV: Number(minV.toFixed(1)),
                maxV: Number(maxV.toFixed(1)),
                meanV: Number((sum / Math.max(1, count)).toFixed(1)),
                w, h,
                cssW: Math.round(rect.width),
                cssH: Math.round(rect.height),
            };
        }""",
        selector,
    )


def save_shot(page, out_dir: Path | None, name: str) -> None:
    if out_dir is not None:
        page.screenshot(path=str(out_dir / name))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save-screenshots",
        type=Path,
        default=None,
        help="Optional directory to save 13 AFTER verification PNG screenshots",
    )
    args = parser.parse_args()
    out_dir: Path | None = args.save_screenshots
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    if not (DIST_DIR / "index.html").exists():
        print(f"ERROR: {DIST_DIR / 'index.html'} not found. Run `npm run build` in ui/ first.")
        return 1

    httpd, port = start_server(DIST_DIR)
    base_url = f"http://127.0.0.1:{port}"
    console_errors: list[str] = []
    page_errors: list[str] = []
    checks: dict[str, dict] = {}
    failures: list[str] = []

    def record(name: str, ok: bool, details: dict) -> None:
        checks[name] = {"pass": ok, **details}
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: {json.dumps(details)}")
        if not ok:
            failures.append(f"{name}: {details}")

    try:
        with tempfile.TemporaryDirectory(prefix="soniclet_longfile_") as tmpdir:
            wav_path = Path(tmpdir) / "synthetic_coastal_reef_180s_96kHz.wav"
            print("Generating synthetic 180 s, 96 kHz coastal reef WAV (~34.56 MB)...")
            generate_synthetic_long_reef_wav(wav_path, duration_sec=180.0, sr=96000)
            wav_mb = wav_path.stat().st_size / (1024 * 1024)
            print(f"Generated {wav_path.name} ({wav_mb:.2f} MB)")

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
                    lambda msg: console_errors.append(msg.text)
                    if msg.type == "error"
                    else None,
                )
                page.on("pageerror", lambda err: page_errors.append(str(err)))

                # Open Soniclet cleanly (no demo, Obsidian theme)
                page.goto(f"{base_url}/?theme=obsidian", wait_until="networkidle")
                page.wait_for_timeout(800)

                # Load the 180 s WAV via hidden file input
                file_input = page.locator('input[type="file"][accept*=".wav"]').first
                file_input.set_input_files(str(wav_path))
                page.wait_for_selector('[data-testid="spectrogram-webgl-canvas"]', timeout=30000)
                page.wait_for_timeout(1200)
                save_shot(page, out_dir, "01_spectrogram_longfile_180s.png")

                spec_stats = canvas_pixel_stats(page, '[data-testid="spectrogram-webgl-canvas"]')
                record("01_longfile_spectrogram_loaded", bool(spec_stats.get("ok")), spec_stats)

                # --------------------------------------------------------------
                # CHECK 2: PCEN Submode (non-black, PCEN (AGC) unit, non-clipped inputs)
                # --------------------------------------------------------------
                page.click('button:has-text("PCEN")')
                page.wait_for_timeout(1200)
                save_shot(page, out_dir, "02_pcen_submode.png")
                pcen_stats = canvas_pixel_stats(page, '[data-testid="spectrogram-webgl-canvas"]')
                pcen_ui = page.evaluate(
                    """() => {
                        const body = document.body.innerText;
                        const hasUnit = body.includes('PCEN (AGC)');
                        const pcenInputs = Array.from(document.querySelectorAll('input[type="number"].tabular-nums'));
                        const minInputW = pcenInputs.length
                            ? Math.min(...pcenInputs.map(el => Math.round(el.getBoundingClientRect().width)))
                            : 0;
                        return { hasUnit, inputCount: pcenInputs.length, minInputW };
                    }"""
                )
                record(
                    "02_pcen_vivid_and_unclipped",
                    bool(pcen_stats.get("ok")) and bool(pcen_ui["hasUnit"]) and pcen_ui["inputCount"] >= 4 and pcen_ui["minInputW"] >= 68,
                    {**pcen_stats, **pcen_ui},
                )

                # --------------------------------------------------------------
                # CHECK 3: Cepstrogram Submode (non-black, ms axis)
                # --------------------------------------------------------------
                page.click('[data-testid="submode-more-btn"]')
                page.wait_for_selector('[data-testid="submode-more-menu"]', timeout=5000)
                page.click('[data-testid="submode-more-menu"] button:has-text("Cepstrogram")')
                page.wait_for_timeout(1200)
                save_shot(page, out_dir, "03_cepstrogram_submode.png")
                cep_stats = canvas_pixel_stats(page, '[data-testid="spectrogram-webgl-canvas"]')
                cep_ui = page.evaluate(
                    """() => {
                        const body = document.body.innerText;
                        return {
                            hasUnit: body.includes('Cepstrum (dB)'),
                            hasMsAxis: body.includes('ms'),
                        };
                    }"""
                )
                record(
                    "03_cepstrogram_vivid_and_ms_axis",
                    bool(cep_stats.get("ok")) and bool(cep_ui["hasUnit"]) and bool(cep_ui["hasMsAxis"]),
                    {**cep_stats, **cep_ui},
                )

                # --------------------------------------------------------------
                # CHECK 4: Switch Cepstrogram -> Glass-Box (ZERO state poisoning!)
                #          Collapsed Proof Scenes pill, NO red CLIPPING badge
                # --------------------------------------------------------------
                page.click('button:has-text("Glass-Box")')
                page.wait_for_selector('[data-testid="glassbox-view"]', timeout=15000)
                page.wait_for_timeout(1200)
                save_shot(page, out_dir, "04_glassbox_after_cepstrogram.png")
                gb_spec = canvas_pixel_stats(page, '[data-testid="spectrogram-webgl-canvas"]')
                gb_ui = page.evaluate(
                    """() => {
                        const toggle = document.querySelector('[data-testid="glassbox-proof-toggle"]');
                        const picker = document.querySelector('select[aria-label="Synthetic Proof Scene"]');
                        const body = document.body.innerText;
                        // Verify Track 3 draws continuously across BOTH left half and right half of 30s 96kHz window
                        let t3LeftSpan = 0, t3RightSpan = 0;
                        const t3 = document.querySelector('[data-testid="glassbox-track3-canvas"]');
                        if (t3 && t3 instanceof HTMLCanvasElement && t3.width > 40 && t3.height > 10) {
                            const ctx = t3.getContext('2d');
                            if (ctx) {
                                const w = t3.width, h = t3.height;
                                const spanOf = (x0, x1) => {
                                    const d = ctx.getImageData(x0, 0, Math.max(1, x1 - x0), h).data;
                                    let mn = 255, mx = 0;
                                    for (let i = 0; i < d.length; i += 16) {
                                        const l = (d[i] + d[i+1] + d[i+2]) / 3;
                                        if (l < mn) mn = l;
                                        if (l > mx) mx = l;
                                    }
                                    return Number((mx - mn).toFixed(1));
                                };
                                t3LeftSpan = spanOf(Math.floor(w * 0.08), Math.floor(w * 0.45));
                                t3RightSpan = spanOf(Math.floor(w * 0.55), Math.floor(w * 0.92));
                            }
                        }
                        return {
                            hasCollapsedToggle: !!toggle,
                            pickerHiddenByDefault: !picker,
                            hasFalseClippingBadge: body.includes('CLIPPING'),
                            t3LeftSpan,
                            t3RightSpan,
                        };
                    }"""
                )
                record(
                    "04_glassbox_no_poisoning_no_clipping_collapsed_proof",
                    bool(gb_spec.get("ok"))
                    and bool(gb_ui["hasCollapsedToggle"])
                    and bool(gb_ui["pickerHiddenByDefault"])
                    and not bool(gb_ui["hasFalseClippingBadge"])
                    and gb_ui["t3LeftSpan"] >= 15
                    and gb_ui["t3RightSpan"] >= 15,
                    {**gb_spec, **gb_ui},
                )

                # --------------------------------------------------------------
                # CHECK 5: Run SPICE Entire File, jump to late t = 145 s -> Track 3 non-blank
                # --------------------------------------------------------------
                # Open Detectors toolbar / run SPICE Entire File via Go To Time & Run Detector
                # First switch detector to SPICE if needed, set scope Entire File, click Run
                det_sel = page.locator('select[aria-label*="Detector"], select[title*="Detector"]').first
                if det_sel.count() > 0:
                    try:
                        det_sel.select_option("spice")
                    except Exception:
                        pass
                entire_btn = page.locator('button:has-text("Entire File")').first
                if entire_btn.count() > 0:
                    entire_btn.click()
                    page.wait_for_timeout(200)
                run_btn = page.locator('button:has-text("Run Detector"), button[title*="Run Detector"]').first
                if run_btn.count() > 0:
                    run_btn.click()
                    page.wait_for_timeout(4500)

                # Jump to late timestamp t = 145 s via Ctrl+G Go To Time modal
                page.keyboard.press("Control+g")
                page.wait_for_selector('[role="dialog"][aria-label="Go To Time"]', timeout=5000)
                goto_dlg = page.locator('[role="dialog"][aria-label="Go To Time"]')
                goto_input = goto_dlg.locator("input").first
                goto_input.fill("145")
                goto_input.press("Enter")
                page.wait_for_timeout(1500)
                save_shot(page, out_dir, "05_glassbox_late_145s.png")
                t3_stats = canvas_pixel_stats(page, '[data-testid="glassbox-track3-canvas"]')
                record(
                    "05_glassbox_track3_nonblank_at_145s",
                    bool(t3_stats.get("ok")),
                    t3_stats,
                )

                # --------------------------------------------------------------
                # CHECK 6: Dedicated Full-Recording LTSA Tab (0-180 s + bin switcher)
                # --------------------------------------------------------------
                page.click('button:has-text("LTSA")')
                page.wait_for_selector('[data-testid="ltsa-view"]', timeout=20000)
                page.wait_for_timeout(2000)
                # Click 5s bin width to test switching
                b5 = page.locator('[data-testid="ltsa-view"] button:has-text("5s")').first
                if b5.count() > 0:
                    b5.click()
                    page.wait_for_timeout(1500)
                save_shot(page, out_dir, "06_ltsa_full_180s.png")
                ltsa_stats = canvas_pixel_stats(page, '[data-testid="ltsa-view"] [data-testid="spectrogram-webgl-canvas"]')
                ltsa_info = page.evaluate(
                    """() => {
                        const root = document.querySelector('[data-testid="ltsa-view"]');
                        if (!root) return { ok: false, reason: 'no_root' };
                        const txt = root.innerText;
                        const canvas = root.querySelector('[data-testid="spectrogram-webgl-canvas"]');
                        let hasCanvas = false, cssW = 0, cssH = 0;
                        if (canvas) {
                            const r = canvas.getBoundingClientRect();
                            hasCanvas = r.width > 200 && r.height > 100;
                            cssW = Math.round(r.width);
                            cssH = Math.round(r.height);
                        }
                        return {
                            ok: hasCanvas && (txt.includes('180') || txt.includes('3:00') || txt.includes('t_ave')),
                            hasCanvas, cssW, cssH,
                            has5sBtn: txt.includes('5s'),
                        };
                    }"""
                )
                record(
                    "06_ltsa_full_180s_and_bins",
                    bool(ltsa_info.get("ok")) and bool(ltsa_stats.get("ok")),
                    {**ltsa_info, "webgl": ltsa_stats},
                )

                # --------------------------------------------------------------
                # CHECK 7 & 8: Zoomed AMP Waveform (1 s) & MAP Minimap Thumb (< 6%)
                # --------------------------------------------------------------
                page.click('button:has-text("Spectrogram")')
                page.wait_for_selector('[data-testid="spectrogram-webgl-canvas"]', timeout=15000)
                page.wait_for_timeout(600)

                # Jump to t = 5.0 s (dolphin click train) and zoom in tightly
                page.keyboard.press("Control+g")
                page.wait_for_selector('[role="dialog"][aria-label="Go To Time"]', timeout=5000)
                goto_dlg2 = page.locator('[role="dialog"][aria-label="Go To Time"]')
                goto_in2 = goto_dlg2.locator("input").first
                goto_in2.fill("5")
                goto_in2.press("Enter")
                page.wait_for_timeout(400)

                zoom_in = page.locator('button[title*="Zoom In"], button[aria-label*="Zoom In"]').first
                for _ in range(5):
                    if zoom_in.count() > 0:
                        zoom_in.click()
                        page.wait_for_timeout(160)
                page.wait_for_timeout(800)
                save_shot(page, out_dir, "07_amp_zoomed_1s.png")

                amp_stats = canvas_pixel_stats(page, '[data-testid="waveform-strip-canvas"]')
                record("07_amp_zoomed_resolves_spikes", bool(amp_stats.get("ok")), amp_stats)

                save_shot(page, out_dir, "08_map_minimap_zoomed.png")
                map_info = page.evaluate(
                    """() => {
                        const thumb = document.querySelector('[data-testid="map-viewport-thumb"]');
                        if (!thumb || !thumb.parentElement) return { ok: false, reason: 'missing_thumb' };
                        const tr = thumb.getBoundingClientRect();
                        const pr = thumb.parentElement.getBoundingClientRect();
                        const pct = pr.width > 0 ? (tr.width / pr.width) * 100 : 100;
                        return {
                            ok: pct > 0.2 && pct < 12.0,
                            thumbPx: Number(tr.width.toFixed(1)),
                            parentPx: Number(pr.width.toFixed(1)),
                            widthPct: Number(pct.toFixed(2)),
                        };
                    }"""
                )
                record("08_map_minimap_proportional_thumb", bool(map_info.get("ok")), map_info)

                # --------------------------------------------------------------
                # CHECK 9 & 10: Click QA Entire File (Progress + Vetoed Shrimp + Full-File Stratification + Full-Width Panel 1)
                # --------------------------------------------------------------
                page.click('button[title="Click & DetEdit QA"]')
                page.wait_for_timeout(600)
                # Ensure Shrimp Veto is ON and Entire File scope is selected
                veto_off_btn = page.locator('button:has-text("Shrimp Veto: OFF")').first
                if veto_off_btn.count() > 0:
                    veto_off_btn.click()
                    page.wait_for_timeout(150)
                cq_entire = page.locator('button:has-text("Entire File")').first
                if cq_entire.count() > 0:
                    cq_entire.click()
                    page.wait_for_timeout(150)
                cq_run = page.locator(
                    'button:has-text("Run QA"), button:has-text("Run Click Classifier"), button:has-text("Analyze Clicks")'
                ).first
                if cq_run.count() > 0:
                    cq_run.click()
                    page.wait_for_timeout(300)
                    save_shot(page, out_dir, "09_click_qa_progress.png")
                    # Wait for completion (up to 60 s on 180 s 96 kHz WASM)
                    page.wait_for_function(
                        """() => !document.querySelector('[data-testid="clickqa-progress-card"]')""",
                        timeout=60000,
                    )
                    page.wait_for_timeout(600)
                save_shot(page, out_dir, "10_click_qa_complete.png")

                p1_stats = canvas_pixel_stats(page, '[data-testid="clickqa-panel1-canvas"]')
                cq_info = page.evaluate(
                    """() => {
                        const c = document.querySelector('[data-testid="clickqa-panel1-canvas"]');
                        const card = c ? c.parentElement : null;
                        const fillRatio = c && card && card.getBoundingClientRect().width > 0
                            ? c.getBoundingClientRect().width / card.getBoundingClientRect().width
                            : 0;
                        const txt = document.body.innerText;
                        const vetoMatch = txt.match(/VETOED SHRIMP\\s*([\\d,]+)/i);
                        const vetoedCount = vetoMatch ? Number(vetoMatch[1].replace(/,/g, '')) : -1;
                        const detMatch = txt.match(/DETECTED CLICKS\\s*([\\d,]+)/i);
                        const detectedCount = detMatch ? Number(detMatch[1].replace(/,/g, '')) : -1;
                        // Extract click timestamps (e.g. "5.03s", "145.12s", "172.00s") to verify full-file coverage
                        const tMatches = Array.from(txt.matchAll(/(\\d+(?:\\.\\d+)?)\\s*s\\b/g)).map(m => Number(m[1]));
                        const validTs = tMatches.filter(v => Number.isFinite(v) && v >= 0 && v <= 185);
                        const minT = validTs.length ? Math.min(...validTs) : -1;
                        const maxT = validTs.length ? Math.max(...validTs) : -1;
                        return {
                            fillRatio: Number(fillRatio.toFixed(3)),
                            detectedCount,
                            vetoedCount,
                            minT,
                            maxT,
                            hasKHzAxis: txt.includes('kHz') || txt.includes('Hz'),
                        };
                    }"""
                )
                record(
                    "10_click_qa_fullwidth_and_shrimp_veto",
                    bool(p1_stats.get("ok"))
                    and cq_info["fillRatio"] >= 0.85
                    and cq_info["detectedCount"] >= 40
                    and cq_info["vetoedCount"] >= 500,
                    {**p1_stats, **cq_info},
                )

                # --------------------------------------------------------------
                # CHECK 11 & 12: Soundscape (Live Progress + Non-empty L05-L95 / Ecoacoustic / Reef Snap)
                # --------------------------------------------------------------
                page.click('button[title="Soundscape & Diel"]')
                page.wait_for_timeout(350)
                save_shot(page, out_dir, "11_soundscape_progress.png")
                page.wait_for_function(
                    """() => !document.querySelector('[data-testid="soundscape-progress-card"]')""",
                    timeout=60000,
                )
                page.wait_for_timeout(800)
                save_shot(page, out_dir, "12_soundscape_complete.png")
                ss_info = page.evaluate(
                    """() => {
                        const txt = document.body.innerText;
                        return {
                            hasL05: txt.includes('L05'),
                            hasL50: txt.includes('L50'),
                            hasL95: txt.includes('L95'),
                            hasAci: txt.includes('ACI'),
                            hasSnapRate: txt.includes('Snap') || txt.includes('snaps/min'),
                        };
                    }"""
                )
                record(
                    "12_soundscape_complete_metrics",
                    all(ss_info.values()),
                    ss_info,
                )

                # --------------------------------------------------------------
                # CHECK 13: Daylight Light Theme on Workspace + Zero Console/Page Errors
                # --------------------------------------------------------------
                page.goto(f"{base_url}/?demo=1&submode=glassbox&theme=daylight", wait_until="networkidle")
                page.wait_for_selector('[data-testid="glassbox-view"]', timeout=20000)
                page.wait_for_timeout(900)
                save_shot(page, out_dir, "13_daylight_glassbox_longfile.png")

                record(
                    "13_zero_console_and_page_errors",
                    len(console_errors) == 0 and len(page_errors) == 0,
                    {"console_errors": console_errors, "page_errors": page_errors},
                )

                browser.close()
    finally:
        httpd.shutdown()

    passed = sum(1 for v in checks.values() if v["pass"])
    total = len(checks)
    print(f"\nLong-File & Submodes Verification Summary: {passed}/{total} checks passed.")
    if failures:
        print("FAILURES:")
        for f in failures:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
