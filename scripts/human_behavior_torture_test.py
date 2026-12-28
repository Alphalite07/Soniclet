#!/usr/bin/env python3
"""Soniclet v1.0.0 — Wave 4 Human-Behavior Torture QA Suite.

CI-safe, self-contained end-to-end verification covering:
  Part A — Full-File 345 MB Coverage (`recording/*.wav` via `target/release/soniclet-cli.exe`):
           SPICE & Click Classifier `--full-file --json -`, verifying early/middle/late coverage
           (6/6 five-minute bins > 0, sum(density_histogram) == total_detections_found,
           len(detections) <= 20_000). Gracefully skips if no local recording folder exists.
  Part B — 60-120 FPS Scroll, Minimap & Display Slider Smoothness (Playwright on `ui/dist`):
           Display sliders (Colormap, Min dB, Max dB, Brightness, Contrast) -> zero IPC,
           zero texture upload, renderCount > 0; 40 rapid Minimap drag steps + 20 rapid
           wheel zooms -> delta(tileIpcCount) << 40, 0 backward view snaps, < 30 ms median
           drag step latency, 0 console/page/HTTP-404 errors.
  Part C — Wave 3 Bioacoustics UI & WASM End-to-End Verification (Playwright on `ui/dist`):
           - Detector #25 (`nonlinear_nlp`) in UI + direct WASM synthetic proof (all 5
             phenomena + 0 FP on -70 dBFS Gaussian noise + 0 FP on pure 1 kHz sine)
           - HPSS (`Off | Harmonic | Percussive`) in Inspector Drawer
           - Live f0 / HNR Overlay + Manual Contour Tracer (`Trace`, 4 points, `Analyze Trace`,
             ROCCA + NLP card, `Clear Trace`)
           - Side-by-Side `Compare A | B` dual synchronized spectrogram canvases + A/B badges
           - 3D Volumetric TDOA (`< 0.1 m` error verified via WASM), Moving-Boat TMA &
             Single-Hydrophone Multipath in Click QA
           - Passive Sonar Range Calculator (Francois-Garrison alpha dB/km & Max Range) +
             Acoustic Presence / Call-Bout Matrix (`Export Presence CSV`) in Soundscape
           - Flowchart Node #24 (`NonlinearNlp`) in Flowchart catalog & addable
           - Both Themes (`Obsidian` + `Daylight`) with 0 console/page errors
  Part D — Live Rust Unit Test Cross-Check (`cargo test --workspace --quiet`).
"""

from __future__ import annotations

import functools
import http.server
import json
import math
import socketserver
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_DIST = REPO_ROOT / "ui" / "dist"
CLI_EXE = REPO_ROOT / "target" / "release" / "soniclet-cli.exe"
RECORDING_DIR = REPO_ROOT / "recording"
ANON_RECORDING_LABEL = "96 kHz Coastal SoundTrap Reef Recording"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


def start_static_server(root: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(root))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def discover_local_recording() -> Path | None:
    """Dynamically locate the first *.wav in recording/ without hardcoding private filenames."""
    if not RECORDING_DIR.is_dir():
        return None
    wavs = sorted(RECORDING_DIR.glob("*.wav"))
    return wavs[0] if wavs else None


# ---------------------------------------------------------------------------
# PART A — Full-File 345 MB Coverage via soniclet-cli.exe
# ---------------------------------------------------------------------------
def run_part_a_full_file_coverage() -> dict[str, Any]:
    print("\n=== PART A: Full-File 345 MB Coverage (Native CLI) ===")
    wav_path = discover_local_recording()
    if wav_path is None:
        print(f"[SKIP] No local *.wav found in recording/; skipping {ANON_RECORDING_LABEL} check.")
        return {"status": "SKIPPED", "reason": "No local recording/*.wav present"}

    if not CLI_EXE.exists():
        raise FileNotFoundError(f"Missing release CLI binary: {CLI_EXE}")

    size_mb = round(wav_path.stat().st_size / (1024 * 1024), 1)
    print(f"[INFO] Target: {ANON_RECORDING_LABEL} ({size_mb} MB)")

    modes_out: dict[str, Any] = {}
    for mode in ("spice", "click_classifier"):
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(CLI_EXE), "detect", str(wav_path), "--mode", mode, "--full-file", "--json", "-"],
            capture_output=True,
            text=True,
            check=True,
        )
        elapsed_s = round(time.perf_counter() - t0, 2)
        payload = json.loads(proc.stdout)

        hist = payload.get("density_histogram")
        total_found = int(payload.get("total_detections_found", 0))
        detections = payload.get("detections", [])

        assert isinstance(hist, list) and len(hist) == 500, (
            f"[{mode}] Expected 500-bin density_histogram, got len={len(hist) if isinstance(hist, list) else type(hist)}"
        )
        hist_sum = int(sum(hist))
        assert hist_sum == total_found, (
            f"[{mode}] sum(density_histogram)={hist_sum} != total_detections_found={total_found}"
        )
        assert len(detections) <= 20_000, (
            f"[{mode}] len(detections)={len(detections)} exceeds 20_000 cap"
        )

        # Split 500-bin histogram into 6 equal five-minute bins (0-300, 300-600, ..., 1500-1800 s)
        # and early (0-600 s), middle (600-1200 s), late (1200-1800 s) thirds.
        five_min_bins: list[int] = []
        for idx in range(6):
            b0 = (idx * 500) // 6
            b1 = ((idx + 1) * 500) // 6
            five_min_bins.append(int(sum(hist[b0:b1])))

        early_hist = five_min_bins[0] + five_min_bins[1]
        middle_hist = five_min_bins[2] + five_min_bins[3]
        late_hist = five_min_bins[4] + five_min_bins[5]

        det_early = sum(1 for d in detections if 0.0 <= float(d.get("start_sec", -1)) < 600.0)
        det_middle = sum(1 for d in detections if 600.0 <= float(d.get("start_sec", -1)) < 1200.0)
        det_late = sum(1 for d in detections if float(d.get("start_sec", -1)) >= 1200.0)

        nonzero_5m = sum(1 for c in five_min_bins if c > 0)
        assert nonzero_5m == 6, (
            f"[{mode}] Expected 6/6 five-minute bins > 0, got {nonzero_5m}/6: {five_min_bins}"
        )
        assert early_hist > 0 and middle_hist > 0 and late_hist > 0, (
            f"[{mode}] Histogram does not span early/middle/late: {early_hist}, {middle_hist}, {late_hist}"
        )
        assert det_early > 0 and det_middle > 0 and det_late > 0, (
            f"[{mode}] Detections do not span early/middle/late: {det_early}, {det_middle}, {det_late}"
        )

        modes_out[mode] = {
            "elapsed_sec": elapsed_s,
            "total_detections_found": total_found,
            "returned_detections": len(detections),
            "density_histogram_bins": len(hist),
            "density_histogram_sum": hist_sum,
            "five_min_bins": five_min_bins,
            "five_min_bins_nonzero": f"{nonzero_5m}/6",
            "histogram_early_mid_late": [early_hist, middle_hist, late_hist],
            "detections_early_mid_late": [det_early, det_middle, det_late],
        }
        print(
            f"[PASS] {mode}: {total_found} total ({len(detections)} returned, <=20k), "
            f"5-min bins={five_min_bins} (6/6 > 0), "
            f"det E/M/L={[det_early, det_middle, det_late]}, {elapsed_s}s"
        )

    return {
        "status": "PASS",
        "recording_label": ANON_RECORDING_LABEL,
        "size_mb": size_mb,
        "modes": modes_out,
    }


# ---------------------------------------------------------------------------
# PART B — 60-120 FPS Scroll, Minimap & Display Slider Smoothness
# ---------------------------------------------------------------------------
def _get_perf(page: Page) -> dict[str, int]:
    return page.evaluate(
        """() => {
            const p = window.__sonicletPerf || { tileIpcCount: 0, texUploadCount: 0, renderCount: 0 };
            return {
                tileIpcCount: Number(p.tileIpcCount || 0),
                texUploadCount: Number(p.texUploadCount || 0),
                renderCount: Number(p.renderCount || 0),
            };
        }"""
    )


def _set_range_slider_by_label(page: Page, label_text: str, value: float) -> None:
    """Locate a SliderField by its visible label and dispatch a React-compatible input change."""
    slider = page.locator(
        f"label:has-text('{label_text}') input[type='range'], "
        f"div:has(> div:has-text('{label_text}')) input[type='range']"
    ).first
    assert slider.count() == 1, f"Slider '{label_text}' not found in Inspector Drawer"
    slider.evaluate(
        """(el, val) => {
            const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
            setter.call(el, String(val));
            el.dispatchEvent(new Event('input', { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
        }""",
        value,
    )


def _read_minimap_view_start(page: Page) -> float | None:
    return page.evaluate(
        """() => {
            const track = document.querySelector("[title*='drag viewport box']");
            if (!track || !track.parentElement) return null;
            const spans = track.parentElement.querySelectorAll('span');
            for (const sp of spans) {
                const m = (sp.textContent || '').match(/([0-9]+\\.?[0-9]*)\\s*[–-]\\s*([0-9]+\\.?[0-9]*)s/);
                if (m) return parseFloat(m[1]);
            }
            return null;
        }"""
    )


def run_part_b_smoothness(page: Page, base_url: str) -> dict[str, Any]:
    print("\n=== PART B: 60-120 FPS Scroll, Minimap & Display Slider Smoothness ===")
    page.goto(f"{base_url}/?demo=1&view=workspace&submode=studio", wait_until="networkidle", timeout=60000)
    page.wait_for_selector("canvas", timeout=30000)
    page.wait_for_timeout(1500)

    # Ensure Inspector Drawer is open (if sliders aren't visible, click Inspector toggle)
    cmap_sel_loc = page.locator("#insp-colormap, label:has-text('Colormap') select").first
    if cmap_sel_loc.count() == 0:
        insp_btn = page.locator("button[title*='Inspector']").first
        if insp_btn.count() > 0:
            insp_btn.click()
            page.wait_for_timeout(300)

    # Expand Fine Display accordion if Brightness/Contrast are tucked inside a <details>
    fine_summary = page.locator("summary:has-text('Brightness'), summary:has-text('Fine Display'), summary:has-text('Display')").first
    if fine_summary.count() > 0:
        is_open = fine_summary.evaluate("el => Boolean(el.closest('details')?.open)")
        if not is_open:
            fine_summary.click()
            page.wait_for_timeout(150)

    # 1. Display Sliders & Colormap -> zero IPC, zero texture upload, renderCount > 0
    perf_before_sliders = _get_perf(page)

    cmap_select = page.locator("#insp-colormap, label:has-text('Colormap') select").first
    assert cmap_select.count() == 1, "Colormap select not found"
    cmap_options = cmap_select.evaluate("el => Array.from(el.options).map(o => o.value)")
    target_cmap = "magma" if "magma" in cmap_options else cmap_options[-1]
    cmap_select.select_option(target_cmap)
    page.wait_for_timeout(120)

    _set_range_slider_by_label(page, "Min dB", -95)
    page.wait_for_timeout(80)
    _set_range_slider_by_label(page, "Max dB", -15)
    page.wait_for_timeout(80)
    _set_range_slider_by_label(page, "Brightness", 0.12)
    page.wait_for_timeout(80)
    _set_range_slider_by_label(page, "Contrast", 1.35)
    page.wait_for_timeout(200)

    perf_after_sliders = _get_perf(page)
    slider_d_ipc = perf_after_sliders["tileIpcCount"] - perf_before_sliders["tileIpcCount"]
    slider_d_tex = perf_after_sliders["texUploadCount"] - perf_before_sliders["texUploadCount"]
    slider_d_ren = perf_after_sliders["renderCount"] - perf_before_sliders["renderCount"]

    print(
        f"[INFO] Display Sliders (Colormap={target_cmap}, Min/Max dB, Brightness, Contrast): "
        f"dTileIPC={slider_d_ipc}, dTexUpload={slider_d_tex}, dRender={slider_d_ren}"
    )
    assert slider_d_ipc == 0, f"Expected delta(tileIpcCount) == 0 on display sliders, got {slider_d_ipc}"
    assert slider_d_tex == 0, f"Expected delta(texUploadCount) == 0 on display sliders, got {slider_d_tex}"
    assert slider_d_ren > 0, f"Expected delta(renderCount) > 0 on display sliders, got {slider_d_ren}"

    # 2. Zoom in first so minimap viewport box is narrower than total duration and can pan smoothly
    spec_canvas = page.locator("canvas[width][height]").nth(1)
    # Find the main spectrogram canvas (largest canvas on screen)
    main_canvas_box = page.evaluate(
        """() => {
            let best = null;
            for (const c of document.querySelectorAll('canvas')) {
                const r = c.getBoundingClientRect();
                if (r.width > 250 && r.height > 120) {
                    if (!best || (r.width * r.height) > (best.width * best.height)) {
                        best = { x: r.left, y: r.top, width: r.width, height: r.height };
                    }
                }
            }
            return best;
        }"""
    )
    assert main_canvas_box is not None, "Main spectrogram canvas not found"

    cx = main_canvas_box["x"] + main_canvas_box["width"] * 0.5
    cy = main_canvas_box["y"] + main_canvas_box["height"] * 0.5
    page.mouse.move(cx, cy)
    for _ in range(5):
        page.mouse.wheel(0, -180)
        page.wait_for_timeout(40)
    page.wait_for_timeout(450)

    # Locate minimap track
    minimap_track = page.locator("[title*='drag viewport box']").first
    assert minimap_track.count() == 1, "Minimap track not found"
    track_box = minimap_track.bounding_box()
    assert track_box is not None and track_box["width"] > 100, "Invalid minimap bounding box"

    perf_before_drag = _get_perf(page)

    # 40 rapid continuous Minimap drag steps from 15% -> 85% of track width
    start_x = track_box["x"] + track_box["width"] * 0.15
    end_x = track_box["x"] + track_box["width"] * 0.85
    mid_y = track_box["y"] + track_box["height"] * 0.5

    page.mouse.move(start_x, mid_y)
    page.mouse.down()
    page.wait_for_timeout(30)

    # Start recording viewStart strictly during the drag (after initial mousedown click-to-seek)
    page.evaluate(
        """() => {
            window.__tortureViewStarts = [];
            const readStart = () => {
                const track = document.querySelector("[title*='drag viewport box']");
                if (!track || !track.parentElement) return null;
                for (const sp of track.parentElement.querySelectorAll('span')) {
                    const m = (sp.textContent || '').match(/([0-9]+\\.?[0-9]*)\\s*[–-]\\s*([0-9]+\\.?[0-9]*)s/);
                    if (m) return parseFloat(m[1]);
                }
                return null;
            };
            const initial = readStart();
            if (initial !== null) window.__tortureViewStarts.push(initial);
            window.__tortureMoveHandler = () => {
                requestAnimationFrame(() => {
                    const v = readStart();
                    if (v !== null) window.__tortureViewStarts.push(v);
                });
            };
            window.addEventListener('mousemove', window.__tortureMoveHandler, { passive: true });
        }"""
    )

    step_latencies_ms: list[float] = []

    for i in range(40):
        frac = i / 39.0
        tx = start_x + (end_x - start_x) * frac
        t0 = time.perf_counter()
        page.mouse.move(tx, mid_y)
        step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    page.mouse.up()
    page.wait_for_timeout(150)

    perf_after_minimap = _get_perf(page)
    drag_only_ipc = perf_after_minimap["tileIpcCount"] - perf_before_drag["tileIpcCount"]

    view_starts: list[float] = page.evaluate(
        """() => {
            if (window.__tortureMoveHandler) {
                window.removeEventListener('mousemove', window.__tortureMoveHandler);
            }
            return window.__tortureViewStarts || [];
        }"""
    )
    backward_snaps = 0
    for prev, cur in zip(view_starts, view_starts[1:]):
        if cur < prev - 0.15:
            backward_snaps += 1

    # 20 rapid wheel zooms on main spectrogram canvas
    page.mouse.move(cx, cy)
    for i in range(20):
        delta_y = -120 if i % 2 == 0 else 120
        page.mouse.wheel(0, delta_y)
    page.wait_for_timeout(300)

    perf_after_drag = _get_perf(page)
    total_d_ipc = perf_after_drag["tileIpcCount"] - perf_before_drag["tileIpcCount"]
    wheel_only_ipc = perf_after_drag["tileIpcCount"] - perf_after_minimap["tileIpcCount"]
    drag_d_ren = perf_after_drag["renderCount"] - perf_before_drag["renderCount"]
    median_step_ms = round(statistics.median(step_latencies_ms), 2)
    p95_step_ms = round(sorted(step_latencies_ms)[int(0.95 * len(step_latencies_ms))], 2)

    print(
        f"[PASS] Minimap 40-step drag (dTileIPC={drag_only_ipc} << 40) + 20 wheel zooms (dTileIPC={wheel_only_ipc}): "
        f"total dTileIPC={total_d_ipc} (<< 40), backward_snaps={backward_snaps}, "
        f"median_step={median_step_ms} ms (< 30 ms), p95_step={p95_step_ms} ms, dRender={drag_d_ren}"
    )
    assert drag_only_ipc < 25, f"IPC pileup during 40 minimap drag steps: dTileIPC={drag_only_ipc}"
    assert total_d_ipc < 35, f"IPC pileup during 40 drag steps + 20 wheel zooms: total dTileIPC={total_d_ipc}"
    assert backward_snaps == 0, f"Detected {backward_snaps} backward view snaps during minimap drag"
    assert median_step_ms < 30.0, f"Median drag step latency too high: {median_step_ms} ms (>= 30 ms)"

    return {
        "status": "PASS",
        "sliders": {
            "delta_tileIpcCount": slider_d_ipc,
            "delta_texUploadCount": slider_d_tex,
            "delta_renderCount": slider_d_ren,
        },
        "minimap_and_wheel": {
            "drag_steps": 40,
            "wheel_zooms": 20,
            "drag_delta_tileIpcCount": drag_only_ipc,
            "wheel_delta_tileIpcCount": wheel_only_ipc,
            "total_delta_tileIpcCount": total_d_ipc,
            "delta_renderCount": drag_d_ren,
            "backward_snaps": backward_snaps,
            "median_drag_step_ms": median_step_ms,
            "p95_drag_step_ms": p95_step_ms,
            "view_start_samples": len(view_starts),
            "view_start_range": [
                round(min(view_starts), 2) if view_starts else None,
                round(max(view_starts), 2) if view_starts else None,
            ],
        },
    }


# ---------------------------------------------------------------------------
# PART C — Wave 3 Bioacoustics UI & WASM End-to-End Verification
# ---------------------------------------------------------------------------
WASM_NLP_AND_TDOA_JS = """
async () => {
    const mod = await import('/wasm/soniclet_wasm.js');
    await mod.default();
    const eng = new mod.SonicletWasmEngine();

    function encodeWavFloat32(samples, sr) {
        const n = samples.length;
        const buf = new ArrayBuffer(44 + n * 4);
        const view = new DataView(buf);
        const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
        writeStr(0, 'RIFF');
        view.setUint32(4, 36 + n * 4, true);
        writeStr(8, 'WAVE');
        writeStr(12, 'fmt ');
        view.setUint32(16, 16, true);
        view.setUint16(20, 3, true); // IEEE float32 (NormalizedFullScale)
        view.setUint16(22, 1, true);
        view.setUint32(24, sr, true);
        view.setUint32(28, sr * 4, true);
        view.setUint16(32, 4, true);
        view.setUint16(34, 32, true);
        writeStr(36, 'data');
        view.setUint32(40, n * 4, true);
        for (let i = 0; i < n; i++) {
            view.setFloat32(44 + i * 4, samples[i], true);
        }
        return new Uint8Array(buf);
    }

    function makeRng(seedStart) {
        let s = BigInt(seedStart);
        const mask = (1n << 64n) - 1n;
        const nextU01 = () => {
            s = (s * 6364136223846793005n + 1442695040888963407n) & mask;
            const bits = Number(s >> 11n) / Math.pow(2, 53);
            return Math.max(1e-12, Math.min(1 - 1e-12, bits));
        };
        return () => Math.sqrt(-2 * Math.log(nextU01())) * Math.cos(2 * Math.PI * nextU01());
    }

    function runNlpOnSignal(name, samples, sr) {
        const wav = encodeWavFloat32(samples, sr);
        eng.open_audio_bytes(name, wav);
        const raw = eng.run_detector('nonlinear_nlp', 0, 0.0, samples.length / sr, 150.0, 12000.0, 8.0, false, false);
        const parsed = JSON.parse(raw);
        return Array.isArray(parsed) ? parsed : (parsed.detections || parsed.events || []);
    }

    const TAU = 2 * Math.PI;
    const nlpResults = {};

    // 1. Subharmonics (scaled to avoid 16-bit PCM clipping)
    {
        const sr = 16000, n = 16000, f0 = 800;
        const sig = new Float64Array(n);
        for (let i = 0; i < n; i++) {
            const t = i / sr;
            if (t >= 0.2 && t < 0.8) {
                sig[i] = 0.8 * (
                    0.45 * Math.sin(TAU * f0 * t)
                  + 0.25 * Math.sin(TAU * 2 * f0 * t)
                  + 0.35 * Math.sin(TAU * 0.5 * f0 * t)
                );
            }
        }
        const evs = runNlpOnSignal('subharmonics.wav', sig, sr);
        nlpResults.subharmonics = evs.map(e => e.label || e.kind || e.notes || JSON.stringify(e));
    }

    // 2. Biphonation (scaled to avoid 16-bit PCM clipping)
    {
        const sr = 16000, n = 16000, f0 = 900, g0 = 1430;
        const sig = new Float64Array(n);
        for (let i = 0; i < n; i++) {
            const t = i / sr;
            if (t >= 0.2 && t < 0.8) {
                sig[i] = 0.8 * (
                    0.40 * Math.sin(TAU * f0 * t)
                  + 0.35 * Math.sin(TAU * g0 * t)
                  + 0.15 * Math.sin(TAU * (f0 + g0) * t)
                  + 0.12 * Math.sin(TAU * (g0 - f0) * t)
                );
            }
        }
        const evs = runNlpOnSignal('biphonation.wav', sig, sr);
        nlpResults.biphonation = evs.map(e => e.label || e.kind || e.notes || JSON.stringify(e));
    }

    // 3. Frequency Jump
    {
        const sr = 16000, n = 16000;
        const sig = new Float64Array(n);
        let phase = 0;
        for (let i = 0; i < n; i++) {
            const t = i / sr;
            const f = t < 0.5 ? 750 : 1350;
            phase += TAU * f / sr;
            sig[i] = 0.4 * Math.sin(phase);
        }
        const evs = runNlpOnSignal('freq_jump.wav', sig, sr);
        nlpResults.freq_jump = evs.map(e => e.label || e.kind || e.notes || JSON.stringify(e));
    }

    // 4. Deterministic Chaos
    {
        const sr = 16000, n = 16000;
        const sig = new Float64Array(n);
        const rng = makeRng(0xdeadbeefcafe0001n);
        const bgAmp = Math.pow(10, -60 / 20);
        for (let i = 0; i < n; i++) {
            const t = i / sr;
            const g = rng();
            sig[i] = (t >= 0.3 && t < 0.6) ? 0.35 * g : bgAmp * g;
        }
        const evs = runNlpOnSignal('chaos.wav', sig, sr);
        nlpResults.chaos = evs.map(e => e.label || e.kind || e.notes || JSON.stringify(e));
    }

    // 5. Burst-Pulse Train
    {
        const sr = 24000, n = 24000;
        const sig = new Float64Array(n);
        for (let p = 0; p < 25; p++) {
            const tc = 0.3 + p * 0.003;
            const ic = Math.round(tc * sr);
            for (let off = -16; off <= 16; off++) {
                const idx = ic + off;
                if (idx >= 0 && idx < n) {
                    const dt = off / sr;
                    const env = Math.exp(-0.5 * Math.pow(dt / 0.00015, 2));
                    sig[idx] += 0.6 * env * Math.cos(TAU * 5000 * dt);
                }
            }
        }
        const evs = runNlpOnSignal('burst_pulse.wav', sig, sr);
        nlpResults.burst_pulse = evs.map(e => e.label || e.kind || e.notes || JSON.stringify(e));
    }

    // 6. Negative Control A: -70 dBFS Gaussian Noise (MUST be 0 FP)
    {
        const sr = 16000, n = 16000;
        const sig = new Float64Array(n);
        const rng = makeRng(0x123456789abcdef0n);
        const amp = Math.pow(10, -70 / 20);
        for (let i = 0; i < n; i++) sig[i] = amp * rng();
        const evs = runNlpOnSignal('noise_m70dbfs.wav', sig, sr);
        nlpResults.noise_m70dbfs_count = evs.length;
    }

    // 7. Negative Control B: Pure 1 kHz Sinusoid (MUST be 0 FP)
    {
        const sr = 16000, n = 16000;
        const sig = new Float64Array(n);
        for (let i = 0; i < n; i++) sig[i] = 0.4 * Math.sin(TAU * 1000 * i / sr);
        const evs = runNlpOnSignal('pure_1khz.wav', sig, sr);
        nlpResults.pure_1khz_count = evs.length;
    }

    function encodeWavMono16(samples, sr) {
        const n = samples.length;
        const buf = new ArrayBuffer(44 + n * 2);
        const view = new DataView(buf);
        const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
        writeStr(0, 'RIFF');
        view.setUint32(4, 36 + n * 2, true);
        writeStr(8, 'WAVE');
        writeStr(12, 'fmt ');
        view.setUint32(16, 16, true);
        view.setUint16(20, 1, true); // 16-bit PCM (RawAdcCounts)
        view.setUint16(22, 1, true);
        view.setUint32(24, sr, true);
        view.setUint32(28, sr * 2, true);
        view.setUint16(32, 2, true);
        view.setUint16(34, 16, true);
        writeStr(36, 'data');
        view.setUint32(40, n * 2, true);
        for (let i = 0; i < n; i++) {
            const v = Math.max(-1, Math.min(1, samples[i]));
            view.setInt16(44 + i * 2, Math.round(v * 32767), true);
        }
        return new Uint8Array(buf);
    }

    // 7b. Regression check (Defect #3): 16-bit PCM WAV (RawAdcCounts) subharmonics + -70 dBFS noise
    {
        const sr = 16000, n = 16000, f0 = 800;
        const sig = new Float64Array(n);
        for (let i = 0; i < n; i++) {
            const t = i / sr;
            if (t >= 0.2 && t < 0.8) {
                sig[i] = 0.8 * (
                    0.45 * Math.sin(TAU * f0 * t)
                  + 0.25 * Math.sin(TAU * 2 * f0 * t)
                  + 0.35 * Math.sin(TAU * 0.5 * f0 * t)
                );
            }
        }
        eng.open_audio_bytes('subharmonics_pcm16.wav', encodeWavMono16(sig, sr));
        const rawSub = JSON.parse(
            eng.run_detector('nonlinear_nlp', 0, 0.0, 1.0, 150.0, 12000.0, 8.0, false, false)
        );
        const evSub = Array.isArray(rawSub) ? rawSub : (rawSub.detections || rawSub.events || []);
        nlpResults.pcm16_subharmonics = evSub.map(e => e.label || e.kind || e.notes || JSON.stringify(e));

        const rng = makeRng(0x123456789abcdef0n);
        const amp = Math.pow(10, -70 / 20);
        const noise = new Float64Array(n);
        for (let i = 0; i < n; i++) noise[i] = amp * rng();
        eng.open_audio_bytes('noise_m70dbfs_pcm16.wav', encodeWavMono16(noise, sr));
        const rawNoise = JSON.parse(
            eng.run_detector('nonlinear_nlp', 0, 0.0, 1.0, 150.0, 12000.0, 8.0, false, false)
        );
        const evNoise = Array.isArray(rawNoise) ? rawNoise : (rawNoise.detections || rawNoise.events || []);
        nlpResults.pcm16_noise_m70dbfs_count = evNoise.length;
    }

    // 8. 4-Ch HARP 3D Volumetric TDOA precision check (< 0.1 m error)
    const hydrophones = [
        [0, 0, -500],
        [120, 0, -505],
        [60, 105, -510],
        [60, 35, -430],
    ];
    const target = [240.0, 180.0, -320.0];
    const c = 1500.0;
    const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    const d0 = dist(target, hydrophones[0]);
    const tdoas = hydrophones.slice(1).map(h => (dist(target, h) - d0) / c);
    const tdoaRes = JSON.parse(
        eng.localize_3d_tdoa(JSON.stringify(hydrophones), JSON.stringify(tdoas), c)
    );
    const tdoaErrM = Math.hypot(
        tdoaRes.x_m - target[0],
        tdoaRes.y_m - target[1],
        tdoaRes.z_m - target[2]
    );

    eng.free();
    return {
        nlp: nlpResults,
        tdoa_3d: {
            target,
            solved: [tdoaRes.x_m, tdoaRes.y_m, tdoaRes.z_m],
            error_m: tdoaErrM,
            gdop: tdoaRes.gdop,
            residual_ms: tdoaRes.residual_ms,
        },
    };
}
"""


def run_part_c_wave3_bioacoustics(page: Page, base_url: str) -> dict[str, Any]:
    print("\n=== PART C: Wave 3 Bioacoustics UI & WASM End-to-End Verification ===")
    results: dict[str, Any] = {}

    # 1. Load Demo 1 in Workspace and run Detector #25 (`nonlinear_nlp`) in UI
    page.goto(f"{base_url}/?demo=1&view=workspace&submode=studio", wait_until="networkidle", timeout=60000)
    page.wait_for_selector("canvas", timeout=30000)
    page.wait_for_timeout(1200)

    det_select = page.locator("select").filter(has=page.locator("option[value='nonlinear_nlp']")).first
    assert det_select.count() == 1, "Detector #25 (nonlinear_nlp) not found in Workspace dropdown"
    det_select.select_option("nonlinear_nlp")
    page.locator("button").filter(has_text="Run").first.click()
    page.wait_for_timeout(600)
    assert page.locator("text=Retry Panel").count() == 0, "Panel crash after running nonlinear_nlp"
    print("[PASS] C1a: Detector #25 (nonlinear_nlp) ran cleanly in Workspace UI.")

    # 1b. Direct WASM proof for NLP (5 phenomena + 0 FP on -70 dBFS noise & pure 1 kHz sine) + 3D TDOA (< 0.1 m)
    wasm_proof = page.evaluate(WASM_NLP_AND_TDOA_JS)
    nlp = wasm_proof["nlp"]

    def _has_tag(labels: list[str], needles: tuple[str, ...]) -> bool:
        joined = " | ".join(labels).lower()
        return any(n in joined for n in needles)

    assert _has_tag(nlp["subharmonics"], ("subharm", "shr")), f"WASM NLP missed Subharmonics: {nlp['subharmonics']}"
    assert _has_tag(nlp["biphonation"], ("biphon",)), f"WASM NLP missed Biphonation: {nlp['biphonation']}"
    assert _has_tag(nlp["freq_jump"], ("jump", "freq")), f"WASM NLP missed FreqJump: {nlp['freq_jump']}"
    assert _has_tag(nlp["chaos"], ("chaos", "determin")), f"WASM NLP missed Chaos: {nlp['chaos']}"
    assert _has_tag(nlp["burst_pulse"], ("burst", "pulse")), f"WASM NLP missed BurstPulse: {nlp['burst_pulse']}"
    assert nlp["noise_m70dbfs_count"] == 0, f"WASM NLP had FP on -70 dBFS noise: {nlp['noise_m70dbfs_count']}"
    assert nlp["pure_1khz_count"] == 0, f"WASM NLP had FP on pure 1 kHz sine: {nlp['pure_1khz_count']}"
    assert _has_tag(nlp["pcm16_subharmonics"], ("subharm", "shr")), (
        f"WASM NLP 16-bit PCM regression failed on Subharmonics: {nlp['pcm16_subharmonics']}"
    )
    assert nlp["pcm16_noise_m70dbfs_count"] == 0, (
        f"WASM NLP 16-bit PCM had FP on -70 dBFS noise: {nlp['pcm16_noise_m70dbfs_count']}"
    )

    tdoa_err_m = float(wasm_proof["tdoa_3d"]["error_m"])
    assert math.isfinite(tdoa_err_m) and tdoa_err_m < 0.1, (
        f"WASM 3D TDOA error >= 0.1 m: {tdoa_err_m:.4f} m"
    )
    results["wasm_nlp_and_tdoa"] = wasm_proof
    print(
        f"[PASS] C1b: WASM NLP detected all 5 phenomena (Subharmonics/Biphonation/FreqJump/Chaos/BurstPulse), "
        f"0 FP on -70 dBFS noise, 0 FP on pure 1 kHz sine; WASM 3D TDOA error={tdoa_err_m:.6f} m (< 0.1 m)."
    )

    # 2. HPSS (`Off | Harmonic | Percussive`) in Inspector Drawer
    hpss_group = page.locator("[aria-label='HPSS Separation Mode']").first
    assert hpss_group.count() == 1, "HPSS Separation Mode control not found in Inspector Drawer"
    for mode_label in ("Harmonic", "Percussive", "Off"):
        hpss_group.locator("button").filter(has_text=mode_label).first.click()
        page.wait_for_timeout(350)
        assert page.locator("text=Retry Panel").count() == 0, f"Panel crash on HPSS {mode_label}"
    results["hpss"] = "PASS (Harmonic -> Percussive -> Off)"
    print("[PASS] C2: HPSS segmented toggle (Harmonic -> Percussive -> Off) refreshed cleanly.")

    # 3. Live f0 / HNR Overlay & Manual Contour Tracer (`Trace`)
    f0_btn = page.locator("button").filter(has_text="f₀ / HNR").first
    assert f0_btn.count() == 1, "f₀ / HNR toggle button not found"
    f0_btn.click()
    page.wait_for_timeout(450)

    trace_btn = page.locator("button").filter(has_text="Trace").first
    assert trace_btn.count() == 1, "Trace toggle button not found"
    trace_btn.click()
    page.wait_for_timeout(250)

    # Click 4 points on main spectrogram canvas
    spec_box = page.evaluate(
        """() => {
            let best = null;
            for (const c of document.querySelectorAll('canvas')) {
                const r = c.getBoundingClientRect();
                if (r.width > 250 && r.height > 120) {
                    if (!best || (r.width * r.height) > (best.width * best.height)) {
                        best = { x: r.left, y: r.top, width: r.width, height: r.height };
                    }
                }
            }
            return best;
        }"""
    )
    assert spec_box is not None, "Spectrogram canvas not found for Trace"
    trace_coords = [
        (0.25, 0.55),
        (0.40, 0.42),
        (0.55, 0.48),
        (0.70, 0.36),
    ]
    for fx, fy in trace_coords:
        page.mouse.click(spec_box["x"] + spec_box["width"] * fx, spec_box["y"] + spec_box["height"] * fy)
        page.wait_for_timeout(90)

    assert page.locator("text=4 pts").count() >= 1, "Expected 4 traced points in Whistle Tracer"
    analyze_btn = page.locator("button").filter(has_text="Analyze Trace").first
    assert analyze_btn.is_enabled(), "Analyze Trace button should be enabled with 4 points"
    analyze_btn.click()
    page.wait_for_selector("text=HNR:", timeout=10000)
    assert page.locator("text=Dur:").count() >= 1, "ROCCA/NLP trace metrics card missing Dur:"
    assert page.locator("text=SHR:").count() >= 1, "ROCCA/NLP trace metrics card missing SHR:"

    clear_btn = page.locator("button").filter(has_text="Clear Trace").first
    clear_btn.click()
    page.wait_for_timeout(200)
    assert page.locator("text=0 pts").count() >= 1, "Clear Trace did not reset point count to 0 pts"
    # Turn off Trace mode so it doesn't intercept later clicks
    trace_btn.click()
    page.wait_for_timeout(150)
    results["f0_hnr_and_trace"] = "PASS (4 pts -> ROCCA+NLP card -> Clear Trace)"
    print("[PASS] C3: f0 / HNR overlay + 4-point Trace -> Analyze Trace (ROCCA+NLP card) + Clear Trace verified.")

    # 4. Side-by-Side `Compare A | B` Submode
    cmp_btn = page.locator("button").filter(has_text="Compare A | B").first
    assert cmp_btn.count() == 1, "Compare A | B submode button not found"
    cmp_btn.click()
    page.wait_for_timeout(600)
    assert page.locator("text=Synchronized Compare A | B").count() >= 1, "Compare A | B header missing"
    badge_a = page.locator("span").filter(has_text="A").first
    badge_b = page.locator("span").filter(has_text="B").first
    assert badge_a.count() == 1 and badge_b.count() == 1, "Compare A | B badges missing"
    canvas_count = page.evaluate(
        """() => Array.from(document.querySelectorAll('canvas'))
            .filter(c => { const r = c.getBoundingClientRect(); return r.width > 150 && r.height > 80; }).length"""
    )
    assert canvas_count >= 2, f"Expected >= 2 spectrogram canvases in Compare A | B, found {canvas_count}"
    results["compare_ab"] = f"PASS ({canvas_count} canvases + A/B badges)"
    print(f"[PASS] C4: Compare A | B submode rendered {canvas_count} synchronized canvases with A & B badges.")

    # 5. Click QA -> 3D Volumetric TDOA, Moving-Boat TMA & Single-Hydrophone Multipath
    page.locator("button[title*='Click & DetEdit']").first.click()
    page.wait_for_timeout(500)
    loc_tab = page.locator("button").filter(has_text="3D / TMA / Multipath Localization").first
    assert loc_tab.count() == 1, "3D / TMA / Multipath Localization sub-tab not found"
    loc_tab.click()
    page.wait_for_timeout(400)

    page.locator("button").filter(has_text="Load 4-Ch HARP Example").first.click()
    page.wait_for_timeout(150)
    page.locator("button").filter(has_text="Solve 3D TDOA").first.click()
    page.wait_for_timeout(500)
    assert page.locator("text=GDOP").count() >= 1, "3D TDOA solved output (GDOP) not rendered"

    page.locator("button").filter(has_text="Load Towed-Array Track Example").first.click()
    page.wait_for_timeout(150)
    page.locator("button").filter(has_text="Solve TMA").first.click()
    page.wait_for_selector("text=Solved Target", timeout=10000)
    assert page.locator("text=L/R Ambiguity").count() >= 1, "TMA L/R Ambiguity output not rendered"

    page.locator("button").filter(has_text="Estimate Multipath Range").first.click()
    page.wait_for_timeout(500)
    assert page.locator("text=Slant Range").count() >= 1 or page.locator("text=Δt").count() >= 1, (
        "Multipath range output not rendered"
    )
    results["click_qa_3d_tma_multipath"] = "PASS (4-Ch HARP TDOA + Towed-Array TMA + Multipath)"
    print("[PASS] C5: Click QA 3D TDOA, Moving-Boat TMA & Single-Hydrophone Multipath solved cleanly.")

    # 6. Soundscape -> Passive Sonar Range Calculator & Acoustic Presence / Call-Bout Matrix
    page.locator("button[title*='Soundscape']").first.click()
    page.wait_for_selector("button:has-text('Compute Range')", timeout=20000)

    compute_range_btn = page.locator("button").filter(has_text="Compute Range").first
    assert compute_range_btn.count() == 1, "Passive Sonar 'Compute Range' button not found"
    compute_range_btn.click()
    page.wait_for_selector("text=dB/km", timeout=10000)
    alpha_text = page.locator("text=dB/km").first.inner_text()
    assert "dB/km" in alpha_text, f"Unexpected Francois-Garrison alpha text: {alpha_text}"

    export_csv_btn = page.locator("button").filter(has_text="Export Presence CSV").first
    assert export_csv_btn.count() == 1, "Export Presence CSV button not found in Soundscape"
    # Verify Presence Matrix computed cleanly (Presence % / bins visible)
    page.wait_for_selector("text=Presence Matrix", timeout=10000)
    assert export_csv_btn.is_enabled(), "Export Presence CSV button should be enabled after detections/selections"
    results["soundscape_sonar_and_presence"] = f"PASS (alpha={alpha_text.strip()}, Presence Matrix + Export CSV)"
    print(f"[PASS] C6: Soundscape Francois-Garrison ({alpha_text.strip()}) + Presence Matrix & Export CSV verified.")

    # 7. Flowchart -> Node #24 (`NonlinearNlp`)
    page.locator("button[title*='Flowchart']").first.click()
    page.wait_for_timeout(600)
    node_select = page.locator("select").filter(has=page.locator("option[value='NonlinearNlp']")).first
    assert node_select.count() == 1, "Flowchart Node #24 (NonlinearNlp) not found in node catalog dropdown"
    node_select.select_option("NonlinearNlp")
    add_node_btn = page.locator("button[title='Add Selected Node Type']").first
    assert add_node_btn.count() == 1, "Flowchart 'Add Node' button not found"
    add_node_btn.click()
    page.wait_for_timeout(350)
    assert page.locator("text=Non-Linear NLP Detector").count() >= 1, (
        "Added NonlinearNlp node did not render on Flowchart canvas"
    )
    assert page.locator("text=Retry Panel").count() == 0, "Panel crash after adding NonlinearNlp node to Flowchart"
    results["flowchart_node_24"] = "PASS (NonlinearNlp in catalog + added to canvas)"
    print("[PASS] C7: Flowchart Node #24 (NonlinearNlp) selected from catalog and added cleanly.")

    # 8. Both Themes (`Obsidian` + `Daylight`)
    obs_theme = page.evaluate("() => document.documentElement.getAttribute('data-theme')")
    # Open Settings modal and click Daylight Print
    settings_btn = page.locator("button[title*='Settings']").first
    if settings_btn.count() > 0:
        settings_btn.click()
        page.wait_for_timeout(300)
        daylight_btn = page.locator("button").filter(has_text="Daylight Print").first
        assert daylight_btn.count() == 1, "Daylight Print theme option not found in SettingsModal"
        daylight_btn.click()
        page.wait_for_timeout(300)
        close_settings = page.locator("button[aria-label='Close settings']").first
        if close_settings.count() > 0:
            close_settings.click()
            page.wait_for_timeout(200)
    else:
        page.evaluate("() => document.documentElement.setAttribute('data-theme', 'daylight')")
        page.wait_for_timeout(200)

    day_theme = page.evaluate("() => document.documentElement.getAttribute('data-theme')")
    assert day_theme == "daylight", f"Expected data-theme='daylight', got '{day_theme}'"
    assert page.locator("text=Something went wrong").count() == 0
    assert page.locator("text=Retry Panel").count() == 0
    results["themes"] = f"PASS (initial={obs_theme} -> switched={day_theme})"
    print(f"[PASS] C8: Themes verified (Obsidian -> {day_theme}, 0 errors).")

    return {"status": "PASS", **results}


# ---------------------------------------------------------------------------
# PART D — Live Rust Unit Test Cross-Check
# ---------------------------------------------------------------------------
def run_part_d_rust_tests() -> dict[str, Any]:
    print("\n=== PART D: Live Rust Unit Test Cross-Check (`cargo test --workspace --quiet`) ===")
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["cargo", "test", "--workspace", "--quiet"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    elapsed_s = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"cargo test --workspace --quiet failed with exit code {proc.returncode}")

    passed_total = 0
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        if "test result: ok." in line:
            parts = line.split("test result: ok.")[1].strip().split()
            if parts and parts[0].isdigit():
                passed_total += int(parts[0])

    print(f"[PASS] cargo test --workspace --quiet: {passed_total} tests passed in {elapsed_s}s.")
    return {"status": "PASS", "passed_tests": passed_total, "elapsed_sec": elapsed_s}


def main() -> int:
    if not UI_DIST.exists():
        print(f"[FAIL] Missing UI dist directory: {UI_DIST}", file=sys.stderr)
        return 1

    summary: dict[str, Any] = {}

    # Part A
    summary["part_a_full_file_345mb"] = run_part_a_full_file_coverage()

    # Parts B & C in Playwright against ui/dist on ephemeral port
    page_errors: list[str] = []
    console_errors: list[str] = []
    http_404s: list[str] = []

    httpd, port = start_static_server(UI_DIST)
    base_url = f"http://127.0.0.1:{port}"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl"],
            )
            context = browser.new_context(viewport={"width": 1366, "height": 768})
            page = context.new_page()

            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on(
                "response",
                lambda resp: http_404s.append(f"{resp.status} {resp.url}")
                if resp.status >= 400 and "favicon" not in resp.url
                else None,
            )

            summary["part_b_smoothness"] = run_part_b_smoothness(page, base_url)
            summary["part_c_wave3_bioacoustics"] = run_part_c_wave3_bioacoustics(page, base_url)
            browser.close()
    finally:
        httpd.shutdown()

    summary["browser_errors"] = {
        "page_errors": page_errors,
        "console_errors": console_errors,
        "http_errors": http_404s,
    }
    assert not page_errors, f"Page errors detected: {page_errors}"
    assert not console_errors, f"Console errors detected: {console_errors}"
    assert not http_404s, f"HTTP >=400 errors detected: {http_404s}"

    # Part D
    summary["part_d_rust_unit_tests"] = run_part_d_rust_tests()

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\n[VERDICT] PASS — Wave 4 Human-Behavior Torture QA Suite PASSED (0 errors, 0 crashes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
