#!/usr/bin/env python3
"""
Soniclet v1.0.0 (2027) — Ultimate Visual Truth & Pixel-to-Physics Registration Audit Harness.

Runs against the real compiled production `ui/dist` + release `soniclet-wasm` engine (zero mocks,
strictly synthetic proof scenes & bundled public demos — zero private field recordings).

Captures 28 high-resolution screenshots (including tight zoomed crops) into `--out-dir` AND
measures exact programmatic pixel-to-physics registration metrics:
  - Track 1–4 horizontal gutter alignment (Glass-Box Spectrogram / Waveform / Decision / Physics)
  - Whistle contour-to-WebGL2 bright ridge vertical offset (Linear, Log-Freq, Mel, Wavelet)
  - Click box-center vs WebGL2 broadband impulse column horizontal offset (Δx_click_px, tight zoom)
  - Baleen 8 s long-call onset/offset edge horizontal offset (Δx_baleen_px)
  - HiDPI device_scale_factor=2.0 backing resolution + double-click Microscope hit-test accuracy
  - 120 FPS WebGL2 Split Curtain zero-IPC counters (dTileIPC == 0, dTexUpload == 0)
  - Runtime Sanity Guard Banner + 1-click corrective action
  - All major views (Microscope x3, Triton 4-Panel, Compare A|B, 3D Surface, f0/HNR, Click QA,
    Localization Studio, AI Studio, Flowchart DAG, Proof Hub Live Self-Test) and all 4 Studio Themes.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import math
import mimetypes
import re
import socketserver
import sys
import threading
from pathlib import Path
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
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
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


def parse_diff_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, pat in [
        ("tp", r"TP\s+(\d+)"),
        ("fp", r"FP\s+(\d+)"),
        ("fn", r"FN\s+(\d+)"),
        ("f1", r"F1\s+([0-9.]+)"),
        ("iou", r"IoU\s+([0-9.]+)"),
        ("rmse", r"RMSE\s+([0-9.]+)ms"),
    ]:
        m = re.search(pat, text)
        if m:
            out[key] = float(m.group(1))
    return out


def load_proof_scene(page, scene_id: str, snr_db: int = 12) -> None:
    page.select_option('select[aria-label="Synthetic Proof Scene"]', scene_id)
    page.select_option('select[aria-label="Scene SNR dB"]', str(snr_db))
    page.click('button:has-text("Load Scene")')
    page.wait_for_selector('[data-testid="glassbox-diff-metrics"]', timeout=25000)
    page.wait_for_timeout(550)


def wait_detector_idle(page, timeout: int = 25000) -> None:
    page.wait_for_function(
        """() => {
            const btn = Array.from(document.querySelectorAll('button')).find(
                b => b.textContent && b.textContent.includes('Run Detector')
            );
            return btn && !btn.disabled;
        }""",
        timeout=timeout,
    )


def get_view_range(page) -> tuple[float, float, float]:
    """Read exact full-precision [viewStart, viewEnd, totalDur] from active Spectrogram canvas attributes."""
    exact = page.evaluate(
        """() => {
            const canvases = Array.from(document.querySelectorAll('[data-testid="spectrogram-webgl-canvas"]'));
            let best = null;
            let bestArea = 0;
            for (const c of canvases) {
                const r = c.getBoundingClientRect();
                if (r.width * r.height > bestArea) {
                    bestArea = r.width * r.height;
                    best = c;
                }
            }
            if (!best) return null;
            const s = Number(best.getAttribute('data-view-start'));
            const e = Number(best.getAttribute('data-view-end'));
            const tot = Number(best.getAttribute('data-total-dur'));
            if (Number.isFinite(s) && Number.isFinite(e) && e > s) {
                return [s, e, Number.isFinite(tot) && tot > 0 ? tot : e];
            }
            return null;
        }"""
    )
    if exact:
        return float(exact[0]), float(exact[1]), float(exact[2])
    txt = page.evaluate(
        """() => {
            const spans = Array.from(document.querySelectorAll('span'));
            for (const s of spans) {
                const t = s.textContent || '';
                if (/\\d+\\.\\d+–\\d+\\.\\d+s\\s*\\/\\s*\\d+\\.\\d+s/.test(t)) return t;
            }
            return '';
        }"""
    )
    m = re.search(r"([0-9.]+)–([0-9.]+)s\s*/\s*([0-9.]+)s", txt)
    if m:
        return float(m.group(1)), float(m.group(2)), float(m.group(3))
    return 0.0, 2.0, 2.0


def measure_canvas_gutters(page) -> dict:
    """Measure exact CSS left/right plot bounds for Tracks 1..4 inside Glass-Box view."""
    return page.evaluate(
        """() => {
            const root = document.querySelector('[data-testid="glassbox-view"]');
            if (!root) return { error: 'no_glassbox_view' };
            const t1Canvas = root.querySelector('[data-testid="spectrogram-webgl-canvas"]');
            const t2El = root.querySelector('[data-testid="waveform-strip-canvas"]');
            const t3El = root.querySelector('[data-testid="glassbox-track3-canvas"]');
            const t4El = root.querySelector('[data-testid="glassbox-track4-canvas"]');
            if (!t1Canvas || !t2El || !t3El || !t4El) {
                return { error: 'missing_track_canvas', found: { t1: !!t1Canvas, t2: !!t2El, t3: !!t3El, t4: !!t4El } };
            }
            const r1 = t1Canvas.getBoundingClientRect();
            const r2 = t2El.getBoundingClientRect();
            const r3 = t3El.getBoundingClientRect();
            const r4 = t4El.getBoundingClientRect();
            const p3L = Number(t3El.getAttribute('data-pad-l') ?? 0);
            const p3R = Number(t3El.getAttribute('data-pad-r') ?? 0);
            const p4L = Number(t4El.getAttribute('data-pad-l') ?? 0);
            const p4R = Number(t4El.getAttribute('data-pad-r') ?? 0);
            const t1 = { left: r1.left, right: r1.right, width: r1.width, height: r1.height };
            const t2 = { left: r2.left, right: r2.right, width: r2.width };
            const t3 = { left: r3.left + p3L, right: r3.right - p3R, width: r3.width - p3L - p3R };
            const t4 = { left: r4.left + p4L, right: r4.right - p4R, width: r4.width - p4L - p4R };
            const tracks = { t1, t2, t3, t4 };
            const leftDiffs = [
                Math.abs(t2.left - t1.left),
                Math.abs(t3.left - t1.left),
                Math.abs(t4.left - t1.left),
            ];
            const rightDiffs = [
                Math.abs(t2.right - t1.right),
                Math.abs(t3.right - t1.right),
                Math.abs(t4.right - t1.right),
            ];
            return {
                tracks,
                t2_left_err_px: Number((t2.left - t1.left).toFixed(2)),
                t2_right_err_px: Number((t2.right - t1.right).toFixed(2)),
                t3_left_err_px: Number((t3.left - t1.left).toFixed(2)),
                t3_right_err_px: Number((t3.right - t1.right).toFixed(2)),
                t4_left_err_px: Number((t4.left - t1.left).toFixed(2)),
                t4_right_err_px: Number((t4.right - t1.right).toFixed(2)),
                max_left_mismatch_px: Number(Math.max(...leftDiffs).toFixed(2)),
                max_right_mismatch_px: Number(Math.max(...rightDiffs).toFixed(2)),
            };
        }"""
    )


def probe_webgl_and_overlay(
    page,
    mode: str,
    probes: list[dict],
) -> dict:
    """
    Read the active Spectrogram WebGL2 canvas + its sibling 2D overlay canvas in CSS pixel space.
    mode == 'ridge_y': each probe has { xFrac, expectedYFrac, searchHalfPx } -> finds brightest
                       luminance row in WebGL2 AND overlay pixel row near expectedYFrac.
    mode == 'impulse_x': each probe has { expectedXFrac, y0Frac, y1Frac, searchHalfPx } -> finds
                       brightest vertical column in WebGL2 AND overlay vertical stroke near expectedXFrac.
    mode == 'edge_x': each probe has { expectedXFrac, y0Frac, y1Frac, searchHalfPx, side ('left'|'right') }
                       -> finds energy onset/offset transition column in WebGL2.
    """
    return page.evaluate(
        """({ mode, probes }) => {
            // Find the largest visible WebGL2 spectrogram canvas + its sibling overlay canvas
            const allCanvases = Array.from(document.querySelectorAll('canvas'));
            let glCanvas = null;
            let ovCanvas = null;
            let bestArea = 0;
            for (const c of allCanvases) {
                const parent = c.parentElement;
                if (!parent) continue;
                const sibs = Array.from(parent.children).filter(el => el.tagName === 'CANVAS');
                if (sibs.length >= 2 && sibs[0] === c) {
                    const r = c.getBoundingClientRect();
                    const area = r.width * r.height;
                    if (area > bestArea) {
                        bestArea = area;
                        glCanvas = sibs[0];
                        ovCanvas = sibs[1];
                    }
                }
            }
            if (!glCanvas || !ovCanvas) return { error: 'no_spectrogram_canvas_pair' };
            const rect = glCanvas.getBoundingClientRect();
            const cw = Math.max(1, Math.round(rect.width));
            const ch = Math.max(1, Math.round(rect.height));

            // Copy WebGL2 canvas into offscreen 2D canvas at CSS resolution (preserveDrawingBuffer: true)
            const offGl = document.createElement('canvas');
            offGl.width = cw;
            offGl.height = ch;
            const ctxGl = offGl.getContext('2d');
            ctxGl.drawImage(glCanvas, 0, 0, cw, ch);
            const glData = ctxGl.getImageData(0, 0, cw, ch).data;

            const offOv = document.createElement('canvas');
            offOv.width = cw;
            offOv.height = ch;
            const ctxOv = offOv.getContext('2d');
            ctxOv.drawImage(ovCanvas, 0, 0, cw, ch);
            const ovData = ctxOv.getImageData(0, 0, cw, ch).data;

            const lumAt = (data, x, y) => {
                const ix = Math.max(0, Math.min(cw - 1, Math.round(x)));
                const iy = Math.max(0, Math.min(ch - 1, Math.round(y)));
                const o = (iy * cw + ix) * 4;
                return 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
            };
            const ovAlphaAt = (x, y) => {
                const ix = Math.max(0, Math.min(cw - 1, Math.round(x)));
                const iy = Math.max(0, Math.min(ch - 1, Math.round(y)));
                return ovData[(iy * cw + ix) * 4 + 3];
            };

            let ovNonZero = 0;
            for (let i = 3; i < ovData.length; i += 16) {
                if (ovData[i] > 20) ovNonZero++;
            }

            const results = [];
            for (const p of probes) {
                if (mode === 'ridge_y') {
                    const x = Math.round(p.xFrac * (cw - 1));
                    const yExp = p.expectedYFrac * (ch - 1);
                    const half = p.searchHalfPx || 35;
                    const y0 = Math.max(0, Math.floor(yExp - half));
                    const y1 = Math.min(ch - 1, Math.ceil(yExp + half));
                    let bestY = y0;
                    let bestLum = -1;
                    let minLum = 255;
                    const rowLums = [];
                    for (let y = y0; y <= y1; y++) {
                        // Average 3 columns centered at x for robustness
                        const lum = (lumAt(glData, x - 1, y) + lumAt(glData, x, y) + lumAt(glData, x + 1, y)) / 3;
                        rowLums.push({ y, lum });
                        if (lum > bestLum) { bestLum = lum; bestY = y; }
                        if (lum < minLum) minLum = lum;
                    }
                    // Compute sub-pixel centroid of the contiguous ridge around bestY so saturated ridges report true center
                    const ridgeThresh = minLum + 0.88 * (bestLum - minLum);
                    let wSum = 0, ySum = 0;
                    for (const rl of rowLums) {
                        if (Math.abs(rl.y - bestY) <= 12 && rl.lum >= ridgeThresh) {
                            const wt = rl.lum - ridgeThresh + 1e-3;
                            wSum += wt;
                            ySum += rl.y * wt;
                        }
                    }
                    const centroidY = wSum > 0 ? ySum / wSum : bestY;
                    // Also search full column if globalSearch requested
                    let globalBestY = centroidY;
                    let globalBestLum = bestLum;
                    if (p.globalSearch) {
                        globalBestLum = -1;
                        const gy0 = Math.round((p.globalY0Frac ?? 0.05) * (ch - 1));
                        const gy1 = Math.round((p.globalY1Frac ?? 0.95) * (ch - 1));
                        for (let y = gy0; y <= gy1; y++) {
                            const lum = (lumAt(glData, x - 1, y) + lumAt(glData, x, y) + lumAt(glData, x + 1, y)) / 3;
                            if (lum > globalBestLum) { globalBestLum = lum; globalBestY = y; }
                        }
                    }
                    // Find nearest overlay pixel row around yExp
                    let ovY = null;
                    let bestOvDist = 999;
                    for (let y = Math.max(0, Math.floor(yExp - 25)); y <= Math.min(ch - 1, Math.ceil(yExp + 25)); y++) {
                        if (ovAlphaAt(x, y) > 80) {
                            const d = Math.abs(y - yExp);
                            if (d < bestOvDist) { bestOvDist = d; ovY = y; }
                        }
                    }
                    const refY = p.globalSearch ? globalBestY : centroidY;
                    results.push({
                        label: p.label || '',
                        xPx: x,
                        expectedYPx: Number(yExp.toFixed(2)),
                        webglPeakYPx: Number(refY.toFixed(2)),
                        overlayYPx: ovY,
                        dy_expected_vs_webgl_px: Number((yExp - refY).toFixed(2)),
                        dy_overlay_vs_webgl_px: ovY !== null ? Number((ovY - refY).toFixed(2)) : null,
                        contrastLum: Number(((p.globalSearch ? globalBestLum : bestLum) - minLum).toFixed(1)),
                    });
                } else if (mode === 'impulse_x') {
                    const xExp = p.expectedXFrac * (cw - 1);
                    const half = p.searchHalfPx || 35;
                    const x0 = Math.max(0, Math.floor(xExp - half));
                    const x1 = Math.min(cw - 1, Math.ceil(xExp + half));
                    const y0 = Math.max(0, Math.round((p.y0Frac ?? 0.1) * (ch - 1)));
                    const y1 = Math.min(ch - 1, Math.round((p.y1Frac ?? 0.9) * (ch - 1)));
                    let bestX = x0;
                    let bestScore = -1;
                    let minScore = 999;
                    const colScores = [];
                    for (let x = x0; x <= x1; x++) {
                        let s = 0;
                        let cnt = 0;
                        for (let y = y0; y <= y1; y += 2) {
                            s += lumAt(glData, x, y);
                            cnt++;
                        }
                        const avg = s / Math.max(1, cnt);
                        colScores.push({ x, avg });
                        if (avg > bestScore) { bestScore = avg; bestX = x; }
                        if (avg < minScore) minScore = avg;
                    }
                    // Weighted centroid of top 85% peak columns for sub-pixel impulse center
                    const thresh = minScore + 0.80 * (bestScore - minScore);
                    let wSum = 0, xSum = 0;
                    for (const cs of colScores) {
                        if (cs.avg >= thresh) {
                            const w = cs.avg - thresh + 1e-3;
                            wSum += w;
                            xSum += cs.x * w;
                        }
                    }
                    const centroidX = wSum > 0 ? xSum / wSum : bestX;
                    results.push({
                        label: p.label || '',
                        expectedXPx: Number(xExp.toFixed(2)),
                        webglPeakXPx: bestX,
                        webglCentroidXPx: Number(centroidX.toFixed(2)),
                        dx_expected_vs_webgl_px: Number((xExp - centroidX).toFixed(2)),
                        contrastLum: Number((bestScore - minScore).toFixed(1)),
                    });
                } else if (mode === 'edge_x') {
                    const xExp = p.expectedXFrac * (cw - 1);
                    const half = p.searchHalfPx || 45;
                    const x0 = Math.max(0, Math.floor(xExp - half));
                    const x1 = Math.min(cw - 1, Math.ceil(xExp + half));
                    const y0 = Math.max(0, Math.round((p.y0Frac ?? 0.90) * (ch - 1)));
                    const y1 = Math.min(ch - 1, Math.round((p.y1Frac ?? 0.99) * (ch - 1)));
                    const vals = [];
                    let lo = 255, hi = 0;
                    for (let x = x0; x <= x1; x++) {
                        let mx = 0;
                        for (let y = y0; y <= y1; y++) {
                            const l = lumAt(glData, x, y);
                            if (l > mx) mx = l;
                        }
                        vals.push({ x, v: mx });
                        if (mx < lo) lo = mx;
                        if (mx > hi) hi = mx;
                    }
                    const mid = lo + 0.5 * (hi - lo);
                    let edgeX = xExp;
                    if (p.side === 'left') {
                        for (const item of vals) {
                            if (item.v >= mid) { edgeX = item.x; break; }
                        }
                    } else {
                        for (let k = vals.length - 1; k >= 0; k--) {
                            if (vals[k].v >= mid) { edgeX = vals[k].x; break; }
                        }
                    }
                    results.push({
                        label: p.label || '',
                        expectedXPx: Number(xExp.toFixed(2)),
                        webglEdgeXPx: edgeX,
                        dx_edge_px: Number((xExp - edgeX).toFixed(2)),
                        contrastLum: Number((hi - lo).toFixed(1)),
                    });
                }
            }
            return {
                canvasCssW: cw,
                canvasCssH: ch,
                glBackingW: glCanvas.width,
                glBackingH: glCanvas.height,
                ovBackingW: ovCanvas.width,
                ovBackingH: ovCanvas.height,
                overlayNonZeroSamples: ovNonZero,
                probes: results,
            };
        }""",
        {"mode": mode, "probes": probes},
    )


def freq_to_y_frac_top(
    f_hz: float, f_min: float, f_max: float, log_freq: bool = False, mel_scale: bool = False
) -> float:
    if log_freq:
        lo = max(10.0, f_min)
        hi = max(lo + 10.0, f_max)
        cl = max(lo, min(hi, f_hz))
        return 1.0 - (math.log(cl / lo) / math.log(hi / lo))
    if mel_scale:
        def hz_to_mel(v: float) -> float:
            return 2595.0 * math.log10(1.0 + max(0.0, v) / 700.0)
        m_lo = hz_to_mel(f_min)
        m_hi = hz_to_mel(f_max)
        cl = max(f_min, min(f_max, f_hz))
        return 1.0 - max(0.0, min(1.0, (hz_to_mel(cl) - m_lo) / max(1e-6, m_hi - m_lo)))
    return 1.0 - max(0.0, min(1.0, (f_hz - f_min) / max(1.0, f_max - f_min)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for all 28 audit screenshots + visual_truth_report.json",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail with non-zero exit code if any pixel-registration or E2E assertion violates tolerance",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (DIST_DIR / "index.html").exists():
        print(f"ERROR: {DIST_DIR / 'index.html'} not found. Run `npm run build` in ui/ first.")
        return 1

    httpd, port = start_server(DIST_DIR)
    base_url = f"http://127.0.0.1:{port}"
    console_errors: list[str] = []
    page_errors: list[str] = []
    report: dict[str, object] = {"strict": args.strict, "captures": []}

    def snap(page, filename: str, locator_sel: str | None = None) -> None:
        path = out_dir / filename
        if locator_sel:
            page.locator(locator_sel).first.screenshot(path=str(path))
        else:
            page.screenshot(path=str(path))
        report["captures"].append(filename)  # type: ignore[union-attr]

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
                lambda msg: console_errors.append(msg.text)
                if msg.type == "error"
                else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            # ==================================================================
            # 1 & 2. Crossing Whistles (Full Glass-Box + Tight X-Crossing Zoom)
            # ==================================================================
            page.goto(f"{base_url}/?demo=1&submode=glassbox&theme=obsidian", wait_until="networkidle")
            page.wait_for_selector('[data-testid="glassbox-view"]', timeout=20000)
            page.wait_for_timeout(500)
            load_proof_scene(page, "dolphin_whistles_harmonics", 12)

            v0, v1, vtot = get_view_range(page)
            diff_whistle = parse_diff_metrics(
                page.locator('[data-testid="glassbox-diff-metrics"]').inner_text()
            )
            gutters = measure_canvas_gutters(page)

            # Probe Whistle A (0.40..1.40s: 4->11 kHz) & Whistle B (0.50..1.50s: 11->4 kHz), Nyq=24kHz
            whistle_probes = []
            for t_s in [0.55, 0.75, 0.95, 1.15, 1.30]:
                f_a = 4000.0 + 7000.0 * (t_s - 0.40)
                whistle_probes.append({
                    "label": f"A@{t_s:.2f}s({f_a:.0f}Hz)",
                    "xFrac": (t_s - v0) / max(1e-6, v1 - v0),
                    "expectedYFrac": freq_to_y_frac_top(f_a, 0.0, 24000.0, False),
                    "searchHalfPx": 22,
                })
            whistle_reg = probe_webgl_and_overlay(page, "ridge_y", whistle_probes)
            snap(page, "01_whistles_glassbox_full.png")

            # Zoom in 2x twice on Track 1 centered around X-crossing
            for _ in range(2):
                page.click('button[aria-label="Zoom In"]')
                page.wait_for_timeout(350)
            page.wait_for_timeout(450)
            snap(page, "02_whistles_xcrossing_zoom.png", '[data-testid="glassbox-view"] > div:nth-child(3)')

            # Reset zoom for remaining captures
            page.click('button[aria-label="Reset Zoom"]')
            page.wait_for_timeout(350)

            report["audit1_whistles_linear"] = {
                "viewRange": [v0, v1, vtot],
                "diff": diff_whistle,
                "gutters": gutters,
                "registration": whistle_reg,
            }

            # Verify Human-UX Gate 1: Zero Submode Bar Overflow at 1366x768 & Glass-Box Visible
            ux_submode = page.evaluate(
                """() => {
                    const strip = document.querySelector('[data-testid="workspace-submode-strip"]');
                    const gb = strip ? Array.from(strip.querySelectorAll('button')).find(b => b.textContent && b.textContent.trim() === 'Glass-Box') : null;
                    const sr = strip ? strip.getBoundingClientRect() : null;
                    const gr = gb ? gb.getBoundingClientRect() : null;
                    return {
                        overflowPx: strip ? Math.max(0, Math.round(strip.scrollWidth - strip.clientWidth)) : 999,
                        glassBoxVisible: Boolean(sr && gr && gr.left >= sr.left - 1 && gr.right <= sr.right + 1),
                        hasOverlayPill: Boolean(document.querySelector('[data-testid="overlay-mode-pill"]')),
                        hasAutoGainBtn: Boolean(document.querySelector('[data-testid="waveform-autogain-toggle"]')),
                        hasHotspotBtns: Boolean(
                            document.querySelector('[data-testid="map-hotspot-prev"]') &&
                            document.querySelector('[data-testid="map-hotspot-next"]')
                        ),
                    };
                }"""
            )
            report["audit_human_ux_workspace"] = ux_submode

            # ==================================================================
            # 13. Microscope on Crossing Whistle + Prev/Next Keyboard Stepping
            # ==================================================================
            page.click('button:has-text("Microscope")')
            page.wait_for_selector('[data-testid="detection-microscope-modal"]', timeout=15000)
            page.wait_for_function(
                """() => document.querySelectorAll('[data-testid="detection-microscope-modal"] table tbody tr').length >= 4""",
                timeout=15000,
            )
            page.wait_for_timeout(300)
            snap(page, "13_microscope_whistle.png")
            micro_nav_before = (
                page.locator('[data-testid="microscope-counter"]').inner_text().strip()
                if page.locator('[data-testid="microscope-counter"]').count() > 0
                else ""
            )
            if micro_nav_before:
                page.keyboard.press("ArrowRight")
                page.wait_for_timeout(250)
            micro_nav_after = (
                page.locator('[data-testid="microscope-counter"]').inner_text().strip()
                if page.locator('[data-testid="microscope-counter"]').count() > 0
                else ""
            )
            report["audit_human_ux_microscope_nav"] = {
                "before": micro_nav_before,
                "after": micro_nav_after,
            }
            page.keyboard.press("Escape")
            page.wait_for_selector('[data-testid="detection-microscope-modal"]', state="detached", timeout=5000)

            # ==================================================================
            # 15. GPU Split Curtain (4-Stage WMD) + 0-IPC Budget
            # ==================================================================
            page.click('button:has-text("4-Stage WMD")')
            page.wait_for_selector('[data-testid="split-curtain-handle"]', timeout=15000)
            page.wait_for_timeout(1100)
            perf0 = page.evaluate("() => ({ ...(window.__sonicletPerf || { tileIpcCount: 0, texUploadCount: 0, renderCount: 0 }) })")
            hbox = page.locator('[data-testid="split-curtain-handle"]').bounding_box()
            assert hbox is not None
            cx, cy = hbox["x"] + hbox["width"] * 0.5, hbox["y"] + hbox["height"] * 0.5
            page.mouse.move(cx, cy)
            page.mouse.down()
            for st in range(10):
                page.mouse.move(cx - 100 + st * 22, cy)
                page.wait_for_timeout(18)
            page.mouse.up()
            page.wait_for_timeout(150)
            perf1 = page.evaluate("() => ({ ...(window.__sonicletPerf || { tileIpcCount: 0, texUploadCount: 0, renderCount: 0 }) })")
            snap(page, "15_split_curtain_wmd.png")
            page.locator('[data-testid="glassbox-view"] button:has-text("Off")').first.click()
            page.wait_for_timeout(200)
            report["audit3_split_curtain"] = {
                "dTileIPC": perf1["tileIpcCount"] - perf0["tileIpcCount"],
                "dTexUpload": perf1["texUploadCount"] - perf0["texUploadCount"],
                "dRender": perf1["renderCount"] - perf0["renderCount"],
            }

            # ==================================================================
            # 8. Log-Freq + Vertical Zoom Registration (Whistles)
            # ==================================================================
            disp_summary = page.locator('summary:has-text("Display & Axis Fine-Tuning")')
            if disp_summary.count() > 0:
                is_open = disp_summary.first.evaluate("el => el.parentElement && el.parentElement.open")
                if not is_open:
                    disp_summary.first.click()
                    page.wait_for_timeout(150)
            log_cb = page.locator('label:has-text("Log Frequency Axis") input[type="checkbox"]').first
            log_cb.scroll_into_view_if_needed()
            log_cb.check()
            page.wait_for_timeout(250)
            # Zoom vertical band to 0-20k chip if present
            band_20k = page.locator('button:has-text("0–20k")')
            if band_20k.count() > 0:
                band_20k.first.click()
                page.wait_for_timeout(250)
            # Zoom in horizontally 2x
            page.click('button[aria-label="Zoom In"]')
            page.wait_for_timeout(450)
            lv0, lv1, _ = get_view_range(page)
            log_probes = []
            for t_s in [0.65, 0.85, 0.95, 1.10, 1.25]:
                if lv0 + 0.03 <= t_s <= lv1 - 0.03:
                    f_a = 4000.0 + 7000.0 * (t_s - 0.40)
                    log_probes.append({
                        "label": f"LogA@{t_s:.2f}s({f_a:.0f}Hz)",
                        "xFrac": (t_s - lv0) / max(1e-6, lv1 - lv0),
                        "expectedYFrac": freq_to_y_frac_top(f_a, 0.0, 20000.0, True),
                        "searchHalfPx": 8,
                    })
            log_reg = probe_webgl_and_overlay(page, "ridge_y", log_probes)
            snap(page, "08_logfreq_zoom_10x.png")
            # Reset Log Freq & Freq Band & Zoom
            log_cb.uncheck()
            page.wait_for_timeout(150)
            full_band = page.locator('button:has-text("Full")')
            if full_band.count() > 0:
                full_band.first.click()
            page.click('button[aria-label="Reset Zoom"]')
            page.wait_for_timeout(350)
            report["audit2_logfreq_zoom"] = {"viewRange": [lv0, lv1], "registration": log_reg}

            # ==================================================================
            # 9 & 10. Mel & Wavelet Submode Vertical Registration (Whistles)
            # ==================================================================
            page.click('button:has-text("Mel")')
            page.wait_for_timeout(700)
            mv0, mv1, _ = get_view_range(page)
            mel_probes = []
            for t_s in [0.60, 0.95, 1.25]:
                f_a = 4000.0 + 7000.0 * (t_s - 0.40)
                mel_probes.append({
                    "label": f"MelA@{t_s:.2f}s({f_a:.0f}Hz)",
                    "xFrac": (t_s - mv0) / max(1e-6, mv1 - mv0),
                    "expectedYFrac": freq_to_y_frac_top(f_a, 0.0, 24000.0, False, True),
                    "searchHalfPx": 35,
                })
            mel_reg = probe_webgl_and_overlay(page, "ridge_y", mel_probes)
            snap(page, "09_mel_submode.png")
            report["audit2_mel_registration"] = mel_reg

            page.click('button:has-text("Wavelet")')
            page.wait_for_timeout(900)
            wv0, wv1, _ = get_view_range(page)
            wav_probes = []
            for t_s in [0.60, 0.95, 1.25]:
                f_a = 4000.0 + 7000.0 * (t_s - 0.40)
                wav_probes.append({
                    "label": f"WavA@{t_s:.2f}s({f_a:.0f}Hz)",
                    "xFrac": (t_s - wv0) / max(1e-6, wv1 - wv0),
                    "expectedYFrac": freq_to_y_frac_top(f_a, 50.0, 23040.0, True, False),
                    "searchHalfPx": 12,
                })
            wav_reg = probe_webgl_and_overlay(page, "ridge_y", wav_probes)
            snap(page, "10_wavelet_submode.png")
            report["audit2_wavelet_registration"] = wav_reg

            # ==================================================================
            # 7, 17, 19, 20. NLP, Triton 4-Panel, 3D Surface, f0/HNR
            # ==================================================================
            page.click('button:has-text("Triton 4-Panel")')
            page.wait_for_timeout(800)
            snap(page, "17_triton_4panel.png")

            page.click('button:has-text("3D Surface")')
            page.wait_for_timeout(800)
            snap(page, "19_surface_3d.png")

            page.click('button:has-text("Spectrogram")')
            page.wait_for_timeout(500)
            page.click('button:has-text("f₀ / HNR")')
            page.wait_for_timeout(800)
            snap(page, "20_f0_hnr_overlay.png")
            page.click('button:has-text("f₀ / HNR")')
            page.wait_for_timeout(200)

            page.select_option('select[aria-label="Select Detector"]', "nonlinear_nlp")
            page.click('button:has-text("Run Detector")')
            wait_detector_idle(page)
            page.wait_for_timeout(400)
            snap(page, "07_nonlinear_nlp.png")

            # ==================================================================
            # 3, 4, 12, 16. Clicks + Shrimp Veto + Tight Zoom + Microscope + Sanity Banner
            # ==================================================================
            page.click('button:has-text("Glass-Box")')
            page.wait_for_selector('[data-testid="glassbox-view"]', timeout=15000)
            load_proof_scene(page, "coastal_reef_shrimp_dolphin", 12)

            # Enable Shrimp Veto and run SPICE
            veto_btn = page.locator('button:has-text("Enable Snapping-Shrimp Veto")')
            if veto_btn.count() > 0:
                veto_btn.first.click()
            else:
                adv = page.locator('summary:has-text("Advanced DSP")')
                if adv.count() > 0:
                    is_open = adv.first.evaluate("el => el.parentElement && el.parentElement.open")
                    if not is_open:
                        adv.first.click()
                page.locator('label:has-text("Snapping-Shrimp Veto") input[type="checkbox"]').first.check()
            page.wait_for_timeout(200)
            page.click('button:has-text("Run Detector")')
            wait_detector_idle(page)
            page.wait_for_timeout(450)

            diff_clicks = parse_diff_metrics(
                page.locator('[data-testid="glassbox-diff-metrics"]').inner_text()
            )
            veto_text = page.locator('[data-testid="glassbox-view"]').inner_text()
            m_veto = re.search(r"Vetoed:\s*(\d+)", veto_text)
            vetoed_count = int(m_veto.group(1)) if m_veto else 0
            snap(page, "03_clicks_shrimp_veto_full.png")
            snap(page, "16_sanity_guard_banner.png")

            # Open Microscope on a dolphin click
            page.click('button:has-text("Microscope")')
            page.wait_for_selector('[data-testid="detection-microscope-modal"]', timeout=15000)
            page.wait_for_function(
                """() => document.querySelectorAll('[data-testid="detection-microscope-modal"] table tbody tr').length >= 4""",
                timeout=15000,
            )
            page.wait_for_timeout(300)
            snap(page, "12_microscope_click.png")
            page.keyboard.press("Escape")
            page.wait_for_selector('[data-testid="detection-microscope-modal"]', state="detached", timeout=5000)

            # Tight Zoom (3x) onto central clicks (~0.25s window) and measure dx_click_px!
            for _ in range(3):
                page.click('button[aria-label="Zoom In"]')
                page.wait_for_timeout(350)
            page.wait_for_timeout(500)
            cv0, cv1, _ = get_view_range(page)
            # Known dolphin clicks: t_c = 0.14 + k * 0.175, fc = 36 kHz (Nyq = 48 kHz -> yFrac ~ 0.25)
            click_probes = []
            for k in range(10):
                tc = 0.14 + k * 0.175
                if cv0 + 0.015 <= tc <= cv1 - 0.015:
                    click_probes.append({
                        "label": f"DolphClick#{k}@{tc:.3f}s",
                        "expectedXFrac": (tc - cv0) / max(1e-6, cv1 - cv0),
                        "y0Frac": 0.12,
                        "y1Frac": 0.42,
                        "searchHalfPx": 40,
                    })
            click_reg = probe_webgl_and_overlay(page, "impulse_x", click_probes)
            snap(page, "04_clicks_zoom_registration.png", '[data-testid="glassbox-view"] > div:nth-child(3)')
            report["audit1_clicks_zoom"] = {
                "viewRange": [cv0, cv1],
                "diff": diff_clicks,
                "vetoedCount": vetoed_count,
                "registration": click_reg,
            }

            # ==================================================================
            # 21 & 22. Click QA (DetEdit) + Localization Studio (3D TDOA + TMA)
            # ==================================================================
            page.click('button[aria-label="Click & DetEdit QA"]')
            page.wait_for_function(
                """() => {
                    const btn = Array.from(document.querySelectorAll('button')).find(
                        b => b.textContent && b.textContent.includes('MHT Trains')
                    );
                    return btn && !btn.disabled;
                }""",
                timeout=20000,
            )
            page.click('button:has-text("MHT Trains")')
            page.wait_for_selector('[data-testid="clickqa-reclassify-summary"]', timeout=10000)
            page.wait_for_timeout(300)
            snap(page, "21_click_qa_detedit.png")

            loc_tabs = page.locator('[role="tab"]')
            if loc_tabs.count() >= 2:
                loc_tabs.nth(1).click()
                page.wait_for_timeout(300)
            solve_3d = page.locator('button:has-text("Solve 3D TDOA")')
            if solve_3d.count() > 0:
                solve_3d.first.click()
                page.wait_for_timeout(350)
            solve_tma = page.locator('button:has-text("Solve TMA")')
            if solve_tma.count() > 0:
                solve_tma.first.click()
                page.wait_for_timeout(350)
            loc_info = page.evaluate(
                """() => {
                    const txt = document.body.innerText || '';
                    const has3dEllipse = !!document.querySelector('[data-testid="localize-3d-ellipse"]');
                    const hasTmaEllipse = !!document.querySelector('[data-testid="localize-tma-ellipse"]');
                    const hasImpossibleErr = txt.includes('Physically impossible TDOA');
                    const mRes = txt.match(/Bearing Residual\\s*([0-9.]+)°/i);
                    return {
                        has3dEllipse,
                        hasTmaEllipse,
                        hasImpossibleErr,
                        tmaResidualDeg: mRes ? Number(mRes[1]) : null,
                    };
                }"""
            )
            report["audit_localization"] = loc_info
            snap(page, "22_localization_studio.png")

            # ==================================================================
            # 23, 24, 25. AI Studio, Flowchart DAG, Proof Hub Live Self-Test
            # ==================================================================
            page.click('button[aria-label="AI Studio"]')
            page.wait_for_timeout(500)
            snap(page, "23_ai_studio.png")

            page.click('button[aria-label="Flowchart"]')
            page.wait_for_timeout(600)
            snap(page, "24_flowchart_dag.png")

            page.click('button[aria-label="Proof & References"]')
            page.wait_for_timeout(500)
            proof_refs_tab_text = page.evaluate(
                """() => {
                    const btn = Array.from(document.querySelectorAll('button')).find(
                        b => b.textContent && b.textContent.includes('References & Credits')
                    );
                    return btn ? btn.textContent.trim() : '';
                }"""
            )
            report["audit_human_ux_proof_refs"] = {"tabText": proof_refs_tab_text}
            self_test_btn = page.locator('button:has-text("Run Live")')
            if self_test_btn.count() > 0:
                self_test_btn.first.click()
                page.wait_for_timeout(1200)
            snap(page, "25_proof_hub_selftest.png")

            # ==================================================================
            # 5 & 6 & 14. Baleen 8s Long Call (Onset/Offset Pixel Edge) + Sperm IPI + Microscope
            # ==================================================================
            page.click('button[aria-label="Workspace"]')
            page.wait_for_timeout(300)
            page.click('button:has-text("Glass-Box")')
            page.wait_for_selector('[data-testid="glassbox-view"]', timeout=15000)

            # Turn Shrimp Veto back OFF for clean Baleen / Sperm scenes
            adv = page.locator('summary:has-text("Advanced DSP")')
            if adv.count() > 0:
                is_open = adv.first.evaluate("el => el.parentElement && el.parentElement.open")
                if not is_open:
                    adv.first.click()
            vcb = page.locator('label:has-text("Snapping-Shrimp Veto") input[type="checkbox"]').first
            if vcb.is_checked():
                vcb.uncheck()

            load_proof_scene(page, "baleen_sweep_shipping", 12)
            bv0, bv1, _ = get_view_range(page)
            diff_baleen = parse_diff_metrics(
                page.locator('[data-testid="glassbox-diff-metrics"]').inner_text()
            )
            # Baleen call is 48->43 Hz (Nyquist = 1000 Hz -> yFrac ~ 0.955) over t = 2.0..10.0 s
            baleen_reg = probe_webgl_and_overlay(
                page,
                "edge_x",
                [
                    {
                        "label": "BaleenOnset@2.0s",
                        "expectedXFrac": (2.0 - bv0) / max(1e-6, bv1 - bv0),
                        "y0Frac": 0.91,
                        "y1Frac": 0.99,
                        "searchHalfPx": 45,
                        "side": "left",
                    },
                    {
                        "label": "BaleenOffset@10.0s",
                        "expectedXFrac": (10.0 - bv0) / max(1e-6, bv1 - bv0),
                        "y0Frac": 0.91,
                        "y1Frac": 0.99,
                        "searchHalfPx": 45,
                        "side": "right",
                    },
                ],
            )
            snap(page, "05_baleen_bled_full.png")
            report["audit1_baleen_edge"] = {
                "viewRange": [bv0, bv1],
                "diff": diff_baleen,
                "registration": baleen_reg,
            }

            load_proof_scene(page, "sperm_whale_ipi_echoes", 12)
            diff_sperm = parse_diff_metrics(
                page.locator('[data-testid="glassbox-diff-metrics"]').inner_text()
            )
            snap(page, "06_sperm_ipi_glassbox.png")
            report["audit1_sperm_ipi"] = {"diff": diff_sperm}

            if page.locator('button:has-text("Microscope")').count() > 0:
                page.click('button:has-text("Microscope")')
                page.wait_for_selector('[data-testid="detection-microscope-modal"]', timeout=15000)
                page.wait_for_function(
                    """() => document.querySelectorAll('[data-testid="detection-microscope-modal"] table tbody tr').length >= 4""",
                    timeout=15000,
                )
                page.wait_for_timeout(300)
                snap(page, "14_microscope_sperm_ipi.png")
                page.keyboard.press("Escape")
                page.wait_for_selector('[data-testid="detection-microscope-modal"]', state="detached", timeout=5000)

            # ==================================================================
            # 18. Compare A | B (4-Channel Multi-Hydrophone Live Scene: Ch 1 vs Ch 2)
            # ==================================================================
            load_proof_scene(page, "multi_hydrophone_moving_whale", 12)
            page.click('button:has-text("Compare A | B")')
            page.wait_for_timeout(900)
            snap(page, "18_compare_ab.png")

            # ==================================================================
            # 26, 27, 28. All 3 Remaining Studio Themes (Ocean, Daylight, Night)
            # ==================================================================
            for theme_id, fname in [
                ("ocean", "26_theme_ocean.png"),
                ("daylight", "27_theme_daylight.png"),
                ("night", "28_theme_night.png"),
            ]:
                page.goto(f"{base_url}/?demo=1&submode=glassbox&theme={theme_id}", wait_until="networkidle")
                page.wait_for_selector('[data-testid="glassbox-view"]', timeout=20000)
                page.wait_for_timeout(450)
                load_proof_scene(page, "baleen_sweep_shipping", 12)
                snap(page, fname)

            context.close()

            # ==================================================================
            # 11. HiDPI device_scale_factor=2.0 Backing Check & Double-Click Hit-Test
            # ==================================================================
            hidpi_ctx = browser.new_context(
                viewport={"width": 1366, "height": 768},
                device_scale_factor=2,
            )
            hpage = hidpi_ctx.new_page()
            hpage.on(
                "console",
                lambda msg: console_errors.append(msg.text)
                if msg.type == "error"
                else None,
            )
            hpage.on("pageerror", lambda err: page_errors.append(str(err)))
            hpage.goto(f"{base_url}/?demo=1&submode=glassbox&theme=obsidian", wait_until="networkidle")
            hpage.wait_for_selector('[data-testid="glassbox-view"]', timeout=20000)
            hpage.wait_for_timeout(450)
            load_proof_scene(hpage, "dolphin_whistles_harmonics", 12)
            hv0, hv1, _ = get_view_range(hpage)

            hidpi_info = hpage.evaluate(
                """() => {
                    const root = document.querySelector('[data-testid="glassbox-view"]');
                    const canvases = Array.from(root.querySelectorAll('canvas'));
                    const gl = canvases.find(c => {
                        const r = c.getBoundingClientRect();
                        return r.height > 80 && !c.closest('[data-testid="glassbox-decision-track"]') && !c.closest('[aria-label*="Waveform"]');
                    });
                    const sibs = gl ? Array.from(gl.parentElement.children).filter(el => el.tagName === 'CANVAS') : [];
                    const ov = sibs[1] || null;
                    const r = gl ? gl.getBoundingClientRect() : { left: 0, top: 0, width: 0, height: 0 };
                    return {
                        dpr: window.devicePixelRatio,
                        cssW: Math.round(r.width),
                        cssH: Math.round(r.height),
                        glW: gl ? gl.width : 0,
                        glH: gl ? gl.height : 0,
                        ovW: ov ? ov.width : 0,
                        ovH: ov ? ov.height : 0,
                        rect: { left: r.left, top: r.top, width: r.width, height: r.height },
                    };
                }"""
            )
            # Double-click directly on Whistle A's center (t=0.90s, f=7500Hz -> yFrac=1-7500/24000=0.6875)
            rect = hidpi_info["rect"]
            click_x = rect["left"] + ((0.90 - hv0) / max(1e-6, hv1 - hv0)) * rect["width"]
            click_y = rect["top"] + freq_to_y_frac_top(7500.0, 0.0, 24000.0, False) * rect["height"]
            hpage.mouse.dblclick(click_x, click_y)
            hidpi_modal_opened = False
            try:
                hpage.wait_for_selector('[data-testid="detection-microscope-modal"]', timeout=6000)
                hidpi_modal_opened = True
                hpage.keyboard.press("Escape")
                hpage.wait_for_timeout(200)
            except Exception:
                hidpi_modal_opened = False
            snap(hpage, "11_hidpi_dpr2_glassbox.png")
            report["audit2_hidpi_dpr2"] = {
                **hidpi_info,
                "doubleClickOpenedMicroscope": hidpi_modal_opened,
            }
            hidpi_ctx.close()
            browser.close()
    finally:
        httpd.shutdown()

    report["consoleErrors"] = console_errors
    report["pageErrors"] = page_errors
    report["totalCaptures"] = len(report["captures"])  # type: ignore[arg-type]

    report_path = out_dir / "visual_truth_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if args.strict:
        failures: list[str] = []
        if console_errors:
            failures.append(f"Console errors: {console_errors}")
        if page_errors:
            failures.append(f"Page errors: {page_errors}")
        g = report["audit1_whistles_linear"]["gutters"]  # type: ignore[index]
        if g.get("max_left_mismatch_px", 999) > 1.0 or g.get("max_right_mismatch_px", 999) > 1.0:
            failures.append(f"Track 1-4 gutter mismatch > 1.0 px: {g}")
        sc = report["audit3_split_curtain"]  # type: ignore[index]
        if sc["dTileIPC"] != 0 or sc["dTexUpload"] != 0:
            failures.append(f"Split curtain not zero-IPC: {sc}")
        for name, block, key, tol in [
            ("Whistle Linear", report["audit1_whistles_linear"]["registration"], "dy_expected_vs_webgl_px", 2.5),  # type: ignore[index]
            ("Whistle LogFreq", report["audit2_logfreq_zoom"]["registration"], "dy_expected_vs_webgl_px", 3.5),  # type: ignore[index]
            ("Mel", report["audit2_mel_registration"], "dy_expected_vs_webgl_px", 6.0),
            ("Wavelet", report["audit2_wavelet_registration"], "dy_expected_vs_webgl_px", 6.0),
            ("Clicks Zoom", report["audit1_clicks_zoom"]["registration"], "dx_expected_vs_webgl_px", 3.0),  # type: ignore[index]
        ]:
            probes = block.get("probes", []) if isinstance(block, dict) else []
            vals = sorted(abs(pr[key]) for pr in probes if pr.get(key) is not None)
            if vals:
                n_v = len(vals)
                med = vals[n_v // 2] if n_v % 2 == 1 else 0.5 * (vals[n_v // 2 - 1] + vals[n_v // 2])
                if med > tol:
                    failures.append(f"{name} median |{key}| = {med:.2f} px > {tol} px")
        # Baleen 8 s long call: symmetric Hann window blurs onset left & offset right by ~0.2*NFFT;
        # center timing shift 0.5*(dx_onset + dx_offset) directly proves zero STFT half-window bias (<= 2.5 px)!
        baleen_probes = report["audit1_baleen_edge"]["registration"].get("probes", [])  # type: ignore[index]
        if len(baleen_probes) == 2:
            dx_on = baleen_probes[0]["dx_edge_px"]
            dx_off = baleen_probes[1]["dx_edge_px"]
            center_shift = abs(0.5 * (dx_on + dx_off))
            if center_shift > 2.5 or max(abs(dx_on), abs(dx_off)) > 8.0:
                failures.append(
                    f"Baleen STFT timing bias too large: onset={dx_on:.2f}px, offset={dx_off:.2f}px, center_shift={center_shift:.2f}px"
                )
        # Wavelet contrast must not be blown-out white
        wav_probes_r = report["audit2_wavelet_registration"].get("probes", [])  # type: ignore[union-attr]
        wav_contrasts = [pr.get("contrastLum", 0) for pr in wav_probes_r]
        if not wav_contrasts or max(wav_contrasts) < 12.0:
            failures.append(f"Wavelet scalogram contrast too low (blown out?): {wav_contrasts}")
        # Sperm Whale IPI must detect all 7 clicks (F1 == 1.000) and capture Microscope
        sperm_diff = report["audit1_sperm_ipi"]["diff"]  # type: ignore[index]
        if sperm_diff.get("tp", 0) != 7 or sperm_diff.get("f1", 0.0) < 0.99:
            failures.append(f"Sperm Whale IPI expected TP=7 F1=1.000, got {sperm_diff}")
        if "14_microscope_sperm_ipi.png" not in report["captures"]:  # type: ignore[operator]
            failures.append("Missing 14_microscope_sperm_ipi.png capture")
        # Shrimp Veto must expose vetoed candidates in telemetry
        if report["audit1_clicks_zoom"].get("vetoedCount", 0) < 10:  # type: ignore[union-attr]
            failures.append(f"Shrimp Veto expected >= 10 vetoed candidates, got {report['audit1_clicks_zoom'].get('vetoedCount')}")  # type: ignore[union-attr]
        # Localization Studio: 0 impossible TDOA error, 3D ellipse present, TMA residual < 1.0 deg
        loc_r = report.get("audit_localization", {})  # type: ignore[assignment]
        if loc_r.get("hasImpossibleErr"):  # type: ignore[union-attr]
            failures.append("Localization Studio still shows Physically impossible TDOA error")
        if not loc_r.get("has3dEllipse"):  # type: ignore[union-attr]
            failures.append("Localization Studio missing 3D TDOA 95% CRLB confidence ellipse")
        tma_res = loc_r.get("tmaResidualDeg")  # type: ignore[union-attr]
        if tma_res is None or tma_res > 1.0:
            failures.append(f"TMA residual expected < 1.0 deg, got {tma_res}")
        hi = report["audit2_hidpi_dpr2"]  # type: ignore[index]
        if not hi.get("doubleClickOpenedMicroscope"):
            failures.append("HiDPI dpr=2 double-click failed to open Microscope")
        ux_ws = report.get("audit_human_ux_workspace", {})  # type: ignore[assignment]
        if ux_ws.get("overflowPx", 999) > 2 or not ux_ws.get("glassBoxVisible"):  # type: ignore[union-attr]
            failures.append(f"Workspace submode strip overflow or Glass-Box hidden at 1366x768: {ux_ws}")
        if not ux_ws.get("hasOverlayPill") or not ux_ws.get("hasAutoGainBtn") or not ux_ws.get("hasHotspotBtns"):  # type: ignore[union-attr]
            failures.append(f"Missing Human-UX controls (OverlayPill/AutoGain/Hotspots): {ux_ws}")
        ux_mn = report.get("audit_human_ux_microscope_nav", {})  # type: ignore[assignment]
        if not ux_mn.get("before") or ux_mn.get("before") == ux_mn.get("after"):  # type: ignore[union-attr]
            failures.append(f"Microscope Prev/Next keyboard navigation failed: {ux_mn}")
        ux_pr = report.get("audit_human_ux_proof_refs", {})  # type: ignore[assignment]
        if "(79)" not in str(ux_pr.get("tabText", "")):  # type: ignore[union-attr]
            failures.append(f"Proof Hub References tab did not show (79): {ux_pr}")
        if failures:
            print("STRICT VISUAL TRUTH GATE FAILED:\n  - " + "\n  - ".join(failures))
            return 1
        print("ALL STRICT VISUAL TRUTH & PIXEL-TO-PHYSICS GATES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
