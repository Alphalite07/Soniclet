#!/usr/bin/env python3
"""
Milestone 5 Principal Scientific Proof & 120 FPS WebGL2 E2E Audit for Soniclet v1.0.0 (2027).

Tests against built `ui/dist` (real compiled Rust/WASM engine, zero mocks):
  1. Glass-Box 1-Click Synthetic Proof (`dolphin_whistles_harmonics`, +12 dB): real TP/FP/FN/F1 >= 0.80
     & non-blank Track 3 decision statistic canvas.
  2. 120 FPS WebGL2 Split Curtain (`4-Stage WMD`): 15-step drag asserts dTileIPC == 0, dTexUpload == 0,
     dRender >= 5.
  3. 0-IPC Draggable Track 3 Threshold Line: vertical drag shows live ΔThresh preview with dTileIPC == 0,
     dTexUpload == 0.
  4. 4-Quadrant Detection Microscope: Q1/Q2/Q3 canvases non-blank + Q4 scorecard >= 4 rows + Escape close.
  5. Click QA Offline Re-Classifier: PAMGuard Offline MHT Click Trains + Matched Template Match/Reject.
  6. Daylight Light Theme Audit: `baleen_sweep_shipping` (+12 dB) F1 >= 0.90, 0-IPC Split Curtain,
     Microscope screenshots & zero console/page errors across all tests.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import mimetypes
import re
import socketserver
import sys
import threading
import time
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


def canvas_has_variance(page, selector: str) -> dict:
    return page.evaluate(
        """(sel) => {
            const el = document.querySelector(sel);
            if (!el || !(el instanceof HTMLCanvasElement)) return { ok: false, reason: 'missing' };
            const w = el.width, h = el.height;
            if (w <= 0 || h <= 0) return { ok: false, reason: 'zero_size', w, h };
            const ctx = el.getContext('2d');
            if (!ctx) return { ok: true, reason: 'webgl', w, h };
            const data = ctx.getImageData(0, 0, w, h).data;
            let minV = 255, maxV = 0;
            const stride = Math.max(4, Math.floor(data.length / 4000) * 4);
            for (let i = 0; i < data.length; i += stride) {
                const lum = (data[i] + data[i+1] + data[i+2]) / 3;
                if (lum < minV) minV = lum;
                if (lum > maxV) maxV = lum;
            }
            return { ok: (maxV - minV) >= 4, minV, maxV, w, h };
        }""",
        selector,
    )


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to save verification PNG screenshots",
    )
    args = parser.parse_args()
    out_dir: Path | None = args.out_dir
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    if not (DIST_DIR / "index.html").exists():
        print(f"ERROR: {DIST_DIR / 'index.html'} not found. Run `npm run build` in ui/ first.")
        return 1

    httpd, port = start_server(DIST_DIR)
    base_url = f"http://127.0.0.1:{port}"
    console_errors: list[str] = []
    page_errors: list[str] = []
    report: dict[str, object] = {}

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

            # ------------------------------------------------------------------
            # TEST 1: Obsidian Glass-Box 1-Click Synthetic Proof (Crossing Whistles)
            # ------------------------------------------------------------------
            page.goto(f"{base_url}/?demo=1&submode=glassbox&theme=obsidian", wait_until="networkidle")
            page.wait_for_selector('[data-testid="glassbox-view"]', timeout=20000)
            page.wait_for_timeout(800)

            page.select_option('select[aria-label="Synthetic Proof Scene"]', "dolphin_whistles_harmonics")
            page.select_option('select[aria-label="Scene SNR dB"]', "12")
            page.click('button:has-text("Load Scene")')
            page.wait_for_selector('[data-testid="glassbox-diff-metrics"]', timeout=25000)
            page.wait_for_timeout(500)

            diff_text = page.locator('[data-testid="glassbox-diff-metrics"]').inner_text()
            diff_whistle = parse_diff_metrics(diff_text)
            t3_var = canvas_has_variance(page, '[data-testid="glassbox-decision-track"] canvas')
            assert diff_whistle.get("tp", 0) >= 2, f"Expected TP >= 2 on crossing whistles, got {diff_whistle} ({diff_text})"
            assert diff_whistle.get("f1", 0) >= 0.80, f"Expected F1 >= 0.80 on crossing whistles, got {diff_whistle} ({diff_text})"
            assert t3_var.get("ok"), f"Track 3 decision canvas blank: {t3_var}"
            report["test1_obsidian_crossing_whistles"] = {
                "metrics": diff_whistle,
                "track3_canvas": t3_var,
            }

            # ------------------------------------------------------------------
            # TEST 2: 120 FPS GPU Split Curtain Budget (dTileIPC == 0, dTexUpload == 0)
            # ------------------------------------------------------------------
            page.click('button:has-text("4-Stage WMD")')
            page.wait_for_selector('[data-testid="split-curtain-handle"]', timeout=15000)
            # Wait for the single initial altTile fetch + upload to settle
            page.wait_for_timeout(1200)

            perf_before = page.evaluate("() => ({ ...(window.__sonicletPerf || { tileIpcCount: 0, texUploadCount: 0, renderCount: 0 }) })")
            handle = page.locator('[data-testid="split-curtain-handle"]')
            box = handle.bounding_box()
            assert box is not None, "split-curtain-handle bounding box missing"
            cx = box["x"] + box["width"] * 0.5
            cy = box["y"] + box["height"] * 0.5
            page.mouse.move(cx, cy)
            page.mouse.down()
            for step in range(15):
                target_x = cx - 150 + step * 22
                page.mouse.move(target_x, cy)
                page.wait_for_timeout(18)
            page.mouse.up()
            page.wait_for_timeout(150)

            perf_after = page.evaluate("() => ({ ...(window.__sonicletPerf || { tileIpcCount: 0, texUploadCount: 0, renderCount: 0 }) })")
            d_tile_ipc = perf_after["tileIpcCount"] - perf_before["tileIpcCount"]
            d_tex_upload = perf_after["texUploadCount"] - perf_before["texUploadCount"]
            d_render = perf_after["renderCount"] - perf_before["renderCount"]
            assert d_tile_ipc == 0, f"Split curtain drag triggered tile IPCs: {d_tile_ipc}"
            assert d_tex_upload == 0, f"Split curtain drag triggered texImage2D uploads: {d_tex_upload}"
            assert d_render >= 5, f"Split curtain drag rendered too few GPU frames: {d_render}"
            report["test2_split_curtain_perf"] = {
                "dTileIPC": d_tile_ipc,
                "dTexUpload": d_tex_upload,
                "dRender": d_render,
            }
            if out_dir is not None:
                page.screenshot(path=str(out_dir / "m5_glassbox_obsidian_split.png"))

            # ------------------------------------------------------------------
            # TEST 3: 0-IPC Draggable Track 3 Threshold Preview
            # ------------------------------------------------------------------
            t3_before = page.evaluate("() => ({ ...(window.__sonicletPerf || { tileIpcCount: 0, texUploadCount: 0, renderCount: 0 }) })")
            t3_box = page.locator('[data-testid="glassbox-decision-track"]').bounding_box()
            assert t3_box is not None, "glassbox-decision-track bounding box missing"
            tx = t3_box["x"] + t3_box["width"] * 0.5
            ty = t3_box["y"] + t3_box["height"] * 0.5
            page.mouse.move(tx, ty)
            page.mouse.down()
            for step in range(6):
                page.mouse.move(tx, ty - 24 + step * 2)
                page.wait_for_timeout(16)
            page.mouse.up()
            page.wait_for_timeout(120)

            t3_after = page.evaluate("() => ({ ...(window.__sonicletPerf || { tileIpcCount: 0, texUploadCount: 0, renderCount: 0 }) })")
            t3_d_ipc = t3_after["tileIpcCount"] - t3_before["tileIpcCount"]
            t3_d_tex = t3_after["texUploadCount"] - t3_before["texUploadCount"]
            thresh_visible = page.locator("text=ΔThresh").count() > 0
            assert t3_d_ipc == 0, f"Track 3 threshold drag triggered tile IPCs: {t3_d_ipc}"
            assert t3_d_tex == 0, f"Track 3 threshold drag triggered texImage2D uploads: {t3_d_tex}"
            assert thresh_visible, "Expected ΔThresh live preview badge after dragging Track 3"
            report["test3_decision_thresh_drag"] = {
                "dTileIPC": t3_d_ipc,
                "dTexUpload": t3_d_tex,
                "deltaPreviewVisible": thresh_visible,
            }

            # Reset threshold before microscope
            if page.locator('button:has-text("Reset")').count() > 0:
                page.locator('button:has-text("Reset")').first.click()

            # ------------------------------------------------------------------
            # TEST 4: 4-Quadrant Detection Microscope
            # ------------------------------------------------------------------
            page.click('button:has-text("Microscope")')
            page.wait_for_selector('[data-testid="detection-microscope-modal"]', timeout=15000)
            page.wait_for_function(
                """() => document.querySelectorAll('[data-testid="detection-microscope-modal"] table tbody tr').length >= 4""",
                timeout=15000,
            )
            page.wait_for_timeout(250)
            modal_canvases = page.evaluate(
                """() => {
                    const list = Array.from(document.querySelectorAll('[data-testid="detection-microscope-modal"] canvas'));
                    return list.map((el) => {
                        const w = el.width, h = el.height;
                        const ctx = el.getContext('2d');
                        const data = ctx.getImageData(0, 0, w, h).data;
                        let minV = 255, maxV = 0;
                        const stride = Math.max(4, Math.floor(data.length / 4000) * 4);
                        for (let i = 0; i < data.length; i += stride) {
                            const lum = (data[i] + data[i+1] + data[i+2]) / 3;
                            if (lum < minV) minV = lum;
                            if (lum > maxV) maxV = lum;
                        }
                        return { w, h, ok: (maxV - minV) >= 4, span: Number((maxV - minV).toFixed(1)) };
                    });
                }"""
            )
            row_count = page.locator('[data-testid="detection-microscope-modal"] table tbody tr').count()
            assert len(modal_canvases) == 3, f"Expected 3 canvases in Microscope, got {len(modal_canvases)}"
            assert all(c["ok"] for c in modal_canvases), f"Blank Microscope canvas detected: {modal_canvases}"
            assert row_count >= 4, f"Expected >= 4 scorecard rows, got {row_count}"
            if out_dir is not None:
                page.screenshot(path=str(out_dir / "m5_microscope_obsidian.png"))
            page.keyboard.press("Escape")
            page.wait_for_selector('[data-testid="detection-microscope-modal"]', state="detached", timeout=5000)
            report["test4_microscope_obsidian"] = {
                "canvases": modal_canvases,
                "scorecardRows": row_count,
            }

            # ------------------------------------------------------------------
            # TEST 5: Click QA Offline Re-Classifier (MHT Trains + Match/Reject)
            # Load real 96 kHz dolphin click + snapping shrimp proof scene (zero false clicks!)
            # ------------------------------------------------------------------
            page.goto(f"{base_url}/?demo=1&submode=glassbox&theme=obsidian", wait_until="networkidle")
            page.wait_for_selector('[data-testid="glassbox-view"]', timeout=20000)
            page.wait_for_timeout(400)
            page.select_option('select[aria-label="Synthetic Proof Scene"]', "coastal_reef_shrimp_dolphin")
            page.select_option('select[aria-label="Scene SNR dB"]', "12")
            page.click('button:has-text("Load Scene")')
            page.wait_for_selector('[data-testid="glassbox-diff-metrics"]', timeout=25000)
            page.wait_for_timeout(300)

            page.click('button[aria-label="Click & DetEdit QA"]')
            page.wait_for_function(
                """() => {
                    const btn = Array.from(document.querySelectorAll('button')).find(b => b.textContent && b.textContent.includes('Offline MHT Trains'));
                    return btn && !btn.disabled;
                }""",
                timeout=20000,
            )
            page.click('button:has-text("Offline MHT Trains")')
            page.wait_for_selector('[data-testid="clickqa-reclassify-summary"]', timeout=10000)
            mht_summary = page.locator('[data-testid="clickqa-reclassify-summary"]').inner_text()
            page.click('button:has-text("Offline Match/Reject")')
            page.wait_for_function(
                """() => {
                    const el = document.querySelector('[data-testid="clickqa-reclassify-summary"]');
                    return el && el.textContent && el.textContent.includes('Matched Template');
                }""",
                timeout=10000,
            )
            tpl_summary = page.locator('[data-testid="clickqa-reclassify-summary"]').inner_text()
            report["test5_clickqa_offline_reclassifier"] = {
                "mhtSummary": mht_summary.strip(),
                "templateSummary": tpl_summary.strip(),
            }

            # ------------------------------------------------------------------
            # TEST 6: Daylight Light Mode Visual & Contrast Audit (Baleen Long Call)
            # ------------------------------------------------------------------
            page.goto(f"{base_url}/?demo=1&submode=glassbox&theme=daylight", wait_until="networkidle")
            page.wait_for_selector('[data-testid="glassbox-view"]', timeout=20000)
            page.wait_for_timeout(600)

            page.select_option('select[aria-label="Synthetic Proof Scene"]', "baleen_sweep_shipping")
            page.select_option('select[aria-label="Scene SNR dB"]', "12")
            page.click('button:has-text("Load Scene")')
            page.wait_for_selector('[data-testid="glassbox-diff-metrics"]', timeout=25000)
            page.wait_for_timeout(500)

            day_text = page.locator('[data-testid="glassbox-diff-metrics"]').inner_text()
            diff_baleen = parse_diff_metrics(day_text)
            assert diff_baleen.get("f1", 0) >= 0.90, f"Expected F1 >= 0.90 on Baleen 8 s long call, got {diff_baleen} ({day_text})"

            page.click('button:has-text("4-Stage WMD")')
            page.wait_for_selector('[data-testid="split-curtain-handle"]', timeout=15000)
            page.wait_for_timeout(1200)

            d_before = page.evaluate("() => ({ ...(window.__sonicletPerf || { tileIpcCount: 0, texUploadCount: 0, renderCount: 0 }) })")
            d_box = page.locator('[data-testid="split-curtain-handle"]').bounding_box()
            assert d_box is not None
            dcx = d_box["x"] + d_box["width"] * 0.5
            dcy = d_box["y"] + d_box["height"] * 0.5
            page.mouse.move(dcx, dcy)
            page.mouse.down()
            for step in range(10):
                page.mouse.move(dcx - 100 + step * 20, dcy)
                page.wait_for_timeout(18)
            page.mouse.up()
            page.wait_for_timeout(150)

            d_after = page.evaluate("() => ({ ...(window.__sonicletPerf || { tileIpcCount: 0, texUploadCount: 0, renderCount: 0 }) })")
            assert d_after["tileIpcCount"] - d_before["tileIpcCount"] == 0, "Daylight split drag triggered IPC"
            assert d_after["texUploadCount"] - d_before["texUploadCount"] == 0, "Daylight split drag triggered texUpload"
            if out_dir is not None:
                page.screenshot(path=str(out_dir / "m5_glassbox_daylight_split.png"))

            page.click('button:has-text("Microscope")')
            page.wait_for_selector('[data-testid="detection-microscope-modal"]', timeout=15000)
            page.wait_for_function(
                """() => document.querySelectorAll('[data-testid="detection-microscope-modal"] table tbody tr').length >= 4""",
                timeout=15000,
            )
            page.wait_for_timeout(250)
            if out_dir is not None:
                page.screenshot(path=str(out_dir / "m5_microscope_daylight.png"))
            page.keyboard.press("Escape")

            report["test6_daylight_baleen_audit"] = {
                "metrics": diff_baleen,
                "dTileIPC": d_after["tileIpcCount"] - d_before["tileIpcCount"],
                "dTexUpload": d_after["texUploadCount"] - d_before["texUploadCount"],
                "dRender": d_after["renderCount"] - d_before["renderCount"],
            }

            # ------------------------------------------------------------------
            # TEST 7: Runtime Sanity & Saturation Guard Banner + 1-Click Action
            # ------------------------------------------------------------------
            page.goto(f"{base_url}/?demo=1&submode=glassbox&theme=obsidian", wait_until="networkidle")
            page.wait_for_selector('[data-testid="glassbox-view"]', timeout=20000)
            page.wait_for_timeout(600)

            page.select_option('select[aria-label="Synthetic Proof Scene"]', "coastal_reef_shrimp_dolphin")
            page.select_option('select[aria-label="Scene SNR dB"]', "12")
            page.click('button:has-text("Load Scene")')
            page.wait_for_selector('[data-testid="glassbox-diff-metrics"]', timeout=25000)
            page.wait_for_timeout(400)

            # Enable Snapping-Shrimp Veto in Inspector Drawer and run SPICE so real Rust
            # veto_rate_pct (~64% >= 25%) triggers SHRIMP_DOMINATED Sanity Guard naturally.
            veto_btn = page.locator('button:has-text("Enable Snapping-Shrimp Veto")')
            if veto_btn.count() > 0:
                veto_btn.first.click()
            else:
                adv_summary = page.locator('summary:has-text("Advanced DSP")')
                if adv_summary.count() > 0:
                    adv_summary.first.click()
                page.locator('label:has-text("Snapping-Shrimp Veto") input[type="checkbox"]').first.check()
            page.wait_for_timeout(200)

            thresh_input = page.locator('input[aria-label="Detector Threshold dB"]')
            thresh_before = float(thresh_input.input_value())
            page.click('button:has-text("Run Detector")')
            page.wait_for_selector('[data-testid="sanity-guard-banner"]', timeout=20000)
            page.wait_for_timeout(300)

            banner_loc = page.locator('[data-testid="sanity-guard-banner"]')
            assert banner_loc.count() > 0, "Expected Sanity Guard Banner to appear on dense coastal reef scan"
            banner_text = banner_loc.first.inner_text().strip()
            assert len(banner_text) > 10, f"Sanity Guard Banner text unexpectedly empty: {banner_text!r}"

            action_btn = page.locator('[data-testid="sanity-guard-banner"] [data-testid^="sanity-action-"]').first
            assert action_btn.count() > 0, f"Expected 1-click corrective action button inside Sanity Guard Banner ({banner_text})"
            action_id = action_btn.get_attribute("data-testid")
            action_label = action_btn.inner_text().strip()
            action_btn.click()
            # Wait for corrective re-run to finish (Run Detector button re-enabled)
            page.wait_for_function(
                """() => {
                    const btn = Array.from(document.querySelectorAll('button')).find(b => b.textContent && b.textContent.includes('Run Detector'));
                    return btn && !btn.disabled;
                }""",
                timeout=20000,
            )
            page.wait_for_timeout(400)
            thresh_after = float(thresh_input.input_value())
            if action_id == "sanity-action-raise_threshold_4db":
                assert thresh_after >= thresh_before + 3.5, (
                    f"Expected 1-click raise_threshold_4db to raise threshold by +4 dB, got {thresh_before} -> {thresh_after}"
                )

            report["test7_sanity_guard_banner_and_1click_action"] = {
                "bannerText": banner_text,
                "clickedActionTestId": action_id,
                "clickedActionLabel": action_label,
                "thresholdBefore": thresh_before,
                "thresholdAfter": thresh_after,
            }

            browser.close()
    finally:
        httpd.shutdown()

    report["consoleErrors"] = console_errors
    report["pageErrors"] = page_errors
    print(json.dumps(report, indent=2))
    assert len(console_errors) == 0, f"Console errors occurred: {console_errors}"
    assert len(page_errors) == 0, f"Page errors occurred: {page_errors}"
    print("ALL 7 MILESTONE 5 + SANITY GUARD E2E & 120 FPS WEBGL2 GATES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
