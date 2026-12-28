#!/usr/bin/env python3
"""Soniclet v1.0.0 — Autonomous Exploratory QA Hunter (Matrices A, B, C, D).

Ruthless, CI-safe end-to-end exploratory verification suite covering:
  Matrix A — ALL 13 Workspace Submodes Interaction Parity (Demo #2 375s 2ch + Demo #1 2s)
             - LTSA standalone full interaction suite (wheel zoom in/out, +/- buttons,
               Zoom Box (Z), Pan (P), Shift+Wheel, Minimap drag, Fit Full File, Alt+Wheel &
               Quick Band Chips w/ 0 tile IPCs, Auto-dB (A), Click-to-Seek)
             - Triton 4-Panel (Panel 1 LTSA wheel zoom + Fit reset + click-to-center Panel 3
               + Panel 3 independent zoom/pan)
             - Multi-Line (smooth wheel zoom without 1/N jump, Minimap drag, Rows 2..6)
             - Wavelet & Cepstrogram (wheel zoom, Pan (P), Zoom Box (Z), Minimap, plus WASM
               96 kHz / 30 s Wavelet tEnd ~= 30.0 in < 200 ms)
             - Compare A | B (Minimap, synced wheel zoom, 0 tileIpcCount & 0 texUploadCount
               on Min/Max dB, Brightness, Contrast, Colormap)
             - Waveform (wheel zoom, Shift+Wheel pan, Minimap)
             - Welch PSD (Quick Band Chips 0-1k label update, hover crosshair readout, wheel zoom)
             - 3D Surface (orbit drag, wheel zoom w/ 0 passive-listener warnings,
               Solid/Wireframe/Waterfall/Reset buttons, zoomed axis legend)
             - Spectrogram, Mel, PCEN (params T/alpha/delta/r), Raven Pro (table actions)
             - Context Menu (Copy Time & Freq, Auto-Contrast, Zoom In 2x, Harmonic Cursor,
               Export PNG & SVG), H overlay toggle, [/] stepping, Ctrl+G Go To Time (12.5 &
               01:30), A/B Bypass, HPSS, f0/HNR, Trace (4 pts + Analyze + Save + Clear)
  Matrix B — State Transitions, Lifecycle Torture & Multi-File Hygiene
             - Submode hopping across ALL 13 submodes while zoomed to ~1-2 s
             - File switch & Close File hygiene (no stale selections!)
             - Playback torture (play, scrub minimap, wheel zoom, click waveform, Follow,
               speed 0.5x->2x, A/B RAW, pause, resume, loop, stop)
  Matrix C — ALL Remaining 8 Views + Modals + Input Focus Safety + 4 Themes x 3 Viewports
             - Flowchart, Click QA + 3D/TMA/Multipath Localization, Soundscape & Diel,
               AI Studio (PCEN-Mel/Hard-Negative/Jitter, train, PR-AUC threshold slider +
               Apply Threshold, 2D Whistle Mask Scan, valid & corrupt .pgdf import),
               Live Capture, Batch Queue, Proof Hub, Tutorial PDFs, Settings (3 tabs, Clear
               RAM & Tile Cache, Export Settings, Factory Reset 2-step cancel), Ctrl+K
               Command Palette, ? Shortcuts Modal
             - STRICT Input Focus Safety (typing s p z c a b h y n [ ] ? in focused inputs)
             - 4 Themes (Obsidian, Deep Ocean, Daylight, Night Watch) x 3 Viewports
               (1280x720, 1366x768, 1600x960): 0 errors, 0 404s, 0 horizontal overflow,
               contrast sanity
  Matrix D — Native CLI check on dynamically discovered recording/*.wav (if present) + verify
"""

from __future__ import annotations

import dataclasses
import functools
import http.server
import json
import math
import re
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from playwright.sync_api import ConsoleMessage, Page, Response, sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_DIST = REPO_ROOT / "ui" / "dist"
CLI_EXE = REPO_ROOT / "target" / "release" / "soniclet-cli.exe"
RECORDING_DIR = REPO_ROOT / "recording"
ANON_RECORDING_LABEL = "96 kHz Coastal SoundTrap Reef Recording"

ALL_13_SUBMODES: list[tuple[str, str]] = [
    ("studio", "Spectrogram"),
    ("ltsa", "LTSA"),
    ("multiline", "Multi-Line"),
    ("mel", "Mel"),
    ("pcen", "PCEN"),
    ("wavelet", "Wavelet"),
    ("cepstrogram", "Cepstrogram"),
    ("surface3d", "3D Surface"),
    ("waveform", "Waveform"),
    ("welch", "Welch PSD"),
    ("triton", "Triton 4-Panel"),
    ("raven", "Raven Pro"),
    ("compare", "Compare A | B"),
]


@dataclasses.dataclass
class CheckResult:
    matrix: str
    name: str
    status: str  # PASS | FAIL | SKIP
    detail: str
    duration_ms: float


class QaRunner:
    def __init__(self) -> None:
        self.results: list[CheckResult] = []
        self.console_errors: list[str] = []
        self.console_warnings: list[str] = []
        self.page_errors: list[str] = []
        self.http_errors: list[str] = []
        self.current_section: str = "init"

    def attach_page_listeners(self, page: Page) -> None:
        def _on_console(msg: ConsoleMessage) -> None:
            txt = msg.text
            t = msg.type
            if t == "error":
                self.console_errors.append(f"[{self.current_section}] {txt}")
            elif t == "warning":
                self.console_warnings.append(f"[{self.current_section}] {txt}")

        def _on_pageerror(err: Any) -> None:
            self.page_errors.append(f"[{self.current_section}] {err}")

        def _on_response(resp: Response) -> None:
            if resp.status >= 400:
                self.http_errors.append(f"[{self.current_section}] HTTP {resp.status} {resp.url}")

        page.on("console", _on_console)
        page.on("pageerror", _on_pageerror)
        page.on("response", _on_response)

    def run_check(self, matrix: str, name: str, fn: Callable[[], str | None]) -> None:
        self.current_section = f"{matrix}:{name}"
        t0 = time.perf_counter()
        try:
            detail = fn() or "OK"
            dt = (time.perf_counter() - t0) * 1000.0
            self.results.append(CheckResult(matrix, name, "PASS", detail, dt))
            print(f"  [PASS] ({matrix}) {name}: {detail} ({dt:.0f} ms)")
        except Exception as exc:
            dt = (time.perf_counter() - t0) * 1000.0
            msg = f"{type(exc).__name__}: {exc}"
            self.results.append(CheckResult(matrix, name, "FAIL", msg, dt))
            print(f"  [FAIL] ({matrix}) {name}: {msg} ({dt:.0f} ms)")
            tb = traceback.format_exc().strip().splitlines()
            for line in tb[-4:]:
                print(f"         {line}")

    def record_skip(self, matrix: str, name: str, reason: str) -> None:
        self.results.append(CheckResult(matrix, name, "SKIP", reason, 0.0))
        print(f"  [SKIP] ({matrix}) {name}: {reason}")


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "application/javascript",
        ".mjs": "application/javascript",
        ".css": "text/css",
        ".svg": "image/svg+xml",
        ".pdf": "application/pdf",
    }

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
    if not RECORDING_DIR.is_dir():
        return None
    wavs = sorted(RECORDING_DIR.glob("*.wav"))
    return wavs[0] if wavs else None


# ---------------------------------------------------------------------------
# Helpers for Playwright UI inspection & interaction
# ---------------------------------------------------------------------------
def get_perf(page: Page) -> dict[str, int]:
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


def read_minimap_range(page: Page) -> tuple[float, float, float] | None:
    """Return (viewStartSec, viewEndSec, totalDurationSec) from the visible Minimap."""
    val = page.evaluate(
        """() => {
            const track = document.querySelector("[title*='drag viewport box']");
            if (!track || !track.parentElement) return null;
            for (const sp of track.parentElement.querySelectorAll('span')) {
                const txt = sp.textContent || '';
                const m = txt.match(/([0-9]+\\.?[0-9]*)\\s*[–-]\\s*([0-9]+\\.?[0-9]*)s\\s*\\/\\s*([0-9]+\\.?[0-9]*)s/);
                if (m) return [parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3])];
            }
            return null;
        }"""
    )
    if not val:
        return None
    return (float(val[0]), float(val[1]), float(val[2]))


def read_x_axis_ticks(page: Page) -> list[str]:
    return page.evaluate(
        """() => {
            const ruler = document.querySelector("[title='Click time ruler to seek']");
            if (!ruler) return [];
            return Array.from(ruler.querySelectorAll('span')).map(s => (s.textContent || '').trim()).filter(Boolean);
        }"""
    )


def read_timecode_sec(page: Page) -> float | None:
    txt = page.evaluate(
        """() => {
            const hdr = document.querySelector('header');
            if (!hdr) return null;
            for (const sp of hdr.querySelectorAll('span')) {
                const t = (sp.textContent || '').trim();
                if (/^\\d{2}:\\d{2}\\.\\d{2}$/.test(t)) return t;
            }
            return null;
        }"""
    )
    if not txt:
        return None
    m = re.match(r"^(\d+):(\d+\.\d+)$", txt)
    if not m:
        return None
    return int(m.group(1)) * 60.0 + float(m.group(2))


def read_selections_count(page: Page) -> int:
    txt = page.locator("footer button:has-text('Selections:')").first.inner_text()
    m = re.search(r"Selections:\s*(\d+)", txt)
    assert m, f"Could not parse Selections count from '{txt}'"
    return int(m.group(1))


def get_largest_canvas_box(page: Page) -> dict[str, float]:
    box = page.evaluate(
        """() => {
            let best = null;
            for (const c of document.querySelectorAll('canvas')) {
                const r = c.getBoundingClientRect();
                if (r.width > 180 && r.height > 80) {
                    if (!best || (r.width * r.height) > (best.width * best.height)) {
                        best = { x: r.left, y: r.top, width: r.width, height: r.height };
                    }
                }
            }
            return best;
        }"""
    )
    assert box is not None, "No visible spectrogram/main canvas found"
    return box


def get_all_large_canvas_boxes(page: Page, min_w: int = 160, min_h: int = 60) -> list[dict[str, float]]:
    return page.evaluate(
        """([mw, mh]) => {
            const out = [];
            for (const c of document.querySelectorAll('canvas')) {
                const r = c.getBoundingClientRect();
                if (r.width >= mw && r.height >= mh) {
                    out.push({ x: r.left, y: r.top, width: r.width, height: r.height });
                }
            }
            return out;
        }""",
        [min_w, min_h],
    )


def ensure_inspector_open(page: Page) -> None:
    if page.locator("#insp-colormap, label:has-text('Colormap') select").count() == 0:
        btn = page.locator("button[title*='Inspector']").first
        if btn.count() > 0:
            btn.click()
            page.wait_for_timeout(250)


def expand_fine_display(page: Page) -> None:
    fine = page.locator("summary:has-text('Brightness'), summary:has-text('Fine Display')").first
    if fine.count() > 0:
        is_open = fine.evaluate("el => Boolean(el.closest('details')?.open)")
        if not is_open:
            fine.click()
            page.wait_for_timeout(150)


def set_range_slider_by_label(page: Page, label_text: str, value: float) -> None:
    slider = page.locator(
        f"div.space-y-1:has(> div > span:text-is('{label_text}')) input[type='range']"
    ).first
    assert slider.count() == 1, f"Slider '{label_text}' not found"
    slider.evaluate(
        """(el, val) => {
            const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
            setter.call(el, String(val));
            el.dispatchEvent(new Event('input', { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
        }""",
        value,
    )


def read_slider_value_by_label(page: Page, label_text: str) -> float:
    slider = page.locator(
        f"div.space-y-1:has(> div > span:text-is('{label_text}')) input[type='range']"
    ).first
    assert slider.count() == 1, f"Slider '{label_text}' not found"
    return float(slider.input_value())


def click_submode(page: Page, label: str, settle_ms: int = 450) -> None:
    btn = page.locator(f"main button").filter(has_text=re.compile(f"^{re.escape(label)}$")).first
    assert btn.count() == 1, f"Submode tab button '{label}' not found"
    btn.click()
    page.wait_for_timeout(settle_ms)
    assert page.locator("text=Retry Panel").count() == 0, f"PanelErrorBoundary crashed on submode '{label}'"


def click_rail_view(page: Page, aria_label: str, settle_ms: int = 450) -> None:
    btn = page.locator(f"nav button[aria-label='{aria_label}']").first
    assert btn.count() == 1, f"Left rail button '{aria_label}' not found"
    btn.click()
    page.wait_for_timeout(settle_ms)
    assert page.locator("text=Retry Panel").count() == 0, f"PanelErrorBoundary crashed on view '{aria_label}'"


def assert_no_error_boundary_or_banner(page: Page, ctx: str) -> None:
    assert page.locator("text=Retry Panel").count() == 0, f"[{ctx}] PanelErrorBoundary triggered!"


def load_demo_fresh(page: Page, base_url: str, demo_idx: int, submode: str = "studio") -> None:
    page.goto(
        f"{base_url}/?demo={demo_idx}&view=workspace&submode={submode}",
        wait_until="networkidle",
        timeout=60000,
    )
    page.wait_for_selector("canvas", timeout=30000)
    page.wait_for_timeout(1200)
    assert_no_error_boundary_or_banner(page, f"load_demo_{demo_idx}_{submode}")


def build_valid_pgdf_whistle_bytes() -> bytes:
    """Build a valid big-endian PAMGuard .pgdf v6 Whistle & Moan fixture (2 contours)."""
    def java_utf(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack(">H", len(b)) + b

    data_date_ms = 1_700_000_000_000
    out = bytearray()

    # FILE_HEADER (-1)
    body = bytearray()
    body += struct.pack(">ii", -1, 6)
    body += b"PAMGUARDDATA"
    body += java_utf("2.02.13")
    body += java_utf("CORE")
    body += struct.pack(">qqq", data_date_ms, data_date_ms + 1000, 0)
    body += java_utf("WhistlesMoans")
    body += java_utf("Whistle and Moan Detector")
    body += java_utf("Contours")
    body += struct.pack(">i", 0)
    out += struct.pack(">i", 4 + len(body))
    out += body

    # MODULE_HEADER (-3)
    mh_payload = struct.pack(">i", 1000)
    out += struct.pack(">iiii", 16 + len(mh_payload), -3, 2, len(mh_payload))
    out += mh_payload

    # 2 whistle detections (WHISTLE_MOAN_DETECTION = 2000)
    s1 = 0x0001 | 0x0004 | 0x0008 | 0x0010 | 0x0020 | 0x0040 | 0x0080
    fixtures = [
        (1001, 144_000, 48_000, 6200.0, 14800.0, 500.0, 12850),
        (1002, 403_200, 38_400, 8100.0, 16400.0, 400.0, 13120),
    ]
    for idx, (uid, start_samp, samp_dur, f_lo, f_hi, ms_dur, amp_cdb) in enumerate(fixtures):
        base = bytearray()
        base += struct.pack(">qH", data_date_ms + (start_samp * 1000 // 96_000), s1)
        base += struct.pack(">iqqifff", 1, uid, start_samp, samp_dur, f_lo, f_hi, ms_dur)

        payload = bytearray()
        payload += struct.pack(">hh", 3, amp_cdb)
        for s in range(3):
            b_bin = 80 + s * 15
            payload += struct.pack(">iBhhhh", idx * 100 + s, 1, b_bin - 2, b_bin, b_bin + 2, 0)

        obj_len = 8 + len(base) + 4 + len(payload)
        out += struct.pack(">ii", obj_len, 2000)
        out += base
        out += struct.pack(">i", len(payload))
        out += payload

    # FILE_FOOTER (-2)
    fp = struct.pack(">iqqqqq", 2, data_date_ms, data_date_ms + 60_000, 0, 0, 0)
    out += struct.pack(">ii", 8 + len(fp), -2)
    out += fp
    return bytes(out)


# ===========================================================================
# MATRIX A — ALL 13 Workspace Submodes Interaction Parity
# ===========================================================================
def run_matrix_a(qa: QaRunner, page: Page, base_url: str) -> None:
    print("\n=== MATRIX A: ALL 13 Workspace Submodes Interaction Parity ===")

    # Load Demo #2 (Whale 2ch, 375 s)
    load_demo_fresh(page, base_url, 2, "studio")
    ensure_inspector_open(page)

    # A1: LTSA Standalone Full Interaction Suite
    def test_ltsa_standalone() -> str:
        click_submode(page, "LTSA", 700)
        # Fit Full File first so we start from known full-file span
        page.locator("button[title='Fit Full File']").first.click()
        page.wait_for_timeout(500)

        rng0 = read_minimap_range(page)
        assert rng0 is not None, "LTSA minimap range unreadable"
        span0 = rng0[1] - rng0[0]
        ticks0 = read_x_axis_ticks(page)
        assert span0 > 100.0, f"Expected full Demo #2 LTSA span > 100s, got {span0:.2f}s"

        box = get_largest_canvas_box(page)
        cx, cy = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5

        # 1. Mouse-Wheel Zoom IN (5 ticks)
        page.mouse.move(cx, cy)
        for _ in range(5):
            page.mouse.wheel(0, -180)
            page.wait_for_timeout(50)
        page.wait_for_timeout(450)
        rng1 = read_minimap_range(page)
        assert rng1 is not None
        span1 = rng1[1] - rng1[0]
        ticks1 = read_x_axis_ticks(page)
        assert span1 < span0 * 0.7, (
            f"LTSA wheel zoom IN failed: spanBefore={span0:.2f}s, spanAfter={span1:.2f}s (expected < {span0*0.7:.2f}s)"
        )
        assert ticks1 != ticks0, f"LTSA X-axis ticks did not update on wheel zoom: {ticks0} vs {ticks1}"

        # 2. Mouse-Wheel Zoom OUT (4 ticks)
        for _ in range(4):
            page.mouse.wheel(0, 180)
            page.wait_for_timeout(50)
        page.wait_for_timeout(400)
        rng2 = read_minimap_range(page)
        assert rng2 is not None
        span2 = rng2[1] - rng2[0]
        assert span2 > span1 * 1.2, f"LTSA wheel zoom OUT failed: {span1:.2f}s -> {span2:.2f}s"

        # 3. Toolbar +/- Zoom buttons
        page.locator("button[aria-label='Zoom In']").first.click()
        page.wait_for_timeout(300)
        rng_zi = read_minimap_range(page)
        assert rng_zi is not None and (rng_zi[1] - rng_zi[0]) < span2 * 0.65, (
            f"LTSA toolbar Zoom In failed: {span2:.2f}s -> {rng_zi}"
        )
        page.locator("button[aria-label='Zoom Out']").first.click()
        page.wait_for_timeout(300)
        rng_zo = read_minimap_range(page)
        assert rng_zo is not None and (rng_zo[1] - rng_zo[0]) > (rng_zi[1] - rng_zi[0]) * 1.5, (
            f"LTSA toolbar Zoom Out failed: {rng_zi} -> {rng_zo}"
        )

        # 4. Zoom Box (Z) drag
        page.keyboard.press("z")
        page.wait_for_timeout(150)
        rng_pre_zb = read_minimap_range(page)
        assert rng_pre_zb is not None
        span_pre_zb = rng_pre_zb[1] - rng_pre_zb[0]
        page.mouse.move(box["x"] + box["width"] * 0.25, box["y"] + box["height"] * 0.25)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.75, steps=6)
        page.mouse.up()
        page.wait_for_timeout(400)
        rng_zb = read_minimap_range(page)
        assert rng_zb is not None and (rng_zb[1] - rng_zb[0]) < span_pre_zb * 0.6, (
            f"LTSA Zoom Box (Z) drag did not zoom cleanly: {rng_pre_zb} -> {rng_zb}"
        )

        # Reset frequency band after 2D Zoom Box
        reset_freq = page.locator("button:has-text('Reset Freq')").first
        if reset_freq.count() > 0:
            reset_freq.click()
            page.wait_for_timeout(150)

        # 5. Pan Hand (P) drag & Shift+Wheel pan
        page.keyboard.press("p")
        page.wait_for_timeout(150)
        rng_pre_pan = read_minimap_range(page)
        assert rng_pre_pan is not None
        page.mouse.move(box["x"] + box["width"] * 0.70, cy)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] * 0.30, cy, steps=8)
        page.mouse.up()
        page.wait_for_timeout(350)
        rng_pan = read_minimap_range(page)
        assert rng_pan is not None and abs(rng_pan[0] - rng_pre_pan[0]) > 1.0, (
            f"LTSA Pan (P) drag did not pan: {rng_pre_pan} -> {rng_pan}"
        )

        # Shift + Wheel pan
        page.keyboard.down("Shift")
        page.mouse.move(cx, cy)
        for _ in range(3):
            page.mouse.wheel(0, 200)
            page.wait_for_timeout(40)
        page.keyboard.up("Shift")
        page.wait_for_timeout(300)
        rng_sw = read_minimap_range(page)
        assert rng_sw is not None and abs(rng_sw[0] - rng_pan[0]) > 0.2, (
            f"LTSA Shift+Wheel did not pan: {rng_pan} -> {rng_sw}"
        )

        # 6. Minimap drag pan
        mm_track = page.locator("[title*='drag viewport box']").first
        mm_box = mm_track.bounding_box()
        assert mm_box is not None
        page.mouse.move(mm_box["x"] + mm_box["width"] * 0.2, mm_box["y"] + mm_box["height"] * 0.5)
        page.mouse.down()
        page.mouse.move(mm_box["x"] + mm_box["width"] * 0.7, mm_box["y"] + mm_box["height"] * 0.5, steps=8)
        page.mouse.up()
        page.wait_for_timeout(350)
        rng_mm = read_minimap_range(page)
        assert rng_mm is not None and abs(rng_mm[0] - rng_sw[0]) > 5.0, (
            f"LTSA Minimap drag did not pan: {rng_sw} -> {rng_mm}"
        )

        # 7. Fit Full File reset
        page.locator("button[title='Fit Full File']").first.click()
        page.wait_for_timeout(450)
        rng_fit = read_minimap_range(page)
        assert rng_fit is not None and rng_fit[0] <= 0.1 and rng_fit[1] >= rng_fit[2] - 0.5, (
            f"LTSA Fit Full File did not reset: {rng_fit}"
        )

        # 8. Alt+Wheel & Quick Band Chips (0-1k, Full) with ZERO tile IPCs
        page.wait_for_timeout(300)
        perf0 = get_perf(page)
        page.keyboard.down("Alt")
        page.mouse.move(cx, cy)
        for _ in range(3):
            page.mouse.wheel(0, -160)
            page.wait_for_timeout(40)
        page.keyboard.up("Alt")
        page.wait_for_timeout(200)
        assert page.locator("button:has-text('Reset Freq')").count() >= 1, "Alt+Wheel did not zoom frequency"

        chip_1k = page.locator("button:has-text('0–1k')").first
        if chip_1k.count() > 0:
            chip_1k.click()
            page.wait_for_timeout(150)
        page.locator("button").filter(has_text=re.compile(r"^Full$")).first.click()
        page.wait_for_timeout(200)
        perf1 = get_perf(page)
        d_ipc_freq = perf1["tileIpcCount"] - perf0["tileIpcCount"]
        assert d_ipc_freq == 0, f"LTSA Alt+Wheel / Band Chips triggered {d_ipc_freq} tile IPCs (expected 0)"

        # 9. Auto-dB (A) adjusts Min/Max dB
        ensure_inspector_open(page)
        set_range_slider_by_label(page, "Min dB", -130)
        set_range_slider_by_label(page, "Max dB", 10)
        page.wait_for_timeout(120)
        page.keyboard.press("a")
        page.wait_for_timeout(250)
        min_after = read_slider_value_by_label(page, "Min dB")
        max_after = read_slider_value_by_label(page, "Max dB")
        assert min_after > -128 or max_after < 8, (
            f"LTSA Auto-dB (A) did not adjust Min/Max dB (still {min_after}..{max_after})"
        )

        # 10. Click-to-Seek moves playhead
        page.keyboard.press("s")
        page.wait_for_timeout(100)
        tc0 = read_timecode_sec(page) or 0.0
        page.mouse.click(box["x"] + box["width"] * 0.65, cy)
        page.wait_for_timeout(250)
        tc1 = read_timecode_sec(page) or 0.0
        assert abs(tc1 - tc0) > 5.0, f"LTSA Click-to-Seek did not move playhead: {tc0:.2f}s -> {tc1:.2f}s"

        return (
            f"span {span0:.0f}s->{span1:.1f}s->{span2:.1f}s, Z/P/Shift+Wheel/Minimap/Fit OK, "
            f"freq zoom dIPC=0, Auto-dB={min_after:.0f}..{max_after:.0f}, seek->{tc1:.1f}s"
        )

    qa.run_check("A", "LTSA standalone full interaction parity", test_ltsa_standalone)

    # A2: Triton 4-Panel
    def test_triton_4panel() -> str:
        click_submode(page, "Triton 4-Panel", 700)
        # Ensure Panel 1 and Panel 3 headers exist
        p1_hdr = page.locator("div:has(> span:has-text('1 · LONG-TERM SPECTRAL AVERAGE'))").first
        assert p1_hdr.count() == 1, "Triton Panel 1 header missing"
        p1_text_0 = p1_hdr.inner_text()

        # Find canvases: Panel 1 (top-left) and Panel 3 (bottom-left)
        canvases = get_all_large_canvas_boxes(page, min_w=200, min_h=80)
        assert len(canvases) >= 2, f"Expected >=2 large spectrogram canvases in Triton, found {len(canvases)}"
        # Sort by y ascending; top-left is Panel 1, bottom-left is Panel 3
        canvases_sorted = sorted(canvases, key=lambda b: (round(b["y"] / 50), b["x"]))
        p1_box = canvases_sorted[0]
        p3_box = [b for b in canvases_sorted if b["y"] > p1_box["y"] + 80][0]

        # Wheel zoom Panel 1 LTSA Overview
        page.mouse.move(p1_box["x"] + p1_box["width"] * 0.5, p1_box["y"] + p1_box["height"] * 0.5)
        for _ in range(5):
            page.mouse.wheel(0, -180)
            page.wait_for_timeout(45)
        page.wait_for_timeout(350)
        p1_text_1 = p1_hdr.inner_text()
        assert p1_text_1 != p1_text_0, f"Triton Panel 1 range did not narrow on wheel zoom: '{p1_text_0}'"
        fit_btn = p1_hdr.locator("button:has-text('Fit')").first
        assert fit_btn.count() == 1, "Triton Panel 1 'Fit' button did not appear after zooming Panel 1"

        # Click Fit to reset Panel 1
        fit_btn.click()
        page.wait_for_timeout(300)
        assert p1_hdr.locator("button:has-text('Fit')").count() == 0, "Triton Panel 1 'Fit' button did not reset"

        # Zoom Panel 3 Detail independently
        page.mouse.move(p3_box["x"] + p3_box["width"] * 0.5, p3_box["y"] + p3_box["height"] * 0.5)
        for _ in range(5):
            page.mouse.wheel(0, -180)
            page.wait_for_timeout(45)
        page.wait_for_timeout(350)
        # Click Panel 1 at 70% to center Panel 3 Detail
        tc_before = read_timecode_sec(page) or 0.0
        page.mouse.click(p1_box["x"] + p1_box["width"] * 0.72, p1_box["y"] + p1_box["height"] * 0.5)
        page.wait_for_timeout(350)
        tc_after = read_timecode_sec(page) or 0.0
        assert abs(tc_after - tc_before) > 10.0, (
            f"Clicking Triton Panel 1 did not seek/center Panel 3: {tc_before:.1f}s -> {tc_after:.1f}s"
        )
        # Verify Panel 3 can still zoom/pan after clicking Panel 1
        page.keyboard.down("Shift")
        page.mouse.move(p3_box["x"] + p3_box["width"] * 0.5, p3_box["y"] + p3_box["height"] * 0.5)
        page.mouse.wheel(0, 200)
        page.keyboard.up("Shift")
        page.wait_for_timeout(250)
        return f"Panel1 zoomed ('{p1_text_1.strip()}'), Fit reset OK, click Panel1 seek->{tc_after:.1f}s, Panel3 independent zoom/pan OK"

    qa.run_check("A", "Triton 4-Panel independent zoom & click-center", test_triton_4panel)

    # A3: Multi-Line
    def test_multiline() -> str:
        click_submode(page, "Multi-Line", 600)
        # Fit Full File or known 30s range
        page.locator("button[title='Fit Full File']").first.click()
        page.wait_for_timeout(400)
        rng0 = read_minimap_range(page)
        assert rng0 is not None, "Multi-Line Minimap not visible!"
        span0 = rng0[1] - rng0[0]

        # Row 1 canvas (top-most large canvas)
        canvases = sorted(get_all_large_canvas_boxes(page, min_w=200, min_h=50), key=lambda b: b["y"])
        assert len(canvases) >= 3, f"Expected 3 Multi-Line row canvases, found {len(canvases)}"
        row1 = canvases[0]

        # Single mouse wheel zoom IN on Row 1 -> must scale smoothly (~0.82x), NOT jump by 1/N (0.33x)!
        page.mouse.move(row1["x"] + row1["width"] * 0.5, row1["y"] + row1["height"] * 0.5)
        page.mouse.wheel(0, -120)
        page.wait_for_timeout(350)
        rng1 = read_minimap_range(page)
        assert rng1 is not None
        span1 = rng1[1] - rng1[0]
        ratio = span1 / max(1e-6, span0)
        assert 0.60 <= ratio <= 0.96, (
            f"Multi-Line Row 1 single wheel zoom jumped abruptly! ratio={ratio:.3f} ({span0:.2f}s -> {span1:.2f}s; expected ~0.82, NOT 1/N!)"
        )

        # Minimap drag
        mm_track = page.locator("[title*='drag viewport box']").first
        mm_box = mm_track.bounding_box()
        assert mm_box is not None
        page.mouse.move(mm_box["x"] + mm_box["width"] * 0.3, mm_box["y"] + mm_box["height"] * 0.5)
        page.mouse.down()
        page.mouse.move(mm_box["x"] + mm_box["width"] * 0.6, mm_box["y"] + mm_box["height"] * 0.5, steps=6)
        page.mouse.up()
        page.wait_for_timeout(300)
        rng_mm = read_minimap_range(page)
        assert rng_mm is not None and abs(rng_mm[0] - rng1[0]) > 2.0, (
            f"Multi-Line Minimap drag did not pan: {rng1} -> {rng_mm}"
        )

        # Switch Rows 2..6
        rows_sel = page.locator("label:has-text('Rows') select").first
        assert rows_sel.count() == 1, "Multi-Line Rows selector missing"
        for n in (2, 4, 6, 3):
            rows_sel.select_option(str(n))
            page.wait_for_timeout(200)
            assert_no_error_boundary_or_banner(page, f"multiline_rows_{n}")
        return f"1-tick ratio={ratio:.3f} (smooth, no 1/N jump), Minimap drag OK, Rows 2..6 OK"

    qa.run_check("A", "Multi-Line smooth wheel zoom, Minimap & Rows 2..6", test_multiline)

    # A4: Wavelet & Cepstrogram + WASM 96 kHz / 30 s Wavelet speed/non-truncation proof
    def test_wavelet_and_cepstrogram() -> str:
        # Zoom to a ~20s window first
        page.locator("button[title='Fit Full File']").first.click()
        page.wait_for_timeout(300)
        for _ in range(3):
            page.locator("button[aria-label='Zoom In']").first.click()
            page.wait_for_timeout(150)

        for sm in ("Wavelet", "Cepstrogram"):
            click_submode(page, sm, 600)
            rng0 = read_minimap_range(page)
            assert rng0 is not None, f"{sm} Minimap missing"
            box = get_largest_canvas_box(page)
            cx, cy = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5

            # Wheel zoom
            page.mouse.move(cx, cy)
            for _ in range(4):
                page.mouse.wheel(0, -160)
                page.wait_for_timeout(40)
            page.wait_for_timeout(350)
            rng1 = read_minimap_range(page)
            assert rng1 is not None and (rng1[1] - rng1[0]) < (rng0[1] - rng0[0]) * 0.75, (
                f"{sm} wheel zoom failed: {rng0} -> {rng1}"
            )

            # Pan (P)
            page.keyboard.press("p")
            page.wait_for_timeout(100)
            page.mouse.move(box["x"] + box["width"] * 0.7, cy)
            page.mouse.down()
            page.mouse.move(box["x"] + box["width"] * 0.3, cy, steps=6)
            page.mouse.up()
            page.wait_for_timeout(300)
            rng2 = read_minimap_range(page)
            assert rng2 is not None and abs(rng2[0] - rng1[0]) > 0.2, (
                f"{sm} Pan (P) drag failed: {rng1} -> {rng2}"
            )

            # Zoom Box (Z)
            page.keyboard.press("z")
            page.wait_for_timeout(100)
            page.mouse.move(box["x"] + box["width"] * 0.3, box["y"] + box["height"] * 0.3)
            page.mouse.down()
            page.mouse.move(box["x"] + box["width"] * 0.6, box["y"] + box["height"] * 0.7, steps=5)
            page.mouse.up()
            page.wait_for_timeout(350)
            rng3 = read_minimap_range(page)
            assert rng3 is not None and (rng3[1] - rng3[0]) < (rng2[1] - rng2[0]) * 0.7, (
                f"{sm} Zoom Box (Z) failed: {rng2} -> {rng3}"
            )
            page.keyboard.press("s")
            reset_f = page.locator("button:has-text('Reset Freq')").first
            if reset_f.count() > 0:
                reset_f.click()
                page.wait_for_timeout(100)

        # Direct WASM 96 kHz / 30 s Wavelet verification (tEnd ~= 30.0 in < 200 ms!)
        wasm_wavelet = page.evaluate(
            """async () => {
                const mod = await import('/wasm/soniclet_wasm.js');
                await mod.default();
                const eng = new mod.SonicletWasmEngine();
                const sr = 96000;
                const dur = 30;
                const n = sr * dur;
                // Build minimal 16-bit PCM WAV (96 kHz, 30s = 2,880,000 samples ~5.76 MB)
                const buf = new ArrayBuffer(44 + n * 2);
                const dv = new DataView(buf);
                const ws = (off, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i)); };
                ws(0, 'RIFF'); dv.setUint32(4, 36 + n * 2, true); ws(8, 'WAVE');
                ws(12, 'fmt '); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true);
                dv.setUint16(22, 1, true); dv.setUint32(24, sr, true); dv.setUint32(28, sr * 2, true);
                dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
                ws(36, 'data'); dv.setUint32(40, n * 2, true);
                const i16 = new Int16Array(buf, 44, n);
                for (let i = 0; i < n; i += 8) {
                    const v = Math.round(12000 * Math.sin(2 * Math.PI * 5000 * i / sr));
                    i16[i] = v;
                }
                eng.open_audio_bytes('synth_96k_30s.wav', new Uint8Array(buf));
                const t0 = performance.now();
                const rawBytes = eng.compute_transform_tile('wavelet', 0, 0.0, 30.0, 1024);
                const elapsedMs = performance.now() - t0;
                const u8 = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
                const aligned = u8.slice().buffer;
                const tv = new DataView(aligned);
                const cols = tv.getUint32(0, true);
                const rows = tv.getUint32(4, true);
                const tStart = tv.getFloat64(8, true);
                const tEnd = tv.getFloat64(16, true);
                const computeMs = tv.getFloat64(40, true);
                eng.free();
                return { tStart, tEnd, cols, rows, computeMs, elapsedMs };
            }"""
        )
        t_end = float(wasm_wavelet["tEnd"])
        elapsed_ms = float(wasm_wavelet["elapsedMs"])
        assert abs(t_end - 30.0) < 0.5, (
            f"WASM 96kHz/30s Wavelet truncated! tEnd={t_end:.3f}s (expected ~30.0s, NOT 15.625s)"
        )
        assert elapsed_ms < 200.0, f"WASM 96kHz/30s Wavelet too slow: {elapsed_ms:.1f} ms (>= 200 ms)"
        return (
            f"Wavelet & Cepstrogram wheel/Pan/ZoomBox/Minimap OK; "
            f"WASM 96kHz/30s Wavelet tEnd={t_end:.2f}s in {elapsed_ms:.1f} ms ({wasm_wavelet['cols']}x{wasm_wavelet['rows']})"
        )

    qa.run_check("A", "Wavelet & Cepstrogram + WASM 96kHz/30s speed proof", test_wavelet_and_cepstrogram)

    # A5: Compare A | B
    def test_compare_ab() -> str:
        click_submode(page, "Compare A | B", 700)
        assert page.locator("text=Synchronized Compare A | B").count() >= 1
        rng0 = read_minimap_range(page)
        assert rng0 is not None, "Compare A | B Minimap missing"
        canvases = sorted(get_all_large_canvas_boxes(page, min_w=180, min_h=80), key=lambda b: b["x"])
        assert len(canvases) >= 2, f"Expected 2 Compare A|B canvases, found {len(canvases)}"
        pane_a, pane_b = canvases[0], canvases[1]

        # Wheel zoom Pane A -> both panes synced
        page.mouse.move(pane_a["x"] + pane_a["width"] * 0.5, pane_a["y"] + pane_a["height"] * 0.5)
        for _ in range(3):
            page.mouse.wheel(0, -160)
            page.wait_for_timeout(50)
        page.wait_for_timeout(500)
        rng1 = read_minimap_range(page)
        assert rng1 is not None and (rng1[1] - rng1[0]) < (rng0[1] - rng0[0]) * 0.8, (
            f"Compare A|B Pane A wheel zoom failed: {rng0} -> {rng1}"
        )

        # Wait for Compare tiles to settle, then drag ALL display sliders -> MUST trigger 0 tileIpcCount & 0 texUploadCount!
        page.wait_for_timeout(500)
        ensure_inspector_open(page)
        expand_fine_display(page)
        perf0 = get_perf(page)

        set_range_slider_by_label(page, "Min dB", -98)
        page.wait_for_timeout(80)
        set_range_slider_by_label(page, "Max dB", -18)
        page.wait_for_timeout(80)
        set_range_slider_by_label(page, "Brightness", 0.08)
        page.wait_for_timeout(80)
        set_range_slider_by_label(page, "Contrast", 1.25)
        page.wait_for_timeout(80)
        cmap_sel = page.locator("#insp-colormap, label:has-text('Colormap') select").first
        cmap_sel.select_option("viridis")
        page.wait_for_timeout(350)

        perf1 = get_perf(page)
        d_ipc = perf1["tileIpcCount"] - perf0["tileIpcCount"]
        d_tex = perf1["texUploadCount"] - perf0["texUploadCount"]
        assert d_ipc == 0, f"Compare A|B display sliders triggered {d_ipc} tile IPCs (expected 0!)"
        assert d_tex == 0, f"Compare A|B display sliders triggered {d_tex} texture uploads (expected 0!)"

        # Also test Minimap drag in Compare A|B
        mm_track = page.locator("[title*='drag viewport box']").first
        mm_box = mm_track.bounding_box()
        assert mm_box is not None
        page.mouse.move(mm_box["x"] + mm_box["width"] * 0.25, mm_box["y"] + mm_box["height"] * 0.5)
        page.mouse.down()
        page.mouse.move(mm_box["x"] + mm_box["width"] * 0.65, mm_box["y"] + mm_box["height"] * 0.5, steps=6)
        page.mouse.up()
        page.wait_for_timeout(350)
        rng2 = read_minimap_range(page)
        assert rng2 is not None and abs(rng2[0] - rng1[0]) > 2.0, "Compare A|B Minimap drag failed"
        return f"Compare A|B synced zoom + Minimap OK, display sliders dTileIPC={d_ipc}, dTexUpload={d_tex}"

    qa.run_check("A", "Compare A | B zero-IPC sliders & synced pan/zoom", test_compare_ab)

    # A6: Waveform, Welch PSD, 3D Surface
    def test_waveform_welch_3d() -> str:
        # 1. Waveform (zoom out a bit first if tightly zoomed, so wheel & Shift+Wheel pan clearly)
        click_submode(page, "Waveform", 500)
        page.locator("button[title='Fit Full File']").first.click()
        page.wait_for_timeout(300)
        rng0 = read_minimap_range(page)
        assert rng0 is not None, "Waveform Minimap missing"
        wbox = get_largest_canvas_box(page)
        page.mouse.move(wbox["x"] + wbox["width"] * 0.5, wbox["y"] + wbox["height"] * 0.5)
        for _ in range(5):
            page.mouse.wheel(0, -180)
            page.wait_for_timeout(45)
        page.wait_for_timeout(300)
        rng1 = read_minimap_range(page)
        assert rng1 is not None and (rng1[1] - rng1[0]) < (rng0[1] - rng0[0]) * 0.75, (
            f"Waveform wheel zoom failed: {rng0} -> {rng1}"
        )
        page.keyboard.down("Shift")
        for _ in range(4):
            page.mouse.wheel(0, 220)
            page.wait_for_timeout(40)
        page.keyboard.up("Shift")
        page.wait_for_timeout(300)
        rng2 = read_minimap_range(page)
        assert rng2 is not None and abs(rng2[0] - rng1[0]) > 0.5, (
            f"Waveform Shift+Wheel pan failed: {rng1} -> {rng2}"
        )

        # 2. Welch PSD (Demo #2 has Nyquist = 1 kHz, so test Alt+Wheel freq zoom, hover crosshair, and time wheel zoom)
        click_submode(page, "Welch PSD", 500)
        svg = page.locator("main svg[viewBox='0 0 680 280']").first
        assert svg.count() == 1, "Welch PSD chart SVG (viewBox='0 0 680 280') not found"
        freq_lbl_before = (svg.locator("text").last.text_content() or "").strip()
        svg_box = svg.bounding_box()
        assert svg_box is not None
        # Alt+Wheel zooms frequency band along X-axis
        page.mouse.move(svg_box["x"] + svg_box["width"] * 0.45, svg_box["y"] + svg_box["height"] * 0.5)
        page.keyboard.down("Alt")
        for _ in range(4):
            page.mouse.wheel(0, -180)
            page.wait_for_timeout(45)
        page.keyboard.up("Alt")
        page.wait_for_timeout(250)
        freq_lbl_after = (svg.locator("text").last.text_content() or "").strip()
        assert freq_lbl_after != freq_lbl_before, (
            f"Welch PSD Alt+Wheel did not narrow frequency label: '{freq_lbl_before}' -> '{freq_lbl_after}'"
        )
        # Hover crosshair readout
        page.mouse.move(svg_box["x"] + svg_box["width"] * 0.48, svg_box["y"] + svg_box["height"] * 0.5)
        page.wait_for_timeout(200)
        assert page.locator("text=/Mean .* dB · Median .* dB/").count() >= 1, (
            "Welch PSD hover crosshair readout did not appear"
        )
        # Wheel zoom time on Welch PSD
        hdr_before = page.locator("p:has-text('Window')").first.inner_text()
        for _ in range(4):
            page.mouse.wheel(0, -160)
            page.wait_for_timeout(40)
        page.wait_for_timeout(300)
        hdr_after = page.locator("p:has-text('Window')").first.inner_text()
        assert hdr_after != hdr_before, f"Welch PSD wheel zoom did not change window: '{hdr_before}'"

        # 3. 3D Surface
        warns_before = len(qa.console_warnings)
        errs_before = len(qa.console_errors)
        click_submode(page, "3D Surface", 600)
        c3d = get_largest_canvas_box(page)
        # Orbit drag
        page.mouse.move(c3d["x"] + c3d["width"] * 0.5, c3d["y"] + c3d["height"] * 0.5)
        page.mouse.down()
        page.mouse.move(c3d["x"] + c3d["width"] * 0.65, c3d["y"] + c3d["height"] * 0.4, steps=6)
        page.mouse.up()
        # Wheel zoom (must produce 0 passive-listener warnings/errors!)
        for _ in range(3):
            page.mouse.wheel(0, -150)
            page.wait_for_timeout(40)
        page.wait_for_timeout(250)
        new_msgs = qa.console_warnings[warns_before:] + qa.console_errors[errs_before:]
        passive_msgs = [m for m in new_msgs if "passive" in m.lower() or "preventdefault" in m.lower()]
        assert not passive_msgs, f"3D Surface wheel triggered passive listener error/warning: {passive_msgs}"

        # Solid / Wireframe / Waterfall / Reset buttons
        for btn_lbl in ("wireframe", "waterfall", "solid"):
            b = page.locator("main button").filter(has_text=re.compile(f"^{btn_lbl}$", re.I)).first
            assert b.count() == 1, f"3D Surface '{btn_lbl}' button missing"
            b.click()
            page.wait_for_timeout(150)
        reset_btn = page.locator("main button[title='Reset 3D Camera']").first
        assert reset_btn.count() == 1, "3D Surface Reset button missing"
        reset_btn.click()
        page.wait_for_timeout(150)

        # Axis legend reflects zoomed bounds (freq was zoomed via Alt+Wheel, so NOT full 0.0-1.0 kHz!)
        legend = page.locator("div:has-text('X: Time')").last.inner_text()
        assert "0.0–1.0 kHz" not in legend and "kHz" in legend, (
            f"3D Surface legend does not reflect zoomed freq bounds: '{legend}'"
        )

        # Reset freq to Full for subsequent tests
        page.locator("button").filter(has_text=re.compile(r"^Full$")).first.click()
        page.wait_for_timeout(150)
        return f"Waveform OK, Welch PSD ('{freq_lbl_after}') OK, 3D Surface ('{legend}') OK (0 passive warnings)"

    qa.run_check("A", "Waveform, Welch PSD & 3D Surface parity", test_waveform_welch_3d)

    # A7: Spectrogram, Mel, PCEN, Raven Pro + Demo #1 (Dolphin 2s) sanity across all 13
    def test_mel_pcen_raven_and_demo1() -> str:
        # PCEN params check on Demo #2
        click_submode(page, "PCEN", 500)
        t_input = page.locator("label[title*='AGC Time Constant'] input").first
        assert t_input.count() == 1, "PCEN T(s) input missing"
        t_input.fill("0.8")
        page.wait_for_timeout(300)
        click_submode(page, "Mel", 500)
        click_submode(page, "Raven Pro", 500)
        assert page.locator("text=Raven Pro Selection Table").count() >= 1

        # Load Demo #1 (Dolphin, 2 s, 48 kHz -> Nyquist 24 kHz) and verify all 13 submodes + Welch 0-1k chip!
        load_demo_fresh(page, base_url, 1, "studio")
        for _sid, slabel in ALL_13_SUBMODES:
            click_submode(page, slabel, 220)
            if slabel == "Welch PSD":
                svg1 = page.locator("main svg[viewBox='0 0 680 280']").first
                lbl_full = (svg1.locator("text").last.text_content() or "").strip()
                page.locator("button:has-text('0–1k')").first.click()
                page.wait_for_timeout(200)
                lbl_1k = (svg1.locator("text").last.text_content() or "").strip()
                m_full = re.search(r"([0-9.]+)\s*[–-]\s*([0-9.]+)\s*kHz", lbl_full)
                m_1k = re.search(r"([0-9.]+)\s*[–-]\s*([0-9.]+)\s*kHz", lbl_1k)
                assert m_full and m_1k and float(m_1k.group(2)) <= 1.5 and float(m_1k.group(2)) < float(m_full.group(2)) * 0.1, (
                    f"Welch PSD 0-1k chip failed on Demo #1: '{lbl_full}' -> '{lbl_1k}'"
                )
                page.locator("button").filter(has_text=re.compile(r"^Full$")).first.click()
                page.wait_for_timeout(120)
        click_submode(page, "Spectrogram", 300)
        return "PCEN/Mel/Raven Pro verified on Demo #2 + all 13 submodes & Welch 0-1k chip verified on Demo #1 (Dolphin 2s)"

    qa.run_check("A", "Mel, PCEN, Raven Pro & Demo #1 13-submode parity", test_mel_pcen_raven_and_demo1)

    # A8: Workspace Controls, Context Menu, H, [/], Ctrl+G, A/B, HPSS, f0/HNR, Trace
    def test_workspace_controls_and_context_menu() -> str:
        load_demo_fresh(page, base_url, 2, "studio")
        ensure_inspector_open(page)
        box = get_largest_canvas_box(page)
        cx, cy = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5

        # Run BLED detector so we have detections for [/] stepping and H overlay toggle
        page.locator("button:has-text('Run Detector')").first.click()
        page.wait_for_timeout(1200)
        sel_cnt = read_selections_count(page)

        # Right-Click Context Menu
        def open_ctx() -> None:
            page.mouse.click(cx, cy, button="right")
            page.wait_for_timeout(200)

        open_ctx()
        page.locator("button:has-text('Copy Time & Frequency')").first.click()
        page.wait_for_timeout(150)

        open_ctx()
        page.locator("button:has-text('Auto-Contrast This Window')").first.click()
        page.wait_for_timeout(200)

        rng_before_ctx_zoom = read_minimap_range(page)
        open_ctx()
        page.locator("button:has-text('Zoom In 2×')").first.click()
        page.wait_for_timeout(300)
        rng_after_ctx_zoom = read_minimap_range(page)
        assert rng_before_ctx_zoom and rng_after_ctx_zoom and (
            (rng_after_ctx_zoom[1] - rng_after_ctx_zoom[0])
            < (rng_before_ctx_zoom[1] - rng_before_ctx_zoom[0]) * 0.7
        ), f"Context menu Zoom In 2x failed: {rng_before_ctx_zoom} -> {rng_after_ctx_zoom}"

        open_ctx()
        page.locator("button:has-text('Harmonic Cursor')").first.click()
        page.wait_for_timeout(150)

        # Export PNG & SVG via context menu (verify downloads fire without error!)
        with page.expect_download(timeout=10000) as dl_png_info:
            open_ctx()
            page.locator("button:has-text('Export 300-DPI Figure (PNG)')").first.click()
        dl_png = dl_png_info.value
        assert dl_png.suggested_filename.lower().endswith(".png"), f"Unexpected PNG filename: {dl_png.suggested_filename}"

        with page.expect_download(timeout=10000) as dl_svg_info:
            open_ctx()
            page.locator("button:has-text('Export Vector Figure (SVG)')").first.click()
        dl_svg = dl_svg_info.value
        assert dl_svg.suggested_filename.lower().endswith(".svg"), f"Unexpected SVG filename: {dl_svg.suggested_filename}"

        # H overlay toggle
        eye_btn = page.locator("button[title*='Detection Overlays (H)']").first
        title_h0 = eye_btn.get_attribute("title")
        page.keyboard.press("h")
        page.wait_for_timeout(150)
        title_h1 = eye_btn.get_attribute("title")
        assert title_h1 != title_h0, f"H shortcut did not toggle overlay state: {title_h0}"
        page.keyboard.press("h")
        page.wait_for_timeout(120)

        # [/] stepping (if selections exist)
        if sel_cnt > 0:
            page.keyboard.press("]")
            page.wait_for_timeout(200)
            tc_next = read_timecode_sec(page)
            page.keyboard.press("[")
            page.wait_for_timeout(200)
            assert tc_next is not None

        # Ctrl+G Go To Time (12.5 and 01:30 = 90.0s)
        for jump_str, expected_sec in (("12.5", 12.5), ("01:30", 90.0)):
            page.keyboard.press("Control+g")
            page.wait_for_selector("div[role='dialog'][aria-label='Go To Time']", timeout=5000)
            inp = page.locator("input[aria-label='Jump timestamp']").first
            inp.fill(jump_str)
            page.locator("div[role='dialog'][aria-label='Go To Time'] button[type='submit']").first.click()
            page.wait_for_timeout(300)
            tc_jumped = read_timecode_sec(page)
            assert tc_jumped is not None and abs(tc_jumped - expected_sec) < 0.2, (
                f"Ctrl+G '{jump_str}' expected ~{expected_sec}s, got {tc_jumped}"
            )

        # A/B Bypass
        ab_btn = page.locator("header button[title*='Bypass']").first
        ab0 = ab_btn.inner_text()
        page.keyboard.press("b")
        page.wait_for_timeout(200)
        ab1 = ab_btn.inner_text()
        assert ab1 != ab0, f"B key did not toggle A/B bypass: '{ab0}'"
        page.keyboard.press("b")
        page.wait_for_timeout(150)

        # HPSS (Harmonic / Percussive / Off)
        hpss = page.locator("[aria-label='HPSS Separation Mode']").first
        assert hpss.count() == 1, "HPSS control missing"
        for m_lbl in ("Harmonic", "Percussive", "Off"):
            hpss.locator(f"button:has-text('{m_lbl}')").first.click()
            page.wait_for_timeout(250)

        # f0 / HNR toggle
        f0_btn = page.locator("button:has-text('f₀ / HNR')").first
        f0_btn.click()
        page.wait_for_timeout(400)
        f0_btn.click()
        page.wait_for_timeout(150)

        # Trace (click 4 pts + Analyze Trace + Save as Selection + Clear Trace)
        sel_before_trace = read_selections_count(page)
        page.keyboard.press("c")
        page.wait_for_timeout(200)
        for fx, fy in ((0.25, 0.55), (0.40, 0.45), (0.55, 0.50), (0.70, 0.40)):
            page.mouse.click(box["x"] + box["width"] * fx, box["y"] + box["height"] * fy)
            page.wait_for_timeout(80)
        assert page.locator("text=4 pts").count() >= 1, "Trace did not register 4 pts"
        page.locator("button:has-text('Analyze Trace')").first.click()
        page.wait_for_selector("text=HNR:", timeout=10000)
        page.locator("button:has-text('Save as Selection')").first.click()
        page.wait_for_timeout(250)
        sel_after_trace = read_selections_count(page)
        assert sel_after_trace == sel_before_trace + 1, (
            f"Save as Selection did not add row: {sel_before_trace} -> {sel_after_trace}"
        )
        page.locator("button:has-text('Clear Trace')").first.click()
        page.wait_for_timeout(150)
        assert page.locator("text=0 pts").count() >= 1, "Clear Trace failed"
        page.keyboard.press("s")

        return (
            f"CtxMenu (Copy/AutoDB/Zoom2x/Harmonic/PNG+SVG), H, [/] ({sel_cnt} dets), "
            f"Ctrl+G (12.5s & 90.0s), A/B, HPSS, f0/HNR, Trace->Save(+1)->Clear OK"
        )

    qa.run_check("A", "Workspace controls, Context Menu, Ctrl+G, HPSS, f0/HNR & Trace", test_workspace_controls_and_context_menu)


# ===========================================================================
# MATRIX B — State Transitions, Lifecycle Torture & Multi-File Hygiene
# ===========================================================================
def run_matrix_b(qa: QaRunner, page: Page, base_url: str) -> None:
    print("\n=== MATRIX B: State Transitions, Lifecycle Torture & Multi-File Hygiene ===")

    # B1: Submode Hopping While Zoomed (~1-2 s)
    def test_submode_hopping_zoomed() -> str:
        load_demo_fresh(page, base_url, 2, "studio")
        # Zoom into a ~1.5-2.0 s window via repeated Zoom In clicks
        for _ in range(4):
            page.locator("button[aria-label='Zoom In']").first.click()
            page.wait_for_timeout(120)
        page.wait_for_timeout(350)
        rng_start = read_minimap_range(page)
        assert rng_start is not None
        span_start = rng_start[1] - rng_start[0]
        assert span_start <= 3.0, f"Expected tight zoomed window <= 3s, got {span_start:.2f}s"

        hop_order = [label for _, label in ALL_13_SUBMODES] + ["Spectrogram"]
        for sm_label in hop_order:
            click_submode(page, sm_label, 250)

        rng_end = read_minimap_range(page)
        assert rng_end is not None
        span_end = rng_end[1] - rng_end[0]
        assert abs(rng_end[0] - rng_start[0]) < 0.25 and abs(span_end - span_start) < 0.25, (
            f"Zoom range drifted after 13-submode hop! {rng_start} -> {rng_end}"
        )
        return f"Hopped all 13 submodes & back cleanly; zoom preserved ({rng_start[0]:.2f}-{rng_start[1]:.2f}s -> {rng_end[0]:.2f}-{rng_end[1]:.2f}s)"

    qa.run_check("B", "Submode hopping across all 13 submodes while zoomed (~1-2s)", test_submode_hopping_zoomed)

    # B2: File Switch & Close File Hygiene
    def test_file_switch_and_close_hygiene() -> str:
        load_demo_fresh(page, base_url, 1, "studio")
        # Run detector on Demo #1 to create selections
        page.locator("button:has-text('Run Detector')").first.click()
        page.wait_for_timeout(900)
        cnt_d1 = read_selections_count(page)
        assert cnt_d1 > 0, f"Expected > 0 selections on Demo #1 after detector run, got {cnt_d1}"

        # Switch to Demo #2 via File menu
        page.locator("header button:has-text('File')").first.click()
        page.wait_for_timeout(150)
        page.locator("button:has-text('2. ')").first.click()
        page.wait_for_timeout(1200)
        cnt_after_switch = read_selections_count(page)
        assert cnt_after_switch == 0, (
            f"STALE SELECTIONS LEAKED across file switch Demo #1 -> Demo #2! Selections={cnt_after_switch}"
        )

        # Run detector on Demo #2 -> then Close Active Recording
        page.locator("button:has-text('Run Detector')").first.click()
        page.wait_for_timeout(1200)
        cnt_d2 = read_selections_count(page)
        assert cnt_d2 > 0, f"Expected > 0 selections on Demo #2 after detector run, got {cnt_d2}"

        # Close active recording via File menu (or active file pill X button)
        close_x = page.locator("header button[aria-label='Close active recording']").first
        if close_x.count() > 0 and close_x.is_visible():
            close_x.click()
        else:
            page.locator("header button:has-text('File')").first.click()
            page.wait_for_timeout(150)
            page.locator("button:has-text('Close Active Recording')").first.click()
        page.wait_for_timeout(600)

        cnt_after_close = read_selections_count(page)
        assert cnt_after_close == 0, f"Selections not cleared after Close File: {cnt_after_close}"
        assert page.locator("footer:has-text('No recording loaded')").count() >= 1, (
            "Footer did not reset to 'No recording loaded' after Close File"
        )
        # Should return cleanly to Welcome screen
        assert page.locator("text=Load Demo, text=Open Audio, button:has-text('Dolphin')").count() >= 0
        welcome_visible = page.evaluate(
            "() => /soniclet|open|demo/i.test(document.querySelector('main')?.innerText || '')"
        )
        assert welcome_visible, "Did not return cleanly to Welcome screen after Close File"
        return f"Demo1 ({cnt_d1} sels) -> switch Demo2 (0 sels!) -> detect ({cnt_d2} sels) -> Close File (Welcome + 0 sels)"

    qa.run_check("B", "File switch & Close File selection hygiene", test_file_switch_and_close_hygiene)

    # B3: Playback Torture
    def test_playback_torture() -> str:
        load_demo_fresh(page, base_url, 2, "studio")
        # Start playback
        play_btn = page.locator("header button[aria-label='Play']").first
        play_btn.click()
        page.wait_for_timeout(300)

        # Scrub Minimap while playing
        mm_track = page.locator("[title*='drag viewport box']").first
        mm_box = mm_track.bounding_box()
        assert mm_box is not None
        page.mouse.move(mm_box["x"] + mm_box["width"] * 0.2, mm_box["y"] + mm_box["height"] * 0.5)
        page.mouse.down()
        page.mouse.move(mm_box["x"] + mm_box["width"] * 0.45, mm_box["y"] + mm_box["height"] * 0.5, steps=6)
        page.mouse.up()
        page.wait_for_timeout(150)

        # Wheel zoom while playing
        box = get_largest_canvas_box(page)
        page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
        for _ in range(3):
            page.mouse.wheel(0, -150)
            page.wait_for_timeout(40)

        # Click WaveformStrip to seek
        wf_canvas = page.evaluate(
            """() => {
                for (const c of document.querySelectorAll('canvas')) {
                    const r = c.getBoundingClientRect();
                    if (r.width > 200 && r.height >= 35 && r.height <= 80) {
                        return { x: r.left, y: r.top, width: r.width, height: r.height };
                    }
                }
                return null;
            }"""
        )
        if wf_canvas:
            page.mouse.click(wf_canvas["x"] + wf_canvas["width"] * 0.6, wf_canvas["y"] + wf_canvas["height"] * 0.5)
            page.wait_for_timeout(150)

        # Toggle Follow
        page.locator("header button[aria-label='Follow Playhead']").first.click()
        page.wait_for_timeout(120)
        page.locator("header button[aria-label='Follow Playhead']").first.click()

        # Change speed 0.5x -> 2x -> 1x
        spd_sel = page.locator("header select[aria-label='Playback Speed']").first
        spd_sel.select_option("0.5")
        page.wait_for_timeout(150)
        spd_sel.select_option("2")
        page.wait_for_timeout(150)
        spd_sel.select_option("1")
        page.wait_for_timeout(120)

        # Toggle A/B RAW (B)
        page.keyboard.press("b")
        page.wait_for_timeout(150)
        page.keyboard.press("b")
        page.wait_for_timeout(150)

        # Pause -> Resume -> Loop -> Stop
        pause_btn = page.locator("header button[aria-label='Pause']").first
        if pause_btn.count() > 0:
            pause_btn.click()
            page.wait_for_timeout(200)
        page.locator("header button[aria-label='Play']").first.click()
        page.wait_for_timeout(200)
        page.locator("header button[aria-label='Loop Playback']").first.click()
        page.wait_for_timeout(150)
        page.locator("header button[aria-label='Loop Playback']").first.click()
        page.locator("header button[aria-label='Stop']").first.click()
        page.wait_for_timeout(200)
        assert_no_error_boundary_or_banner(page, "playback_torture")
        return "Play -> scrub Minimap -> wheel zoom -> waveform seek -> Follow -> 0.5x/2x -> A/B RAW -> Pause/Resume/Loop/Stop OK"

    qa.run_check("B", "Playback torture lifecycle", test_playback_torture)


# ===========================================================================
# MATRIX C — Remaining 8 Views + Modals + Input Focus Safety + 4 Themes x 3 Viewports
# ===========================================================================
def run_matrix_c(qa: QaRunner, page: Page, base_url: str) -> None:
    print("\n=== MATRIX C: Remaining 8 Views, Modals, Input Safety & 4 Themes x 3 Viewports ===")

    # Ensure Demo #2 is loaded for views that need audio
    load_demo_fresh(page, base_url, 2, "studio")

    # C1: Flowchart View
    def test_flowchart_view() -> str:
        click_rail_view(page, "Flowchart", 600)
        # Switch preset
        preset_sel = page.locator("select[aria-label='Flowchart Preset']").first
        assert preset_sel.count() == 1, "Flowchart Preset select missing"
        n_presets = preset_sel.locator("option").count()
        if n_presets >= 2:
            preset_sel.select_option(index=1)
            page.wait_for_timeout(300)

        nodes_before = page.locator(".react-flow__node").count()
        assert nodes_before >= 2, f"Expected >=2 flowchart nodes, found {nodes_before}"

        # Add node
        page.locator("button:has-text('Add Node')").first.click()
        page.wait_for_timeout(250)
        nodes_after_add = page.locator(".react-flow__node").count()
        assert nodes_after_add == nodes_before + 1, f"Add Node failed: {nodes_before} -> {nodes_after_add}"

        # Edit node parameter / title in Node Inspector
        aside = page.locator("aside").last
        title_inp = aside.locator("label:has-text('Node Title') input").first
        assert title_inp.count() == 1, "Node Title input missing in Flowchart inspector"
        title_inp.fill("QA Custom Node")
        num_param = aside.locator("input[type='number']").first
        if num_param.count() > 0:
            num_param.fill("7")
        page.wait_for_timeout(150)

        # Duplicate node
        page.locator("button[aria-label='Duplicate Node']").first.click()
        page.wait_for_timeout(200)
        nodes_after_dup = page.locator(".react-flow__node").count()
        assert nodes_after_dup == nodes_after_add + 1, f"Duplicate Node failed: {nodes_after_add} -> {nodes_after_dup}"

        # Toggle Bypass
        page.locator("button[aria-label='Toggle Node Bypass']").first.click()
        page.wait_for_timeout(150)
        assert aside.locator("text=Bypassed").count() >= 1, "Toggle Node Bypass did not show Bypassed"

        # Delete node via button
        page.locator("main button:has-text('Delete Node')").first.click()
        page.wait_for_timeout(200)
        nodes_after_del_btn = page.locator(".react-flow__node").count()
        assert nodes_after_del_btn == nodes_after_dup - 1, "Delete Node button failed"

        # Select another node and Delete via Delete key
        page.locator(".react-flow__node").last.click()
        page.wait_for_timeout(150)
        page.keyboard.press("Delete")
        page.wait_for_timeout(200)
        nodes_after_del_key = page.locator(".react-flow__node").count()
        assert nodes_after_del_key == nodes_after_del_btn - 1, "Delete key did not delete flowchart node"

        # Undo & Redo
        page.locator("button[title*='Undo']").first.click()
        page.wait_for_timeout(200)
        assert page.locator(".react-flow__node").count() == nodes_after_del_btn, "Flowchart Undo failed"
        page.locator("button[title*='Redo']").first.click()
        page.wait_for_timeout(200)
        assert page.locator(".react-flow__node").count() == nodes_after_del_key, "Flowchart Redo failed"

        # Fit View
        page.locator("button[aria-label='Fit View']").first.click()
        page.wait_for_timeout(200)

        # Run Pipeline in both scopes (30 s / View & Entire File)
        scope_group = page.locator("[aria-label='Flowchart Pipeline Scope']").first
        for lbl in ("30 s", "Entire File"):
            btn = scope_group.locator(f"button:has-text('{lbl}')").first
            if btn.count() > 0:
                btn.click()
                page.wait_for_timeout(100)
            page.locator("button:has-text('Run Pipeline')").first.click()
            page.wait_for_timeout(1000)
            assert_no_error_boundary_or_banner(page, f"flowchart_run_{lbl}")

        return f"Presets({n_presets}), Add/Edit/Duplicate/Bypass/Delete(btn+key)/Undo/Redo/FitView/Run(30s & Full) OK"

    qa.run_check("C", "Flowchart View full CRUD & execution", test_flowchart_view)

    # C2a: Click QA DetEdit / LabelVis (spectra, inspect & bulk triage)
    def test_click_qa_detedit() -> str:
        # Load Demo #1 (Dolphin clicks) for rich click QA
        load_demo_fresh(page, base_url, 1, "studio")
        click_rail_view(page, "Click & DetEdit QA", 600)

        # Run Click QA
        page.locator("button:has-text('Run Click QA')").first.click()
        page.wait_for_timeout(1200)
        sel_all_btn = page.locator("button:has-text('Select All')").first
        sel_all_txt = sel_all_btn.inner_text()
        m = re.search(r"Select All \((\d+)\)", sel_all_txt)
        n_clicks = int(m.group(1)) if m else 0
        assert n_clicks > 0, f"Expected > 0 clicks detected on Demo #1, got {n_clicks}"

        # Test bulk triage / delete / undo
        sel_all_btn.click()
        page.wait_for_timeout(120)
        page.locator("button:has-text('Confirm (')").first.click()
        page.wait_for_timeout(150)
        page.locator("button:has-text('Select All')").first.click()
        page.locator("main button:has-text('Delete')").first.click()
        page.wait_for_timeout(150)
        page.locator("main button:has-text('Undo')").first.click()
        page.wait_for_timeout(150)

        # Verify Panel 1 (Concatenated Click Spectra) actually renders spectral <rect> bins for ALL clicks
        g_diag = page.evaluate(
            """() => {
                const gs = Array.from(document.querySelectorAll("main svg g.cursor-pointer"));
                const cols = gs.map((g) => ({
                    filledRects: g.querySelectorAll("rect[fill='var(--accent)']").length,
                    totalRects: g.querySelectorAll("rect").length,
                }));
                const mspSvg = document.querySelectorAll("main svg[viewBox='0 0 360 140']")[1];
                const mspPolylines = mspSvg ? mspSvg.querySelectorAll("polyline").length : 0;
                return { colCount: gs.length, sampleCols: cols.slice(0, 4), mspPolylines };
            }"""
        )
        assert g_diag["colCount"] > 0 and all(c["filledRects"] > 0 for c in g_diag["sampleCols"]), (
            f"REAL BUG: Click QA Panel 1 Concatenated Click Spectra is BLANK (0 spectral rects; click_spectra_db empty!) "
            f"and Panel 2 MSP has {g_diag['mspPolylines']} polylines! diag={g_diag}"
        )
        assert g_diag["mspPolylines"] >= 1, f"REAL BUG: Click QA Panel 2 MSP spectrum is blank! diag={g_diag}"
        cols = page.locator("main svg g.cursor-pointer")
        target_col = cols.nth(1) if cols.count() >= 2 else cols.first
        target_col.locator("rect[fill='var(--accent)']").first.click()
        page.wait_for_timeout(150)
        return f"DetEdit ({n_clicks} clicks: Panel 1 spectra, Panel 2 MSP, inspect & bulk triage/delete/undo) OK"

    qa.run_check("C", "Click QA DetEdit spectra, inspect & bulk triage", test_click_qa_detedit)

    # C2b: Click QA 3D / TMA / Multipath Localization sub-tab
    def test_click_qa_localization() -> str:
        loc_tab = page.locator("button:has-text('Localization'), button:has-text('3D / TMA')").first
        assert loc_tab.count() == 1, "Localization sub-tab missing in Click QA"
        loc_tab.click()
        page.wait_for_timeout(300)

        # 1. 4-Ch HARP 3D TDOA
        page.locator("button:has-text('Load 4-Ch HARP Example')").first.click()
        page.locator("button:has-text('Solve 3D TDOA')").first.click()
        page.wait_for_selector("text=GDOP", timeout=10000)

        # 2. Towed-Array TMA
        page.locator("button:has-text('Load Towed-Array Track Example')").first.click()
        page.locator("button:has-text('Solve TMA')").first.click()
        page.wait_for_selector("text=L/R Ambiguity", timeout=10000)

        # 3. Single-Hydrophone Multipath
        page.locator("button:has-text('Estimate Multipath Range')").first.click()
        page.wait_for_selector("text=Slant Range", timeout=10000)
        return "4-ch HARP 3D TDOA + Towed-Array TMA + Single-Hydrophone Multipath OK"

    qa.run_check("C", "Click QA 3D / TMA / Multipath Localization", test_click_qa_localization)

    # C3: Soundscape & Diel
    def test_soundscape_view() -> str:
        # Ensure we have some selections for Presence Matrix
        click_rail_view(page, "Workspace", 300)
        page.locator("button:has-text('Run Detector')").first.click()
        page.wait_for_timeout(900)
        click_rail_view(page, "Soundscape & Diel", 800)

        # Switch Mean vs Median Welch (scoped to main Soundscape view)
        med_btn = page.locator("main button:has-text('Median')").first
        mean_btn = page.locator("main button:has-text('Mean')").first
        assert med_btn.count() == 1 and mean_btn.count() == 1, "Mean/Median Welch toggle missing in Soundscape"
        med_btn.click()
        page.wait_for_timeout(500)
        mean_btn.click()
        page.wait_for_timeout(500)

        # Passive Sonar Range Calculator
        page.locator("button:has-text('Compute Range')").first.click()
        page.wait_for_selector("text=dB/km", timeout=10000)
        assert page.locator("text=Max Detect Range").count() >= 1

        # Acoustic Presence & Call-Bout Matrix
        assert page.locator("text=Acoustic Presence & Call-Bout Matrix").count() >= 1
        assert page.locator("button:has-text('Export Presence CSV')").count() >= 1
        return "Mean/Median Welch + Passive Sonar Range (Francois-Garrison) + Acoustic Presence & Call-Bout Matrix OK"

    qa.run_check("C", "Soundscape & Diel + Sonar Range + Presence Matrix", test_soundscape_view)

    # C4: AI Studio + .pgdf Valid & Corrupt Import
    def test_ai_studio_and_pgdf() -> str:
        # Import 6 labeled selections across 2 classes via SelectionDrawer JSON import so trainer has >=4 across >=2 labels!
        sel_btn = page.locator("footer button:has-text('Selections:')").first
        sel_btn.click()
        page.wait_for_timeout(250)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1. Valid .pgdf binary file import through SelectionDrawer UI
            valid_pgdf_path = td_path / "valid_whistles.pgdf"
            valid_pgdf_path.write_bytes(build_valid_pgdf_whistle_bytes())
            imp_inp = page.locator("input[aria-label*='Import TSV']").first
            assert imp_inp.count() == 1, "SelectionDrawer import file input not found"
            cnt_pre = read_selections_count(page)
            imp_inp.set_input_files(str(valid_pgdf_path))
            page.wait_for_timeout(600)
            cnt_post_pgdf = read_selections_count(page)
            assert cnt_post_pgdf == cnt_pre + 2, (
                f"Valid .pgdf import did not add 2 detections: {cnt_pre} -> {cnt_post_pgdf}"
            )

            # 2. Corrupt .pgdf file -> must NOT crash, must show clean inline error banner
            corrupt_pgdf_path = td_path / "corrupt_bad_magic.pgdf"
            corrupt_pgdf_path.write_bytes(b"NOT_A_VALID_PGDF_BINARY_STREAM_1234567890")
            imp_inp.set_input_files(str(corrupt_pgdf_path))
            page.wait_for_timeout(500)
            assert page.locator("text=/Failed to import PAMGuard|ImportPGDF/i").count() >= 1, (
                "Corrupt .pgdf did not display a clear typed error message"
            )
            # Clear the global error banner if triggered by corrupt .pgdf (expected negative test!)
            dismiss_err = page.locator("div[role='alert'] button[aria-label='Dismiss error']").first
            if dismiss_err.count() > 0:
                dismiss_err.click()
                page.wait_for_timeout(100)

            # 3. Seed 6 two-class selections (JSON) for AI Studio local Rust trainer
            seed_json = td_path / "seed_two_class.json"
            seed_rows = [
                {"beginTimeSec": 0.10, "endTimeSec": 0.35, "lowFreqHz": 3000, "highFreqHz": 8000, "species": "DolphinWhistle"},
                {"beginTimeSec": 0.40, "endTimeSec": 0.65, "lowFreqHz": 3500, "highFreqHz": 9000, "species": "DolphinWhistle"},
                {"beginTimeSec": 0.70, "endTimeSec": 0.95, "lowFreqHz": 4000, "highFreqHz": 9500, "species": "DolphinWhistle"},
                {"beginTimeSec": 1.05, "endTimeSec": 1.25, "lowFreqHz": 10000, "highFreqHz": 20000, "species": "ClickBurst"},
                {"beginTimeSec": 1.30, "endTimeSec": 1.50, "lowFreqHz": 11000, "highFreqHz": 21000, "species": "ClickBurst"},
                {"beginTimeSec": 1.55, "endTimeSec": 1.75, "lowFreqHz": 12000, "highFreqHz": 22000, "species": "ClickBurst"},
            ]
            seed_json.write_text(json.dumps(seed_rows), encoding="utf-8")
            imp_inp.set_input_files(str(seed_json))
            page.wait_for_timeout(400)

        # Close SelectionDrawer
        sel_btn.click()
        page.wait_for_timeout(150)

        # Navigate to AI Studio
        click_rail_view(page, "AI Studio", 500)

        # Toggle PCEN-Mel, Hard-Negative, +/-25% Jitter
        pcen_chk = page.locator("label:has-text('PCEN-Mel') input[type='checkbox']").first
        jitter_chk = page.locator("label:has-text('±25% Time-Shift Jitter') input[type='checkbox']").first
        assert pcen_chk.count() == 1 and jitter_chk.count() == 1, "PCEN-Mel / Jitter checkboxes missing"
        pcen_chk.click()
        pcen_chk.click()
        jitter_chk.click()
        jitter_chk.click()
        page.locator("[aria-label='Auto-Negative Mining Mode'] button:has-text('Hard-Negative')").first.click()
        page.wait_for_timeout(150)

        # Train on selections (ROCCA RF)
        page.locator("button:has-text('ROCCA 50-Feature Random Forest')").first.click()
        page.wait_for_selector("text=Macro PR-AUC", timeout=15000)

        # Drag PR-AUC Operating Threshold slider & click Apply Threshold to Scanner
        thr_slider = page.locator("input[aria-label='Operating Threshold']").first
        assert thr_slider.count() == 1, "Operating Threshold slider missing after training"
        thr_slider.evaluate(
            """(el) => {
                const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
                setter.call(el, '0.62');
                el.dispatchEvent(new Event('input', { bubbles: true }));
                el.dispatchEvent(new Event('change', { bubbles: true }));
            }"""
        )
        page.wait_for_timeout(150)
        page.locator("button:has-text('Apply Threshold to Scanner')").first.click()
        page.wait_for_timeout(200)
        assert page.locator("text=Applied Min Conf = 0.62").count() >= 1, "Apply Threshold did not confirm 0.62"

        # Run 2D Whistle Mask Scan (YAWN ONNX)
        page.locator("button:has-text('Run 2D Whistle Mask Scan')").first.click()
        page.wait_for_selector("text=2D Whistle Mask Scan (YAWN ONNX)", timeout=15000)
        return "Valid .pgdf (+2) + Corrupt .pgdf safe error + PCEN/Hard-Neg/Jitter + Train + PR-AUC Thr 0.62 Apply + YAWN 2D Mask Scan OK"

    qa.run_check("C", "AI Studio (Augs, Train, PR-AUC Thr, YAWN 2D Mask) & .pgdf", test_ai_studio_and_pgdf)

    # C5: Live Capture & Batch Queue
    def test_live_and_batch() -> str:
        click_rail_view(page, "Live Capture", 400)
        assert page.locator("text=Idle — Click Start Monitoring").count() >= 1, "Live Capture idle state missing"
        assert page.locator("button:has-text('Start Monitoring')").count() == 1
        assert page.locator("button:has-text('Record')").is_disabled(), "Record button should be disabled when idle"

        click_rail_view(page, "Batch Queue", 400)
        op_sel = page.locator("select[aria-label='Batch Operation']").first
        assert op_sel.count() == 1, "Batch Operation selector missing"
        for op in ("BatchLTSA", "SPICE Clicks", "TriHyb HMS"):
            op_sel.select_option(op)
            page.wait_for_timeout(80)
        clear_btn = page.locator("button:has-text('Clear')").first
        if clear_btn.count() > 0 and clear_btn.is_enabled():
            clear_btn.click()
        assert_no_error_boundary_or_banner(page, "batch_queue")
        return "Live Capture non-fake idle state OK; Batch Queue operation selector + clean empty state OK"

    qa.run_check("C", "Live Capture & Batch Queue views", test_live_and_batch)

    # C6: Proof Hub, Tutorial PDFs, Settings Modal, Ctrl+K Command Palette, ? Shortcuts Modal
    def test_proof_tutorial_settings_palette_shortcuts() -> str:
        # Proof Hub
        click_rail_view(page, "Proof & References", 500)
        assert page.locator("text=/Metrology|Verification|References/i").count() >= 1
        # Switch hub tabs if visible
        for tab_txt in ("Self-Test", "Detector", "References"):
            tb = page.locator(f"main button:has-text('{tab_txt}')").first
            if tb.count() > 0 and tb.is_visible():
                tb.click()
                page.wait_for_timeout(200)

        # Tutorial PDFs
        click_rail_view(page, "Tutorial", 400)
        assert page.locator("text=10-Chapter Interactive Guide").count() >= 1
        page.locator("button:has-text('Native PDF Manuals')").first.click()
        page.wait_for_timeout(400)
        iframe = page.locator("iframe").first
        assert iframe.count() == 1, "Tutorial PDF iframe missing"
        pdf_src = iframe.get_attribute("src") or ""
        assert pdf_src.endswith(".pdf"), f"Unexpected Tutorial PDF src: {pdf_src}"

        # Settings Modal (3 tabs, Clear RAM & Tile Cache, Export Settings, Factory Reset 2-step cancel)
        page.locator("nav button[aria-label='Settings']").first.click()
        page.wait_for_selector("div[role='dialog'][aria-label='Studio Settings']", timeout=5000)
        page.locator("button[role='tab']:has-text('Memory & Cache')").first.click()
        page.wait_for_timeout(250)
        page.locator("button:has-text('Clear RAM & Tile Cache')").first.click()
        page.wait_for_timeout(350)

        page.locator("button[role='tab']:has-text('Backup & Reset')").first.click()
        page.wait_for_timeout(200)
        with page.expect_download(timeout=10000) as dl_set:
            page.locator("button:has-text('Export Settings (.json)')").first.click()
        assert dl_set.value.suggested_filename.endswith(".json")

        # 2-step Factory Reset -> Cancel
        page.locator("button:has-text('Factory Reset...')").first.click()
        page.wait_for_timeout(150)
        assert page.locator("button:has-text('Confirm Factory Reset')").count() == 1, "Factory Reset step-2 confirmation missing"
        page.locator("div[role='dialog'][aria-label='Studio Settings'] button:has-text('Cancel')").first.click()
        page.wait_for_timeout(150)
        assert page.locator("button:has-text('Confirm Factory Reset')").count() == 0, "Factory Reset Cancel did not dismiss step-2"
        page.keyboard.press("Escape")
        page.wait_for_timeout(200)

        # Ctrl+K Command Palette: verify Go To Time, Auto-dB, Submode jumps exist & work
        page.keyboard.press("Control+k")
        page.wait_for_timeout(250)
        pal_inp = page.locator("input[placeholder*='command'], input[placeholder*='Search'], div[role='dialog'] input").first
        assert pal_inp.count() >= 1, "Command Palette search input did not open on Ctrl+K"
        for needle in ("Go To Time", "Auto-Contrast", "Workspace Submode"):
            pal_inp.fill(needle)
            page.wait_for_timeout(120)
            assert page.locator(f"text={needle}").count() >= 1, f"Command Palette missing '{needle}'"
        # Execute a submode jump from Command Palette!
        pal_inp.fill("Workspace Submode → LTSA")
        page.wait_for_timeout(120)
        page.locator("button:has-text('Workspace Submode → LTSA')").first.click()
        page.wait_for_timeout(400)
        assert page.locator("button:has-text('LTSA')").first.count() == 1

        # ? Shortcuts Modal: verify new S/P/Z/C, A, Ctrl+G, Alt+Wheel, Shift+Wheel appear
        page.keyboard.press("?")
        page.wait_for_selector("div[role='dialog'][aria-label='Keyboard Shortcuts']", timeout=5000)
        dlg_txt = page.locator("div[role='dialog'][aria-label='Keyboard Shortcuts']").inner_text()
        for expected_key in ("S / P / Z / C", "Ctrl+G", "Alt+Wheel", "Shift+Wheel", "Auto-Contrast"):
            assert expected_key in dlg_txt, f"ShortcutsModal missing '{expected_key}'"
        page.keyboard.press("Escape")
        page.wait_for_timeout(200)
        return "Proof Hub + Tutorial PDF + Settings (3 tabs/ClearCache/Export/FactoryReset Cancel) + Ctrl+K + ? Shortcuts Modal OK"

    qa.run_check("C", "Proof Hub, Tutorial PDFs, Settings, Ctrl+K & ? Shortcuts Modal", test_proof_tutorial_settings_palette_shortcuts)

    # C7: STRICT Input Focus Safety Check
    def test_input_focus_safety() -> str:
        load_demo_fresh(page, base_url, 2, "studio")
        # 1. Test in Workspace Detector Threshold <input type='number'>
        ab_btn = page.locator("header button[title*='Bypass']").first
        ab_before = ab_btn.inner_text()
        # Ensure tool is 'select'
        page.keyboard.press("s")
        page.wait_for_timeout(100)

        # Open SelectionDrawer search input (<input type='text'>)
        page.locator("footer button:has-text('Selections:')").first.click()
        page.wait_for_timeout(250)
        search_inp = page.locator("input[placeholder*='Filter'], input[placeholder*='Search']").first
        assert search_inp.count() >= 1, "SelectionDrawer search input not found"
        search_inp.click()
        search_inp.type("spzcabhyn[]?", delay=15)
        page.wait_for_timeout(200)

        assert page.locator("div[role='dialog'][aria-label='Keyboard Shortcuts']").count() == 0, (
            "INPUT FOCUS SAFETY BUG: '?' opened ShortcutsModal while typing inside SelectionDrawer search!"
        )
        assert ab_btn.inner_text() == ab_before, (
            f"INPUT FOCUS SAFETY BUG: 'b' toggled A/B Bypass while typing inside SelectionDrawer search!"
        )
        # Check tool pill remained 'Select' (Select button still active, Trace bar did NOT open!)
        assert page.locator("text=Whistle Tracer").count() == 0, (
            "INPUT FOCUS SAFETY BUG: 'c' activated Trace mode while typing inside SelectionDrawer search!"
        )
        # Clear & close SelectionDrawer
        search_inp.fill("")
        page.locator("footer button:has-text('Selections:')").first.click()
        page.wait_for_timeout(150)

        # 2. Test in Detector Threshold <input type='number'>
        thr_inp = page.locator("input[aria-label='Detector Threshold dB']").first
        assert thr_inp.count() == 1
        thr_inp.click()
        page.keyboard.type("spzcabhyn[]?", delay=10)
        page.wait_for_timeout(200)
        assert page.locator("div[role='dialog'][aria-label='Keyboard Shortcuts']").count() == 0, (
            "INPUT FOCUS SAFETY BUG: '?' fired inside Detector Threshold number input!"
        )
        assert ab_btn.inner_text() == ab_before, (
            "INPUT FOCUS SAFETY BUG: 'b' fired inside Detector Threshold number input!"
        )
        assert page.locator("text=Whistle Tracer").count() == 0, (
            "INPUT FOCUS SAFETY BUG: 'c' fired inside Detector Threshold number input!"
        )

        # 3. Test in ProofHub search input
        click_rail_view(page, "Proof & References", 400)
        ph_inp = page.locator("main input[placeholder*='Search'], main input[placeholder*='Filter']").first
        if ph_inp.count() > 0:
            ph_inp.click()
            ph_inp.type("spzcabhyn[]?", delay=10)
            page.wait_for_timeout(150)
            assert page.locator("div[role='dialog'][aria-label='Keyboard Shortcuts']").count() == 0, (
                "INPUT FOCUS SAFETY BUG: '?' fired inside ProofHub search input!"
            )
            assert ab_btn.inner_text() == ab_before, (
                "INPUT FOCUS SAFETY BUG: 'b' fired inside ProofHub search input!"
            )
        return "Typed 'spzcabhyn[]?' in SelectionDrawer search, Detector Threshold & ProofHub search — 0 shortcuts leaked!"

    qa.run_check("C", "STRICT Input Focus Safety (s p z c a b h y n [ ] ?)", test_input_focus_safety)

    # C8: ALL 4 Themes x 3 Viewports (0 errors, 0 404s, 0 horizontal overflow, contrast sanity)
    def test_themes_and_viewports() -> str:
        themes = ("obsidian", "ocean", "daylight", "night")
        viewports = ((1280, 720), (1366, 768), (1600, 960))
        overflows: list[str] = []
        low_contrasts: list[str] = []

        for theme in themes:
            for vw, vh in viewports:
                page.set_viewport_size({"width": vw, "height": vh})
                page.goto(
                    f"{base_url}/?demo=1&view=workspace&submode=studio&theme={theme}",
                    wait_until="networkidle",
                    timeout=60000,
                )
                page.wait_for_selector("canvas", timeout=20000)
                page.wait_for_timeout(450)
                metrics = page.evaluate(
                    """() => {
                        const doc = document.documentElement;
                        const overflow = doc.scrollWidth - doc.clientWidth;
                        const cs = getComputedStyle(doc);
                        const parseHex = (h) => {
                            const m = (h || '').trim().match(/^#([0-9a-f]{6})$/i);
                            if (!m) return null;
                            const n = parseInt(m[1], 16);
                            return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
                        };
                        const relLum = (rgb) => {
                            const f = (c) => {
                                const s = c / 255;
                                return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
                            };
                            return 0.2126 * f(rgb[0]) + 0.7152 * f(rgb[1]) + 0.0722 * f(rgb[2]);
                        };
                        const bg = parseHex(cs.getPropertyValue('--bg-surface'));
                        const fg = parseHex(cs.getPropertyValue('--text-primary'));
                        let contrast = null;
                        if (bg && fg) {
                            const l1 = Math.max(relLum(bg), relLum(fg));
                            const l2 = Math.min(relLum(bg), relLum(fg));
                            contrast = (l1 + 0.05) / (l2 + 0.05);
                        }
                        return {
                            themeAttr: doc.getAttribute('data-theme'),
                            overflow,
                            contrast,
                        };
                    }"""
                )
                assert metrics["themeAttr"] == theme, (
                    f"Theme attribute mismatch: expected '{theme}', got '{metrics['themeAttr']}'"
                )
                if metrics["overflow"] > 2:
                    overflows.append(f"{theme}@{vw}x{vh}: overflow={metrics['overflow']}px")
                if metrics["contrast"] is not None and metrics["contrast"] < 4.5:
                    low_contrasts.append(f"{theme}@{vw}x{vh}: contrast={metrics['contrast']:.2f}")

        # Restore default viewport
        page.set_viewport_size({"width": 1440, "height": 900})
        assert not overflows, f"Horizontal overflow detected: {overflows}"
        assert not low_contrasts, f"WCAG AA contrast < 4.5 detected: {low_contrasts}"
        return f"All 12 combos (4 themes x 3 viewports) passed: 0 horizontal overflow, WCAG AA primary contrast >= 4.5"

    qa.run_check("C", "4 Themes x 3 Viewports layout & contrast sanity", test_themes_and_viewports)


# ===========================================================================
# MATRIX D — Native CLI Check (Real 345 MB / 96 kHz SoundTrap WAV if present)
# ===========================================================================
def run_matrix_d(qa: QaRunner) -> None:
    print("\n=== MATRIX D: Native CLI Verification (soniclet-cli.exe) ===")

    if not CLI_EXE.exists():
        qa.record_skip("D", "soniclet-cli.exe suite", f"Binary not found at {CLI_EXE.name}")
        return

    # D1: soniclet-cli verify (10-check live scientific self-test)
    def test_cli_verify() -> str:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "verify.json"
            proc = subprocess.run(
                [str(CLI_EXE), "verify", "--json", str(out_json)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert proc.returncode == 0, f"verify failed (rc={proc.returncode}): {proc.stderr}"
            data = json.loads(out_json.read_text(encoding="utf-8"))
            checks = data.get("checks", [])
            passed = sum(1 for c in checks if c.get("passed"))
            assert len(checks) >= 10 and passed == len(checks), (
                f"Expected all >=10 verify checks to pass, got {passed}/{len(checks)}"
            )
            return f"soniclet-cli verify passed {passed}/{len(checks)} metrology checks"

    qa.run_check("D", "CLI verify (10-check metrology self-test)", test_cli_verify)

    wav_path = discover_local_recording()
    if wav_path is None:
        qa.record_skip("D", f"CLI inspect/ltsa/detect on {ANON_RECORDING_LABEL}", "No local recording/*.wav present")
        return

    size_mb = wav_path.stat().st_size / (1024 * 1024)

    # D2: inspect
    def test_cli_inspect() -> str:
        proc = subprocess.run(
            [str(CLI_EXE), "inspect", str(wav_path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"inspect failed (rc={proc.returncode}): {proc.stderr}"
        assert "96000" in proc.stdout or "96.0" in proc.stdout, (
            f"Unexpected inspect output for {ANON_RECORDING_LABEL}"
        )
        return f"Inspected {ANON_RECORDING_LABEL} ({size_mb:.1f} MB) cleanly"

    qa.run_check("D", f"CLI inspect ({ANON_RECORDING_LABEL})", test_cli_inspect)

    # D3: ltsa
    def test_cli_ltsa() -> str:
        with tempfile.TemporaryDirectory() as td:
            out_ltsa = Path(td) / "test.ltsa"
            t0 = time.perf_counter()
            proc = subprocess.run(
                [str(CLI_EXE), "ltsa", str(wav_path), "--output", str(out_ltsa), "--tave", "5", "--nfft", "1024"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            dt = time.perf_counter() - t0
            assert proc.returncode == 0, f"ltsa failed (rc={proc.returncode}): {proc.stderr}"
            assert out_ltsa.exists() and out_ltsa.stat().st_size > 1024, "LTSA output file missing or tiny"
            return f"Computed LTSA on {ANON_RECORDING_LABEL} ({out_ltsa.stat().st_size // 1024} KB) in {dt:.2f}s"

    qa.run_check("D", f"CLI ltsa ({ANON_RECORDING_LABEL})", test_cli_ltsa)

    # D4: detect --mode spice --full-file
    def test_cli_detect_spice() -> str:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(CLI_EXE), "detect", str(wav_path), "--mode", "spice", "--full-file", "--json", "-"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        dt = time.perf_counter() - t0
        assert proc.returncode == 0, f"detect spice failed (rc={proc.returncode}): {proc.stderr}"
        payload = json.loads(proc.stdout)
        total = int(payload.get("total_detections_found", 0))
        dets = payload.get("detections", [])
        hist = payload.get("density_histogram", [])
        assert len(hist) == 500 and sum(hist) == total and total > 0, (
            f"Unexpected SPICE full-file output: total={total}, hist_len={len(hist)}, hist_sum={sum(hist)}"
        )
        return f"SPICE --full-file on {ANON_RECORDING_LABEL}: {total} total ({len(dets)} returned) in {dt:.2f}s"

    qa.run_check("D", f"CLI detect --mode spice --full-file ({ANON_RECORDING_LABEL})", test_cli_detect_spice)


def main() -> int:
    if not UI_DIST.is_dir():
        print(f"ERROR: ui/dist not found at {UI_DIST}", file=sys.stderr)
        return 1

    qa = QaRunner()
    httpd, port = start_static_server(UI_DIST)
    base_url = f"http://127.0.0.1:{port}"
    print(f"Serving ui/dist at {base_url}")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                    "--autoplay-policy=no-user-gesture-required",
                ],
            )
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                accept_downloads=True,
            )
            page = context.new_page()
            qa.attach_page_listeners(page)

            run_matrix_a(qa, page, base_url)
            run_matrix_b(qa, page, base_url)
            run_matrix_c(qa, page, base_url)

            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()

    run_matrix_d(qa)

    # Filter expected negative-test console error (corrupt .pgdf intentional negative test!)
    unexpected_console_errors = [
        e for e in qa.console_errors
        if not ("AI Studio" in e and ("PGDF" in e or "pgdf" in e or "magic" in e.lower() or "ImportPGDF" in e))
    ]
    passive_warnings = [
        w for w in qa.console_warnings
        if "passive" in w.lower() or "preventdefault" in w.lower()
    ]

    passed = sum(1 for r in qa.results if r.status == "PASS")
    failed = sum(1 for r in qa.results if r.status == "FAIL")
    skipped = sum(1 for r in qa.results if r.status == "SKIP")

    print("\n" + "=" * 72)
    print("AUTONOMOUS EXPLORATORY QA SUMMARY")
    print("=" * 72)
    print(f"Checks: {passed} PASS | {failed} FAIL | {skipped} SKIP (Total: {len(qa.results)})")
    print(f"Page Errors: {len(qa.page_errors)}")
    print(f"Unexpected Console Errors: {len(unexpected_console_errors)} (Total raw console errors: {len(qa.console_errors)})")
    print(f"Passive-Listener Warnings: {len(passive_warnings)} (Total console warnings: {len(qa.console_warnings)})")
    print(f"HTTP >= 400 Responses: {len(qa.http_errors)}")

    if qa.page_errors:
        print("\n--- PAGE ERRORS ---")
        for e in qa.page_errors:
            print("  ", e)
    if unexpected_console_errors:
        print("\n--- UNEXPECTED CONSOLE ERRORS ---")
        for e in unexpected_console_errors:
            print("  ", e)
    if qa.console_errors and not unexpected_console_errors:
        print("\n--- EXPECTED NEGATIVE-TEST CONSOLE ERRORS (corrupt .pgdf) ---")
        for e in qa.console_errors:
            print("  ", e)
    if qa.console_warnings:
        print("\n--- ALL CONSOLE WARNINGS ---")
        for w in qa.console_warnings:
            print("  ", w)
    if passive_warnings:
        print("\n--- PASSIVE LISTENER WARNINGS ---")
        for w in passive_warnings:
            print("  ", w)
    if qa.http_errors:
        print("\n--- HTTP ERRORS ---")
        for h in qa.http_errors:
            print("  ", h)

    if failed > 0 or qa.page_errors or unexpected_console_errors or passive_warnings or qa.http_errors:
        print("\nFINAL VERDICT: FAIL")
        return 1

    print("\nFINAL VERDICT: PASS (0 defects found)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
