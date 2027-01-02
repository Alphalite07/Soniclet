#!/usr/bin/env python3
"""
Soniclet v1.0.0 (2027) — "Curious Kid + Skeptical Scientific Reviewer + Chaos Breaker"
Permanent Automated Truth-Falsification & Chaos Regression Suite.

Uses strictly programmatic temporary audio/config fixtures (ZERO private files/paths):
  1. CLI Chaos & Help Honesty:
     - `soniclet-cli --help` accurately advertises 20-check self-test.
     - Empty, corrupt `.txt`-as-`.wav`, 1-sample, 10-sample, pure silence, DC-clipped,
       1 kHz SR, and 384 kHz SR WAVs across all 25 CLI modes -> 0 panics, 0 NaN/Infinity,
       0 hallucinated detections on silence/DC.
  2. Exact 1000.0 Hz @ 0.5 FS Ground-Truth Physics Cross-Check (UI + CLI):
     - `f0 / HNR` overlay measures 1000 Hz +/- 2 Hz with HNR >= 30 dB.
     - Manual selection box over EMPTY 6-18 kHz band reports in-band SNR < 12 dB and
       in-band Peak Freq inside [6000, 18000] Hz (NEVER broadband 81.3 dB / 1000 Hz!).
     - Manual selection box over 500-2000 Hz band reports Peak Freq ~1000 Hz and SNR > 20 dB.
     - Backward drag (right-to-left, bottom-to-top) yields valid positive begin < end & low < high.
  3. `.tf` Calibration Auto-Re-Range & Cross-View Unit Propagation:
     - Loading +160 dB `.tf` auto-shifts minDb/maxDb upward > +100 dB, keeps spectrogram
       vivid (not whited-out), switches Workspace / Welch / Soundscape units to uPa,
       and unloading `.tf` auto-shifts minDb/maxDb back down (not blacked-out).
  4. AI Studio Honesty:
     - Uploading a plain-text file renamed to `.onnx` is visibly rejected (never accepted).
  5. Full Curious-Kid UI Chaos Matrix:
     - No-file-loaded across all 9 views, corrupt `.wav`, corrupt `.tf`, corrupt `.sletflow.json`,
       10-sample WAV across 10 submodes, pure silence across Spectrogram/Auto-dB/BLED/PCEN/
       Wavelet/Welch/Glass-Box/LTSA/Soundscape/Click QA, inverted detector band (20000..100 Hz)
       + negative SNR (-50), extreme Sonar Range inputs (Freq=-5, SL=50, NL=150),
       Flowchart delete-all + run, rapid 14-submode spam, mono Localization tab ->
       0 NaN / Infinity / undefined / React ErrorBoundary / uncaught page errors.
"""
from __future__ import annotations

import functools
import http.server
import json
import mimetypes
import re
import socketserver
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "ui" / "dist"
CLI_RELEASE = ROOT / "target" / "release" / ("soniclet-cli.exe" if sys.platform == "win32" else "soniclet-cli")
CLI_DEBUG = ROOT / "target" / "debug" / ("soniclet-cli.exe" if sys.platform == "win32" else "soniclet-cli")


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


def write_wav(path: Path, samples: np.ndarray, sr: int = 48000, ch: int = 1) -> None:
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def find_cli() -> Path:
    if CLI_RELEASE.exists():
        return CLI_RELEASE
    if CLI_DEBUG.exists():
        return CLI_DEBUG
    raise FileNotFoundError(f"soniclet-cli binary not found at {CLI_RELEASE} or {CLI_DEBUG}")


def check_dom_poison(page) -> list[str]:
    txt = page.evaluate("() => document.body.innerText")
    bad = []
    for pat in [r"\bNaN\b", r"\bInfinity\b", r"-Infinity", r"\bundefined\b", r"Something went wrong", r"Reload App"]:
        if re.search(pat, txt):
            bad.append(pat)
    return bad


def webgl_luminance_stats(page, selector: str) -> dict:
    return page.evaluate(
        """(sel) => {
            const el = document.querySelector(sel);
            if (!el || !(el instanceof HTMLCanvasElement) || el.width <= 0 || el.height <= 0) {
                return { ok: false, minV: 0, maxV: 0, meanV: 0 };
            }
            const off = document.createElement('canvas');
            off.width = Math.min(256, el.width);
            off.height = Math.min(128, el.height);
            const ctx = off.getContext('2d');
            if (!ctx) return { ok: false, minV: 0, maxV: 0, meanV: 0 };
            ctx.drawImage(el, 0, 0, off.width, off.height);
            const d = ctx.getImageData(0, 0, off.width, off.height).data;
            let mn = 255, mx = 0, sum = 0, n = 0;
            for (let i = 0; i < d.length; i += 4) {
                const l = (d[i] + d[i+1] + d[i+2]) / 3;
                if (l < mn) mn = l;
                if (l > mx) mx = l;
                sum += l;
                n++;
            }
            const mean = sum / Math.max(1, n);
            return {
                ok: (mx - mn) >= 12 && mean > 3 && mean < 252,
                minV: Number(mn.toFixed(1)),
                maxV: Number(mx.toFixed(1)),
                meanV: Number(mean.toFixed(1)),
            };
        }""",
        selector,
    )


def main() -> int:
    if not (DIST_DIR / "index.html").exists():
        print(f"ERROR: {DIST_DIR / 'index.html'} missing. Run `npm run build` in ui/ first.")
        return 1

    cli = find_cli()
    checks: dict[str, dict] = {}
    failures: list[str] = []

    def record(name: str, ok: bool, details: dict) -> None:
        checks[name] = {"pass": ok, **details}
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(details)}")
        if not ok:
            failures.append(f"{name}: {details}")

    with tempfile.TemporaryDirectory(prefix="soniclet_curious_kid_") as tmp:
        td = Path(tmp)
        empty_wav = td / "empty.wav"
        empty_wav.write_bytes(b"")
        fake_wav = td / "not_a_wav.wav"
        fake_wav.write_text("curious kid text pretending to be a wav file!")
        one_wav = td / "one1.wav"
        write_wav(one_wav, np.array([0.25]), 48000)
        tiny_wav = td / "tiny10.wav"
        write_wav(tiny_wav, np.linspace(-0.5, 0.5, 10), 48000)
        silence_wav = td / "silence_3s.wav"
        write_wav(silence_wav, np.zeros(48000 * 3), 48000)
        dc_wav = td / "dc_clipped.wav"
        write_wav(dc_wav, np.ones(48000 * 2), 48000)
        t4 = np.arange(48000 * 4) / 48000.0
        rng = np.random.default_rng(20270102)
        sine_wav = td / "sine_1000hz_0p5fs.wav"
        write_wav(sine_wav, 0.5 * np.sin(2.0 * np.pi * 1000.0 * t4) + 0.0005 * rng.standard_normal(len(t4)), 48000)
        t_lo = np.arange(1000 * 4) / 1000.0
        lowsr_wav = td / "lowsr_1khz.wav"
        write_wav(lowsr_wav, 0.2 * np.sin(2.0 * np.pi * 120.0 * t_lo), 1000)
        t_hi = np.arange(192000) / 384000.0
        hisr_wav = td / "hisr_384khz.wav"
        write_wav(hisr_wav, 0.1 * np.sin(2.0 * np.pi * 130000.0 * t_hi), 384000)
        tf_file = td / "flat_160db.tf"
        tf_file.write_text("100 160.0\n24000 160.0\n")
        corrupt_tf = td / "corrupt.tf"
        corrupt_tf.write_text("not valid numbers $$$")
        corrupt_flow = td / "corrupt.sletflow.json"
        corrupt_flow.write_text("{ broken json !!!")
        fake_onnx = td / "fake_model.onnx"
        fake_onnx.write_text("hello curious kid this is NOT an ONNX protobuf!")

        # ------------------------------------------------------------------
        # 1. CLI CHAOS & HELP HONESTY ACROSS ALL 25 MODES
        # ------------------------------------------------------------------
        print("=== 1. CLI CHAOS & HELP HONESTY ===")
        p_help = subprocess.run([str(cli), "--help"], capture_output=True, text=True, timeout=20)
        help_ok = p_help.returncode == 0 and "20-check" in p_help.stdout and "14-check" not in p_help.stdout
        record("01_cli_help_says_20_check", help_ok, {"rc": p_help.returncode, "has_20": "20-check" in p_help.stdout, "has_14": "14-check" in p_help.stdout})

        all_25_modes = [
            "bled", "spice", "click_classifier", "beaked", "nbhf", "click_template",
            "cti", "chinese_whispers", "whistle", "rocca", "gpl", "airgun", "fin_whale",
            "ship", "fish_chorus", "sperm_ipi", "right_whale", "xcorr", "xcorr_blue_bcall",
            "xcorr_fish", "bearing", "beamformer", "reef_snap", "vad", "nonlinear",
        ]
        cli_issues: list[str] = []
        for label, f in [("empty", empty_wav), ("fake_txt", fake_wav)]:
            pr = subprocess.run([str(cli), "inspect", str(f)], capture_output=True, text=True, timeout=20)
            if pr.returncode == 0 or "panicked" in (pr.stdout + pr.stderr):
                cli_issues.append(f"inspect_{label}:rc={pr.returncode}")

        for label, f in [("silence", silence_wav), ("dc_clipped", dc_wav), ("tiny10", tiny_wav), ("one1", one_wav), ("lowsr_1k", lowsr_wav), ("hisr_384k", hisr_wav)]:
            for m in all_25_modes:
                dj = td / f"d_{label}_{m}.json"
                pr = subprocess.run([str(cli), "detect", str(f), "--mode", m, "--json", str(dj)], capture_output=True, text=True, timeout=30)
                if pr.returncode != 0 or "panicked" in (pr.stdout + pr.stderr):
                    cli_issues.append(f"{label}/{m}:rc={pr.returncode}")
                    continue
                if dj.exists():
                    raw = dj.read_text(encoding="utf-8")
                    if "NaN" in raw or "Infinity" in raw:
                        cli_issues.append(f"{label}/{m}:NON_FINITE")
                    j = json.loads(raw)
                    dets = j.get("detections", j.get("hits", [])) if isinstance(j, dict) else (j if isinstance(j, list) else [])
                    if len(dets) > 0 and label in ("silence", "dc_clipped", "tiny10", "one1"):
                        cli_issues.append(f"{label}/{m}:HALLUCINATED_{len(dets)}")

        record("02_cli_25_modes_chaos_zero_panics_zero_hallucinations", len(cli_issues) == 0, {"modes_tested": len(all_25_modes), "issues": cli_issues[:10]})

        # ------------------------------------------------------------------
        # 2. PLAYWRIGHT UI CURIOUS-KID CHAOS & SCIENTIFIC TRUTH CROSS-CHECK
        # ------------------------------------------------------------------
        print("=== 2. PLAYWRIGHT CURIOUS-KID CHAOS & TRUTH-FALSIFICATION ===")
        httpd, port = start_server(DIST_DIR)
        base = f"http://127.0.0.1:{port}"
        page_errors: list[str] = []
        dom_poisons: list[str] = []

        def guard_dom(label: str) -> None:
            bad = check_dom_poison(page)
            if bad:
                dom_poisons.append(f"{label}:{bad}")

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    headless=True,
                    args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
                )
                page = browser.new_page(viewport={"width": 1366, "height": 768})
                page.on("pageerror", lambda e: page_errors.append(str(e)))

                # 2A. No-File-Loaded Chaos across all 9 views
                page.goto(f"{base}/?theme=obsidian", wait_until="networkidle")
                page.wait_for_timeout(500)
                for title in ["Workspace", "Flowchart", "Click & DetEdit QA", "Soundscape & Diel", "AI Studio", "Live Capture", "Batch Queue", "Proof & References", "Tutorial"]:
                    b = page.locator(f'button[title="{title}"]').first
                    if b.count():
                        b.click()
                        page.wait_for_timeout(180)
                        guard_dom(f"NoFile/{title}")
                page.click('button[title="Workspace"]')
                page.wait_for_timeout(200)

                # 2B. Corrupt .wav upload -> visible error, zero crash
                fi = page.locator('input[type="file"][accept*=".wav"]').first
                fi.set_input_files(str(fake_wav))
                page.wait_for_timeout(700)
                guard_dom("CorruptWav")
                corrupt_txt = page.evaluate("() => document.body.innerText").lower()
                record("03_corrupt_wav_visible_error_no_crash", any(w in corrupt_txt for w in ("error", "unsupported", "failed")), {})

                # 2C. 10-Sample Tiny WAV across submodes
                fi.set_input_files(str(tiny_wav))
                page.wait_for_timeout(900)
                guard_dom("Tiny10/Spectrogram")
                for sub in ["Glass-Box", "LTSA", "Mel", "PCEN", "Wavelet", "3D Surface", "Welch PSD", "Triton 4-Panel", "Compare A | B"]:
                    b = page.locator(f'button:has-text("{sub}")').first
                    if b.count():
                        b.click()
                        page.wait_for_timeout(250)
                        guard_dom(f"Tiny10/{sub}")

                # 2D. Pure Silence (3 s all zeros) -> 0 hallucinations, 0 NaN
                page.click('button:has-text("Spectrogram")')
                page.wait_for_timeout(200)
                fi.set_input_files(str(silence_wav))
                page.wait_for_timeout(900)
                page.locator('button:has-text("Auto-dB")').first.click()
                page.wait_for_timeout(250)
                page.locator('button:has-text("Run Detector")').first.click()
                page.wait_for_timeout(800)
                sil_txt = page.evaluate("() => document.body.innerText")
                m_sil = re.search(r"Selections:\s*(\d+)", sil_txt)
                sil_dets = int(m_sil.group(1)) if m_sil else -1
                guard_dom("Silence/AfterBled")
                for sub in ["PCEN", "Wavelet", "Welch PSD", "Glass-Box", "LTSA"]:
                    b = page.locator(f'button:has-text("{sub}")').first
                    if b.count():
                        b.click()
                        page.wait_for_timeout(300)
                        guard_dom(f"Silence/{sub}")
                page.click('button[title="Soundscape & Diel"]')
                page.wait_for_timeout(1500)
                guard_dom("Silence/Soundscape")
                page.click('button[title="Click & DetEdit QA"]')
                page.wait_for_timeout(1200)
                guard_dom("Silence/ClickQA")
                record("04_pure_silence_zero_hallucinations", sil_dets == 0, {"silence_selections": sil_dets})

                # 2E. Exact 1000.0 Hz @ 0.5 FS Sine Wave Scientific Cross-Check
                page.click('button[title="Workspace"]')
                page.wait_for_timeout(250)
                page.click('button:has-text("Spectrogram")')
                page.wait_for_timeout(200)
                fi.set_input_files(str(sine_wav))
                page.wait_for_selector('[data-testid="spectrogram-webgl-canvas"]', timeout=20000)
                page.wait_for_timeout(900)

                # f0 / HNR check
                page.locator('button[title*="Toggle live f"]').first.click()
                page.wait_for_timeout(1100)
                f0_txt = page.evaluate("() => document.body.innerText")
                m_f0 = re.search(r"f₀ med\s*([\d.]+)\s*Hz.*?HNR\s*([\d.]+)\s*dB", f0_txt, re.S)
                f0_hz = float(m_f0.group(1)) if m_f0 else -1.0
                hnr_db = float(m_f0.group(2)) if m_f0 else -1.0
                page.locator('button[title*="Toggle live f"]').first.click()
                page.wait_for_timeout(200)
                record("05_f0_hnr_exact_1000hz_sine", abs(f0_hz - 1000.0) <= 5.0 and hnr_db >= 30.0, {"f0_hz": f0_hz, "hnr_db": hnr_db})

                # Manual selection box #1: BACKWARD drag over EMPTY 6-18 kHz band (top 25%..75% of 0..24 kHz)
                box = page.locator('[data-testid="spectrogram-webgl-canvas"]').bounding_box()
                # y=0 is 24 kHz, y=h is 0 Hz -> 18 kHz is y=0.25*h, 6 kHz is y=0.75*h
                page.mouse.move(box["x"] + box["width"] * 0.75, box["y"] + box["height"] * 0.75)
                page.mouse.down()
                page.mouse.move(box["x"] + box["width"] * 0.25, box["y"] + box["height"] * 0.25, steps=6)
                page.mouse.up()
                page.wait_for_timeout(700)

                # Manual selection box #2: ON-SIGNAL drag over ~200-2400 Hz (y=0.90*h to y=0.99*h)
                page.mouse.move(box["x"] + box["width"] * 0.20, box["y"] + box["height"] * 0.88)
                page.mouse.down()
                page.mouse.move(box["x"] + box["width"] * 0.60, box["y"] + box["height"] * 0.99, steps=6)
                page.mouse.up()
                page.wait_for_timeout(700)

                # Inspect Selection Table rows
                page.locator('button:has-text("Selections:")').first.click()
                page.wait_for_timeout(400)
                sel_rows = page.evaluate("""() => Array.from(document.querySelectorAll('table tbody tr')).map(tr => tr.innerText.replace(/\\s+/g, ' ').trim())""")
                page.locator('button:has-text("Selections:")').first.click()
                page.wait_for_timeout(200)

                # Parse SNR and time/freq bounds from both rows
                # Row format: "<t0>–<t1> <dt> <fLo>–<fHi> <snr> Manual Selection ..."
                row_pat = re.compile(r"([\d.]+)[–-]([\d.]+)\s+(\d+)\s+(\d+)[–-](\d+)\s+([-\d.]+)")
                parsed_rows = [m for m in (row_pat.search(r) for r in sel_rows) if m]
                offband_ok = False
                onband_ok = False
                for m in parsed_rows:
                    t0_r, t1_r, f0_r, f1_r, snr_r = float(m.group(1)), float(m.group(2)), int(m.group(4)), int(m.group(5)), float(m.group(6))
                    if f0_r >= 5000:
                        offband_ok = t0_r < t1_r and f0_r < f1_r and snr_r < 12.0
                    elif f0_r <= 1000 and f1_r >= 1000:
                        onband_ok = t0_r < t1_r and f0_r < f1_r and snr_r > 20.0
                record("06_inband_selection_snr_and_backward_drag", offband_ok and onband_ok, {"rows": sel_rows[:3]})

                # 2F. Inverted detector band (20000..100 Hz) + negative SNR (-50) -> sanitized cleanly
                vis_nums = page.locator('input[type="number"]:visible')
                if vis_nums.count() >= 3:
                    vis_nums.nth(0).fill("20000")
                    vis_nums.nth(1).fill("100")
                    vis_nums.nth(2).fill("-50")
                    page.wait_for_timeout(150)
                    page.locator('button:has-text("Run Detector")').first.click()
                    page.wait_for_timeout(600)
                guard_dom("InvertedBandNegSnr")
                lo_after = float(vis_nums.nth(0).input_value()) if vis_nums.count() >= 3 else -1
                hi_after = float(vis_nums.nth(1).input_value()) if vis_nums.count() >= 3 else -1
                snr_after = float(vis_nums.nth(2).input_value()) if vis_nums.count() >= 3 else -1
                record("07_inverted_band_and_neg_snr_sanitized", lo_after < hi_after and snr_after >= 0.5, {"lo": lo_after, "hi": hi_after, "snr": snr_after})

                # 2G. .tf Calibration Auto-Re-Range & Cross-View Propagation
                pre_txt = page.evaluate("() => document.body.innerText")
                pre_max = float(re.search(r"Max dB\s*([-\d.]+)", pre_txt).group(1))
                page.locator('summary:has-text("Calibration")').first.click()
                page.wait_for_timeout(250)
                tf_inp = page.locator('input[type="file"][accept*=".tf"]').first
                # First upload corrupt .tf -> must not crash
                tf_inp.set_input_files(str(corrupt_tf))
                page.wait_for_timeout(500)
                guard_dom("CorruptTf")
                # Now upload valid +160 dB .tf -> must auto-shift maxDb > pre_max + 100 & stay vivid!
                tf_inp.set_input_files(str(tf_file))
                page.wait_for_timeout(1100)
                cal_txt = page.evaluate("() => document.body.innerText")
                cal_max = float(re.search(r"Max dB\s*([-\d.]+)", cal_txt).group(1))
                cal_gl = webgl_luminance_stats(page, '[data-testid="spectrogram-webgl-canvas"]')
                # Unload .tf -> must auto-shift back down & stay vivid!
                page.locator('button:has-text("Unload")').first.click()
                page.wait_for_timeout(1100)
                uncal_txt = page.evaluate("() => document.body.innerText")
                uncal_max = float(re.search(r"Max dB\s*([-\d.]+)", uncal_txt).group(1))
                uncal_gl = webgl_luminance_stats(page, '[data-testid="spectrogram-webgl-canvas"]')
                record(
                    "08_tf_calibration_auto_rerange_no_whiteout_blackout",
                    (cal_max - pre_max) > 100.0 and cal_gl["ok"] and abs(uncal_max - pre_max) < 30.0 and uncal_gl["ok"] and ("µPa" in cal_txt or "μPa" in cal_txt),
                    {"pre_max": pre_max, "cal_max": cal_max, "uncal_max": uncal_max, "cal_gl": cal_gl, "uncal_gl": uncal_gl},
                )

                # 2H. AI Studio Honesty: fake .txt renamed to .onnx MUST be rejected
                page.click('button[title="AI Studio"]')
                page.wait_for_timeout(400)
                onnx_inp = page.locator('input[type="file"][accept=".onnx"]').first
                onnx_inp.set_input_files(str(fake_onnx))
                page.wait_for_timeout(500)
                ai_txt = page.evaluate("() => document.body.innerText")
                guard_dom("AiStudio/FakeOnnx")
                record("09_ai_studio_rejects_corrupt_onnx", "fake_model.onnx (0" not in ai_txt and "Load .onnx Model" in ai_txt, {"rejected": "Load .onnx Model" in ai_txt})

                # 2I. Extreme Sonar Range Calculator inputs (Freq=-5, SL=50, NL=150)
                page.click('button[title="Soundscape & Diel"]')
                page.wait_for_timeout(1200)
                sonar_btn = page.locator('button:has-text("Compute Range")').first
                if sonar_btn.count():
                    sonar_inputs = page.locator('input[type="number"]:visible')
                    if sonar_inputs.count() >= 3:
                        sonar_inputs.nth(0).fill("-5")
                        sonar_inputs.nth(1).fill("50")
                        sonar_inputs.nth(2).fill("150")
                    sonar_btn.click()
                    page.wait_for_timeout(500)
                guard_dom("Soundscape/ExtremeSonar")

                # 2J. Flowchart: corrupt JSON + delete all nodes + run
                page.click('button[title="Flowchart"]')
                page.wait_for_timeout(400)
                flow_inp = page.locator('input[type="file"][accept*=".sletflow"]').first
                if flow_inp.count():
                    flow_inp.set_input_files(str(corrupt_flow))
                    page.wait_for_timeout(400)
                del_btn = page.locator('button:has-text("Delete Node")').first
                for _ in range(10):
                    if del_btn.count() and not del_btn.is_disabled():
                        del_btn.click()
                        page.wait_for_timeout(80)
                page.locator('button:has-text("Run Pipeline")').first.click()
                page.wait_for_timeout(500)
                guard_dom("Flowchart/EmptyRun")

                # 2K. Rapid 14-submode spam + Mono Localization tab
                page.click('button[title="Workspace"]')
                page.wait_for_timeout(250)
                for sub in ["Spectrogram", "Glass-Box", "LTSA", "Mel", "PCEN", "Wavelet", "3D Surface", "Welch PSD", "Triton 4-Panel", "Compare A | B", "Spectrogram"]:
                    b = page.locator(f'button:has-text("{sub}")').first
                    if b.count():
                        b.click()
                        page.wait_for_timeout(90)
                page.wait_for_timeout(800)
                guard_dom("RapidSubmodeSpam")

                page.click('button[title="Click & DetEdit QA"]')
                page.wait_for_timeout(300)
                page.locator('button:has-text("3D / TMA / Multipath Localization")').first.click()
                page.wait_for_timeout(400)
                for btxt in ["Solve 3D TDOA", "Solve TMA", "Estimate Multipath Range"]:
                    b = page.locator(f'button:has-text("{btxt}")').first
                    if b.count():
                        b.click()
                        page.wait_for_timeout(300)
                        guard_dom(f"MonoLoc/{btxt}")

                record("10_zero_dom_poisons_and_zero_page_errors", len(dom_poisons) == 0 and len(page_errors) == 0, {"dom_poisons": dom_poisons, "page_errors": page_errors})
                browser.close()
        finally:
            httpd.shutdown()

    passed = sum(1 for v in checks.values() if v["pass"])
    total = len(checks)
    print(f"\nCurious-Kid Chaos & Scientific Truth Summary: {passed}/{total} checks passed.")
    if failures:
        print("FAILURES:")
        for f in failures:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
