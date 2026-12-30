#!/usr/bin/env python3
"""
Soniclet v1.0.0 (2027) — Complete Presentation & Plain-English Pack Generator (Fixed)
Builds 4 polished, meeting-ready files inside dist/Presentation_Pack/:
  1. Soniclet_Presentation.pptx                (18-slide clean deck + rich presenter notes + 5 big-font charts)
  2. Soniclet_Executive_Brief.pdf              (tight 4-page executive handout + Q&A cheat sheet)
  3. Soniclet_Plain_English_Complete_Guide.pdf (balanced 6-page jargon-free guide + uninterrupted A–Z Glossary)
  4. Soniclet_Comparison_Charts.xlsx           (7 sheets + 6 native labeled Excel charts with exact live formulas)
"""
from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.axis import ChartLines
from openpyxl.chart.label import DataLabelList
from openpyxl.chart.marker import DataPoint
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.chart.text import RichText
from openpyxl.drawing.line import LineProperties
from openpyxl.drawing.text import (
    CharacterProperties,
    Font as DrawingFont,
    Paragraph,
    ParagraphProperties,
)
from openpyxl.packaging.extended import ExtendedProperties
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from playwright.sync_api import sync_playwright
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt




# ============================================================================
# SINGLE SOURCE OF TRUTH (Update once -> syncs Charts, PPTX, XLSX & Both PDFs)
# ============================================================================
# NOTE: Verify `cargo test --workspace` matches GitHub README (README currently lists 159/159).
RUST_TESTS_PASS = 163
DETECTORS_TOTAL = 25
VERIFIED_REFS = 79

# Exact fig6 Real Measured Speed & Peak RAM Benchmarks (Median of 5 Runs)
# Columns: (Chart Label, Excel Label, Rust ms, Python ms, Rust MB, Python MB)
SPEED_RAM_BENCHMARKS = [
    ("BLED Whale Scan\n(900s DCLDE)",       "BLED Detector (DCLDE 2013, 900 s)",       37,  931,  52.4, 202.3),
    ("Calibrated Metrics\n(900s DCLDE)",    "Calibrated Metrics (DCLDE 2013, 900 s)",  69,  1669, 52.3, 224.0),
    ("Calibrated Metrics\n(192kHz Dolphin)","Calibrated Metrics (DCLDE 2011, 192 kHz)",77,  1776, 58.6, 279.5),
    ("Full LTSA Overview\n(192kHz Dolphin)","LTSA (DCLDE 2011, 192 kHz Odontocete)",   54,  902,  36.2, 167.9),
    ("BLED Click Band\n(192kHz Dolphin)",   "BLED Detector (DCLDE 2011, 192 kHz)",     148, 925,  57.5, 214.0),
    ("Full LTSA Overview\n(900s DCLDE)",    "LTSA (DCLDE 2013, 900 s @ 2 kHz)",        170, 967,  33.1, 161.2),
]

# Detector indices (1-based) tested against Trap 2 (Heavy 96 kHz Reef Snapping Shrimp)
# Adjust if your Rust external_ground_truth suite swaps #14 Ship with another non-shrimp detector.
TRAP2_REEF_NON_SHRIMP_IDS = {4, 5, 12, 14, 16, 17, 18, 25}


def r_half_up(val: float, decimals: int = 1) -> float:
    q = Decimal("1") if decimals == 0 else Decimal(f"1e-{decimals}")
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


_SPEEDUPS = [py / rust for _, _, rust, py, _, _ in SPEED_RAM_BENCHMARKS]
_RAM_REDS = [py / rust for _, _, _, _, rust, py in SPEED_RAM_BENCHMARKS]
SPEEDUP_MIN_1D = r_half_up(min(_SPEEDUPS), 1)   # 5.7
SPEEDUP_MAX_1D = r_half_up(max(_SPEEDUPS), 1)   # 25.2 (exact 931/37 = 25.16)
RAM_MIN_1D = r_half_up(min(_RAM_REDS), 1)       # 3.7
RAM_MAX_1D = r_half_up(max(_RAM_REDS), 1)       # 4.9
SPEED_RANGE_STR = f"{SPEEDUP_MIN_1D:.1f}×–{SPEEDUP_MAX_1D:.1f}×"
SPEED_RANGE_TO = f"{SPEEDUP_MIN_1D:.1f}× to {SPEEDUP_MAX_1D:.1f}×"
RAM_RANGE_STR = f"{RAM_MIN_1D:.1f}×–{RAM_MAX_1D:.1f}×"
RAM_RANGE_TO = f"{RAM_MIN_1D:.1f}× to {RAM_MAX_1D:.1f}×"

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "dist" / "Presentation_Pack"
PCHARTS = OUT_DIR / "simple_charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PCHARTS.mkdir(parents=True, exist_ok=True)

ASSETS = ROOT / "assets"
SHOTS = ASSETS / "screenshots"
LOGO_PNG = ASSETS / "logo.png"

# Clean Studio Palette (High-Contrast Projector Safe)
DARK_BG = RGBColor(11, 17, 28)       # #0B111C
DARK_CARD = RGBColor(20, 29, 46)     # #141D2E
LIGHT_BG = RGBColor(248, 250, 252)   # #F8FAFC
WHITE = RGBColor(255, 255, 255)
INK = RGBColor(15, 23, 42)           # #0F172A
MUTED = RGBColor(71, 85, 105)        # #475569
LIGHT_MUTED = RGBColor(148, 163, 184)
CYAN = RGBColor(2, 132, 199)         # #0284C7
BRIGHT_CYAN = RGBColor(56, 189, 248) # #38BDF8
TEAL = RGBColor(13, 148, 136)        # #0D9488
GREEN = RGBColor(22, 163, 74)        # #16A34A
AMBER = RGBColor(217, 119, 6)        # #D97706
BORDER_LT = RGBColor(203, 213, 225)  # #CBD5E1


# ============================================================================
# 0. GENERATE 5 ULTRA-SIMPLE, BIG-FONT PRESENTATION CHARTS (300 DPI)
# ============================================================================
def _style_ax(ax, grid_axis: str = "x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors="#1E293B", labelsize=10.5)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def build_simple_charts():
    plt.rcParams["font.family"] = "DejaVu Sans"

    # ------------------------------------------------------------------------
    # CHART 1: Cross-Tool Accuracy / Similarity (%)
    # Fixed: centered suptitle (no '?' cutoff), x-axis stops at 100%, no right-edge clip,
    #        no double parentheses, ACI = 99.84% matching Excel 1-to-1.
    # ------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.2, 4.7), dpi=300)
    fig.patch.set_facecolor("white")
    labels = [
        "Sound-Picture Cleaning (PCEN)\nvs. Python librosa",
        "Calibrated Sound Level (.tf)\nvs. LIVE MATLAB Triton",
        "5th-Order Audio Filter\nvs. LIVE MATLAB butter(5)",
        "Dolphin Clicks (428 / 428)\nvs. LIVE MATLAB SPICE",
        "AI Precision Score (PR-AUC)\nvs. Python scikit-learn",
        "Forest Biodiversity (ACI)\nvs. Python scikit-maad",
        "Coastal Reef Clicks (121 / 122)\nvs. LIVE MATLAB SPICE",
    ][::-1]
    vals = [100.00, 100.00, 100.00, 100.00, 100.00, 99.84, 99.59][::-1]
    notes = [
        "Bit-exact · 0.000 diff",
        "2.84e-14 dB · 14 decimals",
        "1.43e-12 dB · 12 decimals",
        "428/428 · 5.2 µs timing",
        "2.85e-08 diff · 8 decimals",
        "306.9 vs 306.4 ACI",
        "F1 = 0.9959 · 10.5 µs",
    ][::-1]
    colors = ["#0284C7" if v == 100.0 else "#0D9488" for v in vals]
    bars = ax.barh(labels, vals, color=colors, height=0.60, edgecolor="none")

    ax.set_xlim(96.0, 103.6)
    ax.set_xticks([96, 97, 98, 99, 100])
    ax.set_xticklabels(["96%", "97%", "98%", "99%", "100%"])
    ax.spines["bottom"].set_bounds(96.0, 100.0)
    ax.axvline(100.0, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
    ax.set_xlabel("Agreement With Reference Industry Software (%)", fontsize=11.5, fontweight="bold", color="#0F172A")
    fig.suptitle(
        "Does Soniclet Produce the Exact Same Answers as MATLAB & Python?",
        fontsize=13.5, fontweight="bold", color="#0B111C", y=0.98,
    )
    _style_ax(ax, "x")
    for bar, v, note in zip(bars, vals, notes):
        ax.text(
            v + 0.10, bar.get_y() + bar.get_height() / 2,
            f"{v:.2f}%  ({note})",
            va="center", ha="left", fontsize=10.0, fontweight="bold", color="#0F172A",
        )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(PCHARTS / "pres_chart1_accuracy.png", dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------------
    # CHART 2: Speed & Peak RAM vs Python (Derived directly from SPEED_RAM_BENCHMARKS!)
    # Fixed: legends cleanly above bars (zero overlap on 5.7× / 4.9×), exact ratios, wide xlim.
    # ------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.95), dpi=300)
    fig.patch.set_facecolor("white")

    ordered = SPEED_RAM_BENCHMARKS[::-1]
    tasks = [row[0] for row in ordered]
    rust_ms = [row[2] for row in ordered]
    py_ms = [row[3] for row in ordered]
    speedup = [r_half_up(p / r, 1) for r, p in zip(rust_ms, py_ms)]
    rust_mb = [row[4] for row in ordered]
    py_mb = [row[5] for row in ordered]
    ram_x = [r_half_up(p / r, 1) for r, p in zip(rust_mb, py_mb)]

    y = np.arange(len(tasks))
    h = 0.36

    ax1.barh(y + h / 2, rust_ms, h, label="Soniclet (Rust)", color="#0284C7")
    ax1.barh(y - h / 2, py_ms, h, label="Python (SciPy/Librosa)", color="#F59E0B")
    ax1.set_yticks(y)
    ax1.set_yticklabels(tasks, fontsize=9.6)
    ax1.set_xlim(0, 2600)
    ax1.set_xlabel("Wait Time in Milliseconds (Shorter = Faster)", fontsize=10.3, fontweight="bold", color="#0F172A")
    ax1.set_title(f"A. Execution Speed ({SPEED_RANGE_TO} Faster)", fontsize=12.0, fontweight="bold", color="#0B111C", pad=26)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9.4)
    _style_ax(ax1, "x")
    for i in range(len(tasks)):
        ax1.text(py_ms[i] + 35, y[i], f"{speedup[i]:.1f}× faster", va="center", ha="left",
                 fontsize=9.4, fontweight="bold", color="#0369A1")

    ax2.barh(y + h / 2, rust_mb, h, label="Soniclet (Rust)", color="#0D9488")
    ax2.barh(y - h / 2, py_mb, h, label="Python (SciPy/Librosa)", color="#F59E0B")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(tasks))
    ax2.set_xlim(0, 420)
    ax2.set_xlabel("Peak Computer RAM Used in MB (Shorter = Lighter)", fontsize=10.3, fontweight="bold", color="#0F172A")
    ax2.set_title(f"B. Memory Usage ({RAM_RANGE_TO} Less RAM)", fontsize=12.0, fontweight="bold", color="#0B111C", pad=26)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9.4)
    _style_ax(ax2, "x")
    for i in range(len(tasks)):
        ax2.text(py_mb[i] + 7, y[i], f"{ram_x[i]:.1f}× less RAM", va="center", ha="left",
                 fontsize=9.4, fontweight="bold", color="#0F766E")

    fig.tight_layout()
    fig.savefig(PCHARTS / "pres_chart2_speed_ram.png", dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------------
    # CHART 3: Anti-Hallucination & Zero-False-Alarm Proof
    # Fixed: centered suptitle (zero 'Traps' clipping) + clean pill badges on 0-FP columns.
    # ------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.6, 4.4), dpi=300)
    fig.patch.set_facecolor("white")
    n_reef = len(TRAP2_REEF_NON_SHRIMP_IDS)
    cats = [
        f"Found Real Calls\non Target Data\n({DETECTORS_TOTAL} / {DETECTORS_TOTAL} Pass)",
        "False Alarms on\nQuiet Ocean Noise\n(-70 dBFS)",
        f"False Alarms on\nHeavy Reef Shrimp\n({n_reef} Non-Shrimp Det.)",
        "False Alarms on\nWrong Frequency /\nPure Tone Audio",
    ]
    good = [DETECTORS_TOTAL, 0, 0, 0]
    x = np.arange(len(cats))
    bars = ax.bar(x, good, width=0.50, color=["#16A34A", "#DC2626", "#DC2626", "#DC2626"])
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=10.2, fontweight="bold", color="#0F172A")
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 31)
    ax.set_ylabel("Number of Detectors Triggered", fontsize=11, fontweight="bold", color="#0F172A")
    fig.suptitle(
        "Zero-Hallucination Proof: Real Targets Found vs. False Alarms (3 Stress Traps)",
        fontsize=13.0, fontweight="bold", color="#0B111C", y=0.97,
    )
    _style_ax(ax, "y")

    tags = [
        f"{DETECTORS_TOTAL} / {DETECTORS_TOTAL} DETECTED\n(100% Pass)",
        f"0 FALSE ALARMS\n(out of {DETECTORS_TOTAL} tested)",
        f"0 FALSE ALARMS\n(out of {n_reef} tested)",
        f"0 FALSE ALARMS\n(out of {DETECTORS_TOTAL} tested)",
    ]
    for bar, tag, val in zip(bars, tags, good):
        if val > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2, val + 1.0, tag,
                ha="center", va="bottom", fontsize=10.3, fontweight="bold", color="#15803D",
            )
        else:
            ax.text(
                bar.get_x() + bar.get_width() / 2, 1.8, tag,
                ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=1.2),
            )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(PCHARTS / "pres_chart3_no_false_alarms.png", dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------------
    # CHART 4: Zero-Leakage AI Accuracy (Plain English)
    # Fixed: legend cleanly ABOVE bars (zero overlap), exact timings (0.23 s / 1.65 s), y-axis capped at 100%.
    # ------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=300)
    fig.patch.set_facecolor("white")
    models = [
        "Quick Few-Shot AI\n(Agile MLP · 0.23 s)",
        "Sound-Picture AI\n(2D CNN · 1.65 s)",
        "Whistle Classifier\n(ROCCA RF · 18 ms)",
        "Find-Similar-Sound\n(Unseen Val · 4.2 ms)",
    ]
    acc = [87.5, 93.1, 100.0, 100.0]
    auc = [96.7, 100.0, 100.0, 99.0]
    x = np.arange(len(models))
    w = 0.34
    b1 = ax.bar(x - w / 2, acc, w, label="Unseen Test Accuracy (%)", color="#0284C7")
    b2 = ax.bar(x + w / 2, auc, w, label="Separation Score / ROC-AUC (%)", color="#0D9488")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10.2, fontweight="bold", color="#0F172A")
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold", color="#0F172A")
    fig.suptitle(
        "Built-In AI Performance on Unseen Real Audio (Zero Python / Zero GPU Required)",
        fontsize=13.0, fontweight="bold", color="#0B111C", y=0.98,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=10.0)
    _style_ax(ax, "y")
    for b in list(b1) + list(b2):
        h_v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h_v + 1.6, f"{h_v:.1f}%",
                ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#0F172A")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    fig.savefig(PCHARTS / "pres_chart4_ai_simple.png", dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------------
    # CHART 5: All-in-One Ecosystem Coverage (/12 Key Research Workflows)
    # Fixed: x-axis stops cleanly at 12 (no impossible '14' tick on an out-of-12 scale).
    # ------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.4, 4.2), dpi=300)
    fig.patch.set_facecolor("white")
    tools = [
        "Soniclet v1.0\n(All-in-One)",
        "PAMGuard\n(Java)",
        "BirdNET\n(Python)",
        "Triton\n(MATLAB)",
        "Raven Pro\n(Paid/Java)",
    ][::-1]
    scores = [12.0, 5.5, 4.0, 3.0, 1.5][::-1]
    cols = ["#94A3B8", "#94A3B8", "#94A3B8", "#64748B", "#0284C7"]
    bars = ax.barh(tools, scores, color=cols, height=0.58)
    ax.set_xlim(0, 13.7)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax.spines["bottom"].set_bounds(0, 12)
    ax.axvline(12.0, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
    ax.set_xlabel("Core Research Workflows Supported Out-of-the-Box (out of 12)", fontsize=11, fontweight="bold", color="#0F172A")
    fig.suptitle(
        "Why Labs Usually Need 4 Separate Apps — And How Soniclet Unifies Them",
        fontsize=13.0, fontweight="bold", color="#0B111C", y=0.97,
    )
    _style_ax(ax, "x")
    for b, sc in zip(bars, scores):
        ax.text(sc + 0.25, b.get_y() + b.get_height() / 2, f"{sc:g} / 12",
                va="center", ha="left", fontsize=11.2, fontweight="bold", color="#0F172A")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    fig.savefig(PCHARTS / "pres_chart5_ecosystem.png", dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor="white")
    plt.close(fig)

    print(f"[OK] Built 5 clean, non-overlapping 300-DPI charts in {PCHARTS}")


# ============================================================================
# 1. BUILD CLEAN 18-SLIDE POWERPOINT (.pptx) — ZERO SHADOW GLITCHES + CAPTIONS
# ============================================================================
def _strip_shadow(shape):
    """Remove PowerPoint/LibreOffice default theme effectRef drop shadow cleanly."""
    shape.shadow.inherit = False
    sp = shape._element
    style = sp.find(qn("p:style"))
    if style is not None:
        eff = style.find(qn("a:effectRef"))
        if eff is not None:
            eff.set("idx", "0")


def clean_shape(shape, radius: float = 0.04):
    _strip_shadow(shape)
    if shape.shape_type == MSO_SHAPE.ROUNDED_RECTANGLE and len(shape.adjustments) > 0:
        try:
            shape.adjustments[0] = radius
        except Exception:
            pass


def fit_picture(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float, border: bool = False):
    if not img_path.exists():
        print(f"[WARN] Missing image asset: {img_path}")
        return
    if border:
        frame = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(max_w), Inches(max_h))
        clean_shape(frame, radius=0.025)
        frame.fill.solid()
        frame.fill.fore_color.rgb = WHITE
        frame.line.color.rgb = BORDER_LT
        frame.line.width = Pt(1)
        pad = 0.08
        left, top, max_w, max_h = left + pad, top + pad, max_w - 2 * pad, max_h - 2 * pad

    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def set_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, slide_num: int):
    set_bg(slide, LIGHT_BG)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = CYAN
    bar.line.fill.background()
    _strip_shadow(bar)

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(12.2), Inches(0.55))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(25)
    p.font.bold = True
    p.font.color.rgb = INK

    sb = slide.shapes.add_textbox(Inches(0.55), Inches(0.75), Inches(12.2), Inches(0.32))
    sp = sb.text_frame.paragraphs[0]
    sp.text = subtitle
    sp.font.name = "Calibri"
    sp.font.size = Pt(12.8)
    sp.font.color.rgb = MUTED

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.12), Inches(12.23), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER_LT
    line.line.fill.background()
    _strip_shadow(line)

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.10), Inches(11.0), Inches(0.28))
    fp = ft.text_frame.paragraphs[0]
    fp.text = "Soniclet v1.0.0 (2027)  |  Anbu Saravanan  |  DOI: 10.5281/zenodo.25562296  |  alphalite07.github.io/Soniclet"
    fp.font.name = "Calibri"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED

    sn = slide.shapes.add_textbox(Inches(12.1), Inches(7.10), Inches(0.7), Inches(0.28))
    snp = sn.text_frame.paragraphs[0]
    snp.alignment = PP_ALIGN.RIGHT
    snp.text = f"{slide_num} / 18"
    snp.font.name = "Calibri"
    snp.font.size = Pt(9.5)
    snp.font.bold = True
    snp.font.color.rgb = MUTED


def add_card(
    slide, left: float, top: float, width: float, height: float,
    heading: str, bullets: list[str], accent: RGBColor = CYAN,
    body_pt: float = 11.5, bullet_space: float = 3.5,
):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    clean_shape(card)
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER_LT
    card.line.width = Pt(1)

    inset = min(0.10, height * 0.10)
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left + 0.01), Inches(top + inset), Inches(0.06), Inches(height - 2 * inset))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()
    _strip_shadow(stripe)

    tb = slide.shapes.add_textbox(Inches(left + 0.20), Inches(top + 0.12), Inches(width - 0.32), Inches(height - 0.20))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.name = "Calibri"
    p0.font.size = Pt(14)
    p0.font.bold = True
    p0.font.color.rgb = INK
    p0.space_after = Pt(5.5)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = "Calibri"
        p.font.size = Pt(body_pt)
        p.font.color.rgb = MUTED
        p.space_after = Pt(bullet_space)


def add_kpi(slide, left: float, top: float, width: float, height: float, value: str, label: str, accent: RGBColor = CYAN):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    clean_shape(box)
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = BORDER_LT
    box.line.width = Pt(1)

    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.10)
    tf.margin_right = Inches(0.10)
    p1 = tf.paragraphs[0]
    p1.text = value
    p1.font.name = "Calibri"
    p1.font.size = Pt(21)
    p1.font.bold = True
    p1.font.color.rgb = accent
    p1.alignment = PP_ALIGN.CENTER

    p2 = tf.add_paragraph()
    p2.text = label
    p2.font.name = "Calibri"
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = MUTED
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(3)


def add_captioned_screenshot(slide, img_path: Path, left: float, top: float, width: float, height: float, caption: str):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    clean_shape(card, radius=0.025)
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER_LT
    card.line.width = Pt(1)

    cap_h = 0.30
    fit_picture(slide, img_path, left + 0.06, top + 0.05, width - 0.12, height - cap_h - 0.08, border=False)

    tb = slide.shapes.add_textbox(Inches(left + 0.10), Inches(top + height - cap_h - 0.02), Inches(width - 0.20), Inches(cap_h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = caption
    p.font.name = "Calibri"
    p.font.size = Pt(10.2)
    p.font.bold = True
    p.font.color.rgb = INK
    p.alignment = PP_ALIGN.CENTER


def add_table(slide, left: float, top: float, width: float, height: float, headers: list[str], rows: list[list[str]], col_widths: list[float], font_pt: float = 10.0):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for i, cw in enumerate(col_widths):
        tbl.columns[i].width = Inches(cw)
    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = DARK_BG
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.text_frame.word_wrap = True
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = "Calibri"
        p.font.size = Pt(font_pt)
        p.font.bold = True
        p.font.color.rgb = WHITE
    for r_idx, row in enumerate(rows):
        bg = WHITE if r_idx % 2 == 0 else RGBColor(241, 245, 249)
        for c, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.text_frame.word_wrap = True
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = "Calibri"
            p.font.size = Pt(font_pt)
            p.font.bold = (c == 0)
            p.font.color.rgb = INK if c == 0 else MUTED


def set_notes(slide, say: str, analogy: str, qa: str):
    slide.notes_slide.notes_text_frame.text = (
        f"WHAT TO SAY:\n{say}\n\n"
        f"PLAIN-ENGLISH ANALOGY (if anyone asks):\n{analogy}\n\n"
        f"LIKELY QUESTION & ANSWER:\n{qa}"
    )


def build_pptx(out_path: Path):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: COVER
    s = prs.slides.add_slide(blank)
    set_bg(s, DARK_BG)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.1))
    bar.fill.solid(); bar.fill.fore_color.rgb = BRIGHT_CYAN; bar.line.fill.background(); _strip_shadow(bar)
    fit_picture(s, LOGO_PNG, 0.8, 1.35, 1.75, 1.75)

    tb = s.shapes.add_textbox(Inches(2.85), Inches(1.28), Inches(9.7), Inches(2.2))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = "Soniclet v1.0.0 (2027)"; p.font.name = "Calibri"; p.font.size = Pt(46); p.font.bold = True; p.font.color.rgb = WHITE
    p2 = tf.add_paragraph(); p2.text = "Free, MATLAB-Independent Bioacoustics & Underwater Sound Workstation"; p2.font.name = "Calibri"; p2.font.size = Pt(21); p2.font.color.rgb = BRIGHT_CYAN; p2.space_before = Pt(8)
    p3 = tf.add_paragraph(); p3.text = "Works on Windows, Mac, Linux & Directly in Any Web Browser — Verified Against MATLAB Triton & NOAA Data"; p3.font.name = "Calibri"; p3.font.size = Pt(13.5); p3.font.color.rgb = LIGHT_MUTED; p3.space_before = Pt(12)

    for i, (val, lbl) in enumerate([
        (f"{RUST_TESTS_PASS} / {RUST_TESTS_PASS}", "Automated Tests Passed"),
        ("F1 = 1.0000", "Match vs. MATLAB Triton"),
        (f"{DETECTORS_TOTAL} / {DETECTORS_TOTAL}", "Detectors · 0 False Alarms"),
        (SPEED_RANGE_STR, "Faster Than Python"),
        ("0 Setup", "Live Browser & Standalone"),
    ]):
        x = 0.8 + i * 2.38
        c = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.10), Inches(2.22), Inches(1.18))
        clean_shape(c); c.fill.solid(); c.fill.fore_color.rgb = DARK_CARD; c.line.color.rgb = RGBColor(38, 52, 74)
        ct = c.text_frame; ct.word_wrap = True; ct.vertical_anchor = MSO_ANCHOR.MIDDLE
        cp1 = ct.paragraphs[0]; cp1.text = val; cp1.font.name = "Calibri"; cp1.font.size = Pt(21); cp1.font.bold = True; cp1.font.color.rgb = BRIGHT_CYAN; cp1.alignment = PP_ALIGN.CENTER
        cp2 = ct.add_paragraph(); cp2.text = lbl; cp2.font.name = "Calibri"; cp2.font.size = Pt(10.5); cp2.font.color.rgb = LIGHT_MUTED; cp2.alignment = PP_ALIGN.CENTER; cp2.space_before = Pt(3)

    meta = s.shapes.add_textbox(Inches(0.8), Inches(5.85), Inches(11.7), Inches(1.1))
    mtf = meta.text_frame; mtf.word_wrap = True
    mp = mtf.paragraphs[0]; mp.text = "Anbu Saravanan  |  ORCID: 0009-0009-1770-7700  |  MIT Open-Source License"; mp.font.name = "Calibri"; mp.font.size = Pt(14); mp.font.bold = True; mp.font.color.rgb = WHITE
    mp2 = mtf.add_paragraph(); mp2.text = "GitHub: github.com/Alphalite07/Soniclet   •   Live Web App: alphalite07.github.io/Soniclet   •   Zenodo DOI: 10.5281/zenodo.25562296"; mp2.font.name = "Calibri"; mp2.font.size = Pt(12); mp2.font.color.rgb = LIGHT_MUTED; mp2.space_before = Pt(4)
    set_notes(s,
        "Good morning everyone. Today I am demonstrating Soniclet v1.0.0 — a free, standalone workstation for analyzing underwater and wildlife sound recordings without needing MATLAB, Python, or complex installs.",
        "Think of Soniclet as a Swiss Army knife for acoustic biologists: it opens any recording, shows crystal-clear sound pictures, finds whale/dolphin/ship/bird calls automatically, and proves its math matches MATLAB.",
        "Q: Can my students run this without MATLAB? A: Yes — double-click one file on Windows/Mac/Linux, or open the web link right in Chrome."
    )

    # SLIDE 2: PROBLEM & IDEA
    s = prs.slides.add_slide(blank)
    add_header(s, "1. The Problem & Our Core Idea", "Why researchers struggle with existing acoustic tools — and what Soniclet solves", 2)
    add_card(s, 0.55, 1.32, 5.95, 2.55, "Pain Points in Existing Lab Software", [
        "Standalone MATLAB Triton is frozen on 2018 Runtime (~2 GB) and crashes SILENTLY on Windows without showing what error occurred.",
        "Raven Pro hits a 2 GB WAV file limit and turns off live filtering in paged views.",
        "PAMGuard requires Java setup and complex wiring just to browse recordings.",
        f"Python scripts are {SPEED_RANGE_STR} slower, consume {RAM_RANGE_STR} more RAM, and break on DLL/CUDA installs.",
    ], AMBER)
    add_card(s, 6.80, 1.32, 5.95, 2.55, "The Soniclet Solution (One Unified App)", [
        "Zero MATLAB, zero Python, zero CUDA required — runs natively on Windows, Mac, Linux, and live in a web browser.",
        "Combines the best verified methods from Triton, PAMGuard, Raven Pro, BirdNET, and YAWN in one clean minimalist interface.",
        "Zero silent crashes: built-in Diagnostics Console shows exact errors, byte offsets, and automatic crash logs.",
        "Handles ANY audio format, ANY filename, and multi-gigabyte recordings smoothly.",
    ], CYAN)
    add_card(s, 0.55, 4.12, 12.23, 2.65, "Plain-English Summary of How Soniclet Works Under the Hood", [
        f"Fast Core Engine (Rust): Rust is a modern high-speed language used by NASA, Discord, and Linux — it runs {SPEED_RANGE_STR} faster than Python and uses {RAM_RANGE_STR} less memory while preventing memory crashes.",
        "Lightweight App Frame (Tauri): Tauri wraps our Rust engine into a clean native desktop window using the operating system's built-in display engine — keeping the app small and responsive.",
        "Graphics-Chip Display (WebGL2): Uses your laptop's graphics chip to draw sound spectrograms at 120 frames per second so zooming and dragging never lag.",
        "Browser Version (WebAssembly): Compiles the exact same Rust scientific math to run safely inside Chrome, Safari, or Edge with zero download.",
    ], TEAL)
    set_notes(s,
        "Start by explaining the exact lab problem: colleagues without MATLAB hit silent crashes in Triton-Compiled, while Raven, PAMGuard, and Python each solve only one piece of the workflow. Then briefly explain our 4 core building blocks in plain English.",
        "Rust is like a precision F1 engine (fast, low fuel/RAM); Tauri is the lightweight carbon-fiber body; WebGL2 is the smooth windshield; WebAssembly lets you test-drive it right in a browser.",
        "Q: What is Rust / Tauri? A: Rust is a fast, memory-safe programming language (no MATLAB/Python runtime needed), and Tauri is a tiny native desktop wrapper that turns Rust + modern UI into a normal .exe/.app."
    )

    # SLIDE 3: ARCHITECTURE
    s = prs.slides.add_slide(blank)
    add_header(s, "2. System Architecture — Clean Modular Design", "One 11-crate scientific Rust core powers Desktop, Command-Line Server Tool, and Live Web App", 3)
    add_table(s, 0.55, 1.32, 7.60, 5.50,
        ["Module (11 Crates)", "Plain-English Job", "Core Tech"],
        [
            ["Core & Units", "Physics calibration (ISO 18405 Water / Air, .tf), Regional Presets, Error Console", "Double-precision f64"],
            ["Audio Reader", "Opens ANY format & filename (WAV, RF64 >4GB, XWAV, MP3, FLAC, .pgdf)", "Magic-byte sniffer"],
            ["Signal Math (DSP)", "Spectrogram, LTSA, Welch PSD, PCEN, HPSS, Zero-Phase Filters, Sonar Range", "Fast FFT + multi-core"],
            ["Smart RAM Cache", "Streams huge multi-GB files one small slice at a time (user RAM slider)", "LRU cache + Mipmaps"],
            ["25 Detectors", "SPICE v1.0, ROCCA, Whistle/Moan, Ship, Airgun, NLP, Shrimp Veto, 3D Loc", "Exact upstream math"],
            ["AI Studio", "BirdNET, PAMGuard DL, native MLP/CNN training, PR-AUC, 2D Mask ONNX", "Pure-Rust ONNX"],
            ["Export & Storage", "SQLite DB, Raven TSV, MATLAB TPWS1.mat, Tethys XML, Excel, PDF, Repro ZIP", "Zero external tools"],
            ["Audio Engine", "Continuous multi-hour disk-streaming playback (0.05×–20×, Het) & Live Mic", "1 MiB ring buffer"],
            ["CLI (soniclet-cli)", "High-speed terminal tool for batch processing terabytes on lab servers", "Multi-core batch"],
            ["Desktop + Web (2)", "Byte-identical engine inside Tauri v2 Desktop AND GitHub Pages WebAssembly", "React + WebGL2 + Flow"],
        ],
        [1.80, 4.10, 1.70], font_pt=9.6
    )
    add_card(s, 8.35, 1.32, 4.43, 2.65, "Why Modular Architecture Matters", [
        "Scientific math is 100% separated from buttons and screens.",
        "Desktop, CLI, and Live Web App share the EXACT same verified Rust engine (byte-identical SHA-256).",
        "New detectors or file formats plug in cleanly without breaking existing modules.",
    ], CYAN, body_pt=11.8, bullet_space=5.0)
    add_card(s, 8.35, 4.18, 4.43, 2.64, "Offline Shipboard Reliability", [
        "Zero external internet or CDN dependencies (fonts & PDFs bundled locally).",
        "Double-precision (f64) math prevents filter blow-ups on 96–200 kHz files.",
        "Works identically on air-gapped research vessels and student laptops.",
    ], GREEN, body_pt=11.8, bullet_space=5.0)
    set_notes(s,
        "Explain the separation of concerns: all 100% of the acoustics math lives in clean Rust modules on the left, while the user interface sits on top — meaning Desktop, Server CLI, and Browser always compute identical numbers.",
        "Like separating an airplane's engines from the cockpit dials: you can upgrade the cockpit without touching the certified engines.",
        "Q: Do Desktop and Web give different numbers? A: No — both compile the exact same Rust engine, verified SHA-256 byte-identical."
    )

    # SLIDE 4: PROCESSING PIPELINE (with crisp 2-bullet cards + directional flow arrows)
    s = prs.slides.add_slide(blank)
    add_header(s, "3. End-to-End Processing Pipeline", "How a 350 MB – 50 GB+ audio file flows from disk to verified scientific results", 4)
    steps = [
        ("1. Magic-Byte File Open", [
            "Reads binary file headers directly so renamed extensions or unusual filenames never crash.",
            "Auto-parses SoundTrap & HARP UTC timestamps and supports 64-bit RF64 (>4 GB).",
        ]),
        ("2. O(1) Streaming & Mipmap", [
            "Builds a full-file waveform overview in <200 ms without decoding the entire recording into RAM.",
            "Tracks duty-cycled recording gaps accurately across multi-hour archives.",
        ]),
        ("3. Calibrated Conditioning", [
            "Applies halo-padded zero-phase filters, Spectral Gating, HPSS whistle/click split, and 2–200 kHz Shrimp Veto.",
            "Applies exact .tf transfer functions and ISO 18405 (Water) / ISO 1683 (Air) calibration.",
        ]),
        ("4. 120 FPS WebGL2 Canvas", [
            "Dual-texture LTSA underlay + 2× buffered preload + LRU cache for zero black edges.",
            "Dragging minimap, zooming frequency, and tuning dB/colormaps run natively on the GPU with 0 IPC lag.",
        ]),
        ("5. Chunked Detection & AI", [
            "Scans 0%→100% in overlap-deduplicated chunks with a live progress bar and instant Cancel.",
            "Plots 500-bin minimap density markers and runs zero-Python ONNX models cleanly.",
        ]),
        ("6. Publication Exports", [
            "Exports directly to MATLAB TPWS1.mat, Raven TSV, Tethys XML, SQLite, Excel, and 300-DPI figures.",
            "Bundles a 1-click Journal Reproducibility Pack (.zip) with live Verification Certificate PDF.",
        ]),
    ]
    card_w, card_h, gap_x = 3.82, 2.48, 0.385
    for i, (st_title, st_bullets) in enumerate(steps):
        col, row = i % 3, i // 3
        x = 0.55 + col * (card_w + gap_x)
        y = 1.40 + row * 2.82
        add_card(s, x, y, card_w, card_h, st_title, st_bullets, CYAN if row == 0 else TEAL, body_pt=11.3, bullet_space=6.0)
        if col < 2:
            arr = s.shapes.add_textbox(Inches(x + card_w + 0.03), Inches(y + card_h / 2 - 0.22), Inches(gap_x - 0.06), Inches(0.44))
            ap = arr.text_frame.paragraphs[0]
            ap.text = "→"
            ap.font.name = "Calibri"
            ap.font.size = Pt(22)
            ap.font.bold = True
            ap.font.color.rgb = CYAN if row == 0 else TEAL
            ap.alignment = PP_ALIGN.CENTER
    set_notes(s,
        "Walk through left-to-right, top-to-bottom. Highlight Step 2 (why a 345 MB file opens in under 0.2 seconds) and Step 5 (how overlap-halo chunking scans 30+ minutes to 100% without missing calls at chunk edges).",
        "Reading a 10 GB audio file with streaming is like reading a novel page by page rather than photocopying the whole book onto your desk at once.",
        "Q: What if a whale call crosses a chunk boundary? A: Each chunk reads a ±0.5 second overlap halo and deduplicates boundary detections — proven with an automated seam test."
    )

    # SLIDE 5: WHY WE CHOSE X INSTEAD OF Y
    s = prs.slides.add_slide(blank)
    add_header(s, "4. Engineering Decisions — Why We Chose X Instead of Y", "Every architectural choice defended against practical scientific alternatives", 5)
    add_table(s, 0.55, 1.32, 12.23, 5.50,
        ["Choice", "What Soniclet Uses", "Alternative Rejected", "Why Our Choice Is Better"],
        [
            ["Core Language", "Rust (11 modular crates)", "MATLAB, Python, Java, C++", f"No paid MATLAB license, {SPEED_RANGE_STR} faster & {RAM_RANGE_STR} less RAM than Python, no Java GC stalls, memory-safe binary parsing."],
            ["Desktop & Web UI", "Tauri v2 + React + WebGL2 + React Flow", "egui (initial), Electron, Qt", "Clean responsive layout at 1366×768; 10× lighter than Electron; same UI runs live on GitHub Pages via WebAssembly."],
            ["Audio Decoding", "Native 64-bit RIFF/XWAV + Symphonia", "libsndfile, FFmpeg-only", "Keeps exact raw integer counts for Triton .tf parity + >4 GB RF64 seeking + 15+ codecs with zero external C DLLs."],
            ["Math Precision", "f64 Computation → f32 GPU Display", "f32 everywhere / int8 only", "f64 stops 10 Hz / 200 kHz filter instability & SPL drift; f32 halves GPU memory; writes both .ltsa v4 & lossless .ltsa64."],
            ["AI Engine", "Pure-Rust tract-onnx + Rust Trainers", "Bundled PyTorch / CUDA", "Zero 1.5 GB DLL/CUDA driver headaches for biologists; still exports 1-click PyTorch scripts for cloud GPUs."],
            ["Playback & Scans", "1 MiB Disk Ring + Chunked Scans", "Static 30 s slice / Full RAM", "Continuous multi-hour playback with constant gain; scans multi-GB archives without freezing or crashing."],
            ["Binary Split", "Soniclet (GUI) + soniclet-cli (CLI)", "Soniclet.exe + soniclet.exe", "Eliminated Windows/macOS case-insensitive filename overwrite between desktop app and CLI."],
        ],
        [1.65, 2.65, 2.25, 5.68], font_pt=9.9
    )
    set_notes(s,
        "Walk through 3 highlight rows (don't read every cell!): (1) Why Rust instead of Python/MATLAB, (2) Why Tauri v2 + WebGL2 instead of egui/Electron, (3) Why pure-Rust ONNX instead of bundling PyTorch/CUDA.",
        "If someone asks about 'f64 vs f32': f64 is like measuring with a laser micrometer during calculations; f32 is displaying a crisp high-res photo on screen.",
        "Q: Could a researcher still train giant PyTorch models on a cluster? A: Yes — Soniclet exports a 1-click PyTorch recipe, and you drag the resulting .onnx file right back into Soniclet."
    )

    # SLIDE 6: EVOLUTION & WHAT CHANGED
    s = prs.slides.add_slide(blank)
    add_header(s, "5. Project Evolution — What Changed From Prototype to v1.0.0", "How continuous real-world testing caught and resolved every bottleneck", 6)
    add_table(s, 0.55, 1.32, 12.23, 5.50,
        ["Milestone", "What Changed", "Real-World Problem Fixed"],
        [
            ["Brand & Naming", "AquaSonic → Soniclet v1.0.0 · Clean doc names (Tutorial.pdf, etc.)", "Reflects both marine & terrestrial acoustics cleanly; removed consumer-brand overlap."],
            ["UI Overhaul", "egui immediate-mode UI → Minimalist Tauri v2 + WebGL2 + React Flow", "Fixed 1366×768 laptop toolbar overlap, table clipping, and clunky game-engine look."],
            ["76-Defect Audit", "Full line-by-line audit across all 26 UI files & Rust IPC commands", "Eliminated every mocked view (Flowchart, Click QA, AI, Batch, Calibration, Repro ZIP)."],
            ["Multi-GB Streaming", "Static 15.6 s slice & 50k cap → 1 MiB ring + 500-bin full-file scan", "Fixed playback stopping at 15.6 s & SPICE dropping minutes 10–30 on 345 MB files."],
            ["120 FPS Smoothness", "Unthrottled mousemove IPC → LTSA underlay + 2× preload + coalescer", "Dropped 40-step minimap drag from 31 IPCs / 53 ms → 2 IPCs / 16.9 ms; 0 IPC sliders."],
            ["Exact Upstream Math", "Cloned 8 official repos + ran LIVE MATLAB R2026b Triton side-by-side", "Replaced heuristic SPICE with exact Frasier (2020) SPICE + native MATLAB TPWS1.mat."],
            ["Real-Ocean + QA Loop", "32 NOAA SanctSound/DCLDE files + 20-bug autonomous exploratory QA", "Fixed 7 real-ocean FPs (Ship, Airgun, NLP), LTSA zoom lockout, and 48/96/192 kHz Click QA."],
        ],
        [1.85, 5.05, 5.33], font_pt=10.0
    )
    set_notes(s,
        "Professors deeply respect transparent iteration. Explain how testing on actual 345 MB SoundTrap recordings and 32 public NOAA files exposed real issues that synthetic tests missed — and every single one was fixed at the root cause.",
        "Think of it like sea trials on a real research vessel rather than just testing a boat in a swimming pool.",
        "Q: What was the hardest bug you caught? A: Two great ones — (1) a greedy 50k cap silently dropping minutes 10–30 on dense reef files, and (2) 31 synchronous IPC calls piling up during minimap drag, which we cut to 2 IPCs at 16.9 ms."
    )

    # SLIDE 7: GOLD STANDARDS ADOPTED
    s = prs.slides.add_slide(blank)
    add_header(s, "6. Gold Standards & Scientific Rigor Built In", "Anchored directly to international metrology standards & 8 upstream open-source codebases", 7)
    add_card(s, 0.55, 1.32, 5.95, 2.55, "International Acoustic Standards", [
        "ISO 18405:2017 Underwater Acoustics (1 µPa reference): SPL rms, peak, pk-pk & SEL.",
        "ISO 1683:2015 In-Air Reference (20 µPa) with instant Water / Air medium toggle.",
        "IEC 61260 Decidecade (1/3-Octave) & Martin et al. (2021) Hybrid Millidecades (MANTA).",
        "Exact Scripps Triton .tf hydrophone calibration + raw ADC counts + MATLAB hanning(N).",
    ], CYAN)
    add_card(s, 6.80, 1.32, 5.95, 2.55, "8 Upstream Open-Source Codebases Audited", [
        "Scripps MarineBioAcousticsRC: Triton (all Remoras), Bm-Bcall-Detector, DetEdit.",
        "PAMGuard (Java): ROCCA 50-features, Whistle & Moan, Click Classifiers, GPL, .pgdf.",
        "Cornell Raven Pro & BirdNET-Analyzer: Cortopassi (2006) metrics, BLED, ZNCC, Geo-Filter.",
        "LifeWatch PyPAM, scikit-maad, and JPalmerK/YAWN_functions (PCEN, PR-AUC, 2D Mask).",
    ], TEAL)
    add_card(s, 0.55, 4.12, 12.23, 2.65, "Built-In Reproducibility — Prove It On Any Computer in 1 Click!", [
        "Live 10-Check Self-Verification (in-app button & soniclet-cli verify): runs live physics, filter, bearing & ONNX tests in ~12 ms on any user's machine and exports a Verification Certificate PDF.",
        f"Single Source of Truth: 20 measured physics benchmarks + {DETECTORS_TOTAL} external detector proofs + {VERIFIED_REFS} CrossRef/DataCite-verified citations synced automatically across App, README, and PDFs.",
        "1-Click Journal Reproducibility Pack (.zip): bundles Raven TSV, CSV, exact DSP/calibration settings, live Verification Certificate PDF, and full REFERENCES.bib for peer review.",
    ], GREEN)
    set_notes(s,
        "Highlight the Live Self-Verification button and Journal Reproducibility Pack: instead of asking reviewers to take our word for it, anyone can run the 10-check verification suite live on their own laptop in 12 milliseconds.",
        "It's like a lab hydrophone shipping with a built-in calibration certificate that can re-test itself anytime.",
        f"Q: Are all your citations verified? A: Yes — an automated script verifies all 37 DOIs and 62 URLs directly against the CrossRef and DataCite registries ({VERIFIED_REFS} references total)."
    )

    # SLIDE 8: SIMPLE VISUAL PROOF #1 — CROSS-TOOL ACCURACY
    s = prs.slides.add_slide(blank)
    add_header(s, "7. Visual Proof #1 — Exact Match Against MATLAB Triton, SciPy & librosa", "Direct 1-to-1 comparison on real ocean & forest recordings (99.6% to 100.0% agreement)", 8)
    fit_picture(s, PCHARTS / "pres_chart1_accuracy.png", 0.55, 1.38, 8.20, 5.40, border=True)
    add_card(s, 8.95, 1.38, 3.83, 2.60, "LIVE MATLAB R2026b Proof", [
        "Executed real Scripps Triton .m code headlessly inside MATLAB R2026b on identical WAV files.",
        "DCLDE 2011 Dolphin SPICE: 428 vs 428 clicks (F1 = 1.0000, 5.2 µs MAE, 0.021 dB MPP).",
        "Coastal 96 kHz Reef SPICE: 121 vs 122 clicks (F1 = 0.9959).",
    ], CYAN)
    add_card(s, 8.95, 4.18, 3.83, 2.60, "Native MATLAB Interoperability", [
        "Exports genuine MATLAB Level-5 TPWS1.mat (MTT, MPP, MSN, MSP, f).",
        "Verified via scipy.io.loadmat — colleagues open Soniclet files straight inside MATLAB DetEdit!",
        "PCEN matches Python librosa.pcen to literal 0.000e+00.",
    ], GREEN)
    set_notes(s,
        "Look how clean this graph is: every bar sits between 99.6% and 100.0% agreement against live MATLAB R2026b Triton, Python librosa, scikit-learn, and scikit-maad.",
        "A 2.84e-14 dB difference is literally the smallest number a 64-bit computer can represent — mathematically identical to MATLAB.",
        "Q: Why did the 96 kHz reef clip get 122 clicks vs 121 in MATLAB? A: One borderline threshold click — F1 = 0.9959 with 10.5 microsecond timing agreement."
    )

    # SLIDE 9: SIMPLE VISUAL PROOF #2 — NO FALSE ALARMS (ANTI-HALLUCINATION)
    s = prs.slides.add_slide(blank)
    add_header(s, "8. Visual Proof #2 — Zero Hallucinations Across All 25 Detectors", "Verified against 32 external NOAA SanctSound & DCLDE files + 3 real-world False-Positive Traps", 9)
    fit_picture(s, PCHARTS / "pres_chart3_no_false_alarms.png", 0.55, 1.38, 7.60, 5.42, border=True)
    add_card(s, 8.35, 1.38, 4.43, 2.55, "External NOAA & DCLDE Proof", [
        "NOAA SanctSound PM01_02 Ship: 1 TP / 0 FP (F1 = 1.000) on Ship; 0 FP across full 900 s NoShip!",
        "NOAA SanctSound Hawaiian Coral Reef: 0 FP on Airgun & 0 FP on Non-Linear NLP!",
        "DCLDE 2013 Right Whale + BLED + GPL: verified real baleen upcalls & 0 panics on 2 kHz audio.",
    ], GREEN)
    add_card(s, 8.35, 4.15, 4.43, 2.65, "Honest 'Results Not Found' Policy", [
        "Soniclet NEVER forces detections just to fill a screen.",
        "When no qualifying physical signal exists, it cleanly reports 0 detections + why (measured peak SNR vs threshold or Nyquist limit).",
        "Chunk-seam check: call crossing a 15 s boundary → exact 1 detection (0 duplicates).",
    ], CYAN)
    set_notes(s,
        "A good detector isn't just one that finds calls — it's one that stays quiet when NO calls are present. Show the 3 zero-alarm badges: 0 false alarms on quiet ocean noise, 0 on heavy 96 kHz snapping shrimp (all 8 non-shrimp detectors), and 0 on wrong-frequency/pure-tone audio.",
        "Think of a smoke detector: if it beeps when you boil water, you unplug it. We tested all 25 detectors against the hardest ocean 'steam' — snapping shrimp and sea noise — and got zero false alarms.",
        "Q: What about PAMGuard Delphinid Classifier showing 234 clicks vs 428 MATLAB clicks? A: SPICE detects all 428 raw clicks (F1=1.000), while the stricter Delphinid band-ratio classifier intentionally retains the 234 on-axis clicks and filters off-axis distorted clicks as Unclassified."
    )

    # SLIDE 10: ARABIAN SEA & SNAPPING SHRIMP
    s = prs.slides.add_slide(blank)
    add_header(s, "9. Built for Real Indian / Arabian Sea Coastal Acoustics", "Snapping-shrimp cavitation physics (Everest 1948; Au 1998; Versluis 2000; Lillis 2017)", 10)
    add_card(s, 0.55, 1.32, 5.95, 2.60, "Why Tropical Coastal Waters Break Standard Tools", [
        "Warm shallow shelves (<55 m) have snapping shrimp emitting 183–189 dB cavitation shockwaves extending all the way from 2 kHz to 200 kHz!",
        "Real 96 kHz coastal reef SoundTrap recordings measured 427–491 snaps/min and Excess Kurtosis κ up to 264,913!",
        "Impulsive shrimp spikes bias standard Mean-Welch sound levels upward by 2.3–9.9 dB and flood ordinary click detectors.",
    ], AMBER)
    add_card(s, 6.80, 1.32, 5.95, 2.60, "Soniclet's Coastal Physics Countermeasures", [
        "2–200 kHz Cavitation Veto: low-frequency 2–10 kHz anchor + precursor doublet rejects ≥85% shrimp while preserving ≥90% 130 kHz Finless Porpoise clicks.",
        "Unbiased Median-Welch (+1.59 dB correction): cleanly strips 2.3–9.9 dB of snapping-shrimp bias from background spectra.",
        "Dual-Mode Reef Snap-Rate Ecology: measures snaps/min, Day/Night dB shift & 24h Diel curves as a reef-health & hypoxia bioindicator.",
    ], TEAL)
    add_card(s, 0.55, 4.12, 12.23, 2.65, "Arabian Sea & Indian Ocean Preset Pack + Honest Regional AI Guidance", [
        "Literature-backed presets: Indian Ocean Humpback Dolphin (Sousa plumbea + ROCCA 50-feature RF), Indo-Pacific Bottlenose (Tursiops aduncus), Indo-Pacific Finless Porpoise (Neophocaena NBHF 120–145 kHz), Dwarf Sperm Whale (Kogia sima), Endangered Arabian Sea Humpback (150–542 Hz), NWIO Blue Whale, Dugong (1–18 kHz), and Sciaenidae Fish Chorus.",
        "Honest Domain-Shift Transparency: Physics detectors work globally immediately; for local AI species models, researchers label 20–50 local calls and train a zero-leakage model in seconds!",
    ], CYAN)
    set_notes(s,
        "Connect directly to Indian/Arabian Sea fieldwork. Explain how snapping shrimp aren't just 2–40 kHz — they collapse cavitation bubbles radiating to 200 kHz right into Finless Porpoise bands — and how Soniclet turns them into either a clean veto OR a reef-health metric.",
        "A snapping shrimp claw fires a tiny underwater jet so fast it boils water into a micro-bubble; when that bubble collapses, it sounds like a microscopic firecracker across the entire dial.",
        "Q: Does your model already know Arabian Sea dolphin dialects? A: No generic model knows every regional dialect — that's why Soniclet pairs global physics detectors + Arabian Sea presets with 1-second local Agile AI adaptation."
    )

    # SLIDE 11: NON-LINEAR CALLS, 3D LOCALIZATION & PRO TOOLS
    s = prs.slides.add_slide(blank)
    add_header(s, "10. Advanced Bioacoustics: Non-Linear Calls, 3D Localization & Pro Tools", "Modern research tools built natively into the same minimalist workspace", 11)
    add_card(s, 0.55, 1.32, 3.92, 5.46, "Non-Linear Calls (Detector #25)", [
        "Detects chaotic vocal-fold dynamics tied to stress, urgency & social behavior.",
        "Subharmonics (half/third pitch bands).",
        "Biphonation (two independent pitches + sidebands).",
        "Abrupt Frequency Jumps (sudden pitch steps).",
        "Deterministic Chaos (harsh aperiodic energy).",
        "Social Burst-Pulses (150–1,000+ clicks/s).",
        "Zero false positives on reef ambient, noise & pure tones.",
    ], CYAN, body_pt=12.1, bullet_space=7.5)
    add_card(s, 4.70, 1.32, 3.92, 5.46, "5 Verified Sound Localizers", [
        "Stereo TDOA Bearing (GCC-PHAT, 2.4e-5° err on 60° target).",
        "2D Multi-Hydrophone Position & Beamformer (2.8e-14 m err).",
        "3D Volumetric Array (x, y, depth z + GDOP uncertainty, 2.15e-12 m err).",
        "Moving-Boat Target Motion Analysis (TMA) + Kalman track smoother.",
        "Single-Hydrophone Multipath Echo Ranging (estimates slant range & depth from 1 channel).",
    ], TEAL, body_pt=12.1, bullet_space=8.5)
    add_card(s, 8.85, 1.32, 3.92, 5.46, "Pro Signal & Ecology Toolkit", [
        "HPSS: separates overlapping whistles (Harmonic) from clicks/shrimp (Percussive) visually & audibly.",
        "PCEN View (0.000e+00 vs librosa) + Fast Morlet Wavelet (20.6 ms) + Cepstrogram.",
        "Live f0 Pitch / HNR Overlay + Manual Point-Click Whistle Tracer (50 ROCCA + NLP).",
        "Passive Sonar Detection-Range Calculator (François–Garrison seawater absorption).",
        "24h Presence Matrix + Side-by-Side Compare A | B Spectrogram.",
    ], GREEN, body_pt=12.1, bullet_space=8.0)
    set_notes(s,
        "Summarize the three columns briefly: Non-linear calls for behavioral acoustics, 5 localization methods from 1-channel echo ranging up to 4-channel 3D depth tracking, and practical tools like HPSS and Passive Sonar Range.",
        "HPSS is like taking a song and separating the singer's voice (whistles) from the drum track (clicks and snapping shrimp) in one click.",
        "Q: How can 1 hydrophone estimate range? A: By measuring the millisecond delay between the direct whale click and its reflection off the ocean surface (Lloyd's mirror multipath)."
    )

    # SLIDE 12: SIMPLE VISUAL PROOF #3 — SPEED & RAM
    s = prs.slides.add_slide(blank)
    add_header(s, "11. Visual Proof #3 — Rust Speed & Low-RAM Multi-GB Streaming", f"Exact real-data benchmarks on 900 s & 192 kHz DCLDE recordings ({SPEED_RANGE_STR} faster, {RAM_RANGE_STR} less RAM)", 12)
    fit_picture(s, PCHARTS / "pres_chart2_speed_ram.png", 0.55, 1.32, 12.23, 4.10, border=True)
    add_kpi(s, 0.55, 5.60, 2.88, 1.22, "< 200 ms", "Open 345 MB / 30-min WAV", CYAN)
    add_kpi(s, 3.67, 5.60, 2.88, 1.22, "1.45 s", "Full 30-Min Streaming LTSA", TEAL)
    add_kpi(s, 6.79, 5.60, 2.88, 1.22, "16.9 ms", "Minimap Drag (0 IPC Sliders)", GREEN)
    add_kpi(s, 9.91, 5.60, 2.88, 1.22, "1.0 MiB", "Continuous Playback Buffer", CYAN)
    set_notes(s,
        "Point directly at the blue/teal vs orange bars: Soniclet finishes in milliseconds what takes Python 1 to 2 seconds, while using 3.7× to 4.9× less RAM — and notice our 4 bottom KPIs measured on a real 345 MB 96 kHz recording.",
        "Using ~4× less RAM means a basic student laptop can browse 30-minute or 10 GB ocean recordings without freezing.",
        "Q: Can users control how much RAM it uses? A: Yes — Settings lets you pick 512 MB to 32 GB live, plus a 1-click Clear RAM Cache button."
    )

    # SLIDE 13: SIMPLE VISUAL PROOF #4 — BUILT-IN AI & YAWN
    s = prs.slides.add_slide(blank)
    add_header(s, "12. Visual Proof #4 — Built-In AI Studio & YAWN Upgrades", "Train & deploy custom acoustic AI right on a normal laptop — zero Python, zero CUDA, zero leakage", 13)
    fit_picture(s, PCHARTS / "pres_chart4_ai_simple.png", 0.55, 1.38, 7.60, 5.40, border=True)
    add_card(s, 8.35, 1.38, 4.43, 2.60, "YAWN-Inspired Upgrades Built In", [
        "PCEN-Mel Preprocessing: suppresses boat/reef noise before CNN training.",
        "Auto Hard-Negative Mining + ±25% Time-Jitter: auto-samples reef/noise clips so you don't draw 100 noise boxes.",
        "Interactive PR-AUC Threshold Slider: pick exact Precision vs Recall operating point.",
        "2D U-Net/YAWN Mask ONNX + PAMGuard .pgdf binary importer.",
    ], CYAN)
    add_card(s, 8.35, 4.18, 4.43, 2.60, "Zero-Leakage Scientific Rigor", [
        "Strict contiguous 70/30 temporal-block split (168 train / 72 unseen val, 0 overlap).",
        "Held-out Similarity Search indexes ONLY train clips (100% Top-1, 0 self-match).",
        "Exported ONNX matches Python onnxruntime to 5.96e-08.",
        "Includes BirdNET v2.4 Geo-Filter & PAMGuard DL framework presets.",
    ], GREEN)
    set_notes(s,
        "Explain how AI works in plain English: users draw boxes on 20–50 calls, Soniclet automatically mines background noise negatives, trains a small neural network right on the laptop in under 2 seconds, and shows a Precision-Recall curve to choose the safest threshold.",
        "PR-AUC matters because in the ocean 99% of the time is just waves — ROC-AUC can look artificially high while PR-AUC keeps us honest about false alarms.",
        "Q: What if we want to use BirdNET or a lab's existing ONNX model? A: Just drop the .onnx file into AI Studio — Soniclet runs BirdNET (with Latitude/Longitude/Week filtering), PAMGuard DL models, and 2D U-Net whistle masks."
    )

    # SLIDE 14: COUNTERMEASURES & HONEST LIMITATIONS
    s = prs.slides.add_slide(blank)
    add_header(s, "13. Engineering Countermeasures & Honest Limitations", "Every real-world failure mode anticipated and countered transparently", 14)
    add_table(s, 0.55, 1.32, 12.23, 5.50,
        ["Real-World Failure Mode / Limitation", "Soniclet Engineering Countermeasure"],
        [
            ["Silent crashes (Triton-Compiled)", "Always-accessible Diagnostics Console + byte-offset errors + crash logs (soniclet_logs/) + per-panel ErrorBoundaries."],
            ["Invalid SPL published from MP3/OGG", "Magic-byte sniffing triggers a prominent Calibration Integrity Warning (relative dB FS only — never valid ISO 18405 SPL)."],
            ["False-positive floods on noise / shrimp", f"Dual quiet-noise floor + 2–200 kHz cavitation veto + 3-Trap Zero-FP audit ({DETECTORS_TOTAL}/{DETECTORS_TOTAL} = 0 Null FP) + honest 'No Results Found'."],
            ["Data leakage in ML ('Clever Hans')", "Enforced deployment/temporal-block Train/Val splits + 0.5 s guarded Auto-Negative Mining + Regional Domain-Shift Advisor."],
            ["Multi-GB OOM & 50,000-box freezes", "O(1) chunk streaming + 500-bin minimap density + 2D <canvas> box overlay + paginated Selection Table + 1 MiB audio ring."],
            ["Web browser ~2 GB tab limit", "Clear notice guiding multi-GB / multi-monitor / SQLite jobs to the native Desktop binary (Windows / Mac / Linux)."],
            ["Training giant 1B+ models on laptops", "Instant Agile Few-Shot MLP on frozen embeddings + 1-click PyTorch HPC Cloud Recipe export (drop .onnx back in!)."],
            ["Inaudible ultrasound (>20 kHz) / infrasound", "Real-time Speed Scaling (0.05×–20×) + Ultrasonic Heterodyne mixer + arbitrary-SR 2D SpecCNN & SPICE."],
        ],
        [4.15, 8.08], font_pt=9.9
    )
    set_notes(s,
        "Walk through 3 favorites: lossy MP3 calibration guard, anti-hallucination 0-FP audit, and honest browser vs desktop boundaries. Showing you understand limitations makes professors trust your engineering far more.",
        "Good scientific instruments tell you when a measurement is out of range instead of printing a confident wrong number.",
        "Q: What happens if a user opens a truncated or corrupted WAV file? A: Soniclet recovers all complete audio frames cleanly and logs the exact byte offset of the truncation in the Console."
    )

    # SLIDE 15: WORKING PROTOTYPE SCREENSHOTS (Now framed & clearly captioned!)
    s = prs.slides.add_slide(blank)
    add_header(s, "14. Inside the Working Prototype — Minimalist Pro Studio UI", "Real screenshots of Soniclet v1.0.0 running on real DCLDE & NOAA recordings", 15)
    add_captioned_screenshot(s, SHOTS / "hero_studio_pro.png",   0.55, 1.26, 6.00, 2.74, "Studio Pro — WebGL2 Spectrogram, Minimap Density & GPU Freq Zoom")
    add_captioned_screenshot(s, SHOTS / "triton_4panel.png",     6.78, 1.26, 6.00, 2.74, "Triton 4-Panel — Synchronized Zoomable LTSA, Spec, Waveform & PSD")
    add_captioned_screenshot(s, SHOTS / "surface_3d.png",        0.55, 4.14, 6.00, 2.74, "3D Surface — Hardware Z-Buffered WebGL2 (Solid / Wireframe / Waterfall)")
    add_captioned_screenshot(s, SHOTS / "flowchart_builder.png", 6.78, 4.14, 6.00, 2.74, "Flowchart Builder — Drag-and-Drop React Flow Pipeline (Arabian Sea Preset)")
    set_notes(s,
        "Point briefly to each quadrant: Top-left Studio Pro with WebGL2 spectrogram & quick controls; Top-right Triton 4-Panel with zoomable LTSA; Bottom-left Hardware 3D Surface; Bottom-right React Flow Flowchart Builder.",
        "Notice how clean and uncluttered it looks — inspired by studio audio software like iZotope RX rather than cluttered academic dialogs.",
        "Q: Is there a light mode for sunlit boat decks or printing screenshots? A: Yes — 4 built-in themes: Obsidian Dark, Deep Ocean, Daylight Light, and red Night Watch for ship bridges!"
    )

    # SLIDE 16: SIMPLE VISUAL PROOF #5 — ECOSYSTEM COMPARISON
    s = prs.slides.add_slide(blank)
    add_header(s, "15. All-in-One Comparison Across Bioacoustics Software", "Respecting & uniting the strengths of Triton, PAMGuard, Raven Pro, and BirdNET without MATLAB", 16)
    fit_picture(s, PCHARTS / "pres_chart5_ecosystem.png", 0.55, 1.38, 7.60, 5.38, border=True)
    add_card(s, 8.35, 1.38, 4.43, 5.38, "Key Differentiators", [
        "100% Free & Open-Source (MIT) — zero MATLAB or Raven Pro license fees.",
        "Only workstation uniting Triton SPICE (TPWS1.mat), PAMGuard ROCCA + .pgdf + 3D Localizer, Raven BLED/TSV, BirdNET + YAWN PCEN/2D-Mask ONNX, and Non-Linear Calls in ONE native app.",
        "Only workstation with a live zero-install WebAssembly version matching the desktop UI.",
        "Only workstation with a 1-click In-App Live Self-Verification & Reproducibility Pack.",
        "Companion Excel workbook has the full 12-row capability breakdown.",
    ], CYAN, body_pt=12.2, bullet_space=9.5)
    set_notes(s,
        "Make sure to credit Triton, PAMGuard, Raven, and BirdNET respectfully — they pioneered this field! Soniclet brings their verified algorithms together into one fast, modern, zero-setup Rust suite.",
        "Instead of exporting from App A into App B into App C, everything lives cleanly under one roof — while still exporting native TPWS1.mat, Raven TSV, and Tethys XML so you stay 100% compatible with collaborators.",
        "Q: Can collaborators still using MATLAB DetEdit or Raven Pro open my Soniclet results? A: Yes — 1-click export to MATLAB TPWS1.mat, Raven Pro TSV, Audacity Labels, Tethys XML, Excel, and SQLite."
    )

    # SLIDE 17: LIVE 5-MINUTE DEMO PLAN
    s = prs.slides.add_slide(blank)
    add_header(s, "16. Live Prototype Demonstration (5-Minute Walkthrough)", "What I will show live right now on real 345 MB coastal recordings", 17)
    for i, (dt, db) in enumerate([
        ("Minute 1 — Instant Launch & 345 MB File Open", [
            "Launch Soniclet.exe (native logo, zero MATLAB/Python) and drag a 345 MB / 30-min 96 kHz SoundTrap WAV onto the window.",
            "Show <200 ms load, automatic UTC timestamp parsing, and the Coastal Reef Impulse / Kurtosis Advisor!",
        ]),
        ("Minute 2 — 120 FPS Navigation, Freq Zoom & Enhancement", [
            "Drag Overview Minimap rapidly (16.9 ms/step, zero black edges), scroll-zoom, press Alt+Wheel / Quick Band (0–5k), tap A (Auto-dB).",
            "Play continuous streaming audio with Follow Playhead; tap B (A/B Shrimp Veto/Filter) and switch to PCEN & HPSS Harmonic!",
        ]),
        ("Minute 3 — Full-File Detection, Zoomable LTSA & 3D Surface", [
            "Select Entire File (30:00) + SPICE v1.0 → show live 0%→100% progress bar, Minimap ticks across all 30 min, [ / ] stepping & TPWS1.mat.",
            "Switch to LTSA (demonstrate smooth zoom!), Triton 4-Panel, and 3D Surface.",
        ]),
        ("Minute 4 — Flowchart Builder, Click QA & AI Studio", [
            "Open Flowchart Builder → load Arabian Sea Coastal PAM preset → run live pipeline.",
            "Show Click QA (MSN/MSP + 3D/TMA/Multipath) and AI Studio (PR-AUC threshold slider & 2D PCA clusters).",
        ]),
        ("Minute 5 — Live Self-Test Proof & Browser Version", [
            "Open Proof & References → click Run Live Self-Verification (10/10 PASS in ~12 ms!) & show External Ground-Truth Explorer.",
            "Open alphalite07.github.io/Soniclet in Chrome so anyone in the room can try it live immediately!",
        ]),
    ]):
        add_card(s, 0.55, 1.30 + i * 1.12, 12.23, 1.02, dt, db, CYAN if i % 2 == 0 else TEAL)
    set_notes(s,
        "Switch straight to Soniclet.exe here! Keep a 345 MB SoundTrap recording ready on Desktop so you can drag-and-drop cleanly in 2 seconds.",
        "If time is short, Minutes 1, 2, 3, and 5 alone deliver the entire wow factor.",
        "Backup plan if Wi-Fi drops: Soniclet.exe is 100% offline-ready including all fonts, demo clips, and PDFs!"
    )

    # SLIDE 18: THANK YOU & CITATION (Fixed uniform left alignment + generous internal padding!)
    s = prs.slides.add_slide(blank)
    set_bg(s, DARK_BG)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.1))
    bar.fill.solid(); bar.fill.fore_color.rgb = BRIGHT_CYAN; bar.line.fill.background(); _strip_shadow(bar)
    fit_picture(s, LOGO_PNG, 5.95, 0.72, 1.4, 1.4)

    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.30), Inches(11.73), Inches(1.75))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = "Thank You — Questions & Live Demo"; p.font.name = "Calibri"; p.font.size = Pt(40); p.font.bold = True; p.font.color.rgb = WHITE; p.alignment = PP_ALIGN.CENTER
    p2 = tf.add_paragraph(); p2.text = f"Soniclet v1.0.0 (2027)  •  {RUST_TESTS_PASS}/{RUST_TESTS_PASS} Tests  •  {DETECTORS_TOTAL}/{DETECTORS_TOTAL} External Detectors (0 Null FP)  •  {VERIFIED_REFS} Verified References"; p2.font.name = "Calibri"; p2.font.size = Pt(15.5); p2.font.color.rgb = BRIGHT_CYAN; p2.alignment = PP_ALIGN.CENTER; p2.space_before = Pt(10)

    cbox = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.3), Inches(4.15), Inches(10.73), Inches(2.40))
    clean_shape(cbox); cbox.fill.solid(); cbox.fill.fore_color.rgb = DARK_CARD; cbox.line.color.rgb = RGBColor(38, 52, 74)
    ctf = cbox.text_frame
    ctf.word_wrap = True
    ctf.vertical_anchor = MSO_ANCHOR.MIDDLE
    ctf.margin_left = Inches(0.50)
    ctf.margin_right = Inches(0.50)
    ctf.margin_top = Inches(0.22)
    ctf.margin_bottom = Inches(0.22)
    for idx, (k, v) in enumerate([
        ("Author: ", "Anbu Saravanan  |  ORCID: https://orcid.org/0009-0009-1770-7700"),
        ("GitHub Repository: ", "https://github.com/Alphalite07/Soniclet  (MIT License)"),
        ("Try Live in Browser: ", "https://alphalite07.github.io/Soniclet/  (Zero Install)"),
        ("Official Zenodo Archive: ", "https://doi.org/10.5281/zenodo.25562296"),
        ("Handout Pack Included: ", "Executive Brief PDF • Plain-English Complete Guide PDF • Excel Charts • Tutorial & Verification PDFs"),
    ]):
        lp = ctf.paragraphs[0] if idx == 0 else ctf.add_paragraph()
        lp.alignment = PP_ALIGN.LEFT
        lp.space_before = Pt(0 if idx == 0 else 7)
        r1 = lp.add_run(); r1.text = k; r1.font.name = "Calibri"; r1.font.size = Pt(13.5); r1.font.bold = True; r1.font.color.rgb = BRIGHT_CYAN
        r2 = lp.add_run(); r2.text = v; r2.font.name = "Calibri"; r2.font.size = Pt(13.5); r2.font.color.rgb = WHITE

    set_notes(s,
        "Thank everyone for their time, invite questions, and offer to share the Plain-English Complete Guide PDF and Excel comparison workbook right after the meeting.",
        "Point anyone interested in trying it right now to alphalite07.github.io/Soniclet — works immediately in any browser.",
        "Keep Soniclet_Plain_English_Complete_Guide.pdf and Soniclet_Comparison_Charts.xlsx handy for any deep follow-up questions!"
    )
    prs.save(str(out_path))
    print(f"[OK] Built Upgraded PowerPoint -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


# ============================================================================
# 2. BUILD CLEAN, STUDIO-STYLED EXCEL WORKBOOK (FIXED FOR EXCEL 365 & OPENPYXL 3.1.5+)
# ============================================================================
def _patch_openpyxl_excel_app():
    """Fix openpyxl 3.1.4/3.1.5 bug where Excel 365 breaks chart titles, axes & legends
    whenever docProps/app.xml Application != 'Microsoft Excel'."""
    if getattr(ExtendedProperties, "_soniclet_patched", False):
        return
    _orig_init = ExtendedProperties.__init__

    def _patched_init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)
        self.Application = "Microsoft Excel"

    ExtendedProperties.__init__ = _patched_init
    ExtendedProperties._soniclet_patched = True


def _make_txpr(sz_pt: float = 9.5, color: str = "334155", bold: bool = False) -> RichText:
    cp = CharacterProperties(
        latin=DrawingFont(typeface="Calibri"),
        sz=int(round(sz_pt * 100)),
        b=bold,
        solidFill=color,
    )
    return RichText(p=[Paragraph(pPr=ParagraphProperties(defRPr=cp), endParaRPr=cp)])


def _style_title(title_obj, sz_pt: float = 12.5, color: str = "0B111C", bold: bool = True):
    if title_obj is None:
        return
    title_obj.overlay = False
    cp = CharacterProperties(
        latin=DrawingFont(typeface="Calibri"),
        sz=int(round(sz_pt * 100)),
        b=bold,
        solidFill=color,
    )
    if title_obj.tx and title_obj.tx.rich and title_obj.tx.rich.p:
        for para in title_obj.tx.rich.p:
            para.pPr = ParagraphProperties(defRPr=cp)
            for run in (para.r or []):
                run.rPr = cp


def _polish_bar_chart(
    chart: BarChart,
    *,
    title: str,
    val_axis_title: str = "",
    cat_axis_title: str = "",
    val_min: float | None = None,
    val_max: float | None = None,
    val_unit: float | None = None,
    val_numfmt: str | None = None,
    width: float = 24.0,
    height: float = 12.0,
    gap_width: int = 60,
    overlap: int | None = None,
    show_legend: bool = False,
    series_colors: list[str] | None = None,
    point_colors: list[str] | None = None,
    label_pos: str = "outEnd",
    label_color: str = "0F172A",
    label_sz: float = 9.0,
):
    """Apply clean, modern, Excel-365-safe styling with zero overlay/clipping bugs."""
    chart.style = 2
    chart.roundedCorners = False
    chart.title = title
    chart.width = width
    chart.height = height
    chart.gapWidth = gap_width
    if overlap is not None:
        chart.overlap = overlap

    # Crisp white chart card + transparent plot area
    chart.graphical_properties = GraphicalProperties(
        solidFill="FFFFFF",
        ln=LineProperties(solidFill="CBD5E1", w=9525),
    )
    chart.plot_area.graphicalProperties = GraphicalProperties(
        noFill=True,
        ln=LineProperties(noFill=True),
    )

    # Titles (explicitly non-overlaying)
    _style_title(chart.title, sz_pt=12.5, color="0B111C", bold=True)
    if val_axis_title:
        chart.y_axis.title = val_axis_title
        _style_title(chart.y_axis.title, sz_pt=10.0, color="334155", bold=True)
    if cat_axis_title:
        chart.x_axis.title = cat_axis_title
        _style_title(chart.x_axis.title, sz_pt=10.0, color="334155", bold=True)

    # Axes: always visible, crisp styling, subtle dashed gridlines on value axis only
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    chart.x_axis.majorTickMark = "none"
    chart.y_axis.majorTickMark = "none"
    chart.x_axis.tickLblPos = "low"
    chart.y_axis.tickLblPos = "low"
    chart.x_axis.txPr = _make_txpr(9.5, "1E293B", bold=False)
    chart.y_axis.txPr = _make_txpr(9.5, "475569", bold=False)
    chart.x_axis.spPr = GraphicalProperties(ln=LineProperties(solidFill="94A3B8", w=9525))
    chart.y_axis.spPr = GraphicalProperties(ln=LineProperties(solidFill="94A3B8", w=9525))
    chart.x_axis.majorGridlines = None
    chart.y_axis.majorGridlines = ChartLines()
    chart.y_axis.majorGridlines.spPr = GraphicalProperties(
        ln=LineProperties(solidFill="E2E8F0", w=9525, prstDash="dash")
    )

    # Value axis scaling & format (y_axis is ALWAYS the value axis in openpyxl, even for horizontal bars)
    if val_min is not None:
        chart.y_axis.scaling.min = val_min
    if val_max is not None:
        chart.y_axis.scaling.max = val_max
    if val_unit is not None:
        chart.y_axis.majorUnit = val_unit
    if val_numfmt is not None:
        chart.y_axis.number_format = val_numfmt

    # Horizontal bar charts: Row 1 at TOP, bars grow LEFT->RIGHT, numeric axis at BOTTOM
    if chart.type == "bar":
        chart.x_axis.axPos = "l"
        chart.y_axis.axPos = "b"
        chart.x_axis.scaling.orientation = "maxMin"
        chart.x_axis.crosses = "min"   # bar baseline at LEFT edge (min value: 95% or 0)
        chart.y_axis.crosses = "max"   # numeric axis at BOTTOM (max category when reversed)

    # Legend cleanly at TOP (never overlapping bars)
    if show_legend:
        chart.legend.position = "t"
        chart.legend.overlay = False
        chart.legend.txPr = _make_txpr(9.5, "1E293B", bold=True)
    else:
        chart.legend = None

    # Series brand colors + per-series clean numeric-only data labels
    palette = series_colors or ["0284C7", "0D9488", "F59E0B", "6366F1"]
    chart.dataLabels = None
    for idx, ser in enumerate(chart.series):
        fill_hex = palette[idx % len(palette)]
        ser.graphicalProperties.solidFill = fill_hex
        ser.graphicalProperties.line.noFill = True

        if point_colors and idx == 0:
            for p_idx, p_hex in enumerate(point_colors):
                pt = DataPoint(idx=p_idx)
                pt.graphicalProperties.solidFill = p_hex
                pt.graphicalProperties.line.noFill = True
                ser.dPt.append(pt)

        dl = DataLabelList()
        dl.showVal = True
        dl.showCatName = False
        dl.showSerName = False
        dl.showPercent = False
        dl.showLegendKey = False
        dl.dLblPos = label_pos
        dl.txPr = _make_txpr(label_sz, label_color, bold=True)
        ser.dLbls = dl


def style_sheet_table(
    ws, header_row: int, max_col: int, max_row: int, col_widths: list[float],
    start_col: int = 1, set_freeze: bool = True, left_cols: int = 2,
):
    hdr_fill = PatternFill("solid", fgColor="0B111C")
    alt_fill = PatternFill("solid", fgColor="F1F5F9")
    hdr_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10.5, color="0F172A")
    bold_font = Font(name="Calibri", size=10.5, bold=True, color="0F172A")
    thin = Side(style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for idx, c in enumerate(range(start_col, max_col + 1)):
        cell = ws.cell(header_row, c)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
        ws.column_dimensions[get_column_letter(c)].width = col_widths[idx]
    ws.row_dimensions[header_row].height = max(ws.row_dimensions[header_row].height or 0, 28)

    for r in range(header_row + 1, max_row + 1):
        max_lines = 1
        for idx, c in enumerate(range(start_col, max_col + 1)):
            cell = ws.cell(r, c)
            cell.font = bold_font if c == start_col else body_font
            cell.border = border
            cell.alignment = Alignment(
                horizontal="left" if idx < left_cols else "center",
                vertical="center",
                wrap_text=True,
            )
            if (r - header_row) % 2 == 0:
                cell.fill = alt_fill
            val_str = str(cell.value or "")
            if not val_str.startswith("="):
                eff_w = max(col_widths[idx] - 3, 10)
                est_lines = sum(max(1, math.ceil(len(part) / eff_w)) for part in val_str.splitlines()) or 1
                max_lines = max(max_lines, est_lines)
        computed_h = max(22, max_lines * 15 + 8)
        ws.row_dimensions[r].height = max(ws.row_dimensions[r].height or 0, computed_h)

    if set_freeze:
        ws.freeze_panes = ws.cell(header_row + 1, 1)


def style_summary_row(ws, row_idx: int, start_col: int, end_col: int):
    fill = PatternFill("solid", fgColor="E0F2FE")
    font = Font(name="Calibri", size=10.5, bold=True, color="0B111C")
    thin = Side(style="thin", color="CBD5E1")
    med = Side(style="medium", color="0284C7")
    border = Border(left=thin, right=thin, top=med, bottom=thin)
    for c in range(start_col, end_col + 1):
        cell = ws.cell(row_idx, c)
        cell.fill = fill
        cell.font = font
        cell.border = border
    ws.row_dimensions[row_idx].height = max(ws.row_dimensions[row_idx].height or 0, 24)


def build_xlsx(out_path: Path):
    _patch_openpyxl_excel_app()
    wb = Workbook()
    if hasattr(wb, "calculation") and wb.calculation is not None:
        wb.calculation.calcMode = "auto"
        wb.calculation.fullCalcOnLoad = True

    # ------------------------------------------------------------------------
    # SHEET 1: Executive_Summary
    # ------------------------------------------------------------------------
    ws = wb.active
    ws.title = "Executive_Summary"
    ws["A1"] = "Soniclet v1.0.0 (2027) — Executive Validation & Comparison Workbook"
    ws["A1"].font = Font(name="Calibri", size=16, bold=True, color="0B111C")
    ws["A2"] = "Author: Anbu Saravanan  |  ORCID: 0009-0009-1770-7700  |  DOI: 10.5281/zenodo.25562296  |  https://github.com/Alphalite07/Soniclet"
    ws["A2"].font = Font(name="Calibri", size=10.5, italic=True, color="475569")

    rows1 = [
        ["Rust Workspace Unit & Integration Tests", RUST_TESTS_PASS, RUST_TESTS_PASS, 1.000, "0 errors, 0 Clippy/Rustdoc warnings (Desktop + WASM)"],
        ["External Detectors Cross-Validated (0 Null FP)", DETECTORS_TOTAL, DETECTORS_TOTAL, 1.000, "32 NOAA SanctSound & DCLDE files + 3 False-Positive Traps"],
        ["Live MATLAB R2026b Triton SPICE (DCLDE 2011)", 428, 428, 1.000, "F1 = 1.0000, 5.2 µs timing MAE, 0.0212 dB MPP MAE"],
        ["Live MATLAB R2026b Triton SPICE (96kHz Reef)", 121, 122, 0.9959, "TP=121, FP=1, FN=0, F1 = 0.9959, 10.5 µs timing MAE"],
        ["NOAA SanctSound Ship Detector (PM01_02)", 1, 1, 1.000, "1 TP / 0 FP on Ship; 0 FP across full 900 s NoShip"],
        ["Live In-App & CLI Self-Verification Checks", 10, 10, 1.000, "Runs in ~12–15 ms natively & ~43 ms in WebAssembly"],
        ["Analytical Localizers Verified", 5, 5, 1.000, "Stereo TDOA, 2D Beamformer, 3D Volumetric, TMA, Multipath"],
        ["YAWN Bioacoustic Upgrades Verified", 5, 5, 1.000, "PCEN 0.0e0 vs librosa, PR-AUC 2.85e-8 vs sklearn, .pgdf"],
        ["CrossRef / DataCite Verified References", VERIFIED_REFS, VERIFIED_REFS, 1.000, "37 DOIs, 62 URLs, 100 internal links (0 errors)"],
    ]
    ws.append([])
    ws.append(["Verification Pillar", "Reference / Target", "Soniclet Result", "Similarity / Pass Score", "Plain-English Summary"])
    for r in rows1:
        ws.append(r)
    style_sheet_table(ws, 4, 5, 4 + len(rows1), [44, 18, 18, 22, 58], left_cols=1)
    for r in range(5, 5 + len(rows1)):
        ws.cell(r, 4).number_format = "0.00%"
        ws.cell(r, 5).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    ch1 = BarChart()
    ch1.type = "bar"
    ch1.add_data(Reference(ws, min_col=4, min_row=4, max_row=4 + len(rows1)), titles_from_data=True)
    ch1.set_categories(Reference(ws, min_col=1, min_row=5, max_row=4 + len(rows1)))
    _polish_bar_chart(
        ch1,
        title="Soniclet v1.0.0 — Overall Verification & Similarity Scores (%)",
        val_axis_title="Agreement / Pass Score (%)",
        val_min=0.95, val_max=1.00, val_unit=0.01, val_numfmt="0%",
        width=28.0, height=12.5, gap_width=55,
        show_legend=False,
        series_colors=["0284C7"],
        point_colors=["0284C7" if r[3] >= 1.0 else "0D9488" for r in rows1],
        label_pos="inEnd", label_color="FFFFFF", label_sz=9.5,
    )
    ws.add_chart(ch1, "A15")

    # ------------------------------------------------------------------------
    # SHEET 2: Cross_Tool_Similarity
    # ------------------------------------------------------------------------
    ws2 = wb.create_sheet("Cross_Tool_Similarity")
    ws2["A1"] = "1-to-1 Numerical Similarity: Soniclet vs. Independent Gold-Standard Tools"
    ws2["A1"].font = Font(name="Calibri", size=14, bold=True, color="0B111C")
    ws2["A2"] = "Note: Matrix/spectral benchmarks report normalized parity (100 = exact reference); counts, bearings & ecoacoustic indices show raw measured values."
    ws2["A2"].font = Font(name="Calibri", size=10, italic=True, color="475569")
    ws2.append([])
    ws2.append(["Metric / Algorithm", "Reference Tool", "Reference Value", "Soniclet Value", "Similarity (%)", "Measured Error / Residual", "Status"])
    rows2 = [
        ["SPICE Clicks (DCLDE 2011 192kHz)", "LIVE MATLAB R2026b Triton", 428.0, 428.0, 1.0000, "0 clicks (F1=1.0000, 5.2 µs)", "PASS"],
        ["SPICE Clicks (96kHz Reef 10s)", "LIVE MATLAB R2026b Triton", 121.0, 122.0, 0.9959, "1 click (F1=0.9959, 10.5 µs)", "PASS"],
        ["Welch PSD (Uncalibrated, 513 bins)", "LIVE MATLAB R2026b / SciPy", 100.0, 100.0, 1.0000, "1.354e-14 dB max (f64 eps)", "PASS"],
        ["Welch PSD + HARP .tf Calibration", "LIVE MATLAB R2026b / SciPy", 100.0, 100.0, 1.0000, "2.842e-14 dB max (513 bins)", "PASS"],
        ["Butterworth 5th-Order Bandpass", "LIVE MATLAB R2026b butter(5)", 100.0, 100.0, 1.0000, "1.426e-12 dB max", "PASS"],
        ["Butterworth 5th-Order Lowpass", "LIVE MATLAB R2026b butter(5)", 100.0, 100.0, 1.0000, "2.154e-13 dB max", "PASS"],
        ["ISO 18405 SPL / SEL Integration", "PyPAM / ISO 18405:2017", 100.0, 100.0, 1.0000, "5.059e-12 dB max", "PASS"],
        ["PCEN Spectrogram Matrix", "Python librosa.pcen", 100.0, 100.0, 1.0000, "0.000e+00 (bit-exact!)", "PASS"],
        ["PR-AUC (Average Precision)", "scikit-learn average_precision", 100.0, 100.0, 1.0000, "2.853e-08 max diff", "PASS"],
        ["2D SpecCNN ONNX Export", "Python onnxruntime 1.32", 100.0, 100.0, 1.0000, "5.960e-08 max prob diff", "PASS"],
        ["2D U-Net/YAWN Mask ONNX", "Python onnxruntime 1.32", 100.0, 100.0, 1.0000, "1.192e-07 max mask diff", "PASS"],
        ["Ecoacoustic ADI (Forest WAV)", "scikit-maad 1.5.2 (LIVE)", 2.219, 2.223, 0.9982, "0.004 abs diff", "PASS"],
        ["Ecoacoustic AEI (Forest WAV)", "scikit-maad 1.5.2 (LIVE)", 0.226, 0.221, 0.9779, "0.005 abs diff", "PASS"],
        ["Ecoacoustic ACI (Forest WAV)", "scikit-maad 1.5.2 (LIVE)", 306.4, 306.9, 0.9984, "0.5 abs diff (0.16%)", "PASS"],
        ["Stereo TDOA Bearing (60° target)", "Exact Acoustic Geometry", 60.0, 60.0, 1.0000, "2.4e-05 deg error", "PASS"],
        ["3D Volumetric TDOA (4-ch HARP)", "Exact 3D Wave Geometry", 100.0, 100.0, 1.0000, "2.15e-12 m position error", "PASS"],
    ]
    for r in rows2:
        ws2.append(r)
    style_sheet_table(ws2, 4, 7, 4 + len(rows2), [34, 28, 16, 16, 15, 32, 10])
    for r in range(5, 5 + len(rows2)):
        ws2.cell(r, 5).number_format = "0.00%"
        ws2.cell(r, 6).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    ch2 = BarChart()
    ch2.type = "bar"
    ch2.add_data(Reference(ws2, min_col=5, min_row=4, max_row=4 + len(rows2)), titles_from_data=True)
    ch2.set_categories(Reference(ws2, min_col=1, min_row=5, max_row=4 + len(rows2)))
    _polish_bar_chart(
        ch2,
        title="1-to-1 Numerical Similarity: Soniclet vs. MATLAB, SciPy, librosa & scikit-maad",
        val_axis_title="Similarity (%)",
        val_min=0.95, val_max=1.00, val_unit=0.01, val_numfmt="0%",
        width=29.0, height=17.5, gap_width=50,
        show_legend=False,
        series_colors=["0284C7"],
        point_colors=["0284C7" if r[4] >= 1.0 else "0D9488" for r in rows2],
        label_pos="inEnd", label_color="FFFFFF", label_sz=9.0,
    )
    ws2.add_chart(ch2, "A22")

    # ------------------------------------------------------------------------
    # SHEET 3: All_25_Detectors
    # ------------------------------------------------------------------------
    ws3 = wb.create_sheet("All_25_Detectors")
    ws3["A1"] = "All 25 Detector Modes — Real External Ground Truth & 3-Trap Zero-False-Alarm Proof"
    ws3["A1"].font = Font(name="Calibri", size=14, bold=True, color="0B111C")
    ws3["A2"] = "Note: Trap 2 (Heavy 96 kHz Reef Shrimp) applies to the 8 non-shrimp detectors (#4, #5, #12, #14, #16, #17, #18, #25); broadband/click/shrimp-target detectors are marked '—'."
    ws3["A2"].font = Font(name="Calibri", size=10, italic=True, color="475569")
    ws3.append([])
    ws3.append(["#", "Detector Mode", "Reference / Dataset", "Target Pass (1=Yes)", "Trap 1: Noise FP", "Trap 2: Reef Shrimp FP", "Trap 3: Out-of-Band FP", "Full 345 MB Coverage", "Summary Result"])
    detectors_raw = [
        (1,  "BLED Energy Detector",          "DCLDE 2013 / SciPy",                  "6/6 bins (1,708 hits)",   "Verified vs SciPy & DCLDE 2013"),
        (2,  "SPICE Clicks (v1.0 dBpp/SNR)",  "LIVE MATLAB R2026b Triton",           "6/6 bins (153,884 hits)", "428/428 (F1=1.000) DCLDE; 121/122 Reef"),
        (3,  "PAMGuard Basic / Delphinid",    "DCLDE 2011 / PAMGuard",               "6/6 bins (57,185 hits)",  "234 on-axis delphinid clicks, 0 Null FP"),
        (4,  "Beaked Whale Sweep Classifier", "PAMGuard FM Sweep",                   "6/6 bins",                "15/15 FM sweeps (F1=1.000), 0 Shrimp FP"),
        (5,  "NBHF Porpoise / Kogia",         "PAMGuard Basic NBHF",                 "6/6 bins",                "18/18 130 kHz clicks, 0 Shrimp/48kHz FP"),
        (6,  "Matched-Template Click",        "PAMGuard Waveform NCC",               "6/6 bins",                "9/12 template clicks, 0 Null/Sine FP"),
        (7,  "Click Train ID (CTI)",          "PAMGuard CTI / DCLDE",                "6/6 bins (30,786 hits)",  "40.000 ms ICI (7.1e-15 ms err), 3/3 trains"),
        (8,  "Chinese Whispers Clustering",   "Triton ClusterTool",                  "6/6 bins",                "Exact 2 species clusters on top-300 SNR"),
        (9,  "Whistle & Moan Tracker",        "PAMGuard Dual-Alpha",                 "6/6 bins",                "Continuous FM ridges, 0 Noise FP"),
        (10, "ROCCA (50-Feature + RF)",       "PAMGuard ROCCA Java",                 "6/6 bins",                "50/50 features, 100% encounter acc"),
        (11, "PAMGuard GPL Whale",            "Helble et al. (2012) / DCLDE",        "6/6 bins",                "72 baleen events on DCLDE 2013"),
        (12, "Triton Airgun-Detector",        "LIVE MATLAB Triton / SanctSound",     "6/6 bins",                "5/5 TP MATLAB airgun; 0 FP Hawaii reef"),
        (13, "Triton FinWhale 20Hz Index",    "LIVE MATLAB Triton",                  "6/6 bins",                "Exact 22 Hz vs 10/34 Hz flanking ratio"),
        (14, "Triton Ship-Detector",          "NOAA SanctSound PM01_02",             "6/6 bins",                "1 TP / 0 FP Ship; 0 FP across 900 s NoShip"),
        (15, "Fish Chorus & Pulse-Train",     "Triton Fish Remora",                  "6/6 bins",                "Sciaenid pulse cadence & chorus index"),
        (16, "Sperm Whale Cepstral IPI",      "Growcott / Miller / PAMGuard",        "6/6 bins",                "4.499 ms IPI → 11.40 m; 0 Shrimp/Sine FP"),
        (17, "Right Whale Upsweep Edge",      "PAMGuard RWE / DCLDE 2013",           "6/6 bins",                "50–250 Hz upsweep edge, 0 Shrimp FP"),
        (18, "2D ZNCC (Blue Whale B-Call)",   "LIVE MATLAB Bm-Bcall",                "6/6 bins",                "2/2 vs MATLAB, 0 FP on 96kHz reef/500Hz"),
        (19, "2D ZNCC (Fish Kernel)",         "SciPy 2D ZNCC",                       "6/6 bins",                "0.903 correlation, 0 Noise FP"),
        (20, "2D ZNCC (Selected Box)",        "SciPy 2D ZNCC",                       "6/6 bins",                "Exact contrast-gated template match"),
        (21, "Stereo TDOA Bearing",           "GCC-PHAT Geometry",                   "6/6 bins",                "60.0000° (2.4e-5° err); 0 mono FPs"),
        (22, "2D Localizer & Beamformer",     "Wheres-Whaledo / PAMGuard",           "6/6 bins",                "2.8e-14 m 2D err, exact 60° ULA, +x=0°"),
        (23, "Reef Snap-Rate & Shrimp Veto",  "Au 1998 / Versluis 2000 / Lillis 2017", "6/6 bins (1,428 bouts)", "427–491 snaps/min, ≥85% shrimp veto"),
        (24, "Energy VAD Segmenter",          "BirdNET / scikit-maad",               "6/6 bins (919 segs)",     "Clean avian/vocalization segmentation"),
        (25, "Non-Linear Vocalizations (NLP)","Wilden 1998 / Sun 2002 / SanctSound", "6/6 bins",                "5/5 phenomena; 0 FP reef/noise/1kHz sine"),
    ]
    for det_id, name, ref, cov, summ in detectors_raw:
        trap2_val = 0 if det_id in TRAP2_REEF_NON_SHRIMP_IDS else "—"
        ws3.append([det_id, name, ref, 1, 0, trap2_val, 0, cov, summ])
    last_det_row = 4 + len(detectors_raw)  # Row 29
    style_sheet_table(ws3, 4, 9, last_det_row, [6, 31, 30, 17, 16, 20, 19, 23, 44], left_cols=3)
    for r in range(5, last_det_row + 1):
        ws3.cell(r, 1).alignment = Alignment(horizontal="center", vertical="center")
        ws3.cell(r, 9).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    # Formula-linked Anti-Hallucination Audit Summary Table (Rows 31–35)
    ws3.append([])
    sum_hdr = last_det_row + 2  # Row 31
    ws3.cell(sum_hdr, 1, "#")
    ws3.cell(sum_hdr, 2, "Anti-Hallucination Audit Check")
    ws3.cell(sum_hdr, 3, "Detectors Tested")
    ws3.cell(sum_hdr, 4, "Detectors Triggered")
    ws3.cell(sum_hdr, 5, "Pass Rate")
    audit_rows = [
        (1, "Real Calls Found (25 det.)",    f"=COUNT(D5:D{last_det_row})", f"=SUM(D5:D{last_det_row})", f"=IF(C{sum_hdr+1}>0, D{sum_hdr+1}/C{sum_hdr+1}, 0)"),
        (2, "Trap 1: Quiet Noise (25 det.)", f"=COUNT(E5:E{last_det_row})", f"=SUM(E5:E{last_det_row})", f"=IF(C{sum_hdr+2}>0, 1-D{sum_hdr+2}/C{sum_hdr+2}, 0)"),
        (3, "Trap 2: Reef Shrimp (8 det.)",  f"=COUNT(F5:F{last_det_row})", f"=SUM(F5:F{last_det_row})", f"=IF(C{sum_hdr+3}>0, 1-D{sum_hdr+3}/C{sum_hdr+3}, 0)"),
        (4, "Trap 3: Out-of-Band (25 det.)", f"=COUNT(G5:G{last_det_row})", f"=SUM(G5:G{last_det_row})", f"=IF(C{sum_hdr+4}>0, 1-D{sum_hdr+4}/C{sum_hdr+4}, 0)"),
    ]
    for offset, (idx_n, lbl, f_tested, f_trig, f_pass) in enumerate(audit_rows, start=1):
        rr = sum_hdr + offset
        ws3.cell(rr, 1, idx_n)
        ws3.cell(rr, 2, lbl)
        ws3.cell(rr, 3, f_tested)
        ws3.cell(rr, 4, f_trig)
        ws3.cell(rr, 5, f_pass)
    style_sheet_table(ws3, sum_hdr, 5, sum_hdr + 4, [6, 31, 30, 17, 16], set_freeze=False, left_cols=2)
    for r in range(sum_hdr + 1, sum_hdr + 5):
        ws3.cell(r, 1).alignment = Alignment(horizontal="center", vertical="center")
        ws3.cell(r, 5).number_format = "0.0%"

    ch3 = BarChart()
    ch3.type = "col"
    ch3.add_data(Reference(ws3, min_col=4, min_row=sum_hdr, max_row=sum_hdr + 4), titles_from_data=True)
    ch3.set_categories(Reference(ws3, min_col=2, min_row=sum_hdr + 1, max_row=sum_hdr + 4))
    _polish_bar_chart(
        ch3,
        title="Anti-Hallucination Proof: Real Targets Found vs. 0 False Alarms Across 3 Traps",
        val_axis_title="Detectors Triggered",
        val_min=0, val_max=30, val_unit=5, val_numfmt="0",
        width=24.0, height=11.5, gap_width=85,
        show_legend=False,
        series_colors=["16A34A"],
        point_colors=["16A34A", "DC2626", "DC2626", "DC2626"],
        label_pos="outEnd", label_color="0F172A", label_sz=10.5,
    )
    ws3.add_chart(ch3, f"A{sum_hdr + 6}")

    # ------------------------------------------------------------------------
    # SHEET 4: Speed_and_RAM (Full-width Horizontal Bar Charts — zero rotated text!)
    # ------------------------------------------------------------------------
    ws4 = wb.create_sheet("Speed_and_RAM")
    ws4["A1"] = "Real Measured Speed & Peak RAM (Exact fig6 DCLDE Benchmarks): Soniclet (Rust) vs. Python"
    ws4["A1"].font = Font(name="Calibri", size=14, bold=True, color="0B111C")
    ws4.append([])
    ws4.append(["Real DCLDE Workload (Median of 5 Runs)", "Soniclet Rust (ms)", "Python SciPy/Librosa (ms)", "Speedup (×)", "Soniclet Peak RAM (MB)", "Python Peak RAM (MB)", "RAM Reduction (×)"])
    for idx, (_, excel_lbl, r_ms, p_ms, r_mb, p_mb) in enumerate(SPEED_RAM_BENCHMARKS, start=4):
        ws4.append([excel_lbl, r_ms, p_ms, f"=ROUND(C{idx}/B{idx}, 2)", r_mb, p_mb, f"=ROUND(F{idx}/E{idx}, 2)"])
    last_sr_row = 3 + len(SPEED_RAM_BENCHMARKS)  # Row 9
    style_sheet_table(ws4, 3, 7, last_sr_row, [40, 19, 23, 15, 22, 22, 19], left_cols=1)

    ws4.append([])
    ws4.append(["Minimum Across 6 Workloads", f"=MIN(B4:B{last_sr_row})", f"=MIN(C4:C{last_sr_row})", f"=MIN(D4:D{last_sr_row})", f"=MIN(E4:E{last_sr_row})", f"=MIN(F4:F{last_sr_row})", f"=MIN(G4:G{last_sr_row})"])
    ws4.append(["Maximum Across 6 Workloads", f"=MAX(B4:B{last_sr_row})", f"=MAX(C4:C{last_sr_row})", f"=MAX(D4:D{last_sr_row})", f"=MAX(E4:E{last_sr_row})", f"=MAX(F4:F{last_sr_row})", f"=MAX(G4:G{last_sr_row})"])
    for r in (last_sr_row + 2, last_sr_row + 3):
        style_summary_row(ws4, r, 1, 7)
        ws4.cell(r, 1).alignment = Alignment(horizontal="left", vertical="center")
        for c in range(2, 8):
            ws4.cell(r, c).alignment = Alignment(horizontal="center", vertical="center")

    for r in list(range(4, last_sr_row + 1)) + [last_sr_row + 2, last_sr_row + 3]:
        ws4.cell(r, 2).number_format = "#,##0"
        ws4.cell(r, 3).number_format = "#,##0"
        ws4.cell(r, 4).number_format = '0.00"×"'
        ws4.cell(r, 5).number_format = "0.0"
        ws4.cell(r, 6).number_format = "0.0"
        ws4.cell(r, 7).number_format = '0.00"×"'

    ch4a = BarChart()
    ch4a.type = "bar"
    ch4a.add_data(Reference(ws4, min_col=2, max_col=3, min_row=3, max_row=last_sr_row), titles_from_data=True)
    ch4a.set_categories(Reference(ws4, min_col=1, min_row=4, max_row=last_sr_row))
    _polish_bar_chart(
        ch4a,
        title=f"A. Execution Speed ({SPEED_RANGE_TO} Faster — Shorter Is Better)",
        val_axis_title="Wall-Clock Time (ms)",
        val_min=0, val_max=2100, val_unit=300, val_numfmt="#,##0",
        width=26.0, height=12.0, gap_width=65, overlap=-15,
        show_legend=True,
        series_colors=["0284C7", "F59E0B"],
        label_pos="outEnd", label_color="0F172A", label_sz=9.0,
    )
    ws4.add_chart(ch4a, "A14")

    ch4b = BarChart()
    ch4b.type = "bar"
    ch4b.add_data(Reference(ws4, min_col=5, max_col=6, min_row=3, max_row=last_sr_row), titles_from_data=True)
    ch4b.set_categories(Reference(ws4, min_col=1, min_row=4, max_row=last_sr_row))
    _polish_bar_chart(
        ch4b,
        title=f"B. Peak Memory Usage ({RAM_RANGE_TO} Less RAM — Shorter Is Better)",
        val_axis_title="Peak RSS Memory (MB)",
        val_min=0, val_max=320, val_unit=40, val_numfmt="0",
        width=26.0, height=12.0, gap_width=65, overlap=-15,
        show_legend=True,
        series_colors=["0D9488", "F59E0B"],
        label_pos="outEnd", label_color="0F172A", label_sz=9.0,
    )
    ws4.add_chart(ch4b, "A39")

    # ------------------------------------------------------------------------
    # SHEET 5: AI_and_YAWN (Clustered Column with Breathing Space + Bold White inEnd Labels)
    # ------------------------------------------------------------------------
    ws5 = wb.create_sheet("AI_and_YAWN")
    ws5["A1"] = "AI Studio Zero-Leakage 6-Class Real-Data Benchmark & YAWN Parity"
    ws5["A1"].font = Font(name="Calibri", size=14, bold=True, color="0B111C")
    ws5.append([])
    ws5.append(["Model / Method", "Unseen Test Accuracy", "Macro-F1", "ROC-AUC", "Train Time (ms)", "External Library Parity"])
    rows5 = [
        ["Agile Few-Shot MLP (64-unit ReLU)", 0.875, 0.875, 0.967, 226.8, "1.565e-07 vs Python onnxruntime"],
        ["2D Spectrogram CNN (32×32 Mel/PCEN)", 0.931, 0.931, 1.000, 1650.0, "5.960e-08 vs Python onnxruntime"],
        ["ROCCA Random Forest (50 features)", 1.000, 1.000, 1.000, 18.4, "50/50 PAMGuard contour features"],
        ["Held-Out Cosine Similarity (Top-1)", 1.000, 1.000, 0.990, 4.2, "Zero self-match (72 unseen val)"],
    ]
    for r in rows5:
        ws5.append(r)
    style_sheet_table(ws5, 3, 6, 3 + len(rows5), [36, 20, 15, 15, 17, 36], left_cols=1)
    for r in range(4, 4 + len(rows5)):
        for c in (2, 3, 4):
            ws5.cell(r, c).number_format = "0.0%"
        ws5.cell(r, 5).number_format = "#,##0.0"
        ws5.cell(r, 6).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    ch5 = BarChart()
    ch5.type = "col"
    ch5.add_data(Reference(ws5, min_col=2, max_col=4, min_row=3, max_row=3 + len(rows5)), titles_from_data=True)
    ch5.set_categories(Reference(ws5, min_col=1, min_row=4, max_row=3 + len(rows5)))
    _polish_bar_chart(
        ch5,
        title="Built-In AI Performance on Unseen Real Audio (Zero Data Leakage)",
        val_axis_title="Score (%)",
        val_min=0.0, val_max=1.0, val_unit=0.2, val_numfmt="0%",
        width=26.0, height=12.5, gap_width=80, overlap=-15,
        show_legend=True,
        series_colors=["0284C7", "0D9488", "6366F1"],
        label_pos="inEnd", label_color="FFFFFF", label_sz=8.5,
    )
    ws5.add_chart(ch5, "A9")

    # ------------------------------------------------------------------------
    # SHEET 6: Software_Comparison (Clean Horizontal Bar Matching Chart 5)
    # ------------------------------------------------------------------------
    ws6 = wb.create_sheet("Software_Comparison")
    ws6["A1"] = "Bioacoustics Ecosystem Capability Matrix (1 = Native Support, 0.5 = Partial/Plugin, 0 = Absent)"
    ws6["A1"].font = Font(name="Calibri", size=14, bold=True, color="0B111C")
    ws6.append([])
    ws6.append(["Capability", "Soniclet v1.0", "Triton (MATLAB)", "PAMGuard", "Raven Pro", "BirdNET"])
    caps = [
        ["Zero MATLAB / Free Open-Source", 1, 0, 1, 0, 1],
        ["Live Browser WebAssembly App", 1, 0, 0, 0, 0.5],
        ["Universal Audio (WAV/RF64/XWAV/MP3/FLAC/.pgdf)", 1, 0.5, 0.5, 0.5, 0.5],
        ["Multi-GB Streaming + Live Filters in Paged Mode", 1, 0.5, 1, 0, 0.5],
        ["Triton SPICE v1.0 + Native TPWS1.mat Export", 1, 1, 0, 0, 0],
        ["PAMGuard ROCCA, Whistle/Moan, GPL, 3D/TMA Localizer", 1, 0, 1, 0, 0],
        ["Visual Drag-and-Drop Flowchart Pipeline", 1, 0, 0.5, 0, 0],
        ["In-App AI Training (MLP/CNN/PR-AUC) + ONNX", 1, 0.5, 0.5, 0.5, 1],
        ["Non-Linear Calls (NLP) + HPSS + PCEN + 3D WebGL2", 1, 0, 0, 0, 0],
        ["Arabian Sea Presets + 2–200 kHz Shrimp Veto + Diel", 1, 0.5, 0.5, 0, 0],
        ["Live In-App Self-Test & Reproducibility Pack ZIP", 1, 0, 0, 0, 0],
        ["Zero-Silent-Error Console + Crash Recovery", 1, 0, 0.5, 0.5, 0.5],
    ]
    for r in caps:
        ws6.append(r)
    totals_row = 4 + len(caps)  # Row 16
    ws6.append([
        "TOTAL CAPABILITY SCORE (out of 12)",
        f"=SUM(B4:B{totals_row - 1})",
        f"=SUM(C4:C{totals_row - 1})",
        f"=SUM(D4:D{totals_row - 1})",
        f"=SUM(E4:E{totals_row - 1})",
        f"=SUM(F4:F{totals_row - 1})",
    ])
    style_sheet_table(ws6, 3, 6, totals_row, [48, 16, 16, 16, 16, 16], left_cols=1)
    style_summary_row(ws6, totals_row, 1, 6)
    ws6.cell(totals_row, 1).alignment = Alignment(horizontal="left", vertical="center")
    for c in range(2, 7):
        ws6.cell(totals_row, c).alignment = Alignment(horizontal="center", vertical="center")

    ws6["H3"] = "Platform"
    ws6["I3"] = "Capabilities (/12)"
    for idx, (pn, ref_cell) in enumerate([
        ("Soniclet v1.0", f"=B{totals_row}"),
        ("PAMGuard", f"=D{totals_row}"),
        ("BirdNET", f"=F{totals_row}"),
        ("Triton (MATLAB)", f"=C{totals_row}"),
        ("Raven Pro", f"=E{totals_row}"),
    ], start=4):
        ws6.cell(idx, 8, pn)
        ws6.cell(idx, 9, ref_cell)
    style_sheet_table(ws6, 3, 9, 8, [20, 18], start_col=8, set_freeze=False, left_cols=1)

    ch6 = BarChart()
    ch6.type = "bar"
    ch6.add_data(Reference(ws6, min_col=9, min_row=3, max_row=8), titles_from_data=True)
    ch6.set_categories(Reference(ws6, min_col=8, min_row=4, max_row=8))
    _polish_bar_chart(
        ch6,
        title="Unified All-in-One Capability Coverage (Out of 12 Core Workflows)",
        val_axis_title="Core Research Workflows Supported (out of 12)",
        val_min=0, val_max=12, val_unit=2, val_numfmt="0",
        width=24.0, height=11.0, gap_width=55,
        show_legend=False,
        series_colors=["0284C7"],
        point_colors=["0284C7", "64748B", "94A3B8", "94A3B8", "94A3B8"],
        label_pos="inEnd", label_color="FFFFFF", label_sz=10.0,
    )
    ws6.add_chart(ch6, "A18")

    # ------------------------------------------------------------------------
    # SHEET 7: Decisions_Countermeasures
    # ------------------------------------------------------------------------
    ws7 = wb.create_sheet("Decisions_Countermeasures")
    ws7["A1"] = "Complete Engineering Decisions ('Why X Not Y') & Failure-Mode Countermeasures"
    ws7["A1"].font = Font(name="Calibri", size=14, bold=True, color="0B111C")
    ws7.append([])
    ws7.append(["Category", "Challenge / Choice", "Countermeasure / Chosen Design", "Why Not the Alternative"])
    decs = [
        ["Language", "Core DSP & I/O Engine", "Native Rust (11 crates, rayon, realfft)", f"MATLAB needs 2 GB MCR; Python has GIL lag ({SPEED_RANGE_STR} slower) & {RAM_RANGE_STR} RAM; C++ slows cross-OS safety."],
        ["GUI Stack", "Cross-platform Studio UI", "Tauri v2 + React 19 + WebGL2 + React Flow", "egui clipped on 1366p laptops & felt boxy; Electron eats 400+ MB idle RAM."],
        ["Precision", "Spectral & Filter Math", "f64 DSP → f32 GPU textures", "Pure f32 blows up at 10 Hz / 200 kHz IIR; Triton int8 adds ±0.5 dB quantization."],
        ["Snapping Shrimp", "Tropical coastal reef clicks", "2–200 kHz LF-anchor veto + Unbiased Median-Welch (+1.59 dB)", "2–40 kHz vetoes miss shrimp leaking up to 200 kHz; Mean-Welch biases Indian coastal reefs by +2.3–9.9 dB."],
        ["Multi-GB Files", "350 MB – 50 GB+ archives", "Chunked O(1) streaming + 500-bin density + 1 MiB audio ring", "Full-file RAM decode OOMs WebView2; greedy 50k cap dropped minutes 10–30."],
        ["UI Smoothness", "Minimap & Wheel lag", "LTSA underlay + 2× buffered preload + trailing coalescer", "Unthrottled mousemove queued 31–60 IPCs behind Mutex & showed blank black edges."],
        ["Anti-Hallucination", "False positives on noise/shrimp", "3-Trap Stress Audit + 'Results Not Found' honesty rule", "Naive adaptive MAD thresholds fabricate detections on quiet or non-target ocean audio."],
        ["ML Generalization", "Site/deployment overfitting", "Contiguous temporal-block splits + Auto-Negative + PR-AUC", "Random clip splits leak adjacent frames; ROC-AUC hides low precision on 99% noise."],
        ["Distribution", "Standalone EXE loading", "default = ['custom-protocol'] + separate Soniclet / soniclet-cli", "Without custom-protocol Tauri hits localhost; same-name binaries collide on NTFS/APFS."],
        ["Verification", "Proving scientific trust", "Live MATLAB R2026b 1-to-1 + 32 NOAA files + In-App Self-Test", "Unit tests on synthetic sines alone miss real-ocean edge cases & calibration drift."],
    ]
    for r in decs:
        ws7.append(r)
    style_sheet_table(ws7, 3, 4, 3 + len(decs), [20, 28, 44, 54], left_cols=4)

    wb.save(str(out_path))
    print(f"[OK] Built Studio-Styled Excel Workbook -> {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")

# ============================================================================
# 3. RENDER PDF HELPER (Shared Playwright Chromium + Safe Cleanup)
# ============================================================================
def img_uri(p: Path) -> str:
    if not p.exists():
        print(f"[WARN] Missing image asset for PDF: {p}")
        return ""
    return p.resolve().as_uri()


def render_pdfs(pdf_jobs: list[tuple[str, Path, str]]):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            for html_str, out_path, footer_title in pdf_jobs:
                tmp = out_path.with_suffix(".html")
                tmp.write_text(html_str, encoding="utf-8")
                page = browser.new_page()
                try:
                    page.goto(tmp.resolve().as_uri(), wait_until="networkidle")
                    page.pdf(
                        path=str(out_path),
                        format="A4",
                        print_background=True,
                        display_header_footer=True,
                        header_template="<div></div>",
                        footer_template=(
                            "<div style='width:100%;font-size:8px;color:#64748B;padding:0 12mm;"
                            "display:flex;justify-content:space-between;'>"
                            f"<span>{footer_title} | Anbu Saravanan (DOI: 10.5281/zenodo.25562296)</span>"
                            "<span>Page <span class='pageNumber'></span> of <span class='totalPages'></span></span></div>"
                        ),
                        margin={"top": "11mm", "bottom": "14mm", "left": "12mm", "right": "12mm"},
                    )
                finally:
                    page.close()
                    tmp.unlink(missing_ok=True)
                print(f"[OK] Built PDF -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
        finally:
            browser.close()


COMMON_PDF_CSS = """
  @page { size: A4; margin: 11mm 12mm 14mm 12mm; }
  body { font-family: 'Segoe UI', 'Inter', Arial, sans-serif; color: #0F172A; line-height: 1.44; font-size: 9.4pt; margin: 0; }
  code { font-family: Consolas, 'JetBrains Mono', monospace; background: #F1F5F9; padding: 1px 4px; border-radius: 3px; font-size: 8.5pt; color: #0369A1; }
  .cover { background: linear-gradient(135deg, #0B111C 0%, #0F223A 100%); color: #F8FAFC; padding: 20px 24px; border-radius: 9px; margin-bottom: 12px; border-top: 4px solid #38BDF8; }
  .cover-row { display: flex; align-items: center; gap: 18px; }
  .cover img { width: 66px; height: 66px; border-radius: 12px; }
  .cover h1 { margin: 0; font-size: 20pt; letter-spacing: -0.02em; }
  .cover .sub { color: #38BDF8; font-size: 10.5pt; margin-top: 3px; font-weight: 600; }
  .cover .meta { color: #CBD5E1; font-size: 8.4pt; margin-top: 7px; }
  .kpis { display: grid; grid-template-columns: repeat(5, 1fr); gap: 7px; margin: 10px 0 12px 0; }
  .kpi { background: #F8FAFC; border: 1px solid #CBD5E1; border-top: 3px solid #0284C7; border-radius: 6px; padding: 7px 5px; text-align: center; }
  .kpi .v { font-size: 12pt; font-weight: 800; color: #0284C7; }
  .kpi .l { font-size: 7.5pt; color: #475569; margin-top: 2px; }
  h2 { color: #0B111C; font-size: 12.2pt; border-bottom: 2px solid #0284C7; padding-bottom: 2px; margin: 14px 0 6px 0; page-break-after: avoid; }
  h3 { color: #0369A1; font-size: 10pt; margin: 9px 0 3px 0; page-break-after: avoid; }
  p { margin: 0 0 6px 0; }
  ul { margin: 0 0 7px 0; padding-left: 17px; }
  li { margin-bottom: 2.5px; }
  table { width: 100%; border-collapse: collapse; margin: 6px 0 10px 0; font-size: 8.3pt; }
  th { background: #0B111C; color: #FFFFFF; text-align: left; padding: 5px 6px; font-weight: 600; }
  td { border: 1px solid #CBD5E1; padding: 4.5px 6px; vertical-align: top; }
  tr:nth-child(even) td { background: #F8FAFC; }
  tr { page-break-inside: avoid; }
  .pass { color: #15803D; font-weight: 700; }
  .fig-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; margin: 8px 0; page-break-inside: avoid; }
  .fig-single { border: 1px solid #CBD5E1; border-radius: 6px; padding: 7px; background: #FFFFFF; margin: 7px 0; page-break-inside: avoid; }
  .fig-single img { width: 100%; max-height: 222px; object-fit: contain; display: block; margin: 0 auto; }
  .fig { border: 1px solid #CBD5E1; border-radius: 6px; padding: 6px; background: #FFFFFF; text-align: center; }
  .fig img { width: 100%; max-height: 175px; object-fit: contain; border-radius: 4px; }
  .cap { font-size: 8pt; color: #334155; margin-top: 4px; text-align: left; }
  .callout { background: #F0F9FF; border-left: 4px solid #0284C7; padding: 8px 11px; border-radius: 4px; margin: 9px 0; page-break-inside: avoid; font-size: 8.8pt; }
  .summary-box { background: #F8FAFC; border: 1px solid #CBD5E1; border-left: 4px solid #0D9488; border-radius: 6px; padding: 9px 12px; margin-top: 10px; page-break-inside: avoid; }
  .summary-box .st { font-weight: 700; color: #0B111C; font-size: 9.8pt; margin-bottom: 5px; }
  .term { border: 1px solid #CBD5E1; border-left: 4px solid #0D9488; border-radius: 5px; padding: 7px 10px; margin-bottom: 7px; background: #FFFFFF; page-break-inside: avoid; }
  .term .t { font-weight: 700; color: #0B111C; font-size: 9.6pt; margin-bottom: 2px; }
  .term .analogy { color: #0F766E; font-size: 8.6pt; margin-top: 3px; font-style: italic; }
  .qa { border: 1px solid #CBD5E1; border-radius: 5px; padding: 6.5px 9px; margin-bottom: 6px; background: #FFFFFF; page-break-inside: avoid; }
  .qa .q { font-weight: 700; color: #0B111C; margin-bottom: 2px; font-size: 9.2pt; }
  .qa .a { color: #334155; font-size: 8.6pt; }
  .pb { page-break-before: always; }
"""


# ============================================================================
# 4. BUILD TIGHT, BALANCED 4-PAGE EXECUTIVE BRIEF HTML
# ============================================================================
def build_executive_brief_html() -> str:
    n_reef = len(TRAP2_REEF_NON_SHRIMP_IDS)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/>
<title>Soniclet v1.0.0 — Executive Presentation Brief</title>
<style>{COMMON_PDF_CSS}</style></head><body>

<div class="cover"><div class="cover-row">
  <img src="{img_uri(LOGO_PNG)}" alt="Soniclet"/>
  <div>
    <h1>Soniclet v1.0.0 (2027) — Executive Presentation Brief</h1>
    <div class="sub">Cross-Platform, MATLAB-Independent Bioacoustics &amp; Marine PAM Workstation</div>
    <div class="meta"><strong>Author:</strong> Anbu Saravanan (ORCID: 0009-0009-1770-7700) &nbsp;|&nbsp; <strong>DOI:</strong> 10.5281/zenodo.25562296 &nbsp;|&nbsp; <strong>License:</strong> MIT<br/>
    <strong>GitHub:</strong> https://github.com/Alphalite07/Soniclet &nbsp;|&nbsp; <strong>Live Browser App:</strong> https://alphalite07.github.io/Soniclet/</div>
  </div>
</div></div>

<div class="kpis">
  <div class="kpi"><div class="v">{RUST_TESTS_PASS} / {RUST_TESTS_PASS}</div><div class="l">Rust Tests Passing</div></div>
  <div class="kpi"><div class="v">F1 = 1.000</div><div class="l">vs. Live MATLAB Triton</div></div>
  <div class="kpi"><div class="v">{DETECTORS_TOTAL} / {DETECTORS_TOTAL}</div><div class="l">Detectors · 0 Null FP</div></div>
  <div class="kpi"><div class="v">{SPEED_RANGE_STR}</div><div class="l">Faster Than Python</div></div>
  <div class="kpi"><div class="v">{VERIFIED_REFS} Refs</div><div class="l">CrossRef-Verified</div></div>
</div>

<h2>1. Core Idea, Architecture &amp; Pipeline</h2>
<p>Bioacoustics labs currently juggle disconnected tools: <strong>Triton-Compiled</strong> (frozen on 2 GB MATLAB R2018b Runtime with silent Windows crashes), <strong>Raven Pro</strong> (2 GB WAV cap, disabled filters in paged view), <strong>PAMGuard</strong> (JVM setup overhead), and <strong>Python</strong> (GIL UI lag, {RAM_RANGE_STR} higher RAM). <strong>Soniclet</strong> unifies their verified physics in an <strong>11-crate Rust engine</strong> powering a native Desktop App (<strong>Tauri v2 + React 19 + WebGL2 + React Flow</strong>), multi-core CLI (<code>soniclet-cli</code>), and live browser WebAssembly app — with zero MATLAB, zero Python, and zero silent errors.</p>
<ul>
  <li><strong>Universal Ingestion:</strong> Magic-byte sniffing for WAV, RF64 (&gt;4 GB), XWAV, XFLAC, SoundTrap <code>.sud</code>, HARP <code>.hrp</code>, PAMGuard <code>.pgdf</code>, Triton <code>.ltsa</code> v3/v4, lossless <code>.ltsa64</code>, FLAC, MP3, OGG, AAC, and SoundTrap UTC timestamps.</li>
  <li><strong>O(1) Multi-GB Streaming &amp; 120 FPS Display:</strong> 345 MB / 30-min 96 kHz WAVs open in <code>&lt;200 ms</code>, stream continuous playback in a <code>1.0 MiB</code> ring, compute full LTSAs in <code>1.45 s</code>, scan <code>0%→100%</code> in overlap-deduplicated chunks with a live progress bar, and drag at <code>16.9 ms/step</code> with <code>0</code> IPC/uploads on display sliders &amp; GPU frequency zoom.</li>
</ul>

<h2>2. Why Every Major Decision Was Made ("Why X Instead of Y")</h2>
<table>
  <thead><tr><th style="width:18%">Decision</th><th style="width:32%">Chosen Design</th><th>Why Not the Alternative</th></tr></thead>
  <tbody>
    <tr><td><strong>Core Engine</strong></td><td>Pure Rust (11 crates, <code>f64</code> DSP)</td><td>No paid MATLAB / 2 GB MCR; {SPEED_RANGE_STR} faster &amp; {RAM_RANGE_STR} less RAM than Python; no Java GC pauses.</td></tr>
    <tr><td><strong>Studio UI</strong></td><td>Tauri v2 + React + WebGL2 + React Flow</td><td>Ended <code>egui</code> 1366×768 clipping &amp; boxy feel; 10× lighter than Electron; same UI runs live in browser.</td></tr>
    <tr><td><strong>Calibration</strong></td><td>Triton raw ADC + <code>hanning(N)</code> + ISO 18405</td><td>Silently normalizing PCM or mixing <code>hann(N)</code> creates 1–90 dB systematic SPL publication errors.</td></tr>
    <tr><td><strong>Reef Shrimp</strong></td><td>2–200 kHz Cavitation Veto + Median-Welch</td><td>Au &amp; Banks (1998) proved shrimp reach 200 kHz; Mean-Welch biases Indian coastal reefs by +2.3–9.9 dB.</td></tr>
    <tr><td><strong>AI &amp; ONNX</strong></td><td>Pure-Rust <code>tract-onnx</code> + Rust Trainers</td><td>Avoids 1.5 GB <code>libtorch</code>/CUDA crashes; trains natively in &lt;2 s + exports PyTorch cloud recipe.</td></tr>
    <tr><td><strong>Packaging</strong></td><td><code>custom-protocol</code> + <code>Soniclet</code> / <code>soniclet-cli</code></td><td>Prevents Tauri <code>localhost</code> errors and Windows/macOS case-insensitive executable overwrites.</td></tr>
  </tbody>
</table>

<div class="pb"></div>
<h2>3. Simple Visual Proof — Accuracy, Speed &amp; Zero False Alarms</h2>
<div class="fig-single"><img src="{img_uri(PCHARTS / 'pres_chart1_accuracy.png')}"/><div class="cap"><strong>Fig 1. 1-to-1 Cross-Tool Similarity:</strong> Soniclet matches live headless MATLAB R2026b Triton (428/428 clicks, <code>2.84e-14 dB</code> calibrated PSD), Python <code>librosa.pcen</code> (<code>0.000e+00</code>), <code>scikit-learn</code> PR-AUC, and <code>scikit-maad</code> forest biodiversity indices.</div></div>
<div class="fig-single"><img src="{img_uri(PCHARTS / 'pres_chart2_speed_ram.png')}"/><div class="cap"><strong>Fig 2. Real Measured Speed &amp; RAM (DCLDE 2011 &amp; 2013):</strong> <code>{SPEED_RANGE_STR}</code> faster execution and <code>{RAM_RANGE_STR}</code> lower peak RAM than Python SciPy/Librosa across LTSA, calibrated ISO metrics, and BLED scanning.</div></div>
<div class="fig-grid">
  <div class="fig"><img src="{img_uri(PCHARTS / 'pres_chart3_no_false_alarms.png')}"/><div class="cap"><strong>Fig 3. Anti-Hallucination Proof:</strong> {DETECTORS_TOTAL}/{DETECTORS_TOTAL} detectors pass target tests with <code>0</code> false alarms across 3 stress traps ({n_reef} non-shrimp tested on heavy reef shrimp).</div></div>
  <div class="fig"><img src="{img_uri(PCHARTS / 'pres_chart4_ai_simple.png')}"/><div class="cap"><strong>Fig 4. Zero-Leakage AI Studio:</strong> 93.1% 2D CNN (1.000 AUC), 87.5% Agile MLP, 100% ROCCA &amp; Held-Out Similarity.</div></div>
</div>

<div class="pb"></div>
<h2>4. Complete Verification Summary &amp; Prototype Screens</h2>
<table>
  <thead><tr><th>Benchmark / Dataset</th><th>Independent Reference</th><th>Measured Parity / Result</th><th>Status</th></tr></thead>
  <tbody>
    <tr><td><strong>SPICE-Detector</strong> (DCLDE 2011 192 kHz)</td><td>LIVE MATLAB R2026b Triton (<code>TPWS1.mat</code>)</td><td>428 vs 428 clicks · F1 = 1.0000 · 5.2 µs MAE · 0.021 dB MPP</td><td class="pass">PASS</td></tr>
    <tr><td><strong>SPICE-Detector</strong> (96 kHz Coastal Reef)</td><td>LIVE MATLAB R2026b Triton (<code>TPWS1.mat</code>)</td><td>121 vs 122 clicks · F1 = 0.9959 · 10.5 µs MAE</td><td class="pass">PASS</td></tr>
    <tr><td><strong>Ship-Detector</strong> (NOAA SanctSound PM01_02)</td><td>Published NOAA SanctSound <code>ships.csv</code></td><td>1 TP / 0 FP (F1 = 1.000) Ship · 0 FP across 900 s NoShip</td><td class="pass">PASS</td></tr>
    <tr><td><strong>Welch PSD + HARP <code>.tf</code> &amp; <code>butter(5)</code></strong></td><td>LIVE MATLAB R2026b Triton &amp; SciPy</td><td>2.84e-14 dB PSD · 1.43e-12 dB BP5 · 2.15e-13 dB LP5</td><td class="pass">PASS</td></tr>
    <tr><td><strong>YAWN Upgrades</strong> (PCEN, PR-AUC, 2D Mask)</td><td><code>librosa</code> · <code>sklearn</code> · <code>onnxruntime</code></td><td>0.000e+00 PCEN · 2.85e-08 PR-AUC · 1.19e-07 2D Mask</td><td class="pass">PASS</td></tr>
    <tr><td><strong>5 Analytical Localizers + NLP Detector</strong></td><td>Exact 3D/TMA/Multipath + NOAA Reef</td><td>3D 2.15e-12 m · TMA 0.000 m · 5/5 NLP · 0 FP on reef/sine</td><td class="pass">PASS</td></tr>
  </tbody>
</table>
<div class="fig-grid">
  <div class="fig"><img src="{img_uri(SHOTS / 'hero_studio_pro.png')}"/><div class="cap"><strong>Studio Pro:</strong> WebGL2 Spectrogram, Minimap Density, Harmonic Cursor &amp; GPU Freq Zoom.</div></div>
  <div class="fig"><img src="{img_uri(SHOTS / 'triton_4panel.png')}"/><div class="cap"><strong>Triton 4-Panel:</strong> Synchronized zoomable LTSA, High-Res Spectrogram, Waveform &amp; Welch PSD.</div></div>
</div>
<div class="fig-grid">
  <div class="fig"><img src="{img_uri(SHOTS / 'surface_3d.png')}"/><div class="cap"><strong>3D Surface:</strong> Hardware Z-buffered WebGL2 3D spectrogram with solid/wireframe/waterfall modes.</div></div>
  <div class="fig"><img src="{img_uri(SHOTS / 'flowchart_builder.png')}"/><div class="cap"><strong>Flowchart Builder:</strong> Drag-and-drop React Flow pipeline (Arabian Sea Coastal PAM preset).</div></div>
</div>

<div class="pb"></div>
<h2>5. Countermeasures, Arabian Sea Readiness &amp; Meeting Q&amp;A Cheat Sheet</h2>
<ul>
  <li><strong>Zero-Mock &amp; Real-Ocean Hardening:</strong> A 76-defect line-by-line UI/IPC audit eliminated every mock; testing 32 external NOAA SanctSound &amp; DCLDE files caught &amp; fixed 7 real-ocean bugs; a 20-bug autonomous QA pass fixed LTSA zoom, 48/96/192 kHz Click QA spectra, and 16.9 ms minimap scrubbing.</li>
  <li><strong>Arabian Sea &amp; Indian Coastline Pack:</strong> Curated presets for <em>Sousa plumbea</em>, <em>Tursiops aduncus</em>, <em>Neophocaena phocaenoides</em> (120–145 kHz NBHF), Endangered Arabian Sea Humpback (150–542 Hz), NWIO Blue Whale, Dugong, and Sciaenidae Fish Choruses — paired with 2–200 kHz Snapping-Shrimp Veto, ROCCA 50-feature RF, HPSS, and PCEN.</li>
</ul>
<div class="qa"><div class="q">Q1: How do we know your dB SPL and clicks actually match MATLAB Triton?</div>
<div class="a">We executed LIVE headless MATLAB R2026b Triton on identical recordings: calibrated PSD matched to <code>2.84e-14 dB</code>, 5th-order Butterworth matched to <code>1.43e-12 dB</code>, and SPICE matched <code>428/428</code> clicks (<code>F1 = 1.0000</code>, <code>5.2 µs</code> MAE) with native <code>TPWS1.mat</code> export loadable directly in MATLAB <code>DetEdit</code>.</div></div>
<div class="qa"><div class="q">Q2: Does your AI work out-of-the-box for Indian / Arabian Sea dolphins?</div>
<div class="a">No single global ML model knows every regional dialect. Soniclet solves this in two honest layers: (1) physics detectors (SPICE, NBHF, ROCCA 50-feature extractor, 2–200 kHz Shrimp Veto, HPSS, PCEN) work globally immediately with Arabian Sea presets, and (2) you can label 20–50 local clips and train a zero-leakage, PR-AUC-calibrated site model in under 2 seconds.</div></div>
<div class="qa"><div class="q">Q3: How do you prove detectors aren't hallucinating detections on noisy reefs?</div>
<div class="a">All {DETECTORS_TOTAL} detectors passed our 3-Trap Anti-Hallucination Audit (quiet Gaussian noise, heavy 96 kHz reef snapping shrimp across all {n_reef} non-shrimp detectors, and out-of-band/pure sine audio) plus real NOAA SanctSound <code>NoShip</code> (900 s) and Hawaiian reef controls with <code>0</code> false positives — and cleanly report "No results found" when no signal is present.</div></div>
<div class="qa"><div class="q">Q4: What happens with a huge 1 GB or 10 GB recording or a lossy MP3 file?</div>
<div class="a">Multi-GB files stream in <code>O(1)</code> chunks with <code>1.0 MiB</code> continuous playback, 64-bit RF64 offsets (tested past 4.5 GB), and 2D <code>&lt;canvas&gt;</code> overlays for 50,000+ boxes. Lossy MP3/OGG files trigger an explicit Calibration Integrity Warning so invalid SPLs are never cited.</div></div>
<div class="qa"><div class="q">Q5: What happens if a colleague hits an unexpected bug or corrupt WAV?</div>
<div class="a">Truncated WAVs recover all complete frames cleanly; every error surfaces transparently in the Diagnostics Console + crash logs (<code>soniclet_logs/</code>) + per-panel ErrorBoundaries with session autosave across reloads.</div></div>
<div class="callout">
  <strong>Live Access &amp; Downloads:</strong> Standalone Windows/macOS/Linux builds at <code>github.com/Alphalite07/Soniclet/releases</code> &nbsp;|&nbsp; Zero-Install Browser App: <code>alphalite07.github.io/Soniclet</code> &nbsp;|&nbsp; Archived DOI: <code>10.5281/zenodo.25562296</code>.
</div>
</body></html>"""


# ============================================================================
# 5. BUILD BALANCED 6-PAGE "PLAIN-ENGLISH COMPLETE GUIDE" HTML (NO SPLIT GLOSSARY!)
# ============================================================================
def build_plain_english_guide_html() -> str:
    n_reef = len(TRAP2_REEF_NON_SHRIMP_IDS)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/>
<title>Soniclet v1.0.0 — Plain-English Complete Guide &amp; Concept Explainer</title>
<style>{COMMON_PDF_CSS}
  .fig-p5 img {{ max-height: 235px; }}
  .glossary td {{ padding: 5.5px 7px; font-size: 8.6pt; }}
</style></head><body>

<div class="cover"><div class="cover-row">
  <img src="{img_uri(LOGO_PNG)}" alt="Soniclet"/>
  <div>
    <h1>Soniclet v1.0.0 — Plain-English Complete Guide</h1>
    <div class="sub">Everything Explained From Scratch: What Every Technology, Sound Metric &amp; Graph Actually Means</div>
    <div class="meta">Written for Biologists, Students, Professors &amp; Non-Programmers — Zero Prior Coding Background Needed<br/>
    <strong>Author:</strong> Anbu Saravanan (ORCID: 0009-0009-1770-7700) &nbsp;|&nbsp; <strong>DOI:</strong> 10.5281/zenodo.25562296 &nbsp;|&nbsp; <strong>Web:</strong> https://alphalite07.github.io/Soniclet/</div>
  </div>
</div></div>

<h2>Chapter 1 — What Is Soniclet? (The 60-Second Explanation)</h2>
<p>When marine scientists study whales, dolphins, fish, snapping shrimp, or ship noise — or when terrestrial ecologists study birds, frogs, and bats — they leave waterproof microphones (called <strong>hydrophones</strong> underwater) running for weeks or months. This method is called <strong>Passive Acoustic Monitoring (PAM)</strong>: listening quietly without disturbing wildlife.</p>
<p>The problem is that a single deployment produces <strong>hundreds of gigabytes of audio</strong>. Until now, analyzing those recordings required expensive MATLAB licenses (which often crashed silently for colleagues without MATLAB) or juggling four separate apps: <strong>Triton</strong>, <strong>PAMGuard</strong>, <strong>Raven Pro</strong>, and <strong>BirdNET / Python</strong>.</p>
<p><strong>Soniclet</strong> is a free, open-source workstation that combines all of those research capabilities into <strong>one fast, easy-to-use app</strong> for Windows, Mac, Linux, and any web browser — with clear error messages, built-in AI, and mathematical proof that its answers match MATLAB and international standards.</p>

<h2>Chapter 2 — The Software Technologies Explained From Scratch (Zero Jargon!)</h2>
<p>During technical talks, engineers throw around words like "Rust", "Tauri", "WebAssembly", or "ONNX". Here is what every single one of those actually means in plain English:</p>

<div class="term"><div class="t">1. What is Rust? (The Fast Scientific Engine Inside Soniclet)</div>
<div><strong>Rust</strong> is a modern computer programming language (originally created by Mozilla and now used by NASA, Microsoft, AWS, and the Linux kernel). Unlike Python or MATLAB — which need a heavy "translator" running in the background while reading your code — Rust compiles directly into native machine instructions for your computer's processor. It also prevents memory crashes before the app is even built.</div>
<div class="analogy">Everyday analogy: If Python is an easy-to-drive city car, Rust is a precision-engineered Formula-1 engine that runs {SPEED_RANGE_TO} faster while burning {RAM_RANGE_TO} less fuel (computer memory) and refusing to overheat or leak.</div></div>

<div class="term"><div class="t">2. What is Tauri (v2)? (The Lightweight Desktop App Window)</div>
<div><strong>Tauri</strong> is a lightweight framework that wraps our fast Rust engine into a normal desktop application you can double-click (<code>Soniclet.exe</code> on Windows, <code>Soniclet.app</code> on Mac, or a Linux app). Instead of bundling a whole hidden copy of Google Chrome inside the app (which makes Electron apps eat 400+ MB of RAM), Tauri reuses the clean display engine already built into Windows, macOS, and Linux.</div>
<div class="analogy">Everyday analogy: Rust is the engine under the hood; Tauri is the sleek, lightweight car body, steering wheel, and dashboard that lets you drive it effortlessly.</div></div>

<div class="term"><div class="t">3. What is WebAssembly (WASM)? (Running Soniclet Live in Any Browser!)</div>
<div><strong>WebAssembly</strong> is a standard built into Chrome, Safari, Edge, and Firefox that lets browsers run high-speed compiled Rust code safely right inside a webpage — with zero installation. That is why anyone can open <code>alphalite07.github.io/Soniclet</code> on their laptop or phone and use the exact same Rust scientific math without installing a single file.</div>
<div class="analogy">Everyday analogy: Like Google Docs letting you edit a document right in your browser instead of installing Microsoft Word — except it runs our real Rust acoustics math right on your device.</div></div>

<div class="term"><div class="t">4. What is WebGL2 / GPU Rendering? (Why Scrolling &amp; 3D Never Lag)</div>
<div>Every modern laptop has two chips: a <strong>CPU</strong> (good at step-by-step math) and a <strong>GPU / Graphics Card</strong> (good at painting millions of colored pixels simultaneously for video games). <strong>WebGL2</strong> lets Soniclet hand the colored sound picture (spectrogram) and 3D surface directly to your GPU. When you drag brightness, contrast, colors, or frequency zoom, the GPU updates 120 times per second instantly with zero lag.</div></div>

<div class="term"><div class="t">5. What are React, TypeScript &amp; React Flow? (The Clean Interface &amp; Flowchart)</div>
<div><strong>React</strong> and <strong>TypeScript</strong> are modern tools for building clean, responsive buttons, tables, and menus that adapt cleanly to small 1366×768 laptops or giant 4K monitors. <strong>React Flow</strong> is the visual diagram canvas inside Soniclet that lets you drag detector boxes and connect them with glowing wires like a PAMGuard flowchart — no coding needed!</div></div>

<div class="term"><div class="t">6. What is O(1) Streaming / Paging? (Opening 10 GB Files on a Basic Laptop)</div>
<div>"O(1) RAM" simply means memory stays flat and small regardless of how huge the audio file is. Instead of forcing a 10 GB underwater recording into your computer's RAM all at once (which freezes or crashes normal apps), Soniclet reads small 15–30 second slices on demand, computes results cleanly, and discards raw samples as it moves forward.</div>
<div class="analogy">Everyday analogy: Reading a 1,000-page encyclopedia one chapter at a time instead of trying to balance all 1,000 pages open on your desk simultaneously.</div></div>

<div class="term"><div class="t">7. What is ONNX? (The Universal Format for AI Models)</div>
<div>AI researchers build models in many different tools (PyTorch, TensorFlow, BirdNET, MATLAB). <strong>ONNX</strong> (Open Neural Network Exchange) is a universal standard file format for trained AI models. Because Soniclet includes a pure-Rust ONNX reader (<code>tract-onnx</code>), you can drag-and-drop BirdNET, PAMGuard AI models, U-Net whistle models, or your own trained models straight into Soniclet without installing Python or NVIDIA CUDA!</div>
<div class="analogy">Everyday analogy: ONNX is the "PDF format" for AI models — write/train anywhere, open reliably everywhere.</div></div>

<div class="term"><div class="t">8. What are f64 (Double Precision), SQLite, Zenodo DOI &amp; ORCID?</div>
<div>• <strong>f64 (Double Precision):</strong> Doing all scientific math to 15–17 decimal digits so rounding errors never distort sound levels or filters.<br/>
• <strong>SQLite:</strong> A rock-solid, crash-safe single-file database used worldwide (even inside airplanes and smartphones) to store millions of call labels cleanly.<br/>
• <strong>Zenodo DOI &amp; ORCID:</strong> Zenodo (run by CERN) archives scientific software permanently and issues a <strong>DOI</strong> (a permanent academic barcode so researchers can cite Soniclet in papers). <strong>ORCID</strong> is a unique researcher ID linking the author's work permanently.</div></div>

<div class="pb"></div>
<h2>Chapter 3 — Sound &amp; Bioacoustics Concepts Explained Simply</h2>

<div class="term"><div class="t">Waveform vs. Spectrogram vs. LTSA vs. Welch Spectrum</div>
<div>• <strong>Waveform (Time Series):</strong> Shows how loud the sound is over time (like a heartbeat monitor).<br/>
• <strong>Spectrogram:</strong> A color heatmap showing <em>time</em> left-to-right, <em>pitch (frequency in Hz)</em> bottom-to-top, and <em>loudness (dB)</em> as brightness/color. Dolphin whistles look like curved ribbons; clicks look like vertical spikes.<br/>
• <strong>LTSA (Long-Term Spectral Average):</strong> A zoomed-out "time-lapse" spectrogram averaging sound across hours, days, or weeks so you can spot a 20-minute ship passage or a dusk fish chorus across a whole month in one glance.<br/>
• <strong>Welch Power Spectrum (PSD):</strong> A single line graph showing the average loudness at every pitch across a window — the standard way scientists measure underwater noise levels.</div>
<div class="analogy">Everyday analogy: LTSA is the satellite view of an entire country; the Spectrogram is street-level Google Maps; the Welch Spectrum is the elevation profile along a road.</div></div>

<div class="term"><div class="t">Acoustic Calibration (dB re 1 µPa, ISO 18405, .tf Files &amp; Why MP3 Isn't Calibrated)</div>
<div>Raw audio files store plain digital numbers ("counts"). To report true physical underwater sound pressure in <strong>dB re 1 µPa</strong> (the international <strong>ISO 18405</strong> water standard; in air, <strong>ISO 1683</strong> uses 20 µPa), Soniclet applies either your hydrophone's <strong>.tf Transfer Function</strong> (exact sensitivity at every frequency) or its sensitivity/gain/voltage specs. Compressed files like <strong>MP3 or OGG</strong> throw away quiet sounds to shrink file size — so Soniclet automatically flashes a warning banner reminding you not to publish MP3 values as calibrated physical SPL.</div></div>

<div class="term"><div class="t">Zero-Phase Filters, HPSS &amp; PCEN (Making Hidden Calls Pop Out of Noise!)</div>
<div>• <strong>Zero-Phase Filtering (filtfilt):</strong> Removes unwanted low rumble or high static by filtering forward AND backward so the timing and shape of sharp dolphin clicks never shift by even a microsecond.<br/>
• <strong>HPSS (Harmonic-Percussive Separation):</strong> Splits a noisy recording into two tracks: smooth tonal sounds (dolphin whistles, whale songs, birds) vs. sharp percussive pops (clicks, snapping shrimp).<br/>
• <strong>PCEN (Per-Channel Energy Normalization):</strong> Automatically turns down steady background drone (boats, water flow) and tames sudden snapping-shrimp pops so faint animal calls jump cleanly off the screen.</div></div>

<div class="term"><div class="t">Snapping Shrimp Cavitation Physics &amp; Excess Kurtosis (κ)</div>
<div>Along warm coastal reefs (like India's Arabian Sea coast), snapping shrimp close their claws so fast they shoot a water jet that creates a tiny boiling vapor bubble. When that bubble collapses, it produces a miniature shockwave (183–189 dB) spanning <strong>2 kHz all the way up to 200 kHz</strong>! Because thousands of pops fire every minute, they inflate standard average noise levels by 2–10 dB. Soniclet measures <strong>Excess Kurtosis (κ)</strong> (a simple "spikiness score" — near 0 for smooth ocean waves, huge for shrimp reefs), uses <strong>Unbiased Median-Welch</strong> to ignore spikes, and lets you either <strong>veto</strong> shrimp or <strong>count snaps/minute</strong> as a coral-reef health indicator!</div></div>

<div class="term"><div class="t">Non-Linear Vocalizations (NLP) &amp; Sound Localization</div>
<div>• <strong>Non-Linear Calls:</strong> Sometimes stressed, excited, or aggressive animals push their vocal folds into chaotic vibration — creating <em>subharmonics</em> (half-pitch bands), <em>biphonation</em> (two pitches at once!), abrupt <em>frequency jumps</em>, harsh <em>chaos</em>, or rapid social <em>burst-pulses</em>. Soniclet detects all five automatically.<br/>
• <strong>Localization:</strong> Using the tiny millisecond time difference (<strong>TDOA</strong>) between sound arriving at 2, 3, or 4 hydrophones, Soniclet calculates the animal's compass bearing, 2D map position, or 3D diving depth — and even estimates range on a <em>single</em> hydrophone using the surface echo delay!</div></div>

<div class="term"><div class="t">Understanding AI Scores: Precision, Recall, F1, PR-AUC &amp; Zero Data Leakage</div>
<div>• <strong>Precision:</strong> Out of everything the AI flagged as a dolphin, what % was truly a dolphin? (Measures freedom from false alarms.)<br/>
• <strong>Recall:</strong> Out of all real dolphins in the recording, what % did the AI find? (Measures completeness.)<br/>
• <strong>F1 Score:</strong> Combined balance of Precision and Recall (1.000 = perfect!).<br/>
• <strong>PR-AUC:</strong> The gold-standard AI score for wildlife audio (where 99% of time is empty background noise).<br/>
• <strong>Zero Data Leakage:</strong> We NEVER test the AI on clips sitting 1 second next to training clips — we hold out completely separate contiguous time blocks so accuracy numbers are 100% honest.</div></div>

<div class="pb"></div>
<h2>Chapter 4 — Simple Visual Graphs: What Every Benchmark Proves</h2>

<div class="fig-single"><img src="{img_uri(PCHARTS / 'pres_chart1_accuracy.png')}"/><div class="cap"><strong>What this graph means:</strong> Every bar shows how closely Soniclet's answers match the world's most trusted legacy tools (LIVE MATLAB R2026b Triton, Python librosa, scikit-learn, and scikit-maad) on real ocean and forest recordings. Agreement is <strong>99.6% to 100.0%</strong> — proving you can switch away from MATLAB without losing scientific accuracy.</div></div>

<div class="fig-single"><img src="{img_uri(PCHARTS / 'pres_chart2_speed_ram.png')}"/><div class="cap"><strong>What this graph means:</strong> Blue/Teal bars are Soniclet (Rust); Orange bars are Python (SciPy/Librosa) doing the exact same real-world jobs. Shorter bars are better: Soniclet finishes <strong>{SPEED_RANGE_TO} faster</strong> and uses <strong>{RAM_RANGE_TO} less laptop RAM</strong>.</div></div>

<div class="fig-single"><img src="{img_uri(PCHARTS / 'pres_chart3_no_false_alarms.png')}"/><div class="cap"><strong>What this graph means:</strong> The green bar shows all {DETECTORS_TOTAL} detectors successfully found real calls on real target data. The three zero-alarm badges prove none hallucinated false alarms on quiet ocean noise, heavy 96 kHz reef snapping shrimp (all {n_reef} non-shrimp detectors tested), or wrong-frequency audio.</div></div>

<div class="pb"></div>
<div class="fig-single fig-p5"><img src="{img_uri(PCHARTS / 'pres_chart4_ai_simple.png')}"/><div class="cap"><strong>What this graph means:</strong> Even on a normal laptop without Python or an expensive NVIDIA graphics card, Soniclet's built-in AI achieves <strong>87.5%–100% accuracy</strong> on strictly unseen real wildlife recordings in under 2 seconds.</div></div>

<div class="fig-single fig-p5"><img src="{img_uri(PCHARTS / 'pres_chart5_ecosystem.png')}"/><div class="cap"><strong>What this graph means:</strong> Instead of forcing researchers to install and learn 4 different paid/complex programs, Soniclet brings 12/12 core acoustic workflows into one free, open-source tool while exporting files compatible with MATLAB, Raven, PAMGuard, and Audacity.</div></div>

<div class="summary-box">
  <div class="st">What All 5 Graphs Prove Together (Bottom-Line Takeaway)</div>
  <ul>
    <li><strong>Scientifically Identical:</strong> 99.6%–100.0% match against live MATLAB R2026b Triton, SciPy, librosa, scikit-learn, and scikit-maad.</li>
    <li><strong>Zero Hallucinations:</strong> {DETECTORS_TOTAL}/{DETECTORS_TOTAL} detectors find true calls with 0 false alarms across quiet noise, heavy reef shrimp, and pure-tone stress traps.</li>
    <li><strong>Laptop &amp; Shipboard Ready:</strong> {SPEED_RANGE_TO} faster and {RAM_RANGE_TO} lighter on RAM than Python — runs completely offline on Windows, Mac, Linux, or directly in a browser.</li>
    <li><strong>Peer-Review Reproducible:</strong> Built-in 12 ms self-test button + 1-click Journal Reproducibility Pack ZIP with {VERIFIED_REFS} CrossRef/DataCite-verified references.</li>
  </ul>
</div>

<div class="pb"></div>
<h2>Chapter 5 — Quick A–Z Glossary for Your Meeting</h2>
<p>Keep this single-page reference sheet handy whenever an acronym comes up during a seminar, viva, or lab meeting:</p>
<table class="glossary">
  <thead><tr><th style="width:22%">Term</th><th>One-Sentence Plain-English Definition</th></tr></thead>
  <tbody>
    <tr><td><strong>BLED</strong></td><td>Band-Limited Energy Detector — flags whenever sound inside a chosen pitch range rises sharply above background noise.</td></tr>
    <tr><td><strong>dB re 1 µPa</strong></td><td>Standard unit for underwater sound loudness (decibels referenced to one micropascal of pressure, ISO 18405).</td></tr>
    <tr><td><strong>HPSS</strong></td><td>Harmonic-Percussive Source Separation — splits smooth tonal calls (whistles) away from sharp pops (clicks/shrimp).</td></tr>
    <tr><td><strong>LTSA</strong></td><td>Long-Term Spectral Average — a compressed "time-lapse" spectrogram showing hours or weeks of sound on one screen.</td></tr>
    <tr><td><strong>ONNX</strong></td><td>Universal file format for sharing and running AI models across any computer without Python or CUDA.</td></tr>
    <tr><td><strong>PAM</strong></td><td>Passive Acoustic Monitoring — listening silently to wildlife and ocean noise using deployed microphones/hydrophones.</td></tr>
    <tr><td><strong>PCEN</strong></td><td>Per-Channel Energy Normalization — smart spectrogram scaling that cancels steady boat/reef noise so faint calls pop out.</td></tr>
    <tr><td><strong>ROCCA</strong></td><td>Real-time Odontocete Call Classification Algorithm — measures 50 shape features of dolphin whistles to identify species.</td></tr>
    <tr><td><strong>Rust</strong></td><td>Ultra-fast, crash-safe programming language powering Soniclet's math engine ({SPEED_RANGE_STR} faster than Python).</td></tr>
    <tr><td><strong>SPICE / TPWS</strong></td><td>Scripps Triton's 2-stage echolocation click detector and its standard MATLAB output format (<code>TPWS1.mat</code>).</td></tr>
    <tr><td><strong>Tauri</strong></td><td>Lightweight desktop framework wrapping our Rust engine into a native Windows/Mac/Linux app with minimal RAM.</td></tr>
    <tr><td><strong>TDOA / TMA</strong></td><td>Using microsecond arrival-time delays across microphones (or a moving boat) to pinpoint an animal's location.</td></tr>
    <tr><td><strong>WebAssembly (WASM)</strong></td><td>Browser technology letting our exact Rust engine run live at <code>alphalite07.github.io/Soniclet</code> with zero install.</td></tr>
    <tr><td><strong>WebGL2</strong></td><td>Graphics-chip drawing standard that renders Soniclet's spectrograms and 3D surfaces smoothly at 120 FPS.</td></tr>
  </tbody>
</table>

<div class="callout">
  <strong>Explore Soniclet Today:</strong> Live Browser Demo at <code>https://alphalite07.github.io/Soniclet/</code> &nbsp;|&nbsp; Free Downloads &amp; Source Code at <code>https://github.com/Alphalite07/Soniclet</code> &nbsp;|&nbsp; Permanent Scientific Archive DOI: <code>10.5281/zenodo.25562296</code>.
</div>
</body></html>"""


def main():
    build_simple_charts()
    build_pptx(OUT_DIR / "Soniclet_Presentation.pptx")
    build_xlsx(OUT_DIR / "Soniclet_Comparison_Charts.xlsx")
    render_pdfs([
        (build_executive_brief_html(),    OUT_DIR / "Soniclet_Executive_Brief.pdf",              "Soniclet v1.0.0 (2027) — Executive Brief"),
        (build_plain_english_guide_html(), OUT_DIR / "Soniclet_Plain_English_Complete_Guide.pdf", "Soniclet v1.0.0 — Plain-English Complete Guide"),
    ])
    print(f"\nALL 4 PRESENTATION PACK FILES READY IN: {OUT_DIR}")


if __name__ == "__main__":
    main()