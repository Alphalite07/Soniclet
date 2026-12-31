import React, { useEffect, useRef, useState } from 'react';
import { Check, ChevronLeft, ChevronRight, Loader2, Microscope, Play, Tag, X } from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import type { ColormapId, DetectionMicroscopeBundle } from '../types/soniclet';
import { sampleColormapRgb } from '../webgl/SpectrogramWebGL';

export interface MicroscopeTarget {
  tStart: number;
  tEnd: number;
  fLow: number;
  fHigh: number;
  label: string;
  detector?: string;
  snrDb?: number;
  selectionId?: string;
}

interface DetectionMicroscopeModalProps {
  target: MicroscopeTarget | null;
  items?: MicroscopeTarget[];
  activeIndex?: number;
  onSelectIndex?: (nextIdx: number) => void;
  channel: number;
  colormap: ColormapId;
  dbUnitLabel?: string;
  onClose: () => void;
  onPlayRange?: (startSec: number, endSec: number) => void;
  onVerifySelection?: (selectionId: string, status: 'accepted' | 'rejected') => void;
  onRelabelSelection?: (selectionId: string, newSpecies: string) => void;
}

export const DetectionMicroscopeModal: React.FC<DetectionMicroscopeModalProps> = ({
  target,
  items,
  activeIndex,
  onSelectIndex,
  channel,
  colormap,
  dbUnitLabel = 'dBFS',
  onClose,
  onPlayRange,
  onVerifySelection,
  onRelabelSelection,
}) => {
  const [bundle, setBundle] = useState<DetectionMicroscopeBundle | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [relabelText, setRelabelText] = useState('');

  const wfCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const psdCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const spwvdCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (!target) {
      setBundle(null);
      setError(null);
      return;
    }
    setRelabelText(target.label);
    let cancelled = false;
    setLoading(true);
    setError(null);
    void sonicBackend
      .inspectDetectionMicroscope(
        channel,
        target.tStart,
        target.tEnd,
        target.fLow,
        target.fHigh,
        target.label,
        target.detector ?? 'Selection',
        target.snrDb ?? 0,
      )
      .then((res) => {
        if (!cancelled) {
          setBundle(res);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
          setBundle(null);
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [target, channel]);

  const totalNav = items && items.length > 1 ? items.length : 0;
  const curIdx =
    totalNav > 0 && typeof activeIndex === 'number' && activeIndex >= 0
      ? Math.min(totalNav - 1, activeIndex)
      : -1;
  const canStep = totalNav > 1 && curIdx >= 0 && Boolean(onSelectIndex);

  useEffect(() => {
    if (!target) return;
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      const inField =
        el &&
        (el.tagName === 'INPUT' ||
          el.tagName === 'TEXTAREA' ||
          el.tagName === 'SELECT' ||
          el.isContentEditable);
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
        return;
      }
      if (inField) return;
      if (e.key === 'ArrowLeft' && canStep && onSelectIndex) {
        e.preventDefault();
        onSelectIndex((curIdx - 1 + totalNav) % totalNav);
        return;
      }
      if (e.key === 'ArrowRight' && canStep && onSelectIndex) {
        e.preventDefault();
        onSelectIndex((curIdx + 1) % totalNav);
        return;
      }
      if (e.key === ' ' && onPlayRange) {
        e.preventDefault();
        onPlayRange(Math.max(0, target.tStart - 0.05), target.tEnd + 0.05);
        return;
      }
      const lower = e.key.toLowerCase();
      if ((lower === 'y' || lower === 'a') && target.selectionId && onVerifySelection) {
        e.preventDefault();
        onVerifySelection(target.selectionId, 'accepted');
        if (canStep && onSelectIndex && curIdx + 1 < totalNav) {
          onSelectIndex(curIdx + 1);
        } else {
          onClose();
        }
        return;
      }
      if ((lower === 'n' || lower === 'r') && target.selectionId && onVerifySelection) {
        e.preventDefault();
        onVerifySelection(target.selectionId, 'rejected');
        if (canStep && onSelectIndex && curIdx + 1 < totalNav) {
          onSelectIndex(curIdx + 1);
        } else {
          onClose();
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [target, onClose, canStep, curIdx, totalNav, onSelectIndex, onPlayRange, onVerifySelection]);

  // Q1: Zoomed Waveform (Raw vs Zero-Phase Filtered) + Hilbert Envelope + D_95 Span + Onset/Peak/Precursor
  useEffect(() => {
    const c = wfCanvasRef.current;
    if (!c || !bundle || bundle.times_ms.length === 0) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(200, Math.floor(c.clientWidth * dpr));
    const h = Math.max(120, Math.floor(c.clientHeight * dpr));
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue('--bg-app').trim() || '#0b101b';
    const border = cs.getPropertyValue('--border').trim() || '#243044';
    const textMuted = cs.getPropertyValue('--text-muted').trim() || '#94a3b8';
    const colAccent = cs.getPropertyValue('--accent').trim() || '#38bdf8';
    const colOk = cs.getPropertyValue('--ok').trim() || '#22c55e';
    const colWarn = cs.getPropertyValue('--warn').trim() || '#f59e0b';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const padL = 36 * dpr;
    const padR = 12 * dpr;
    const padT = 16 * dpr;
    const padB = 22 * dpr;
    const pw = Math.max(10, w - padL - padR);
    const ph = Math.max(10, h - padT - padB);

    const tMin = bundle.times_ms[0];
    const tMax = bundle.times_ms[bundle.times_ms.length - 1];
    const tSpan = Math.max(1e-6, tMax - tMin);
    const xOf = (tMs: number) => padL + ((tMs - tMin) / tSpan) * pw;

    let peak = 1e-6;
    for (let i = 0; i < bundle.raw_waveform.length; i++) {
      const a = Math.abs(bundle.raw_waveform[i]);
      if (a > peak) peak = a;
    }
    for (let i = 0; i < bundle.filtered_waveform.length; i++) {
      const a = Math.abs(bundle.filtered_waveform[i]);
      if (a > peak) peak = a;
    }
    for (let i = 0; i < bundle.hilbert_envelope.length; i++) {
      const a = Math.abs(bundle.hilbert_envelope[i]);
      if (a > peak) peak = a;
    }
    const yMid = padT + ph * 0.5;
    const yOf = (val: number) => yMid - (val / (peak * 1.1)) * (ph * 0.46);

    // D_95 energy duration band
    const xD0 = xOf(bundle.d95_start_ms);
    const xD1 = xOf(bundle.d95_end_ms);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
    ctx.fillRect(Math.min(xD0, xD1), padT, Math.max(2 * dpr, Math.abs(xD1 - xD0)), ph);

    // Zero baseline
    ctx.strokeStyle = border;
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(padL, yMid);
    ctx.lineTo(w - padR, yMid);
    ctx.stroke();

    // Raw waveform (muted slate)
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.42)';
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    for (let i = 0; i < bundle.raw_waveform.length; i++) {
      const x = xOf(bundle.times_ms[i]);
      const y = yOf(bundle.raw_waveform[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Zero-phase filtered waveform (accent)
    ctx.strokeStyle = colAccent;
    ctx.lineWidth = 1.4 * dpr;
    ctx.beginPath();
    for (let i = 0; i < bundle.filtered_waveform.length; i++) {
      const x = xOf(bundle.times_ms[i]);
      const y = yOf(bundle.filtered_waveform[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Hilbert analytic envelope (green upper & dashed lower)
    ctx.strokeStyle = colOk;
    ctx.lineWidth = 1.4 * dpr;
    ctx.beginPath();
    for (let i = 0; i < bundle.hilbert_envelope.length; i++) {
      const x = xOf(bundle.times_ms[i]);
      const y = yOf(bundle.hilbert_envelope[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Vertical markers: Onset, Peak, Precursor (pill-backed, auto-flipped near right edge so zero collisions!)
    const drawMarker = (ms: number, color: string, label: string, topOff: number) => {
      const mx = xOf(ms);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.2 * dpr;
      ctx.setLineDash([3 * dpr, 2 * dpr]);
      ctx.beginPath();
      ctx.moveTo(mx, padT);
      ctx.lineTo(mx, padT + ph);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = `${Math.round(8.5 * dpr)}px "JetBrains Mono", monospace`;
      const tw = ctx.measureText(label).width + 6 * dpr;
      const th = 12 * dpr;
      const placeLeft = mx + tw + 4 * dpr > w - padR;
      const bx = placeLeft ? Math.max(padL + 2 * dpr, mx - tw - 3 * dpr) : Math.min(w - padR - tw, mx + 3 * dpr);
      const by = padT + (topOff - 9) * dpr;
      ctx.fillStyle = bg;
      ctx.globalAlpha = 0.88;
      ctx.fillRect(bx, by, tw, th);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = color;
      ctx.lineWidth = 0.8 * dpr;
      ctx.strokeRect(bx, by, tw, th);
      ctx.fillStyle = color;
      ctx.fillText(label, bx + 3 * dpr, by + 9 * dpr);
      ctx.restore();
    };
    drawMarker(bundle.onset_ms, colOk, `Onset ${bundle.onset_ms.toFixed(2)}ms`, 11);
    drawMarker(bundle.peak_ms, colWarn, `Peak ${bundle.peak_ms.toFixed(2)}ms`, 25);
    if (bundle.precursor_ms != null && Number.isFinite(bundle.precursor_ms)) {
      drawMarker(bundle.precursor_ms, '#f472b6', `Precursor ${bundle.precursor_ms.toFixed(2)}ms`, 39);
    }

    // X-axis ticks (clamped inside right edge so final character never clips)
    ctx.fillStyle = textMuted;
    ctx.font = `${Math.round(9 * dpr)}px "JetBrains Mono", monospace`;
    for (let i = 0; i <= 4; i++) {
      const f = i / 4;
      const tVal = tMin + f * tSpan;
      const lbl = `${tVal.toFixed(2)}ms`;
      const tw = ctx.measureText(lbl).width;
      const x = padL + f * pw;
      const tx = Math.max(padL, Math.min(w - padR - tw, x - tw * 0.5));
      ctx.fillText(lbl, tx, h - 6 * dpr);
    }
    ctx.fillText('Amp', 4 * dpr, padT + 10 * dpr);
  }, [bundle, loading]);

  // Q2: Calibrated PSD Spectrum with -3 dB and -10 dB Bandwidth Guides + Peak/Centroid Callouts
  useEffect(() => {
    const c = psdCanvasRef.current;
    if (!c || !bundle || bundle.psd_freqs_khz.length === 0) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(200, Math.floor(c.clientWidth * dpr));
    const h = Math.max(120, Math.floor(c.clientHeight * dpr));
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue('--bg-app').trim() || '#0b101b';
    const border = cs.getPropertyValue('--border').trim() || '#243044';
    const textMuted = cs.getPropertyValue('--text-muted').trim() || '#94a3b8';
    const colAccent = cs.getPropertyValue('--accent').trim() || '#38bdf8';
    const colOk = cs.getPropertyValue('--ok').trim() || '#22c55e';
    const colWarn = cs.getPropertyValue('--warn').trim() || '#f59e0b';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const padL = 38 * dpr;
    const padR = 12 * dpr;
    const padT = 16 * dpr;
    const padB = 22 * dpr;
    const pw = Math.max(10, w - padL - padR);
    const ph = Math.max(10, h - padT - padB);

    const fMin = bundle.psd_freqs_khz[0];
    const fMax = bundle.psd_freqs_khz[bundle.psd_freqs_khz.length - 1];
    const fSpan = Math.max(1e-6, fMax - fMin);

    let maxDb = -Infinity;
    let minDb = Infinity;
    for (let i = 0; i < bundle.psd_db.length; i++) {
      const v = bundle.psd_db[i];
      if (!Number.isFinite(v)) continue;
      if (v > maxDb) maxDb = v;
      if (v < minDb) minDb = v;
    }
    if (!Number.isFinite(maxDb)) {
      maxDb = 0;
      minDb = -80;
    }
    const yMax = maxDb + 4;
    const yMin = Math.max(minDb - 4, maxDb - 60);
    const ySpan = Math.max(10, yMax - yMin);

    const xOf = (fKhz: number) => padL + ((fKhz - fMin) / fSpan) * pw;
    const yOf = (db: number) => padT + (1 - (db - yMin) / ySpan) * ph;

    // -3 dB and -10 dB horizontal reference guides
    const drawGuide = (db: number, color: string, label: string) => {
      const y = yOf(db);
      if (y < padT || y > padT + ph) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1 * dpr;
      ctx.setLineDash([4 * dpr, 3 * dpr]);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = `${Math.round(8.5 * dpr)}px "JetBrains Mono", monospace`;
      ctx.fillText(label, w - padR - 44 * dpr, y - 3 * dpr);
      ctx.restore();
    };
    drawGuide(maxDb - 3, colOk, '-3 dB');
    drawGuide(maxDb - 10, colWarn, '-10 dB');

    // Axes frame
    ctx.strokeStyle = border;
    ctx.lineWidth = 1 * dpr;
    ctx.strokeRect(padL, padT, pw, ph);

    // Optional matched template overlay
    if (bundle.template_db && bundle.template_db.length === bundle.psd_freqs_khz.length) {
      ctx.save();
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.75)';
      ctx.setLineDash([3 * dpr, 2 * dpr]);
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      for (let i = 0; i < bundle.template_db.length; i++) {
        const x = xOf(bundle.psd_freqs_khz[i]);
        const y = Math.max(padT, Math.min(padT + ph, yOf(bundle.template_db[i])));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }

    // PSD curve
    ctx.strokeStyle = colAccent;
    ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath();
    for (let i = 0; i < bundle.psd_freqs_khz.length; i++) {
      const x = xOf(bundle.psd_freqs_khz[i]);
      const y = Math.max(padT, Math.min(padT + ph, yOf(bundle.psd_db[i])));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Peak & Centroid frequency markers (pill-backed & flipped left near right edge so -3/-10 dB guides never collide)
    const fpKhz = bundle.au_metrics.peak_freq_hz / 1000;
    const fcKhz = bundle.au_metrics.centroid_freq_hz / 1000;
    const drawFreqLine = (fKhz: number, col: string, lbl: string, yOff: number) => {
      const mx = xOf(fKhz);
      if (mx < padL || mx > w - padR) return;
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      ctx.moveTo(mx, padT);
      ctx.lineTo(mx, padT + ph);
      ctx.stroke();
      ctx.font = `${Math.round(8.5 * dpr)}px "JetBrains Mono", monospace`;
      const tw = ctx.measureText(lbl).width + 6 * dpr;
      const th = 12 * dpr;
      const rightSafe = w - padR - 50 * dpr;
      const placeLeft = mx + tw + 4 * dpr > rightSafe;
      const bx = placeLeft ? Math.max(padL + 2 * dpr, mx - tw - 3 * dpr) : mx + 3 * dpr;
      const by = padT + (yOff - 9) * dpr;
      ctx.fillStyle = bg;
      ctx.globalAlpha = 0.88;
      ctx.fillRect(bx, by, tw, th);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = col;
      ctx.lineWidth = 0.8 * dpr;
      ctx.strokeRect(bx, by, tw, th);
      ctx.fillStyle = col;
      ctx.fillText(lbl, bx + 3 * dpr, by + 9 * dpr);
      ctx.restore();
    };
    drawFreqLine(fpKhz, colOk, `fp ${fpKhz.toFixed(2)}k`, 11);
    drawFreqLine(fcKhz, colWarn, `fc ${fcKhz.toFixed(2)}k`, 26);

    // Axis ticks (right-clamped so final character never clips)
    ctx.fillStyle = textMuted;
    ctx.font = `${Math.round(9 * dpr)}px "JetBrains Mono", monospace`;
    for (let i = 0; i <= 4; i++) {
      const f = i / 4;
      const val = fMin + f * fSpan;
      const lbl = `${val.toFixed(1)}k`;
      const tw = ctx.measureText(lbl).width;
      const x = padL + f * pw;
      const tx = Math.max(padL, Math.min(w - padR - tw, x - tw * 0.5));
      ctx.fillText(lbl, tx, h - 6 * dpr);
    }
    const shortDb = dbUnitLabel.includes('Pa') ? 'µPa' : 'dB';
    ctx.fillText(`${yMax.toFixed(0)}`, 3 * dpr, padT + 9 * dpr);
    ctx.fillText(shortDb, 3 * dpr, padT + ph * 0.55);
    ctx.fillText(`${yMin.toFixed(0)}`, 3 * dpr, padT + ph);
  }, [bundle, loading, dbUnitLabel]);

  // Q3: Analytic-Signal SPWVD Wigner-Ville Distribution Heatmap (exact col*rows + row indexing + axes + peak crosshair)
  useEffect(() => {
    const c = spwvdCanvasRef.current;
    if (!c || !bundle || bundle.spwvd_cols === 0 || bundle.spwvd_rows === 0) return;
    const cols = bundle.spwvd_cols;
    const rows = bundle.spwvd_rows;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(200, Math.floor(c.clientWidth * dpr));
    const h = Math.max(120, Math.floor(c.clientHeight * dpr));
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue('--bg-app').trim() || '#0b101b';
    const border = cs.getPropertyValue('--border').trim() || '#243044';
    const textMuted = cs.getPropertyValue('--text-muted').trim() || '#94a3b8';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const padL = 36 * dpr;
    const padR = 10 * dpr;
    const padT = 8 * dpr;
    const padB = 20 * dpr;
    const pw = Math.max(10, w - padL - padR);
    const ph = Math.max(10, h - padT - padB);

    let maxDb = -Infinity;
    let peakCol = 0;
    let peakRow = 0;
    for (let col = 0; col < cols; col++) {
      const base = col * rows;
      for (let r = 0; r < rows; r++) {
        const v = bundle.spwvd_db[base + r];
        if (Number.isFinite(v) && v > maxDb) {
          maxDb = v;
          peakCol = col;
          peakRow = r;
        }
      }
    }
    if (!Number.isFinite(maxDb)) maxDb = 0;
    const minDb = maxDb - 45;
    const span = Math.max(1e-6, maxDb - minDb);

    // spwvd.rs stores power_db in column-major order: `col * rows + row`!
    const off = document.createElement('canvas');
    off.width = cols;
    off.height = rows;
    const offCtx = off.getContext('2d');
    if (offCtx) {
      const img = offCtx.createImageData(cols, rows);
      for (let r = 0; r < rows; r++) {
        const srcRow = rows - 1 - r; // frequency increases upward
        for (let col = 0; col < cols; col++) {
          const db = bundle.spwvd_db[col * rows + srcRow] ?? minDb;
          const norm = Math.max(0, Math.min(1, (db - minDb) / span));
          const [red, grn, blu] = sampleColormapRgb(norm, colormap);
          const idx = (r * cols + col) * 4;
          img.data[idx] = red;
          img.data[idx + 1] = grn;
          img.data[idx + 2] = blu;
          img.data[idx + 3] = 255;
        }
      }
      offCtx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, padL, padT, pw, ph);
    }

    // Plot border & subtle peak crosshair
    ctx.strokeStyle = border;
    ctx.lineWidth = 1 * dpr;
    ctx.strokeRect(padL, padT, pw, ph);

    const pkX = padL + ((peakCol + 0.5) / cols) * pw;
    const pkY = padT + (1 - (peakRow + 0.5) / rows) * ph;
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.72)';
    ctx.lineWidth = 1 * dpr;
    ctx.setLineDash([2.5 * dpr, 2.5 * dpr]);
    ctx.beginPath();
    ctx.moveTo(pkX, padT);
    ctx.lineTo(pkX, padT + ph);
    ctx.moveTo(padL, pkY);
    ctx.lineTo(padL + pw, pkY);
    ctx.stroke();
    ctx.restore();

    // Frequency (Y) & Time (X) ticks
    const fMin = bundle.spwvd_freqs_khz[0] ?? 0;
    const fMax = bundle.spwvd_freqs_khz[bundle.spwvd_freqs_khz.length - 1] ?? 0;
    const tMin = bundle.spwvd_times_ms[0] ?? 0;
    const tMax = bundle.spwvd_times_ms[bundle.spwvd_times_ms.length - 1] ?? 0;
    ctx.fillStyle = textMuted;
    ctx.font = `${Math.round(8.5 * dpr)}px "JetBrains Mono", monospace`;
    ctx.fillText(`${fMax.toFixed(0)}k`, 3 * dpr, padT + 8 * dpr);
    ctx.fillText(`${((fMin + fMax) * 0.5).toFixed(0)}k`, 3 * dpr, padT + ph * 0.53);
    ctx.fillText(`${fMin.toFixed(0)}k`, 3 * dpr, padT + ph);
    for (let i = 0; i <= 4; i++) {
      const f = i / 4;
      const tVal = tMin + f * (tMax - tMin);
      const lbl = `${tVal.toFixed(2)}ms`;
      const tw = ctx.measureText(lbl).width;
      const x = padL + f * pw;
      const tx = Math.max(padL, Math.min(w - padR - tw, x - tw * 0.5));
      ctx.fillText(lbl, tx, h - 5 * dpr);
    }
  }, [bundle, loading, colormap]);

  if (!target) return null;

  return (
    <div
      data-testid="detection-microscope-modal"
      className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-label="4-Quadrant Detection Microscope"
      onClick={onClose}
    >
      <div
        className="w-full max-w-5xl max-h-[94vh] rounded-md bg-[var(--bg-surface)] border border-[var(--border-strong)] shadow-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-4 py-2.5 border-b border-[var(--border)] bg-[var(--bg-elevated)] flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 min-w-0">
            <Microscope className="w-4 h-4 text-[var(--accent)] shrink-0" />
            <span className="text-[13px] font-semibold text-[var(--text-primary)] truncate">
              4-Quadrant Detection Microscope · {target.label}
            </span>
            <span className="text-[11px] font-mono-num text-[var(--text-muted)] shrink-0">
              {target.tStart.toFixed(4)}–{target.tEnd.toFixed(4)} s · {Math.round(target.fLow)}–
              {Math.round(target.fHigh)} Hz
            </span>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            {canStep && onSelectIndex && (
              <div
                data-testid="microscope-nav"
                className="flex items-center gap-1 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] px-1 py-0.5 text-[10.5px] font-mono-num"
              >
                <button
                  type="button"
                  data-testid="microscope-prev"
                  onClick={() => onSelectIndex((curIdx - 1 + totalNav) % totalNav)}
                  title="Previous Detection (←)"
                  className="px-1 py-0.5 rounded-xs hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] flex items-center gap-0.5"
                >
                  <ChevronLeft className="w-3 h-3" />
                  Prev
                </button>
                <span
                  data-testid="microscope-counter"
                  className="px-1.5 text-[var(--text-primary)] font-semibold"
                >
                  {curIdx + 1} / {totalNav}
                </span>
                <button
                  type="button"
                  data-testid="microscope-next"
                  onClick={() => onSelectIndex((curIdx + 1) % totalNav)}
                  title="Next Detection (→)"
                  className="px-1 py-0.5 rounded-xs hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] flex items-center gap-0.5"
                >
                  Next
                  <ChevronRight className="w-3 h-3" />
                </button>
              </div>
            )}
            {onPlayRange && (
              <button
                type="button"
                onClick={() => onPlayRange(Math.max(0, target.tStart - 0.05), target.tEnd + 0.05)}
                className="px-2.5 py-1 rounded-sm bg-[var(--accent-soft)] border border-[var(--accent)]/40 text-[var(--accent)] text-[11px] font-medium flex items-center gap-1 hover:opacity-90"
                title="Play Clip (Space)"
              >
                <Play className="w-3 h-3" />
                Play Clip
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close Microscope"
              className="p-1 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 min-h-0 overflow-y-auto p-3">
          {loading && (
            <div className="h-72 flex items-center justify-center gap-2 text-[12px] text-[var(--text-muted)]">
              <Loader2 className="w-4 h-4 animate-spin text-[var(--accent)]" />
              Computing Hilbert envelope, Au (1993) metrics &amp; Analytic SPWVD in Rust…
            </div>
          )}

          {error && !loading && (
            <div className="p-4 rounded-sm bg-[var(--err)]/10 border border-[var(--err)]/40 text-[12px] text-[var(--err)]">
              Microscope computation failed: {error}
            </div>
          )}

          {bundle && !loading && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {/* Q1: Waveform + Hilbert Envelope */}
              <div className="rounded-sm border border-[var(--border)] bg-[var(--bg-app)] flex flex-col overflow-hidden">
                <div className="px-2.5 py-1.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-[var(--text-primary)]">
                    Q1 · Waveform &amp; Hilbert Envelope
                  </span>
                  <span className="font-mono-num text-[10px] text-[var(--text-muted)]">
                    D₉₅ = {bundle.au_metrics.duration_95_us.toFixed(0)} µs · κ ={' '}
                    {bundle.au_metrics.excess_kurtosis.toFixed(2)}
                  </span>
                </div>
                <canvas ref={wfCanvasRef} className="w-full h-48 block" />
              </div>

              {/* Q2: Calibrated PSD Spectrum */}
              <div className="rounded-sm border border-[var(--border)] bg-[var(--bg-app)] flex flex-col overflow-hidden">
                <div className="px-2.5 py-1.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-[var(--text-primary)]">
                    Q2 · Spectral Power ({dbUnitLabel})
                  </span>
                  <span className="font-mono-num text-[10px] text-[var(--text-muted)]">
                    BW₋₃dB {(bundle.au_metrics.bw_3db_hz / 1000).toFixed(2)} kHz · Q ={' '}
                    {bundle.au_metrics.q_rms.toFixed(2)}
                  </span>
                </div>
                <canvas ref={psdCanvasRef} className="w-full h-48 block" />
              </div>

              {/* Q3: Analytic-Signal SPWVD Wigner-Ville Distribution */}
              <div className="rounded-sm border border-[var(--border)] bg-[var(--bg-app)] flex flex-col overflow-hidden">
                <div className="px-2.5 py-1.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-[var(--text-primary)]">
                    Q3 · Analytic SPWVD (Wigner-Ville)
                  </span>
                  <span className="font-mono-num text-[10px] text-[var(--text-muted)]">
                    {bundle.spwvd_cols}×{bundle.spwvd_rows} · 0–
                    {(bundle.spwvd_freqs_khz[bundle.spwvd_freqs_khz.length - 1] ?? 0).toFixed(1)} kHz
                  </span>
                </div>
                <div className="relative w-full h-48 bg-[var(--bg-app)]">
                  <canvas
                    ref={spwvdCanvasRef}
                    className="w-full h-full block"
                    style={{ imageRendering: 'auto' }}
                  />
                </div>
              </div>

              {/* Q4: Physics Scorecard & 1-Click Analyst Triage */}
              <div className="rounded-sm border border-[var(--border)] bg-[var(--bg-app)] flex flex-col overflow-hidden">
                <div className="px-2.5 py-1.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-[var(--text-primary)]">
                    Q4 · Physics Scorecard &amp; Triage
                  </span>
                  <span className="font-mono-num text-[10px] text-[var(--text-muted)]">
                    {(bundle.sample_rate / 1000).toFixed(1)} kHz · {bundle.scorecard.length} metrics
                  </span>
                </div>
                <div className="flex-1 overflow-y-auto h-48 px-2 py-1">
                  <table className="w-full text-[10px] leading-tight font-mono-num border-collapse">
                    <thead>
                      <tr className="text-[var(--text-muted)] border-b border-[var(--border)] text-left">
                        <th className="py-0.5 pr-2 font-medium">Metric</th>
                        <th className="py-0.5 pr-2 font-medium">Measured</th>
                        <th className="py-0.5 pr-2 font-medium">Ref / Bound</th>
                        <th className="py-0.5 text-right font-medium">State</th>
                      </tr>
                    </thead>
                    <tbody>
                      {bundle.scorecard.map((row, i) => {
                        const badgeCls =
                          row.status === 'pass'
                            ? 'text-[var(--ok)]'
                            : row.status === 'warn'
                              ? 'text-[var(--warn)]'
                              : row.status === 'fail'
                                ? 'text-[var(--err)]'
                                : 'text-[var(--text-muted)]';
                        return (
                          <tr key={i} className="border-b border-[var(--border)]/40">
                            <td className="py-0.5 pr-2 text-[var(--text-primary)]">{row.name}</td>
                            <td className="py-0.5 pr-2 text-[var(--accent)]">
                              {row.value} {row.unit}
                            </td>
                            <td className="py-0.5 pr-2 text-[var(--text-muted)]">{row.threshold}</td>
                            <td className={`py-0.5 text-right uppercase font-semibold ${badgeCls}`}>
                              {row.status}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Footer Triage Bar */}
        <div className="px-4 py-2 border-t border-[var(--border)] bg-[var(--bg-elevated)] flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            {target.selectionId && onVerifySelection && (
              <>
                <button
                  type="button"
                  onClick={() => {
                    onVerifySelection(target.selectionId!, 'accepted');
                    onClose();
                  }}
                  className="px-2.5 py-1 rounded-sm bg-[var(--ok)]/15 border border-[var(--ok)]/50 text-[var(--ok)] text-[11px] font-semibold flex items-center gap-1 hover:bg-[var(--ok)]/25"
                >
                  <Check className="w-3.5 h-3.5" />
                  Verify TP (Y)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onVerifySelection(target.selectionId!, 'rejected');
                    onClose();
                  }}
                  className="px-2.5 py-1 rounded-sm bg-[var(--err)]/15 border border-[var(--err)]/50 text-[var(--err)] text-[11px] font-semibold flex items-center gap-1 hover:bg-[var(--err)]/25"
                >
                  <X className="w-3.5 h-3.5" />
                  Reject FP (N)
                </button>
              </>
            )}
            {target.selectionId && onRelabelSelection && (
              <form
                className="flex items-center gap-1 ml-1"
                onSubmit={(e) => {
                  e.preventDefault();
                  if (relabelText.trim()) {
                    onRelabelSelection(target.selectionId!, relabelText.trim());
                    onClose();
                  }
                }}
              >
                <input
                  type="text"
                  value={relabelText}
                  onChange={(e) => setRelabelText(e.target.value)}
                  aria-label="Relabel species"
                  className="w-40 px-2 py-1 rounded-sm bg-[var(--bg-app)] border border-[var(--border)] text-[11px] text-[var(--text-primary)]"
                />
                <button
                  type="submit"
                  className="px-2 py-1 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] flex items-center gap-1"
                >
                  <Tag className="w-3 h-3 text-[var(--accent)]" />
                  Relabel
                </button>
              </form>
            )}
          </div>
          <span className="text-[10.5px] font-mono-num text-[var(--text-muted)]">
            ←/→ Prev/Next · Y/N Triage · Space Play · Esc Close
          </span>
        </div>
      </div>
    </div>
  );
};
