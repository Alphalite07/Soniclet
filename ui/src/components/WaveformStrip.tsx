import React, { useCallback, useEffect, useRef, useState } from 'react';
import type { WaveformData } from '../types/soniclet';

interface WaveformStripProps {
  waveform: WaveformData | null;
  playheadSec: number;
  onSeek: (sec: number) => void;
  height?: number;
  fullHeight?: boolean;
  globalPeak?: number;
  sampleRepr?: string;
  viewStartSec?: number;
  viewEndSec?: number;
  totalDurationSec?: number;
  onChangeViewRange?: (start: number, end: number) => void;
}

export const WaveformStrip: React.FC<WaveformStripProps> = ({
  waveform,
  playheadSec,
  onSeek,
  height = 54,
  fullHeight = false,
  globalPeak,
  sampleRepr,
  viewStartSec,
  viewEndSec,
  totalDurationSec,
  onChangeViewRange,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [autoGain, setAutoGain] = useState(true);

  // Native non-passive wheel listener for cursor-anchored time zoom & Shift+Wheel / horizontal trackpad pan
  const wheelHandlerRef = useRef<(e: WheelEvent) => void>(() => {});
  wheelHandlerRef.current = (e: WheelEvent) => {
    if (!onChangeViewRange || !totalDurationSec || totalDurationSec <= 0) return;
    const el = trackRef.current;
    if (!el) return;
    e.preventDefault();
    const rect = el.getBoundingClientRect();
    const vStart = viewStartSec ?? waveform?.tStart ?? 0;
    const vEnd = viewEndSec ?? waveform?.tEnd ?? totalDurationSec;
    const span = Math.max(0.05, vEnd - vStart);

    const isHorizTrackpad = Math.abs(e.deltaX) > Math.abs(e.deltaY) && Math.abs(e.deltaX) > 0;
    if (e.shiftKey || isHorizTrackpad) {
      const delta = isHorizTrackpad ? e.deltaX : e.deltaY;
      const shiftSec = (delta / Math.max(240, rect.width)) * span * 0.7;
      const nextStart = Math.max(0, Math.min(totalDurationSec - span, vStart + shiftSec));
      onChangeViewRange(nextStart, Math.min(totalDurationSec, nextStart + span));
      return;
    }

    const xNorm = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const center = vStart + xNorm * span;
    const factor = e.deltaY > 0 ? 1.2 : 0.82;
    const newSpan = Math.max(0.25, Math.min(totalDurationSec, span * factor));
    const ratio = (center - vStart) / Math.max(1e-6, span);
    let nextStart = center - ratio * newSpan;
    let nextEnd = nextStart + newSpan;
    if (nextStart < 0) {
      nextEnd -= nextStart;
      nextStart = 0;
    }
    if (nextEnd > totalDurationSec) {
      nextStart = Math.max(0, nextStart - (nextEnd - totalDurationSec));
      nextEnd = totalDurationSec;
    }
    onChangeViewRange(nextStart, nextEnd);
  };

  useEffect(() => {
    const el = trackRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => wheelHandlerRef.current(e);
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, []);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const styles = getComputedStyle(document.documentElement);
    const bg = styles.getPropertyValue('--canvas-bg').trim() || '#070A0F';
    const accent = styles.getPropertyValue('--accent').trim() || '#38BDF8';
    const border = styles.getPropertyValue('--border').trim() || '#232C3D';
    const muted = styles.getPropertyValue('--text-muted').trim() || '#94A3B8';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const mid = h / 2;
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(w, mid);
    ctx.stroke();

    if (waveform && waveform.min.length > 0) {
      const n = waveform.min.length;
      let visiblePeak = 0;
      for (let i = 0; i < n; i++) {
        const a = Math.max(Math.abs(waveform.min[i]), Math.abs(waveform.max[i]));
        if (Number.isFinite(a) && a > visiblePeak) visiblePeak = a;
      }
      const isRawAdc = Boolean(sampleRepr?.startsWith('raw_adc'));
      const bitsMatch = isRawAdc ? sampleRepr?.match(/raw_adc_(\d+)/) : null;
      const adcFullScale = bitsMatch ? Math.pow(2, Math.max(7, Number(bitsMatch[1]) - 1)) : 32768;
      const fixedFullScale = isRawAdc ? adcFullScale : 1.0;
      const peak = autoGain
        ? Math.max(1e-4, visiblePeak * 1.08)
        : globalPeak && Number.isFinite(globalPeak) && globalPeak > 1e-4
          ? globalPeak
          : Math.max(fixedFullScale, visiblePeak);

      ctx.save();
      ctx.globalAlpha = 0.35;
      ctx.fillStyle = muted;
      for (let i = 0; i < n; i++) {
        const x = (i / n) * w;
        const clampedMax = Math.max(-1, Math.min(1, waveform.max[i] / peak));
        const clampedMin = Math.max(-1, Math.min(1, waveform.min[i] / peak));
        const yTop = mid - clampedMax * (mid - 4);
        const yBot = mid - clampedMin * (mid - 4);
        ctx.fillRect(x, yTop, Math.max(1, w / n), Math.max(1, yBot - yTop));
      }
      ctx.restore();

      ctx.fillStyle = accent;
      for (let i = 0; i < n; i++) {
        const x = (i / n) * w;
        const rH = Math.min(1, waveform.rms[i] / peak) * (mid - 4);
        ctx.fillRect(x, mid - rH, Math.max(1, w / n), Math.max(1, rH * 2));
      }

      const span = Math.max(1e-6, waveform.tEnd - waveform.tStart);
      const px = ((playheadSec - waveform.tStart) / span) * w;
      if (px >= 0 && px <= w) {
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1.5 * dpr;
        ctx.beginPath();
        ctx.moveTo(px, 0);
        ctx.lineTo(px, h);
        ctx.stroke();
      }

      // Crisp peak-scale readout badge in top-right corner so Auto-Gain vs Full-Scale is transparent
      // Note: WaveformMipmap returns native SampleRepresentation values (raw ADC counts for PCM,
      // normalized full-scale [-1, +1] for IEEE float / lossy).
      const fsPct = isRawAdc ? (visiblePeak / adcFullScale) * 100 : visiblePeak * 100;
      const scaleLbl = isRawAdc
        ? `±${Math.round(visiblePeak).toLocaleString()} cnt (${fsPct.toFixed(1)}% FS)${autoGain ? ' · AUTO' : ' · FS'}`
        : `±${visiblePeak >= 0.1 ? visiblePeak.toFixed(2) : visiblePeak.toFixed(3)} FS${autoGain ? ' · AUTO' : ' · 1.0'}`;
      ctx.font = `${Math.round(9 * dpr)}px "JetBrains Mono", monospace`;
      const tw = ctx.measureText(scaleLbl).width + 8 * dpr;
      const th = 12 * dpr;
      const bx = Math.max(4 * dpr, w - tw - 4 * dpr);
      const by = 2 * dpr;
      const surface = styles.getPropertyValue('--bg-surface').trim() || '#0F1522';
      ctx.save();
      ctx.globalAlpha = 0.86;
      ctx.fillStyle = surface;
      ctx.fillRect(bx, by, tw, th);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.strokeRect(bx, by, tw, th);
      ctx.fillStyle = muted;
      ctx.fillText(scaleLbl, bx + 4 * dpr, by + 9 * dpr);
      ctx.restore();
    }
  }, [waveform, playheadSec, globalPeak, autoGain, sampleRepr]);

  useEffect(() => {
    draw();
  }, [draw]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ro = new ResizeObserver(() => draw());
    ro.observe(canvas);
    const mo = new MutationObserver(() => draw());
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => {
      ro.disconnect();
      mo.disconnect();
    };
  }, [draw]);

  return (
    <div
      className={`w-full border-b border-[var(--border)] flex bg-[var(--bg-surface)] ${
        fullHeight ? 'h-full flex-1 min-h-0' : 'shrink-0'
      }`}
      style={fullHeight ? undefined : { height }}
    >
      <div className="w-11 shrink-0 border-r border-[var(--border)] flex flex-col items-center justify-center gap-0.5 text-[9.5px] font-mono-num text-[var(--text-muted)]">
        <span>AMP</span>
        <button
          type="button"
          data-testid="waveform-autogain-toggle"
          onClick={() => setAutoGain((v) => !v)}
          title={
            autoGain
              ? 'Visible-Window Auto-Gain ON — click to lock to full-scale (±1.0)'
              : 'Fixed Full-Scale (±1.0) — click to enable visible-window Auto-Gain'
          }
          className={`px-1 py-0 rounded-xs border text-[8.5px] leading-tight transition-colors ${
            autoGain
              ? 'border-[var(--accent)]/50 bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
              : 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-[var(--text-primary)]'
          }`}
        >
          {autoGain ? 'AUTO' : '1.0'}
        </button>
      </div>
      <div
        ref={trackRef}
        className="flex-1 min-w-0 cursor-pointer"
        role="button"
        tabIndex={0}
        aria-label="Waveform — click to seek"
        title="Click to seek · Wheel to zoom time · Shift+Wheel to pan"
        onClick={(e) => {
          if (!waveform) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
          onSeek(waveform.tStart + frac * (waveform.tEnd - waveform.tStart));
        }}
        onKeyDown={(e) => {
          if (!waveform) return;
          const span = waveform.tEnd - waveform.tStart;
          if (e.key === 'ArrowRight') {
            e.preventDefault();
            onSeek(Math.min(waveform.tEnd, playheadSec + span * 0.05));
          } else if (e.key === 'ArrowLeft') {
            e.preventDefault();
            onSeek(Math.max(waveform.tStart, playheadSec - span * 0.05));
          }
        }}
      >
        <canvas ref={canvasRef} data-testid="waveform-strip-canvas" className="w-full h-full block" />
      </div>
      <div className="w-12 shrink-0 border-l border-[var(--border)]" />
    </div>
  );
};
