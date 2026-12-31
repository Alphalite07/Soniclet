import React, { useCallback, useEffect, useRef } from 'react';
import type { WaveformData } from '../types/soniclet';

interface WaveformStripProps {
  waveform: WaveformData | null;
  playheadSec: number;
  onSeek: (sec: number) => void;
  height?: number;
  fullHeight?: boolean;
  globalPeak?: number;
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
  viewStartSec,
  viewEndSec,
  totalDurationSec,
  onChangeViewRange,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const trackRef = useRef<HTMLDivElement | null>(null);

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
      let peak = globalPeak && Number.isFinite(globalPeak) && globalPeak > 0.05 ? globalPeak : 0.05;
      if (!globalPeak || !Number.isFinite(globalPeak)) {
        for (let i = 0; i < n; i++) {
          const a = Math.max(Math.abs(waveform.min[i]), Math.abs(waveform.max[i]));
          if (a > peak) peak = a;
        }
      }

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
    }
  }, [waveform, playheadSec, globalPeak]);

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
      <div className="w-11 shrink-0 border-r border-[var(--border)] flex items-center justify-center text-[10px] font-mono-num text-[var(--text-muted)]">
        AMP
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
