import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Download,
  Play,
  RotateCcw,
  Sparkles,
  Trash2,
  Waves,
  X,
  ZoomIn,
} from 'lucide-react';
import type {
  DetectorHit,
  DspParams,
  PitchContourResult,
  ProgressEventPayload,
  SelectionRow,
  SpectrogramTile,
} from '../types/soniclet';
import {
  exportPublicationFigure,
  sampleColormapRgb,
  type SpectrogramRenderUniforms,
  SpectrogramWebGL,
} from '../webgl/SpectrogramWebGL';

interface SpectrogramCanvasProps {
  tile: SpectrogramTile | null;
  params: DspParams;
  totalDurationSec: number;
  viewStartSec: number;
  viewEndSec: number;
  playheadSec: number;
  selections: SelectionRow[];
  selectedRowId?: string | null;
  hits: DetectorHit[];
  densityHistogram?: number[];
  title: string;
  showMinimap?: boolean;
  showColorbar?: boolean;
  showOverlays?: boolean;
  activeProgress?: ProgressEventPayload | null;
  compact?: boolean;
  yAxisUnit?: 'Hz' | 'ms';
  pitchContour?: PitchContourResult | null;
  traceMode?: boolean;
  tracedPoints?: [number, number][];
  onAddTracePoint?: (pt: [number, number]) => void;
  onFinishTrace?: () => void;
  onChangeParams: (patch: Partial<DspParams>) => void;
  onChangeViewRange: (start: number, end: number) => void;
  onScrubbingChange?: (scrubbing: boolean) => void;
  onSeek: (sec: number) => void;
  onAddSelection: (sel: Omit<SelectionRow, 'id'>) => void;
  onSelectSelection?: (id: string) => void;
  onTriageSelection?: (id: string, status: 'accepted' | 'rejected') => void;
  onDeleteSelection?: (id: string) => void;
  onPlaySelection?: (sel: SelectionRow) => void;
  onRunQuickDetector?: () => void;
}

export const SpectrogramCanvas: React.FC<SpectrogramCanvasProps> = ({
  tile,
  params,
  totalDurationSec,
  viewStartSec,
  viewEndSec,
  playheadSec,
  selections,
  selectedRowId,
  hits,
  densityHistogram,
  title,
  showMinimap = true,
  showColorbar = true,
  showOverlays = true,
  activeProgress = null,
  compact = false,
  yAxisUnit = 'Hz',
  pitchContour = null,
  traceMode = false,
  tracedPoints = [],
  onAddTracePoint,
  onFinishTrace,
  onChangeParams,
  onChangeViewRange,
  onScrubbingChange,
  onSeek,
  onAddSelection,
  onSelectSelection,
  onTriageSelection,
  onDeleteSelection,
  onPlaySelection,
  onRunQuickDetector,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const boxCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayRef = useRef<HTMLDivElement | null>(null);
  const rendererRef = useRef<SpectrogramWebGL | null>(null);
  const colorbarRef = useRef<HTMLDivElement | null>(null);
  const minimapTrackRef = useRef<HTMLDivElement | null>(null);
  const minimapCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [hover, setHover] = useState<{ x: number; y: number; t: number; f: number; db: number } | null>(null);
  const [dragBox, setDragBox] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number; selection?: SelectionRow } | null>(null);
  const [draggingHandle, setDraggingHandle] = useState<'min' | 'max' | null>(null);
  const [minimapDrag, setMinimapDrag] = useState<'move' | 'left' | 'right' | null>(null);

  const minimapGrabOffsetRef = useRef<number>(0);
  const dragBarBoundsRef = useRef<{ min: number; max: number } | null>(null);
  const dragBoxRef = useRef<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  dragBoxRef.current = dragBox;

  // Dynamic colorbar scale accommodating both uncalibrated dBFS (-140..40) and calibrated ISO 18405 SPL (up to +160)
  const barMinDb = useMemo(() => Math.min(-120, Math.floor((params.minDb - 20) / 10) * 10), [params.minDb]);
  const barMaxDb = useMemo(() => Math.max(40, Math.ceil((params.maxDb + 20) / 10) * 10), [params.maxDb]);
  const activeBarMinDb = dragBarBoundsRef.current?.min ?? barMinDb;
  const activeBarMaxDb = dragBarBoundsRef.current?.max ?? barMaxDb;
  const barSpanDb = Math.max(40, activeBarMaxDb - activeBarMinDb);

  const uvScaleX = tile
    ? (viewEndSec - viewStartSec) / Math.max(1e-6, tile.tEnd - tile.tStart)
    : 1;
  const uvOffsetX = tile
    ? (viewStartSec - tile.tStart) / Math.max(1e-6, tile.tEnd - tile.tStart)
    : 0;

  const uniformsRef = useRef<SpectrogramRenderUniforms>({
    minDb: params.minDb,
    maxDb: params.maxDb,
    brightness: params.brightness,
    contrast: params.contrast,
    colormap: params.colormap,
    logFreq: params.logFreq,
    uvOffset: [uvOffsetX, 0],
    uvScale: [uvScaleX, 1],
  });
  uniformsRef.current = {
    minDb: params.minDb,
    maxDb: params.maxDb,
    brightness: params.brightness,
    contrast: params.contrast,
    colormap: params.colormap,
    logFreq: params.logFreq,
    uvOffset: [uvOffsetX, 0],
    uvScale: [uvScaleX, 1],
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const r = new SpectrogramWebGL(canvas);
    rendererRef.current = r;
    return () => {
      r.dispose();
      rendererRef.current = null;
    };
  }, []);

  // Upload R32F texture ONLY when the tile reference actually changes (0 texImage2D on sliders/UV preview!)
  useEffect(() => {
    if (tile && rendererRef.current) {
      rendererRef.current.uploadTile(tile);
    }
  }, [tile]);

  // Pure-GPU uniform render (instant 120 FPS UV pan/zoom preview + zero-upload Brightness/Contrast/dB/Colormap)
  useEffect(() => {
    if (tile && rendererRef.current) {
      rendererRef.current.render(uniformsRef.current);
    }
  }, [
    tile,
    viewStartSec,
    viewEndSec,
    params.minDb,
    params.maxDb,
    params.brightness,
    params.contrast,
    params.colormap,
    params.logFreq,
  ]);

  // Mount ResizeObserver ONCE and read latest uniforms from ref (never tears down on params change!)
  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      if (rendererRef.current) {
        rendererRef.current.render(uniformsRef.current);
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // C10: Close Context Menu on Escape
  useEffect(() => {
    if (!ctxMenu) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') setCtxMenu(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [ctxMenu]);

  // Overview Minimap interactive drag (C1: smooth grab without jump + scrubbing signal)
  useEffect(() => {
    if (!minimapDrag || totalDurationSec <= 0) return;
    const onMove = (ev: MouseEvent) => {
      const track = minimapTrackRef.current;
      if (!track) return;
      const rect = track.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
      const t = frac * totalDurationSec;
      const minSpan = Math.min(totalDurationSec, 0.25);
      if (minimapDrag === 'move') {
        const span = viewEndSec - viewStartSec;
        const s = Math.max(0, Math.min(totalDurationSec - span, t - minimapGrabOffsetRef.current));
        onChangeViewRange(s, Math.min(totalDurationSec, s + span));
      } else if (minimapDrag === 'left') {
        onChangeViewRange(Math.max(0, Math.min(viewEndSec - minSpan, t)), viewEndSec);
      } else if (minimapDrag === 'right') {
        onChangeViewRange(viewStartSec, Math.min(totalDurationSec, Math.max(viewStartSec + minSpan, t)));
      }
    };
    const onUp = () => {
      setMinimapDrag(null);
      onScrubbingChange?.(false);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [minimapDrag, totalDurationSec, viewStartSec, viewEndSec, onChangeViewRange, onScrubbingChange]);

  const colorbarGradient = useMemo(() => {
    const stops: string[] = [];
    for (let i = 0; i <= 10; i++) {
      const t = 1 - i / 10;
      const [r, g, b] = sampleColormapRgb(t, params.colormap);
      stops.push(`rgb(${r},${g},${b}) ${i * 10}%`);
    }
    return `linear-gradient(to bottom, ${stops.join(', ')})`;
  }, [params.colormap]);

  const fMin = tile?.fMin ?? 0;
  const fMax = tile?.fMax ?? 24000;

  const yNormToFreq = useCallback(
    (yNormFromBottom: number): number => {
      if (params.logFreq && yAxisUnit === 'Hz') {
        const lo = Math.max(10, fMin);
        const hi = Math.max(lo + 10, fMax);
        return lo * Math.pow(hi / lo, Math.max(0, Math.min(1, yNormFromBottom)));
      }
      return fMin + Math.max(0, Math.min(1, yNormFromBottom)) * (fMax - fMin);
    },
    [params.logFreq, yAxisUnit, fMin, fMax],
  );

  const freqToYNormFromTop = useCallback(
    (freq: number): number => {
      if (params.logFreq && yAxisUnit === 'Hz') {
        const lo = Math.max(10, fMin);
        const hi = Math.max(lo + 10, fMax);
        const ratio = Math.log(Math.max(lo, freq) / lo) / Math.log(hi / lo);
        return 1 - Math.max(0, Math.min(1, ratio));
      }
      const ratio = (freq - fMin) / Math.max(1, fMax - fMin);
      return 1 - Math.max(0, Math.min(1, ratio));
    },
    [params.logFreq, yAxisUnit, fMin, fMax],
  );

  const measureBoxFromTile = (t0: number, t1: number, fLo: number, fHi: number) => {
    if (!tile || tile.cols === 0 || tile.rows === 0) {
      return { peakFreqHz: Math.round((fLo + fHi) * 0.5), snrDb: 0 };
    }
    const spanT = Math.max(1e-6, tile.tEnd - tile.tStart);
    const spanF = Math.max(1, tile.fMax - tile.fMin);
    const c0 = Math.max(0, Math.min(tile.cols - 1, Math.floor(((t0 - tile.tStart) / spanT) * tile.cols)));
    const c1 = Math.max(c0, Math.min(tile.cols - 1, Math.ceil(((t1 - tile.tStart) / spanT) * tile.cols)));
    const r0 = Math.max(0, Math.min(tile.rows - 1, Math.floor(((fLo - tile.fMin) / spanF) * tile.rows)));
    const r1 = Math.max(r0, Math.min(tile.rows - 1, Math.ceil(((fHi - tile.fMin) / spanF) * tile.rows)));
    let maxDb = -Infinity;
    let peakRow = Math.floor((r0 + r1) * 0.5);
    let sum = 0;
    let cnt = 0;
    for (let r = r0; r <= r1; r++) {
      for (let c = c0; c <= c1; c++) {
        const v = tile.data[r * tile.cols + c];
        if (Number.isFinite(v)) {
          sum += v;
          cnt++;
          if (v > maxDb) {
            maxDb = v;
            peakRow = r;
          }
        }
      }
    }
    const meanDb = cnt > 0 ? sum / cnt : maxDb;
    const peakFreqHz = Math.round(tile.fMin + (peakRow / Math.max(1, tile.rows - 1)) * spanF);
    const snrDb = Number.isFinite(maxDb - meanDb) ? Number((maxDb - meanDb).toFixed(1)) : 0;
    return { peakFreqHz, snrDb };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
    const xNorm = x / Math.max(1, rect.width);
    const yNormBottom = 1 - y / Math.max(1, rect.height);
    const t = viewStartSec + xNorm * (viewEndSec - viewStartSec);
    const f = yNormToFreq(yNormBottom);
    let db = params.minDb;
    if (tile) {
      const col = Math.min(
        tile.cols - 1,
        Math.max(
          0,
          Math.floor(((t - tile.tStart) / Math.max(1e-6, tile.tEnd - tile.tStart)) * tile.cols),
        ),
      );
      const row = Math.min(
        tile.rows - 1,
        Math.max(0, Math.floor(((f - fMin) / Math.max(1, fMax - fMin)) * tile.rows)),
      );
      db = tile.data[row * tile.cols + col] ?? params.minDb;
    }
    setHover({ x, y, t, f, db });
    if (dragBox) {
      setDragBox({ ...dragBox, x1: x, y1: y });
    }
  };

  const findSelectionAtPoint = useCallback(
    (xPx: number, yPx: number, rectW: number, rectH: number): SelectionRow | null => {
      if (!showOverlays || rectW <= 0 || rectH <= 0 || selections.length === 0) return null;
      const spanT = Math.max(1e-6, viewEndSec - viewStartSec);
      // Search newest first so topmost box wins
      for (let i = selections.length - 1; i >= 0; i--) {
        const sel = selections[i];
        const x0 = ((sel.beginTimeSec - viewStartSec) / spanT) * rectW;
        const x1 = Math.max(x0 + 6, ((sel.endTimeSec - viewStartSec) / spanT) * rectW);
        if (xPx < x0 - 3 || xPx > x1 + 3) continue;
        const y0 = freqToYNormFromTop(sel.highFreqHz) * rectH;
        const y1 = Math.max(y0 + 8, freqToYNormFromTop(sel.lowFreqHz) * rectH);
        if (yPx >= y0 - 3 && yPx <= y1 + 3) return sel;
      }
      return null;
    },
    [showOverlays, selections, viewStartSec, viewEndSec, freqToYNormFromTop],
  );

  // Hardware-accelerated 2D <canvas> overlay for 50,000+ selections & detector hits (zero DOM thrashing on mousemove!)
  useEffect(() => {
    const c = boxCanvasRef.current;
    if (!c) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.floor(c.clientWidth * dpr));
    const h = Math.max(1, Math.floor(c.clientHeight * dpr));
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);

    if (!showOverlays) return;

    const cs = getComputedStyle(document.documentElement);
    const colAccent = cs.getPropertyValue('--accent').trim() || '#38bdf8';
    const colOk = cs.getPropertyValue('--ok').trim() || '#22c55e';
    const colErr = cs.getPropertyValue('--err').trim() || '#ef4444';
    const colWarn = cs.getPropertyValue('--warn').trim() || '#f59e0b';
    const colSurface = cs.getPropertyValue('--bg-surface').trim() || '#0f172a';
    const spanT = Math.max(1e-6, viewEndSec - viewStartSec);

    // Draw detector hits (dashed amber)
    if (hits.length > 0) {
      ctx.save();
      ctx.strokeStyle = colWarn;
      ctx.lineWidth = Math.max(1, dpr);
      ctx.setLineDash([4 * dpr, 3 * dpr]);
      for (let i = 0; i < hits.length; i++) {
        const hit = hits[i];
        if (hit.tEnd < viewStartSec || hit.tStart > viewEndSec) continue;
        const x = ((hit.tStart - viewStartSec) / spanT) * w;
        const bw = Math.max(2 * dpr, ((hit.tEnd - hit.tStart) / spanT) * w);
        const yTop = freqToYNormFromTop(hit.fHigh) * h;
        const yBot = freqToYNormFromTop(hit.fLow) * h;
        const bh = Math.max(3 * dpr, yBot - yTop);
        ctx.strokeRect(x, yTop, bw, bh);
      }
      ctx.restore();
    }

    // Draw selections (solid crisp boxes; draw text labels when <= 80 visible so canvas stays ultra-fast)
    let visibleCount = 0;
    for (let i = 0; i < selections.length; i++) {
      if (selections[i].endTimeSec >= viewStartSec && selections[i].beginTimeSec <= viewEndSec) {
        visibleCount++;
      }
    }
    const drawLabels = visibleCount <= 80;
    ctx.font = `${Math.round(10 * dpr)}px "JetBrains Mono", monospace`;

    for (let i = 0; i < selections.length; i++) {
      const sel = selections[i];
      if (sel.endTimeSec < viewStartSec || sel.beginTimeSec > viewEndSec) continue;
      const x = ((sel.beginTimeSec - viewStartSec) / spanT) * w;
      const bw = Math.max(3 * dpr, ((sel.endTimeSec - sel.beginTimeSec) / spanT) * w);
      const yTop = freqToYNormFromTop(sel.highFreqHz) * h;
      const yBot = freqToYNormFromTop(sel.lowFreqHz) * h;
      const bh = Math.max(4 * dpr, yBot - yTop);
      const isSelected = sel.id === selectedRowId;
      const stroke =
        sel.status === 'accepted' ? colOk : sel.status === 'rejected' ? colErr : colAccent;

      if (isSelected) {
        ctx.fillStyle = `${colAccent}33`;
        ctx.fillRect(x, yTop, bw, bh);
      }
      ctx.strokeStyle = stroke;
      ctx.lineWidth = (isSelected ? 2 : 1.25) * dpr;
      ctx.strokeRect(x, yTop, bw, bh);

      if (drawLabels || isSelected) {
        const lbl = sel.species !== 'Unassigned' ? sel.species : sel.label;
        const tw = ctx.measureText(lbl).width + 6 * dpr;
        const th = 13 * dpr;
        const ly = Math.max(th, yTop - 2 * dpr);
        ctx.fillStyle = colSurface;
        ctx.fillRect(x, ly - th, tw, th);
        ctx.fillStyle = stroke;
        ctx.fillText(lbl, x + 3 * dpr, ly - 3 * dpr);
      }
    }

    // Paint live f0 pitch contour polyline (crisp cyan)
    if (pitchContour && pitchContour.times_sec.length > 0 && yAxisUnit === 'Hz') {
      ctx.save();
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 2 * dpr;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      let inStroke = false;
      ctx.beginPath();
      for (let i = 0; i < pitchContour.times_sec.length; i++) {
        const t = pitchContour.times_sec[i];
        const f0 = pitchContour.f0_hz[i];
        const voiced = pitchContour.voiced[i];
        if (!voiced || !Number.isFinite(f0) || f0 <= 0 || t < viewStartSec || t > viewEndSec) {
          inStroke = false;
          continue;
        }
        const x = ((t - viewStartSec) / spanT) * w;
        const y = freqToYNormFromTop(f0) * h;
        if (!inStroke) {
          ctx.moveTo(x, y);
          inStroke = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      ctx.restore();
    }

    // Paint manual point-click whistle contour trace
    if (tracedPoints.length > 0 && yAxisUnit === 'Hz') {
      ctx.save();
      ctx.strokeStyle = colWarn;
      ctx.lineWidth = 2.25 * dpr;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      tracedPoints.forEach(([ptT, ptF], idx) => {
        const x = ((ptT - viewStartSec) / spanT) * w;
        const y = freqToYNormFromTop(ptF) * h;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      for (let i = 0; i < tracedPoints.length; i++) {
        const [ptT, ptF] = tracedPoints[i];
        const x = ((ptT - viewStartSec) / spanT) * w;
        const y = freqToYNormFromTop(ptF) * h;
        ctx.beginPath();
        ctx.arc(x, y, 3.5 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = colWarn;
        ctx.fill();
        ctx.strokeStyle = colSurface;
        ctx.lineWidth = 1.2 * dpr;
        ctx.stroke();
      }
      ctx.restore();
    }
  }, [
    showOverlays,
    selections,
    hits,
    selectedRowId,
    viewStartSec,
    viewEndSec,
    freqToYNormFromTop,
    tile?.cols,
    tile?.rows,
    pitchContour,
    tracedPoints,
    yAxisUnit,
  ]);

  // Crisp detection tick marks & 500-bin full-timeline density histogram on Overview Minimap (A1)
  useEffect(() => {
    const c = minimapCanvasRef.current;
    if (!c || !showMinimap || totalDurationSec <= 0) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.floor(c.clientWidth * dpr));
    const h = Math.max(1, Math.floor(c.clientHeight * dpr));
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);

    const cs = getComputedStyle(document.documentElement);
    const colAccent = cs.getPropertyValue('--accent').trim() || '#38bdf8';
    const colWarn = cs.getPropertyValue('--warn').trim() || '#f59e0b';
    const colOk = cs.getPropertyValue('--ok').trim() || '#22c55e';
    const colErr = cs.getPropertyValue('--err').trim() || '#ef4444';

    if (densityHistogram && densityHistogram.length > 0) {
      let maxBin = 0;
      for (let i = 0; i < densityHistogram.length; i++) {
        if (densityHistogram[i] > maxBin) maxBin = densityHistogram[i];
      }
      if (maxBin > 0) {
        const bins = densityHistogram.length;
        const barW = Math.max(1, w / bins);
        ctx.fillStyle = colWarn;
        ctx.globalAlpha = 0.72;
        for (let i = 0; i < bins; i++) {
          const val = densityHistogram[i];
          if (val <= 0) continue;
          const barH = Math.max(1.5 * dpr, (val / maxBin) * h);
          const x = (i / bins) * w;
          ctx.fillRect(x, h - barH, Math.ceil(barW), barH);
        }
      }
    }

    const tickW = Math.max(1.25 * dpr, 1.5);
    if (hits.length > 0 && (!densityHistogram || densityHistogram.length === 0)) {
      ctx.fillStyle = colWarn;
      ctx.globalAlpha = 0.85;
      for (let i = 0; i < hits.length; i++) {
        const t = hits[i].tStart;
        const x = (t / totalDurationSec) * w;
        ctx.fillRect(x, h * 0.15, tickW, h * 0.7);
      }
    }
    if (selections.length > 0) {
      for (let i = 0; i < selections.length; i++) {
        const sel = selections[i];
        const x = (sel.beginTimeSec / totalDurationSec) * w;
        const isSel = sel.id === selectedRowId;
        ctx.fillStyle =
          sel.status === 'accepted' ? colOk : sel.status === 'rejected' ? colErr : colAccent;
        ctx.globalAlpha = isSel ? 1.0 : 0.85;
        ctx.fillRect(
          x - (isSel ? dpr : 0),
          isSel ? 0 : h * 0.1,
          isSel ? Math.max(2.5 * dpr, 3) : tickW,
          isSel ? h : h * 0.8,
        );
      }
    }
    ctx.globalAlpha = 1;
  }, [showMinimap, totalDurationSec, hits, selections, selectedRowId, densityHistogram]);

  const commitDragBox = useCallback(
    (box: { x0: number; y0: number; x1: number; y1: number }, rectW: number, rectH: number) => {
      const safeW = Math.max(1, rectW);
      const safeH = Math.max(1, rectH);
      const x0 = Math.max(0, Math.min(safeW, box.x0));
      const y0 = Math.max(0, Math.min(safeH, box.y0));
      const x1 = Math.max(0, Math.min(safeW, box.x1));
      const y1 = Math.max(0, Math.min(safeH, box.y1));
      const dx = Math.abs(x1 - x0);
      const dy = Math.abs(y1 - y0);
      if (dx < 6 && dy < 6) {
        const xNorm = x1 / safeW;
        onSeek(viewStartSec + xNorm * (viewEndSec - viewStartSec));
      } else {
        const xA = Math.min(x0, x1) / safeW;
        const xB = Math.max(x0, x1) / safeW;
        const yTop = Math.min(y0, y1) / safeH;
        const yBot = Math.max(y0, y1) / safeH;
        const t0 = viewStartSec + xA * (viewEndSec - viewStartSec);
        const t1 = viewStartSec + xB * (viewEndSec - viewStartSec);
        const fHi = yNormToFreq(1 - yTop);
        const fLo = yNormToFreq(1 - yBot);
        const measured = measureBoxFromTile(t0, t1, fLo, fHi);
        onAddSelection({
          beginTimeSec: Number(t0.toFixed(3)),
          endTimeSec: Number(t1.toFixed(3)),
          lowFreqHz: Math.round(fLo),
          highFreqHz: Math.round(fHi),
          peakFreqHz: measured.peakFreqHz,
          deltaTimeMs: Math.max(1, Math.round((t1 - t0) * 1000)),
          deltaFreqHz: Math.max(1, Math.round(fHi - fLo)),
          snrDb: measured.snrDb,
          label: 'Manual Selection',
          species: 'Unassigned',
          status: 'unreviewed',
          confidence: 1.0,
          source: 'manual',
        });
      }
    },
    [viewStartSec, viewEndSec, yNormToFreq, onSeek, onAddSelection, tile],
  );

  // C4: Commit clamped selection box on window mouseup (only Escape cancels)
  const isDraggingBox = dragBox !== null;
  useEffect(() => {
    if (!isDraggingBox) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        dragBoxRef.current = null;
        setDragBox(null);
      }
    };
    const onWinMove = (ev: MouseEvent) => {
      const el = overlayRef.current;
      const cur = dragBoxRef.current;
      if (!el || !cur) return;
      const rect = el.getBoundingClientRect();
      const x1 = Math.max(0, Math.min(rect.width, ev.clientX - rect.left));
      const y1 = Math.max(0, Math.min(rect.height, ev.clientY - rect.top));
      const next = { ...cur, x1, y1 };
      dragBoxRef.current = next;
      setDragBox(next);
    };
    const onWinUp = (ev: MouseEvent) => {
      const el = overlayRef.current;
      const cur = dragBoxRef.current;
      dragBoxRef.current = null;
      setDragBox(null);
      if (!el || !cur) return;
      const rect = el.getBoundingClientRect();
      const x1 = Math.max(0, Math.min(rect.width, ev.clientX - rect.left));
      const y1 = Math.max(0, Math.min(rect.height, ev.clientY - rect.top));
      commitDragBox({ ...cur, x1, y1 }, rect.width, rect.height);
    };
    window.addEventListener('keydown', onKey);
    window.addEventListener('mousemove', onWinMove);
    window.addEventListener('mouseup', onWinUp);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('mousemove', onWinMove);
      window.removeEventListener('mouseup', onWinUp);
    };
  }, [isDraggingBox, commitDragBox]);

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    setCtxMenu(null);
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    if (traceMode && onAddTracePoint && yAxisUnit === 'Hz') {
      const xNorm = Math.max(0, Math.min(1, x / Math.max(1, rect.width)));
      const yNormBottom = 1 - Math.max(0, Math.min(1, y / Math.max(1, rect.height)));
      const t = viewStartSec + xNorm * (viewEndSec - viewStartSec);
      const f = yNormToFreq(yNormBottom);
      onAddTracePoint([Number(t.toFixed(4)), Math.round(f)]);
      return;
    }
    // C5: Shift+Drag always draws a new box even over existing selections
    if (!e.shiftKey) {
      const hitSel = findSelectionAtPoint(x, y, rect.width, rect.height);
      if (hitSel && onSelectSelection) {
        onSelectSelection(hitSel.id);
        return;
      }
    }
    const nextBox = { x0: x, y0: y, x1: x, y1: y };
    dragBoxRef.current = nextBox;
    setDragBox(nextBox);
  };

  const handleMouseUp = (e: React.MouseEvent<HTMLDivElement>) => {
    const cur = dragBoxRef.current;
    if (!cur) return;
    e.stopPropagation();
    dragBoxRef.current = null;
    setDragBox(null);
    const rect = e.currentTarget.getBoundingClientRect();
    commitDragBox(cur, rect.width, rect.height);
  };

  // C3: Exact wheel-zoom anchor directly from pointer e.clientX & rect (non-passive native listener)
  const wheelHandlerRef = useRef<(e: WheelEvent) => void>(() => {});
  wheelHandlerRef.current = (e: WheelEvent) => {
    const el = overlayRef.current;
    if (!el) return;
    e.preventDefault();
    const span = viewEndSec - viewStartSec;
    const rect = el.getBoundingClientRect();
    const xNorm = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const center = viewStartSec + xNorm * span;
    const factor = e.deltaY > 0 ? 1.2 : 0.82;
    const newSpan = Math.max(0.25, Math.min(totalDurationSec, span * factor));
    const ratio = (center - viewStartSec) / Math.max(1e-6, span);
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
    const el = overlayRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => wheelHandlerRef.current(e);
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, []);

  // C6: Jitter-free draggable colorbar Min/Max dB handles (frozen bounds during drag)
  useEffect(() => {
    if (!draggingHandle) return;
    const onMove = (ev: MouseEvent) => {
      const bar = colorbarRef.current;
      if (!bar) return;
      const rect = bar.getBoundingClientRect();
      const fracFromBottom = 1 - Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
      const frozenMin = dragBarBoundsRef.current?.min ?? barMinDb;
      const frozenMax = dragBarBoundsRef.current?.max ?? barMaxDb;
      const frozenSpan = Math.max(40, frozenMax - frozenMin);
      const dbVal = Math.round(frozenMin + fracFromBottom * frozenSpan);
      if (draggingHandle === 'min') {
        onChangeParams({ minDb: Math.min(params.maxDb - 10, Math.max(-140, dbVal)) });
      } else {
        onChangeParams({ maxDb: Math.max(params.minDb + 10, Math.min(160, dbVal)) });
      }
    };
    const onUp = () => {
      dragBarBoundsRef.current = null;
      setDraggingHandle(null);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [draggingHandle, barMinDb, barMaxDb, params.minDb, params.maxDb, onChangeParams]);

  const yTicks = useMemo(() => {
    const count = compact ? 4 : 6;
    return Array.from({ length: count }, (_, i) => {
      const frac = i / (count - 1);
      const val = yNormToFreq(frac);
      return {
        fracTop: 1 - frac,
        label:
          yAxisUnit === 'ms'
            ? `${val.toFixed(1)} ms`
            : val >= 1000
              ? `${(val / 1000).toFixed(1)}k`
              : `${Math.round(val)}`,
      };
    });
  }, [yNormToFreq, compact, yAxisUnit]);

  const xTicks = useMemo(() => {
    const count = compact ? 5 : 8;
    return Array.from({ length: count }, (_, i) => {
      const frac = i / (count - 1);
      const t = viewStartSec + frac * (viewEndSec - viewStartSec);
      return { frac, label: `${t.toFixed(2)}s` };
    });
  }, [viewStartSec, viewEndSec, compact]);

  const playheadPct =
    ((playheadSec - viewStartSec) / Math.max(1e-6, viewEndSec - viewStartSec)) * 100;

  const minHandleTopPct = (1 - (params.minDb - activeBarMinDb) / barSpanDb) * 100;
  const maxHandleTopPct = (1 - (params.maxDb - activeBarMinDb) / barSpanDb) * 100;

  const formatFreq = (hz: number) =>
    yAxisUnit === 'ms'
      ? `${hz.toFixed(2)} ms`
      : hz >= 1000
        ? `${(hz / 1000).toFixed(2)} kHz`
        : `${Math.round(hz)} Hz`;

  return (
    <div
      className="flex flex-col w-full h-full min-h-0 select-none bg-[var(--canvas-bg)]"
      onClick={() => ctxMenu && setCtxMenu(null)}
    >
      {/* Overview Minimap Scrubber with Exact Track Coordinates & Drag Handles */}
      {showMinimap && totalDurationSec > 0 && (
        <div className="h-5 shrink-0 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center">
          <div className="w-11 shrink-0 text-center text-[9px] font-mono-num text-[var(--text-muted)]">
            MAP
          </div>
          <div
            ref={minimapTrackRef}
            className="flex-1 h-2.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] relative cursor-pointer overflow-hidden"
            onMouseDown={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
              const span = viewEndSec - viewStartSec;
              const center = frac * totalDurationSec;
              const s = Math.max(0, Math.min(totalDurationSec - span, center - span / 2));
              minimapGrabOffsetRef.current = span * 0.5;
              onScrubbingChange?.(true);
              onChangeViewRange(s, Math.min(totalDurationSec, s + span));
              setMinimapDrag('move');
            }}
            title="Click any detection tick or drag viewport box/handles to pan & zoom"
          >
            {/* Detection Tick Marks Canvas */}
            <canvas
              ref={minimapCanvasRef}
              className="absolute inset-0 w-full h-full pointer-events-none"
            />
            {/* Live Scan Sweep Indicator */}
            {activeProgress && (
              <>
                <div
                  className="absolute top-0 bottom-0 left-0 bg-[var(--accent)]/15 pointer-events-none transition-[width] duration-150 ease-out"
                  style={{ width: `${Math.max(0, Math.min(100, activeProgress.pct))}%` }}
                />
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-[var(--accent)] pointer-events-none transition-[left] duration-150 ease-out"
                  style={{
                    left: `${Math.max(0, Math.min(100, activeProgress.pct))}%`,
                    boxShadow: '0 0 6px var(--accent)',
                  }}
                />
              </>
            )}
            <div
              className="absolute top-0 bottom-0 bg-[var(--accent-soft)] border-x border-[var(--accent)] cursor-grab active:cursor-grabbing"
              style={{
                left: `${(viewStartSec / totalDurationSec) * 100}%`,
                width: `${Math.max(2, ((viewEndSec - viewStartSec) / totalDurationSec) * 100)}%`,
              }}
              onMouseDown={(e) => {
                e.stopPropagation();
                const track = minimapTrackRef.current;
                if (track) {
                  const rect = track.getBoundingClientRect();
                  const frac = Math.max(
                    0,
                    Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)),
                  );
                  const tPtr = frac * totalDurationSec;
                  minimapGrabOffsetRef.current = tPtr - viewStartSec;
                } else {
                  minimapGrabOffsetRef.current = (viewEndSec - viewStartSec) * 0.5;
                }
                onScrubbingChange?.(true);
                setMinimapDrag('move');
              }}
            >
              <div
                className="absolute -left-1 top-0 bottom-0 w-2 cursor-ew-resize"
                onMouseDown={(e) => {
                  e.stopPropagation();
                  onScrubbingChange?.(true);
                  setMinimapDrag('left');
                }}
              />
              <div
                className="absolute -right-1 top-0 bottom-0 w-2 cursor-ew-resize"
                onMouseDown={(e) => {
                  e.stopPropagation();
                  onScrubbingChange?.(true);
                  setMinimapDrag('right');
                }}
              />
            </div>
            <div
              className="absolute top-0 bottom-0 w-px bg-[var(--accent)] pointer-events-none"
              style={{ left: `${(playheadSec / totalDurationSec) * 100}%` }}
            />
          </div>
          <span className="px-2 text-[10px] font-mono-num text-[var(--text-muted)] shrink-0">
            {viewStartSec.toFixed(1)}–{viewEndSec.toFixed(1)}s / {totalDurationSec.toFixed(1)}s
          </span>
        </div>
      )}

      {/* Main Canvas Row: Y-Axis + WebGL2 + Colorbar */}
      <div className="flex-1 min-h-0 flex relative overflow-hidden">
        {/* Y-Axis Ticks */}
        <div className="w-11 shrink-0 border-r border-[var(--border)] bg-[var(--bg-surface)] relative">
          {yTicks.map((tk, i) => (
            <span
              key={i}
              className="absolute right-1.5 text-[10px] font-mono-num text-[var(--text-muted)] -translate-y-1/2 pointer-events-none"
              style={{ top: `${Math.max(5, Math.min(95, tk.fracTop * 100))}%` }}
            >
              {tk.label}
            </span>
          ))}
        </div>

        {/* WebGL2 Canvas + Interactive Overlays */}
        <div
          ref={overlayRef}
          className="flex-1 min-w-0 relative overflow-hidden cursor-crosshair"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHover(null)}
          onMouseDown={handleMouseDown}
          onMouseUp={handleMouseUp}
          onDoubleClick={(e) => {
            if (traceMode && onFinishTrace) {
              e.stopPropagation();
              onFinishTrace();
            }
          }}
          onContextMenu={(e) => {
            e.preventDefault();
            const rect = e.currentTarget.getBoundingClientRect();
            const hitSel = findSelectionAtPoint(
              e.clientX - rect.left,
              e.clientY - rect.top,
              rect.width,
              rect.height,
            );
            if (hitSel) {
              onSelectSelection?.(hitSel.id);
              setCtxMenu({ x: e.clientX, y: e.clientY, selection: hitSel });
            } else {
              setCtxMenu({ x: e.clientX, y: e.clientY });
            }
          }}
        >
          <canvas ref={canvasRef} className="w-full h-full block" />
          <canvas
            ref={boxCanvasRef}
            className="absolute inset-0 w-full h-full pointer-events-none"
          />

          {/* Playhead Line */}
          {playheadPct >= 0 && playheadPct <= 100 && (
            <div
              className="absolute top-0 bottom-0 w-px bg-[var(--accent)] pointer-events-none"
              style={{ left: `${playheadPct}%` }}
            />
          )}

          {/* Theme-Safe Harmonic Overtone Cursor (1x-5x) */}
          {hover && params.harmonics > 0 && yAxisUnit === 'Hz' && (
            <>
              <div
                className="absolute top-0 bottom-0 w-px pointer-events-none"
                style={{ left: hover.x, background: 'var(--accent)', opacity: 0.45 }}
              />
              {Array.from({ length: params.harmonics }, (_, idx) => {
                const mult = idx + 1;
                const fh = hover.f * mult;
                if (fh > fMax) return null;
                const topPct = freqToYNormFromTop(fh) * 100;
                return (
                  <div
                    key={mult}
                    className="absolute left-0 right-0 border-t border-dashed pointer-events-none"
                    style={{ top: `${topPct}%`, borderColor: 'var(--accent)', opacity: 0.75 }}
                  >
                    <span className="absolute right-1.5 -top-3.5 text-[9px] font-mono-num text-[var(--text-primary)] bg-[var(--bg-surface)]/90 border border-[var(--border)] px-1 rounded-xs">
                      {mult}x · {formatFreq(fh)}
                    </span>
                  </div>
                );
              })}
            </>
          )}

          {/* Active Drag Selection Box + Live Δt | Δf Callout */}
          {dragBox && (
            <div
              className="absolute border border-[var(--accent)] bg-[var(--accent-soft)] pointer-events-none"
              style={{
                left: Math.min(dragBox.x0, dragBox.x1),
                top: Math.min(dragBox.y0, dragBox.y1),
                width: Math.abs(dragBox.x1 - dragBox.x0),
                height: Math.abs(dragBox.y1 - dragBox.y0),
              }}
            >
              {(() => {
                const w = canvasRef.current?.clientWidth || 1;
                const h = canvasRef.current?.clientHeight || 1;
                const dtMs = Math.abs((dragBox.x1 - dragBox.x0) / w) * (viewEndSec - viewStartSec) * 1000;
                const fA = yNormToFreq(1 - Math.min(dragBox.y0, dragBox.y1) / h);
                const fB = yNormToFreq(1 - Math.max(dragBox.y0, dragBox.y1) / h);
                const dfHz = Math.abs(fA - fB);
                return (
                  <div className="absolute -top-6 left-0 px-1.5 py-0.5 rounded-xs bg-[var(--bg-surface)] border border-[var(--border-strong)] text-[10px] font-mono-num text-[var(--text-primary)] whitespace-nowrap shadow-sm">
                    Δt {dtMs.toFixed(1)} ms | Δf {dfHz.toFixed(0)} {yAxisUnit} (Esc to cancel)
                  </div>
                );
              })()}
            </div>
          )}

          {/* Live Cursor Readout Pill */}
          {hover && !dragBox && (
            <div className="absolute top-2 left-2 px-2 py-0.5 rounded-sm bg-[var(--bg-surface)]/95 border border-[var(--border)] text-[11px] font-mono-num text-[var(--text-secondary)] pointer-events-none">
              {hover.t.toFixed(3)} s · {formatFreq(hover.f)} · {hover.db.toFixed(1)} dB
            </div>
          )}

          {/* Live f0 / HNR Summary Badge */}
          {pitchContour && yAxisUnit === 'Hz' && (
            <div className="absolute top-2 right-2 px-2 py-0.5 rounded-sm bg-[var(--bg-surface)]/95 border border-[#22d3ee]/50 text-[10.5px] font-mono-num text-[var(--text-primary)] pointer-events-none flex items-center gap-2">
              <span className="inline-block w-2 h-2 rounded-full bg-[#22d3ee]" />
              <span>f₀ med {pitchContour.median_f0_hz.toFixed(0)} Hz</span>
              <span className="text-[var(--text-muted)]">·</span>
              <span>HNR {pitchContour.mean_hnr_db.toFixed(1)} dB</span>
            </div>
          )}

          {/* Trace Mode Hint Pill */}
          {traceMode && yAxisUnit === 'Hz' && (
            <div className="absolute bottom-2 left-2 px-2 py-0.5 rounded-sm bg-[var(--bg-surface)]/95 border border-[var(--warn)]/60 text-[10.5px] font-mono-num text-[var(--warn)] pointer-events-none">
              Trace Mode: click whistle contour points ({tracedPoints.length} pts) · double-click to analyze
            </div>
          )}
        </div>

        {/* Interactive Colorbar with Draggable Min/Max Handles */}
        {showColorbar && (
          <div className="w-12 shrink-0 border-l border-[var(--border)] bg-[var(--bg-surface)] flex flex-col items-center py-2 px-1">
            <span className="text-[9px] font-mono-num text-[var(--text-muted)] mb-1">
              {params.maxDb.toFixed(0)}
            </span>
            <div
              ref={colorbarRef}
              className="flex-1 w-3.5 rounded-xs border border-[var(--border-strong)] relative"
              style={{ background: colorbarGradient }}
              title="Drag handles to adjust Min/Max dB on GPU (0 FFT recompute)"
            >
              <button
                type="button"
                onMouseDown={(e) => {
                  e.stopPropagation();
                  dragBarBoundsRef.current = { min: barMinDb, max: barMaxDb };
                  setDraggingHandle('max');
                }}
                className="absolute -left-1.5 w-6 h-2 rounded-xs bg-[var(--text-primary)] border border-[var(--bg-app)] cursor-ns-resize"
                style={{ top: `${Math.max(0, Math.min(94, maxHandleTopPct))}%` }}
                aria-label="Drag Max dB Handle"
              />
              <button
                type="button"
                onMouseDown={(e) => {
                  e.stopPropagation();
                  dragBarBoundsRef.current = { min: barMinDb, max: barMaxDb };
                  setDraggingHandle('min');
                }}
                className="absolute -left-1.5 w-6 h-2 rounded-xs bg-[var(--accent)] border border-[var(--bg-app)] cursor-ns-resize"
                style={{ top: `${Math.max(4, Math.min(98, minHandleTopPct))}%` }}
                aria-label="Drag Min dB Handle"
              />
            </div>
            <span className="text-[9px] font-mono-num text-[var(--text-muted)] mt-1">
              {params.minDb.toFixed(0)}
            </span>
          </div>
        )}
      </div>

      {/* Pixel-Exact X-Axis Ticks aligned directly beneath WebGL Canvas (Click-to-Seek!) */}
      <div className="h-5 shrink-0 border-t border-[var(--border)] bg-[var(--bg-surface)] flex items-center">
        <div className="w-11 shrink-0" />
        <div
          className="flex-1 min-w-0 relative h-full cursor-pointer hover:bg-[var(--bg-hover)]/60 transition-colors"
          title="Click time ruler to seek"
          onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
            onSeek(viewStartSec + frac * (viewEndSec - viewStartSec));
          }}
        >
          {xTicks.map((tk, i) => (
            <span
              key={i}
              className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 text-[10px] font-mono-num text-[var(--text-muted)] pointer-events-none"
              style={{ left: `${Math.max(3, Math.min(97, tk.frac * 100))}%` }}
            >
              {tk.label}
            </span>
          ))}
        </div>
        {showColorbar && <div className="w-12 shrink-0" />}
      </div>

      {/* Right-Click Context Menu (Spectrogram & Selection-Aware) */}
      {ctxMenu && (
        <div
          className="fixed z-50 w-56 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-xl py-1 text-[12px]"
          style={{
            left: Math.min(window.innerWidth - 230, ctxMenu.x),
            top: Math.min(window.innerHeight - 280, ctxMenu.y),
          }}
          onClick={(e) => e.stopPropagation()}
        >
          {ctxMenu.selection && (
            <>
              <div className="px-3 py-1 text-[10px] uppercase font-mono-num text-[var(--accent)] truncate">
                Selection: {ctxMenu.selection.species !== 'Unassigned' ? ctxMenu.selection.species : ctxMenu.selection.label}
              </div>
              {onPlaySelection && (
                <button
                  type="button"
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
                  onClick={() => {
                    onPlaySelection(ctxMenu.selection!);
                    setCtxMenu(null);
                  }}
                >
                  <Play className="w-3.5 h-3.5 text-[var(--accent)]" />
                  Play Selection
                </button>
              )}
              {onTriageSelection && (
                <>
                  <button
                    type="button"
                    className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--ok)]"
                    onClick={() => {
                      onTriageSelection(ctxMenu.selection!.id, 'accepted');
                      setCtxMenu(null);
                    }}
                  >
                    <Check className="w-3.5 h-3.5" />
                    Confirm Selection (Y)
                  </button>
                  <button
                    type="button"
                    className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--err)]"
                    onClick={() => {
                      onTriageSelection(ctxMenu.selection!.id, 'rejected');
                      setCtxMenu(null);
                    }}
                  >
                    <X className="w-3.5 h-3.5" />
                    Reject Selection (N)
                  </button>
                </>
              )}
              {onDeleteSelection && (
                <button
                  type="button"
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--err)]"
                  onClick={() => {
                    onDeleteSelection(ctxMenu.selection!.id);
                    setCtxMenu(null);
                  }}
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Delete Selection (Del)
                </button>
              )}
              <div className="my-1 border-t border-[var(--border)]" />
            </>
          )}
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              onChangeViewRange(0, totalDurationSec);
              setCtxMenu(null);
            }}
          >
            <RotateCcw className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            Reset Full Time View
          </button>
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              const mid = (viewStartSec + viewEndSec) / 2;
              const half = Math.max(0.25, (viewEndSec - viewStartSec) * 0.25);
              onChangeViewRange(Math.max(0, mid - half), Math.min(totalDurationSec, mid + half));
              setCtxMenu(null);
            }}
          >
            <ZoomIn className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            Zoom In 2×
          </button>
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              onChangeParams({ harmonics: params.harmonics > 0 ? 0 : 4 });
              setCtxMenu(null);
            }}
          >
            <Waves className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            {params.harmonics > 0 ? 'Disable' : 'Enable'} Harmonic Cursor (1x–4x)
          </button>
          {onRunQuickDetector && (
            <button
              type="button"
              className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
              onClick={() => {
                onRunQuickDetector();
                setCtxMenu(null);
              }}
            >
              <Sparkles className="w-3.5 h-3.5 text-[var(--accent)]" />
              Run Active Detector
            </button>
          )}
          <div className="my-1 border-t border-[var(--border)]" />
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              if (canvasRef.current && tile) {
                exportPublicationFigure(canvasRef.current, tile, params, title, 'png');
              }
              setCtxMenu(null);
            }}
          >
            <Download className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            Export 300-DPI Figure (PNG)
          </button>
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              if (canvasRef.current && tile) {
                exportPublicationFigure(canvasRef.current, tile, params, title, 'svg');
              }
              setCtxMenu(null);
            }}
          >
            <Download className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            Export Vector Figure (SVG)
          </button>
        </div>
      )}
    </div>
  );
};
