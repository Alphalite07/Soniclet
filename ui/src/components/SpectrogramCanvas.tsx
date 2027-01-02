import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  Microscope,
  Play,
  Repeat,
  RotateCcw,
  Sparkles,
  SunMedium,
  Trash2,
  Waves,
  X,
  ZoomIn,
} from 'lucide-react';
import type {
  DetectorHit,
  DspParams,
  GroundTruthEvent,
  OverlayDisplayMode,
  PitchContourResult,
  ProgressEventPayload,
  SegmentationScanResult,
  SelectionRow,
  SpectrogramTile,
  TrackedContourOverlay,
  VetoedCandidate,
  WorkspaceTool,
} from '../types/soniclet';
import {
  computeAutoDbRange,
  exportPublicationFigure,
  sampleColormapRgb,
  type SpectrogramRenderUniforms,
  SpectrogramWebGL,
} from '../webgl/SpectrogramWebGL';

interface SpectrogramCanvasProps {
  tile: SpectrogramTile | null;
  underlayTile?: SpectrogramTile | null;
  altTile?: SpectrogramTile | null;
  splitX?: number;
  onChangeSplitX?: (x: number) => void;
  altLabel?: string;
  params: DspParams;
  totalDurationSec: number;
  viewStartSec: number;
  viewEndSec: number;
  detailViewportRange?: [number, number];
  freqMinHz?: number;
  freqMaxHz?: number;
  activeTool?: WorkspaceTool;
  playheadSec: number;
  selections: SelectionRow[];
  selectedRowId?: string | null;
  hits: DetectorHit[];
  contours?: TrackedContourOverlay[];
  vetoedCandidates?: VetoedCandidate[];
  groundTruth?: GroundTruthEvent[];
  diffStatusByHitId?: Record<string, 'tp' | 'fp'>;
  matchedGtIndices?: Set<number>;
  densityHistogram?: number[];
  segmentationMask?: SegmentationScanResult | null;
  title: string;
  showMinimap?: boolean;
  showColorbar?: boolean;
  showOverlays?: boolean;
  overlayMode?: OverlayDisplayMode;
  overlayOpacity?: number;
  activeProgress?: ProgressEventPayload | null;
  compact?: boolean;
  yAxisUnit?: 'Hz' | 'ms';
  yAxisScale?: 'linear' | 'log' | 'mel';
  dbUnitLabel?: string;
  pitchContour?: PitchContourResult | null;
  traceMode?: boolean;
  tracedPoints?: [number, number][];
  onAddTracePoint?: (pt: [number, number]) => void;
  onFinishTrace?: () => void;
  onChangeParams: (patch: Partial<DspParams>) => void;
  onChangeViewRange: (start: number, end: number) => void;
  onChangeFreqRange?: (fMinHz: number, fMaxHz: number) => void;
  onAutoDb?: () => void;
  onScrubbingChange?: (scrubbing: boolean) => void;
  onSeek: (sec: number) => void;
  onAddSelection: (sel: Omit<SelectionRow, 'id'>) => void;
  onSelectSelection?: (id: string) => void;
  onTriageSelection?: (id: string, status: 'accepted' | 'rejected') => void;
  onDeleteSelection?: (id: string) => void;
  onPlaySelection?: (sel: SelectionRow) => void;
  onPlaySelectionLoop?: (sel: SelectionRow) => void;
  onRunQuickDetector?: () => void;
  onInspectDetection?: (target: {
    tStart: number;
    tEnd: number;
    fLow: number;
    fHigh: number;
    label: string;
    detector?: string;
    snrDb?: number;
    selectionId?: string;
  }) => void;
}

export const SpectrogramCanvas: React.FC<SpectrogramCanvasProps> = ({
  tile,
  underlayTile = null,
  altTile = null,
  splitX,
  onChangeSplitX,
  altLabel = '4-Stage WMD',
  params,
  totalDurationSec,
  viewStartSec,
  viewEndSec,
  detailViewportRange,
  freqMinHz,
  freqMaxHz,
  activeTool = 'select',
  playheadSec,
  selections,
  selectedRowId,
  hits,
  contours,
  vetoedCandidates,
  groundTruth,
  diffStatusByHitId,
  matchedGtIndices,
  densityHistogram,
  segmentationMask = null,
  title,
  showMinimap = true,
  showColorbar = true,
  showOverlays = true,
  overlayMode = 'auto',
  overlayOpacity = 0.85,
  activeProgress = null,
  compact = false,
  yAxisUnit = 'Hz',
  yAxisScale,
  dbUnitLabel = 'dBFS',
  pitchContour = null,
  traceMode = false,
  tracedPoints = [],
  onAddTracePoint,
  onFinishTrace,
  onChangeParams,
  onChangeViewRange,
  onChangeFreqRange,
  onAutoDb,
  onScrubbingChange,
  onSeek,
  onAddSelection,
  onSelectSelection,
  onTriageSelection,
  onDeleteSelection,
  onPlaySelection,
  onPlaySelectionLoop,
  onRunQuickDetector,
  onInspectDetection,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const boxCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayRef = useRef<HTMLDivElement | null>(null);
  const yAxisRef = useRef<HTMLDivElement | null>(null);
  const rendererRef = useRef<SpectrogramWebGL | null>(null);
  const colorbarRef = useRef<HTMLDivElement | null>(null);
  const minimapTrackRef = useRef<HTMLDivElement | null>(null);
  const minimapCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [hover, setHover] = useState<{ x: number; y: number; t: number; f: number; db: number } | null>(null);
  const [dragBox, setDragBox] = useState<{
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    mode: 'select' | 'zoom';
  } | null>(null);
  const [isPanning, setIsPanning] = useState(false);
  const [yAxisDrag, setYAxisDrag] = useState<{ y0: number; y1: number } | null>(null);
  const [ctxMenu, setCtxMenu] = useState<{
    x: number;
    y: number;
    t: number;
    f: number;
    selection?: SelectionRow;
    hit?: DetectorHit;
  } | null>(null);
  const [draggingHandle, setDraggingHandle] = useState<'min' | 'max' | null>(null);
  const [minimapDrag, setMinimapDrag] = useState<'move' | 'left' | 'right' | null>(null);
  const [draggingSplit, setDraggingSplit] = useState(false);

  const minimapGrabOffsetRef = useRef<number>(0);
  const dragBarBoundsRef = useRef<{ min: number; max: number } | null>(null);
  const dragBoxRef = useRef<typeof dragBox>(null);
  dragBoxRef.current = dragBox;
  const yAxisDragRef = useRef<{ y0: number; y1: number } | null>(null);
  yAxisDragRef.current = yAxisDrag;
  const panStartRef = useRef<{
    clientX: number;
    clientY: number;
    viewStart: number;
    viewEnd: number;
    fMin: number;
    fMax: number;
    rectW: number;
    rectH: number;
  } | null>(null);

  const isTraceActive = traceMode || activeTool === 'trace';
  const effectiveTool: WorkspaceTool = isTraceActive ? 'trace' : activeTool;

  // Dynamic colorbar scale accommodating both uncalibrated dBFS (-140..40) and calibrated ISO 18405 SPL (up to +160)
  const barMinDb = useMemo(() => Math.min(-120, Math.floor((params.minDb - 20) / 10) * 10), [params.minDb]);
  const barMaxDb = useMemo(() => Math.max(40, Math.ceil((params.maxDb + 20) / 10) * 10), [params.maxDb]);
  const activeBarMinDb = dragBarBoundsRef.current?.min ?? barMinDb;
  const activeBarMaxDb = dragBarBoundsRef.current?.max ?? barMaxDb;
  const barSpanDb = Math.max(40, activeBarMaxDb - activeBarMinDb);

  const fullFMin = tile?.fMin ?? 0;
  const fullFMax = tile?.fMax ?? 24000;
  const activeFMin =
    yAxisUnit === 'Hz' && freqMinHz !== undefined
      ? Math.max(fullFMin, Math.min(fullFMax - 10, freqMinHz))
      : fullFMin;
  const activeFMax =
    yAxisUnit === 'Hz' && freqMaxHz !== undefined
      ? Math.max(activeFMin + 10, Math.min(fullFMax, freqMaxHz))
      : fullFMax;
  const freqSpanFull = Math.max(1, fullFMax - fullFMin);
  const freqMinNorm = (activeFMin - fullFMin) / freqSpanFull;
  const freqMaxNorm = (activeFMax - fullFMin) / freqSpanFull;
  const isFreqZoomed = yAxisUnit === 'Hz' && (freqMinNorm > 0.002 || freqMaxNorm < 0.998);

  const uvScaleX = tile
    ? (viewEndSec - viewStartSec) / Math.max(1e-6, tile.tEnd - tile.tStart)
    : 1;
  const uvOffsetX = tile
    ? (viewStartSec - tile.tStart) / Math.max(1e-6, tile.tEnd - tile.tStart)
    : 0;
  const underlayUvScaleX = underlayTile
    ? (viewEndSec - viewStartSec) / Math.max(1e-6, underlayTile.tEnd - underlayTile.tStart)
    : 1;
  const underlayUvOffsetX = underlayTile
    ? (viewStartSec - underlayTile.tStart) / Math.max(1e-6, underlayTile.tEnd - underlayTile.tStart)
    : 0;
  const altUvScaleX = altTile
    ? (viewEndSec - viewStartSec) / Math.max(1e-6, altTile.tEnd - altTile.tStart)
    : uvScaleX;
  const altUvOffsetX = altTile
    ? (viewStartSec - altTile.tStart) / Math.max(1e-6, altTile.tEnd - altTile.tStart)
    : uvOffsetX;

  const activeSplitX =
    altTile && splitX !== undefined && Number.isFinite(splitX) && splitX >= 0
      ? Math.max(0.02, Math.min(0.98, splitX))
      : -1;

  // Compute independent display dB range ONCE per altTile (0 IPC, 0 texImage2D on split drag!)
  const altDbRange = useMemo(() => {
    if (!altTile || altTile.data.length === 0) return null;
    return computeAutoDbRange(altTile, 0, 1, 0, 1);
  }, [altTile]);

  const texYScale: 'linear' | 'mel' | 'log' =
    yAxisUnit === 'ms' ? 'linear' : yAxisScale === 'mel' ? 'mel' : yAxisScale === 'log' ? 'log' : 'linear';
  const effectiveYScale: 'linear' | 'mel' | 'log' =
    yAxisUnit === 'ms'
      ? 'linear'
      : texYScale === 'log' || params.logFreq
        ? 'log'
        : texYScale === 'mel'
          ? 'mel'
          : 'linear';

  const uniformsRef = useRef<SpectrogramRenderUniforms>({
    minDb: params.minDb,
    maxDb: params.maxDb,
    altMinDb: altDbRange?.minDb,
    altMaxDb: altDbRange?.maxDb,
    brightness: params.brightness,
    contrast: params.contrast,
    colormap: params.colormap,
    logFreq: params.logFreq,
    texYScale,
    uvOffset: [uvOffsetX, 0],
    uvScale: [uvScaleX, 1],
    underlayUvOffset: [underlayUvOffsetX, 0],
    underlayUvScale: [underlayUvScaleX, 1],
    altUvOffset: [altUvOffsetX, 0],
    altUvScale: [altUvScaleX, 1],
    freqMinNorm,
    freqMaxNorm,
    splitX: activeSplitX,
  });
  uniformsRef.current = {
    minDb: params.minDb,
    maxDb: params.maxDb,
    altMinDb: altDbRange?.minDb,
    altMaxDb: altDbRange?.maxDb,
    brightness: params.brightness,
    contrast: params.contrast,
    colormap: params.colormap,
    logFreq: params.logFreq,
    texYScale,
    uvOffset: [uvOffsetX, 0],
    uvScale: [uvScaleX, 1],
    underlayUvOffset: [underlayUvOffsetX, 0],
    underlayUvScale: [underlayUvScaleX, 1],
    altUvOffset: [altUvOffsetX, 0],
    altUvScale: [altUvScaleX, 1],
    freqMinNorm,
    freqMaxNorm,
    splitX: activeSplitX,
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

  // Upload secondary LTSA underlay texture ONCE per file/LTSA change (0 texUploadCount increment!)
  useEffect(() => {
    if (rendererRef.current) {
      rendererRef.current.uploadUnderlayTile(underlayTile ?? null);
    }
  }, [underlayTile]);

  // Upload alternate Split-Curtain tile ONLY when altTile reference changes (0 texUploadCount on split drag!)
  useEffect(() => {
    if (rendererRef.current) {
      rendererRef.current.uploadAltTile(altTile ?? null);
    }
  }, [altTile]);

  // Pure-GPU uniform render (instant 120 FPS UV pan/zoom preview + GPU frequency zoom + Split Curtain + zero-upload sliders)
  useEffect(() => {
    if (tile && rendererRef.current) {
      rendererRef.current.render(uniformsRef.current);
    }
  }, [
    tile,
    underlayTile,
    altTile,
    activeSplitX,
    viewStartSec,
    viewEndSec,
    freqMinNorm,
    freqMaxNorm,
    params.minDb,
    params.maxDb,
    params.brightness,
    params.contrast,
    params.colormap,
    params.logFreq,
    texYScale,
  ]);

  // Draggable GPU Split Curtain handle (0 IPC, 0 texImage2D uploads!)
  useEffect(() => {
    if (!draggingSplit || !onChangeSplitX) return;
    const onMove = (ev: MouseEvent) => {
      const el = overlayRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const frac = Math.max(0.02, Math.min(0.98, (ev.clientX - rect.left) / Math.max(1, rect.width)));
      onChangeSplitX(frac);
    };
    const onUp = () => setDraggingSplit(false);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [draggingSplit, onChangeSplitX]);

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

  const hzToMel = (f: number) => 2595 * Math.log10(1 + Math.max(0, f) / 700);
  const melToHz = (m: number) => 700 * (Math.pow(10, m / 2595) - 1);

  const yNormToFreq = useCallback(
    (yNormFromBottom: number): number => {
      const yClamped = Math.max(0, Math.min(1, yNormFromBottom));
      if (effectiveYScale === 'log' && yAxisUnit === 'Hz') {
        const lo = Math.max(10, activeFMin);
        const hi = Math.max(lo + 10, activeFMax);
        return lo * Math.pow(hi / lo, yClamped);
      }
      if (effectiveYScale === 'mel' && yAxisUnit === 'Hz') {
        const mLo = hzToMel(activeFMin);
        const mHi = hzToMel(activeFMax);
        return melToHz(mLo + yClamped * (mHi - mLo));
      }
      return activeFMin + yClamped * (activeFMax - activeFMin);
    },
    [effectiveYScale, yAxisUnit, activeFMin, activeFMax],
  );

  const freqToYNormFromTop = useCallback(
    (freq: number): number => {
      if (effectiveYScale === 'log' && yAxisUnit === 'Hz') {
        const lo = Math.max(10, activeFMin);
        const hi = Math.max(lo + 10, activeFMax);
        const clamped = Math.max(lo, Math.min(hi, freq));
        const ratio = Math.log(clamped / lo) / Math.log(hi / lo);
        return 1 - Math.max(0, Math.min(1, ratio));
      }
      if (effectiveYScale === 'mel' && yAxisUnit === 'Hz') {
        const mLo = hzToMel(activeFMin);
        const mHi = hzToMel(activeFMax);
        const clamped = Math.max(activeFMin, Math.min(activeFMax, freq));
        const ratio = (hzToMel(clamped) - mLo) / Math.max(1e-6, mHi - mLo);
        return 1 - Math.max(0, Math.min(1, ratio));
      }
      const ratio = (freq - activeFMin) / Math.max(1, activeFMax - activeFMin);
      return 1 - Math.max(0, Math.min(1, ratio));
    },
    [effectiveYScale, yAxisUnit, activeFMin, activeFMax],
  );

  const triggerAutoDb = useCallback(() => {
    if (onAutoDb) {
      onAutoDb();
      return;
    }
    if (!tile) return;
    const tSpan = Math.max(1e-6, tile.tEnd - tile.tStart);
    const tMinN = Math.max(0, Math.min(0.999, (viewStartSec - tile.tStart) / tSpan));
    const tMaxN = Math.max(tMinN + 0.001, Math.min(1, (viewEndSec - tile.tStart) / tSpan));
    const { minDb, maxDb } = computeAutoDbRange(tile, freqMinNorm, freqMaxNorm, tMinN, tMaxN);
    onChangeParams({ minDb, maxDb });
  }, [onAutoDb, tile, freqMinNorm, freqMaxNorm, viewStartSec, viewEndSec, onChangeParams]);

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
    const useUnderlay =
      Boolean(underlayTile) &&
      (!tile || t < tile.tStart || t > tile.tEnd);
    const sampleTile = useUnderlay ? underlayTile : tile;
    if (sampleTile && sampleTile.cols > 0 && sampleTile.rows > 0) {
      const col = Math.min(
        sampleTile.cols - 1,
        Math.max(
          0,
          Math.floor(
            ((t - sampleTile.tStart) / Math.max(1e-6, sampleTile.tEnd - sampleTile.tStart)) *
              sampleTile.cols,
          ),
        ),
      );
      const sFMin = sampleTile.fMin;
      const sFMax = sampleTile.fMax;
      let rowNorm: number;
      if (!useUnderlay && texYScale === 'mel') {
        const mMin = hzToMel(sFMin);
        const mMax = hzToMel(sFMax);
        rowNorm = (hzToMel(f) - mMin) / Math.max(1e-6, mMax - mMin);
      } else if (!useUnderlay && texYScale === 'log') {
        const fLoT = Math.max(1, sFMin);
        const fHiT = Math.max(fLoT + 1, sFMax);
        rowNorm = Math.log(Math.max(fLoT, f) / fLoT) / Math.max(1e-6, Math.log(fHiT / fLoT));
      } else {
        rowNorm = (f - sFMin) / Math.max(1, sFMax - sFMin);
      }
      const row = Math.min(
        sampleTile.rows - 1,
        Math.max(0, Math.round(rowNorm * Math.max(1, sampleTile.rows - 1))),
      );
      db = sampleTile.data[row * sampleTile.cols + col] ?? params.minDb;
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

  const findHitAtPoint = useCallback(
    (xPx: number, yPx: number, rectW: number, rectH: number): DetectorHit | null => {
      if (!showOverlays || rectW <= 0 || rectH <= 0 || hits.length === 0) return null;
      const spanT = Math.max(1e-6, viewEndSec - viewStartSec);
      for (let i = hits.length - 1; i >= 0; i--) {
        const h = hits[i];
        const x0 = ((h.tStart - viewStartSec) / spanT) * rectW;
        const x1 = Math.max(x0 + 8, ((h.tEnd - viewStartSec) / spanT) * rectW);
        if (xPx < x0 - 4 || xPx > x1 + 4) continue;
        const y0 = freqToYNormFromTop(h.fHigh) * rectH;
        const y1 = Math.max(y0 + 8, freqToYNormFromTop(h.fLow) * rectH);
        if (yPx >= y0 - 4 && yPx <= y1 + 4) return h;
      }
      return null;
    },
    [showOverlays, hits, viewStartSec, viewEndSec, freqToYNormFromTop],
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

    const spanT = Math.max(1e-6, viewEndSec - viewStartSec);

    // Triton Panel 1 LTSA Detail Viewport Bracket (always visible regardless of detection overlays toggle)
    if (detailViewportRange) {
      const [dStart, dEnd] = detailViewportRange;
      if (dEnd >= viewStartSec && dStart <= viewEndSec) {
        const x0 = Math.max(0, ((dStart - viewStartSec) / spanT) * w);
        const x1 = Math.min(w, ((dEnd - viewStartSec) / spanT) * w);
        const bw = Math.max(3 * dpr, x1 - x0);
        const cap = Math.min(8 * dpr, bw * 0.45);
        ctx.save();
        ctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
        ctx.fillRect(x0, 0, bw, h);
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 1.5 * dpr;
        ctx.beginPath();
        // Left & right vertical edges
        ctx.moveTo(x0, 0);
        ctx.lineTo(x0, h);
        ctx.moveTo(x0 + bw, 0);
        ctx.lineTo(x0 + bw, h);
        // Top tick caps
        ctx.moveTo(x0, 1 * dpr);
        ctx.lineTo(x0 + cap, 1 * dpr);
        ctx.moveTo(x0 + bw - cap, 1 * dpr);
        ctx.lineTo(x0 + bw, 1 * dpr);
        // Bottom tick caps
        ctx.moveTo(x0, h - 1 * dpr);
        ctx.lineTo(x0 + cap, h - 1 * dpr);
        ctx.moveTo(x0 + bw - cap, h - 1 * dpr);
        ctx.lineTo(x0 + bw, h - 1 * dpr);
        ctx.stroke();
        ctx.restore();
      }
    }

    if (!showOverlays) return;

    const cs = getComputedStyle(document.documentElement);
    const colAccent = cs.getPropertyValue('--accent').trim() || '#38bdf8';
    const colOk = cs.getPropertyValue('--ok').trim() || '#22c55e';
    const colErr = cs.getPropertyValue('--err').trim() || '#ef4444';
    const colWarn = cs.getPropertyValue('--warn').trim() || '#f59e0b';
    const colSurface = cs.getPropertyValue('--bg-surface').trim() || '#0f172a';

    // Draw YAWN 2D Segmentation Mask Overlay (emerald probability heatmap)
    if (
      segmentationMask &&
      yAxisUnit === 'Hz' &&
      segmentationMask.mask_cols > 0 &&
      segmentationMask.mask_rows > 0 &&
      segmentationMask.mask_probs.length >= segmentationMask.mask_cols * segmentationMask.mask_rows
    ) {
      const mCols = segmentationMask.mask_cols;
      const mRows = segmentationMask.mask_rows;
      const mSpanT = Math.max(1e-6, segmentationMask.t_end - segmentationMask.t_start);
      const mSpanF = Math.max(1, segmentationMask.f_max - segmentationMask.f_min);
      if (segmentationMask.t_end >= viewStartSec && segmentationMask.t_start <= viewEndSec) {
        ctx.save();
        for (let r = 0; r < mRows; r++) {
          const f0 = segmentationMask.f_min + (r / mRows) * mSpanF;
          const f1 = segmentationMask.f_min + ((r + 1) / mRows) * mSpanF;
          if (f1 < activeFMin || f0 > activeFMax) continue;
          const yBot = freqToYNormFromTop(f0) * h;
          const yTop = freqToYNormFromTop(f1) * h;
          const bh = Math.max(1, yBot - yTop);
          const rowOff = r * mCols;
          for (let c = 0; c < mCols; c++) {
            const prob = segmentationMask.mask_probs[rowOff + c];
            if (!Number.isFinite(prob) || prob < 0.15) continue;
            const t0 = segmentationMask.t_start + (c / mCols) * mSpanT;
            const t1 = segmentationMask.t_start + ((c + 1) / mCols) * mSpanT;
            if (t1 < viewStartSec || t0 > viewEndSec) continue;
            const x0 = ((t0 - viewStartSec) / spanT) * w;
            const x1 = ((t1 - viewStartSec) / spanT) * w;
            const bw = Math.max(1, x1 - x0);
            const alpha = Math.min(0.65, Math.max(0.08, prob * 0.65));
            ctx.fillStyle = `rgba(16, 185, 129, ${alpha.toFixed(3)})`;
            ctx.fillRect(x0, yTop, bw + 0.5, bh + 0.5);
          }
        }
        ctx.restore();
      }
    }

    // Draw Ground Truth boxes (dashed emerald when matched TP, dashed amber with FN tag when missed)
    if (groundTruth && groundTruth.length > 0 && yAxisUnit === 'Hz') {
      ctx.save();
      ctx.lineWidth = 1.5 * dpr;
      ctx.setLineDash([5 * dpr, 3 * dpr]);
      ctx.font = `${Math.round(9.5 * dpr)}px "JetBrains Mono", monospace`;
      for (let i = 0; i < groundTruth.length; i++) {
        const gt = groundTruth[i];
        if (gt.end_sec < viewStartSec || gt.start_sec > viewEndSec) continue;
        const matched = matchedGtIndices ? matchedGtIndices.has(i) : false;
        const x = ((gt.start_sec - viewStartSec) / spanT) * w;
        const bw = Math.max(4 * dpr, ((gt.end_sec - gt.start_sec) / spanT) * w);
        const yTop = freqToYNormFromTop(gt.high_freq_hz) * h;
        const yBot = freqToYNormFromTop(gt.low_freq_hz) * h;
        const bh = Math.max(5 * dpr, yBot - yTop);
        ctx.strokeStyle = matched ? colOk : colWarn;
        ctx.strokeRect(x, yTop, bw, bh);
        if (gt.contour && gt.contour.length >= 2) {
          ctx.beginPath();
          let started = false;
          for (let k = 0; k < gt.contour.length; k++) {
            const [ct, cf] = gt.contour[k];
            if (ct < viewStartSec || ct > viewEndSec) continue;
            const cx = ((ct - viewStartSec) / spanT) * w;
            const cy = freqToYNormFromTop(cf) * h;
            if (!started) {
              ctx.moveTo(cx, cy);
              started = true;
            } else {
              ctx.lineTo(cx, cy);
            }
          }
          if (started) ctx.stroke();
        }
        if (!matched) {
          const tag = `FN · ${gt.label}`;
          const tw = ctx.measureText(tag).width + 6 * dpr;
          const th = 12 * dpr;
          const ly = Math.max(th, yTop - 2 * dpr);
          ctx.fillStyle = colSurface;
          ctx.fillRect(x, ly - th, tw, th);
          ctx.fillStyle = colWarn;
          ctx.fillText(tag, x + 3 * dpr, ly - 2.5 * dpr);
        }
      }
      ctx.restore();
    }

    // Draw Vetoed Candidates: ShrimpCavitation as subtle vertical amber impulse pins (never fake 26-30 kHz boxes!)
    if (vetoedCandidates && vetoedCandidates.length > 0 && yAxisUnit === 'Hz') {
      ctx.save();
      ctx.lineWidth = Math.max(1, dpr);
      ctx.font = `${Math.round(9 * dpr)}px "JetBrains Mono", monospace`;
      const showVetoLabels = vetoedCandidates.length <= 24;
      const vetoLabelRects: Array<{ x: number; y: number; w: number; h: number }> = [];
      const bwHalfHz = Math.max(250, (activeFMax - activeFMin) * 0.04);
      for (let i = 0; i < vetoedCandidates.length; i++) {
        const vc = vetoedCandidates[i];
        if (vc.end_sec < viewStartSec || vc.start_sec > viewEndSec) continue;
        const isShrimp = vc.veto_reason === 'shrimp_cavitation';
        if (isShrimp) {
          const xMid = (((vc.start_sec + vc.end_sec) * 0.5 - viewStartSec) / spanT) * w;
          ctx.setLineDash([2 * dpr, 3 * dpr]);
          ctx.strokeStyle = 'rgba(245, 158, 11, 0.42)';
          ctx.beginPath();
          ctx.moveTo(xMid, 0);
          ctx.lineTo(xMid, h - 10 * dpr);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = 'rgba(245, 158, 11, 0.78)';
          ctx.fillText('×', xMid - 2.5 * dpr, h - 2 * dpr);
          continue;
        }
        ctx.setLineDash([2 * dpr, 3 * dpr]);
        const x = ((vc.start_sec - viewStartSec) / spanT) * w;
        const bw = Math.max(4 * dpr, ((vc.end_sec - vc.start_sec) / spanT) * w);
        const fHi = Math.min(activeFMax, vc.peak_freq_hz + bwHalfHz);
        const fLo = Math.max(activeFMin, vc.peak_freq_hz - bwHalfHz);
        const yTop = freqToYNormFromTop(fHi) * h;
        const yBot = freqToYNormFromTop(fLo) * h;
        const bh = Math.max(6 * dpr, yBot - yTop);
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.75)';
        ctx.strokeRect(x, yTop, bw, bh);
        if (showVetoLabels) {
          const shortReason =
            vc.veto_reason === 'echo_lockout'
              ? 'Veto:Echo'
              : vc.veto_reason === 'clipped'
                ? 'Veto:Clip'
                : vc.veto_reason === 'harmonic_rejected'
                  ? 'Veto:Harmonic'
                  : vc.veto_reason === 'loner_click'
                    ? 'Veto:Loner'
                    : 'Veto';
          const tw = ctx.measureText(shortReason).width + 4 * dpr;
          const th = 11 * dpr;
          const lx = Math.max(0, Math.min(w - tw, x));
          const ly = yTop < th + 4 * dpr ? Math.min(h - th, yTop + 2 * dpr) : yTop - th - 1 * dpr;
          const collides = vetoLabelRects.some(
            (r) =>
              lx < r.x + r.w + 4 * dpr &&
              lx + tw + 4 * dpr > r.x &&
              ly < r.y + r.h + 2 * dpr &&
              ly + th + 2 * dpr > r.y,
          );
          if (!collides) {
            vetoLabelRects.push({ x: lx, y: ly, w: tw, h: th });
            ctx.fillStyle = 'rgba(148, 163, 184, 0.9)';
            ctx.fillText(shortReason, lx + 2 * dpr, ly + th - 2 * dpr);
          }
        }
      }
      ctx.restore();
    }

    const effectiveOverlayMode: OverlayDisplayMode =
      !showOverlays || overlayMode === 'hide' ? 'hide' : overlayMode;
    const isDaylight = document.documentElement.getAttribute('data-theme') === 'daylight';
    const contrastHalo = isDaylight ? 'rgba(255, 255, 255, 0.92)' : 'rgba(7, 10, 15, 0.88)';
    const effAlpha = Math.max(0.15, Math.min(1, overlayOpacity));

    if (effectiveOverlayMode === 'hide') {
      return;
    }

    // Count visible short-duration clicks to activate density-adaptive tick+peakDot rendering in 'auto' mode
    let visibleShortClicks = 0;
    for (let i = 0; i < hits.length; i++) {
      const hit = hits[i];
      if (hit.tEnd >= viewStartSec && hit.tStart <= viewEndSec && hit.tEnd - hit.tStart <= 0.05) {
        visibleShortClicks++;
      }
    }
    for (let i = 0; i < selections.length; i++) {
      const sel = selections[i];
      if (
        sel.endTimeSec >= viewStartSec &&
        sel.beginTimeSec <= viewEndSec &&
        sel.endTimeSec - sel.beginTimeSec <= 0.05
      ) {
        visibleShortClicks++;
      }
    }
    const useTickMode =
      effectiveOverlayMode === 'ticks' ||
      (effectiveOverlayMode === 'auto' && visibleShortClicks > 35);
    const dimBoxesForContours = effectiveOverlayMode === 'contours';

    // Draw detector hits (when yAxisUnit === 'ms' Cepstrogram, draw subtle vertical time guide lines — NEVER Hz boxes!)
    if (hits.length > 0) {
      ctx.save();
      if (yAxisUnit === 'ms') {
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.35)';
        ctx.lineWidth = 1 * dpr;
        ctx.setLineDash([3 * dpr, 3 * dpr]);
        const step = Math.max(1, Math.floor(hits.length / 80));
        for (let i = 0; i < hits.length; i += step) {
          const hit = hits[i];
          if (hit.tEnd < viewStartSec || hit.tStart > viewEndSec) continue;
          const xMid = (((hit.tStart + hit.tEnd) * 0.5 - viewStartSec) / spanT) * w;
          ctx.beginPath();
          ctx.moveTo(xMid, 0);
          ctx.lineTo(xMid, h);
          ctx.stroke();
        }
        ctx.restore();
      } else {
        ctx.globalAlpha = dimBoxesForContours ? 0.25 * effAlpha : effAlpha;
        ctx.lineWidth = Math.max(1.25, 1.25 * dpr);
        for (let i = 0; i < hits.length; i++) {
          const hit = hits[i];
          if (hit.tEnd < viewStartSec || hit.tStart > viewEndSec) continue;
          const diffState = diffStatusByHitId?.[hit.id];
          const col = diffState === 'tp' ? colOk : diffState === 'fp' ? colErr : colWarn;
          const x = ((hit.tStart - viewStartSec) / spanT) * w;
          const bw = Math.max(2 * dpr, ((hit.tEnd - hit.tStart) / spanT) * w);
          const yTop = freqToYNormFromTop(hit.fHigh) * h;
          const yBot = freqToYNormFromTop(hit.fLow) * h;
          const bh = Math.max(3 * dpr, yBot - yTop);
          const isShortClick = hit.tEnd - hit.tStart <= 0.05;
          if (useTickMode && isShortClick) {
            const xMid = (((hit.tStart + hit.tEnd) * 0.5 - viewStartSec) / spanT) * w;
            const pkF = hit.peakFreqHz ?? (hit.fLow + hit.fHigh) * 0.5;
            const yPk = freqToYNormFromTop(pkF) * h;
            ctx.setLineDash([]);
            ctx.strokeStyle = col;
            ctx.globalAlpha = (dimBoxesForContours ? 0.2 : 0.42) * effAlpha;
            ctx.lineWidth = 1.25 * dpr;
            ctx.beginPath();
            ctx.moveTo(xMid, yTop);
            ctx.lineTo(xMid, yBot);
            ctx.stroke();
            ctx.globalAlpha = (dimBoxesForContours ? 0.35 : 0.92) * effAlpha;
            ctx.beginPath();
            ctx.arc(xMid, yPk, 2.8 * dpr, 0, Math.PI * 2);
            ctx.fillStyle = col;
            ctx.fill();
            ctx.strokeStyle = contrastHalo;
            ctx.lineWidth = 1.1 * dpr;
            ctx.stroke();
          } else {
            ctx.strokeStyle = col;
            ctx.setLineDash(diffState ? [] : [4 * dpr, 3 * dpr]);
            ctx.lineWidth = Math.max(1.25, 1.25 * dpr);
            ctx.strokeRect(x, yTop, bw, bh);
          }
        }
        ctx.restore();
      }
    }

    // Draw Exact Rust Tracked Whistle/Contour Polylines (colormap-proof contrast halo + bright core)
    if (contours && contours.length > 0 && yAxisUnit === 'Hz') {
      ctx.save();
      const palette = ['#22d3ee', '#34d399', '#a78bfa', '#f472b6', '#fbbf24'];
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.font = `${Math.round(9.5 * dpr)}px "JetBrains Mono", monospace`;
      for (let cIdx = 0; cIdx < contours.length; cIdx++) {
        const ct = contours[cIdx];
        if (!ct.points_t_f || ct.points_t_f.length < 2) continue;
        const col = palette[cIdx % palette.length];
        ctx.beginPath();
        let started = false;
        let firstX = 0;
        let firstY = 0;
        for (let k = 0; k < ct.points_t_f.length; k++) {
          const [t, f] = ct.points_t_f[k];
          if (t < viewStartSec || t > viewEndSec || !Number.isFinite(f)) continue;
          const x = ((t - viewStartSec) / spanT) * w;
          const y = freqToYNormFromTop(f) * h;
          if (!started) {
            ctx.moveTo(x, y);
            firstX = x;
            firstY = y;
            started = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
        if (started) {
          ctx.strokeStyle = contrastHalo;
          ctx.lineWidth = (dimBoxesForContours ? 4.8 : 4.0) * dpr;
          ctx.stroke();
          ctx.strokeStyle = col;
          ctx.lineWidth = (dimBoxesForContours ? 2.6 : 2.1) * dpr;
          ctx.stroke();
          ctx.fillStyle = colSurface;
          const lbl = ct.train_id != null ? `T${ct.train_id}` : `C${ct.detection_index + 1}`;
          const tw = ctx.measureText(lbl).width + 4 * dpr;
          ctx.fillRect(firstX, Math.max(0, firstY - 12 * dpr), tw, 11 * dpr);
          ctx.fillStyle = col;
          ctx.fillText(lbl, firstX + 2 * dpr, Math.max(9 * dpr, firstY - 3 * dpr));
        }
      }
      ctx.restore();
    }

    // Draw selections with density-adaptive tick+peakDot mode & collision-free label placement
    // (always prioritizing selectedRowId first so zero garbled text label walls can form!)
    const placedLabelRects: Array<{ x: number; y: number; w: number; h: number }> = [];
    const canPlaceLabel = (lx: number, ly: number, lw: number, lh: number): boolean => {
      const pad = 2 * dpr;
      for (let k = 0; k < placedLabelRects.length; k++) {
        const r = placedLabelRects[k];
        if (
          lx < r.x + r.w + pad &&
          lx + lw + pad > r.x &&
          ly < r.y + r.h + pad &&
          ly + lh + pad > r.y
        ) {
          return false;
        }
      }
      placedLabelRects.push({ x: lx, y: ly, w: lw, h: lh });
      return true;
    };

    let visibleCount = 0;
    const orderedSelIndices: number[] = [];
    for (let i = 0; i < selections.length; i++) {
      if (selections[i].endTimeSec >= viewStartSec && selections[i].beginTimeSec <= viewEndSec) {
        visibleCount++;
        if (selections[i].id === selectedRowId) {
          orderedSelIndices.unshift(i);
        } else {
          orderedSelIndices.push(i);
        }
      }
    }
    const drawLabels = !useTickMode && visibleCount <= 48;
    ctx.font = `${Math.round(10 * dpr)}px "JetBrains Mono", monospace`;

    for (let oi = 0; oi < orderedSelIndices.length; oi++) {
      const sel = selections[orderedSelIndices[oi]];
      if (yAxisUnit === 'ms') {
        const xMid = (((sel.beginTimeSec + sel.endTimeSec) * 0.5 - viewStartSec) / spanT) * w;
        ctx.save();
        ctx.strokeStyle = sel.id === selectedRowId ? colAccent : 'rgba(56, 189, 248, 0.35)';
        ctx.lineWidth = (sel.id === selectedRowId ? 1.8 : 1) * dpr;
        ctx.setLineDash(sel.id === selectedRowId ? [] : [3 * dpr, 3 * dpr]);
        ctx.beginPath();
        ctx.moveTo(xMid, 0);
        ctx.lineTo(xMid, h);
        ctx.stroke();
        ctx.restore();
        continue;
      }
      const x = ((sel.beginTimeSec - viewStartSec) / spanT) * w;
      const bw = Math.max(3 * dpr, ((sel.endTimeSec - sel.beginTimeSec) / spanT) * w);
      const yTop = freqToYNormFromTop(sel.highFreqHz) * h;
      const yBot = freqToYNormFromTop(sel.lowFreqHz) * h;
      const bh = Math.max(4 * dpr, yBot - yTop);
      const isSelected = sel.id === selectedRowId;
      const isShortClick = sel.endTimeSec - sel.beginTimeSec <= 0.05;
      const stroke =
        sel.status === 'accepted' ? colOk : sel.status === 'rejected' ? colErr : colAccent;

      ctx.save();
      if (useTickMode && isShortClick && !isSelected) {
        const xMid = (((sel.beginTimeSec + sel.endTimeSec) * 0.5 - viewStartSec) / spanT) * w;
        const pkF = sel.peakFreqHz > 0 ? sel.peakFreqHz : (sel.lowFreqHz + sel.highFreqHz) * 0.5;
        const yPk = freqToYNormFromTop(pkF) * h;
        ctx.globalAlpha = (dimBoxesForContours ? 0.2 : 0.48) * effAlpha;
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.4 * dpr;
        ctx.beginPath();
        ctx.moveTo(xMid, yTop);
        ctx.lineTo(xMid, yBot);
        ctx.stroke();
        ctx.globalAlpha = (dimBoxesForContours ? 0.35 : 0.94) * effAlpha;
        ctx.beginPath();
        ctx.arc(xMid, yPk, 3.0 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = stroke;
        ctx.fill();
        ctx.strokeStyle = contrastHalo;
        ctx.lineWidth = 1.2 * dpr;
        ctx.stroke();
      } else {
        ctx.globalAlpha = isSelected ? 1.0 : (dimBoxesForContours ? 0.25 : 0.92) * effAlpha;
        if (isSelected) {
          ctx.fillStyle = `${colAccent}33`;
          ctx.fillRect(x, yTop, bw, bh);
          ctx.strokeStyle = contrastHalo;
          ctx.lineWidth = 3.6 * dpr;
          ctx.strokeRect(x, yTop, bw, bh);
        }
        ctx.strokeStyle = stroke;
        ctx.lineWidth = (isSelected ? 2 : 1.25) * dpr;
        ctx.strokeRect(x, yTop, bw, bh);
      }

      if (drawLabels || isSelected) {
        const lbl = sel.species !== 'Unassigned' ? sel.species : sel.label;
        const tw = ctx.measureText(lbl).width + 6 * dpr;
        const th = 13 * dpr;
        const lx = Math.max(0, Math.min(w - tw, x));
        const lyTop = yTop < th + 4 * dpr ? Math.min(h - th, yTop + 2 * dpr) : yTop - th - 2 * dpr;
        if (isSelected || canPlaceLabel(lx, lyTop, tw, th)) {
          if (isSelected) placedLabelRects.push({ x: lx, y: lyTop, w: tw, h: th });
          ctx.globalAlpha = 0.95;
          ctx.fillStyle = colSurface;
          ctx.fillRect(lx, lyTop, tw, th);
          ctx.strokeStyle = stroke;
          ctx.lineWidth = 0.8 * dpr;
          ctx.strokeRect(lx, lyTop, tw, th);
          ctx.fillStyle = stroke;
          ctx.fillText(lbl, lx + 3 * dpr, lyTop + th - 3 * dpr);
        }
      }
      ctx.restore();
    }

    // Paint live f0 pitch contour polyline (contrast halo + crisp cyan; break across gaps/octave jumps!)
    if (pitchContour && pitchContour.times_sec.length > 0 && yAxisUnit === 'Hz') {
      ctx.save();
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      let inStroke = false;
      let prevT = -Infinity;
      let prevF0 = 0;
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
        const bigJump =
          inStroke &&
          (t - prevT > 0.08 || Math.max(f0 / Math.max(1e-3, prevF0), prevF0 / Math.max(1e-3, f0)) > 1.35);
        if (!inStroke || bigJump) {
          ctx.moveTo(x, y);
          inStroke = true;
        } else {
          ctx.lineTo(x, y);
        }
        prevT = t;
        prevF0 = f0;
      }
      ctx.strokeStyle = contrastHalo;
      ctx.lineWidth = 4.0 * dpr;
      ctx.stroke();
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 2.0 * dpr;
      ctx.stroke();
      ctx.restore();
    }

    // Paint manual point-click whistle contour trace (contrast halo + amber stroke)
    if (tracedPoints.length > 0 && yAxisUnit === 'Hz') {
      ctx.save();
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      tracedPoints.forEach(([ptT, ptF], idx) => {
        const x = ((ptT - viewStartSec) / spanT) * w;
        const y = freqToYNormFromTop(ptF) * h;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = contrastHalo;
      ctx.lineWidth = 4.2 * dpr;
      ctx.stroke();
      ctx.strokeStyle = colWarn;
      ctx.lineWidth = 2.25 * dpr;
      ctx.stroke();

      for (let i = 0; i < tracedPoints.length; i++) {
        const [ptT, ptF] = tracedPoints[i];
        const x = ((ptT - viewStartSec) / spanT) * w;
        const y = freqToYNormFromTop(ptF) * h;
        ctx.beginPath();
        ctx.arc(x, y, 3.5 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = colWarn;
        ctx.fill();
        ctx.strokeStyle = contrastHalo;
        ctx.lineWidth = 1.4 * dpr;
        ctx.stroke();
      }
      ctx.restore();
    }
  }, [
    showOverlays,
    overlayMode,
    overlayOpacity,
    selections,
    hits,
    contours,
    vetoedCandidates,
    groundTruth,
    diffStatusByHitId,
    matchedGtIndices,
    selectedRowId,
    viewStartSec,
    viewEndSec,
    detailViewportRange?.[0],
    detailViewportRange?.[1],
    freqToYNormFromTop,
    tile?.cols,
    tile?.rows,
    pitchContour,
    tracedPoints,
    segmentationMask,
    activeFMin,
    activeFMax,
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

    let hasDensity = false;
    if (densityHistogram && densityHistogram.length > 0) {
      let maxBin = 0;
      for (let i = 0; i < densityHistogram.length; i++) {
        if (densityHistogram[i] > maxBin) maxBin = densityHistogram[i];
      }
      if (maxBin > 0) {
        hasDensity = true;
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
    if (hits.length > 0 && !hasDensity) {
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
        const isSel = sel.id === selectedRowId;
        // Never paint 20,000 unreviewed auto-detector cyan ticks over the golden density sparkline!
        if (hasDensity && sel.source === 'detector' && sel.status === 'unreviewed' && !isSel) {
          continue;
        }
        const x = (sel.beginTimeSec / totalDurationSec) * w;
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
    (
      box: { x0: number; y0: number; x1: number; y1: number; mode: 'select' | 'zoom' },
      rectW: number,
      rectH: number,
    ) => {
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

        if (box.mode === 'zoom') {
          const minTimeSpan = Math.min(totalDurationSec, 0.05);
          const nextT0 = Math.max(0, Math.min(totalDurationSec - minTimeSpan, t0));
          const nextT1 = Math.min(totalDurationSec, Math.max(nextT0 + minTimeSpan, t1));
          onChangeViewRange(nextT0, nextT1);
          if (yAxisUnit === 'Hz' && onChangeFreqRange) {
            const minFreqSpan = Math.min(fullFMax - fullFMin, 50);
            const nextFLo = Math.max(fullFMin, Math.min(fullFMax - minFreqSpan, fLo));
            const nextFHi = Math.min(fullFMax, Math.max(nextFLo + minFreqSpan, fHi));
            onChangeFreqRange(nextFLo, nextFHi);
          }
          return;
        }

        if (yAxisUnit === 'ms') {
          const validHiHz = freqMaxHz && freqMaxHz > 50 ? Math.round(freqMaxHz) : 4000;
          const validLoHz = freqMaxHz && freqMaxHz > 50 ? 0 : 100;
          onAddSelection({
            beginTimeSec: Number(t0.toFixed(3)),
            endTimeSec: Number(t1.toFixed(3)),
            lowFreqHz: validLoHz,
            highFreqHz: validHiHz,
            peakFreqHz: Math.round((validLoHz + validHiHz) * 0.5),
            deltaTimeMs: Math.max(1, Math.round((t1 - t0) * 1000)),
            deltaFreqHz: Math.max(1, validHiHz - validLoHz),
            snrDb: 0,
            label: 'Manual Selection',
            species: 'Unassigned',
            status: 'unreviewed',
            confidence: 1.0,
            source: 'manual',
            notes: `Quefrency ${fLo.toFixed(2)}–${fHi.toFixed(2)} ms`,
          });
          return;
        }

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
    [
      viewStartSec,
      viewEndSec,
      totalDurationSec,
      fullFMin,
      fullFMax,
      freqMaxHz,
      yAxisUnit,
      yNormToFreq,
      onSeek,
      onAddSelection,
      onChangeViewRange,
      onChangeFreqRange,
      tile,
    ],
  );

  // Pan tool (P): 120 FPS horizontal time + vertical frequency pan
  useEffect(() => {
    if (!isPanning) return;
    const onMove = (ev: MouseEvent) => {
      const st = panStartRef.current;
      if (!st) return;
      const spanT = st.viewEnd - st.viewStart;
      const dxFrac = (ev.clientX - st.clientX) / Math.max(1, st.rectW);
      const nextStart = Math.max(0, Math.min(totalDurationSec - spanT, st.viewStart - dxFrac * spanT));
      onChangeViewRange(nextStart, Math.min(totalDurationSec, nextStart + spanT));

      if (yAxisUnit === 'Hz' && onChangeFreqRange) {
        const spanF = st.fMax - st.fMin;
        if (spanF < fullFMax - fullFMin - 1) {
          const dyFrac = (ev.clientY - st.clientY) / Math.max(1, st.rectH);
          const nextFLo = Math.max(
            fullFMin,
            Math.min(fullFMax - spanF, st.fMin + dyFrac * spanF),
          );
          onChangeFreqRange(nextFLo, Math.min(fullFMax, nextFLo + spanF));
        }
      }
    };
    const onUp = () => {
      panStartRef.current = null;
      setIsPanning(false);
      onScrubbingChange?.(false);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [isPanning, totalDurationSec, fullFMin, fullFMax, yAxisUnit, onChangeViewRange, onChangeFreqRange, onScrubbingChange]);

  // Y-Axis ruler drag-to-zoom frequency band
  const isDraggingYAxis = yAxisDrag !== null;
  useEffect(() => {
    if (!isDraggingYAxis) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        yAxisDragRef.current = null;
        setYAxisDrag(null);
      }
    };
    const onMove = (ev: MouseEvent) => {
      const el = yAxisRef.current;
      const cur = yAxisDragRef.current;
      if (!el || !cur) return;
      const rect = el.getBoundingClientRect();
      const y1 = Math.max(0, Math.min(rect.height, ev.clientY - rect.top));
      const next = { ...cur, y1 };
      yAxisDragRef.current = next;
      setYAxisDrag(next);
    };
    const onUp = (ev: MouseEvent) => {
      const el = yAxisRef.current;
      const cur = yAxisDragRef.current;
      yAxisDragRef.current = null;
      setYAxisDrag(null);
      if (!el || !cur || !onChangeFreqRange) return;
      const rect = el.getBoundingClientRect();
      const h = Math.max(1, rect.height);
      const y1 = Math.max(0, Math.min(h, ev.clientY - rect.top));
      if (Math.abs(y1 - cur.y0) < 6) return;
      const yTop = Math.min(cur.y0, y1) / h;
      const yBot = Math.max(cur.y0, y1) / h;
      const fHi = yNormToFreq(1 - yTop);
      const fLo = yNormToFreq(1 - yBot);
      const minSpan = Math.min(fullFMax - fullFMin, 50);
      const nextLo = Math.max(fullFMin, Math.min(fullFMax - minSpan, fLo));
      const nextHi = Math.min(fullFMax, Math.max(nextLo + minSpan, fHi));
      onChangeFreqRange(nextLo, nextHi);
    };
    window.addEventListener('keydown', onKey);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [isDraggingYAxis, yNormToFreq, fullFMin, fullFMax, onChangeFreqRange]);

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
    if (effectiveTool === 'trace' && onAddTracePoint && yAxisUnit === 'Hz') {
      const xNorm = Math.max(0, Math.min(1, x / Math.max(1, rect.width)));
      const yNormBottom = 1 - Math.max(0, Math.min(1, y / Math.max(1, rect.height)));
      const t = viewStartSec + xNorm * (viewEndSec - viewStartSec);
      const f = yNormToFreq(yNormBottom);
      onAddTracePoint([Number(t.toFixed(4)), Math.round(f)]);
      return;
    }
    if (effectiveTool === 'pan') {
      panStartRef.current = {
        clientX: e.clientX,
        clientY: e.clientY,
        viewStart: viewStartSec,
        viewEnd: viewEndSec,
        fMin: activeFMin,
        fMax: activeFMax,
        rectW: rect.width,
        rectH: rect.height,
      };
      onScrubbingChange?.(true);
      setIsPanning(true);
      return;
    }
    if (effectiveTool === 'zoom') {
      const nextBox = { x0: x, y0: y, x1: x, y1: y, mode: 'zoom' as const };
      dragBoxRef.current = nextBox;
      setDragBox(nextBox);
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
    const nextBox = { x0: x, y0: y, x1: x, y1: y, mode: 'select' as const };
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

  // C3 + Wave 1-2: Wheel Time Zoom, Alt+Wheel GPU Frequency Zoom, Shift+Wheel & Trackpad Horizontal Pan
  const wheelHandlerRef = useRef<(e: WheelEvent) => void>(() => {});
  wheelHandlerRef.current = (e: WheelEvent) => {
    const el = overlayRef.current;
    if (!el) return;
    e.preventDefault();
    const rect = el.getBoundingClientRect();

    // Alt + Scroll Wheel: Pure-GPU Frequency Axis Zoom anchored at cursor frequency (0 IPC, 0 texImage2D)
    if (e.altKey && yAxisUnit === 'Hz' && onChangeFreqRange) {
      const yNormBottom = 1 - Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
      const factor = e.deltaY > 0 ? 1.2 : 0.82;
      const minSpan = Math.min(fullFMax - fullFMin, 50);
      if (params.logFreq) {
        const lo = Math.max(10, activeFMin);
        const hi = Math.max(lo + 10, activeFMax);
        const logLo = Math.log(lo);
        const logHi = Math.log(hi);
        const logSpan = logHi - logLo;
        const logAnchor = logLo + yNormBottom * logSpan;
        const maxLogSpan = Math.log(Math.max(20, fullFMax) / Math.max(10, fullFMin));
        const nextLogSpan = Math.max(0.08, Math.min(maxLogSpan, logSpan * factor));
        let nextLogLo = logAnchor - yNormBottom * nextLogSpan;
        let nextLogHi = nextLogLo + nextLogSpan;
        const minLogBound = Math.log(Math.max(10, fullFMin));
        const maxLogBound = Math.log(Math.max(20, fullFMax));
        if (nextLogLo < minLogBound) {
          nextLogHi += minLogBound - nextLogLo;
          nextLogLo = minLogBound;
        }
        if (nextLogHi > maxLogBound) {
          nextLogLo = Math.max(minLogBound, nextLogLo - (nextLogHi - maxLogBound));
          nextLogHi = maxLogBound;
        }
        const outLo = nextLogLo <= minLogBound + 1e-4 ? fullFMin : Math.exp(nextLogLo);
        const outHi = nextLogHi >= maxLogBound - 1e-4 ? fullFMax : Math.exp(nextLogHi);
        onChangeFreqRange(outLo, Math.max(outLo + minSpan, outHi));
      } else {
        const curSpan = activeFMax - activeFMin;
        const anchorF = activeFMin + yNormBottom * curSpan;
        const nextSpan = Math.max(minSpan, Math.min(fullFMax - fullFMin, curSpan * factor));
        let nextLo = anchorF - yNormBottom * nextSpan;
        let nextHi = nextLo + nextSpan;
        if (nextLo < fullFMin) {
          nextHi += fullFMin - nextLo;
          nextLo = fullFMin;
        }
        if (nextHi > fullFMax) {
          nextLo = Math.max(fullFMin, nextLo - (nextHi - fullFMax));
          nextHi = fullFMax;
        }
        onChangeFreqRange(nextLo, nextHi);
      }
      return;
    }

    const span = viewEndSec - viewStartSec;

    // Shift + Scroll Wheel OR Horizontal Trackpad Gesture: Smooth pan left/right in ANY tool mode
    const isHorizTrackpad = Math.abs(e.deltaX) > Math.abs(e.deltaY) && Math.abs(e.deltaX) > 0;
    if (e.shiftKey || isHorizTrackpad) {
      const delta = isHorizTrackpad ? e.deltaX : e.deltaY;
      const shiftSec = (delta / Math.max(240, rect.width)) * span * 0.7;
      const nextStart = Math.max(0, Math.min(totalDurationSec - span, viewStartSec + shiftSec));
      onChangeViewRange(nextStart, Math.min(totalDurationSec, nextStart + span));
      return;
    }

    // Default Scroll Wheel: Exact cursor-anchored time zoom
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

  const hotspotTimesSec = useMemo(() => {
    if (totalDurationSec <= 0) return [];
    const peaks: number[] = [];
    if (densityHistogram && densityHistogram.length > 0) {
      const bins = densityHistogram.length;
      let maxBin = 0;
      for (let i = 0; i < bins; i++) {
        if (densityHistogram[i] > maxBin) maxBin = densityHistogram[i];
      }
      if (maxBin > 0) {
        const minSepBins = Math.max(2, Math.floor(bins / 40));
        const thresh = Math.max(1, maxBin * 0.2);
        let lastPeak = -minSepBins - 1;
        for (let i = 0; i < bins; i++) {
          const v = densityHistogram[i];
          if (v < thresh) continue;
          const prev = i > 0 ? densityHistogram[i - 1] : 0;
          const next = i + 1 < bins ? densityHistogram[i + 1] : 0;
          if (v >= prev && v >= next && i - lastPeak >= minSepBins) {
            peaks.push(((i + 0.5) / bins) * totalDurationSec);
            lastPeak = i;
          }
        }
      }
    }
    if (peaks.length === 0 && (hits.length > 0 || selections.length > 0)) {
      const times =
        hits.length > 0
          ? hits.map((h) => (h.tStart + h.tEnd) * 0.5)
          : selections.map((s) => (s.beginTimeSec + s.endTimeSec) * 0.5);
      times.sort((a, b) => a - b);
      const minGap = Math.max(0.25, totalDurationSec / 40);
      let lastT = -Infinity;
      for (const t of times) {
        if (t - lastT >= minGap) {
          peaks.push(t);
          lastT = t;
        }
      }
    }
    return peaks;
  }, [densityHistogram, hits, selections, totalDurationSec]);

  const jumpHotspot = useCallback(
    (dir: -1 | 1) => {
      if (hotspotTimesSec.length === 0 || totalDurationSec <= 0) return;
      const mid = (viewStartSec + viewEndSec) * 0.5;
      const eps = Math.max(0.05, (viewEndSec - viewStartSec) * 0.08);
      let target: number;
      if (dir > 0) {
        target = hotspotTimesSec.find((t) => t > mid + eps) ?? hotspotTimesSec[0];
      } else {
        const rev = [...hotspotTimesSec].reverse();
        target = rev.find((t) => t < mid - eps) ?? hotspotTimesSec[hotspotTimesSec.length - 1];
      }
      const span = Math.max(0.25, viewEndSec - viewStartSec);
      const s = Math.max(0, Math.min(totalDurationSec - span, target - span * 0.5));
      onChangeViewRange(s, Math.min(totalDurationSec, s + span));
      onSeek(target);
    },
    [hotspotTimesSec, totalDurationSec, viewStartSec, viewEndSec, onChangeViewRange, onSeek],
  );

  return (
    <div
      className="flex flex-col w-full h-full min-h-0 select-none bg-[var(--canvas-bg)]"
      onClick={() => ctxMenu && setCtxMenu(null)}
    >
      {/* Overview Minimap Scrubber with Heatstrip & Hotspot Jumpers */}
      {showMinimap && totalDurationSec > 0 && (
        <div className="h-6 shrink-0 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center gap-1 pr-1.5">
          <div className="w-11 shrink-0 text-center text-[9px] font-mono-num text-[var(--text-muted)]">
            MAP
          </div>
          <div
            ref={minimapTrackRef}
            className="flex-1 h-3.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] relative cursor-pointer overflow-hidden"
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
              data-testid="map-viewport-thumb"
              className="absolute top-0 bottom-0 bg-[var(--accent-soft)] border-x border-[var(--accent)] cursor-grab active:cursor-grabbing"
              style={{
                left: `${(viewStartSec / totalDurationSec) * 100}%`,
                width: `${((viewEndSec - viewStartSec) / totalDurationSec) * 100}%`,
                minWidth: '5px',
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
          <div className="flex items-center gap-0.5 shrink-0">
            <button
              type="button"
              data-testid="map-hotspot-prev"
              disabled={hotspotTimesSec.length === 0}
              onClick={() => jumpHotspot(-1)}
              title="Jump to Previous Detection Density Hotspot"
              className="px-1 py-0 rounded-xs border border-[var(--border)] bg-[var(--bg-elevated)] hover:border-[var(--accent)] hover:text-[var(--accent)] disabled:opacity-35 text-[9.5px] font-mono-num text-[var(--text-secondary)]"
            >
              ◀ Hot
            </button>
            <button
              type="button"
              data-testid="map-hotspot-next"
              disabled={hotspotTimesSec.length === 0}
              onClick={() => jumpHotspot(1)}
              title="Jump to Next Detection Density Hotspot"
              className="px-1 py-0 rounded-xs border border-[var(--border)] bg-[var(--bg-elevated)] hover:border-[var(--accent)] hover:text-[var(--accent)] disabled:opacity-35 text-[9.5px] font-mono-num text-[var(--text-secondary)]"
            >
              Hot ▶
            </button>
          </div>
          <span className="px-1 text-[10px] font-mono-num text-[var(--text-muted)] shrink-0">
            {viewStartSec.toFixed(1)}–{viewEndSec.toFixed(1)}s / {totalDurationSec.toFixed(1)}s
          </span>
        </div>
      )}

      {/* Main Canvas Row: Y-Axis + WebGL2 + Colorbar */}
      <div className="flex-1 min-h-0 flex relative overflow-hidden">
        {/* Y-Axis Ticks (Drag vertically to zoom frequency; double-click to reset full band) */}
        <div
          ref={yAxisRef}
          className={`w-11 shrink-0 border-r border-[var(--border)] bg-[var(--bg-surface)] relative ${
            yAxisUnit === 'Hz' && onChangeFreqRange ? 'cursor-ns-resize hover:bg-[var(--bg-hover)]/40' : ''
          }`}
          title={
            yAxisUnit === 'Hz' && onChangeFreqRange
              ? 'Drag vertically to zoom frequency band · Double-click to reset full band'
              : undefined
          }
          onMouseDown={(e) => {
            if (e.button !== 0 || yAxisUnit !== 'Hz' || !onChangeFreqRange) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const y = e.clientY - rect.top;
            const next = { y0: y, y1: y };
            yAxisDragRef.current = next;
            setYAxisDrag(next);
          }}
          onDoubleClick={() => {
            if (yAxisUnit === 'Hz' && onChangeFreqRange) {
              onChangeFreqRange(fullFMin, fullFMax);
            }
          }}
        >
          {yAxisDrag && (
            <div
              className="absolute left-0 right-0 bg-[#22d3ee]/25 border-y border-[#22d3ee] pointer-events-none"
              style={{
                top: Math.min(yAxisDrag.y0, yAxisDrag.y1),
                height: Math.max(2, Math.abs(yAxisDrag.y1 - yAxisDrag.y0)),
              }}
            />
          )}
          {yTicks.map((tk, i) => (
            <span
              key={i}
              className={`absolute right-1.5 text-[10px] font-mono-num -translate-y-1/2 pointer-events-none ${
                isFreqZoomed ? 'text-[var(--accent)]' : 'text-[var(--text-muted)]'
              }`}
              style={{ top: `${Math.max(5, Math.min(95, tk.fracTop * 100))}%` }}
            >
              {tk.label}
            </span>
          ))}
        </div>

        {/* WebGL2 Canvas + Interactive Overlays */}
        <div
          ref={overlayRef}
          className={`flex-1 min-w-0 relative overflow-hidden ${
            effectiveTool === 'pan'
              ? isPanning
                ? 'cursor-grabbing'
                : 'cursor-grab'
              : effectiveTool === 'zoom'
                ? 'cursor-zoom-in'
                : 'cursor-crosshair'
          }`}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHover(null)}
          onMouseDown={handleMouseDown}
          onMouseUp={handleMouseUp}
          onDoubleClick={(e) => {
            if (effectiveTool === 'trace' && onFinishTrace) {
              e.stopPropagation();
              onFinishTrace();
              return;
            }
            if (onInspectDetection) {
              const rect = e.currentTarget.getBoundingClientRect();
              const rx = e.clientX - rect.left;
              const ry = e.clientY - rect.top;
              const sel = findSelectionAtPoint(rx, ry, rect.width, rect.height);
              if (sel) {
                e.stopPropagation();
                onInspectDetection({
                  tStart: sel.beginTimeSec,
                  tEnd: sel.endTimeSec,
                  fLow: sel.lowFreqHz,
                  fHigh: sel.highFreqHz,
                  label: sel.species !== 'Unassigned' ? sel.species : sel.label,
                  detector: sel.label,
                  snrDb: sel.snrDb,
                  selectionId: sel.id,
                });
                return;
              }
              const hit = findHitAtPoint(rx, ry, rect.width, rect.height);
              if (hit) {
                e.stopPropagation();
                onInspectDetection({
                  tStart: hit.tStart,
                  tEnd: hit.tEnd,
                  fLow: hit.fLow,
                  fHigh: hit.fHigh,
                  label: hit.label,
                  detector: hit.detector,
                  snrDb: hit.snrDb,
                });
              }
            }
          }}
          onContextMenu={(e) => {
            e.preventDefault();
            const rect = e.currentTarget.getBoundingClientRect();
            const rx = e.clientX - rect.left;
            const ry = e.clientY - rect.top;
            const tAt = viewStartSec + (rx / Math.max(1, rect.width)) * (viewEndSec - viewStartSec);
            const fAt = yNormToFreq(1 - ry / Math.max(1, rect.height));
            const hitSel = findSelectionAtPoint(rx, ry, rect.width, rect.height);
            const detHit = hitSel ? null : findHitAtPoint(rx, ry, rect.width, rect.height);
            if (hitSel) {
              onSelectSelection?.(hitSel.id);
              setCtxMenu({ x: e.clientX, y: e.clientY, t: tAt, f: fAt, selection: hitSel });
            } else if (detHit) {
              setCtxMenu({ x: e.clientX, y: e.clientY, t: tAt, f: fAt, hit: detHit });
            } else {
              setCtxMenu({ x: e.clientX, y: e.clientY, t: tAt, f: fAt });
            }
          }}
        >
          <canvas
            ref={canvasRef}
            data-testid="spectrogram-webgl-canvas"
            data-view-start={viewStartSec}
            data-view-end={viewEndSec}
            data-total-dur={totalDurationSec}
            className="w-full h-full block"
          />
          <canvas
            ref={boxCanvasRef}
            className="absolute inset-0 w-full h-full pointer-events-none"
          />

          {/* Pure-GPU Split Curtain Handle & Comparison Labels (0 IPC, 0 texImage2D) */}
          {activeSplitX >= 0 && (
            <>
              <div className="absolute bottom-2 left-2 px-1.5 py-0.5 rounded-xs bg-[var(--bg-surface)]/92 border border-[var(--border-strong)] text-[9.5px] font-mono-num text-[var(--text-primary)] pointer-events-none shadow-sm">
                Left: Raw STFT
              </div>
              <div className="absolute bottom-2 right-2 px-1.5 py-0.5 rounded-xs bg-[var(--bg-surface)]/92 border border-[var(--accent)]/60 text-[9.5px] font-mono-num text-[var(--accent)] pointer-events-none shadow-sm">
                Right: {altLabel}
              </div>
              <div
                data-testid="split-curtain-handle"
                role="slider"
                aria-label="Split Curtain Position"
                aria-valuemin={2}
                aria-valuemax={98}
                aria-valuenow={Math.round(activeSplitX * 100)}
                tabIndex={0}
                onMouseDown={(e) => {
                  e.stopPropagation();
                  e.preventDefault();
                  setDraggingSplit(true);
                }}
                onKeyDown={(e) => {
                  if (!onChangeSplitX) return;
                  if (e.key === 'ArrowLeft') onChangeSplitX(Math.max(0.02, activeSplitX - 0.03));
                  if (e.key === 'ArrowRight') onChangeSplitX(Math.min(0.98, activeSplitX + 0.03));
                }}
                className="absolute top-0 bottom-0 w-4 -ml-2 cursor-ew-resize z-20 flex items-center justify-center group"
                style={{ left: `${activeSplitX * 100}%` }}
                title="Drag GPU Split Curtain to compare Raw STFT vs Denoised / PCEN (0 IPC)"
              >
                <div className="w-5 h-7 rounded-sm bg-[var(--bg-elevated)] border border-[var(--accent)] shadow-md flex items-center justify-center text-[9px] font-mono-num text-[var(--accent)] group-hover:scale-105 transition-transform">
                  ⇔
                </div>
              </div>
            </>
          )}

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
                if (fh > activeFMax || fh < activeFMin) return null;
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

          {/* Active Drag Selection / Zoom Box + Live Δt | Δf Callout */}
          {dragBox && (
            <div
              className={`absolute border pointer-events-none ${
                dragBox.mode === 'zoom'
                  ? 'border-[#22d3ee] bg-[#22d3ee]/15'
                  : 'border-[var(--accent)] bg-[var(--accent-soft)]'
              }`}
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
                    {dragBox.mode === 'zoom' ? 'Zoom: ' : ''}Δt {dtMs.toFixed(1)} ms | Δf {dfHz.toFixed(0)}{' '}
                    {yAxisUnit} (Esc to cancel)
                  </div>
                );
              })()}
            </div>
          )}

          {/* Live Cursor Readout Pill */}
          {hover && !dragBox && (
            <div className="absolute top-2 left-2 px-2 py-0.5 rounded-sm bg-[var(--bg-surface)]/95 border border-[var(--border)] text-[11px] font-mono-num text-[var(--text-secondary)] pointer-events-none">
              {hover.t.toFixed(3)} s · {formatFreq(hover.f)} · {hover.db.toFixed(1)} {dbUnitLabel}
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
          {effectiveTool === 'trace' && yAxisUnit === 'Hz' && (
            <div className="absolute bottom-2 left-2 px-2 py-0.5 rounded-sm bg-[var(--bg-surface)]/95 border border-[var(--warn)]/60 text-[10.5px] font-mono-num text-[var(--warn)] pointer-events-none">
              Trace Mode: click whistle contour points ({tracedPoints.length} pts) · double-click to analyze
            </div>
          )}
        </div>

        {/* Interactive Colorbar with Draggable Min/Max Handles + 1-Click Auto-dB */}
        {showColorbar && (
          <div className="w-12 shrink-0 border-l border-[var(--border)] bg-[var(--bg-surface)] flex flex-col items-center py-1.5 px-1">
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
            <span
              className="text-[7.5px] font-mono-num text-[var(--text-muted)] leading-none mt-0.5 truncate max-w-full"
              title={`Colorbar amplitude unit: ${dbUnitLabel}`}
            >
              {dbUnitLabel.includes('Pa')
                ? 'µPa²/Hz'
                : dbUnitLabel.includes('cnt')
                  ? 'dB cnt'
                  : dbUnitLabel.includes('dBFS')
                    ? 'dBFS'
                    : dbUnitLabel === 'PCEN (AGC)'
                      ? 'PCEN'
                      : dbUnitLabel === 'Cepstrum (dB)'
                        ? 'Cep dB'
                        : dbUnitLabel}
            </span>
            <button
              type="button"
              onClick={triggerAutoDb}
              disabled={!tile}
              title="Auto-Contrast Visible Window (5th–99.5th pct) [A]"
              aria-label="Auto-dB"
              className="mt-1 px-1 py-0.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] hover:text-[var(--accent)] disabled:opacity-40 text-[8.5px] font-mono-num font-semibold text-[var(--text-secondary)] leading-none"
            >
              Auto
            </button>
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
          className="fixed z-50 w-60 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-xl py-1 text-[12px]"
          style={{
            left: Math.min(window.innerWidth - 250, ctxMenu.x),
            top: Math.min(window.innerHeight - 380, ctxMenu.y),
          }}
          onClick={(e) => e.stopPropagation()}
        >
          {ctxMenu.selection && (
            <>
              <div className="px-3 py-1 text-[10px] uppercase font-mono-num text-[var(--accent)] truncate">
                Selection: {ctxMenu.selection.species !== 'Unassigned' ? ctxMenu.selection.species : ctxMenu.selection.label}
              </div>
              {onInspectDetection && (
                <button
                  type="button"
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--accent)] font-medium"
                  onClick={() => {
                    const s = ctxMenu.selection!;
                    onInspectDetection({
                      tStart: s.beginTimeSec,
                      tEnd: s.endTimeSec,
                      fLow: s.lowFreqHz,
                      fHigh: s.highFreqHz,
                      label: s.species !== 'Unassigned' ? s.species : s.label,
                      detector: s.label,
                      snrDb: s.snrDb,
                      selectionId: s.id,
                    });
                    setCtxMenu(null);
                  }}
                >
                  <Microscope className="w-3.5 h-3.5 text-[var(--accent)]" />
                  Inspect in Detection Microscope
                </button>
              )}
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
              {onPlaySelectionLoop && (
                <button
                  type="button"
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
                  onClick={() => {
                    onPlaySelectionLoop(ctxMenu.selection!);
                    setCtxMenu(null);
                  }}
                >
                  <Repeat className="w-3.5 h-3.5 text-[var(--accent)]" />
                  Play Selection Loop
                </button>
              )}
              <button
                type="button"
                className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
                onClick={() => {
                  const sel = ctxMenu.selection!;
                  const durT = Math.max(0.05, sel.endTimeSec - sel.beginTimeSec);
                  const padT = Math.max(0.15, durT * 0.35);
                  onChangeViewRange(
                    Math.max(0, sel.beginTimeSec - padT),
                    Math.min(totalDurationSec, sel.endTimeSec + padT),
                  );
                  if (yAxisUnit === 'Hz' && onChangeFreqRange) {
                    const bw = Math.max(50, sel.highFreqHz - sel.lowFreqHz);
                    const padF = Math.max(100, bw * 0.25);
                    onChangeFreqRange(
                      Math.max(fullFMin, sel.lowFreqHz - padF),
                      Math.min(fullFMax, sel.highFreqHz + padF),
                    );
                  }
                  setCtxMenu(null);
                }}
              >
                <ZoomIn className="w-3.5 h-3.5 text-[var(--accent)]" />
                Zoom to Selection
              </button>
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
          {!ctxMenu.selection && ctxMenu.hit && onInspectDetection && (
            <>
              <div className="px-3 py-1 text-[10px] uppercase font-mono-num text-[var(--accent)] truncate">
                Detection: {ctxMenu.hit.label}
              </div>
              <button
                type="button"
                className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--accent)] font-medium"
                onClick={() => {
                  const h = ctxMenu.hit!;
                  onInspectDetection({
                    tStart: h.tStart,
                    tEnd: h.tEnd,
                    fLow: h.fLow,
                    fHigh: h.fHigh,
                    label: h.label,
                    detector: h.detector,
                    snrDb: h.snrDb,
                  });
                  setCtxMenu(null);
                }}
              >
                <Microscope className="w-3.5 h-3.5 text-[var(--accent)]" />
                Inspect in Detection Microscope
              </button>
              <div className="my-1 border-t border-[var(--border)]" />
            </>
          )}
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              const text = ctxMenu.selection
                ? `${ctxMenu.selection.beginTimeSec.toFixed(3)}–${ctxMenu.selection.endTimeSec.toFixed(3)} s, ${ctxMenu.selection.lowFreqHz}–${ctxMenu.selection.highFreqHz} Hz`
                : `${ctxMenu.t.toFixed(3)} s, ${formatFreq(ctxMenu.f)}`;
              void navigator.clipboard?.writeText(text).catch(() => {});
              setCtxMenu(null);
            }}
          >
            <Copy className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            Copy Time &amp; Frequency
          </button>
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              triggerAutoDb();
              setCtxMenu(null);
            }}
          >
            <SunMedium className="w-3.5 h-3.5 text-[var(--accent)]" />
            Auto-Contrast This Window (A)
          </button>
          <button
            type="button"
            className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--text-primary)]"
            onClick={() => {
              onChangeViewRange(0, totalDurationSec);
              if (yAxisUnit === 'Hz' && onChangeFreqRange) {
                onChangeFreqRange(fullFMin, fullFMax);
              }
              setCtxMenu(null);
            }}
          >
            <RotateCcw className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            Reset Full Time &amp; Freq View
          </button>
          {isFreqZoomed && onChangeFreqRange && (
            <button
              type="button"
              className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] flex items-center gap-2 text-[var(--accent)]"
              onClick={() => {
                onChangeFreqRange(fullFMin, fullFMax);
                setCtxMenu(null);
              }}
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset Frequency Band
            </button>
          )}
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
                exportPublicationFigure(canvasRef.current, tile, params, title, 'png', {
                  viewStartSec,
                  viewEndSec,
                  freqMinHz: activeFMin,
                  freqMaxHz: activeFMax,
                });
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
                exportPublicationFigure(canvasRef.current, tile, params, title, 'svg', {
                  viewStartSec,
                  viewEndSec,
                  freqMinHz: activeFMin,
                  freqMaxHz: activeFMax,
                });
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
