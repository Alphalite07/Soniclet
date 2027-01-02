import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AudioWaveform,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Clock,
  Download,
  Eraser,
  Eye,
  EyeOff,
  FolderOpen,
  Hand,
  Info,
  Loader2,
  Maximize2,
  MousePointer2,
  PenTool,
  Play,
  RotateCcw,
  ScanSearch,
  SkipBack,
  SkipForward,
  Sliders,
  Sparkles,
  SunMedium,
  Trash2,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import { DetectorConfigDrawer } from '../components/DetectorConfigDrawer';
import type { MicroscopeTarget } from '../components/DetectionMicroscopeModal';
import { GlassBoxPanel } from '../components/GlassBoxPanel';
import { SanityGuardBanner } from '../components/SanityGuardBanner';
import { SpectrogramCanvas } from '../components/SpectrogramCanvas';
import { Surface3DCanvas } from '../components/Surface3DCanvas';
import { WaveformStrip } from '../components/WaveformStrip';
import { computeAutoDbRange } from '../webgl/SpectrogramWebGL';
import { buildDefaultDetectorParams } from '../data/detectorSchemas';
import type {
  AudioSummary,
  CalibrationState,
  DetectorHit,
  DetectorScope,
  DetectorTelemetryBundle,
  DspParams,
  GroundTruthEvent,
  OverlayDisplayMode,
  PcenParams,
  PitchContourResult,
  ProgressEventPayload,
  SegmentationScanResult,
  SelectionRow,
  SpectrogramTile,
  SubModeId,
  SyntheticSceneMeta,
  TracedContourResult,
  WaveformData,
  WorkspaceTool,
} from '../types/soniclet';

function formatMMSS(sec: number): string {
  const safe = Math.max(0, Math.round(sec));
  const h = Math.floor(safe / 3600);
  const m = Math.floor((safe % 3600) / 60);
  const s = safe % 60;
  if (h > 0) {
    return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  }
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

interface SharedOverviewMinimapProps {
  totalDurationSec: number;
  viewStartSec: number;
  viewEndSec: number;
  playheadSec: number;
  hits: DetectorHit[];
  selections: SelectionRow[];
  selectedRowId: string | null;
  densityHistogram?: number[];
  activeProgress?: ProgressEventPayload | null;
  onChangeViewRange: (start: number, end: number) => void;
  onScrubbingChange?: (scrubbing: boolean) => void;
}

const SharedOverviewMinimap: React.FC<SharedOverviewMinimapProps> = ({
  totalDurationSec,
  viewStartSec,
  viewEndSec,
  playheadSec,
  hits,
  selections,
  selectedRowId,
  densityHistogram,
  activeProgress = null,
  onChangeViewRange,
  onScrubbingChange,
}) => {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const grabOffsetRef = useRef<number>(0);
  const [drag, setDrag] = useState<'move' | 'left' | 'right' | null>(null);

  useEffect(() => {
    if (!drag || totalDurationSec <= 0) return;
    const onMove = (ev: MouseEvent) => {
      const track = trackRef.current;
      if (!track) return;
      const rect = track.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
      const t = frac * totalDurationSec;
      const minSpan = Math.min(totalDurationSec, 0.25);
      if (drag === 'move') {
        const span = viewEndSec - viewStartSec;
        const s = Math.max(0, Math.min(totalDurationSec - span, t - grabOffsetRef.current));
        onChangeViewRange(s, Math.min(totalDurationSec, s + span));
      } else if (drag === 'left') {
        onChangeViewRange(Math.max(0, Math.min(viewEndSec - minSpan, t)), viewEndSec);
      } else if (drag === 'right') {
        onChangeViewRange(viewStartSec, Math.min(totalDurationSec, Math.max(viewStartSec + minSpan, t)));
      }
    };
    const onUp = () => {
      setDrag(null);
      onScrubbingChange?.(false);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [drag, totalDurationSec, viewStartSec, viewEndSec, onChangeViewRange, onScrubbingChange]);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c || totalDurationSec <= 0) return;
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
        const x = (hits[i].tStart / totalDurationSec) * w;
        ctx.fillRect(x, h * 0.15, tickW, h * 0.7);
      }
    }
    if (selections.length > 0) {
      for (let i = 0; i < selections.length; i++) {
        const sel = selections[i];
        const isSel = sel.id === selectedRowId;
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
  }, [totalDurationSec, hits, selections, selectedRowId, densityHistogram]);

  if (totalDurationSec <= 0) return null;

  const hotspotTimesSec: number[] = [];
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
          hotspotTimesSec.push(((i + 0.5) / bins) * totalDurationSec);
          lastPeak = i;
        }
      }
    }
  }
  if (hotspotTimesSec.length === 0 && (hits.length > 0 || selections.length > 0)) {
    const times =
      hits.length > 0
        ? hits.map((h) => (h.tStart + h.tEnd) * 0.5)
        : selections.map((s) => (s.beginTimeSec + s.endTimeSec) * 0.5);
    times.sort((a, b) => a - b);
    const minGap = Math.max(0.25, totalDurationSec / 40);
    let lastT = -Infinity;
    for (const t of times) {
      if (t - lastT >= minGap) {
        hotspotTimesSec.push(t);
        lastT = t;
      }
    }
  }

  const jumpHotspot = (dir: -1 | 1) => {
    if (hotspotTimesSec.length === 0) return;
    const mid = (viewStartSec + viewEndSec) * 0.5;
    const eps = Math.max(0.05, (viewEndSec - viewStartSec) * 0.08);
    const target =
      dir > 0
        ? hotspotTimesSec.find((t) => t > mid + eps) ?? hotspotTimesSec[0]
        : [...hotspotTimesSec].reverse().find((t) => t < mid - eps) ??
          hotspotTimesSec[hotspotTimesSec.length - 1];
    const span = Math.max(0.25, viewEndSec - viewStartSec);
    const s = Math.max(0, Math.min(totalDurationSec - span, target - span * 0.5));
    onChangeViewRange(s, Math.min(totalDurationSec, s + span));
  };

  return (
    <div className="h-6 shrink-0 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center gap-1 pr-1.5 select-none">
      <div className="w-11 shrink-0 text-center text-[9px] font-mono-num text-[var(--text-muted)]">
        MAP
      </div>
      <div
        ref={trackRef}
        className="flex-1 h-3.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] relative cursor-pointer overflow-hidden"
        onMouseDown={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
          const span = viewEndSec - viewStartSec;
          const center = frac * totalDurationSec;
          const s = Math.max(0, Math.min(totalDurationSec - span, center - span / 2));
          grabOffsetRef.current = span * 0.5;
          onScrubbingChange?.(true);
          onChangeViewRange(s, Math.min(totalDurationSec, s + span));
          setDrag('move');
        }}
        title="Click any detection tick or drag viewport box/handles to pan & zoom"
      >
        <canvas ref={canvasRef} className="absolute inset-0 w-full h-full pointer-events-none" />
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
            const track = trackRef.current;
            if (track) {
              const rect = track.getBoundingClientRect();
              const frac = Math.max(
                0,
                Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)),
              );
              grabOffsetRef.current = frac * totalDurationSec - viewStartSec;
            } else {
              grabOffsetRef.current = (viewEndSec - viewStartSec) * 0.5;
            }
            onScrubbingChange?.(true);
            setDrag('move');
          }}
        >
          <div
            className="absolute -left-1 top-0 bottom-0 w-2 cursor-ew-resize"
            onMouseDown={(e) => {
              e.stopPropagation();
              onScrubbingChange?.(true);
              setDrag('left');
            }}
          />
          <div
            className="absolute -right-1 top-0 bottom-0 w-2 cursor-ew-resize"
            onMouseDown={(e) => {
              e.stopPropagation();
              onScrubbingChange?.(true);
              setDrag('right');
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
  );
};

interface WorkspaceViewProps {
  submode: SubModeId;
  summary: AudioSummary | null;
  tile: SpectrogramTile | null;
  ltsaTile: SpectrogramTile | null;
  ltsaTaveSec?: number | null;
  onChangeLtsaTaveSec?: (v: number | null) => void;
  lastDetectorConfig?: { method: string; lowHz: number; highHz: number; snrDb: number };
  waveform: WaveformData | null;
  params: DspParams;
  pcenParams: PcenParams;
  calibration: CalibrationState;
  channel: number;
  viewStartSec: number;
  viewEndSec: number;
  freqMinHz: number;
  freqMaxHz: number;
  activeTool: WorkspaceTool;
  playheadSec: number;
  selections: SelectionRow[];
  selectedRowId: string | null;
  hits: DetectorHit[];
  telemetry?: DetectorTelemetryBundle | null;
  groundTruth?: GroundTruthEvent[];
  syntheticSceneMeta?: SyntheticSceneMeta | null;
  densityHistogram?: number[];
  segmentationMask?: SegmentationScanResult | null;
  globalWaveformPeak?: number;
  defaultScope?: DetectorScope;
  detectorBusy: boolean;
  activeProgress: ProgressEventPayload | null;
  showOverlays: boolean;
  replaceDetections: boolean;
  onChangeSubmode: (m: SubModeId) => void;
  onChangeParams: (patch: Partial<DspParams>) => void;
  onChangePcenParams: (patch: Partial<PcenParams>) => void;
  onChangeViewRange: (s: number, e: number) => void;
  onChangeFreqRange: (fMin: number, fMax: number) => void;
  onChangeTool: (tool: WorkspaceTool) => void;
  onAutoDb: () => void;
  onOpenGoToTime?: () => void;
  onClearSegmentationMask?: () => void;
  onScrubbingChange?: (scrubbing: boolean) => void;
  onSeek: (sec: number) => void;
  onAddSelection: (sel: Omit<SelectionRow, 'id'>) => void;
  onSelectSelection: (id: string) => void;
  onTriageSelection: (id: string, status: 'accepted' | 'rejected') => void;
  onDeleteSelection: (id: string) => void;
  onUpdateSelection: (id: string, patch: Partial<SelectionRow>) => void;
  onPlaySelection: (sel: SelectionRow) => void;
  onPlaySelectionLoop?: (sel: SelectionRow) => void;
  onToggleShowOverlays: () => void;
  onToggleReplaceDetections: () => void;
  onClearHits: () => void;
  onStepDetection: (dir: -1 | 1) => void;
  onRunDetector: (
    detectorMethod?: string,
    snrDb?: number,
    opts?: {
      lowHz?: number;
      highHz?: number;
      fullFile?: boolean;
      scope?: DetectorScope;
      rangeStartSec?: number;
      rangeEndSec?: number;
      replace?: boolean;
      paramsJson?: string;
      shrimpVetoOverride?: boolean;
    },
  ) => void;
  onCancelDetector?: () => void;
  onExportRaven: () => void;
  onLoadDemo: (idx: 1 | 2 | 3) => void;
  onOpenFile: () => void;
  onInspectDetection?: (target: MicroscopeTarget) => void;
  onLoadSyntheticScene?: (sceneId: string, snrDb: number) => Promise<void>;
  onClearGroundTruth?: () => void;
  lastDiagnosticNote?: string | null;
  onClearDiagnosticNote?: () => void;
  onIsolateMhtTrains?: () => Promise<void>;
}

const PRIMARY_SUBMODES: { id: SubModeId; label: string }[] = [
  { id: 'studio', label: 'Spectrogram' },
  { id: 'glassbox', label: 'Glass-Box' },
  { id: 'ltsa', label: 'LTSA' },
  { id: 'mel', label: 'Mel' },
  { id: 'pcen', label: 'PCEN' },
  { id: 'wavelet', label: 'Wavelet' },
  { id: 'surface3d', label: '3D Surface' },
  { id: 'welch', label: 'Welch PSD' },
  { id: 'triton', label: 'Triton 4-Panel' },
  { id: 'compare', label: 'Compare A | B' },
];

const MORE_SUBMODES: { id: SubModeId; label: string }[] = [
  { id: 'multiline', label: 'Multi-Line' },
  { id: 'cepstrogram', label: 'Cepstrogram' },
  { id: 'waveform', label: 'Waveform' },
  { id: 'raven', label: 'Raven Pro' },
];

const DETECTOR_OPTIONS: {
  id: string;
  label: string;
  defLowHz: number;
  defHighHz: number;
  defSnr: number;
  minNyqHz?: number;
  minChannels?: number;
}[] = [
  { id: 'bled', label: 'BLED Energy', defLowHz: 200, defHighHz: 4000, defSnr: 6 },
  { id: 'spice', label: 'SPICE Clicks', defLowHz: 10000, defHighHz: 90000, defSnr: 8, minNyqHz: 10000 },
  { id: 'click_classifier', label: 'PAMGuard Click (Delphinid)', defLowHz: 10000, defHighHz: 90000, defSnr: 8, minNyqHz: 10000 },
  { id: 'beaked', label: 'Beaked Whale Sweep', defLowHz: 20000, defHighHz: 60000, defSnr: 6, minNyqHz: 25000 },
  { id: 'nbhf', label: 'NBHF Porpoise / Kogia', defLowHz: 100000, defHighHz: 160000, defSnr: 6, minNyqHz: 110000 },
  { id: 'click_template', label: 'Matched-Template Click', defLowHz: 10000, defHighHz: 90000, defSnr: 7, minNyqHz: 10000 },
  { id: 'cti', label: 'PAMGuard Click Train (CTI)', defLowHz: 10000, defHighHz: 90000, defSnr: 8, minNyqHz: 10000 },
  { id: 'chinese_whispers', label: 'Chinese Whispers Cluster', defLowHz: 10000, defHighHz: 90000, defSnr: 8, minNyqHz: 10000 },
  { id: 'whistle', label: 'Whistle & Moan', defLowHz: 1500, defHighHz: 20000, defSnr: 6 },
  { id: 'rocca', label: 'ROCCA 50-Feature RF', defLowHz: 1500, defHighHz: 20000, defSnr: 6 },
  { id: 'gpl', label: 'PAMGuard GPL Whale', defLowHz: 15, defHighHz: 400, defSnr: 5 },
  { id: 'airgun', label: 'Triton Airgun', defLowHz: 10, defHighHz: 500, defSnr: 6 },
  { id: 'fin_whale', label: 'Fin Whale 20Hz', defLowHz: 15, defHighHz: 30, defSnr: 3 },
  { id: 'ship', label: 'Ship Passage', defLowHz: 20, defHighHz: 500, defSnr: 5 },
  { id: 'fish_chorus', label: 'Fish Chorus', defLowHz: 100, defHighHz: 1200, defSnr: 6 },
  { id: 'sperm_ipi', label: 'Sperm Whale IPI', defLowHz: 2000, defHighHz: 16000, defSnr: 6 },
  { id: 'right_whale', label: 'Right Whale Upcall', defLowHz: 50, defHighHz: 250, defSnr: 6 },
  { id: 'xcorr', label: 'Spectrogram XCorr (Auto)', defLowHz: 100, defHighHz: 8000, defSnr: 9 },
  { id: 'xcorr_blue_bcall', label: 'XCorr Blue Whale B-Call', defLowHz: 35, defHighHz: 55, defSnr: 8 },
  { id: 'xcorr_fish', label: 'XCorr Fish Pulse', defLowHz: 100, defHighHz: 450, defSnr: 8 },
  { id: 'bearing', label: 'Stereo TDOA Bearing', defLowHz: 50, defHighHz: 4000, defSnr: 6, minChannels: 2 },
  { id: 'beamformer', label: '2D Localizer / Beamformer', defLowHz: 50, defHighHz: 4000, defSnr: 6, minChannels: 2 },
  { id: 'reef_snap', label: 'Reef Snap Ecology', defLowHz: 2000, defHighHz: 20000, defSnr: 6 },
  { id: 'vad', label: 'VAD Segmenter', defLowHz: 50, defHighHz: 12000, defSnr: 6 },
  { id: 'nonlinear_nlp', label: 'Non-Linear Vocalizations (NLP)', defLowHz: 200, defHighHz: 12000, defSnr: 6 },
];

export const WorkspaceView: React.FC<WorkspaceViewProps> = ({
  submode,
  summary,
  tile,
  ltsaTile,
  ltsaTaveSec = null,
  onChangeLtsaTaveSec,
  lastDetectorConfig,
  waveform,
  params,
  pcenParams,
  calibration,
  channel,
  viewStartSec,
  viewEndSec,
  freqMinHz,
  freqMaxHz,
  activeTool,
  playheadSec,
  selections,
  selectedRowId,
  hits,
  telemetry = null,
  groundTruth = [],
  syntheticSceneMeta = null,
  densityHistogram,
  segmentationMask = null,
  globalWaveformPeak,
  defaultScope,
  detectorBusy,
  activeProgress,
  showOverlays,
  replaceDetections,
  onChangeSubmode,
  onChangeParams,
  onChangePcenParams,
  onChangeViewRange,
  onChangeFreqRange,
  onChangeTool,
  onAutoDb,
  onOpenGoToTime,
  onClearSegmentationMask,
  onScrubbingChange,
  onSeek,
  onAddSelection,
  onSelectSelection,
  onTriageSelection,
  onDeleteSelection,
  onPlaySelection,
  onPlaySelectionLoop,
  onToggleShowOverlays,
  onToggleReplaceDetections,
  onClearHits,
  onStepDetection,
  onRunDetector,
  onCancelDetector,
  onExportRaven,
  onLoadDemo,
  onOpenFile,
  onInspectDetection,
  onLoadSyntheticScene,
  onClearGroundTruth,
  lastDiagnosticNote = null,
  onClearDiagnosticNote,
  onIsolateMhtTrains,
}) => {
  const [detectorMethod, setDetectorMethod] = useState('bled');
  const [detectorSnrDb, setDetectorSnrDb] = useState(6.0);
  const [detLowHz, setDetLowHz] = useState(200);
  const [detHighHz, setDetHighHz] = useState(4000);
  const [detScope, setDetScope] = useState<DetectorScope>(defaultScope ?? 'view');
  const [rangeStartSec, setRangeStartSec] = useState(0);
  const [rangeEndSec, setRangeEndSec] = useState(30);
  const [configDrawerOpen, setConfigDrawerOpen] = useState(false);
  const [detAdvancedParams, setDetAdvancedParams] = useState<Record<string, number | boolean | string>>(
    () => buildDefaultDetectorParams('bled'),
  );
  const [sanityDismissed, setSanityDismissed] = useState(false);
  const [multiLineRows, setMultiLineRows] = useState(3);
  const [overlayMode, setOverlayMode] = useState<OverlayDisplayMode>('auto');
  const [moreSubmodeOpen, setMoreSubmodeOpen] = useState(false);
  const [ravenPage, setRavenPage] = useState(0);
  const nyqHz = Math.max(50, (summary?.sampleRateHz ?? 48000) * 0.5);
  const totalDur = summary?.durationSec ?? 0;

  // Dedicated LTSA viewport initialized to full recording [0, totalDur] so LTSA tab NEVER shrinks to a 1s STFT!
  const [ltsaViewStart, setLtsaViewStart] = useState(0);
  const [ltsaViewEnd, setLtsaViewEnd] = useState(totalDur || 30);
  useEffect(() => {
    setLtsaViewStart(0);
    setLtsaViewEnd(Math.max(0.1, totalDur));
  }, [summary?.id, totalDur]);

  useEffect(() => {
    const maxPage = Math.max(0, Math.ceil(selections.length / 100) - 1);
    if (ravenPage > maxPage) setRavenPage(maxPage);
  }, [selections.length, ravenPage]);

  // Wave 3: Live f0 / HNR pitch contour overlay
  const [pitchEnabled, setPitchEnabled] = useState(false);
  const [pitchBusy, setPitchBusy] = useState(false);
  const [pitchContour, setPitchContour] = useState<PitchContourResult | null>(null);

  // Manual point-click whistle contour tracer (synced with activeTool === 'trace')
  const traceMode = activeTool === 'trace';
  const [tracedPoints, setTracedPoints] = useState<[number, number][]>([]);
  const [traceBusy, setTraceBusy] = useState(false);
  const [traceResult, setTraceResult] = useState<TracedContourResult | null>(null);

  const isFreqZoomed = freqMinHz > 1 || freqMaxHz < nyqHz - 1;
  const bandChips = useMemo(() => {
    const candidates: { id: string; label: string; lo: number; hi: number; visible: boolean }[] = [
      { id: 'full', label: 'Full', lo: 0, hi: nyqHz, visible: true },
      { id: '0-1k', label: '0–1k', lo: 0, hi: 1000, visible: nyqHz > 1050 },
      { id: '0-5k', label: '0–5k', lo: 0, hi: 5000, visible: nyqHz > 5050 },
      { id: '0-20k', label: '0–20k', lo: 0, hi: 20000, visible: nyqHz > 20050 },
      { id: '10k-nyq', label: '10k–Nyq', lo: 10000, hi: nyqHz, visible: nyqHz > 10500 },
    ];
    return candidates.filter((c) => c.visible);
  }, [nyqHz]);

  // Wave 3: Compare A | B secondary tile (zero-IPC on display sliders)
  const [compareMode, setCompareMode] = useState<'channel' | 'raw'>('channel');
  const [compareChannelB, setCompareChannelB] = useState(1);
  const [compareTileB, setCompareTileB] = useState<SpectrogramTile | null>(null);
  const [compareBusy, setCompareBusy] = useState(false);
  const dspParamsRef = useRef<DspParams>(params);
  dspParamsRef.current = params;
  const compareTileBRef = useRef<SpectrogramTile | null>(null);
  compareTileBRef.current = compareTileB;
  const compareParamsKeyRef = useRef<string | null>(null);

  const isRawAdc = Boolean(summary?.sampleRepr?.startsWith('raw_adc'));
  const dbUnitLabel =
    submode === 'pcen'
      ? 'PCEN (AGC)'
      : submode === 'cepstrogram'
        ? 'Cepstrum (dB)'
        : calibration.enabled
          ? 'dB re 1 µPa²/Hz'
          : isRawAdc
            ? 'dB re cnt²/Hz'
            : 'dBFS/Hz';

  // Auto-range Wavelet / Cepstrogram once when switching in if >90% of tile pixels clip against STFT min/max dB
  const autoFittedSubmodeKeyRef = useRef<string | null>(null);
  useEffect(() => {
    if ((submode !== 'wavelet' && submode !== 'cepstrogram') || !tile || tile.data.length === 0) {
      return;
    }
    const key = `${summary?.id ?? ''}|${submode}|${tile.cols}x${tile.rows}`;
    if (autoFittedSubmodeKeyRef.current === key) return;
    let total = 0;
    let clipped = 0;
    const step = Math.max(1, Math.floor(tile.data.length / 4096));
    for (let i = 0; i < tile.data.length; i += step) {
      const v = tile.data[i];
      if (!Number.isFinite(v) || v <= -220) continue;
      total++;
      if (v >= params.maxDb - 0.5 || v <= params.minDb + 0.5) clipped++;
    }
    autoFittedSubmodeKeyRef.current = key;
    if (total > 16 && clipped / total > 0.85) {
      const range = computeAutoDbRange(tile);
      onChangeParams({ minDb: range.minDb, maxDb: range.maxDb });
    }
  }, [submode, tile, summary?.id, params.minDb, params.maxDb, onChangeParams]);

  const compareTileBSilent = useMemo(() => {
    if (!compareTileB || compareTileB.data.length === 0) return false;
    let maxVal = -Infinity;
    const step = Math.max(1, Math.floor(compareTileB.data.length / 2048));
    for (let i = 0; i < compareTileB.data.length; i += step) {
      const v = compareTileB.data[i];
      if (Number.isFinite(v) && v > maxVal) maxVal = v;
    }
    return Number.isFinite(maxVal) && maxVal <= -135;
  }, [compareTileB]);

  // BUG-02: Triton Panel 1 LTSA independent interactive viewport
  const [tritonLtsaStart, setTritonLtsaStart] = useState(0);
  const [tritonLtsaEnd, setTritonLtsaEnd] = useState(0);
  useEffect(() => {
    setTritonLtsaStart(0);
    setTritonLtsaEnd(totalDur);
  }, [summary?.id, totalDur]);
  const effTritonLtsaStart = Math.max(0, Math.min(totalDur, tritonLtsaStart));
  const effTritonLtsaEnd = Math.max(
    effTritonLtsaStart + 0.05,
    Math.min(totalDur, tritonLtsaEnd > 0 ? tritonLtsaEnd : totalDur),
  );
  const isTritonLtsaZoomed =
    totalDur > 0 && (effTritonLtsaStart > 0.05 || effTritonLtsaEnd < totalDur - 0.05);

  // BUG-08: Welch PSD wheel zoom & interactive hover crosshair
  const welchContainerRef = useRef<HTMLDivElement | null>(null);
  const [welchHover, setWelchHover] = useState<{
    x: number;
    yMean: number;
    yMedian: number;
    f: number;
    meanDb: number;
    medianDb: number;
  } | null>(null);

  const welchWheelRef = useRef<(e: WheelEvent) => void>(() => {});
  welchWheelRef.current = (e: WheelEvent) => {
    if (!summary) return;
    const el = welchContainerRef.current;
    if (!el) return;
    e.preventDefault();
    const rect = el.getBoundingClientRect();

    // Alt + Wheel: cursor-anchored frequency band zoom along X-axis
    if (e.altKey) {
      const fFullMin = tile?.fMin ?? 0;
      const fFullMax = tile?.fMax ?? nyqHz;
      const visFMin = Math.max(fFullMin, Math.min(fFullMax - 10, freqMinHz));
      const visFMax = Math.max(visFMin + 10, Math.min(fFullMax, freqMaxHz));
      const curSpan = visFMax - visFMin;
      const xNorm = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      const anchorF = visFMin + xNorm * curSpan;
      const factor = e.deltaY > 0 ? 1.2 : 0.82;
      const minSpan = Math.min(fFullMax - fFullMin, 50);
      const nextSpan = Math.max(minSpan, Math.min(fFullMax - fFullMin, curSpan * factor));
      let nextLo = anchorF - xNorm * nextSpan;
      let nextHi = nextLo + nextSpan;
      if (nextLo < fFullMin) {
        nextHi += fFullMin - nextLo;
        nextLo = fFullMin;
      }
      if (nextHi > fFullMax) {
        nextLo = Math.max(fFullMin, nextLo - (nextHi - fFullMax));
        nextHi = fFullMax;
      }
      onChangeFreqRange(nextLo, nextHi);
      return;
    }

    const span = Math.max(0.05, viewEndSec - viewStartSec);
    const isHorizTrackpad = Math.abs(e.deltaX) > Math.abs(e.deltaY) && Math.abs(e.deltaX) > 0;
    if (e.shiftKey || isHorizTrackpad) {
      const delta = isHorizTrackpad ? e.deltaX : e.deltaY;
      const shiftSec = (delta / Math.max(240, rect.width)) * span * 0.7;
      const nextStart = Math.max(0, Math.min(totalDur - span, viewStartSec + shiftSec));
      onChangeViewRange(nextStart, Math.min(totalDur, nextStart + span));
      return;
    }

    // Normal Wheel: zoom [viewStartSec, viewEndSec] anchored at viewport midpoint
    const mid = (viewStartSec + viewEndSec) * 0.5;
    const factor = e.deltaY > 0 ? 1.2 : 0.82;
    const nextSpan = Math.max(0.25, Math.min(totalDur, span * factor));
    const nextStart = Math.max(0, Math.min(totalDur - nextSpan, mid - nextSpan * 0.5));
    onChangeViewRange(nextStart, Math.min(totalDur, nextStart + nextSpan));
  };

  useEffect(() => {
    if (submode !== 'welch') return;
    const el = welchContainerRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => welchWheelRef.current(e);
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [submode]);

  // Reset pitch/trace on recording change
  useEffect(() => {
    setPitchContour(null);
    setTracedPoints([]);
    setTraceResult(null);
    setCompareTileB(null);
    compareTileBRef.current = null;
    compareParamsKeyRef.current = null;
    if (summary && summary.channels > 1) {
      setCompareChannelB(channel === 0 ? 1 : 0);
    }
  }, [summary?.id, summary, channel]);

  // Fetch live f0 / HNR pitch contour when enabled
  useEffect(() => {
    if (!pitchEnabled || !summary) {
      setPitchContour(null);
      return;
    }
    let cancelled = false;
    setPitchBusy(true);
    const minF0 = Math.max(20, Math.min(detLowHz, nyqHz * 0.4));
    const maxF0 = Math.max(minF0 + 50, Math.min(nyqHz * 0.95, Math.max(detHighHz, 4000)));
    void sonicBackend
      .computePitchContour(viewStartSec, viewEndSec, minF0, maxF0, channel)
      .then((res) => {
        if (!cancelled) setPitchContour(res);
      })
      .catch(() => {
        if (!cancelled) setPitchContour(null);
      })
      .finally(() => {
        if (!cancelled) setPitchBusy(false);
      });
    return () => {
      cancelled = true;
    };
  }, [pitchEnabled, summary?.id, viewStartSec, viewEndSec, detLowHz, detHighHz, nyqHz, summary]);

  const compareComputeKey = useMemo(
    () =>
      [
        summary?.id ?? '',
        channel,
        compareChannelB,
        params.nfft,
        params.winLen,
        params.overlapPct,
        params.windowType,
        params.bypassFilters ? 1 : 0,
        params.filterEnabled ? 1 : 0,
        params.filterLowHz,
        params.filterHighHz,
        params.shrimpVetoEnabled ? 1 : 0,
        params.denoiseEnabled ? 1 : 0,
        params.denoiseStrength,
        params.hpssMode ?? 'off',
      ].join('|'),
    [
      summary?.id,
      channel,
      compareMode,
      compareChannelB,
      params.nfft,
      params.winLen,
      params.overlapPct,
      params.windowType,
      params.bypassFilters,
      params.filterEnabled,
      params.filterLowHz,
      params.filterHighHz,
      params.shrimpVetoEnabled,
      params.denoiseEnabled,
      params.denoiseStrength,
      params.hpssMode,
    ],
  );

  // Fetch synchronized Tile B for Compare A | B submode (0 IPCs on display sliders + 2x buffered pan reuse!)
  useEffect(() => {
    if (submode !== 'compare' || !summary) return;
    const cachedB = compareTileBRef.current;
    const viewSpan = Math.max(0.05, viewEndSec - viewStartSec);
    if (
      cachedB &&
      compareParamsKeyRef.current === compareComputeKey &&
      viewStartSec >= cachedB.tStart - 1e-4 &&
      viewEndSec <= cachedB.tEnd + 1e-4 &&
      cachedB.tEnd - cachedB.tStart <= viewSpan * 2.35
    ) {
      return;
    }

    let cancelled = false;
    setCompareBusy(true);
    const isMultiCh = summary.channels >= 2 && compareMode === 'channel';
    const chB = isMultiCh ? Math.min(summary.channels - 1, Math.max(0, compareChannelB)) : channel;
    const curParams = dspParamsRef.current;
    const paramsB: DspParams = isMultiCh ? curParams : { ...curParams, bypassFilters: true };
    const fetchStart =
      tile && tile.tStart <= viewStartSec + 1e-4 && tile.tEnd >= viewEndSec - 1e-4
        ? tile.tStart
        : Math.max(0, viewStartSec - 0.5 * viewSpan);
    const fetchEnd =
      tile && tile.tStart <= viewStartSec + 1e-4 && tile.tEnd >= viewEndSec - 1e-4
        ? tile.tEnd
        : Math.min(summary.durationSec, viewEndSec + 0.5 * viewSpan);

    void sonicBackend
      .computeSpectrogramTile(chB, fetchStart, fetchEnd, paramsB, 'stft', false)
      .then((tB) => {
        if (!cancelled) {
          compareParamsKeyRef.current = compareComputeKey;
          compareTileBRef.current = tB;
          setCompareTileB(tB);
        }
      })
      .catch(() => {
        if (!cancelled) setCompareTileB(null);
      })
      .finally(() => {
        if (!cancelled) setCompareBusy(false);
      });
    return () => {
      cancelled = true;
    };
  }, [
    submode,
    summary,
    channel,
    compareMode,
    compareChannelB,
    viewStartSec,
    viewEndSec,
    tile?.tStart,
    tile?.tEnd,
    compareComputeKey,
  ]);

  const handleAnalyzeTrace = async () => {
    if (tracedPoints.length < 2) return;
    setTraceBusy(true);
    try {
      const sorted = [...tracedPoints].sort((a, b) => a[0] - b[0]);
      const res = await sonicBackend.analyzeTracedContour(sorted, channel);
      setTraceResult(res);
    } catch {
      // Reported via sonicBackend.onError
    } finally {
      setTraceBusy(false);
    }
  };

  const handleSaveTraceAsSelection = () => {
    if (tracedPoints.length < 2) return;
    const times = tracedPoints.map((p) => p[0]);
    const freqs = tracedPoints.map((p) => p[1]);
    const t0 = Math.min(...times);
    const t1 = Math.max(...times);
    const fLo = Math.min(...freqs);
    const fHi = Math.max(...freqs);
    onAddSelection({
      beginTimeSec: Number(t0.toFixed(3)),
      endTimeSec: Number(Math.max(t0 + 0.01, t1).toFixed(3)),
      lowFreqHz: Math.round(fLo),
      highFreqHz: Math.round(Math.max(fLo + 10, fHi)),
      peakFreqHz: Math.round(traceResult?.mean_freq_hz ?? (fLo + fHi) * 0.5),
      deltaTimeMs: Math.max(1, Math.round((t1 - t0) * 1000)),
      deltaFreqHz: Math.max(1, Math.round(fHi - fLo)),
      snrDb: traceResult ? Number(traceResult.hnr_db.toFixed(1)) : 0,
      label: 'Traced Contour',
      species: traceResult?.predicted_species || 'Whistle',
      status: 'unreviewed',
      confidence: traceResult?.confidence ?? 0.9,
      source: 'manual',
      channel,
      notes: traceResult?.nlp_flags?.length
        ? `NLP: ${traceResult.nlp_flags.join(', ')}`
        : `ROCCA trace (${tracedPoints.length} pts)`,
    });
  };

  // A2: Sync detScope with Settings defaultScope when changed
  React.useEffect(() => {
    if (defaultScope) {
      setDetScope(defaultScope);
    }
  }, [defaultScope]);

  // Keep Range inputs valid when loading a new file
  React.useEffect(() => {
    if (totalDur > 0) {
      setRangeStartSec(0);
      setRangeEndSec(Number(Math.min(totalDur, Math.max(1, totalDur)).toFixed(2)));
    }
  }, [summary?.id, totalDur]);

  const applyDetectorDefaults = (id: string, nyq: number) => {
    const opt = DETECTOR_OPTIONS.find((d) => d.id === id);
    if (!opt) return;
    const adaptiveDefLowHz = (id === 'bled' || id === 'gpl') && nyq <= 2500 ? 15 : opt.defLowHz;
    const clampedLo = Math.max(1, Math.min(Math.round(nyq * 0.75), adaptiveDefLowHz));
    const clampedHi = Math.max(clampedLo + 10, Math.min(Math.round(nyq * 0.98), opt.defHighHz));
    setDetLowHz(clampedLo);
    setDetHighHz(clampedHi);
    setDetectorSnrDb(opt.defSnr);
    setDetAdvancedParams(buildDefaultDetectorParams(id));
  };

  React.useEffect(() => {
    applyDetectorDefaults(detectorMethod, nyqHz);
  }, [detectorMethod, nyqHz]);

  // Sync active detector dropdown when a Synthetic Proof Scene loads
  React.useEffect(() => {
    const rec = syntheticSceneMeta?.recommended_detector?.toLowerCase();
    if (!rec) return;
    if (rec.includes('whistle')) setDetectorMethod('whistle');
    else if (rec.includes('spice') || rec.includes('click')) setDetectorMethod('spice');
    else if (rec.includes('sperm') || rec.includes('ipi')) setDetectorMethod('sperm_ipi');
    else if (rec.includes('bearing') || rec.includes('tdoa') || rec.includes('loc')) setDetectorMethod('bearing');
    else if (rec.includes('gpl')) setDetectorMethod('gpl');
    else setDetectorMethod('bled');
  }, [syntheticSceneMeta?.id, syntheticSceneMeta?.recommended_detector]);

  const activeDetOpt = DETECTOR_OPTIONS.find((d) => d.id === detectorMethod);
  const nyqWarning = Boolean(activeDetOpt?.minNyqHz && nyqHz < activeDetOpt.minNyqHz);
  const monoWarning = Boolean(
    activeDetOpt?.minChannels && (summary?.channels ?? 1) < activeDetOpt.minChannels,
  );
  const activeMoreSubmode = MORE_SUBMODES.find((m) => m.id === submode);

  const title = summary?.name ?? 'Untitled Recording';

  // Reset Sanity Guard banner dismissal whenever fresh detector telemetry arrives
  React.useEffect(() => {
    setSanityDismissed(false);
  }, [telemetry]);

  const handleSanityAction = (actionParam: string) => {
    const safeStart = Math.max(0, Math.min(totalDur, rangeStartSec));
    const safeEnd = Math.max(safeStart + 0.1, Math.min(totalDur, rangeEndSec));
    const baseOpts = {
      lowHz: detLowHz,
      highHz: detHighHz,
      fullFile: detScope === 'full',
      scope: detScope,
      rangeStartSec: detScope === 'range' ? safeStart : undefined,
      rangeEndSec: detScope === 'range' ? safeEnd : undefined,
      replace: true,
    };
    if (actionParam === 'enable_shrimp_veto') {
      onChangeParams({ shrimpVetoEnabled: true });
      onRunDetector(detectorMethod, detectorSnrDb, {
        ...baseOpts,
        paramsJson: JSON.stringify(detAdvancedParams),
        shrimpVetoOverride: true,
      });
    } else if (actionParam === 'raise_threshold_4db') {
      const nextSnr = Math.min(30, Number((detectorSnrDb + 4).toFixed(1)));
      setDetectorSnrDb(nextSnr);
      const nextAdv: Record<string, number | boolean | string> = { ...detAdvancedParams };
      if ('snr_threshold_db' in nextAdv) nextAdv.snr_threshold_db = nextSnr;
      if ('snr_db' in nextAdv) nextAdv.snr_db = nextSnr;
      if ('threshold_db' in nextAdv) nextAdv.threshold_db = nextSnr;
      setDetAdvancedParams(nextAdv);
      onRunDetector(detectorMethod, nextSnr, {
        ...baseOpts,
        paramsJson: JSON.stringify(nextAdv),
      });
    } else if (actionParam === 'switch_snr_mode') {
      const nextAdv: Record<string, number | boolean | string> = {
        ...detAdvancedParams,
        threshold_mode: 'snr_db',
      };
      setDetAdvancedParams(nextAdv);
      onRunDetector(detectorMethod, detectorSnrDb, {
        ...baseOpts,
        paramsJson: JSON.stringify(nextAdv),
      });
    } else if (actionParam === 'isolate_mht_trains') {
      if (onIsolateMhtTrains) {
        void onIsolateMhtTrains();
      }
    }
  };

  const triggerDetectorRun = () => {
    const safeStart = Math.max(0, Math.min(totalDur, rangeStartSec));
    const safeEnd = Math.max(safeStart + 0.1, Math.min(totalDur, rangeEndSec));
    let safeLo = Number.isFinite(detLowHz) ? Math.max(0, Math.min(nyqHz, detLowHz)) : 0;
    let safeHi = Number.isFinite(detHighHz) ? Math.max(0, Math.min(nyqHz, detHighHz)) : nyqHz;
    if (safeLo > safeHi) {
      [safeLo, safeHi] = [safeHi, safeLo];
      setDetLowHz(safeLo);
      setDetHighHz(safeHi);
    }
    if (safeHi <= safeLo + 1) {
      safeHi = Math.min(nyqHz, safeLo + Math.max(50, nyqHz * 0.1));
      setDetHighHz(safeHi);
    }
    const safeSnr = Number.isFinite(detectorSnrDb) ? Math.max(0.5, Math.min(60, detectorSnrDb)) : 6.0;
    if (safeSnr !== detectorSnrDb) {
      setDetectorSnrDb(safeSnr);
    }
    onRunDetector(detectorMethod, safeSnr, {
      lowHz: safeLo,
      highHz: safeHi,
      fullFile: detScope === 'full',
      scope: detScope,
      rangeStartSec: detScope === 'range' ? safeStart : undefined,
      rangeEndSec: detScope === 'range' ? safeEnd : undefined,
      replace: replaceDetections,
      paramsJson: JSON.stringify(detAdvancedParams),
    });
  };

  // Compute Welch PSD profile clipped strictly to [viewStartSec, viewEndSec] × [freqMinHz, freqMaxHz]
  const welchProfile = useMemo(() => {
    if (!tile || tile.cols === 0 || tile.rows === 0) return [];
    const tileSpanT = Math.max(1e-6, tile.tEnd - tile.tStart);
    const c0 = Math.max(
      0,
      Math.min(tile.cols - 1, Math.floor(((viewStartSec - tile.tStart) / tileSpanT) * tile.cols)),
    );
    const c1 = Math.max(
      c0,
      Math.min(tile.cols - 1, Math.ceil(((viewEndSec - tile.tStart) / tileSpanT) * tile.cols) - 1),
    );

    const tileSpanF = Math.max(1, tile.fMax - tile.fMin);
    const visFMin = Math.max(tile.fMin, Math.min(tile.fMax - 10, freqMinHz));
    const visFMax = Math.max(visFMin + 10, Math.min(tile.fMax, freqMaxHz));
    const r0 = Math.max(
      0,
      Math.min(tile.rows - 1, Math.floor(((visFMin - tile.fMin) / tileSpanF) * (tile.rows - 1))),
    );
    const r1 = Math.max(
      r0,
      Math.min(tile.rows - 1, Math.ceil(((visFMax - tile.fMin) / tileSpanF) * (tile.rows - 1))),
    );
    const rowCount = r1 - r0 + 1;
    const step = Math.max(1, Math.floor(rowCount / 256));

    const pts: { f: number; meanDb: number; medianDb: number }[] = [];
    const sampleRow = (r: number) => {
      let linSum = 0;
      const colVals: number[] = [];
      for (let c = c0; c <= c1; c++) {
        const db = tile.data[r * tile.cols + c];
        if (Number.isFinite(db)) {
          linSum += Math.pow(10, db / 10);
          colVals.push(db);
        }
      }
      const meanDb = colVals.length > 0 ? 10 * Math.log10(linSum / colVals.length + 1e-20) : -120;
      colVals.sort((a, b) => a - b);
      const medRaw = colVals.length > 0 ? colVals[Math.floor(colVals.length * 0.5)] : -120;
      // Unbiased median-Welch correction: +1.5917 dB (-10 * log10(ln(2)))
      const medianDb = medRaw + 1.5917;
      pts.push({
        f: tile.fMin + (r / Math.max(1, tile.rows - 1)) * tileSpanF,
        meanDb,
        medianDb,
      });
    };

    for (let r = r0; r <= r1; r += step) {
      sampleRow(r);
    }
    if (r1 > r0 && (r1 - r0) % step !== 0) {
      sampleRow(r1);
    }
    return pts;
  }, [tile, viewStartSec, viewEndSec, freqMinHz, freqMaxHz]);

  // BUG-03: Slice strictly across [viewStartSec, viewEndSec] instead of the 2x buffered tile
  const multiLineSlices = useMemo(() => {
    if (!tile || submode !== 'multiline' || tile.cols === 0 || tile.rows === 0) return [];
    const count = Math.max(2, Math.min(6, multiLineRows));
    const visStart = viewStartSec;
    const visEnd = Math.max(visStart + 0.05, viewEndSec);
    const visSpan = visEnd - visStart;
    const tileSpan = Math.max(1e-6, tile.tEnd - tile.tStart);
    return Array.from({ length: count }, (_, idx) => {
      const rowTStart = visStart + (idx / count) * visSpan;
      const rowTEnd = visStart + ((idx + 1) / count) * visSpan;
      const c0 = Math.max(
        0,
        Math.min(tile.cols - 1, Math.floor(((rowTStart - tile.tStart) / tileSpan) * tile.cols)),
      );
      const c1 = Math.max(
        c0 + 1,
        Math.min(tile.cols, Math.ceil(((rowTEnd - tile.tStart) / tileSpan) * tile.cols)),
      );
      const w = Math.max(1, c1 - c0);
      const buf = new Float32Array(tile.rows * w);
      for (let r = 0; r < tile.rows; r++) {
        const srcOff = r * tile.cols + c0;
        buf.set(tile.data.subarray(srcOff, srcOff + w), r * w);
      }
      const actualTStart = tile.tStart + (c0 / tile.cols) * tileSpan;
      const actualTEnd = tile.tStart + (c1 / tile.cols) * tileSpan;
      return {
        slice: {
          cols: w,
          rows: tile.rows,
          tStart: actualTStart,
          tEnd: Math.max(actualTStart + 1e-4, actualTEnd),
          fMin: tile.fMin,
          fMax: tile.fMax,
          computeMs: tile.computeMs,
          data: buf,
        } satisfies SpectrogramTile,
        viewStart: rowTStart,
        viewEnd: rowTEnd,
      };
    });
  }, [tile, submode, multiLineRows, viewStartSec, viewEndSec]);

  const zoomBy = (factor: number) => {
    if (!summary) return;
    const mid = (viewStartSec + viewEndSec) * 0.5;
    const nextSpan = Math.max(0.25, Math.min(totalDur, (viewEndSec - viewStartSec) * factor));
    const s = Math.max(0, Math.min(totalDur - nextSpan, mid - nextSpan * 0.5));
    onChangeViewRange(s, Math.min(totalDur, s + nextSpan));
  };

  const panBy = (dir: -1 | 1) => {
    if (!summary) return;
    const span = viewEndSec - viewStartSec;
    const s = Math.max(0, Math.min(totalDur - span, viewStartSec + dir * span * 0.3));
    onChangeViewRange(s, Math.min(totalDur, s + span));
  };

  if (!summary) {
    return (
      <div className="w-full h-full flex flex-col items-center justify-center p-6 bg-[var(--bg-app)] text-center gap-3">
        <AudioWaveform className="w-10 h-10 text-[var(--accent)] opacity-80" />
        <h2 className="text-[15px] font-semibold text-[var(--text-primary)] m-0">
          No Recording Loaded in Workspace
        </h2>
        <p className="text-[12px] text-[var(--text-muted)] max-w-md m-0">
          Open a local WAV/FLAC/OGG/XWAV/LTSA recording or load one of the bundled real bioacoustic
          demo clips to inspect spectrograms, 3D surfaces, and detectors.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-2 mt-2">
          <button
            type="button"
            onClick={onOpenFile}
            className="px-3 py-1.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[12px] font-semibold flex items-center gap-1.5"
          >
            <FolderOpen className="w-3.5 h-3.5" />
            Open Audio File
          </button>
          <button
            type="button"
            onClick={() => onLoadDemo(1)}
            className="px-3 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[12px] text-[var(--text-primary)]"
          >
            Load Demo #1 (Dolphin)
          </button>
          <button
            type="button"
            onClick={() => onLoadDemo(2)}
            className="px-3 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[12px] text-[var(--text-primary)]"
          >
            Load Demo #2 (Whale 2ch)
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col w-full h-full min-h-0 overflow-hidden bg-[var(--bg-app)]">
      {/* Row 1: Sub-mode Tabs (0 overflow at 1280/1366px, Glass-Box #2 + More dropdown) + Zoom/Pan + [ / ] */}
      <div
        className="min-h-[34px] shrink-0 px-2.5 py-1 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between gap-2 relative"
        onClick={() => moreSubmodeOpen && setMoreSubmodeOpen(false)}
      >
        <div className="flex items-center gap-1 min-w-0">
          <div
            data-testid="workspace-submode-strip"
            className="flex items-center gap-0.5 overflow-x-auto min-w-0"
          >
            {PRIMARY_SUBMODES.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  onChangeSubmode(m.id);
                  setMoreSubmodeOpen(false);
                }}
                className={`px-2 py-0.5 rounded-sm text-[11px] font-medium whitespace-nowrap transition-colors ${
                  submode === m.id
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] border border-transparent'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          <div className="relative shrink-0" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              data-testid="submode-more-btn"
              onClick={() => setMoreSubmodeOpen((v) => !v)}
              className={`px-2 py-0.5 rounded-sm text-[11px] font-medium whitespace-nowrap flex items-center gap-1 border transition-colors ${
                activeMoreSubmode
                  ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] border-[var(--border)]/60'
              }`}
              title="Additional views: Multi-Line, Cepstrogram, Waveform, Raven Pro"
            >
              <span>{activeMoreSubmode ? activeMoreSubmode.label : 'More'}</span>
              <ChevronDown className="w-3 h-3" />
            </button>
            {moreSubmodeOpen && (
              <div
                data-testid="submode-more-menu"
                className="absolute left-0 top-full mt-1 z-40 min-w-[140px] rounded-sm bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-xl py-1 flex flex-col"
              >
                {MORE_SUBMODES.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => {
                      onChangeSubmode(m.id);
                      setMoreSubmodeOpen(false);
                    }}
                    className={`px-2.5 py-1.5 text-left text-[11px] whitespace-nowrap transition-colors ${
                      submode === m.id
                        ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                        : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {submode === 'multiline' && (
            <label className="flex items-center gap-1 text-[10.5px] text-[var(--text-muted)]">
              Rows
              <select
                value={multiLineRows}
                onChange={(e) => setMultiLineRows(Number(e.target.value))}
                className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
              >
                {[2, 3, 4, 5, 6].map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </label>
          )}

          {/* Zoom & Pan Controls */}
          <div className="flex items-center gap-0.5 border-r border-[var(--border)] pr-1.5">
            <button
              type="button"
              onClick={() => panBy(-1)}
              className="p-1 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
              title="Pan Left (←)"
              aria-label="Pan Left"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => zoomBy(0.5)}
              className="p-1 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
              title="Zoom In 2×"
              aria-label="Zoom In"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => zoomBy(2.0)}
              className="p-1 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
              title="Zoom Out 2×"
              aria-label="Zoom Out"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onChangeViewRange(0, totalDur)}
              className="p-1 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
              title="Fit Full File"
              aria-label="Reset Zoom"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => panBy(1)}
              className="p-1 rounded-sm hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
              title="Pan Right (→)"
              aria-label="Pan Right"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* High-Speed Analyst Detection Stepping ([ / ]) */}
          <div className="flex items-center gap-0.5">
            <button
              type="button"
              disabled={selections.length === 0}
              onClick={() => onStepDetection(-1)}
              className="px-1.5 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 text-[10.5px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] flex items-center gap-0.5"
              title="Previous Detection ([)"
              aria-label="Previous Detection"
            >
              <SkipBack className="w-3 h-3" />
              <span className="hidden xl:inline font-mono-num">[</span>
            </button>
            <button
              type="button"
              disabled={selections.length === 0}
              onClick={() => onStepDetection(1)}
              className="px-1.5 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 text-[10.5px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] flex items-center gap-0.5"
              title="Next Detection (])"
              aria-label="Next Detection"
            >
              <span className="hidden xl:inline font-mono-num">]</span>
              <SkipForward className="w-3 h-3" />
            </button>
          </div>
        </div>
      </div>

      {/* Ergonomics Bar: Quick Band Chips + Overlay Display Mode + f0/HNR + 4-Tool Switcher + Auto-dB + Go To */}
      <div className="min-h-[30px] shrink-0 px-2.5 py-0.5 border-b border-[var(--border)] bg-[var(--bg-app)] flex flex-wrap items-center justify-between gap-1.5 text-[10.5px]">
        <div className="flex flex-wrap items-center gap-1 min-w-0">
          <span className="text-[10px] font-mono-num uppercase text-[var(--text-muted)] mr-0.5">
            Band
          </span>
          {bandChips.map((chip) => {
            const active =
              Math.abs(freqMinHz - chip.lo) < 5 && Math.abs(freqMaxHz - chip.hi) < 5;
            return (
              <button
                key={chip.id}
                type="button"
                onClick={() => onChangeFreqRange(chip.lo, chip.hi)}
                className={`px-1.5 py-0.5 rounded-xs border font-mono-num text-[10px] transition-colors ${
                  active
                    ? 'border-[var(--accent)]/60 bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                    : 'border-[var(--border)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]'
                }`}
                title={`Zoom frequency axis to ${chip.lo}–${Math.round(chip.hi)} Hz (Alt+Scroll or drag Y-axis)`}
              >
                {chip.label}
              </button>
            );
          })}
          {isFreqZoomed && (
            <button
              type="button"
              onClick={() => onChangeFreqRange(0, nyqHz)}
              className="px-1.5 py-0.5 rounded-xs border border-[var(--accent)]/50 bg-[var(--accent-soft)] text-[var(--accent)] font-mono-num text-[10px] flex items-center gap-1"
              title="Reset Frequency Band to Full Nyquist"
            >
              <RotateCcw className="w-2.5 h-2.5" />
              Reset Freq ({(freqMinHz / 1000).toFixed(1)}–{(freqMaxHz / 1000).toFixed(1)}k)
            </button>
          )}
          {segmentationMask && (
            <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-xs border border-[#10b981]/50 bg-[#10b981]/15 text-[#10b981] font-mono-num text-[10px]">
              YAWN Mask ({segmentationMask.detections.length} contours)
              {onClearSegmentationMask && (
                <button
                  type="button"
                  onClick={onClearSegmentationMask}
                  aria-label="Clear segmentation mask"
                  className="hover:opacity-75"
                >
                  <X className="w-3 h-3" />
                </button>
              )}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
          {/* Overlay Mode Pill (Auto | Boxes | Ticks | Contours | Hide) */}
          <div
            className="inline-flex items-center p-0.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] text-[10px]"
            role="group"
            aria-label="Overlay Display Mode"
            data-testid="overlay-mode-pill"
          >
            {(
              [
                ['auto', 'Auto', 'Auto: boxes normally, sleek tick+peak dots when >35 clicks visible'],
                ['boxes', 'Boxes', 'Show full bounding boxes'],
                ['ticks', 'Ticks', 'Show sleek vertical ticks + peak frequency dots'],
                ['contours', 'Contours', 'Emphasize tracked whistle/f0 contours & dim boxes'],
                ['hide', 'Hide', 'Hide detection overlays'],
              ] as const
            ).map(([id, label, tip]) => {
              const active = (showOverlays ? overlayMode : 'hide') === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => {
                    if (id === 'hide') {
                      if (showOverlays) onToggleShowOverlays();
                      setOverlayMode('hide');
                    } else {
                      if (!showOverlays) onToggleShowOverlays();
                      setOverlayMode(id);
                    }
                  }}
                  title={tip}
                  className={`px-1.5 py-0 rounded-xs font-medium whitespace-nowrap transition-colors ${
                    active
                      ? id === 'hide'
                        ? 'bg-[var(--warn-soft)] text-[var(--warn)] font-semibold'
                        : 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                      : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={onToggleShowOverlays}
            className={`p-0.5 rounded-xs border transition-colors ${
              showOverlays
                ? 'border-[var(--border)] bg-[var(--bg-surface)] text-[var(--accent)] hover:border-[var(--accent)]'
                : 'border-[var(--warn)] bg-[var(--warn-soft)] text-[var(--warn)]'
            }`}
            title={showOverlays ? 'Hide Detection Overlays (H)' : 'Show Detection Overlays (H)'}
            aria-label={showOverlays ? 'Hide Detection Overlays' : 'Show Detection Overlays'}
          >
            {showOverlays ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
          </button>

          {/* Live f0 / HNR Pitch Contour Toggle */}
          <button
            type="button"
            onClick={() => setPitchEnabled((v) => !v)}
            className={`px-1.5 py-0.5 rounded-xs border text-[10px] font-medium flex items-center gap-1 transition-colors whitespace-nowrap ${
              pitchEnabled
                ? 'border-[#22d3ee]/60 bg-[#22d3ee]/15 text-[#22d3ee]'
                : 'border-[var(--border)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--accent)]'
            }`}
            title="Toggle live f₀ pitch contour & HNR overlay on spectrogram"
          >
            {pitchBusy ? <Loader2 className="w-2.5 h-2.5 animate-spin" /> : <Activity className="w-2.5 h-2.5" />}
            f₀ / HNR
          </button>

          {/* 4-Tool Mode Switcher Pill: Select (S) | Pan (P) | Zoom (Z) | Trace (C) */}
          <div
            className="inline-flex items-center p-0.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] text-[10px]"
            role="group"
            aria-label="Workspace Tool Mode"
          >
            {(
              [
                ['select', 'Select', 'Select Box Tool (S)', MousePointer2],
                ['pan', 'Pan', '120 FPS Pan Time & Freq Tool (P)', Hand],
                ['zoom', 'Zoom', '2D Time & Freq Zoom Box Tool (Z)', ScanSearch],
                ['trace', 'Trace', 'Manual Point-Click Whistle Contour Tracer (C)', PenTool],
              ] as const
            ).map(([id, label, tip, Icon]) => {
              const active = activeTool === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => onChangeTool(id === 'trace' && active ? 'select' : id)}
                  title={tip}
                  className={`px-1.5 py-0 rounded-xs font-medium flex items-center gap-1 whitespace-nowrap transition-colors ${
                    active
                      ? id === 'trace'
                        ? 'bg-[var(--warn-soft)] text-[var(--warn)] font-semibold'
                        : 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                      : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  <Icon className="w-2.5 h-2.5" />
                  <span>{label}</span>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={onAutoDb}
            disabled={!tile && !ltsaTile}
            title="Auto-Contrast Visible Window (5th–99.5th pct) [A]"
            className="px-1.5 py-0.5 rounded-xs border border-[var(--border)] bg-[var(--bg-surface)] hover:border-[var(--accent)] hover:text-[var(--accent)] disabled:opacity-40 text-[10px] font-medium text-[var(--text-secondary)] flex items-center gap-1"
          >
            <SunMedium className="w-3 h-3 text-[var(--accent)]" />
            Auto-dB
          </button>
          {onOpenGoToTime && (
            <button
              type="button"
              onClick={onOpenGoToTime}
              title="Go To Time (Ctrl+G)"
              className="px-1.5 py-0.5 rounded-xs border border-[var(--border)] bg-[var(--bg-surface)] hover:border-[var(--accent)] hover:text-[var(--accent)] text-[10px] font-mono-num text-[var(--text-secondary)] flex items-center gap-1"
            >
              <Clock className="w-3 h-3 text-[var(--accent)]" />
              Go To
            </button>
          )}
        </div>
      </div>

      {/* Row 2: Compact Detector & Scan Scope Control Bar */}
      <div className="min-h-[34px] shrink-0 px-2.5 py-1 border-b border-[var(--border)] bg-[var(--bg-surface)] flex flex-wrap items-center justify-between gap-1.5">
        <div className="flex flex-wrap items-center gap-1.5 min-w-0">
          <select
            value={detectorMethod}
            onChange={(e) => setDetectorMethod(e.target.value)}
            aria-label="Select Detector"
            className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 text-[11px] text-[var(--text-primary)] outline-none max-w-[165px]"
          >
            {DETECTOR_OPTIONS.map((d) => (
              <option key={d.id} value={d.id}>
                {d.label}
              </option>
            ))}
          </select>

          <div
            className="flex items-center gap-0.5 text-[10px] font-mono-num text-[var(--text-muted)]"
            title="Detector Frequency Band (Hz, auto-clamped to Nyquist)"
          >
            <input
              type="number"
              min={1}
              max={Math.round(nyqHz)}
              value={detLowHz}
              onChange={(e) => setDetLowHz(Number(e.target.value))}
              aria-label="Detector Low Hz"
              className="w-[68px] tabular-nums bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-0.5 text-[10.5px] text-[var(--text-primary)]"
            />
            <span>–</span>
            <input
              type="number"
              min={10}
              max={Math.round(nyqHz)}
              value={detHighHz}
              onChange={(e) => setDetHighHz(Number(e.target.value))}
              aria-label="Detector High Hz"
              className="w-[68px] tabular-nums bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-0.5 text-[10.5px] text-[var(--text-primary)]"
            />
            <span className="hidden 2xl:inline">Hz</span>
          </div>

          <input
            type="number"
            step={1}
            min={1}
            max={30}
            value={detectorSnrDb}
            onChange={(e) => setDetectorSnrDb(Number(e.target.value))}
            title="Detector SNR / MAD Threshold (dB)"
            aria-label="Detector Threshold dB"
            className="w-11 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-0.5 font-mono-num text-[10.5px] text-[var(--text-primary)]"
          />

          {/* 3-Mode Scope Picker: View | Range | Entire File (MM:SS) */}
          <div
            className="inline-flex items-center p-0.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)] text-[10.5px]"
            role="group"
            aria-label="Detector Scan Scope"
          >
            {(
              [
                ['view', 'View'],
                ['range', 'Range'],
                ['full', `Entire File (${formatMMSS(totalDur)})`],
              ] as [DetectorScope, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setDetScope(id)}
                className={`px-1.5 py-0.5 rounded-xs font-medium whitespace-nowrap transition-colors ${
                  detScope === id
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* Inline Range Inputs when Scope === 'range' */}
          {detScope === 'range' && (
            <div className="flex items-center gap-1 text-[10px] font-mono-num text-[var(--text-muted)]">
              <input
                type="number"
                min={0}
                max={totalDur}
                step="any"
                value={Number(rangeStartSec.toFixed(1))}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v)) {
                    const s = Math.max(0, Math.min(totalDur, v));
                    setRangeStartSec(s);
                    if (rangeEndSec <= s) setRangeEndSec(Math.min(totalDur, s + 1));
                  }
                }}
                aria-label="Range Start Seconds"
                title="Range Start (s)"
                className="w-14 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-0.5 text-[10.5px] text-[var(--text-primary)]"
              />
              <span>–</span>
              <input
                type="number"
                min={0}
                max={totalDur}
                step="any"
                value={Number(rangeEndSec.toFixed(1))}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v)) {
                    setRangeEndSec(Math.max(rangeStartSec + 0.1, Math.min(totalDur, v)));
                  }
                }}
                aria-label="Range End Seconds"
                title="Range End (s)"
                className="w-14 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-0.5 text-[10.5px] text-[var(--text-primary)]"
              />
              <span>s</span>
            </div>
          )}

          {nyqWarning && (
            <span
              className="px-1.5 py-0.5 rounded-xs bg-[var(--warn-soft)] text-[var(--warn)] text-[10px] font-mono-num"
              title={`File Nyquist (${(nyqHz / 1000).toFixed(1)} kHz) is below target band (${((activeDetOpt?.minNyqHz ?? 0) / 1000).toFixed(0)} kHz)`}
            >
              Nyq &lt; {((activeDetOpt?.minNyqHz ?? 0) / 1000).toFixed(0)}k
            </span>
          )}
        </div>

        {/* Right Action Cluster: Replace/Append + Clear + Configure + Run/Cancel */}
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={onToggleReplaceDetections}
            title={
              replaceDetections
                ? 'Replace Mode: Re-running a detector replaces previous detector boxes (keeps manual boxes)'
                : 'Append Mode: New detector boxes are appended to existing boxes'
            }
            className={`px-1.5 py-0.5 rounded-sm border text-[10.5px] font-medium transition-colors ${
              replaceDetections
                ? 'border-[var(--accent)]/50 bg-[var(--accent-soft)] text-[var(--accent)]'
                : 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
          >
            {replaceDetections ? 'Replace' : 'Append'}
          </button>

          <button
            type="button"
            disabled={hits.length === 0 && selections.length === 0}
            onClick={onClearHits}
            title="Clear detector hits & detector boxes"
            className="px-1.5 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--err)] disabled:opacity-40 text-[10.5px] text-[var(--text-secondary)] hover:text-[var(--err)] flex items-center gap-1"
          >
            <Eraser className="w-3 h-3" />
            Clear
          </button>

          <button
            type="button"
            onClick={() => setConfigDrawerOpen(true)}
            title="Open 2-Tier Pro Detector Configuration (Commonly-Modified + Advanced + Save/Load JSON + TPWS1.mat)"
            className="px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] flex items-center gap-1"
          >
            <Sliders className="w-3 h-3 text-[var(--accent)]" />
            Configure
          </button>

          <button
            type="button"
            disabled={detectorBusy}
            onClick={triggerDetectorRun}
            className="px-2.5 py-0.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] disabled:opacity-50 text-[11px] font-semibold flex items-center gap-1.5"
          >
            {detectorBusy ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Sparkles className="w-3 h-3" />
            )}
            {detectorBusy ? 'Scanning…' : 'Run Detector'}
          </button>

          {detectorBusy && onCancelDetector && (
            <button
              type="button"
              onClick={onCancelDetector}
              className="px-2 py-0.5 rounded-sm bg-[var(--err)] text-white text-[10.5px] font-semibold"
              title="Cancel active scan (keeps partial detections)"
            >
              Cancel
            </button>
          )}
        </div>
      </div>

      {/* Sleek Live Progress Bar Strip directly above the Spectrogram */}
      {activeProgress && (
        <div
          role="progressbar"
          aria-valuenow={Math.round(activeProgress.pct)}
          aria-valuemin={0}
          aria-valuemax={100}
          className="shrink-0 px-3 py-1.5 border-b border-[var(--border)] bg-[var(--bg-elevated)] flex items-center gap-3"
        >
          <div className="flex-1 min-w-0 space-y-1">
            <div className="flex items-center justify-between gap-2 text-[11px] font-mono-num">
              <span className="text-[var(--text-primary)] truncate">
                <strong className="text-[var(--accent)]">
                  {activeProgress.detector || activeDetOpt?.label || detectorMethod}
                </strong>{' '}
                (
                {activeProgress.op === 'ltsa' || detScope === 'full'
                  ? 'Entire File'
                  : detScope === 'range'
                    ? 'Range'
                    : 'View'}
                ) — {Math.round(activeProgress.pct)}% · {formatMMSS(activeProgress.processed_sec)} /{' '}
                {formatMMSS(activeProgress.total_sec)}
                {activeProgress.op !== 'ltsa'
                  ? ` · ${activeProgress.detections_so_far.toLocaleString()} detections`
                  : ''}
                {activeProgress.eta_sec !== null && Number.isFinite(activeProgress.eta_sec)
                  ? ` · ETA ${activeProgress.eta_sec.toFixed(1)} s`
                  : ''}
              </span>
              {activeProgress.stage && (
                <span className="text-[10px] text-[var(--text-muted)] shrink-0 hidden md:inline">
                  {activeProgress.stage}
                </span>
              )}
            </div>
            <div className="w-full h-1.5 rounded-full bg-[var(--bg-app)] border border-[var(--border)] overflow-hidden">
              <div
                className="h-full bg-[var(--accent)] transition-[width] duration-150 ease-out"
                style={{ width: `${Math.max(2, Math.min(100, activeProgress.pct))}%` }}
              />
            </div>
          </div>
          {onCancelDetector && (
            <button
              type="button"
              onClick={onCancelDetector}
              className="px-2.5 py-1 rounded-sm bg-[var(--err)] text-white text-[10.5px] font-semibold shrink-0 hover:opacity-90"
              title="Cancel scan immediately (partial detections are kept)"
            >
              Cancel
            </button>
          )}
        </div>
      )}

      {/* Runtime Sanity & Saturation Guard Banner (visible across all 14 workspace submodes) */}
      {!sanityDismissed && (
        <SanityGuardBanner
          report={telemetry?.sanity_report}
          onAction={handleSanityAction}
          onDismiss={() => setSanityDismissed(true)}
        />
      )}

      {/* Proactive Nyquist / Mono-Channel Advisor Banner with 1-Click Switch */}
      {(nyqWarning || monoWarning) && (
        <div
          data-testid="detector-compatibility-advisor"
          className="shrink-0 px-3 py-1 border-b border-[var(--warn)]/40 bg-[var(--warn-soft)] flex flex-wrap items-center justify-between gap-2 text-[11px]"
        >
          <span className="text-[var(--text-primary)]">
            <strong className="text-[var(--warn)]">
              {monoWarning ? 'Multi-Channel Required:' : 'Sample Rate Below Target Band:'}
            </strong>{' '}
            {monoWarning
              ? `${activeDetOpt?.label} requires ≥ ${activeDetOpt?.minChannels} channels, but this file has ${summary.channels} channel.`
              : `${activeDetOpt?.label} targets ultrasonic clicks ≥ ${((activeDetOpt?.minNyqHz ?? 0) / 1000).toFixed(0)} kHz, but file Nyquist is ${(nyqHz / 1000).toFixed(1)} kHz.`}
          </span>
          <button
            type="button"
            onClick={() => setDetectorMethod(nyqHz >= 6000 ? 'whistle' : 'bled')}
            className="px-2 py-0.5 rounded-xs bg-[var(--bg-surface)] border border-[var(--warn)]/60 text-[var(--warn)] font-semibold hover:bg-[var(--bg-elevated)] text-[10.5px]"
          >
            Switch to {nyqHz >= 6000 ? 'Whistle & Moan' : 'BLED Energy'}
          </button>
        </div>
      )}

      {/* Dismissible 0-Detection Diagnostic Explanation Banner */}
      {lastDiagnosticNote && (
        <div
          data-testid="zero-detection-banner"
          className="shrink-0 px-3 py-1 border-b border-[var(--accent)]/35 bg-[var(--accent-soft)] flex items-center justify-between gap-2 text-[11px]"
        >
          <span className="flex items-center gap-1.5 text-[var(--text-primary)] min-w-0">
            <Info className="w-3.5 h-3.5 text-[var(--accent)] shrink-0" />
            <span className="truncate">{lastDiagnosticNote}</span>
          </span>
          {onClearDiagnosticNote && (
            <button
              type="button"
              onClick={onClearDiagnosticNote}
              aria-label="Dismiss diagnostic note"
              className="p-0.5 rounded-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] shrink-0"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      )}

      {/* Wave 3: Compact Manual Whistle Contour Tracer & ROCCA/NLP Analysis Card */}
      {(traceMode || tracedPoints.length > 0 || traceResult) && (
        <div className="shrink-0 px-3 py-1.5 border-b border-[var(--border)] bg-[var(--bg-elevated)] flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <span className="font-semibold text-[var(--warn)] flex items-center gap-1 shrink-0">
              <PenTool className="w-3.5 h-3.5" />
              Whistle Tracer
            </span>
            <span className="font-mono-num text-[var(--text-muted)] shrink-0">
              {tracedPoints.length} pts
            </span>
            <button
              type="button"
              disabled={tracedPoints.length < 2 || traceBusy}
              onClick={() => void handleAnalyzeTrace()}
              className="px-2 py-0.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] font-semibold disabled:opacity-40 flex items-center gap-1"
            >
              {traceBusy && <Loader2 className="w-3 h-3 animate-spin" />}
              Analyze Trace
            </button>
            <button
              type="button"
              disabled={tracedPoints.length < 2}
              onClick={handleSaveTraceAsSelection}
              className="px-2 py-0.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--ok)] text-[var(--text-primary)] disabled:opacity-40"
            >
              Save as Selection
            </button>
            <button
              type="button"
              onClick={() => {
                setTracedPoints([]);
                setTraceResult(null);
              }}
              className="px-2 py-0.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--err)] text-[var(--text-muted)] hover:text-[var(--err)]"
            >
              Clear Trace
            </button>
          </div>

          {traceResult && (
            <div className="w-full pt-1.5 mt-1 border-t border-[var(--border)] flex flex-wrap items-center gap-x-3 gap-y-1 text-[10.5px] font-mono-num">
              <span>
                <span className="text-[var(--text-muted)]">Dur:</span>{' '}
                <strong className="text-[var(--text-primary)]">{(traceResult.duration_sec * 1000).toFixed(0)} ms</strong>
              </span>
              <span>
                <span className="text-[var(--text-muted)]">Freq:</span>{' '}
                <strong className="text-[var(--text-primary)]">
                  {Math.round(traceResult.min_freq_hz)}–{Math.round(traceResult.max_freq_hz)} Hz
                </strong>{' '}
                (μ {Math.round(traceResult.mean_freq_hz)} Hz)
              </span>
              <span>
                <span className="text-[var(--text-muted)]">BW:</span>{' '}
                <strong className="text-[var(--text-primary)]">{Math.round(traceResult.bandwidth_hz)} Hz</strong>
              </span>
              <span>
                <span className="text-[var(--text-muted)]">Inflect:</span>{' '}
                <strong className="text-[var(--text-primary)]">{traceResult.inflection_count}</strong>
              </span>
              <span>
                <span className="text-[var(--text-muted)]">Species:</span>{' '}
                <strong className="text-[var(--accent)]">
                  {traceResult.predicted_species} ({Math.round(traceResult.confidence * 100)}%)
                </strong>
              </span>
              <span>
                <span className="text-[var(--text-muted)]">SHR:</span>{' '}
                <strong className="text-[var(--text-primary)]">{traceResult.shr_db.toFixed(1)} dB</strong>
              </span>
              <span>
                <span className="text-[var(--text-muted)]">HNR:</span>{' '}
                <strong className="text-[var(--text-primary)]">{traceResult.hnr_db.toFixed(1)} dB</strong>
              </span>
              <span>
                <span className="text-[var(--text-muted)]">Max Jump:</span>{' '}
                <strong className="text-[var(--text-primary)]">{Math.round(traceResult.max_jump_hz)} Hz</strong>
              </span>
              <span>
                <span className="text-[var(--text-muted)]">Entropy:</span>{' '}
                <strong className="text-[var(--text-primary)]">{traceResult.chaos_entropy.toFixed(2)}</strong>
              </span>
              <span className="flex items-center gap-1">
                <span className="text-[var(--text-muted)]">NLP:</span>
                {traceResult.nlp_flags.length > 0 ? (
                  traceResult.nlp_flags.map((flag) => (
                    <span
                      key={flag}
                      className="px-1.5 py-0.5 rounded-xs bg-[var(--warn-soft)] text-[var(--warn)] text-[9.5px]"
                    >
                      {flag}
                    </span>
                  ))
                ) : (
                  <span className="text-[var(--ok)]">Tonal / Clean</span>
                )}
              </span>
            </div>
          )}
        </div>
      )}

      {/* Submode #13: Inline PCEN Parameters Strip */}
      {submode === 'pcen' && (
        <div className="shrink-0 px-3 py-1.5 border-b border-[var(--border)] bg-[var(--bg-elevated)] flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-[var(--accent)]">
              PCEN (AGC) — Per-Channel Energy Normalization
            </span>
            <span className="text-[10px] text-[var(--text-muted)] hidden md:inline">
              Adaptive AGC background whitening (Wang et al. 2017 / Lostanlen et al. 2019)
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2 font-mono-num text-[10.5px]">
            <label className="flex items-center gap-1 text-[var(--text-secondary)]" title="AGC Time Constant T (seconds)">
              T(s)
              <input
                type="number"
                step={0.05}
                min={0.02}
                max={5.0}
                value={pcenParams.timeConstantSec}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v) && v >= 0.01) onChangePcenParams({ timeConstantSec: v });
                }}
                className="w-[72px] tabular-nums bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1.5 py-0.5 text-[var(--text-primary)]"
              />
            </label>
            <label className="flex items-center gap-1 text-[var(--text-secondary)]" title="Gain α (0.0–1.0)">
              α
              <input
                type="number"
                step={0.05}
                min={0.0}
                max={1.0}
                value={pcenParams.gain}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v) && v >= 0) onChangePcenParams({ gain: Math.min(1.0, v) });
                }}
                className="w-[72px] tabular-nums bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1.5 py-0.5 text-[var(--text-primary)]"
              />
            </label>
            <label className="flex items-center gap-1 text-[var(--text-secondary)]" title="Bias δ (stabilizer)">
              δ
              <input
                type="number"
                step={0.5}
                min={0.1}
                max={20.0}
                value={pcenParams.bias}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v) && v > 0) onChangePcenParams({ bias: v });
                }}
                className="w-[72px] tabular-nums bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1.5 py-0.5 text-[var(--text-primary)]"
              />
            </label>
            <label className="flex items-center gap-1 text-[var(--text-secondary)]" title="Root Compression Power r">
              r
              <input
                type="number"
                step={0.05}
                min={0.05}
                max={1.0}
                value={pcenParams.power}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v) && v > 0) onChangePcenParams({ power: Math.min(1.0, v) });
                }}
                className="w-[72px] tabular-nums bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1.5 py-0.5 text-[var(--text-primary)]"
              />
            </label>
          </div>
        </div>
      )}

      {/* Mode Content */}
      <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
        {submode === 'ltsa' && (
          <div data-testid="ltsa-view" className="flex-1 min-h-0 flex flex-col overflow-hidden">
            <div className="shrink-0 px-3 py-1.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <div className="flex items-center gap-1.5">
                <span className="font-semibold text-[var(--accent)]">Full-Recording LTSA</span>
                <span className="text-[10px] font-mono-num text-[var(--text-muted)]">
                  ({ltsaViewStart.toFixed(1)}–{ltsaViewEnd.toFixed(1)} s of {totalDur.toFixed(1)} s
                  {ltsaTile ? ` · ${ltsaTile.cols} cols` : ''})
                </span>
                <div className="flex items-center gap-1 border-l border-[var(--border)] pl-2 ml-1">
                  <span className="text-[10px] text-[var(--text-muted)]">t_ave</span>
                  {(
                    [
                      [null, 'Auto'],
                      [1, '1s'],
                      [5, '5s'],
                      [10, '10s'],
                      [30, '30s'],
                    ] as const
                  ).map(([val, lbl]) => (
                    <button
                      key={lbl}
                      type="button"
                      onClick={() => onChangeLtsaTaveSec?.(val)}
                      className={`px-1.5 py-0.5 rounded-xs text-[10px] font-mono-num border transition-colors ${
                        ltsaTaveSec === val
                          ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/50'
                          : 'bg-[var(--bg-elevated)] text-[var(--text-muted)] border-[var(--border)] hover:text-[var(--text-primary)]'
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>
              <div className="flex items-center gap-1.5">
                {activeProgress?.op === 'ltsa' && (
                  <div className="flex items-center gap-1.5 px-2 py-0.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] text-[10px] font-mono-num">
                    <div
                      role="progressbar"
                      aria-valuenow={Math.round(activeProgress.pct)}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      className="w-20 h-1.5 rounded-full bg-[var(--bg-app)] overflow-hidden"
                    >
                      <div
                        className="h-full bg-[var(--accent)] transition-[width] duration-150"
                        style={{ width: `${Math.max(2, Math.min(100, activeProgress.pct))}%` }}
                      />
                    </div>
                    <span className="text-[var(--accent)]">{activeProgress.pct.toFixed(0)}%</span>
                    {onCancelDetector && (
                      <button
                        type="button"
                        onClick={onCancelDetector}
                        className="px-1 rounded-xs bg-[var(--err)]/15 text-[var(--err)] hover:bg-[var(--err)]/25"
                      >
                        Cancel
                      </button>
                    )}
                  </div>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setLtsaViewStart(0);
                    setLtsaViewEnd(Math.max(0.1, totalDur));
                  }}
                  className="px-2 py-0.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] text-[10.5px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                >
                  Fit Full File
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const mid = (ltsaViewStart + ltsaViewEnd) * 0.5;
                    const span = Math.min(30, Math.max(2, (ltsaViewEnd - ltsaViewStart) * 0.25));
                    const s = Math.max(0, Math.min(totalDur - span, mid - span * 0.5));
                    onChangeViewRange(s, Math.min(totalDur, s + span));
                    onChangeSubmode('studio');
                  }}
                  className="px-2 py-0.5 rounded-xs bg-[var(--accent-soft)] border border-[var(--accent)]/40 text-[10.5px] text-[var(--accent)] font-medium"
                >
                  Inspect in Spectrogram
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const mid = (ltsaViewStart + ltsaViewEnd) * 0.5;
                    const span = Math.min(10, Math.max(1, (ltsaViewEnd - ltsaViewStart) * 0.1));
                    const s = Math.max(0, Math.min(totalDur - span, mid - span * 0.5));
                    onChangeViewRange(s, Math.min(totalDur, s + span));
                    onChangeSubmode('glassbox');
                  }}
                  className="px-2 py-0.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] text-[10.5px] text-[var(--text-secondary)] hover:text-[var(--accent)]"
                >
                  Open in Glass-Box
                </button>
              </div>
            </div>
            <div className="flex-1 min-h-0">
              <SpectrogramCanvas
                tile={ltsaTile}
                underlayTile={ltsaTile}
                params={params}
                totalDurationSec={totalDur}
                viewStartSec={ltsaViewStart}
                viewEndSec={ltsaViewEnd}
                freqMinHz={freqMinHz}
                freqMaxHz={freqMaxHz}
                activeTool={activeTool}
                playheadSec={playheadSec}
                selections={selections}
                selectedRowId={selectedRowId}
                hits={hits}
                detailViewportRange={[viewStartSec, viewEndSec]}
                densityHistogram={densityHistogram}
                showOverlays={showOverlays}
                overlayMode={overlayMode}
                activeProgress={activeProgress}
                dbUnitLabel={dbUnitLabel}
                title={`${title} (LTSA · ${ltsaTaveSec ? `${ltsaTaveSec}s` : 'Auto'})`}
                onChangeParams={onChangeParams}
                onChangeViewRange={(s, e) => {
                  setLtsaViewStart(s);
                  setLtsaViewEnd(e);
                }}
                onChangeFreqRange={onChangeFreqRange}
                onAutoDb={onAutoDb}
                onSeek={(sec) => {
                  onSeek(sec);
                  const curSpan = Math.min(30, Math.max(1, viewEndSec - viewStartSec));
                  const s = Math.max(0, Math.min(totalDur - curSpan, sec - curSpan * 0.5));
                  onChangeViewRange(s, Math.min(totalDur, s + curSpan));
                }}
                onAddSelection={onAddSelection}
                onSelectSelection={onSelectSelection}
                onTriageSelection={onTriageSelection}
                onDeleteSelection={onDeleteSelection}
                onPlaySelection={onPlaySelection}
                onPlaySelectionLoop={onPlaySelectionLoop}
                onRunQuickDetector={triggerDetectorRun}
                onInspectDetection={onInspectDetection}
              />
            </div>
          </div>
        )}

        {(submode === 'studio' || submode === 'mel' || submode === 'pcen') && (
          <>
            <WaveformStrip
              waveform={waveform}
              playheadSec={playheadSec}
              onSeek={onSeek}
              height={54}
              globalPeak={globalWaveformPeak}
              sampleRepr={summary.sampleRepr}
              viewStartSec={viewStartSec}
              viewEndSec={viewEndSec}
              totalDurationSec={totalDur}
              onChangeViewRange={onChangeViewRange}
            />
            <div className="flex-1 min-h-0">
              <SpectrogramCanvas
                tile={tile}
                underlayTile={ltsaTile}
                params={params}
                totalDurationSec={totalDur}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                freqMinHz={freqMinHz}
                freqMaxHz={freqMaxHz}
                activeTool={activeTool}
                playheadSec={playheadSec}
                selections={selections}
                selectedRowId={selectedRowId}
                hits={hits}
                contours={telemetry?.accepted_contours}
                vetoedCandidates={telemetry?.vetoed_candidates}
                densityHistogram={densityHistogram}
                segmentationMask={segmentationMask}
                showOverlays={showOverlays}
                overlayMode={overlayMode}
                activeProgress={activeProgress}
                yAxisScale={submode === 'mel' ? 'mel' : undefined}
                dbUnitLabel={dbUnitLabel}
                pitchContour={pitchEnabled ? pitchContour : null}
                traceMode={traceMode}
                tracedPoints={tracedPoints}
                onAddTracePoint={(pt) => setTracedPoints((prev) => [...prev, pt])}
                onFinishTrace={() => void handleAnalyzeTrace()}
                title={`${title}${submode !== 'studio' ? ` (${submode.toUpperCase()})` : ''}`}
                onChangeParams={onChangeParams}
                onChangeViewRange={onChangeViewRange}
                onChangeFreqRange={onChangeFreqRange}
                onAutoDb={onAutoDb}
                onScrubbingChange={onScrubbingChange}
                onSeek={onSeek}
                onAddSelection={onAddSelection}
                onSelectSelection={onSelectSelection}
                onTriageSelection={onTriageSelection}
                onDeleteSelection={onDeleteSelection}
                onPlaySelection={onPlaySelection}
                onPlaySelectionLoop={onPlaySelectionLoop}
                onRunQuickDetector={triggerDetectorRun}
                onInspectDetection={onInspectDetection}
              />
            </div>
          </>
        )}

        {submode === 'glassbox' && (
          <GlassBoxPanel
            summary={summary}
            tile={tile}
            ltsaTile={ltsaTile}
            waveform={waveform}
            params={params}
            channel={channel}
            viewStartSec={viewStartSec}
            viewEndSec={viewEndSec}
            freqMinHz={freqMinHz}
            freqMaxHz={freqMaxHz}
            activeTool={activeTool}
            playheadSec={playheadSec}
            selections={selections}
            selectedRowId={selectedRowId}
            hits={hits}
            telemetry={telemetry}
            groundTruth={groundTruth}
            syntheticSceneMeta={syntheticSceneMeta}
            densityHistogram={densityHistogram}
            globalWaveformPeak={globalWaveformPeak}
            showOverlays={showOverlays}
            overlayMode={overlayMode}
            activeProgress={activeProgress}
            dbUnitLabel={dbUnitLabel}
            lastDetectorConfig={lastDetectorConfig}
            onChangeParams={onChangeParams}
            onChangeViewRange={onChangeViewRange}
            onChangeFreqRange={onChangeFreqRange}
            onAutoDb={onAutoDb}
            onScrubbingChange={onScrubbingChange}
            onSeek={onSeek}
            onAddSelection={onAddSelection}
            onSelectSelection={onSelectSelection}
            onTriageSelection={onTriageSelection}
            onDeleteSelection={onDeleteSelection}
            onPlaySelection={onPlaySelection}
            onPlaySelectionLoop={onPlaySelectionLoop}
            onInspectDetection={(tgt) => onInspectDetection?.(tgt)}
            onLoadSyntheticScene={async (sid, snr) => {
              if (onLoadSyntheticScene) await onLoadSyntheticScene(sid, snr);
            }}
            onClearGroundTruth={() => onClearGroundTruth?.()}
            onRunDetectorQuick={(detId, snrOverride) =>
              onRunDetector(detId ?? detectorMethod, snrOverride ?? detectorSnrDb, {
                lowHz: detLowHz,
                highHz: detHighHz,
                scope: detScope,
                replace: true,
                paramsJson: JSON.stringify(detAdvancedParams),
              })
            }
          />
        )}

        {submode === 'waveform' && (
          <div className="flex-1 min-h-0 flex flex-col bg-[var(--bg-app)]">
            <SharedOverviewMinimap
              totalDurationSec={totalDur}
              viewStartSec={viewStartSec}
              viewEndSec={viewEndSec}
              playheadSec={playheadSec}
              hits={hits}
              selections={selections}
              selectedRowId={selectedRowId}
              densityHistogram={densityHistogram}
              activeProgress={activeProgress}
              onChangeViewRange={onChangeViewRange}
              onScrubbingChange={onScrubbingChange}
            />
            <div className="flex-1 min-h-0 flex flex-col p-3 gap-2">
              <div className="flex items-center justify-between text-[11px] font-mono-num text-[var(--text-muted)]">
                <span>Full-Resolution Amplitude &amp; RMS Waveform ({viewStartSec.toFixed(2)}–{viewEndSec.toFixed(2)} s)</span>
                <span>SR {summary.sampleRateHz.toLocaleString()} Hz · {summary.bitDepth}-bit</span>
              </div>
              <div className="flex-1 min-h-0 rounded-md border border-[var(--border)] overflow-hidden flex">
                <WaveformStrip
                  waveform={waveform}
                  playheadSec={playheadSec}
                  onSeek={onSeek}
                  fullHeight
                  globalPeak={globalWaveformPeak}
                  sampleRepr={summary.sampleRepr}
                  viewStartSec={viewStartSec}
                  viewEndSec={viewEndSec}
                  totalDurationSec={totalDur}
                  onChangeViewRange={onChangeViewRange}
                />
              </div>
            </div>
          </div>
        )}

        {submode === 'welch' && (
          <div className="flex-1 min-h-0 flex flex-col p-4 bg-[var(--bg-app)] gap-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-[13px] font-semibold text-[var(--text-primary)] m-0">
                  Welch Power Spectral Density — Mean vs. Unbiased Median-Welch (+1.59 dB)
                </h2>
                <p className="text-[11px] text-[var(--text-muted)] m-0">
                  Active mode: {params.welchMode === 'median' ? 'Unbiased Median (+1.59 dB)' : 'ISO Arithmetic Mean'} ·{' '}
                  {dbUnitLabel} · Window {viewStartSec.toFixed(2)}–{viewEndSec.toFixed(2)} s
                </p>
              </div>
              <div className="flex items-center gap-1 p-0.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] text-[11px]">
                <button
                  type="button"
                  onClick={() => onChangeParams({ welchMode: 'mean' })}
                  className={`px-2 py-0.5 rounded-xs ${
                    params.welchMode === 'mean'
                      ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                      : 'text-[var(--text-muted)]'
                  }`}
                >
                  Mean
                </button>
                <button
                  type="button"
                  onClick={() => onChangeParams({ welchMode: 'median' })}
                  className={`px-2 py-0.5 rounded-xs ${
                    params.welchMode === 'median'
                      ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                      : 'text-[var(--text-muted)]'
                  }`}
                >
                  Median (+1.59 dB)
                </button>
              </div>
            </div>

            <div
              ref={welchContainerRef}
              className="flex-1 min-h-0 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] p-3 flex flex-col relative"
              title="Wheel: zoom time · Shift+Wheel: pan time · Alt+Wheel: zoom frequency band"
            >
              {welchHover && (
                <div className="absolute top-5 right-5 z-10 px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)]/95 border border-[var(--border-strong)] text-[10.5px] font-mono-num text-[var(--text-primary)] pointer-events-none shadow-sm">
                  {welchHover.f >= 1000
                    ? `${(welchHover.f / 1000).toFixed(2)} kHz`
                    : `${Math.round(welchHover.f)} Hz`}{' '}
                  · Mean {welchHover.meanDb.toFixed(1)} dB · Median {welchHover.medianDb.toFixed(1)} dB
                </div>
              )}
              <svg
                viewBox="0 0 680 280"
                className="w-full flex-1 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs cursor-crosshair"
                onMouseMove={(e) => {
                  if (welchProfile.length < 2) return;
                  const rect = e.currentTarget.getBoundingClientRect();
                  const svgX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 680;
                  if (svgX < 48 || svgX > 660) {
                    setWelchHover(null);
                    return;
                  }
                  const frac = Math.max(0, Math.min(1, (svgX - 48) / 612));
                  const idx = Math.min(
                    welchProfile.length - 1,
                    Math.max(0, Math.round(frac * (welchProfile.length - 1))),
                  );
                  const pt = welchProfile[idx];
                  const px = 48 + (idx / (welchProfile.length - 1)) * 612;
                  const dbSpan = Math.max(1, params.maxDb - params.minDb);
                  const yMean = 240 - Math.max(0, Math.min(1, (pt.meanDb - params.minDb) / dbSpan)) * 220;
                  const yMedian =
                    240 - Math.max(0, Math.min(1, (pt.medianDb - params.minDb) / dbSpan)) * 220;
                  setWelchHover({
                    x: px,
                    yMean,
                    yMedian,
                    f: pt.f,
                    meanDb: pt.meanDb,
                    medianDb: pt.medianDb,
                  });
                }}
                onMouseLeave={() => setWelchHover(null)}
              >
                {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                  const y = 20 + f * 220;
                  const db = params.maxDb - f * (params.maxDb - params.minDb);
                  return (
                    <g key={f}>
                      <line x1="48" y1={y} x2="660" y2={y} stroke="var(--border)" strokeDasharray="3 3" />
                      <text x="42" y={y + 3} textAnchor="end" fill="var(--text-muted)" fontSize="9">
                        {db.toFixed(0)}
                      </text>
                    </g>
                  );
                })}
                {welchProfile.length > 1 && (
                  <>
                    <polyline
                      fill="none"
                      stroke="var(--text-muted)"
                      strokeWidth={params.welchMode === 'mean' ? 2.2 : 1.2}
                      strokeDasharray={params.welchMode === 'mean' ? undefined : '4 2'}
                      points={welchProfile
                        .map((pt, i) => {
                          const x = 48 + (i / (welchProfile.length - 1)) * 612;
                          const norm = (pt.meanDb - params.minDb) / Math.max(1, params.maxDb - params.minDb);
                          const y = 240 - Math.max(0, Math.min(1, norm)) * 220;
                          return `${x.toFixed(1)},${y.toFixed(1)}`;
                        })
                        .join(' ')}
                    />
                    <polyline
                      fill="none"
                      stroke="var(--accent)"
                      strokeWidth={params.welchMode === 'median' ? 2.4 : 1.3}
                      points={welchProfile
                        .map((pt, i) => {
                          const x = 48 + (i / (welchProfile.length - 1)) * 612;
                          const norm = (pt.medianDb - params.minDb) / Math.max(1, params.maxDb - params.minDb);
                          const y = 240 - Math.max(0, Math.min(1, norm)) * 220;
                          return `${x.toFixed(1)},${y.toFixed(1)}`;
                        })
                        .join(' ')}
                    />
                  </>
                )}
                {welchHover && (
                  <g className="pointer-events-none">
                    <line
                      x1={welchHover.x}
                      y1={20}
                      x2={welchHover.x}
                      y2={240}
                      stroke="var(--accent)"
                      strokeWidth="1"
                      strokeDasharray="3 3"
                    />
                    <circle cx={welchHover.x} cy={welchHover.yMean} r="3" fill="var(--text-muted)" />
                    <circle cx={welchHover.x} cy={welchHover.yMedian} r="3.5" fill="var(--accent)" />
                  </g>
                )}
                <text x="354" y="268" textAnchor="middle" fill="var(--text-muted)" fontSize="10">
                  Frequency ({((welchProfile[0]?.f ?? freqMinHz) / 1000).toFixed(2)} –{' '}
                  {((welchProfile[welchProfile.length - 1]?.f ?? Math.min(nyqHz, freqMaxHz)) / 1000).toFixed(2)} kHz)
                </text>
              </svg>
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono-num mt-2">
                <div className="flex items-center gap-4">
                  <span className="text-[var(--text-muted)]">— Arithmetic Mean Welch</span>
                  <span className="text-[var(--accent)]">— Unbiased Median-Welch (+1.59 dB)</span>
                </div>
                <span className="text-[10px] text-[var(--text-muted)]">
                  Wheel: Time Zoom · Shift+Wheel: Pan · Alt+Wheel: Freq Zoom
                </span>
              </div>
            </div>
          </div>
        )}

        {submode === 'triton' && (
          <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 grid-rows-2 gap-px bg-[var(--border)]">
            {/* Panel 1: Real Rust LTSA Overview with Interactive Zoom + Cyan Detail Viewport Bracket */}
            <div className="lg:col-span-8 bg-[var(--bg-app)] flex flex-col min-h-0">
              <div className="h-6 px-2.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[10px] font-mono-num text-[var(--text-muted)]">
                <span>1 · LONG-TERM SPECTRAL AVERAGE (LTSA)</span>
                <div className="flex items-center gap-2">
                  <span>
                    {effTritonLtsaStart.toFixed(1)}–{effTritonLtsaEnd.toFixed(1)} s
                  </span>
                  {isTritonLtsaZoomed && (
                    <button
                      type="button"
                      onClick={() => {
                        setTritonLtsaStart(0);
                        setTritonLtsaEnd(totalDur);
                      }}
                      className="px-1.5 py-0.2 rounded-xs bg-[var(--accent-soft)] border border-[var(--accent)]/40 text-[var(--accent)] hover:opacity-85 text-[9.5px] font-semibold"
                      title="Reset LTSA Overview to Full Recording"
                    >
                      Fit
                    </button>
                  )}
                </div>
              </div>
              <div className="flex-1 min-h-0">
                <SpectrogramCanvas
                  tile={ltsaTile ?? tile}
                  params={params}
                  totalDurationSec={totalDur}
                  viewStartSec={effTritonLtsaStart}
                  viewEndSec={effTritonLtsaEnd}
                  detailViewportRange={[viewStartSec, viewEndSec]}
                  freqMinHz={freqMinHz}
                  freqMaxHz={freqMaxHz}
                  activeTool={activeTool}
                  playheadSec={playheadSec}
                  selections={selections}
                  selectedRowId={selectedRowId}
                  hits={hits}
                  showOverlays={showOverlays}
                  activeProgress={activeProgress}
                  dbUnitLabel={dbUnitLabel}
                  title={`${title} (LTSA)`}
                  showMinimap={false}
                  showColorbar={false}
                  compact
                  onChangeParams={onChangeParams}
                  onChangeViewRange={(s, e) => {
                    setTritonLtsaStart(s);
                    setTritonLtsaEnd(e);
                  }}
                  onChangeFreqRange={onChangeFreqRange}
                  onAutoDb={onAutoDb}
                  onScrubbingChange={onScrubbingChange}
                  onSeek={(sec) => {
                    onSeek(sec);
                    const span = Math.max(0.25, viewEndSec - viewStartSec);
                    const nextStart = Math.max(0, Math.min(totalDur - span, sec - span * 0.5));
                    onChangeViewRange(nextStart, Math.min(totalDur, nextStart + span));
                  }}
                  onAddSelection={onAddSelection}
                  onSelectSelection={onSelectSelection}
                  onTriageSelection={onTriageSelection}
                  onDeleteSelection={onDeleteSelection}
                  onPlaySelection={onPlaySelection}
                  onPlaySelectionLoop={onPlaySelectionLoop}
                />
              </div>
            </div>

            {/* Panel 2: Mean / Median Welch Power Spectrum */}
            <div className="lg:col-span-4 bg-[var(--bg-surface)] flex flex-col min-h-0 p-2.5">
              <div className="text-[10px] font-mono-num text-[var(--text-muted)] mb-2 flex items-center justify-between">
                <span>2 · POWER SPECTRUM ({params.welchMode === 'median' ? 'MEDIAN +1.59 dB' : 'MEAN WELCH'})</span>
                <span>{dbUnitLabel}</span>
              </div>
              <svg viewBox="0 0 260 150" className="w-full flex-1">
                <rect x="32" y="8" width="218" height="120" fill="var(--canvas-bg)" stroke="var(--border)" />
                {[0, 0.5, 1].map((frac) => {
                  const y = 12 + frac * 112;
                  const dbVal = params.maxDb - frac * (params.maxDb - params.minDb);
                  return (
                    <g key={frac}>
                      <line x1="32" y1={y} x2="250" y2={y} stroke="var(--border)" strokeDasharray="2 3" strokeOpacity="0.6" />
                      <text x="29" y={y + 3} textAnchor="end" fill="var(--text-muted)" fontSize="8" fontFamily="JetBrains Mono, monospace">
                        {Math.round(dbVal)}
                      </text>
                    </g>
                  );
                })}
                {welchProfile.length > 1 && (
                  <polyline
                    fill="none"
                    stroke="var(--accent)"
                    strokeWidth="1.6"
                    points={welchProfile
                      .map((pt, i) => {
                        const x = 32 + (i / (welchProfile.length - 1)) * 218;
                        const db = params.welchMode === 'median' ? pt.medianDb : pt.meanDb;
                        const norm = (db - params.minDb) / Math.max(1, params.maxDb - params.minDb);
                        const y = 124 - Math.max(0, Math.min(1, norm)) * 112;
                        return `${x.toFixed(1)},${y.toFixed(1)}`;
                      })
                      .join(' ')}
                  />
                )}
                <text x="141" y="144" textAnchor="middle" fill="var(--text-muted)" fontSize="9">
                  Frequency ({((welchProfile[0]?.f ?? freqMinHz) / 1000).toFixed(1)} –{' '}
                  {((welchProfile[welchProfile.length - 1]?.f ?? Math.min(nyqHz, freqMaxHz)) / 1000).toFixed(1)} kHz)
                </text>
              </svg>
            </div>

            {/* Panel 3: High-Res Detail Spectrogram */}
            <div className="lg:col-span-8 bg-[var(--bg-app)] flex flex-col min-h-0">
              <div className="h-6 px-2.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[10px] font-mono-num text-[var(--text-muted)]">
                <span>3 · HIGH-RESOLUTION SPECTROGRAM (NFFT {params.nfft})</span>
                <span>{params.colormap.toUpperCase()}</span>
              </div>
              <div className="flex-1 min-h-0">
                <SpectrogramCanvas
                  tile={tile}
                  underlayTile={ltsaTile}
                  params={params}
                  totalDurationSec={totalDur}
                  viewStartSec={viewStartSec}
                  viewEndSec={viewEndSec}
                  freqMinHz={freqMinHz}
                  freqMaxHz={freqMaxHz}
                  activeTool={activeTool}
                  playheadSec={playheadSec}
                  selections={selections}
                  selectedRowId={selectedRowId}
                  hits={hits}
                  segmentationMask={segmentationMask}
                  showOverlays={showOverlays}
                  overlayMode={overlayMode}
                  activeProgress={activeProgress}
                  dbUnitLabel={dbUnitLabel}
                  pitchContour={pitchEnabled ? pitchContour : null}
                  traceMode={traceMode}
                  tracedPoints={tracedPoints}
                  onAddTracePoint={(pt) => setTracedPoints((prev) => [...prev, pt])}
                  onFinishTrace={() => void handleAnalyzeTrace()}
                  title={`${title} (Triton Detail)`}
                  showMinimap={false}
                  compact
                  onChangeParams={onChangeParams}
                  onChangeViewRange={onChangeViewRange}
                  onChangeFreqRange={onChangeFreqRange}
                  onAutoDb={onAutoDb}
                  onScrubbingChange={onScrubbingChange}
                  onSeek={(sec) => {
                    onSeek(sec);
                    const span = Math.max(0.25, viewEndSec - viewStartSec);
                    const nextStart = Math.max(0, Math.min(totalDur - span, sec - span * 0.5));
                    onChangeViewRange(nextStart, Math.min(totalDur, nextStart + span));
                  }}
                  onAddSelection={onAddSelection}
                  onSelectSelection={onSelectSelection}
                  onTriageSelection={onTriageSelection}
                  onDeleteSelection={onDeleteSelection}
                  onPlaySelection={onPlaySelection}
                  onPlaySelectionLoop={onPlaySelectionLoop}
                />
              </div>
            </div>

            {/* Panel 4: Synchronized Waveform & Telemetry */}
            <div className="lg:col-span-4 bg-[var(--bg-surface)] flex flex-col min-h-0">
              <div className="h-6 px-2.5 border-b border-[var(--border)] flex items-center text-[10px] font-mono-num text-[var(--text-muted)]">
                4 · TIME-SERIES WAVEFORM
              </div>
              <div className="flex-1 flex flex-col justify-center p-2">
                <WaveformStrip
                  waveform={waveform}
                  playheadSec={playheadSec}
                  onSeek={onSeek}
                  height={96}
                  globalPeak={globalWaveformPeak}
                  sampleRepr={summary.sampleRepr}
                  viewStartSec={viewStartSec}
                  viewEndSec={viewEndSec}
                  totalDurationSec={totalDur}
                  onChangeViewRange={onChangeViewRange}
                />
                <div className="mt-2 grid grid-cols-2 gap-1.5 text-[10px] font-mono-num text-[var(--text-muted)] px-1">
                  <div>SR: {summary.sampleRateHz.toLocaleString()} Hz</div>
                  <div>CH: {summary.channels}</div>
                  <div>Selections: {selections.length}</div>
                  <div>Hits: {hits.length}</div>
                </div>
              </div>
            </div>
          </div>
        )}

        {submode === 'multiline' && (
          <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
            <SharedOverviewMinimap
              totalDurationSec={totalDur}
              viewStartSec={viewStartSec}
              viewEndSec={viewEndSec}
              playheadSec={playheadSec}
              hits={hits}
              selections={selections}
              selectedRowId={selectedRowId}
              densityHistogram={densityHistogram}
              activeProgress={activeProgress}
              onChangeViewRange={onChangeViewRange}
              onScrubbingChange={onScrubbingChange}
            />
            <div className="flex-1 min-h-0 flex flex-col gap-px bg-[var(--border)] overflow-hidden">
              {multiLineSlices.map((item, i) => (
                <div key={i} className="flex-1 min-h-0 bg-[var(--bg-app)]">
                  <SpectrogramCanvas
                    tile={item.slice}
                    underlayTile={ltsaTile}
                    params={params}
                    totalDurationSec={totalDur}
                    viewStartSec={item.viewStart}
                    viewEndSec={item.viewEnd}
                    freqMinHz={freqMinHz}
                    freqMaxHz={freqMaxHz}
                    activeTool={activeTool}
                    playheadSec={playheadSec}
                    selections={selections}
                    selectedRowId={selectedRowId}
                    hits={hits}
                    showOverlays={showOverlays}
                    activeProgress={activeProgress}
                    title={`${title} Row ${i + 1}`}
                    showMinimap={false}
                    showColorbar={i === 0}
                    compact
                    onChangeParams={onChangeParams}
                    onChangeViewRange={(nextRowStart, nextRowEnd) => {
                      const rowSpan = Math.max(1e-6, item.viewEnd - item.viewStart);
                      const nextRowSpan = Math.max(1e-6, nextRowEnd - nextRowStart);
                      const fullSpan = Math.max(0.05, viewEndSec - viewStartSec);
                      if (Math.abs(nextRowSpan - rowSpan) / rowSpan > 0.01) {
                        const factor = nextRowSpan / rowSpan;
                        const anchor = 0.5 * (nextRowStart + nextRowEnd);
                        const newFullSpan = Math.max(0.25, Math.min(totalDur, fullSpan * factor));
                        const ratio = Math.max(0, Math.min(1, (anchor - viewStartSec) / fullSpan));
                        let nextStart = anchor - ratio * newFullSpan;
                        let nextEnd = nextStart + newFullSpan;
                        if (nextStart < 0) {
                          nextEnd -= nextStart;
                          nextStart = 0;
                        }
                        if (nextEnd > totalDur) {
                          nextStart = Math.max(0, nextStart - (nextEnd - totalDur));
                          nextEnd = totalDur;
                        }
                        onChangeViewRange(nextStart, nextEnd);
                      } else {
                        const delta = nextRowStart - item.viewStart;
                        const nextStart = Math.max(
                          0,
                          Math.min(totalDur - fullSpan, viewStartSec + delta),
                        );
                        onChangeViewRange(nextStart, Math.min(totalDur, nextStart + fullSpan));
                      }
                    }}
                    onChangeFreqRange={onChangeFreqRange}
                    onAutoDb={onAutoDb}
                    onScrubbingChange={onScrubbingChange}
                    onSeek={onSeek}
                    onAddSelection={onAddSelection}
                    onSelectSelection={onSelectSelection}
                    onTriageSelection={onTriageSelection}
                    onDeleteSelection={onDeleteSelection}
                    onPlaySelection={onPlaySelection}
                    onPlaySelectionLoop={onPlaySelectionLoop}
                  />
                </div>
              ))}
            </div>
          </div>
        )}

        {submode === 'raven' && (
          <div className="flex-1 min-h-0 flex flex-col">
            <div className="flex-[3] min-h-0 flex flex-col">
              <WaveformStrip
                waveform={waveform}
                playheadSec={playheadSec}
                onSeek={onSeek}
                height={46}
                globalPeak={globalWaveformPeak}
                sampleRepr={summary.sampleRepr}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                totalDurationSec={totalDur}
                onChangeViewRange={onChangeViewRange}
              />
              <div className="flex-1 min-h-0">
                <SpectrogramCanvas
                  tile={tile}
                  underlayTile={ltsaTile}
                  params={params}
                  totalDurationSec={totalDur}
                  viewStartSec={viewStartSec}
                  viewEndSec={viewEndSec}
                  freqMinHz={freqMinHz}
                  freqMaxHz={freqMaxHz}
                  activeTool={activeTool}
                  playheadSec={playheadSec}
                  selections={selections}
                  selectedRowId={selectedRowId}
                  hits={hits}
                  densityHistogram={densityHistogram}
                  segmentationMask={segmentationMask}
                  showOverlays={showOverlays}
                  activeProgress={activeProgress}
                  dbUnitLabel={dbUnitLabel}
                  title={`${title} (Raven Pro)`}
                  onChangeParams={onChangeParams}
                  onChangeViewRange={onChangeViewRange}
                  onChangeFreqRange={onChangeFreqRange}
                  onAutoDb={onAutoDb}
                  onScrubbingChange={onScrubbingChange}
                  onSeek={onSeek}
                  onAddSelection={onAddSelection}
                  onSelectSelection={onSelectSelection}
                  onTriageSelection={onTriageSelection}
                  onDeleteSelection={onDeleteSelection}
                  onPlaySelection={onPlaySelection}
                  onPlaySelectionLoop={onPlaySelectionLoop}
                />
              </div>
            </div>
            <div className="flex-[2] min-h-[140px] border-t border-[var(--border-strong)] bg-[var(--bg-surface)] flex flex-col overflow-hidden">
              <div className="h-8 px-3 border-b border-[var(--border)] flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-semibold text-[var(--text-primary)]">
                    Raven Pro Selection Table ({selections.length.toLocaleString()} rows)
                  </span>
                  {selections.length > 100 && (
                    <div className="flex items-center gap-1 text-[10px] font-mono-num text-[var(--text-muted)]">
                      <button
                        type="button"
                        disabled={ravenPage === 0}
                        onClick={() => setRavenPage((p) => Math.max(0, p - 1))}
                        className="px-1.5 py-0.5 rounded-xs border border-[var(--border)] bg-[var(--bg-elevated)] disabled:opacity-40"
                      >
                        Prev
                      </button>
                      <span>
                        Page {ravenPage + 1} / {Math.max(1, Math.ceil(selections.length / 100))}
                      </span>
                      <button
                        type="button"
                        disabled={(ravenPage + 1) * 100 >= selections.length}
                        onClick={() =>
                          setRavenPage((p) =>
                            Math.min(Math.max(0, Math.ceil(selections.length / 100) - 1), p + 1),
                          )
                        }
                        className="px-1.5 py-0.5 rounded-xs border border-[var(--border)] bg-[var(--bg-elevated)] disabled:opacity-40"
                      >
                        Next
                      </button>
                    </div>
                  )}
                </div>
                <button
                  type="button"
                  onClick={onExportRaven}
                  className="px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] flex items-center gap-1"
                >
                  <Download className="w-3 h-3" />
                  Export .txt (Raven TSV)
                </button>
              </div>
              <div className="flex-1 overflow-auto">
                <table className="w-full text-left text-[11px] border-collapse">
                  <thead className="sticky top-0 bg-[var(--bg-elevated)] border-b border-[var(--border)] text-[10px] text-[var(--text-muted)] uppercase">
                    <tr>
                      <th className="py-1.5 px-2.5">#</th>
                      <th className="py-1.5 px-2.5">Begin (s)</th>
                      <th className="py-1.5 px-2.5">End (s)</th>
                      <th className="py-1.5 px-2.5">Low–High (Hz)</th>
                      <th className="py-1.5 px-2.5">Peak (Hz)</th>
                      <th className="py-1.5 px-2.5">Annotation</th>
                      <th className="py-1.5 px-2.5 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {selections.slice(ravenPage * 100, (ravenPage + 1) * 100).map((s, idx) => (
                      <tr
                        key={s.id}
                        onClick={() => {
                          onSelectSelection(s.id);
                          onSeek(s.beginTimeSec);
                        }}
                        className={`border-b border-[var(--border)]/60 cursor-pointer ${
                          s.id === selectedRowId ? 'bg-[var(--accent-soft)]' : 'hover:bg-[var(--bg-hover)]'
                        }`}
                      >
                        <td className="py-1 px-2.5 font-mono-num">{ravenPage * 100 + idx + 1}</td>
                        <td className="py-1 px-2.5 font-mono-num">{s.beginTimeSec.toFixed(3)}</td>
                        <td className="py-1 px-2.5 font-mono-num">{s.endTimeSec.toFixed(3)}</td>
                        <td className="py-1 px-2.5 font-mono-num">
                          {s.lowFreqHz}–{s.highFreqHz}
                        </td>
                        <td className="py-1 px-2.5 font-mono-num">{s.peakFreqHz}</td>
                        <td className="py-1 px-2.5">{s.species !== 'Unassigned' ? s.species : s.label}</td>
                        <td className="py-1 px-2.5 text-right" onClick={(e) => e.stopPropagation()}>
                          <div className="inline-flex items-center gap-1">
                            <button
                              type="button"
                              onClick={() => onPlaySelection(s)}
                              className="p-0.5 text-[var(--accent)]"
                              title="Play Selection"
                            >
                              <Play className="w-3 h-3" />
                            </button>
                            <button
                              type="button"
                              onClick={() => onTriageSelection(s.id, 'accepted')}
                              className="p-0.5 text-[var(--ok)]"
                              title="Accept"
                            >
                              <Check className="w-3 h-3" />
                            </button>
                            <button
                              type="button"
                              onClick={() => onTriageSelection(s.id, 'rejected')}
                              className="p-0.5 text-[var(--err)]"
                              title="Reject"
                            >
                              <X className="w-3 h-3" />
                            </button>
                            <button
                              type="button"
                              onClick={() => onDeleteSelection(s.id)}
                              className="p-0.5 text-[var(--text-muted)] hover:text-[var(--err)]"
                              title="Delete"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {submode === 'surface3d' && (
          <div className="flex-1 min-h-0">
            <Surface3DCanvas
              tile={tile}
              params={params}
              viewStartSec={viewStartSec}
              viewEndSec={viewEndSec}
              freqMinHz={freqMinHz}
              freqMaxHz={freqMaxHz}
            />
          </div>
        )}

        {submode === 'wavelet' && (
          <div className="flex-1 min-h-0 flex flex-col">
            <div className="h-7 px-3 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[11px] text-[var(--text-muted)]">
              <span>Morlet Continuous Wavelet Scalogram (Multi-Resolution Transient Analysis)</span>
              <span className="font-mono-num">ω₀ = 6.0 · Log-Scale</span>
            </div>
            <div className="flex-1 min-h-0">
              <SpectrogramCanvas
                tile={tile}
                underlayTile={ltsaTile}
                params={params}
                totalDurationSec={totalDur}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                freqMinHz={freqMinHz}
                freqMaxHz={freqMaxHz}
                activeTool={activeTool}
                playheadSec={playheadSec}
                selections={selections}
                selectedRowId={selectedRowId}
                hits={hits}
                densityHistogram={densityHistogram}
                showOverlays={showOverlays}
                activeProgress={activeProgress}
                yAxisScale="log"
                dbUnitLabel={dbUnitLabel}
                title={`${title} (Wavelet)`}
                onChangeParams={onChangeParams}
                onChangeViewRange={onChangeViewRange}
                onChangeFreqRange={onChangeFreqRange}
                onAutoDb={onAutoDb}
                onScrubbingChange={onScrubbingChange}
                onSeek={onSeek}
                onAddSelection={onAddSelection}
                onSelectSelection={onSelectSelection}
                onTriageSelection={onTriageSelection}
                onDeleteSelection={onDeleteSelection}
                onPlaySelection={onPlaySelection}
                onPlaySelectionLoop={onPlaySelectionLoop}
              />
            </div>
          </div>
        )}

        {submode === 'cepstrogram' && (
          <div className="flex-1 min-h-0 flex flex-col">
            <div className="h-7 px-3 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[11px] text-[var(--text-muted)]">
              <span>Power Cepstrogram — Cepstrum (dB) Quefrency Domain (Sperm Whale IPI &amp; Harmonic Pitch Tracking)</span>
              <span className="font-mono-num">Y-Axis: Quefrency (ms)</span>
            </div>
            <div className="flex-1 min-h-0">
              <SpectrogramCanvas
                tile={tile}
                params={params}
                totalDurationSec={totalDur}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                freqMinHz={0}
                freqMaxHz={nyqHz}
                activeTool={activeTool}
                playheadSec={playheadSec}
                selections={selections}
                selectedRowId={selectedRowId}
                hits={hits}
                densityHistogram={densityHistogram}
                showOverlays={showOverlays}
                activeProgress={activeProgress}
                title={`${title} (Cepstrogram)`}
                yAxisUnit="ms"
                dbUnitLabel={dbUnitLabel}
                onChangeParams={onChangeParams}
                onChangeViewRange={onChangeViewRange}
                onAutoDb={onAutoDb}
                onScrubbingChange={onScrubbingChange}
                onSeek={onSeek}
                onAddSelection={onAddSelection}
                onSelectSelection={onSelectSelection}
                onTriageSelection={onTriageSelection}
                onDeleteSelection={onDeleteSelection}
                onPlaySelection={onPlaySelection}
                onPlaySelectionLoop={onPlaySelectionLoop}
              />
            </div>
          </div>
        )}

        {submode === 'compare' && (
          <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
            <div className="h-7 shrink-0 px-3 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[11px] text-[var(--text-muted)]">
              <div className="flex items-center gap-2">
                <span className="font-semibold text-[var(--text-primary)]">
                  Synchronized Compare A | B
                </span>
                <span className="font-mono-num text-[10px]">
                  {summary.channels >= 2 && compareMode === 'channel'
                    ? `Channel ${channel + 1} (A) vs Channel ${Math.min(summary.channels - 1, compareChannelB) + 1} (B)`
                    : `Processed / HPSS (${params.hpssMode}) (A) vs Raw Bypassed (B)`}
                </span>
              </div>
              <div className="flex items-center gap-2">
                {summary.channels >= 2 && (
                  <div className="inline-flex rounded-sm border border-[var(--border)] bg-[var(--bg-app)] p-0.5 text-[10px]">
                    <button
                      type="button"
                      onClick={() => setCompareMode('channel')}
                      className={`px-1.5 py-0.2 rounded-xs ${
                        compareMode === 'channel'
                          ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                          : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                      }`}
                    >
                      Ch A vs Ch B
                    </button>
                    <button
                      type="button"
                      onClick={() => setCompareMode('raw')}
                      className={`px-1.5 py-0.2 rounded-xs ${
                        compareMode === 'raw'
                          ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                          : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                      }`}
                    >
                      Active vs Raw
                    </button>
                  </div>
                )}
                {summary.channels > 2 && compareMode === 'channel' && (
                  <label className="flex items-center gap-1 text-[10.5px]">
                    Pane B Ch
                    <select
                      value={compareChannelB}
                      onChange={(e) => setCompareChannelB(Number(e.target.value))}
                      className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[10.5px] text-[var(--text-primary)]"
                    >
                      {Array.from({ length: summary.channels }, (_, i) => (
                        <option key={i} value={i}>
                          Ch {i + 1}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                {compareBusy && <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent)]" />}
              </div>
            </div>
            <SharedOverviewMinimap
              totalDurationSec={totalDur}
              viewStartSec={viewStartSec}
              viewEndSec={viewEndSec}
              playheadSec={playheadSec}
              hits={hits}
              selections={selections}
              selectedRowId={selectedRowId}
              densityHistogram={densityHistogram}
              activeProgress={activeProgress}
              onChangeViewRange={onChangeViewRange}
              onScrubbingChange={onScrubbingChange}
            />
            <div className="flex-1 min-h-0 grid grid-cols-1 md:grid-cols-2 gap-px bg-[var(--border)]">
              <div className="min-h-0 bg-[var(--bg-app)] flex flex-col relative">
                <div className="h-6 shrink-0 px-2.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[10px] font-mono-num">
                  <span className="flex items-center gap-1.5 text-[var(--text-primary)] font-semibold">
                    <span className="px-1.5 py-0.2 rounded-xs bg-[var(--accent-soft)] text-[var(--accent)]">A</span>
                    {summary.channels >= 2
                      ? `Channel ${channel + 1}`
                      : `Active DSP (HPSS: ${params.hpssMode})`}
                  </span>
                  <span className="text-[var(--text-muted)]">
                    {viewStartSec.toFixed(2)}–{viewEndSec.toFixed(2)} s
                  </span>
                </div>
                <div className="flex-1 min-h-0">
                  <SpectrogramCanvas
                    tile={tile}
                    underlayTile={ltsaTile}
                    params={params}
                    totalDurationSec={totalDur}
                    viewStartSec={viewStartSec}
                    viewEndSec={viewEndSec}
                    freqMinHz={freqMinHz}
                    freqMaxHz={freqMaxHz}
                    activeTool={activeTool}
                    playheadSec={playheadSec}
                    selections={selections}
                    selectedRowId={selectedRowId}
                    hits={hits}
                    segmentationMask={segmentationMask}
                    showOverlays={showOverlays}
                    pitchContour={pitchEnabled ? pitchContour : null}
                    traceMode={traceMode}
                    tracedPoints={tracedPoints}
                    onAddTracePoint={(pt) => setTracedPoints((prev) => [...prev, pt])}
                    onFinishTrace={() => void handleAnalyzeTrace()}
                    title={`${title} (A)`}
                    dbUnitLabel={dbUnitLabel}
                    showMinimap={false}
                    compact
                    onChangeParams={onChangeParams}
                    onChangeViewRange={onChangeViewRange}
                    onChangeFreqRange={onChangeFreqRange}
                    onAutoDb={onAutoDb}
                    onScrubbingChange={onScrubbingChange}
                    onSeek={onSeek}
                    onAddSelection={onAddSelection}
                    onSelectSelection={onSelectSelection}
                    onTriageSelection={onTriageSelection}
                    onDeleteSelection={onDeleteSelection}
                    onPlaySelection={onPlaySelection}
                    onPlaySelectionLoop={onPlaySelectionLoop}
                  />
                </div>
              </div>

              <div className="min-h-0 bg-[var(--bg-app)] flex flex-col relative">
                <div className="h-6 shrink-0 px-2.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[10px] font-mono-num">
                  <span className="flex items-center gap-1.5 text-[var(--text-primary)] font-semibold">
                    <span className="px-1.5 py-0.2 rounded-xs bg-[var(--warn-soft)] text-[var(--warn)]">B</span>
                    {summary.channels >= 2 && compareMode === 'channel'
                      ? `Channel ${Math.min(summary.channels - 1, compareChannelB) + 1}`
                      : 'Raw Unfiltered Reference'}
                    {compareTileBSilent && (
                      <button
                        type="button"
                        onClick={() => setCompareMode('raw')}
                        className="px-1.5 py-0.2 rounded-xs bg-[var(--warn-soft)] border border-[var(--warn)]/50 text-[var(--warn)] hover:bg-[var(--warn)]/20 font-medium text-[9.5px] cursor-pointer"
                      >
                        Ch {Math.min(summary.channels - 1, compareChannelB) + 1} silent — Switch to Active vs Raw
                      </button>
                    )}
                  </span>
                  <span className="text-[var(--text-muted)]">
                    {params.minDb.toFixed(0)}..{params.maxDb.toFixed(0)} dB synced
                  </span>
                </div>
                <div className="flex-1 min-h-0">
                  <SpectrogramCanvas
                    tile={compareTileB ?? tile}
                    underlayTile={ltsaTile}
                    params={params}
                    totalDurationSec={totalDur}
                    viewStartSec={viewStartSec}
                    viewEndSec={viewEndSec}
                    freqMinHz={freqMinHz}
                    freqMaxHz={freqMaxHz}
                    activeTool={activeTool}
                    playheadSec={playheadSec}
                    selections={selections}
                    selectedRowId={selectedRowId}
                    hits={hits}
                    showOverlays={showOverlays}
                    title={`${title} (B)`}
                    dbUnitLabel={dbUnitLabel}
                    showMinimap={false}
                    compact
                    onChangeParams={onChangeParams}
                    onChangeViewRange={onChangeViewRange}
                    onChangeFreqRange={onChangeFreqRange}
                    onAutoDb={onAutoDb}
                    onScrubbingChange={onScrubbingChange}
                    onSeek={onSeek}
                    onAddSelection={onAddSelection}
                    onSelectSelection={onSelectSelection}
                    onTriageSelection={onTriageSelection}
                    onDeleteSelection={onDeleteSelection}
                    onPlaySelection={onPlaySelection}
                    onPlaySelectionLoop={onPlaySelectionLoop}
                  />
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      <DetectorConfigDrawer
        open={configDrawerOpen}
        detectorId={detectorMethod}
        params={detAdvancedParams}
        running={detectorBusy}
        scope={detScope}
        rangeStartSec={rangeStartSec}
        rangeEndSec={rangeEndSec}
        durationSec={totalDur}
        onChangeScope={setDetScope}
        onChangeRange={(s, e) => {
          setRangeStartSec(s);
          setRangeEndSec(e);
        }}
        onChangeParams={setDetAdvancedParams}
        onClose={() => setConfigDrawerOpen(false)}
        onRun={triggerDetectorRun}
        onExportTpws={() => void sonicBackend.exportTpwsMat(summary?.name)}
      />
    </div>
  );
};
