import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AudioWaveform,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock,
  Download,
  Eraser,
  Eye,
  EyeOff,
  FolderOpen,
  Hand,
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
import { SpectrogramCanvas } from '../components/SpectrogramCanvas';
import { Surface3DCanvas } from '../components/Surface3DCanvas';
import { WaveformStrip } from '../components/WaveformStrip';
import { buildDefaultDetectorParams } from '../data/detectorSchemas';
import type {
  AudioSummary,
  CalibrationState,
  DetectorHit,
  DetectorScope,
  DspParams,
  PcenParams,
  PitchContourResult,
  ProgressEventPayload,
  SegmentationScanResult,
  SelectionRow,
  SpectrogramTile,
  SubModeId,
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

interface WorkspaceViewProps {
  submode: SubModeId;
  summary: AudioSummary | null;
  tile: SpectrogramTile | null;
  ltsaTile: SpectrogramTile | null;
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
    },
  ) => void;
  onCancelDetector?: () => void;
  onExportRaven: () => void;
  onLoadDemo: (idx: 1 | 2 | 3) => void;
  onOpenFile: () => void;
}

const SUBMODES: { id: SubModeId; label: string }[] = [
  { id: 'studio', label: 'Spectrogram' },
  { id: 'ltsa', label: 'LTSA' },
  { id: 'multiline', label: 'Multi-Line' },
  { id: 'mel', label: 'Mel' },
  { id: 'pcen', label: 'PCEN' },
  { id: 'wavelet', label: 'Wavelet' },
  { id: 'cepstrogram', label: 'Cepstrogram' },
  { id: 'surface3d', label: '3D Surface' },
  { id: 'waveform', label: 'Waveform' },
  { id: 'welch', label: 'Welch PSD' },
  { id: 'triton', label: 'Triton 4-Panel' },
  { id: 'raven', label: 'Raven Pro' },
  { id: 'compare', label: 'Compare A | B' },
];

const DETECTOR_OPTIONS: {
  id: string;
  label: string;
  defLowHz: number;
  defHighHz: number;
  defSnr: number;
  minNyqHz?: number;
}[] = [
  { id: 'bled', label: 'BLED Energy', defLowHz: 200, defHighHz: 4000, defSnr: 6 },
  { id: 'spice', label: 'SPICE Clicks', defLowHz: 10000, defHighHz: 90000, defSnr: 8 },
  { id: 'click_classifier', label: 'PAMGuard Click (Delphinid)', defLowHz: 10000, defHighHz: 90000, defSnr: 8 },
  { id: 'beaked', label: 'Beaked Whale Sweep', defLowHz: 20000, defHighHz: 60000, defSnr: 6, minNyqHz: 25000 },
  { id: 'nbhf', label: 'NBHF Porpoise / Kogia', defLowHz: 100000, defHighHz: 160000, defSnr: 6, minNyqHz: 110000 },
  { id: 'click_template', label: 'Matched-Template Click', defLowHz: 10000, defHighHz: 90000, defSnr: 7 },
  { id: 'cti', label: 'PAMGuard Click Train (CTI)', defLowHz: 10000, defHighHz: 90000, defSnr: 8 },
  { id: 'chinese_whispers', label: 'Chinese Whispers Cluster', defLowHz: 10000, defHighHz: 90000, defSnr: 8 },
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
  { id: 'bearing', label: 'Stereo TDOA Bearing', defLowHz: 50, defHighHz: 4000, defSnr: 6 },
  { id: 'beamformer', label: '2D Localizer / Beamformer', defLowHz: 50, defHighHz: 4000, defSnr: 6 },
  { id: 'reef_snap', label: 'Reef Snap Ecology', defLowHz: 2000, defHighHz: 20000, defSnr: 6 },
  { id: 'vad', label: 'VAD Segmenter', defLowHz: 50, defHighHz: 12000, defSnr: 6 },
  { id: 'nonlinear_nlp', label: 'Non-Linear Vocalizations (NLP)', defLowHz: 200, defHighHz: 12000, defSnr: 6 },
];

export const WorkspaceView: React.FC<WorkspaceViewProps> = ({
  submode,
  summary,
  tile,
  ltsaTile,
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
  const [multiLineRows, setMultiLineRows] = useState(3);
  const nyqHz = Math.max(50, (summary?.sampleRateHz ?? 48000) * 0.5);
  const totalDur = summary?.durationSec ?? 0;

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
      { id: '0-1k', label: '0–1k', lo: 0, hi: 1000, visible: nyqHz >= 1000 },
      { id: '0-5k', label: '0–5k', lo: 0, hi: 5000, visible: nyqHz >= 5000 },
      { id: '0-20k', label: '0–20k', lo: 0, hi: 20000, visible: nyqHz >= 20000 },
      { id: '10k-nyq', label: '10k–Nyq', lo: 10000, hi: nyqHz, visible: nyqHz > 10500 },
    ];
    return candidates.filter((c) => c.visible);
  }, [nyqHz]);

  // Wave 3: Compare A | B secondary tile
  const [compareChannelB, setCompareChannelB] = useState(1);
  const [compareTileB, setCompareTileB] = useState<SpectrogramTile | null>(null);
  const [compareBusy, setCompareBusy] = useState(false);

  // Reset pitch/trace on recording change
  useEffect(() => {
    setPitchContour(null);
    setTracedPoints([]);
    setTraceResult(null);
    setCompareTileB(null);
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

  // Fetch synchronized Tile B for Compare A | B submode
  useEffect(() => {
    if (submode !== 'compare' || !summary) return;
    let cancelled = false;
    setCompareBusy(true);
    const isMultiCh = summary.channels >= 2;
    const chB = isMultiCh ? Math.min(summary.channels - 1, Math.max(0, compareChannelB)) : channel;
    const paramsB: DspParams = isMultiCh ? params : { ...params, bypassFilters: true };
    void sonicBackend
      .computeSpectrogramTile(chB, viewStartSec, viewEndSec, paramsB, 'stft', false)
      .then((tB) => {
        if (!cancelled) setCompareTileB(tB);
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
    compareChannelB,
    viewStartSec,
    viewEndSec,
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
    params,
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
    const clampedLo = Math.max(1, Math.min(Math.round(nyq * 0.75), opt.defLowHz));
    const clampedHi = Math.max(clampedLo + 10, Math.min(Math.round(nyq * 0.98), opt.defHighHz));
    setDetLowHz(clampedLo);
    setDetHighHz(clampedHi);
    setDetectorSnrDb(opt.defSnr);
    setDetAdvancedParams(buildDefaultDetectorParams(id));
  };

  React.useEffect(() => {
    applyDetectorDefaults(detectorMethod, nyqHz);
  }, [detectorMethod, nyqHz]);

  const activeDetOpt = DETECTOR_OPTIONS.find((d) => d.id === detectorMethod);
  const nyqWarning = Boolean(activeDetOpt?.minNyqHz && nyqHz < activeDetOpt.minNyqHz);

  const title = summary?.name ?? 'Untitled Recording';

  const triggerDetectorRun = () => {
    const safeStart = Math.max(0, Math.min(totalDur, rangeStartSec));
    const safeEnd = Math.max(safeStart + 0.1, Math.min(totalDur, rangeEndSec));
    onRunDetector(detectorMethod, detectorSnrDb, {
      lowHz: detLowHz,
      highHz: detHighHz,
      fullFile: detScope === 'full',
      scope: detScope,
      rangeStartSec: detScope === 'range' ? safeStart : undefined,
      rangeEndSec: detScope === 'range' ? safeEnd : undefined,
      replace: replaceDetections,
      paramsJson: JSON.stringify(detAdvancedParams),
    });
  };

  // Compute Welch PSD profile from tile (Mean vs Unbiased Median-Welch +1.59 dB)
  const welchProfile = useMemo(() => {
    if (!tile || tile.cols === 0 || tile.rows === 0) return [];
    const pts: { f: number; meanDb: number; medianDb: number }[] = [];
    const step = Math.max(1, Math.floor(tile.rows / 64));
    for (let r = 0; r < tile.rows; r += step) {
      let linSum = 0;
      const colVals: number[] = [];
      for (let c = 0; c < tile.cols; c++) {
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
        f: tile.fMin + (r / Math.max(1, tile.rows - 1)) * (tile.fMax - tile.fMin),
        meanDb,
        medianDb,
      });
    }
    return pts;
  }, [tile]);

  const multiLineSlices = useMemo(() => {
    if (!tile || submode !== 'multiline') return [];
    const count = Math.max(2, Math.min(6, multiLineRows));
    const sliceCols = Math.max(8, Math.floor(tile.cols / count));
    return Array.from({ length: count }, (_, idx) => {
      const c0 = idx * sliceCols;
      const c1 = idx === count - 1 ? tile.cols : Math.min(tile.cols, c0 + sliceCols);
      const w = Math.max(1, c1 - c0);
      const buf = new Float32Array(tile.rows * w);
      for (let r = 0; r < tile.rows; r++) {
        for (let c = 0; c < w; c++) {
          buf[r * w + c] = tile.data[r * tile.cols + (c0 + c)];
        }
      }
      const span = tile.tEnd - tile.tStart;
      return {
        cols: w,
        rows: tile.rows,
        tStart: tile.tStart + (c0 / tile.cols) * span,
        tEnd: tile.tStart + (c1 / tile.cols) * span,
        fMin: tile.fMin,
        fMax: tile.fMax,
        computeMs: tile.computeMs,
        data: buf,
      } satisfies SpectrogramTile;
    });
  }, [tile, submode, multiLineRows]);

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
      {/* Row 1: Sub-mode Tabs + Zoom/Pan + Analyst Stepping ([ / ]) + Overlay Eye (H) */}
      <div className="min-h-[34px] shrink-0 px-2.5 py-1 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between gap-2">
        <div className="flex items-center gap-1 overflow-x-auto min-w-0">
          {SUBMODES.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => onChangeSubmode(m.id)}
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
          <div className="flex items-center gap-0.5 border-r border-[var(--border)] pr-1.5">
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

          {/* Show/Hide Detection Overlays Toggle (H) */}
          <button
            type="button"
            onClick={onToggleShowOverlays}
            className={`p-1 rounded-sm border transition-colors ${
              showOverlays
                ? 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--accent)] hover:border-[var(--accent)]'
                : 'border-[var(--warn)] bg-[var(--warn-soft)] text-[var(--warn)]'
            }`}
            title={showOverlays ? 'Hide Detection Overlays (H)' : 'Show Detection Overlays (H)'}
            aria-label={showOverlays ? 'Hide Detection Overlays' : 'Show Detection Overlays'}
          >
            {showOverlays ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
          </button>

          {/* Wave 3: Live f0 / HNR Pitch Contour Toggle */}
          <button
            type="button"
            onClick={() => setPitchEnabled((v) => !v)}
            className={`px-1.5 py-0.5 rounded-sm border text-[10.5px] font-medium flex items-center gap-1 transition-colors whitespace-nowrap ${
              pitchEnabled
                ? 'border-[#22d3ee]/60 bg-[#22d3ee]/15 text-[#22d3ee]'
                : 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--accent)]'
            }`}
            title="Toggle live f₀ pitch contour & HNR overlay on spectrogram"
          >
            {pitchBusy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Activity className="w-3 h-3" />}
            f₀ / HNR
          </button>

          {/* 4-Tool Mode Switcher Pill: Select (S) | Pan (P) | Zoom (Z) | Trace (C) */}
          <div
            className="inline-flex items-center p-0.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)] text-[10.5px]"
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
                  className={`px-1.5 py-0.5 rounded-xs font-medium flex items-center gap-1 whitespace-nowrap transition-colors ${
                    active
                      ? id === 'trace'
                        ? 'bg-[var(--warn-soft)] text-[var(--warn)] font-semibold'
                        : 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                      : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  <Icon className="w-3 h-3" />
                  <span>{label}</span>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Ergonomics Bar: Quick Frequency Band Chips + Auto-dB (A) + Go To Time (Ctrl+G) + Mask Badge */}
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

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={onAutoDb}
            disabled={!tile}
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
              className="w-14 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-0.5 text-[10.5px] text-[var(--text-primary)]"
            />
            <span>–</span>
            <input
              type="number"
              min={10}
              max={Math.round(nyqHz)}
              value={detHighHz}
              onChange={(e) => setDetHighHz(Number(e.target.value))}
              aria-label="Detector High Hz"
              className="w-15 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-0.5 text-[10.5px] text-[var(--text-primary)]"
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
              PCEN (Per-Channel Energy Normalization)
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
                className="w-14 bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1 py-0.5 text-[var(--text-primary)]"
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
                className="w-14 bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1 py-0.5 text-[var(--text-primary)]"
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
                className="w-14 bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1 py-0.5 text-[var(--text-primary)]"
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
                className="w-14 bg-[var(--bg-app)] border border-[var(--border)] rounded-xs px-1 py-0.5 text-[var(--text-primary)]"
              />
            </label>
          </div>
        </div>
      )}

      {/* Mode Content */}
      <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
        {(submode === 'studio' || submode === 'ltsa' || submode === 'mel' || submode === 'pcen') && (
          <>
            <WaveformStrip
              waveform={waveform}
              playheadSec={playheadSec}
              onSeek={onSeek}
              height={54}
              globalPeak={globalWaveformPeak}
            />
            <div className="flex-1 min-h-0">
              <SpectrogramCanvas
                tile={submode === 'ltsa' ? (ltsaTile ?? tile) : tile}
                underlayTile={submode === 'ltsa' ? null : ltsaTile}
                params={params}
                totalDurationSec={totalDur}
                viewStartSec={submode === 'ltsa' ? 0 : viewStartSec}
                viewEndSec={submode === 'ltsa' ? totalDur : viewEndSec}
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
              />
            </div>
          </>
        )}

        {submode === 'waveform' && (
          <div className="flex-1 min-h-0 flex flex-col p-3 bg-[var(--bg-app)] gap-2">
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
              />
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
                  {calibration.enabled ? 'dB re 1 μPa²/Hz' : 'dBFS/Hz'}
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

            <div className="flex-1 min-h-0 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] p-3 flex flex-col">
              <svg viewBox="0 0 680 280" className="w-full flex-1 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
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
                <text x="354" y="268" textAnchor="middle" fill="var(--text-muted)" fontSize="10">
                  Frequency (0 – {((tile?.fMax ?? summary.sampleRateHz / 2) / 1000).toFixed(1)} kHz)
                </text>
              </svg>
              <div className="flex items-center gap-4 text-[11px] font-mono-num mt-2">
                <span className="text-[var(--text-muted)]">— Arithmetic Mean Welch</span>
                <span className="text-[var(--accent)]">— Unbiased Median-Welch (+1.59 dB)</span>
              </div>
            </div>
          </div>
        )}

        {submode === 'triton' && (
          <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 grid-rows-2 gap-px bg-[var(--border)]">
            {/* Panel 1: Real Rust LTSA Overview */}
            <div className="lg:col-span-8 bg-[var(--bg-app)] flex flex-col min-h-0">
              <div className="h-6 px-2.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[10px] font-mono-num text-[var(--text-muted)]">
                <span>1 · LONG-TERM SPECTRAL AVERAGE (LTSA)</span>
                <span>0.00–{totalDur.toFixed(1)} s</span>
              </div>
              <div className="flex-1 min-h-0">
                <SpectrogramCanvas
                  tile={ltsaTile ?? tile}
                  params={params}
                  totalDurationSec={totalDur}
                  viewStartSec={0}
                  viewEndSec={totalDur}
                  playheadSec={playheadSec}
                  selections={selections}
                  selectedRowId={selectedRowId}
                  hits={hits}
                  showOverlays={showOverlays}
                  activeProgress={activeProgress}
                  title={`${title} (LTSA)`}
                  showMinimap={false}
                  showColorbar={false}
                  compact
                  onChangeParams={onChangeParams}
                  onChangeViewRange={onChangeViewRange}
                  onScrubbingChange={onScrubbingChange}
                  onSeek={(sec) => {
                    onSeek(sec);
                    const span = Math.max(0.25, viewEndSec - viewStartSec);
                    const nextStart = Math.max(0, Math.min(totalDur - span, sec - span * 0.5));
                    onChangeViewRange(nextStart, Math.min(totalDur, nextStart + span));
                  }}
                  onAddSelection={onAddSelection}
                />
              </div>
            </div>

            {/* Panel 2: Mean / Median Welch Power Spectrum */}
            <div className="lg:col-span-4 bg-[var(--bg-surface)] flex flex-col min-h-0 p-2.5">
              <div className="text-[10px] font-mono-num text-[var(--text-muted)] mb-2">
                2 · POWER SPECTRUM ({params.welchMode === 'median' ? 'MEDIAN +1.59 dB' : 'MEAN WELCH'})
              </div>
              <svg viewBox="0 0 260 150" className="w-full flex-1">
                <rect x="28" y="8" width="222" height="120" fill="var(--canvas-bg)" stroke="var(--border)" />
                {welchProfile.length > 1 && (
                  <polyline
                    fill="none"
                    stroke="var(--accent)"
                    strokeWidth="1.6"
                    points={welchProfile
                      .map((pt, i) => {
                        const x = 28 + (i / (welchProfile.length - 1)) * 222;
                        const db = params.welchMode === 'median' ? pt.medianDb : pt.meanDb;
                        const norm = (db - params.minDb) / Math.max(1, params.maxDb - params.minDb);
                        const y = 128 - Math.max(0, Math.min(1, norm)) * 116;
                        return `${x.toFixed(1)},${y.toFixed(1)}`;
                      })
                      .join(' ')}
                  />
                )}
                <text x="138" y="144" textAnchor="middle" fill="var(--text-muted)" fontSize="9">
                  Frequency (0 – {((tile?.fMax ?? 24000) / 1000).toFixed(1)} kHz)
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
                  activeProgress={activeProgress}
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
          <div className="flex-1 min-h-0 flex flex-col gap-px bg-[var(--border)] overflow-hidden">
            {multiLineSlices.map((slice, i) => (
              <div key={i} className="flex-1 min-h-0 bg-[var(--bg-app)]">
                <SpectrogramCanvas
                  tile={slice}
                  params={params}
                  totalDurationSec={totalDur}
                  viewStartSec={slice.tStart}
                  viewEndSec={slice.tEnd}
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
                  onChangeViewRange={onChangeViewRange}
                  onChangeFreqRange={onChangeFreqRange}
                  onAutoDb={onAutoDb}
                  onSeek={onSeek}
                  onAddSelection={onAddSelection}
                />
              </div>
            ))}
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
              <div className="h-8 px-3 border-b border-[var(--border)] flex items-center justify-between">
                <span className="text-[11px] font-semibold text-[var(--text-primary)]">
                  Raven Pro Selection Table ({selections.length} rows)
                </span>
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
                    {selections.map((s, idx) => (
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
                        <td className="py-1 px-2.5 font-mono-num">{idx + 1}</td>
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
            <Surface3DCanvas tile={tile} params={params} />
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
                showOverlays={showOverlays}
                activeProgress={activeProgress}
                title={`${title} (Wavelet)`}
                onChangeParams={onChangeParams}
                onChangeViewRange={onChangeViewRange}
                onChangeFreqRange={onChangeFreqRange}
                onAutoDb={onAutoDb}
                onSeek={onSeek}
                onAddSelection={onAddSelection}
              />
            </div>
          </div>
        )}

        {submode === 'cepstrogram' && (
          <div className="flex-1 min-h-0 flex flex-col">
            <div className="h-7 px-3 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[11px] text-[var(--text-muted)]">
              <span>Power Cepstrogram (Quefrency Domain — Sperm Whale IPI &amp; Harmonic Pitch Tracking)</span>
              <span className="font-mono-num">Y-Axis: Quefrency (ms)</span>
            </div>
            <div className="flex-1 min-h-0">
              <SpectrogramCanvas
                tile={tile}
                params={params}
                totalDurationSec={totalDur}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                playheadSec={playheadSec}
                selections={selections}
                selectedRowId={selectedRowId}
                hits={hits}
                showOverlays={showOverlays}
                activeProgress={activeProgress}
                title={`${title} (Cepstrogram)`}
                yAxisUnit="ms"
                onChangeParams={onChangeParams}
                onChangeViewRange={onChangeViewRange}
                onSeek={onSeek}
                onAddSelection={onAddSelection}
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
                  {summary.channels >= 2
                    ? `Channel ${channel + 1} (A) vs Channel ${Math.min(summary.channels - 1, compareChannelB) + 1} (B)`
                    : `Processed / HPSS (${params.hpssMode}) (A) vs Raw Bypassed (B)`}
                </span>
              </div>
              <div className="flex items-center gap-2">
                {summary.channels > 2 && (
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
                    showMinimap={false}
                    compact
                    onChangeParams={onChangeParams}
                    onChangeViewRange={onChangeViewRange}
                    onChangeFreqRange={onChangeFreqRange}
                    onAutoDb={onAutoDb}
                    onScrubbingChange={onScrubbingChange}
                    onSeek={onSeek}
                    onAddSelection={onAddSelection}
                  />
                </div>
              </div>

              <div className="min-h-0 bg-[var(--bg-app)] flex flex-col relative">
                <div className="h-6 shrink-0 px-2.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[10px] font-mono-num">
                  <span className="flex items-center gap-1.5 text-[var(--text-primary)] font-semibold">
                    <span className="px-1.5 py-0.2 rounded-xs bg-[var(--warn-soft)] text-[var(--warn)]">B</span>
                    {summary.channels >= 2
                      ? `Channel ${Math.min(summary.channels - 1, compareChannelB) + 1}`
                      : 'Raw Unfiltered Reference'}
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
                    showMinimap={false}
                    compact
                    onChangeParams={onChangeParams}
                    onChangeViewRange={onChangeViewRange}
                    onChangeFreqRange={onChangeFreqRange}
                    onAutoDb={onAutoDb}
                    onScrubbingChange={onScrubbingChange}
                    onSeek={onSeek}
                    onAddSelection={onAddSelection}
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
