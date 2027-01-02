import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  FlaskConical,
  Loader2,
  Microscope,
  RotateCcw,
  SplitSquareHorizontal,
  Trash2,
} from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import type {
  AudioSummary,
  DetectorHit,
  DetectorTelemetryBundle,
  DspParams,
  GroundTruthEvent,
  OverlayDisplayMode,
  ProgressEventPayload,
  SelectionRow,
  SpectrogramTile,
  SyntheticSceneMeta,
  WaveformData,
  WorkspaceTool,
} from '../types/soniclet';
import type { MicroscopeTarget } from './DetectionMicroscopeModal';
import { SpectrogramCanvas } from './SpectrogramCanvas';
import { WaveformStrip } from './WaveformStrip';

const SYNTHETIC_SCENES: { id: string; label: string; defaultDet: string }[] = [
  { id: 'dolphin_whistles_harmonics', label: 'Crossing Whistles + Harmonics', defaultDet: 'whistle' },
  { id: 'baleen_sweep_shipping', label: 'Baleen 8 s Long Call + Shipping', defaultDet: 'bled' },
  { id: 'coastal_reef_shrimp_dolphin', label: '96 kHz Coastal Reef Shrimp + Dolphins', defaultDet: 'spice' },
  { id: 'sperm_whale_ipi_echoes', label: 'Sperm Whale IPI + Surface Echoes', defaultDet: 'sperm_ipi' },
  { id: 'multi_hydrophone_moving_whale', label: 'Multi-Hydrophone 3D Array + Moving Whale', defaultDet: 'bearing' },
  { id: 'calibrated_spectral', label: 'Calibrated Spectral & Filter Reference', defaultDet: 'bled' },
];

type SplitCurtainMode = 'off' | 'wmd_denoised' | 'pcen';
type PhysicsTrackMode = 'ici' | 'peak_freq' | 'bearing' | 'snr';

interface DiffMetrics {
  tp: number;
  fp: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  meanIoU: number;
  timingRmseMs: number;
  statusByHitId: Record<string, 'tp' | 'fp'>;
  matchedGtIndices: Set<number>;
}

function computeEventDiff(
  hits: DetectorHit[],
  refEvents: GroundTruthEvent[],
): DiffMetrics | null {
  if (refEvents.length === 0) return null;
  const statusByHitId: Record<string, 'tp' | 'fp'> = {};
  const matchedGtIndices = new Set<number>();
  let iouSum = 0;
  let sqErrMsSum = 0;
  let tp = 0;

  // Sort reference events once by start_sec so each hit only scans its local O(log G) window
  // instead of an O(H * G) full scan on 20k-event comparisons.
  const gtOrder = refEvents
    .map((gt, idx) => ({ idx, gt }))
    .sort((a, b) => a.gt.start_sec - b.gt.start_sec);
  let maxGtDurSec = 0.05;
  for (let i = 0; i < gtOrder.length; i++) {
    const dur = gtOrder[i].gt.end_sec - gtOrder[i].gt.start_sec;
    if (dur > maxGtDurSec) maxGtDurSec = dur;
  }
  const searchMarginSec = Math.max(0.12, maxGtDurSec * 0.75) + maxGtDurSec;

  for (let i = 0; i < hits.length; i++) {
    const h = hits[i];
    const hMid = (h.tStart + h.tEnd) * 0.5;
    const minStart = h.tStart - searchMarginSec;
    const maxStart = h.tEnd + searchMarginSec;

    // Binary search smallest index k where gtOrder[k].gt.start_sec >= minStart
    let lo = 0;
    let hi = gtOrder.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (gtOrder[mid].gt.start_sec < minStart) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }

    let bestIdx = -1;
    let bestScore = -1;
    let bestIoU = 0;
    let bestErrMs = 0;

    for (let k = lo; k < gtOrder.length; k++) {
      const { idx: g, gt } = gtOrder[k];
      if (gt.start_sec > maxStart) break;
      if (matchedGtIndices.has(g)) continue;
      const inter = Math.max(0, Math.min(h.tEnd, gt.end_sec) - Math.max(h.tStart, gt.start_sec));
      const union = Math.max(1e-6, Math.max(h.tEnd, gt.end_sec) - Math.min(h.tStart, gt.start_sec));
      const iou = inter / union;
      const gtMid = (gt.start_sec + gt.end_sec) * 0.5;
      const dtMs = Math.abs(hMid - gtMid) * 1000;
      const gtDurMs = Math.max(5, (gt.end_sec - gt.start_sec) * 1000);
      const tolMs = Math.max(120, gtDurMs * 0.75);
      if (iou > 0.05 || dtMs <= tolMs) {
        const score = iou + (1 - Math.min(1, dtMs / tolMs)) * 0.25;
        if (score > bestScore) {
          bestScore = score;
          bestIdx = g;
          bestIoU = iou;
          bestErrMs = Math.abs((gt.onset_sec ?? gt.start_sec) - h.tStart) * 1000;
        }
      }
    }

    if (bestIdx >= 0) {
      matchedGtIndices.add(bestIdx);
      statusByHitId[h.id] = 'tp';
      tp++;
      iouSum += bestIoU;
      sqErrMsSum += bestErrMs * bestErrMs;
    } else {
      statusByHitId[h.id] = 'fp';
    }
  }

  const fp = hits.length - tp;
  const fn = refEvents.length - tp;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const meanIoU = tp > 0 ? iouSum / tp : 0;
  const timingRmseMs = tp > 0 ? Math.sqrt(sqErrMsSum / tp) : 0;

  return {
    tp,
    fp,
    fn,
    precision,
    recall,
    f1,
    meanIoU,
    timingRmseMs,
    statusByHitId,
    matchedGtIndices,
  };
}

interface GlassBoxPanelProps {
  summary: AudioSummary;
  tile: SpectrogramTile | null;
  ltsaTile: SpectrogramTile | null;
  waveform: WaveformData | null;
  params: DspParams;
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
  telemetry: DetectorTelemetryBundle | null;
  groundTruth: GroundTruthEvent[];
  syntheticSceneMeta: SyntheticSceneMeta | null;
  densityHistogram?: number[];
  globalWaveformPeak?: number;
  showOverlays: boolean;
  overlayMode?: OverlayDisplayMode;
  activeProgress: ProgressEventPayload | null;
  dbUnitLabel?: string;
  lastDetectorConfig?: { method: string; lowHz: number; highHz: number; snrDb: number };
  onChangeParams: (patch: Partial<DspParams>) => void;
  onChangeViewRange: (start: number, end: number) => void;
  onChangeFreqRange: (fMin: number, fMax: number) => void;
  onAutoDb: () => void;
  onScrubbingChange?: (scrubbing: boolean) => void;
  onSeek: (sec: number) => void;
  onAddSelection: (sel: Omit<SelectionRow, 'id'>) => void;
  onSelectSelection: (id: string) => void;
  onTriageSelection: (id: string, status: 'accepted' | 'rejected') => void;
  onDeleteSelection: (id: string) => void;
  onPlaySelection: (sel: SelectionRow) => void;
  onPlaySelectionLoop?: (sel: SelectionRow) => void;
  onInspectDetection: (target: MicroscopeTarget) => void;
  onLoadSyntheticScene: (sceneId: string, snrDb: number) => Promise<void>;
  onClearGroundTruth: () => void;
  onRunDetectorQuick: (detectorId?: string, snrOverride?: number) => void;
}

export const GlassBoxPanel: React.FC<GlassBoxPanelProps> = ({
  summary,
  tile,
  ltsaTile,
  waveform,
  params,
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
  telemetry,
  groundTruth,
  syntheticSceneMeta,
  densityHistogram,
  globalWaveformPeak,
  showOverlays,
  overlayMode = 'auto',
  activeProgress,
  dbUnitLabel = 'dBFS',
  lastDetectorConfig,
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
  onInspectDetection,
  onLoadSyntheticScene,
  onClearGroundTruth,
  onRunDetectorQuick,
}) => {
  const [sceneId, setSceneId] = useState(SYNTHETIC_SCENES[0].id);
  const [sceneSnrDb, setSceneSnrDb] = useState(12);
  const [sceneBusy, setSceneBusy] = useState(false);
  const [showProofPicker, setShowProofPicker] = useState(
    Boolean(syntheticSceneMeta || summary.demoIndex || summary.durationSec <= 30),
  );
  const [viewportTelemetry, setViewportTelemetry] = useState<DetectorTelemetryBundle | null>(null);

  useEffect(() => {
    setShowProofPicker(
      Boolean(syntheticSceneMeta || summary.demoIndex || summary.durationSec <= 30),
    );
  }, [summary.id, summary.demoIndex, summary.durationSec, syntheticSceneMeta]);

  // Count telemetry curve points currently inside [viewStartSec, viewEndSec]
  const visibleTelemetryPts = useMemo(() => {
    if (!telemetry || !telemetry.times_sec.length) return 0;
    let cnt = 0;
    for (let i = 0; i < telemetry.times_sec.length; i++) {
      const t = telemetry.times_sec[i];
      if (t >= viewStartSec && t <= viewEndSec) cnt++;
    }
    return cnt;
  }, [telemetry, viewStartSec, viewEndSec]);

  // Lock-free on-demand Viewport Telemetry for Track 3 & late-timestamp veto markers on long files!
  useEffect(() => {
    if (visibleTelemetryPts >= 24 && (!params.shrimpVetoEnabled || (telemetry?.vetoed_candidates.length ?? 0) > 0)) {
      setViewportTelemetry(null);
      return;
    }
    const method = telemetry?.method || lastDetectorConfig?.method || 'spice';
    const nyq = Math.max(50, summary.sampleRateHz * 0.5);
    const lowHz = lastDetectorConfig?.lowHz ?? Math.min(nyq * 0.3, 10000);
    const highHz = lastDetectorConfig?.highHz ?? Math.min(nyq * 0.98, 47000);
    const snrDb = lastDetectorConfig?.snrDb ?? 12;

    let cancelled = false;
    const timer = window.setTimeout(() => {
      void sonicBackend
        .getViewportTelemetry(
          channel,
          viewStartSec,
          viewEndSec,
          method,
          lowHz,
          highHz,
          snrDb,
          params.shrimpVetoEnabled,
        )
        .then((res) => {
          if (!cancelled && res) {
            setViewportTelemetry(res);
          }
        })
        .catch(() => {});
    }, 120);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    summary.id,
    summary.sampleRateHz,
    channel,
    viewStartSec,
    viewEndSec,
    visibleTelemetryPts,
    telemetry?.method,
    telemetry?.vetoed_candidates.length,
    lastDetectorConfig?.method,
    lastDetectorConfig?.lowHz,
    lastDetectorConfig?.highHz,
    lastDetectorConfig?.snrDb,
    params.shrimpVetoEnabled,
  ]);

  const activeTelemetry: DetectorTelemetryBundle | null = useMemo(() => {
    if (!viewportTelemetry) return telemetry;
    if (!telemetry) return viewportTelemetry;
    return {
      ...telemetry,
      times_sec: viewportTelemetry.times_sec.length > 0 ? viewportTelemetry.times_sec : telemetry.times_sec,
      decision_curve:
        viewportTelemetry.decision_curve.length > 0 ? viewportTelemetry.decision_curve : telemetry.decision_curve,
      noise_floor_curve:
        viewportTelemetry.noise_floor_curve.length > 0
          ? viewportTelemetry.noise_floor_curve
          : telemetry.noise_floor_curve,
      threshold_curve:
        viewportTelemetry.threshold_curve.length > 0
          ? viewportTelemetry.threshold_curve
          : telemetry.threshold_curve,
      hysteresis_off_curve:
        viewportTelemetry.hysteresis_off_curve.length > 0
          ? viewportTelemetry.hysteresis_off_curve
          : telemetry.hysteresis_off_curve,
      vetoed_candidates:
        viewportTelemetry.vetoed_candidates.length > 0
          ? viewportTelemetry.vetoed_candidates
          : telemetry.vetoed_candidates,
      clipping_report: viewportTelemetry.clipping_report ?? telemetry.clipping_report,
    };
  }, [telemetry, viewportTelemetry]);

  const showClippingBadge = Boolean(
    activeTelemetry?.clipping_report &&
      (activeTelemetry.clipping_report.clipped_fraction >= 0.0001 ||
        activeTelemetry.clipping_report.clipped_samples >= 100),
  );

  // GPU Split Curtain state (0 IPC & 0 texImage2D during drag!)
  const [splitMode, setSplitMode] = useState<SplitCurtainMode>('off');
  const [splitX, setSplitX] = useState(0.5);
  const [altTile, setAltTile] = useState<SpectrogramTile | null>(null);
  const [altBusy, setAltBusy] = useState(false);
  const altCacheKeyRef = useRef<string | null>(null);
  const dspRef = useRef(params);
  dspRef.current = params;

  // Reference A snapshot for Visual Diff when no synthetic GT is active
  const [snapshotRefEvents, setSnapshotRefEvents] = useState<GroundTruthEvent[]>([]);

  // Track 3: Interactive draggable threshold offset (0 Rust IPCs during drag!)
  const [thresholdOffset, setThresholdOffset] = useState(0);
  const [draggingThresh, setDraggingThresh] = useState(false);
  const [track3Hover, setTrack3Hover] = useState<{
    t: number;
    stat: number;
    thresh: number;
    floor: number;
  } | null>(null);
  const decisionCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const decisionBoundsRef = useRef<{ padT: number; ph: number; yMin: number; yMax: number; baseThresh: number }>({
    padT: 6,
    ph: 70,
    yMin: 0,
    yMax: 20,
    baseThresh: 6,
  });

  // Track 4: Switchable Acoustic Physics Strip (default Peak Freq works across all call types)
  const [physicsMode, setPhysicsMode] = useState<PhysicsTrackMode>('peak_freq');
  const physicsCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const physicsPointsRef = useRef<Array<{ xPx: number; yPx: number; hit: DetectorHit }>>([]);

  // Resolve matching SelectionRow id for any hit so Microscope opens with TP/FP/Relabel triage enabled
  const findSelectionIdForHit = useCallback(
    (hit: DetectorHit): string | undefined => {
      if (selectedRowId) {
        const sel = selections.find((s) => s.id === selectedRowId);
        if (sel && Math.abs(sel.beginTimeSec - hit.tStart) < 0.05) return sel.id;
      }
      const match = selections.find(
        (s) => Math.abs(s.beginTimeSec - hit.tStart) < 0.02 && Math.abs(s.endTimeSec - hit.tEnd) < 0.05,
      );
      return match?.id ?? selections[0]?.id;
    },
    [selections, selectedRowId],
  );

  // Reset threshold offset when new telemetry arrives
  useEffect(() => {
    setThresholdOffset(0);
  }, [telemetry]);

  // Clear Reference A snapshot when recording changes
  useEffect(() => {
    setSnapshotRefEvents([]);
    setAltTile(null);
    altCacheKeyRef.current = null;
  }, [summary.id]);

  // Fetch alternate tile ONLY when splitMode != 'off' and underlying tile window or DSP params change
  const altComputeKey = useMemo(
    () =>
      [
        summary.id,
        channel,
        splitMode,
        tile?.tStart.toFixed(4) ?? '0',
        tile?.tEnd.toFixed(4) ?? '0',
        params.nfft,
        params.winLen,
        params.overlapPct,
        params.windowType,
      ].join('|'),
    [
      summary.id,
      channel,
      splitMode,
      tile?.tStart,
      tile?.tEnd,
      params.nfft,
      params.winLen,
      params.overlapPct,
      params.windowType,
    ],
  );

  useEffect(() => {
    if (splitMode === 'off' || !tile) {
      setAltTile(null);
      altCacheKeyRef.current = null;
      return;
    }
    if (altCacheKeyRef.current === altComputeKey) return;
    let cancelled = false;
    setAltBusy(true);
    void sonicBackend
      .computeSpectrogramTile(
        channel,
        tile.tStart,
        tile.tEnd,
        dspRef.current,
        splitMode,
        false,
      )
      .then((res) => {
        if (!cancelled) {
          altCacheKeyRef.current = altComputeKey;
          setAltTile(res);
        }
      })
      .catch(() => {
        if (!cancelled) setAltTile(null);
      })
      .finally(() => {
        if (!cancelled) setAltBusy(false);
      });
    return () => {
      cancelled = true;
    };
  }, [splitMode, tile, channel, altComputeKey]);

  const activeRefEvents = groundTruth.length > 0 ? groundTruth : snapshotRefEvents;

  // Live preview events derived from Track 3 draggable threshold offset (0 IPC!)
  const effectiveHits = useMemo(() => {
    if (Math.abs(thresholdOffset) < 1e-3 || !activeTelemetry || activeTelemetry.times_sec.length < 2) {
      return hits;
    }
    const out: DetectorHit[] = [];
    const n = Math.min(
      activeTelemetry.times_sec.length,
      activeTelemetry.decision_curve.length,
      activeTelemetry.threshold_curve.length,
    );
    let inSeg = false;
    let segStart = 0;
    let segPeak = -Infinity;
    const fLo = Math.max(freqMinHz, 20);
    const fHi = Math.max(fLo + 50, freqMaxHz);
    for (let i = 0; i < n; i++) {
      const val = activeTelemetry.decision_curve[i];
      const thOn = activeTelemetry.threshold_curve[i] + thresholdOffset;
      const thOff =
        (activeTelemetry.hysteresis_off_curve[i] ?? activeTelemetry.threshold_curve[i]) + thresholdOffset;
      const t = activeTelemetry.times_sec[i];
      if (!inSeg && val >= thOn) {
        inSeg = true;
        segStart = t;
        segPeak = val;
      } else if (inSeg) {
        if (val > segPeak) segPeak = val;
        if (val < thOff || i === n - 1) {
          const segEnd = t;
          if (segEnd > segStart + 0.002) {
            out.push({
              id: `preview-${out.length}`,
              detector: `${activeTelemetry.method} (Δ${thresholdOffset >= 0 ? '+' : ''}${thresholdOffset.toFixed(1)})`,
              label: `${activeTelemetry.method} preview`,
              tStart: segStart,
              tEnd: segEnd,
              fLow: fLo,
              fHigh: fHi,
              score: Math.min(1, Math.max(0.1, (segPeak - thOn) / 20 + 0.5)),
              snrDb: Number(segPeak.toFixed(2)),
            });
          }
          inSeg = false;
        }
      }
    }
    return out;
  }, [hits, activeTelemetry, thresholdOffset, freqMinHz, freqMaxHz]);

  const diffMetrics = useMemo(
    () => computeEventDiff(effectiveHits, activeRefEvents),
    [effectiveHits, activeRefEvents],
  );

  // Track 3 Y-axis bounds (computed cleanly in memo so left gutter w-11 matches Track 1 & 2 pixel-for-pixel!)
  const track3Bounds = useMemo(() => {
    const shortUnit = (activeTelemetry?.stat_unit || 'dB').includes('dB')
      ? 'dB'
      : (activeTelemetry?.stat_unit || 'Stat').slice(0, 6);
    if (!activeTelemetry || activeTelemetry.times_sec.length === 0 || activeTelemetry.decision_curve.length === 0) {
      return { yMin: 0, yMax: 20, baseThresh: 6, shortUnit, empty: true };
    }
    const spanT = Math.max(1e-6, viewEndSec - viewStartSec);
    let yMin = Infinity;
    let yMax = -Infinity;
    let baseThreshSum = 0;
    let baseThreshCnt = 0;
    const n = activeTelemetry.times_sec.length;
    for (let i = 0; i < n; i++) {
      const t = activeTelemetry.times_sec[i];
      if (t < viewStartSec - spanT * 0.05 || t > viewEndSec + spanT * 0.05) continue;
      const d = activeTelemetry.decision_curve[i];
      const nf = activeTelemetry.noise_floor_curve[i];
      const th = activeTelemetry.threshold_curve[i];
      if (Number.isFinite(d)) {
        if (d < yMin) yMin = d;
        if (d > yMax) yMax = d;
      }
      if (Number.isFinite(nf)) {
        if (nf < yMin) yMin = nf;
        if (nf > yMax) yMax = nf;
      }
      if (Number.isFinite(th)) {
        const shifted = th + thresholdOffset;
        if (shifted < yMin) yMin = shifted;
        if (shifted > yMax) yMax = shifted;
        baseThreshSum += th;
        baseThreshCnt++;
      }
    }
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax) || yMax <= yMin) {
      yMin = 0;
      yMax = 20;
    }
    const padY = Math.max(1.5, (yMax - yMin) * 0.14);
    yMin -= padY;
    yMax += padY;
    const baseThresh = baseThreshCnt > 0 ? baseThreshSum / baseThreshCnt : (yMin + yMax) * 0.5;
    return { yMin, yMax, baseThresh, shortUnit, empty: false };
  }, [activeTelemetry, viewStartSec, viewEndSec, thresholdOffset]);

  // Track 4 scatter points & Y-axis bounds (shared between canvas & w-11 left gutter!)
  const track4Data = useMemo(() => {
    const unit =
      physicsMode === 'ici'
        ? 'ms'
        : physicsMode === 'peak_freq'
          ? 'kHz'
          : physicsMode === 'bearing'
            ? 'deg'
            : 'dB';
    const visibleHits = effectiveHits
      .filter((hit) => hit.tEnd >= viewStartSec && hit.tStart <= viewEndSec)
      .sort((a, b) => a.tStart - b.tStart);
    const pts: Array<{ t: number; v: number; hit: DetectorHit }> = [];
    for (let i = 0; i < visibleHits.length; i++) {
      const hit = visibleHits[i];
      const tMid = (hit.tStart + hit.tEnd) * 0.5;
      if (physicsMode === 'ici') {
        if (i === 0) continue;
        const iciMs = (hit.tStart - visibleHits[i - 1].tStart) * 1000;
        if (iciMs > 0.2 && iciMs < 60000) pts.push({ t: tMid, v: iciMs, hit });
      } else if (physicsMode === 'peak_freq') {
        const fpKhz = (hit.peakFreqHz ?? (hit.fLow + hit.fHigh) * 0.5) / 1000;
        pts.push({ t: tMid, v: fpKhz, hit });
      } else if (physicsMode === 'bearing') {
        if (typeof hit.bearingDeg === 'number' && Number.isFinite(hit.bearingDeg)) {
          pts.push({ t: tMid, v: hit.bearingDeg, hit });
        }
      } else {
        const snr = typeof hit.snrDb === 'number' && Number.isFinite(hit.snrDb) ? hit.snrDb : hit.score * 20;
        pts.push({ t: tMid, v: snr, hit });
      }
    }
    let yMin = physicsMode === 'bearing' ? 0 : Infinity;
    let yMax = physicsMode === 'bearing' ? 180 : -Infinity;
    if (physicsMode !== 'bearing' && pts.length > 0) {
      for (const p of pts) {
        if (p.v < yMin) yMin = p.v;
        if (p.v > yMax) yMax = p.v;
      }
      const pad = Math.max(1, (yMax - yMin) * 0.15);
      yMin = Math.max(0, yMin - pad);
      yMax = yMax + pad;
    } else if (pts.length === 0) {
      yMin = 0;
      yMax = 10;
    }
    return { pts, yMin, yMax, unit };
  }, [effectiveHits, physicsMode, viewStartSec, viewEndSec]);

  // Track 3: Render "Why It Fired" Decision Statistic, Noise Floor, Threshold + Draggable Threshold Line (padL=0, padR=0!)
  useEffect(() => {
    const c = decisionCanvasRef.current;
    if (!c) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(100, Math.floor(c.clientWidth * dpr));
    const h = Math.max(50, Math.floor(c.clientHeight * dpr));
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    const ctx = c.getContext('2d');
    if (!ctx) return;

    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue('--bg-app').trim() || '#0b101b';
    const textMuted = cs.getPropertyValue('--text-muted').trim() || '#94a3b8';
    const colAccent = cs.getPropertyValue('--accent').trim() || '#38bdf8';
    const colOk = cs.getPropertyValue('--ok').trim() || '#22c55e';
    const colWarn = cs.getPropertyValue('--warn').trim() || '#f59e0b';
    const colErr = cs.getPropertyValue('--err').trim() || '#ef4444';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    if (track3Bounds.empty || !activeTelemetry) {
      ctx.fillStyle = textMuted;
      ctx.font = `${Math.round(11 * dpr)}px "Inter", sans-serif`;
      ctx.textAlign = 'center';
      ctx.fillText(
        'Run any detector or load a Synthetic Proof Scene to inspect real Rust decision statistics & OS-CFAR noise floor',
        w * 0.5,
        h * 0.5 + 4 * dpr,
      );
      ctx.textAlign = 'left';
      return;
    }

    const padT = 6 * dpr;
    const padB = 6 * dpr;
    const pw = Math.max(10, w);
    const ph = Math.max(10, h - padT - padB);
    const spanT = Math.max(1e-6, viewEndSec - viewStartSec);
    const { yMin, yMax, baseThresh } = track3Bounds;
    const ySpan = Math.max(1e-3, yMax - yMin);
    decisionBoundsRef.current = { padT, ph, yMin, yMax, baseThresh };

    const xOf = (t: number) => ((t - viewStartSec) / spanT) * pw;
    const yOf = (v: number) => padT + (1 - (v - yMin) / ySpan) * ph;
    const n = activeTelemetry.times_sec.length;

    // Highlight regions where decision_curve exceeds shifted threshold
    ctx.fillStyle = 'rgba(34, 197, 94, 0.14)';
    for (let i = 0; i < n - 1; i++) {
      const t0 = activeTelemetry.times_sec[i];
      const t1 = activeTelemetry.times_sec[i + 1];
      if (t1 < viewStartSec || t0 > viewEndSec) continue;
      const d = activeTelemetry.decision_curve[i];
      const th = (activeTelemetry.threshold_curve[i] ?? 0) + thresholdOffset;
      if (Number.isFinite(d) && d >= th) {
        const x0 = Math.max(0, xOf(t0));
        const x1 = Math.min(pw, xOf(t1));
        ctx.fillRect(x0, padT, Math.max(1, x1 - x0), ph);
      }
    }

    const drawSeries = (arr: number[], color: string, widthPx: number, dashed?: number[], offset = 0) => {
      if (arr.length === 0) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = widthPx * dpr;
      if (dashed) ctx.setLineDash(dashed.map((d) => d * dpr));
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < Math.min(n, arr.length); i++) {
        const t = activeTelemetry.times_sec[i];
        if (t < viewStartSec || t > viewEndSec) continue;
        const v = arr[i] + offset;
        if (!Number.isFinite(v)) continue;
        const x = xOf(t);
        const y = Math.max(padT, Math.min(padT + ph, yOf(v)));
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      if (started) ctx.stroke();
      ctx.restore();
    };

    drawSeries(activeTelemetry.noise_floor_curve, textMuted, 1.1, [3, 3]);
    if (activeTelemetry.hysteresis_off_curve.length > 0) {
      drawSeries(activeTelemetry.hysteresis_off_curve, colWarn, 1.0, [2, 3], thresholdOffset);
    }
    drawSeries(activeTelemetry.decision_curve, colAccent, 1.5);
    drawSeries(activeTelemetry.threshold_curve, colErr, 1.6, [5, 3], thresholdOffset);

    if (playheadSec >= viewStartSec && playheadSec <= viewEndSec) {
      const px = xOf(playheadSec);
      ctx.strokeStyle = colOk;
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + ph);
      ctx.stroke();
    }
  }, [activeTelemetry, track3Bounds, viewStartSec, viewEndSec, playheadSec, thresholdOffset]);

  // Dragging threshold offset on Track 3 (pure local state, 0 Rust IPCs!)
  useEffect(() => {
    if (!draggingThresh) return;
    const onMove = (ev: MouseEvent) => {
      const c = decisionCanvasRef.current;
      if (!c) return;
      const rect = c.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const { padT, ph, yMin, yMax, baseThresh } = decisionBoundsRef.current;
      const localY = (ev.clientY - rect.top) * dpr;
      const frac = Math.max(0, Math.min(1, 1 - (localY - padT) / Math.max(1, ph)));
      const targetVal = yMin + frac * (yMax - yMin);
      const nextOff = Number((targetVal - baseThresh).toFixed(2));
      setThresholdOffset(Math.max(-30, Math.min(30, nextOff)));
    };
    const onUp = () => setDraggingThresh(false);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [draggingThresh]);

  // Track 4: Render Switchable Acoustic Physics Strip (ICI / Peak Freq / Bearing-Time / SNR Margin)
  // Track 4: Render Switchable Acoustic Physics Strip (padL=0, padR=0 matching Track 1 & 2 exact plot bounds!)
  useEffect(() => {
    const c = physicsCanvasRef.current;
    if (!c) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(100, Math.floor(c.clientWidth * dpr));
    const h = Math.max(46, Math.floor(c.clientHeight * dpr));
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    const ctx = c.getContext('2d');
    if (!ctx) return;

    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue('--bg-app').trim() || '#0b101b';
    const textMuted = cs.getPropertyValue('--text-muted').trim() || '#94a3b8';
    const colAccent = cs.getPropertyValue('--accent').trim() || '#38bdf8';
    const colOk = cs.getPropertyValue('--ok').trim() || '#22c55e';
    const colErr = cs.getPropertyValue('--err').trim() || '#ef4444';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const padT = 6 * dpr;
    const padB = 6 * dpr;
    const pw = Math.max(10, w);
    const ph = Math.max(10, h - padT - padB);
    const spanT = Math.max(1e-6, viewEndSec - viewStartSec);

    const { pts, yMin, yMax } = track4Data;
    physicsPointsRef.current = [];
    if (pts.length === 0) {
      ctx.fillStyle = textMuted;
      ctx.font = `${Math.round(10.5 * dpr)}px "Inter", sans-serif`;
      ctx.textAlign = 'center';
      const emptyLabel =
        physicsMode === 'bearing'
          ? 'No multi-channel bearings in active window (run Stereo TDOA / Beamformer on >= 2ch audio)'
          : 'No detections in active window for physics scatter — click any point once detected to open Microscope';
      ctx.fillText(emptyLabel, pw * 0.5, padT + ph * 0.55);
      ctx.textAlign = 'left';
      return;
    }

    const ySpan = Math.max(1e-3, yMax - yMin);
    const hitList: Array<{ xPx: number; yPx: number; hit: DetectorHit }> = [];
    for (const p of pts) {
      const x = ((p.t - viewStartSec) / spanT) * pw;
      const y = padT + (1 - (p.v - yMin) / ySpan) * ph;
      const diffState = diffMetrics?.statusByHitId[p.hit.id];
      ctx.fillStyle = diffState === 'tp' ? colOk : diffState === 'fp' ? colErr : colAccent;
      ctx.beginPath();
      ctx.arc(x, y, 3.2 * dpr, 0, Math.PI * 2);
      ctx.fill();
      hitList.push({ xPx: x / dpr, yPx: y / dpr, hit: p.hit });
    }
    physicsPointsRef.current = hitList;

    if (playheadSec >= viewStartSec && playheadSec <= viewEndSec) {
      const px = ((playheadSec - viewStartSec) / spanT) * pw;
      ctx.strokeStyle = colOk;
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + ph);
      ctx.stroke();
    }
  }, [track4Data, physicsMode, viewStartSec, viewEndSec, playheadSec, diffMetrics]);

  const handleLoadSceneClick = useCallback(async () => {
    setSceneBusy(true);
    try {
      await onLoadSyntheticScene(sceneId, sceneSnrDb);
    } finally {
      setSceneBusy(false);
    }
  }, [sceneId, sceneSnrDb, onLoadSyntheticScene]);

  const handleSnapshotRefA = () => {
    const snap: GroundTruthEvent[] = hits.map((h) => ({
      start_sec: h.tStart,
      end_sec: h.tEnd,
      low_freq_hz: h.fLow,
      high_freq_hz: h.fHigh,
      peak_freq_hz: h.peakFreqHz ?? (h.fLow + h.fHigh) * 0.5,
      label: h.label,
      onset_sec: h.tStart,
      contour: [],
    }));
    setSnapshotRefEvents(snap);
  };

  return (
    <div data-testid="glassbox-view" className="flex-1 min-h-0 flex flex-col overflow-hidden bg-[var(--bg-app)]">
      {/* Compact Glass-Box Proof, Split Curtain & Live Visual Diff Bar */}
      <div className="shrink-0 px-2.5 py-1.5 border-b border-[var(--border)] bg-[var(--bg-surface)] flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-1.5">
          {showProofPicker ? (
            <>
              <button
                type="button"
                onClick={() => setShowProofPicker(false)}
                className="flex items-center gap-1 font-semibold text-[var(--accent)] hover:underline"
                title="Collapse Proof Scene picker"
              >
                <FlaskConical className="w-3.5 h-3.5" />
                Proof Scene ▾
              </button>
              <select
                aria-label="Synthetic Proof Scene"
                value={sceneId}
                onChange={(e) => setSceneId(e.target.value)}
                className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 text-[11px] text-[var(--text-primary)] max-w-[210px]"
              >
                {SYNTHETIC_SCENES.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
              </select>
              <select
                aria-label="Scene SNR dB"
                value={sceneSnrDb}
                onChange={(e) => setSceneSnrDb(Number(e.target.value))}
                className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
              >
                {[0, 6, 12, 20].map((v) => (
                  <option key={v} value={v}>
                    +{v} dB
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={sceneBusy}
                onClick={() => void handleLoadSceneClick()}
                className="px-2 py-0.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] font-semibold hover:opacity-90 disabled:opacity-50 flex items-center gap-1"
              >
                {sceneBusy && <Loader2 className="w-3 h-3 animate-spin" />}
                Load Scene
              </button>
            </>
          ) : (
            <button
              type="button"
              data-testid="glassbox-proof-toggle"
              onClick={() => setShowProofPicker(true)}
              className="px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[var(--text-secondary)] hover:text-[var(--accent)] hover:border-[var(--accent)]/50 flex items-center gap-1 text-[10.5px]"
              title="Open Synthetic Proof Scene library"
            >
              <FlaskConical className="w-3 h-3 text-[var(--accent)]" />
              Proof Scenes ▸
            </button>
          )}

          {/* GPU Split Curtain Switcher */}
          <div className="flex items-center gap-1 border-l border-[var(--border)] pl-2 ml-0.5">
            <SplitSquareHorizontal className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            <span className="text-[10px] text-[var(--text-muted)]">Curtain</span>
            {(
              [
                ['off', 'Off'],
                ['wmd_denoised', '4-Stage WMD'],
                ['pcen', 'PCEN'],
              ] as const
            ).map(([m, lbl]) => (
              <button
                key={m}
                type="button"
                onClick={() => setSplitMode(m)}
                className={`px-1.5 py-0.5 rounded-xs text-[10px] font-mono-num border transition-colors ${
                  splitMode === m
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/50'
                    : 'bg-[var(--bg-elevated)] text-[var(--text-muted)] border-[var(--border)] hover:text-[var(--text-primary)]'
                }`}
              >
                {lbl}
              </button>
            ))}
            {altBusy && <Loader2 className="w-3 h-3 animate-spin text-[var(--accent)]" />}
          </div>
        </div>

        {/* Visual Diff Reference & Live TP/FP/FN/F1/IoU/RMSE Strip */}
        <div className="flex flex-wrap items-center gap-1.5 font-mono-num text-[10.5px]">
          {diffMetrics ? (
            <div
              data-testid="glassbox-diff-metrics"
              className="flex items-center gap-2 px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border-strong)]"
            >
              <span className="text-[var(--ok)]">TP {diffMetrics.tp}</span>
              <span className="text-[var(--err)]">FP {diffMetrics.fp}</span>
              <span className="text-[var(--warn)]">FN {diffMetrics.fn}</span>
              <span className="text-[var(--text-muted)]">|</span>
              <span className="text-[var(--text-primary)]">
                P {(diffMetrics.precision * 100).toFixed(0)}%
              </span>
              <span className="text-[var(--text-primary)]">
                R {(diffMetrics.recall * 100).toFixed(0)}%
              </span>
              <span className="text-[var(--accent)] font-semibold">
                F1 {diffMetrics.f1.toFixed(3)}
              </span>
              <span className="text-[var(--text-muted)] hidden xl:inline">
                IoU {diffMetrics.meanIoU.toFixed(2)} · RMSE {diffMetrics.timingRmseMs.toFixed(1)}ms
              </span>
            </div>
          ) : (
            <span className="text-[10px] text-[var(--text-muted)]">
              No GT/Ref — load Proof Scene or Snapshot Ref A
            </span>
          )}

          <button
            type="button"
            onClick={handleSnapshotRefA}
            disabled={hits.length === 0}
            title="Snapshot current detections as Reference A for visual diff"
            className="px-1.5 py-0.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 text-[var(--text-secondary)] flex items-center gap-1"
          >
            <Camera className="w-3 h-3" />
            Snap Ref A
          </button>
          {activeRefEvents.length > 0 && (
            <button
              type="button"
              onClick={() => {
                setSnapshotRefEvents([]);
                onClearGroundTruth();
              }}
              title="Clear Ground Truth / Reference A"
              className="p-1 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] hover:text-[var(--err)] text-[var(--text-muted)]"
            >
              <Trash2 className="w-3 h-3" />
            </button>
          )}
          {hits.length > 0 && (
            <button
              type="button"
              onClick={() => {
                const first = hits[0];
                onInspectDetection({
                  tStart: first.tStart,
                  tEnd: first.tEnd,
                  fLow: first.fLow,
                  fHigh: first.fHigh,
                  label: first.label,
                  detector: first.detector,
                  snrDb: first.snrDb,
                  selectionId: findSelectionIdForHit(first),
                });
              }}
              title="Open 4-Quadrant Detection Microscope on active detection"
              className="px-2 py-0.5 rounded-xs bg-[var(--accent-soft)] border border-[var(--accent)]/40 text-[var(--accent)] font-medium flex items-center gap-1"
            >
              <Microscope className="w-3 h-3" />
              Microscope
            </button>
          )}
        </div>
      </div>

      {/* Synthetic Scene Physics Note Banner (if active) */}
      {(syntheticSceneMeta || (activeTelemetry?.nyquist_warnings && activeTelemetry.nyquist_warnings.length > 0) || showClippingBadge) && (
        <div className="shrink-0 px-3 py-1 border-b border-[var(--border)] bg-[var(--bg-elevated)]/70 flex flex-wrap items-center justify-between gap-2 text-[10.5px]">
          {syntheticSceneMeta && (
            <span className="text-[var(--text-secondary)]">
              <strong className="text-[var(--accent)]">{syntheticSceneMeta.title}</strong> (+
              {syntheticSceneMeta.snr_db} dB): {syntheticSceneMeta.expected_physics_note}
            </span>
          )}
          <div className="flex items-center gap-2 font-mono-num">
            {showClippingBadge && activeTelemetry?.clipping_report && (
              <span className="px-1.5 py-0.2 rounded-xs bg-[var(--err)]/15 text-[var(--err)] border border-[var(--err)]/40">
                CLIPPING: {activeTelemetry.clipping_report.clipped_samples} smps (
                {(activeTelemetry.clipping_report.clipped_fraction * 100).toFixed(2)}%)
              </span>
            )}
            {activeTelemetry?.nyquist_warnings?.map((w, idx) => (
              <span
                key={idx}
                className="px-1.5 py-0.2 rounded-xs bg-[var(--warn-soft)] text-[var(--warn)]"
              >
                {w}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Track 1: Spectrogram with GPU Split Curtain, Contours, Veto Badges & Visual Diff */}
      <div className="flex-1 min-h-[160px] border-b border-[var(--border)]">
        <SpectrogramCanvas
          tile={tile}
          underlayTile={ltsaTile}
          altTile={splitMode === 'off' ? null : altTile}
          splitX={splitMode === 'off' ? -1 : splitX}
          onChangeSplitX={setSplitX}
          altLabel={splitMode === 'pcen' ? 'PCEN (Lostanlen 2018)' : '4-Stage WMD Denoised'}
          params={params}
          totalDurationSec={summary.durationSec}
          viewStartSec={viewStartSec}
          viewEndSec={viewEndSec}
          freqMinHz={freqMinHz}
          freqMaxHz={freqMaxHz}
          activeTool={activeTool}
          playheadSec={playheadSec}
          selections={selections}
          selectedRowId={selectedRowId}
          hits={effectiveHits}
          contours={activeTelemetry?.accepted_contours}
          vetoedCandidates={activeTelemetry?.vetoed_candidates}
          groundTruth={activeRefEvents}
          diffStatusByHitId={diffMetrics?.statusByHitId}
          matchedGtIndices={diffMetrics?.matchedGtIndices}
          densityHistogram={densityHistogram}
          showOverlays={showOverlays}
          overlayMode={overlayMode}
          activeProgress={activeProgress}
          dbUnitLabel={dbUnitLabel}
          title={`${summary.name} (Glass-Box)`}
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
          onInspectDetection={onInspectDetection}
        />
      </div>

      {/* Track 2: Synchronized Waveform Strip */}
      <div className="h-[52px] shrink-0 border-b border-[var(--border)] bg-[var(--bg-surface)]">
        <WaveformStrip
          waveform={waveform}
          playheadSec={playheadSec}
          onSeek={onSeek}
          height={50}
          globalPeak={globalWaveformPeak}
          sampleRepr={summary.sampleRepr}
          viewStartSec={viewStartSec}
          viewEndSec={viewEndSec}
          totalDurationSec={summary.durationSec}
          onChangeViewRange={onChangeViewRange}
        />
      </div>

      {/* Track 3: "Why It Fired" Decision Statistic + OS-CFAR Floor + Draggable Threshold Line */}
      <div className="h-[104px] shrink-0 border-b border-[var(--border)] bg-[var(--bg-surface)] flex flex-col">
        <div className="h-5 shrink-0 px-2.5 border-b border-[var(--border)] flex items-center justify-between text-[10px] font-mono-num">
          <span className="text-[var(--text-primary)] font-semibold">
            Track 3 · Why It Fired ({activeTelemetry?.method ?? 'Idle'}) · Drag vertically to test threshold Δ
          </span>
          <div className="flex items-center gap-2">
            {activeTelemetry && (
              <span className="text-[var(--text-muted)]">
                Vetoed: {activeTelemetry.vetoed_candidates.length} · Contours:{' '}
                {activeTelemetry.accepted_contours.length}
              </span>
            )}
            {Math.abs(thresholdOffset) >= 0.05 && (
              <>
                <span className="text-[var(--warn)]">
                  ΔThresh {thresholdOffset >= 0 ? '+' : ''}
                  {thresholdOffset.toFixed(1)} {activeTelemetry?.stat_unit ?? 'dB'} ({effectiveHits.length} preview)
                </span>
                <button
                  type="button"
                  onClick={() => setThresholdOffset(0)}
                  className="px-1 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] flex items-center gap-0.5"
                >
                  <RotateCcw className="w-2.5 h-2.5" />
                  Reset
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const base = decisionBoundsRef.current.baseThresh;
                    onRunDetectorQuick(undefined, Math.max(1, Number((base + thresholdOffset).toFixed(1))));
                    setThresholdOffset(0);
                  }}
                  className="px-1.5 rounded-xs bg-[var(--accent-soft)] border border-[var(--accent)]/40 text-[var(--accent)]"
                >
                  Commit to Rust
                </button>
              </>
            )}
          </div>
        </div>
        <div className="flex-1 min-h-0 flex">
          <div className="w-11 shrink-0 border-r border-[var(--border)] bg-[var(--bg-surface)] flex flex-col justify-between items-end pr-1 py-0.5 text-[8.5px] font-mono-num text-[var(--text-muted)] select-none">
            <span>{track3Bounds.empty ? '' : track3Bounds.yMax.toFixed(1)}</span>
            <span>{track3Bounds.empty ? 'STAT' : track3Bounds.shortUnit}</span>
            <span>{track3Bounds.empty ? '' : track3Bounds.yMin.toFixed(1)}</span>
          </div>
          <div
            data-testid="glassbox-decision-track"
            className="flex-1 min-w-0 relative cursor-ns-resize"
            onMouseDown={(e) => {
              if (!activeTelemetry || activeTelemetry.times_sec.length === 0) return;
              e.preventDefault();
              setDraggingThresh(true);
            }}
            onMouseMove={(e) => {
              if (!activeTelemetry || activeTelemetry.times_sec.length === 0) return;
              const rect = e.currentTarget.getBoundingClientRect();
              const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
              const tCur = viewStartSec + frac * (viewEndSec - viewStartSec);
              const arr = activeTelemetry.times_sec;
              let lo = 0;
              let hi = arr.length - 1;
              while (lo < hi) {
                const mid = (lo + hi) >> 1;
                if (arr[mid] < tCur) lo = mid + 1;
                else hi = mid;
              }
              const idx = Math.max(0, Math.min(arr.length - 1, lo));
              setTrack3Hover({
                t: arr[idx],
                stat: activeTelemetry.decision_curve[idx] ?? 0,
                thresh: (activeTelemetry.threshold_curve[idx] ?? 0) + thresholdOffset,
                floor: activeTelemetry.noise_floor_curve[idx] ?? 0,
              });
            }}
            onMouseLeave={() => setTrack3Hover(null)}
            title="Drag vertically to shift detection threshold and preview triggers & F1 live (0 Rust IPCs)"
          >
            <canvas
              ref={decisionCanvasRef}
              data-testid="glassbox-track3-canvas"
              data-pad-l="0"
              data-pad-r="0"
              className="w-full h-full block"
            />
            {track3Hover && (
              <div
                data-testid="glassbox-track3-hover"
                className="absolute top-1 right-1.5 px-1.5 py-0.5 rounded-xs bg-[var(--bg-elevated)]/92 border border-[var(--border-strong)] text-[9.5px] font-mono-num text-[var(--text-primary)] pointer-events-none shadow-sm"
              >
                t={track3Hover.t.toFixed(3)}s · Stat{' '}
                <span className="text-[var(--accent)]">{track3Hover.stat.toFixed(1)}</span> · Thresh{' '}
                <span className="text-[var(--err)]">{track3Hover.thresh.toFixed(1)}</span> · Floor{' '}
                <span className="text-[var(--text-muted)]">{track3Hover.floor.toFixed(1)}</span>
              </div>
            )}
          </div>
          <div className="w-12 shrink-0 border-l border-[var(--border)] bg-[var(--bg-surface)] flex flex-col justify-center gap-0.5 pl-1 text-[8.5px] font-mono-num select-none">
            <span className="text-[var(--accent)]">Stat</span>
            <span className="text-[var(--err)]">Thresh</span>
            <span className="text-[var(--text-muted)]">Floor</span>
          </div>
        </div>
      </div>

      {/* Track 4: Switchable Acoustic Physics Strip (Click any point → 4-Quadrant Microscope) */}
      <div className="h-[88px] shrink-0 bg-[var(--bg-surface)] flex flex-col">
        <div className="h-5 shrink-0 px-2.5 border-b border-[var(--border)] flex items-center justify-between text-[10px]">
          <div className="flex items-center gap-1.5">
            <span className="font-mono-num font-semibold text-[var(--text-primary)]">
              Track 4 · Physics
            </span>
            {(
              [
                ['ici', 'ICI/IPI (ms)'],
                ['peak_freq', 'Peak Freq (kHz)'],
                ['bearing', 'Bearing-Time (°)'],
                ['snr', 'SNR Margin (dB)'],
              ] as const
            ).map(([id, lbl]) => (
              <button
                key={id}
                type="button"
                onClick={() => setPhysicsMode(id)}
                className={`px-1.5 py-0 rounded-xs font-mono-num border transition-colors ${
                  physicsMode === id
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                    : 'text-[var(--text-muted)] border-transparent hover:text-[var(--text-primary)]'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
          <span className="font-mono-num text-[var(--text-muted)]">
            Click any dot → 4-Quadrant Microscope
          </span>
        </div>
        <div className="flex-1 min-h-0 flex">
          <div className="w-11 shrink-0 border-r border-[var(--border)] bg-[var(--bg-surface)] flex flex-col justify-between items-end pr-1 py-0.5 text-[8.5px] font-mono-num text-[var(--text-muted)] select-none">
            <span>{track4Data.pts.length > 0 ? track4Data.yMax.toFixed(1) : ''}</span>
            <span>{track4Data.unit}</span>
            <span>{track4Data.pts.length > 0 ? track4Data.yMin.toFixed(1) : ''}</span>
          </div>
          <div
            className="flex-1 min-w-0 relative cursor-pointer"
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const mx = e.clientX - rect.left;
              const my = e.clientY - rect.top;
              let best: DetectorHit | null = null;
              let bestDist = 18;
              for (const p of physicsPointsRef.current) {
                const d = Math.hypot(p.xPx - mx, p.yPx - my);
                if (d < bestDist) {
                  bestDist = d;
                  best = p.hit;
                }
              }
              if (best) {
                onInspectDetection({
                  tStart: best.tStart,
                  tEnd: best.tEnd,
                  fLow: best.fLow,
                  fHigh: best.fHigh,
                  label: best.label,
                  detector: best.detector,
                  snrDb: best.snrDb,
                  selectionId: findSelectionIdForHit(best),
                });
              }
            }}
          >
            <canvas
              ref={physicsCanvasRef}
              data-testid="glassbox-track4-canvas"
              data-pad-l="0"
              data-pad-r="0"
              className="w-full h-full block"
            />
          </div>
          <div className="w-12 shrink-0 border-l border-[var(--border)] bg-[var(--bg-surface)]" />
        </div>
      </div>
    </div>
  );
};
