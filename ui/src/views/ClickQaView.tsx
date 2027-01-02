import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Check,
  Compass,
  Crosshair,
  Filter,
  Loader2,
  Navigation,
  Play,
  Plus,
  Ruler,
  Tag,
  Trash2,
  Undo2,
  Waves,
  X,
} from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';

/** Lightweight Inferno-style perceptual colormap helper for Panel 1 Click Spectra canvas. */
function sampleColormapRgb(tRaw: number, _cmap?: string): [number, number, number] {
  const t = Math.max(0, Math.min(1, tRaw));
  const stops: [number, number, number][] = [
    [10, 7, 26],
    [66, 10, 104],
    [147, 38, 103],
    [221, 81, 58],
    [252, 165, 10],
    [252, 255, 164],
  ];
  const scaled = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * frac),
    Math.round(a[1] + (b[1] - a[1]) * frac),
    Math.round(a[2] + (b[2] - a[2]) * frac),
  ];
}
import type {
  AudioSummary,
  BearingTrackPoint,
  ClickQaItem,
  DspParams,
  Localize3dTdoaResult,
  Localization2DInfo,
  MultipathRangeResult,
  ProgressEventPayload,
  SelectionRow,
  SpermIpiInfo,
  TmaObservation,
  TmaResult,
} from '../types/soniclet';

interface ClickQaViewProps {
  summary: AudioSummary | null;
  channel: number;
  params: DspParams;
  viewStartSec?: number;
  viewEndSec?: number;
  shrimpVetoEnabled: boolean;
  onToggleShrimpVeto: (v: boolean) => void;
  onPlayRange: (startSec: number, endSec: number) => void;
  onPushSelections: (rows: SelectionRow[]) => void;
  onLog?: (msg: string) => void;
}

const HARP_4CH_EXAMPLE = {
  soundSpeed: 1500,
  hydrophones: [
    [0, 0, -500],
    [120, 0, -505],
    [60, 105, -510],
    [60, 35, -430],
  ] as [number, number, number][],
  // Exact N - 1 relative TDOAs (s) vs. Hydrophone H1 (ref = 0) for target at (240, 180, -320) m
  tdoasSec: [-0.043472, -0.051732, -0.062586],
};

const TOWED_ARRAY_TMA_EXAMPLE: TmaObservation[] = [
  // Exact crossing starboard bearings for a whale at (250, 220) m with vessel course turn on fix 5
  { time_sec: 0, x_m: 0, y_m: 0, heading_deg: 0, bearing_deg: 48.65 },
  { time_sec: 30, x_m: 0, y_m: 120, heading_deg: 0, bearing_deg: 68.2 },
  { time_sec: 60, x_m: 0, y_m: 240, heading_deg: 0, bearing_deg: 94.57 },
  { time_sec: 90, x_m: 0, y_m: 360, heading_deg: 0, bearing_deg: 119.25 },
  { time_sec: 120, x_m: 40, y_m: 460, heading_deg: 30, bearing_deg: 108.81 },
];

export const ClickQaView: React.FC<ClickQaViewProps> = ({
  summary,
  channel,
  params,
  viewStartSec = 0,
  viewEndSec,
  shrimpVetoEnabled,
  onToggleShrimpVeto,
  onPlayRange,
  onPushSelections,
  onLog,
}) => {
  const [subTab, setSubTab] = useState<'qa' | 'localization'>('qa');
  const [preset, setPreset] = useState<'click_classifier' | 'beaked' | 'nbhf' | 'click_template'>('click_classifier');
  const [scope, setScope] = useState<'15s' | 'full'>('15s');
  const [clicks, setClicks] = useState<ClickQaItem[]>([]);
  const [totalClicksFound, setTotalClicksFound] = useState(0);
  const [undoClicks, setUndoClicks] = useState<ClickQaItem[][]>([]);
  const [freqsKhz, setFreqsKhz] = useState<number[]>([]);
  const [vetoedShrimp, setVetoedShrimp] = useState(0);
  const [spermIpi, setSpermIpi] = useState<SpermIpiInfo | null>(null);
  const [bearings, setBearings] = useState<BearingTrackPoint[]>([]);
  const [loc2d, setLoc2d] = useState<Localization2DInfo | null>(null);
  const [selectedClickId, setSelectedClickId] = useState<string | null>(null);
  const [bulkIds, setBulkIds] = useState<Set<string>>(new Set());
  const [relabelText, setRelabelText] = useState('');
  const [loading, setLoading] = useState(false);
  const [qaProgress, setQaProgress] = useState<ProgressEventPayload | null>(null);
  const [reclassBusy, setReclassBusy] = useState(false);
  const [reclassSummary, setReclassSummary] = useState<string | null>(null);
  const [mhtTrainCount, setMhtTrainCount] = useState<number | null>(null);
  const panel1CanvasRef = useRef<HTMLCanvasElement | null>(null);
  const panel1DisplayedRef = useRef<ClickQaItem[]>([]);

  // Wave 3: 3D Volumetric TDOA state
  const [tdoaHydrophones, setTdoaHydrophones] = useState<[number, number, number][]>(
    HARP_4CH_EXAMPLE.hydrophones.map((h) => [...h] as [number, number, number]),
  );
  const [tdoaSecList, setTdoaSecList] = useState<number[]>([...HARP_4CH_EXAMPLE.tdoasSec]);
  const [tdoaSoundSpeed, setTdoaSoundSpeed] = useState(HARP_4CH_EXAMPLE.soundSpeed);
  const [tdoaResult, setTdoaResult] = useState<Localize3dTdoaResult | null>(null);
  const [tdoaBusy, setTdoaBusy] = useState(false);

  // Wave 3: Moving-Boat TMA state
  const [tmaObs, setTmaObs] = useState<TmaObservation[]>(
    TOWED_ARRAY_TMA_EXAMPLE.map((o) => ({ ...o })),
  );
  const [tmaResult, setTmaResult] = useState<TmaResult | null>(null);
  const [tmaBusy, setTmaBusy] = useState(false);

  // Wave 3: Single-Hydrophone Multipath Ranging (Thode 2004)
  const [mpHydroDepthM, setMpHydroDepthM] = useState(120);
  const [mpWaterDepthM, setMpWaterDepthM] = useState(800);
  const [mpSoundSpeed, setMpSoundSpeed] = useState(1500);
  const [mpResult, setMpResult] = useState<MultipathRangeResult | null>(null);
  const [mpBusy, setMpBusy] = useState(false);

  const handleSolve3dTdoa = async () => {
    setTdoaBusy(true);
    try {
      const res = await sonicBackend.localize3dTdoa(tdoaHydrophones, tdoaSecList, tdoaSoundSpeed);
      setTdoaResult(res);
      onLog?.(
        `3D TDOA solved: (${res.x_m.toFixed(1)}, ${res.y_m.toFixed(1)}, ${res.z_m.toFixed(1)}) m, GDOP ${res.gdop.toFixed(2)}, residual ${res.residual_ms.toFixed(2)} ms`,
      );
    } catch {
      // Reported via sonicBackend.onError
    } finally {
      setTdoaBusy(false);
    }
  };

  const handleSolveTma = async () => {
    setTmaBusy(true);
    try {
      const res = await sonicBackend.solveTmaBearings(tmaObs);
      setTmaResult(res);
      onLog?.(
        `TMA solved: target (${res.target_x_m.toFixed(1)}, ${res.target_y_m.toFixed(1)}) m, range ${res.range_m.toFixed(1)} m, residual ${res.residual_deg.toFixed(2)}°`,
      );
    } catch {
      // Reported via sonicBackend.onError
    } finally {
      setTmaBusy(false);
    }
  };

  const handleEstimateMultipath = async () => {
    if (!summary) return;
    setMpBusy(true);
    try {
      const end = viewEndSec !== undefined ? Math.min(summary.durationSec, viewEndSec) : Math.min(summary.durationSec, 15);
      const start = Math.max(0, Math.min(end - 0.05, viewStartSec));
      const res = await sonicBackend.estimateMultipathRange(
        start,
        end,
        mpHydroDepthM,
        mpWaterDepthM,
        mpSoundSpeed,
        channel,
      );
      setMpResult(res);
      onLog?.(
        `Multipath range: Δt_sr=${res.direct_surface_lag_ms.toFixed(2)} ms, slant=${res.slant_range_m.toFixed(1)} m, depth=${res.estimated_depth_m.toFixed(1)} m`,
      );
    } catch {
      // Reported via sonicBackend.onError
    } finally {
      setMpBusy(false);
    }
  };

  const handleOfflineReclassify = async (mode: 'mht' | 'matched_template') => {
    if (clicks.length === 0) return;
    setReclassBusy(true);
    try {
      const res = await sonicBackend.reclassifyClicksOffline(mode);
      setReclassSummary(res.summary);
      if (res.mht) {
        setMhtTrainCount(res.mht.trains.length);
      }
      onLog?.(res.summary);
    } catch (err) {
      setReclassSummary(
        `Offline re-classification failed: ${err instanceof Error ? err.message : String(err)}`,
      );
    } finally {
      setReclassBusy(false);
    }
  };

  const runAnalysis = useCallback(async () => {
    if (!summary) return;
    setLoading(true);
    setReclassSummary(null);
    setMhtTrainCount(null);
    const fullFile = scope === 'full';
    const span = fullFile ? summary.durationSec : Math.min(summary.durationSec, 15.0);
    setQaProgress({
      op: 'detector',
      detector: preset,
      pct: 0,
      processed_sec: 0,
      total_sec: span,
      detections_so_far: 0,
      eta_sec: null,
      stage: fullFile ? 'Scanning entire recording…' : 'Scanning 15 s window…',
      done: false,
    });
    try {
      const nyq = summary.sampleRateHz * 0.5;
      const band =
        preset === 'nbhf'
          ? { lowHz: 100_000, highHz: Math.min(nyq * 0.98, 160_000) }
          : preset === 'beaked'
            ? { lowHz: 20_000, highHz: Math.min(nyq * 0.98, 60_000) }
            : { lowHz: Math.min(nyq * 0.25, 10_000), highHz: Math.min(nyq * 0.98, 90_000) };
      const effectiveParams: DspParams = { ...params, shrimpVetoEnabled };
      const clkRes = await sonicBackend.runDetectorsAsync(
        preset,
        channel,
        0,
        span,
        effectiveParams,
        5.0,
        {
          ...band,
          fullFile,
          onProgress: (ev) => setQaProgress(ev),
        },
      );
      setClicks(clkRes.clicks);
      setTotalClicksFound(clkRes.totalClassifiedClicksFound ?? clkRes.clicks.length);
      setUndoClicks([]);
      setBulkIds(new Set());
      setSelectedClickId(clkRes.clicks[0]?.id ?? null);
      setFreqsKhz(clkRes.clickFreqsKhz);
      setVetoedShrimp(clkRes.vetoedShrimpCount);
      onLog?.(clkRes.summary);

      if (clkRes.cancelled) {
        return;
      }

      const ipiSpan = Math.min(span, 30.0);
      const ipiRes = await sonicBackend.runDetectorsAsync(
        'sperm_ipi',
        channel,
        0,
        ipiSpan,
        effectiveParams,
        5.0,
        {
          lowHz: Math.min(nyq * 0.2, 2000),
          highHz: Math.min(nyq * 0.95, 16_000),
          fullFile: false,
        },
      );
      setSpermIpi(ipiRes.spermIpi);

      if (summary.channels >= 2) {
        const brgRes = await sonicBackend.runDetectorsAsync(
          'bearing',
          channel,
          0,
          ipiSpan,
          effectiveParams,
          5.0,
          { fullFile: false },
        );
        setBearings(brgRes.bearings);
        setLoc2d(brgRes.localization2d);
      } else {
        setBearings([]);
        setLoc2d(null);
      }
    } catch (err) {
      onLog?.(`Click QA analysis failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLoading(false);
      setQaProgress(null);
    }
  }, [summary, preset, scope, channel, params, shrimpVetoEnabled, onLog]);

  useEffect(() => {
    if (summary) {
      void runAnalysis();
    } else {
      setClicks([]);
      setSpermIpi(null);
      setBearings([]);
      setLoc2d(null);
      setVetoedShrimp(0);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [summary?.id, preset, shrimpVetoEnabled, channel]);

  const mutateClicks = (next: ClickQaItem[]) => {
    setUndoClicks((u) => [...u.slice(-19), clicks]);
    setClicks(next);
  };

  const handleUndoBulk = () => {
    if (undoClicks.length === 0) return;
    const prev = undoClicks[undoClicks.length - 1];
    setUndoClicks((u) => u.slice(0, -1));
    setClicks(prev);
  };

  const applyBulkStatus = (status: 'accepted' | 'rejected') => {
    if (bulkIds.size === 0) return;
    mutateClicks(clicks.map((c) => (bulkIds.has(c.id) ? { ...c, status } : c)));
  };

  const applyBulkDelete = () => {
    if (bulkIds.size === 0) return;
    mutateClicks(clicks.filter((c) => !bulkIds.has(c.id)));
    setBulkIds(new Set());
  };

  const applyBulkRelabel = () => {
    if (bulkIds.size === 0 || !relabelText.trim()) return;
    mutateClicks(clicks.map((c) => (bulkIds.has(c.id) ? { ...c, speciesClass: relabelText.trim() } : c)));
    setRelabelText('');
  };

  const activeClick = clicks.find((c) => c.id === selectedClickId) ?? clicks[0] ?? null;

  const meanSpectrumDb = useMemo(() => {
    if (clicks.length === 0 || freqsKhz.length === 0) return [];
    const n = freqsKhz.length;
    const acc = new Array<number>(n).fill(0);
    let cnt = 0;
    for (const c of clicks) {
      if (c.spectrumDb.length === n) {
        for (let i = 0; i < n; i++) acc[i] += c.spectrumDb[i];
        cnt++;
      }
    }
    return cnt > 0 ? acc.map((v) => v / cnt) : [];
  }, [clicks, freqsKhz]);

  const iciStats = useMemo(() => {
    const icis: number[] = [];
    for (let i = 1; i < clicks.length; i++) {
      const dtMs = (clicks[i].peakTimeSec - clicks[i - 1].peakTimeSec) * 1000;
      if (dtMs > 1 && dtMs < 500) icis.push(dtMs);
    }
    icis.sort((a, b) => a - b);
    const median = icis.length > 0 ? icis[Math.floor(icis.length / 2)] : 0;
    const bins = [10, 25, 50, 75, 100, 150, 200, 300, 500];
    const counts = bins.map(() => 0);
    for (const v of icis) {
      const idx = bins.findIndex((b) => v <= b);
      if (idx >= 0) counts[idx]++;
    }
    return { median, bins, counts };
  }, [clicks]);

  const meanPeakKhz = useMemo(() => {
    if (clicks.length === 0) return 0;
    return clicks.reduce((s, c) => s + c.peakFreqKhz, 0) / clicks.length;
  }, [clicks]);

  const maxIciCnt = Math.max(...iciStats.counts, 1);
  const nyqKhz = (summary?.sampleRateHz ?? 48000) / 2000;
  const specMin = meanSpectrumDb.length > 0 ? Math.min(...meanSpectrumDb) - 6 : -100;
  const specMax = meanSpectrumDb.length > 0 ? Math.max(...meanSpectrumDb) + 6 : 0;

  // Responsive 100%-width HiDPI <canvas> for Panel 1 (Concatenated Click Spectra across up to 320 stratified clicks)
  const panel1Clicks = useMemo(() => {
    const withSpec = clicks.filter((c) => c.spectrumDb.length > 0);
    const maxCols = 320;
    if (withSpec.length <= maxCols) return withSpec;
    const step = withSpec.length / maxCols;
    return Array.from(
      { length: maxCols },
      (_, i) => withSpec[Math.min(withSpec.length - 1, Math.floor(i * step))],
    );
  }, [clicks]);
  panel1DisplayedRef.current = panel1Clicks;

  useEffect(() => {
    const c = panel1CanvasRef.current;
    if (!c || subTab !== 'qa' || panel1Clicks.length === 0) return;
    const draw = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cssW = Math.max(240, c.clientWidth);
      const cssH = Math.max(140, c.clientHeight);
      const w = Math.floor(cssW * dpr);
      const h = Math.floor(cssH * dpr);
      if (c.width !== w || c.height !== h) {
        c.width = w;
        c.height = h;
      }
      const ctx = c.getContext('2d');
      if (!ctx) return;

      const cs = getComputedStyle(document.documentElement);
      const bg = cs.getPropertyValue('--canvas-bg').trim() || '#0b101b';
      const borderCol = cs.getPropertyValue('--border').trim() || '#1e293b';
      const textMuted = cs.getPropertyValue('--text-muted').trim() || '#94a3b8';
      const warnCol = cs.getPropertyValue('--warn').trim() || '#f59e0b';

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const padL = Math.round(38 * dpr);
      const padR = Math.round(28 * dpr);
      const padT = Math.round(8 * dpr);
      const padB = Math.round(20 * dpr);
      const pw = Math.max(20, w - padL - padR);
      const ph = Math.max(20, h - padT - padB);

      const nCols = panel1Clicks.length;
      const colW = pw / Math.max(1, nCols);

      let loDb = Infinity;
      let hiDb = -Infinity;
      for (let i = 0; i < nCols; i++) {
        const sp = panel1Clicks[i].spectrumDb;
        for (let r = 0; r < sp.length; r++) {
          const v = sp[r];
          if (Number.isFinite(v)) {
            if (v < loDb) loDb = v;
            if (v > hiDb) hiDb = v;
          }
        }
      }
      if (!Number.isFinite(loDb) || !Number.isFinite(hiDb) || hiDb <= loDb) {
        loDb = specMin;
        hiDb = specMax;
      }
      const spanDb = Math.max(1, hiDb - loDb);

      for (let ci = 0; ci < nCols; ci++) {
        const clk = panel1Clicks[ci];
        const sp = clk.spectrumDb;
        const nRows = Math.max(1, sp.length);
        const cellH = ph / nRows;
        const x = padL + ci * colW;
        for (let ri = 0; ri < nRows; ri++) {
          const norm = Math.max(0, Math.min(1, (sp[ri] - loDb) / spanDb));
          const [r, g, b] = sampleColormapRgb(norm, params.colormap);
          ctx.fillStyle = `rgb(${r},${g},${b})`;
          const y = padT + ph - (ri + 1) * cellH;
          ctx.fillRect(x, y, Math.ceil(colW + 0.5), Math.ceil(cellH + 0.5));
        }
        if (clk.id === activeClick?.id) {
          ctx.strokeStyle = warnCol;
          ctx.lineWidth = Math.max(1.5, 1.5 * dpr);
          ctx.strokeRect(x, padT, Math.max(2 * dpr, colW), ph);
        }
      }

      // Plot border & axes
      ctx.strokeStyle = borderCol;
      ctx.lineWidth = dpr;
      ctx.strokeRect(padL, padT, pw, ph);

      ctx.fillStyle = textMuted;
      ctx.font = `${Math.round(9.5 * dpr)}px "JetBrains Mono", monospace`;
      ctx.textAlign = 'right';
      for (const frac of [0, 0.5, 1]) {
        const fKhz = frac * nyqKhz;
        const y = padT + (1 - frac) * ph;
        ctx.fillText(`${fKhz.toFixed(0)}k`, padL - 4 * dpr, y + 3 * dpr);
      }

      // X-axis click index labels
      ctx.textAlign = 'left';
      ctx.fillText('#1', padL, h - 5 * dpr);
      ctx.textAlign = 'center';
      ctx.fillText(
        `Click Index (${clicks.length} shown${totalClicksFound > clicks.length ? ` of ${totalClicksFound.toLocaleString()}` : ''})`,
        padL + pw * 0.5,
        h - 5 * dpr,
      );
      ctx.textAlign = 'right';
      ctx.fillText(`#${clicks.length}`, padL + pw, h - 5 * dpr);

      // Compact vertical dB colorbar on right
      const cbX = padL + pw + 6 * dpr;
      const cbW = 8 * dpr;
      for (let py = 0; py < ph; py++) {
        const t = 1 - py / Math.max(1, ph - 1);
        const [r, g, b] = sampleColormapRgb(t, params.colormap);
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(cbX, padT + py, cbW, 1.5);
      }
      ctx.strokeStyle = borderCol;
      ctx.strokeRect(cbX, padT, cbW, ph);
    };
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(c);
    return () => ro.disconnect();
  }, [panel1Clicks, activeClick?.id, clicks.length, totalClicksFound, nyqKhz, params.colormap, specMin, specMax, subTab]);

  if (!summary && subTab === 'qa') {
    return (
      <div className="w-full h-full flex flex-col items-center justify-center p-6 bg-[var(--bg-app)] text-center gap-3">
        <Activity className="w-9 h-9 text-[var(--accent)] opacity-80" />
        <h2 className="text-[14px] font-semibold text-[var(--text-primary)] m-0">
          Load an Audio Recording for Click &amp; DetEdit QA
        </h2>
        <p className="text-[12px] text-[var(--text-muted)] max-w-md m-0">
          Open a recording or demo clip to run real Rust SPICE click detection, PAMGuard Click
          Classification, Sperm Whale Cepstral IPI, and Stereo TDOA Bearing Localization.
        </p>
        <button
          type="button"
          onClick={() => setSubTab('localization')}
          className="px-3 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11.5px] text-[var(--text-primary)] flex items-center gap-1.5"
        >
          <Crosshair className="w-3.5 h-3.5 text-[var(--accent)]" />
          Open 3D / TMA / Multipath Localization Solver
        </button>
      </div>
    );
  }

  return (
    <div className="w-full h-full overflow-y-auto p-4 bg-[var(--bg-app)] space-y-4">
      {/* Header + Sub-Tab Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-[15px] font-semibold text-[var(--text-primary)] m-0">
            Click QA (DetEdit / LabelVis), Sperm Whale IPI &amp; Array Localization
          </h1>
          <p className="text-[12px] text-[var(--text-muted)] m-0 mt-0.5">
            {subTab === 'qa'
              ? <>Real Rust SPICE / PAMGuard click spectra (MSP), aligned waveform stack (MSN), ICI histogram, and GCC-PHAT bearings for <strong className="text-[var(--text-primary)]">{summary?.name ?? 'No File'}</strong>.</>
              : 'Interactive 3D Volumetric TDOA, Moving-Boat Target Motion Analysis (TMA), and Thode (2004) Single-Hydrophone Multipath Ranging.'}
          </p>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          <div
            className="inline-flex items-center p-0.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] text-[11px]"
            role="tablist"
            aria-label="Click QA Sub-Tabs"
          >
            <button
              type="button"
              role="tab"
              aria-selected={subTab === 'qa'}
              onClick={() => setSubTab('qa')}
              className={`px-2.5 py-1 rounded-xs font-medium whitespace-nowrap transition-colors ${
                subTab === 'qa'
                  ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              Click QA &amp; DetEdit
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={subTab === 'localization'}
              onClick={() => setSubTab('localization')}
              className={`px-2.5 py-1 rounded-xs font-medium whitespace-nowrap transition-colors ${
                subTab === 'localization'
                  ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              }`}
            >
              3D / TMA / Multipath Localization
            </button>
          </div>

          {subTab === 'qa' && (
            <>
          <select
            value={preset}
            onChange={(e) => setPreset(e.target.value as typeof preset)}
            className="bg-[var(--bg-surface)] border border-[var(--border)] rounded-sm px-2 py-1.5 text-[11px] text-[var(--text-primary)]"
          >
            <option value="click_classifier">Delphinid Classifier</option>
            <option value="beaked">Beaked Whale Sweep</option>
            <option value="nbhf">NBHF Porpoise / Kogia</option>
            <option value="click_template">Matched-Template Click</option>
          </select>
          <button
            type="button"
            onClick={() => onToggleShrimpVeto(!shrimpVetoEnabled)}
            className={`px-2.5 py-1.5 rounded-sm border text-[11px] font-medium flex items-center gap-1.5 ${
              shrimpVetoEnabled
                ? 'border-[var(--ok)] bg-[var(--ok-soft)] text-[var(--ok)]'
                : 'border-[var(--border)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'
            }`}
          >
            <Filter className="w-3.5 h-3.5" />
            Shrimp Veto: {shrimpVetoEnabled ? 'ON' : 'OFF'}
          </button>
          <div
            className="inline-flex items-center p-0.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] text-[10.5px]"
            role="group"
            aria-label="Click QA Scan Scope"
          >
            {(
              [
                ['15s', '15 s'],
                ['full', 'Entire File'],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setScope(id)}
                className={`px-2 py-1 rounded-xs font-medium whitespace-nowrap transition-colors ${
                  scope === id
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <button
            type="button"
            disabled={loading}
            onClick={() => void runAnalysis()}
            className="px-2 py-1 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[10.5px] font-semibold flex items-center gap-1 disabled:opacity-50 whitespace-nowrap"
          >
            {loading ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
            Run QA
          </button>
          <button
            type="button"
            disabled={clicks.length === 0 || reclassBusy || loading}
            onClick={() => void handleOfflineReclassify('mht')}
            title="PAMGuard Offline Adaptive MHT Click Train Detector (re-runs on cached clicks)"
            className="px-2 py-1 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[10.5px] text-[var(--text-primary)] disabled:opacity-40 whitespace-nowrap"
          >
            MHT Trains
          </button>
          <button
            type="button"
            disabled={clicks.length === 0 || reclassBusy || loading}
            onClick={() => void handleOfflineReclassify('matched_template')}
            title="PAMGuard Offline Matched-Template Match/Reject Click Re-Classifier"
            className="px-2 py-1 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[10.5px] text-[var(--text-primary)] disabled:opacity-40 whitespace-nowrap"
          >
            Match/Reject
          </button>
            </>
          )}
        </div>
      </div>

      {subTab === 'qa' && loading && qaProgress && (
        <div
          data-testid="clickqa-progress-card"
          className="px-3 py-2 rounded-md bg-[var(--bg-surface)] border border-[var(--accent)]/40 space-y-1.5"
        >
          <div className="flex items-center justify-between gap-2 text-[11px] font-mono-num">
            <span className="flex items-center gap-1.5 text-[var(--text-primary)] font-medium">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent)]" />
              {qaProgress.stage || 'Scanning clicks…'}
            </span>
            <div className="flex items-center gap-2">
              <span className="text-[var(--accent)] font-semibold">
                {qaProgress.pct.toFixed(0)}%
              </span>
              {qaProgress.eta_sec !== null && qaProgress.eta_sec > 0.5 && (
                <span className="text-[var(--text-muted)]">
                  ETA {qaProgress.eta_sec.toFixed(1)}s
                </span>
              )}
              <button
                type="button"
                onClick={() => void sonicBackend.cancelActiveOperation()}
                className="px-2 py-0.5 rounded-xs bg-[var(--err)]/15 text-[var(--err)] border border-[var(--err)]/40 hover:bg-[var(--err)]/25 font-semibold"
              >
                Cancel
              </button>
            </div>
          </div>
          <div
            role="progressbar"
            aria-valuenow={Math.round(qaProgress.pct)}
            aria-valuemin={0}
            aria-valuemax={100}
            className="w-full h-1.5 rounded-full bg-[var(--bg-app)] overflow-hidden"
          >
            <div
              className="h-full bg-[var(--accent)] transition-[width] duration-150"
              style={{ width: `${Math.max(2, Math.min(100, qaProgress.pct))}%` }}
            />
          </div>
        </div>
      )}

      {subTab === 'qa' && reclassSummary && (
        <div
          data-testid="clickqa-reclassify-summary"
          className="px-3 py-2 rounded-sm bg-[var(--accent-soft)] border border-[var(--accent)]/40 text-[11.5px] font-mono-num text-[var(--text-primary)] flex items-center justify-between gap-2"
        >
          <span>{reclassSummary}</span>
          {mhtTrainCount !== null && (
            <span className="px-2 py-0.5 rounded-xs bg-[var(--bg-surface)] border border-[var(--border)] text-[var(--accent)] shrink-0">
              {mhtTrainCount} MHT train{mhtTrainCount === 1 ? '' : 's'}
            </span>
          )}
        </div>
      )}

      {subTab === 'localization' ? (
        <div className="space-y-4">
          {/* 1. 3D Volumetric TDOA Solver */}
          <div className="p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Crosshair className="w-4 h-4 text-[var(--accent)]" />
                <div>
                  <h2 className="text-[13px] font-semibold text-[var(--text-primary)] m-0">
                    3D Volumetric TDOA Localizer (Gauss-Newton + GDOP)
                  </h2>
                  <p className="text-[11px] text-[var(--text-muted)] m-0">
                    4+ hydrophone 3D array geometry (x, y, z in m) &amp; relative arrival times (s) relative to Hydrophone 1.
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-1.5 flex-wrap">
                <label className="flex items-center gap-1 text-[11px] text-[var(--text-muted)]">
                  c (m/s)
                  <input
                    type="number"
                    value={tdoaSoundSpeed}
                    onChange={(e) => setTdoaSoundSpeed(Math.max(300, Number(e.target.value)))}
                    className="w-16 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-1 font-mono-num text-[11px] text-[var(--text-primary)]"
                  />
                </label>
                <button
                  type="button"
                  onClick={() => {
                    setTdoaHydrophones(HARP_4CH_EXAMPLE.hydrophones.map((h) => [...h] as [number, number, number]));
                    setTdoaSecList([...HARP_4CH_EXAMPLE.tdoasSec]);
                    setTdoaSoundSpeed(HARP_4CH_EXAMPLE.soundSpeed);
                  }}
                  className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)]"
                >
                  Load 4-Ch HARP Example
                </button>
                <button
                  type="button"
                  disabled={tdoaBusy}
                  onClick={() => void handleSolve3dTdoa()}
                  className="px-2.5 py-1 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11px] font-semibold flex items-center gap-1 disabled:opacity-50"
                >
                  {tdoaBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3 h-3" />}
                  Solve 3D TDOA
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-7 space-y-2">
                <div className="overflow-x-auto">
                  <table className="w-full text-[11px] border-collapse">
                    <thead>
                      <tr className="border-b border-[var(--border)] text-[10px] uppercase text-[var(--text-muted)]">
                        <th className="py-1 px-1.5 text-left">Ch</th>
                        <th className="py-1 px-1.5 text-left">X (m)</th>
                        <th className="py-1 px-1.5 text-left">Y (m)</th>
                        <th className="py-1 px-1.5 text-left">Z (m)</th>
                        <th className="py-1 px-1.5 text-left">TDOA (s)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {tdoaHydrophones.map((hp, i) => (
                        <tr key={i} className="border-b border-[var(--border)]/50">
                          <td className="py-1 px-1.5 font-mono-num text-[var(--accent)]">H{i + 1}</td>
                          {[0, 1, 2].map((axis) => (
                            <td key={axis} className="py-1 px-1">
                              <input
                                type="number"
                                step="any"
                                value={hp[axis]}
                                onChange={(e) => {
                                  const v = Number(e.target.value);
                                  setTdoaHydrophones((prev) =>
                                    prev.map((row, rIdx) => {
                                      if (rIdx !== i) return row;
                                      const copy: [number, number, number] = [...row];
                                      copy[axis] = Number.isFinite(v) ? v : 0;
                                      return copy;
                                    }),
                                  );
                                }}
                                className="w-20 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
                              />
                            </td>
                          ))}
                          <td className="py-1 px-1">
                            {i === 0 ? (
                              <span className="inline-block w-24 px-1.5 py-0.5 font-mono-num text-[10.5px] text-[var(--text-muted)]">
                                0 (ref H1)
                              </span>
                            ) : (
                              <input
                                type="number"
                                step={0.001}
                                value={tdoaSecList[i - 1] ?? 0}
                                onChange={(e) => {
                                  const v = Number(e.target.value);
                                  setTdoaSecList((prev) =>
                                    prev.map((val, idx) => (idx === i - 1 ? (Number.isFinite(v) ? v : 0) : val)),
                                  );
                                }}
                                className="w-24 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
                              />
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {tdoaResult && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1">
                    <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                      <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Target (X, Y, Z)</div>
                      <div className="text-[11.5px] font-mono-num font-semibold text-[var(--accent)]">
                        {tdoaResult.x_m.toFixed(1)}, {tdoaResult.y_m.toFixed(1)}, {tdoaResult.z_m.toFixed(1)} m
                      </div>
                    </div>
                    <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                      <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Range / Az / El</div>
                      <div className="text-[11.5px] font-mono-num font-semibold text-[var(--text-primary)]">
                        {tdoaResult.range_m.toFixed(1)} m · {tdoaResult.azimuth_deg.toFixed(1)}° / {tdoaResult.elevation_deg.toFixed(1)}°
                      </div>
                    </div>
                    <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                      <div className="text-[9.5px] uppercase text-[var(--text-muted)]">GDOP</div>
                      <div className="text-[11.5px] font-mono-num font-semibold text-[var(--text-primary)]">
                        {tdoaResult.gdop.toFixed(2)}
                      </div>
                    </div>
                    <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                      <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Residual</div>
                      <div className={`text-[11.5px] font-mono-num font-semibold ${tdoaResult.converged ? 'text-[var(--ok)]' : 'text-[var(--warn)]'}`}>
                        {tdoaResult.residual_ms.toFixed(2)} ms ({tdoaResult.converged ? 'OK' : 'Check'})
                      </div>
                    </div>
                    {tdoaResult.sigma_xyz_m && (
                      <div className="col-span-2 sm:col-span-4 p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)] flex flex-wrap items-center justify-between gap-2 text-[10.5px] font-mono-num">
                        <span className="text-[var(--text-muted)]">
                          95% CRLB Uncertainty:{' '}
                          <strong className="text-[var(--ok)]">
                            ±{tdoaResult.sigma_xyz_m[0].toFixed(1)} m (X) · ±{tdoaResult.sigma_xyz_m[1].toFixed(1)} m (Y) · ±{tdoaResult.sigma_xyz_m[2].toFixed(1)} m (Z)
                          </strong>
                        </span>
                        {tdoaResult.condition_number !== undefined && (
                          <span className="text-[var(--text-muted)]">
                            cond(HᵀH) = {tdoaResult.condition_number.toFixed(1)}
                          </span>
                        )}
                      </div>
                    )}
                    {tdoaResult.uncertainty_warning && (
                      <div className="col-span-2 sm:col-span-4 px-2 py-1 rounded-sm bg-[var(--warn-soft)] border border-[var(--warn)]/40 text-[10.5px] text-[var(--warn)]">
                        {tdoaResult.uncertainty_warning}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* 2D Top-Down SVG Array + Solved Target Map + 95% Confidence Ellipse */}
              <div className="lg:col-span-5">
                {(() => {
                  const ptsX = [
                    ...tdoaHydrophones.map((h) => h[0]),
                    ...(tdoaResult ? [tdoaResult.x_m] : []),
                  ];
                  const ptsY = [
                    ...tdoaHydrophones.map((h) => h[1]),
                    ...(tdoaResult ? [tdoaResult.y_m] : []),
                  ];
                  const minX = Math.min(...ptsX, -10) - 30;
                  const maxX = Math.max(...ptsX, 10) + 30;
                  const minY = Math.min(...ptsY, -10) - 30;
                  const maxY = Math.max(...ptsY, 10) + 30;
                  const spanX = Math.max(1, maxX - minX);
                  const spanY = Math.max(1, maxY - minY);
                  const sx = (x: number) => 24 + ((x - minX) / spanX) * 272;
                  const sy = (y: number) => 156 - ((y - minY) / spanY) * 136;
                  const rxPx = tdoaResult?.sigma_xyz_m
                    ? Math.max(6, Math.min(72, (tdoaResult.sigma_xyz_m[0] / spanX) * 272))
                    : 0;
                  const ryPx = tdoaResult?.sigma_xyz_m
                    ? Math.max(6, Math.min(54, (tdoaResult.sigma_xyz_m[1] / spanY) * 136))
                    : 0;
                  return (
                    <svg
                      data-testid="localize-3d-svg"
                      viewBox="0 0 320 176"
                      className="w-full h-44 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]"
                    >
                      <line x1="24" y1="156" x2="296" y2="156" stroke="var(--border)" />
                      <line x1="24" y1="20" x2="24" y2="156" stroke="var(--border)" />
                      {tdoaHydrophones.map((h, i) => (
                        <g key={i}>
                          <circle cx={sx(h[0])} cy={sy(h[1])} r={4.5} fill="var(--accent)" />
                          <text x={sx(h[0]) + 6} y={sy(h[1]) + 3} fill="var(--text-secondary)" fontSize="9">
                            H{i + 1}
                          </text>
                        </g>
                      ))}
                      {tdoaResult && (
                        <g>
                          {tdoaHydrophones.map((h, i) => (
                            <line
                              key={i}
                              x1={sx(h[0])}
                              y1={sy(h[1])}
                              x2={sx(tdoaResult.x_m)}
                              y2={sy(tdoaResult.y_m)}
                              stroke="var(--warn)"
                              strokeOpacity={0.35}
                              strokeDasharray="3 2"
                            />
                          ))}
                          {rxPx > 0 && ryPx > 0 && (
                            <ellipse
                              data-testid="localize-3d-ellipse"
                              cx={sx(tdoaResult.x_m)}
                              cy={sy(tdoaResult.y_m)}
                              rx={rxPx}
                              ry={ryPx}
                              fill="var(--ok)"
                              fillOpacity={0.14}
                              stroke="var(--ok)"
                              strokeWidth={1.2}
                              strokeDasharray="3 2"
                            />
                          )}
                          {tdoaResult.ambiguous_dual_root && tdoaResult.alternate_solution && (
                            <circle
                              cx={sx(tdoaResult.alternate_solution[0])}
                              cy={sy(tdoaResult.alternate_solution[1])}
                              r={4.5}
                              fill="none"
                              stroke="var(--warn)"
                              strokeWidth={1.4}
                            />
                          )}
                          <circle cx={sx(tdoaResult.x_m)} cy={sy(tdoaResult.y_m)} r={5.5} fill="var(--ok)" stroke="var(--bg-surface)" strokeWidth={1.5} />
                          <text
                            x={Math.min(205, sx(tdoaResult.x_m) + 8)}
                            y={Math.max(16, sy(tdoaResult.y_m) - 6)}
                            fill="var(--ok)"
                            fontSize="9"
                            fontWeight="bold"
                          >
                            Target (z={tdoaResult.z_m.toFixed(0)}m)
                          </text>
                        </g>
                      )}
                      <text x="160" y="170" textAnchor="middle" fill="var(--text-muted)" fontSize="8.5">
                        Top-Down X–Y Map (m) · Dashed = 95% CRLB Ellipse
                      </text>
                    </svg>
                  );
                })()}
              </div>
            </div>
          </div>

          {/* 2. Moving-Boat Target Motion Analysis (TMA) */}
          <div className="p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Navigation className="w-4 h-4 text-[var(--accent)]" />
                <div>
                  <h2 className="text-[13px] font-semibold text-[var(--text-primary)] m-0">
                    Moving-Boat Target Motion Analysis (TMA + L/R Ambiguity + Kalman Track)
                  </h2>
                  <p className="text-[11px] text-[var(--text-muted)] m-0">
                    Towed-array crossing bearings over time with left/right mirror ambiguity resolution.
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-1.5 flex-wrap">
                <button
                  type="button"
                  onClick={() => setTmaObs(TOWED_ARRAY_TMA_EXAMPLE.map((o) => ({ ...o })))}
                  className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)]"
                >
                  Load Towed-Array Track Example
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setTmaObs((prev) => [
                      ...prev,
                      {
                        time_sec: (prev[prev.length - 1]?.time_sec ?? 0) + 30,
                        x_m: (prev[prev.length - 1]?.x_m ?? 0) + 20,
                        y_m: (prev[prev.length - 1]?.y_m ?? 0) + 100,
                        heading_deg: 0,
                        bearing_deg: 90,
                      },
                    ])
                  }
                  className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] text-[var(--text-primary)] flex items-center gap-1"
                >
                  <Plus className="w-3 h-3" /> Add Fix
                </button>
                <button
                  type="button"
                  disabled={tmaBusy || tmaObs.length < 2}
                  onClick={() => void handleSolveTma()}
                  className="px-2.5 py-1 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11px] font-semibold flex items-center gap-1 disabled:opacity-50"
                >
                  {tmaBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3 h-3" />}
                  Solve TMA
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-7 space-y-2">
                <div className="overflow-x-auto max-h-44 overflow-y-auto">
                  <table className="w-full text-[11px] border-collapse">
                    <thead className="sticky top-0 bg-[var(--bg-surface)]">
                      <tr className="border-b border-[var(--border)] text-[10px] uppercase text-[var(--text-muted)]">
                        <th className="py-1 px-1 text-left">t (s)</th>
                        <th className="py-1 px-1 text-left">Boat X (m)</th>
                        <th className="py-1 px-1 text-left">Boat Y (m)</th>
                        <th className="py-1 px-1 text-left">Hdg (°)</th>
                        <th className="py-1 px-1 text-left">Brg (°)</th>
                        <th className="py-1 px-1" />
                      </tr>
                    </thead>
                    <tbody>
                      {tmaObs.map((obs, idx) => (
                        <tr key={idx} className="border-b border-[var(--border)]/50">
                          {(['time_sec', 'x_m', 'y_m', 'heading_deg', 'bearing_deg'] as const).map((field) => (
                            <td key={field} className="py-1 px-1">
                              <input
                                type="number"
                                step="any"
                                value={obs[field]}
                                onChange={(e) => {
                                  const v = Number(e.target.value);
                                  setTmaObs((prev) =>
                                    prev.map((row, rIdx) =>
                                      rIdx === idx ? { ...row, [field]: Number.isFinite(v) ? v : 0 } : row,
                                    ),
                                  );
                                }}
                                className="w-[72px] tabular-nums bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
                              />
                            </td>
                          ))}
                          <td className="py-1 px-1 text-right">
                            <button
                              type="button"
                              disabled={tmaObs.length <= 2}
                              onClick={() => setTmaObs((prev) => prev.filter((_, i) => i !== idx))}
                              className="p-0.5 text-[var(--text-muted)] hover:text-[var(--err)] disabled:opacity-30"
                              aria-label="Remove TMA observation"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {tmaResult && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1">
                    <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                      <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Solved Target</div>
                      <div className="text-[11.5px] font-mono-num font-semibold text-[var(--ok)]">
                        ({tmaResult.target_x_m.toFixed(1)}, {tmaResult.target_y_m.toFixed(1)}) m
                      </div>
                    </div>
                    <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                      <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Range / Perp Dist</div>
                      <div className="text-[11.5px] font-mono-num font-semibold text-[var(--text-primary)]">
                        {tmaResult.range_m.toFixed(1)} m / {tmaResult.perp_distance_m.toFixed(1)} m
                      </div>
                    </div>
                    <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                      <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Bearing Residual</div>
                      <div className="text-[11.5px] font-mono-num font-semibold text-[var(--accent)]">
                        {tmaResult.residual_deg.toFixed(2)}°
                      </div>
                    </div>
                    <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                      <div className="text-[9.5px] uppercase text-[var(--text-muted)]">L/R Ambiguity</div>
                      <div className="text-[11.5px] font-mono-num font-semibold text-[var(--warn)]">
                        ({tmaResult.ambig_x_m.toFixed(0)}, {tmaResult.ambig_y_m.toFixed(0)}) · {tmaResult.ambig_residual_deg.toFixed(1)}°
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Interactive TMA SVG Map */}
              <div className="lg:col-span-5">
                {(() => {
                  const xs = [
                    ...tmaObs.map((o) => o.x_m),
                    ...(tmaResult ? [tmaResult.target_x_m, tmaResult.ambig_x_m] : []),
                  ];
                  const ys = [
                    ...tmaObs.map((o) => o.y_m),
                    ...(tmaResult ? [tmaResult.target_y_m, tmaResult.ambig_y_m] : []),
                  ];
                  const minX = Math.min(...xs, -50) - 60;
                  const maxX = Math.max(...xs, 50) + 60;
                  const minY = Math.min(...ys, -50) - 60;
                  const maxY = Math.max(...ys, 50) + 60;
                  const spanX = Math.max(1, maxX - minX);
                  const spanY = Math.max(1, maxY - minY);
                  const sx = (x: number) => 20 + ((x - minX) / spanX) * 280;
                  const sy = (y: number) => 160 - ((y - minY) / spanY) * 140;
                  const rayLen = Math.max(spanX, spanY) * 0.6;
                  const primarySign = tmaResult?.primary_side === 'port' ? -1 : 1;
                  const hasEllipse =
                    tmaResult &&
                    typeof tmaResult.ellipse_semi_major_m === 'number' &&
                    typeof tmaResult.ellipse_semi_minor_m === 'number' &&
                    Number.isFinite(tmaResult.ellipse_semi_major_m) &&
                    tmaResult.ellipse_semi_major_m < 2000;
                  const elRx = hasEllipse
                    ? Math.max(5, Math.min(60, ((tmaResult!.ellipse_semi_major_m ?? 0) / spanX) * 280))
                    : 0;
                  const elRy = hasEllipse
                    ? Math.max(4, Math.min(45, ((tmaResult!.ellipse_semi_minor_m ?? 0) / spanY) * 140))
                    : 0;
                  return (
                    <svg
                      data-testid="localize-tma-svg"
                      viewBox="0 0 320 180"
                      className="w-full h-44 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]"
                    >
                      {/* Boat Track */}
                      {tmaObs.length > 1 && (
                        <polyline
                          fill="none"
                          stroke="var(--accent)"
                          strokeWidth="2"
                          points={tmaObs.map((o) => `${sx(o.x_m).toFixed(1)},${sy(o.y_m).toFixed(1)}`).join(' ')}
                        />
                      )}
                      {/* Crossing Bearing Rays (aligned with tmaResult.primary_side + subtle L/R mirror rays) */}
                      {tmaObs.map((o, i) => {
                        const radPrimary = ((90 - (o.heading_deg + primarySign * o.bearing_deg)) * Math.PI) / 180;
                        const x2 = o.x_m + Math.cos(radPrimary) * rayLen;
                        const y2 = o.y_m + Math.sin(radPrimary) * rayLen;
                        const radMirror = ((90 - (o.heading_deg - primarySign * o.bearing_deg)) * Math.PI) / 180;
                        const mx2 = o.x_m + Math.cos(radMirror) * (rayLen * 0.65);
                        const my2 = o.y_m + Math.sin(radMirror) * (rayLen * 0.65);
                        return (
                          <g key={i}>
                            <line
                              x1={sx(o.x_m)}
                              y1={sy(o.y_m)}
                              x2={sx(mx2)}
                              y2={sy(my2)}
                              stroke="var(--warn)"
                              strokeOpacity={0.18}
                              strokeDasharray="2 3"
                            />
                            <line
                              x1={sx(o.x_m)}
                              y1={sy(o.y_m)}
                              x2={sx(x2)}
                              y2={sy(y2)}
                              stroke="var(--accent)"
                              strokeOpacity={0.45}
                              strokeDasharray="3 2"
                            />
                            <circle cx={sx(o.x_m)} cy={sy(o.y_m)} r={3} fill="var(--accent)" />
                          </g>
                        );
                      })}
                      {/* Kalman Smoothed Track */}
                      {tmaResult && tmaResult.smoothed_track.length > 1 && (
                        <polyline
                          fill="none"
                          stroke="var(--ok)"
                          strokeWidth="1.6"
                          strokeDasharray="4 2"
                          points={tmaResult.smoothed_track
                            .map((p) => `${sx(p[1]).toFixed(1)},${sy(p[2]).toFixed(1)}`)
                            .join(' ')}
                        />
                      )}
                      {/* Solved Target, 95% Fisher Ellipse & L/R Ambiguity */}
                      {tmaResult && (
                        <>
                          {hasEllipse && (
                            <ellipse
                              data-testid="localize-tma-ellipse"
                              cx={sx(tmaResult.target_x_m)}
                              cy={sy(tmaResult.target_y_m)}
                              rx={elRx}
                              ry={elRy}
                              transform={`rotate(${-(tmaResult.ellipse_angle_deg ?? 0)} ${sx(tmaResult.target_x_m)} ${sy(tmaResult.target_y_m)})`}
                              fill="var(--ok)"
                              fillOpacity={0.14}
                              stroke="var(--ok)"
                              strokeWidth={1.1}
                              strokeDasharray="3 2"
                            />
                          )}
                          <circle cx={sx(tmaResult.ambig_x_m)} cy={sy(tmaResult.ambig_y_m)} r={4.5} fill="none" stroke="var(--warn)" strokeWidth={1.6} />
                          <text x={Math.min(262, sx(tmaResult.ambig_x_m) + 6)} y={sy(tmaResult.ambig_y_m) + 3} fill="var(--warn)" fontSize="8.5">
                            L/R Mirror
                          </text>
                          <circle cx={sx(tmaResult.target_x_m)} cy={sy(tmaResult.target_y_m)} r={5.5} fill="var(--ok)" stroke="var(--bg-surface)" strokeWidth={1.5} />
                          <text x={Math.min(266, sx(tmaResult.target_x_m) + 9)} y={sy(tmaResult.target_y_m) + 3} fill="var(--ok)" fontSize="9" fontWeight="bold">
                            Target
                          </text>
                        </>
                      )}
                    </svg>
                  );
                })()}
              </div>
            </div>
          </div>

          {/* 3. Single-Hydrophone Multipath Ranging (Thode 2004) */}
          <div className="p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Waves className="w-4 h-4 text-[var(--accent)]" />
                <div>
                  <h2 className="text-[13px] font-semibold text-[var(--text-primary)] m-0">
                    Single-Hydrophone Multipath Ranging (Thode 2004)
                  </h2>
                  <p className="text-[11px] text-[var(--text-muted)] m-0">
                    Direct vs. surface-reflected echo lag autocorrelation on the active recording viewport.
                  </p>
                </div>
              </div>
              <button
                type="button"
                disabled={!summary || mpBusy}
                onClick={() => void handleEstimateMultipath()}
                className="px-2.5 py-1 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11px] font-semibold flex items-center gap-1 disabled:opacity-40"
              >
                {mpBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3 h-3" />}
                Estimate Multipath Range
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <label className="text-[11px] text-[var(--text-secondary)]">
                Hydrophone Depth z_h (m)
                <input
                  type="number"
                  min={1}
                  value={mpHydroDepthM}
                  onChange={(e) => setMpHydroDepthM(Math.max(1, Number(e.target.value)))}
                  className="mt-1 w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 font-mono-num text-[11.5px] text-[var(--text-primary)]"
                />
              </label>
              <label className="text-[11px] text-[var(--text-secondary)]">
                Water Depth H (m)
                <input
                  type="number"
                  min={5}
                  value={mpWaterDepthM}
                  onChange={(e) => setMpWaterDepthM(Math.max(5, Number(e.target.value)))}
                  className="mt-1 w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 font-mono-num text-[11.5px] text-[var(--text-primary)]"
                />
              </label>
              <label className="text-[11px] text-[var(--text-secondary)]">
                Sound Speed c (m/s)
                <input
                  type="number"
                  min={1300}
                  max={1700}
                  value={mpSoundSpeed}
                  onChange={(e) => setMpSoundSpeed(Math.max(1300, Number(e.target.value)))}
                  className="mt-1 w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 font-mono-num text-[11.5px] text-[var(--text-primary)]"
                />
              </label>
            </div>

            {!summary && (
              <div className="text-[11px] text-[var(--text-muted)]">
                Load an audio recording to run single-hydrophone multipath echo ranging.
              </div>
            )}

            {mpResult && (
              <div className="space-y-2">
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                  <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                    <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Direct–Surface Lag (Δt_sr)</div>
                    <div className="text-[15px] font-mono-num font-semibold text-[var(--accent)]">
                      {mpResult.direct_surface_lag_ms.toFixed(2)} ms
                    </div>
                  </div>
                  <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                    <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Slant Range</div>
                    <div className="text-[15px] font-mono-num font-semibold text-[var(--ok)]">
                      {mpResult.slant_range_m.toFixed(1)} m
                    </div>
                  </div>
                  <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                    <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Est. Source Depth</div>
                    <div className="text-[15px] font-mono-num font-semibold text-[var(--text-primary)]">
                      {mpResult.estimated_depth_m.toFixed(1)} m
                    </div>
                  </div>
                  <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                    <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Confidence / Prominence</div>
                    <div className="text-[15px] font-mono-num font-semibold text-[var(--text-primary)]">
                      {Math.round(mpResult.confidence * 100)}% ({mpResult.peak_prominence.toFixed(2)})
                    </div>
                  </div>
                </div>
                {mpResult.note && (
                  <p className="text-[11px] text-[var(--text-muted)] m-0">{mpResult.note}</p>
                )}
              </div>
            )}
          </div>
        </div>
      ) : (
        <>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        {[
          [
            'Detected Clicks',
            totalClicksFound > clicks.length
              ? `${totalClicksFound.toLocaleString()}`
              : String(clicks.length),
            totalClicksFound > clicks.length
              ? `Displaying ${clicks.length.toLocaleString()} stratified (0–100%)`
              : 'SPICE Teager-Kaiser',
          ],
          ['Accepted', String(clicks.filter((c) => c.status === 'accepted').length), 'DetEdit QA'],
          ['Vetoed Shrimp', vetoedShrimp.toLocaleString(), shrimpVetoEnabled ? 'Alpheidae masked' : 'Veto off'],
          ['Mean Peak Freq', `${meanPeakKhz.toFixed(1)} kHz`, `0–${nyqKhz.toFixed(0)} kHz`],
          ['Median ICI', `${iciStats.median.toFixed(1)} ms`, 'Inter-click interval'],
        ].map(([k, v, sub]) => (
          <div key={k} className="p-3 rounded-md bg-[var(--bg-surface)] border border-[var(--border)]">
            <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">{k}</div>
            <div className="text-[17px] font-mono-num font-semibold text-[var(--text-primary)] mt-0.5">
              {v}
            </div>
            <div className="text-[10px] text-[var(--text-muted)] mt-0.5">{sub}</div>
          </div>
        ))}
      </div>

      {/* Bulk DetEdit Toolbar */}
      <div className="p-2.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            onClick={() => setBulkIds(new Set(clicks.map((c) => c.id)))}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)]"
          >
            Select All ({clicks.length})
          </button>
          <button
            type="button"
            onClick={() => setBulkIds(new Set())}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]"
          >
            Clear Selection
          </button>
          <button
            type="button"
            disabled={bulkIds.size === 0}
            onClick={() => applyBulkStatus('accepted')}
            className="px-2 py-1 rounded-sm border border-[var(--ok)]/40 bg-[var(--ok-soft)] text-[var(--ok)] disabled:opacity-40 flex items-center gap-1"
          >
            <Check className="w-3 h-3" /> Confirm ({bulkIds.size})
          </button>
          <button
            type="button"
            disabled={bulkIds.size === 0}
            onClick={() => applyBulkStatus('rejected')}
            className="px-2 py-1 rounded-sm border border-[var(--err)]/40 bg-[var(--err-soft)] text-[var(--err)] disabled:opacity-40 flex items-center gap-1"
          >
            <X className="w-3 h-3" /> Reject
          </button>
          <button
            type="button"
            disabled={bulkIds.size === 0}
            onClick={applyBulkDelete}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--err)] hover:text-[var(--err)] disabled:opacity-40 flex items-center gap-1"
          >
            <Trash2 className="w-3 h-3" /> Delete
          </button>
          <div className="flex items-center gap-1">
            <input
              value={relabelText}
              onChange={(e) => setRelabelText(e.target.value)}
              placeholder="Relabel selected..."
              className="w-32 px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px]"
            />
            <button
              type="button"
              disabled={bulkIds.size === 0 || !relabelText.trim()}
              onClick={applyBulkRelabel}
              className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 flex items-center gap-1"
            >
              <Tag className="w-3 h-3" /> Apply
            </button>
          </div>
          <button
            type="button"
            disabled={undoClicks.length === 0}
            onClick={handleUndoBulk}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] disabled:opacity-40 flex items-center gap-1"
          >
            <Undo2 className="w-3 h-3" /> Undo
          </button>
        </div>

        <button
          type="button"
          disabled={clicks.length === 0}
          onClick={() => {
            const retained = clicks.filter((c) => c.status !== 'rejected');
            onPushSelections(
              retained.map((c) => ({
                id: `cqa-${Date.now()}-${c.index}`,
                beginTimeSec: Number(Math.max(0, c.peakTimeSec - 0.005).toFixed(3)),
                endTimeSec: Number((c.peakTimeSec + 0.005).toFixed(3)),
                lowFreqHz: Math.round(Math.max(100, c.peakFreqKhz * 1000 - 2000)),
                highFreqHz: Math.round(Math.min((summary?.sampleRateHz ?? 48000) / 2, c.peakFreqKhz * 1000 + 2000)),
                peakFreqHz: Math.round(c.peakFreqKhz * 1000),
                deltaTimeMs: 10,
                deltaFreqHz: 4000,
                snrDb: c.snrDb,
                label: 'DetEdit',
                species: c.speciesClass,
                status: c.status,
                confidence: 0.9,
                source: 'detector',
                channel,
              })),
            );
            onLog?.(`Pushed ${retained.length} DetEdit clicks to Selection Table`);
          }}
          className="px-2.5 py-1 rounded-sm bg-[var(--accent-soft)] border border-[var(--accent)]/40 text-[var(--accent)] font-medium disabled:opacity-40"
        >
          Push Retained to Selection Table
        </button>
      </div>

      {/* DetEdit 4-Panel Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* 1. Interactive Concatenated Click Spectra (Full-Width HiDPI Canvas) */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              1 · Concatenated Click Spectra (Click column to inspect)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              {panel1Clicks.length} cols · 0–{nyqKhz.toFixed(0)} kHz
            </span>
          </div>
          {clicks.length === 0 ? (
            <div className="h-44 flex items-center justify-center text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
              No clicks detected in current window.
            </div>
          ) : (
            <div className="w-full h-44 rounded-xs overflow-hidden border border-[var(--border)] bg-[var(--canvas-bg)]">
              <canvas
                ref={panel1CanvasRef}
                data-testid="clickqa-panel1-canvas"
                className="w-full h-full block cursor-pointer"
                onClick={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  const padL = 38;
                  const padR = 28;
                  const pw = Math.max(1, rect.width - padL - padR);
                  const frac = Math.max(0, Math.min(0.9999, (e.clientX - rect.left - padL) / pw));
                  const idx = Math.floor(frac * panel1DisplayedRef.current.length);
                  const chosen = panel1DisplayedRef.current[idx];
                  if (chosen) setSelectedClickId(chosen.id);
                }}
              />
            </div>
          )}
        </div>

        {/* 2. Individual Click & Mean Spectral Profile (MSP) */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              2 · Mean (MSP) &amp; Selected Click Spectrum
            </span>
            {activeClick && (
              <button
                type="button"
                onClick={() =>
                  onPlayRange(
                    Math.max(0, activeClick.peakTimeSec - 0.15),
                    Math.min(summary?.durationSec ?? activeClick.peakTimeSec + 0.15, activeClick.peakTimeSec + 0.15),
                  )
                }
                className="px-2 py-0.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[10px] flex items-center gap-1"
              >
                <Play className="w-2.5 h-2.5 text-[var(--accent)]" />
                Play Click #{activeClick.index + 1} ({activeClick.peakTimeSec.toFixed(3)}s)
              </button>
            )}
          </div>
          {clicks.length === 0 ? (
            <div className="h-44 flex items-center justify-center text-center px-4 text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
              No clicks detected in this window — try Entire File scope, a different preset, or check file Nyquist ({nyqKhz.toFixed(1)} kHz).
            </div>
          ) : (
            <svg viewBox="0 0 560 156" className="w-full h-44 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
              {[0, 0.5, 1].map((frac) => {
                const db = specMax - frac * (specMax - specMin);
                const y = 14 + frac * 116;
                return (
                  <g key={frac}>
                    <line x1="42" y1={y} x2="546" y2={y} stroke="var(--border)" strokeDasharray="2 2" />
                    <text x="36" y={y + 3} textAnchor="end" fill="var(--text-muted)" fontSize="9">
                      {db.toFixed(0)}
                    </text>
                  </g>
                );
              })}
              {meanSpectrumDb.length > 1 && (
                <polyline
                  fill="none"
                  stroke="var(--accent)"
                  strokeWidth="2.2"
                  points={meanSpectrumDb
                    .map((db, i) => {
                      const x = 42 + (i / (meanSpectrumDb.length - 1)) * 504;
                      const y = 130 - ((db - specMin) / Math.max(1, specMax - specMin)) * 116;
                      return `${x.toFixed(1)},${Math.max(10, Math.min(134, y)).toFixed(1)}`;
                    })
                    .join(' ')}
                />
              )}
              {activeClick && activeClick.spectrumDb.length > 1 && (
                <polyline
                  fill="none"
                  stroke="var(--warn)"
                  strokeWidth="1.6"
                  strokeDasharray="4 2"
                  points={activeClick.spectrumDb
                    .map((db, i) => {
                      const x = 42 + (i / (activeClick.spectrumDb.length - 1)) * 504;
                      const y = 130 - ((db - specMin) / Math.max(1, specMax - specMin)) * 116;
                      return `${x.toFixed(1)},${Math.max(10, Math.min(134, y)).toFixed(1)}`;
                    })
                    .join(' ')}
                />
              )}
              <text x="42" y="149" textAnchor="start" fill="var(--text-muted)" fontSize="9">0 kHz</text>
              <text x="294" y="149" textAnchor="middle" fill="var(--text-muted)" fontSize="9">
                Frequency (0 – {nyqKhz.toFixed(1)} kHz) · Blue=Mean · Amber=Selected
              </text>
              <text x="546" y="149" textAnchor="end" fill="var(--text-muted)" fontSize="9">{nyqKhz.toFixed(0)} kHz</text>
            </svg>
          )}
        </div>

        {/* 3. Individual Click Waveform (MSN) */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              3 · Aligned Click Waveform (MSN)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              {activeClick ? `${activeClick.speciesClass} · ${activeClick.peakFreqKhz} kHz · t=${activeClick.peakTimeSec.toFixed(2)}s` : '—'}
            </span>
          </div>
          {!activeClick ? (
            <div className="h-44 flex items-center justify-center text-center px-4 text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
              Select a detected click to inspect its aligned time-series waveform (MSN).
            </div>
          ) : (
            <svg viewBox="0 0 560 156" className="w-full h-44 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
              <line x1="36" y1="74" x2="548" y2="74" stroke="var(--border)" />
              <text x="30" y="20" textAnchor="end" fill="var(--text-muted)" fontSize="9">+1</text>
              <text x="30" y="77" textAnchor="end" fill="var(--text-muted)" fontSize="9">0</text>
              <text x="30" y="134" textAnchor="end" fill="var(--text-muted)" fontSize="9">-1</text>
              {activeClick.waveform.length > 1 && (
                <polyline
                  fill="none"
                  stroke="var(--accent)"
                  strokeWidth="2"
                  points={activeClick.waveform
                    .map((v, i) => {
                      const x = 36 + (i / (activeClick.waveform.length - 1)) * 512;
                      const y = 74 - v * 58;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ')}
                />
              )}
              <text x="292" y="149" textAnchor="middle" fill="var(--text-muted)" fontSize="9">
                Normalized Click Waveform Snippet (MSN · ±0.5 ms window)
              </text>
            </svg>
          )}
        </div>

        {/* 4. ICI Histogram */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              4 · Inter-Click Interval (ICI) Histogram
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              Median {iciStats.median.toFixed(1)} ms
            </span>
          </div>
          {clicks.length < 2 ? (
            <div className="h-44 flex items-center justify-center text-center px-4 text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
              At least 2 detected clicks are needed to compute the Inter-Click Interval distribution.
            </div>
          ) : (
            <svg viewBox="0 0 560 156" className="w-full h-44 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
              {[0, 0.5, 1].map((frac) => {
                const cntVal = Math.round(maxIciCnt * (1 - frac));
                const y = 14 + frac * 112;
                return (
                  <g key={frac}>
                    <line x1="38" y1={y} x2="546" y2={y} stroke="var(--border)" strokeDasharray="2 2" />
                    <text x="32" y={y + 3} textAnchor="end" fill="var(--text-muted)" fontSize="9">
                      {cntVal}
                    </text>
                  </g>
                );
              })}
              {iciStats.counts.map((cnt, i) => {
                const slotW = 504 / iciStats.bins.length;
                const barW = Math.max(18, slotW - 10);
                const x = 42 + i * slotW + (slotW - barW) * 0.5;
                const h = (cnt / maxIciCnt) * 112;
                return (
                  <g key={i}>
                    <rect x={x} y={126 - h} width={barW} height={h} rx={2} fill="var(--accent)" fillOpacity={0.85} />
                    <text x={x + barW / 2} y={142} textAnchor="middle" fill="var(--text-muted)" fontSize="9">
                      ≤{iciStats.bins[i]}ms
                    </text>
                  </g>
                );
              })}
            </svg>
          )}
        </div>
      </div>

      {/* Bottom Row: Real Sperm Whale IPI Gauge + Real Bearing-Time & 2D Localizer */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-5 p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
          <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)]">
            <Ruler className="w-4 h-4 text-[var(--accent)]" />
            Sperm Whale Cepstral IPI &amp; Body Length
          </div>
          {spermIpi ? (
            <>
              <div className="grid grid-cols-2 gap-3">
                <div className="p-3 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <div className="text-[10px] text-[var(--text-muted)]">Cepstral IPI</div>
                  <div className="text-xl font-mono-num font-semibold text-[var(--accent)]">
                    {spermIpi.ipiMs.toFixed(2)} ms
                  </div>
                </div>
                <div className="p-3 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <div className="text-[10px] text-[var(--text-muted)]">Est. Body Length</div>
                  <div className="text-xl font-mono-num font-semibold text-[var(--ok)]">
                    {spermIpi.bodyLengthM.toFixed(2)} m
                  </div>
                </div>
              </div>
              <p className="text-[11px] text-[var(--text-muted)] m-0">
                Growcott et al. (2011): L = 1.258 · IPI + 5.736 ({spermIpi.clickCount} multi-pulse clicks).
              </p>
            </>
          ) : (
            <div className="p-4 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] text-[var(--text-muted)]">
              No multi-pulse sperm whale click trains detected in this recording window.
            </div>
          )}
        </div>

        <div className="lg:col-span-7 p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)]">
              <Compass className="w-4 h-4 text-[var(--accent)]" />
              Bearing-Time Display (GCC-PHAT)
            </span>
            <span className="text-[10px] font-mono-num text-[var(--text-muted)]">
              {loc2d ? `2D Pos (${loc2d.xM.toFixed(1)}m, ${loc2d.yM.toFixed(1)}m)` : `${summary?.channels ?? 1}ch · ${bearings.length} fixes`}
            </span>
          </div>
          {bearings.length === 0 ? (
            <div className="h-36 flex items-center justify-center text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
              {(summary?.channels ?? 1) < 2
                ? 'Load a stereo or multi-channel recording (e.g. Demo #2) to compute GCC-PHAT bearings.'
                : 'No high-correlation stereo bearing fixes in this window.'}
            </div>
          ) : (
            <svg viewBox="0 0 460 150" className="w-full h-36 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)]">
              {[30, 60, 90, 120, 150].map((deg) => {
                const y = 135 - (deg / 180) * 120;
                return (
                  <g key={deg}>
                    <line x1="30" y1={y} x2="448" y2={y} stroke="var(--border)" strokeDasharray="3 3" />
                    <text x="6" y={y + 3} fill="var(--text-muted)" fontSize="8">
                      {deg}°
                    </text>
                  </g>
                );
              })}
              {bearings.map((b, i) => {
                const x = 34 + (b.timeSec / Math.max(0.1, summary?.durationSec ?? 1)) * 408;
                const y = 135 - (b.bearingDeg / 180) * 120;
                return (
                  <circle
                    key={i}
                    cx={Math.max(34, Math.min(444, x))}
                    cy={Math.max(12, Math.min(138, y))}
                    r={3 + Math.min(2, b.confidence * 2)}
                    fill="var(--accent)"
                    fillOpacity={0.85}
                  />
                );
              })}
            </svg>
          )}
        </div>
      </div>
        </>
      )}
    </div>
  );
};
