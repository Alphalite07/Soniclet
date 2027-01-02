import React, { useCallback, useEffect, useState } from 'react';
import { CalendarClock, Download, Loader2, Radio, Waves } from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import type {
  AudioSummary,
  CalibrationState,
  PresenceBoutsResult,
  ProgressEventPayload,
  SelectionRow,
  SonarRangeRequest,
  SonarRangeResult,
  SoundscapeResult,
} from '../types/soniclet';

interface SoundscapeViewProps {
  calibration: CalibrationState;
  summary?: AudioSummary | null;
  channel?: number;
  selections?: SelectionRow[];
  welchMode?: 'mean' | 'median';
  onChangeWelchMode?: (mode: 'mean' | 'median') => void;
  onJumpToTime?: (sec: number, spanSec?: number) => void;
}

export const SoundscapeView: React.FC<SoundscapeViewProps> = ({
  calibration,
  summary = null,
  channel = 0,
  selections = [],
  welchMode = 'mean',
  onChangeWelchMode,
  onJumpToTime,
}) => {
  const [sc, setSc] = useState<SoundscapeResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [scProgress, setScProgress] = useState<ProgressEventPayload | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [retryTick, setRetryTick] = useState(0);

  // Wave 3: Passive Sonar Range Calculator (Francois-Garrison 1982)
  const [sonarReq, setSonarReq] = useState<SonarRangeRequest>({
    freq_khz: 5.0,
    source_level_db: 175,
    noise_level_db: 72,
    directivity_index_db: 0,
    detection_threshold_db: 10,
    spreading_k: 20,
    temp_c: 15,
    salinity_psu: 35,
    ph: 8.1,
    depth_m: 100,
  });
  const [sonarRes, setSonarRes] = useState<SonarRangeResult | null>(null);
  const [sonarBusy, setSonarBusy] = useState(false);

  // Wave 3: Acoustic Presence & Call-Bout Matrix
  const [binMin, setBinMin] = useState(0.25);
  const [maxBoutGapMin, setMaxBoutGapMin] = useState(0.5);
  const [presenceRes, setPresenceRes] = useState<PresenceBoutsResult | null>(null);
  const [presenceBusy, setPresenceBusy] = useState(false);

  const runSonarRange = useCallback(async (req: SonarRangeRequest) => {
    setSonarBusy(true);
    try {
      const res = await sonicBackend.computeSonarRange(req);
      setSonarRes(res);
    } catch {
      // Reported via sonicBackend.onError
    } finally {
      setSonarBusy(false);
    }
  }, []);

  useEffect(() => {
    void runSonarRange(sonarReq);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!summary) {
      setPresenceRes(null);
      return;
    }
    let cancelled = false;
    setPresenceBusy(true);
    const times = selections.map((s) => s.beginTimeSec);
    const binSec = Math.max(1, binMin * 60);
    const gapSec = Math.max(1, maxBoutGapMin * 60);
    void sonicBackend
      .computePresenceBouts(times, Math.max(1, summary.durationSec), binSec, gapSec)
      .then((res) => {
        if (!cancelled) setPresenceRes(res);
      })
      .catch(() => {
        if (!cancelled) setPresenceRes(null);
      })
      .finally(() => {
        if (!cancelled) setPresenceBusy(false);
      });
    return () => {
      cancelled = true;
    };
  }, [summary?.id, summary, selections, binMin, maxBoutGapMin]);

  useEffect(() => {
    if (!summary) {
      setSc(null);
      setErrorMsg(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setErrorMsg(null);
    setScProgress({
      op: 'soundscape',
      detector: 'Soundscape & HMD',
      pct: 0,
      processed_sec: 0,
      total_sec: summary.durationSec,
      detections_so_far: 0,
      eta_sec: null,
      stage: 'Streaming soundscape chunks…',
      done: false,
    });
    void sonicBackend
      .computeSoundscapeAsync(channel, welchMode, selections, (ev) => {
        if (!cancelled) setScProgress(ev);
      })
      .then((res) => {
        if (!cancelled) {
          if (res) setSc(res);
          setLoading(false);
          setScProgress(null);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
          setLoading(false);
          setScProgress(null);
        }
      });
    return () => {
      cancelled = true;
    };
    // Decouple heavy LTSA/Welch/Ecoacoustic recomputation from every selection edit
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [calibration, summary?.id, channel, welchMode, retryTick]);

  // Update 24h diel counts locally whenever selections change without re-running Rust LTSA
  const liveDielCounts = React.useMemo(() => {
    const counts = Array.from({ length: 24 }, () => 0);
    if (selections.length > 0) {
      const baseHour = summary?.startUtc ? new Date(summary.startUtc).getUTCHours() : 0;
      for (const s of selections) {
        const h = Math.floor((baseHour + s.beginTimeSec / 3600) % 24);
        counts[((h % 24) + 24) % 24]++;
      }
      return counts;
    }
    return sc?.dielCounts ?? counts;
  }, [selections, summary?.startUtc, sc?.dielCounts]);

  if (!summary) {
    return (
      <div className="w-full h-full flex flex-col items-center justify-center p-6 bg-[var(--bg-app)] text-center gap-2">
        <Waves className="w-9 h-9 text-[var(--accent)] opacity-80" />
        <h2 className="text-[14px] font-semibold text-[var(--text-primary)] m-0">
          Load an Audio Recording for Soundscape &amp; Diel Ecology
        </h2>
        <p className="text-[12px] text-[var(--text-muted)] max-w-md m-0">
          Open a recording or demo clip to compute real ISO 18405 L5–L95 exceedance percentiles,
          Martin et al. (2021) Hybrid Millidecade Spectra, ACI/ADI/BI/NDSI, and Reef Snap-Rate Ecology.
        </p>
      </div>
    );
  }

  if (errorMsg && !sc) {
    return (
      <div className="w-full h-full flex flex-col items-center justify-center p-6 bg-[var(--bg-app)] text-center gap-3">
        <div className="text-[13px] font-semibold text-[var(--err)]">
          Soundscape computation failed
        </div>
        <div className="text-[11.5px] font-mono-num text-[var(--text-secondary)] max-w-md bg-[var(--bg-surface)] border border-[var(--border)] rounded-sm px-3 py-2">
          {errorMsg}
        </div>
        <button
          type="button"
          onClick={() => setRetryTick((t) => t + 1)}
          className="px-3 py-1.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11.5px] font-semibold"
        >
          Retry Soundscape Analysis
        </button>
      </div>
    );
  }

  if (!sc) {
    const pct = scProgress?.pct ?? 0;
    return (
      <div className="w-full h-full flex items-center justify-center p-6 bg-[var(--bg-app)]">
        <div
          data-testid="soundscape-progress-card"
          className="w-full max-w-md p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-[12.5px] font-semibold text-[var(--text-primary)]">
              <Loader2 className="w-4 h-4 animate-spin text-[var(--accent)]" />
              Computing Soundscape &amp; HMD…
            </div>
            <span className="font-mono-num text-[12px] font-semibold text-[var(--accent)]">
              {pct.toFixed(0)}%
            </span>
          </div>
          <div
            role="progressbar"
            aria-valuenow={Math.round(pct)}
            aria-valuemin={0}
            aria-valuemax={100}
            className="w-full h-2 rounded-full bg-[var(--bg-app)] overflow-hidden"
          >
            <div
              className="h-full bg-[var(--accent)] transition-[width] duration-150"
              style={{ width: `${Math.max(2, Math.min(100, pct))}%` }}
            />
          </div>
          <div className="flex items-center justify-between text-[11px] font-mono-num text-[var(--text-muted)]">
            <span className="truncate">{scProgress?.stage ?? 'Initializing…'}</span>
            <div className="flex items-center gap-2 shrink-0">
              {scProgress?.eta_sec !== null && scProgress?.eta_sec !== undefined && scProgress.eta_sec > 0.5 && (
                <span>ETA {scProgress.eta_sec.toFixed(1)}s</span>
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
        </div>
      </div>
    );
  }

  const allY = [...sc.l95, ...sc.l05, ...sc.hmsMedianDb].filter(Number.isFinite);
  const minDb = allY.length > 0 ? Math.min(...allY) - 4 : -100;
  const maxDb = allY.length > 0 ? Math.max(...allY) + 4 : 0;
  const mapY = (db: number) => 176 - ((db - minDb) / Math.max(1, maxDb - minDb)) * 156;
  const mapX = (i: number, len: number) => 42 + (i / Math.max(1, len - 1)) * 404;

  const polylinePts = (arr: number[]) =>
    arr.map((v, i) => `${mapX(i, arr.length).toFixed(1)},${mapY(v).toFixed(1)}`).join(' ');

  const exportHmsCsv = () => {
    const header = 'Band_Hz,Median_PSD_dB\n';
    const rows = sc.hmsBandsHz.map((f, i) => `${f},${sc.hmsMedianDb[i]}`).join('\n');
    sonicBackend.downloadTextFile('soniclet_hybrid_millidecade.csv', header + rows, 'text/csv');
  };

  const exportReefCsv = () => {
    const eco = sc.reefEcology;
    if (!eco) return;
    const lines = [
      `# Soniclet Reef Snap-Rate & Diel Ecology (Lillis et al. 2017 / Everest et al. 1948)`,
      `# mean_snaps_per_min,${eco.meanSnapsPerMin.toFixed(2)}`,
      `# reef_spl_2_20khz_db,${eco.reefSpl2To20kHzDb.toFixed(2)}`,
      `# excess_kurtosis_2_20khz,${eco.excessKurtosis2To20kHz.toFixed(3)}`,
      `# day_night_shift_db,${eco.dayNightShiftDb.toFixed(2)}`,
      `# crepuscular_index,${eco.crepuscularIndex.toFixed(3)}`,
      'timestamp_sec,snaps_per_min',
      ...eco.timestampsSec.map(
        (t, i) => `${t.toFixed(3)},${(eco.snapsPerMinSeries[i] ?? 0).toFixed(2)}`,
      ),
    ];
    sonicBackend.downloadTextFile('soniclet_reef_snap_ecology.csv', lines.join('\n'), 'text/csv');
  };

  const maxDiel = Math.max(...liveDielCounts, 1);
  const eco = sc.reefEcology;

  return (
    <div className="w-full h-full overflow-y-auto p-4 bg-[var(--bg-app)] space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-[15px] font-semibold text-[var(--text-primary)] m-0">
            Soundscape Ecology, Hybrid Millidecades &amp; 24-Hour Diel Activity
          </h1>
          <p className="text-[12px] text-[var(--text-muted)] m-0 mt-0.5">
            ISO 18405 empirical exceedance percentiles (L05, L10, L50, L90, L95), Martin et al.
            (2021) HMS, and real ecoacoustic indices for <strong className="text-[var(--text-primary)]">{summary.name}</strong>.
            {loading && <span className="ml-2 text-[var(--accent)]">Updating…</span>}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {onChangeWelchMode && (
            <div className="flex items-center p-0.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] text-[11px]">
              <button
                type="button"
                onClick={() => onChangeWelchMode('mean')}
                className={`px-2 py-1 rounded-xs transition-colors ${
                  welchMode === 'mean'
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                ISO Mean
              </button>
              <button
                type="button"
                onClick={() => onChangeWelchMode('median')}
                className={`px-2 py-1 rounded-xs transition-colors ${
                  welchMode === 'median'
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                    : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                Robust Median (+1.59 dB)
              </button>
            </div>
          )}
          <button
            type="button"
            onClick={exportHmsCsv}
            className="px-3 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5 text-[var(--accent)]" />
            Export HMS CSV
          </button>
        </div>
      </div>

      {/* Inline progress bar during recompute */}
      {loading && scProgress && (
        <div className="px-3 py-2 rounded-md bg-[var(--bg-surface)] border border-[var(--accent)]/40 space-y-1">
          <div className="flex items-center justify-between text-[11px] font-mono-num">
            <span className="flex items-center gap-1.5 text-[var(--text-primary)]">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent)]" />
              {scProgress.stage}
            </span>
            <div className="flex items-center gap-2">
              <span className="text-[var(--accent)] font-semibold">{scProgress.pct.toFixed(0)}%</span>
              <button
                type="button"
                onClick={() => void sonicBackend.cancelActiveOperation()}
                className="px-2 py-0.5 rounded-xs bg-[var(--err)]/15 text-[var(--err)] border border-[var(--err)]/40"
              >
                Cancel
              </button>
            </div>
          </div>
          <div
            role="progressbar"
            aria-valuenow={Math.round(scProgress.pct)}
            aria-valuemin={0}
            aria-valuemax={100}
            className="w-full h-1.5 rounded-full bg-[var(--bg-app)] overflow-hidden"
          >
            <div
              className="h-full bg-[var(--accent)] transition-[width] duration-150"
              style={{ width: `${Math.max(2, Math.min(100, scProgress.pct))}%` }}
            />
          </div>
        </div>
      )}

      {/* Real Ecoacoustic & Fin Whale KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        {[
          ['20 Hz Fin Index', `${sc.finWhale20HzIndexDb >= 0 ? '+' : ''}${sc.finWhale20HzIndexDb.toFixed(1)} dB`, '15–30 Hz excess (Širović)'],
          ['ACI', sc.aci.toFixed(2), 'Acoustic Complexity'],
          ['ADI', sc.adi.toFixed(2), 'Acoustic Diversity'],
          ['BI', sc.bi.toFixed(2), 'Bioacoustic Index'],
          ['NDSI', sc.ndsi.toFixed(2), 'Biophony vs Anthrophony'],
        ].map(([k, v, sub]) => (
          <div key={k} className="p-3 rounded-md bg-[var(--bg-surface)] border border-[var(--border)]">
            <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">{k}</div>
            <div className="text-[17px] font-mono-num font-semibold text-[var(--accent)] mt-0.5">
              {v}
            </div>
            <div className="text-[10px] text-[var(--text-muted)] mt-0.5">{sub}</div>
          </div>
        ))}
      </div>

      {/* Reef Snap-Rate & Diel Ecology Card */}
      {eco && (
        <div className="p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Waves className="w-4 h-4 text-[var(--accent)]" />
              <div>
                <h2 className="text-[12.5px] font-semibold text-[var(--text-primary)] m-0">
                  Reef Snap-Rate &amp; Diel Ecology (Lillis et al. 2017 / Everest et al. 1948)
                </h2>
                <p className="text-[10.5px] text-[var(--text-muted)] m-0">
                  2–20 kHz Alpheidae cavitation metrics with 2–10 kHz LF anchor &amp; crepuscular
                  activity index.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={exportReefCsv}
              className="px-2.5 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] flex items-center gap-1.5"
            >
              <Download className="w-3 h-3 text-[var(--accent)]" />
              Export Reef CSV
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
            <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
              <div className="text-[10px] uppercase text-[var(--text-muted)]">Mean Snap Rate</div>
              <div className="text-[15px] font-mono-num font-semibold text-[var(--accent)] mt-0.5">
                {eco.meanSnapsPerMin.toFixed(1)} /min
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)]">Alpheidae snaps</div>
            </div>
            <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
              <div className="text-[10px] uppercase text-[var(--text-muted)]">2–20 kHz Reef SPL</div>
              <div className="text-[15px] font-mono-num font-semibold text-[var(--text-primary)] mt-0.5">
                {eco.reefSpl2To20kHzDb.toFixed(1)} dB
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)]">
                {calibration.enabled ? 're 1 μPa' : 'uncalibrated'}
              </div>
            </div>
            <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
              <div className="text-[10px] uppercase text-[var(--text-muted)]">Excess Kurtosis (κ)</div>
              <div
                className={`text-[15px] font-mono-num font-semibold mt-0.5 ${
                  eco.excessKurtosis2To20kHz > 5 ? 'text-[var(--warn)]' : 'text-[var(--text-primary)]'
                }`}
              >
                {eco.excessKurtosis2To20kHz.toFixed(2)}
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)]">Gaussian = 0, Reef &gt; 5</div>
            </div>
            <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
              <div className="text-[10px] uppercase text-[var(--text-muted)]">Day / Night Shift</div>
              <div className="text-[15px] font-mono-num font-semibold text-[var(--text-primary)] mt-0.5">
                {eco.dayNightShiftDb >= 0 ? '+' : ''}
                {eco.dayNightShiftDb.toFixed(1)} dB
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)]">
                {eco.dayDb !== null && eco.nightDb !== null
                  ? `D ${eco.dayDb.toFixed(0)} / N ${eco.nightDb.toFixed(0)} dB`
                  : 'Needs UTC multi-hour span'}
              </div>
            </div>
            <div className="p-2.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
              <div className="text-[10px] uppercase text-[var(--text-muted)]">Crepuscular Index</div>
              <div className="text-[15px] font-mono-num font-semibold text-[var(--text-primary)] mt-0.5">
                {eco.crepuscularIndex.toFixed(2)}
              </div>
              <div className="text-[9.5px] text-[var(--text-muted)]">Dawn/dusk chorus ratio</div>
            </div>
          </div>
        </div>
      )}

      {/* Main Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* L05-L95 Empirical Percentiles */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              Empirical Spectral Percentiles (L05, L10, L50, L90, L95)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              {calibration.enabled
                ? 'dB re 1 μPa²/Hz'
                : summary?.sampleRepr?.startsWith('raw_adc')
                  ? 'dB re cnt²/Hz'
                  : 'dBFS/Hz'}
            </span>
          </div>
          <svg
            viewBox="0 0 460 195"
            className="w-full h-48 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs"
          >
            {[0, 0.5, 1].map((frac) => {
              const db = maxDb - frac * (maxDb - minDb);
              const y = 20 + frac * 156;
              return (
                <g key={frac}>
                  <line x1="42" y1={y} x2="446" y2={y} stroke="var(--border)" strokeDasharray="2 2" />
                  <text x="36" y={y + 3} textAnchor="end" fill="var(--text-muted)" fontSize="8">
                    {db.toFixed(0)}
                  </text>
                </g>
              );
            })}
            <polyline fill="none" stroke="var(--chart-l95)" strokeWidth="1" strokeDasharray="3 3" points={polylinePts(sc.l95)} />
            <polyline fill="none" stroke="var(--chart-l90)" strokeWidth="1.2" points={polylinePts(sc.l90)} />
            <polyline fill="none" stroke="var(--accent)" strokeWidth="2.2" points={polylinePts(sc.l50)} />
            <polyline fill="none" stroke="var(--chart-l10)" strokeWidth="1.3" points={polylinePts(sc.l10)} />
            <polyline fill="none" stroke="var(--chart-l05)" strokeWidth="1.4" strokeDasharray="4 2" points={polylinePts(sc.l05)} />
            <text x="244" y="190" textAnchor="middle" fill="var(--text-muted)" fontSize="9">
              Frequency (0 – {(summary.sampleRateHz / 2000).toFixed(1)} kHz)
            </text>
          </svg>
          <div className="flex flex-wrap gap-3 text-[10px] font-mono-num text-[var(--text-muted)]">
            <span style={{ color: 'var(--chart-l05)' }}>--- L05 (Loudest 5%)</span>
            <span style={{ color: 'var(--chart-l10)' }}>— L10</span>
            <span style={{ color: 'var(--accent)' }}>— L50 (Median)</span>
            <span style={{ color: 'var(--chart-l90)' }}>— L90</span>
            <span style={{ color: 'var(--chart-l95)' }}>--- L95 (Noise Floor)</span>
          </div>
        </div>

        {/* Hybrid Millidecade Spectra */}
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              Hybrid Millidecade Spectra (HMS · Martin et al. 2021)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              {sc.hmsBandsHz.length} bands · {welchMode === 'median' ? 'Robust Median' : 'ISO Mean'}
            </span>
          </div>
          <svg
            viewBox="0 0 460 195"
            className="w-full h-48 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs"
          >
            {[0, 0.5, 1].map((frac) => {
              const db = maxDb - frac * (maxDb - minDb);
              const y = 20 + frac * 156;
              return (
                <g key={frac}>
                  <line x1="42" y1={y} x2="446" y2={y} stroke="var(--border)" strokeDasharray="2 2" />
                  <text x="36" y={y + 3} textAnchor="end" fill="var(--text-muted)" fontSize="8">
                    {db.toFixed(0)}
                  </text>
                </g>
              );
            })}
            {sc.hmsMedianDb.map((db, i) => {
              const barW = Math.max(5, 396 / Math.max(1, sc.hmsMedianDb.length) - 3);
              const x = 44 + (i / Math.max(1, sc.hmsMedianDb.length)) * 400;
              const y = mapY(db);
              return (
                <g key={i}>
                  <rect
                    x={x}
                    y={y}
                    width={barW}
                    height={Math.max(2, 176 - y)}
                    fill="var(--accent)"
                    fillOpacity={0.82}
                    rx={1.5}
                  />
                  {i % 3 === 0 && (
                    <text x={x + barW / 2} y={190} textAnchor="middle" fill="var(--text-muted)" fontSize="8">
                      {sc.hmsBandsHz[i] >= 1000
                        ? `${(sc.hmsBandsHz[i] / 1000).toFixed(1)}k`
                        : sc.hmsBandsHz[i]}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      {/* 24-Hour Diel Activity Chart */}
      <div className="p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
        <div className="flex items-center justify-between text-[11px]">
          <span className="font-semibold text-[var(--text-primary)]">
            24-Hour Diel Vocalization Activity (From Curated &amp; Detected Selections)
          </span>
          <span className="font-mono-num text-[var(--text-muted)]">
            {selections.length} selections · UTC 00:00 – 23:00
          </span>
        </div>
        <svg
          viewBox="0 0 720 150"
          className="w-full h-36 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs"
        >
          <rect x="20" y="8" width="145" height="118" fill="var(--accent-soft)" fillOpacity={0.35} />
          <rect x="550" y="8" width="150" height="118" fill="var(--accent-soft)" fillOpacity={0.35} />
          {liveDielCounts.map((cnt, h) => {
            const x = 24 + h * 28.5;
            const barH = (cnt / maxDiel) * 106;
            return (
              <g key={h}>
                <rect
                  x={x}
                  y={124 - barH}
                  width={20}
                  height={Math.max(0, barH)}
                  rx={2}
                  fill={h === 6 || h === 19 ? 'var(--ok)' : 'var(--accent)'}
                  fillOpacity={0.85}
                />
                <text x={x + 10} y={140} textAnchor="middle" fill="var(--text-muted)" fontSize="8">
                  {String(h).padStart(2, '0')}h
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Wave 3 Row: Passive Sonar Range Calculator + Acoustic Presence & Call-Bout Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Passive Sonar Detection-Range Calculator (Francois-Garrison 1982) */}
        <div className="p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Radio className="w-4 h-4 text-[var(--accent)]" />
              <div>
                <h2 className="text-[12.5px] font-semibold text-[var(--text-primary)] m-0">
                  Passive Sonar Detection-Range Calculator (Francois-Garrison 1982)
                </h2>
                <p className="text-[10.5px] text-[var(--text-muted)] m-0">
                  Seawater acoustic absorption α(f, T, S, pH, z) &amp; Transmission Loss curve.
                </p>
              </div>
            </div>
            <button
              type="button"
              disabled={sonarBusy}
              onClick={() => void runSonarRange(sonarReq)}
              className="px-2.5 py-1 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11px] font-semibold flex items-center gap-1 disabled:opacity-50"
            >
              {sonarBusy && <Loader2 className="w-3 h-3 animate-spin" />}
              Compute Range
            </button>
          </div>

          <div className="grid grid-cols-3 gap-2 text-[10.5px]">
            {(
              [
                ['freq_khz', 'Freq (kHz)', 0.1],
                ['source_level_db', 'SL (dB)', 1],
                ['noise_level_db', 'NL (dB)', 1],
                ['detection_threshold_db', 'DT (dB)', 0.5],
                ['temp_c', 'Temp (°C)', 0.5],
                ['salinity_psu', 'Salinity (PSU)', 0.5],
                ['ph', 'pH', 0.1],
                ['depth_m', 'Depth (m)', 10],
              ] as const
            ).map(([key, label, step]) => (
              <label key={key} className="text-[var(--text-muted)]">
                {label}
                <input
                  type="number"
                  step={step}
                  value={sonarReq[key]}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setSonarReq((prev) => ({ ...prev, [key]: Number.isFinite(v) ? v : prev[key] }));
                  }}
                  className="mt-0.5 w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
                />
              </label>
            ))}
            <label className="text-[var(--text-muted)]">
              Spreading
              <select
                value={sonarReq.spreading_k}
                onChange={(e) =>
                  setSonarReq((prev) => ({ ...prev, spreading_k: Number(e.target.value) }))
                }
                className="mt-0.5 w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
              >
                <option value={10}>10 log R (Cyl)</option>
                <option value={15}>15 log R (Prac)</option>
                <option value={20}>20 log R (Sph)</option>
              </select>
            </label>
          </div>

          {sonarRes && (
            <>
              <div className="grid grid-cols-3 gap-2">
                <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                  <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Absorption α</div>
                  <div className="text-[14px] font-mono-num font-semibold text-[var(--text-primary)]">
                    {(sonarRes.absorption_db_per_km ?? 0).toFixed(3)} dB/km
                  </div>
                </div>
                <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                  <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Figure of Merit</div>
                  <div className="text-[14px] font-mono-num font-semibold text-[var(--accent)]">
                    {(sonarRes.fom_db ?? 0).toFixed(1)} dB
                  </div>
                </div>
                <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                  <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Max Detect Range</div>
                  <div className="text-[14px] font-mono-num font-semibold text-[var(--ok)]">
                    {(sonarRes.max_range_km ?? 0) >= 1
                      ? `${(sonarRes.max_range_km ?? 0).toFixed(2)} km`
                      : `${(sonarRes.max_range_m ?? 0).toFixed(0)} m`}
                  </div>
                </div>
              </div>

              {sonarRes.range_curve_km.length > 1 && (
                <svg
                  viewBox="0 0 420 140"
                  className="w-full h-36 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs"
                >
                  {(() => {
                    const fomVal = sonarRes.fom_db ?? 0;
                    const maxR = Math.max(...sonarRes.range_curve_km, 0.1);
                    const maxTl = Math.max(...sonarRes.tl_curve_db, fomVal + 10, 40);
                    const minTl = Math.min(...sonarRes.tl_curve_db, 0);
                    const sx = (r: number) => 38 + (r / maxR) * 368;
                    const sy = (tl: number) =>
                      120 - ((tl - minTl) / Math.max(1, maxTl - minTl)) * 104;
                    const fomY = sy(fomVal);
                    return (
                      <>
                        <line x1="38" y1={fomY} x2="406" y2={fomY} stroke="var(--ok)" strokeDasharray="4 2" />
                        <text x="404" y={Math.max(12, fomY - 3)} textAnchor="end" fill="var(--ok)" fontSize="8.5">
                          FOM {fomVal.toFixed(0)} dB
                        </text>
                        <polyline
                          fill="none"
                          stroke="var(--accent)"
                          strokeWidth="2"
                          points={sonarRes.range_curve_km
                            .map((r, i) => `${sx(r).toFixed(1)},${sy(sonarRes.tl_curve_db[i] ?? 0).toFixed(1)}`)
                            .join(' ')}
                        />
                        <text x="34" y="20" textAnchor="end" fill="var(--text-muted)" fontSize="8">
                          {maxTl.toFixed(0)}
                        </text>
                        <text x="34" y="122" textAnchor="end" fill="var(--text-muted)" fontSize="8">
                          {minTl.toFixed(0)}
                        </text>
                        <text x="222" y="135" textAnchor="middle" fill="var(--text-muted)" fontSize="8.5">
                          Range (0 – {maxR.toFixed(1)} km) · Transmission Loss (dB)
                        </text>
                      </>
                    );
                  })()}
                </svg>
              )}
            </>
          )}
        </div>

        {/* Acoustic Presence & Call-Bout Matrix */}
        <div className="p-4 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <CalendarClock className="w-4 h-4 text-[var(--accent)]" />
              <div>
                <h2 className="text-[12.5px] font-semibold text-[var(--text-primary)] m-0">
                  Acoustic Presence &amp; Call-Bout Matrix
                </h2>
                <p className="text-[10.5px] text-[var(--text-muted)] m-0">
                  Binned presence &amp; vocalization bout grouping from {selections.length} loaded selections.
                </p>
              </div>
            </div>
            <button
              type="button"
              disabled={!presenceRes}
              onClick={() => {
                if (!presenceRes) return;
                const lines = [
                  'bin_idx,start_sec,end_sec,count,present',
                  ...presenceRes.bins.map(
                    (b) => `${b.bin_idx},${b.start_sec.toFixed(2)},${b.end_sec.toFixed(2)},${b.count},${b.present ? 1 : 0}`,
                  ),
                ];
                sonicBackend.downloadTextFile('soniclet_acoustic_presence.csv', lines.join('\n'), 'text/csv');
              }}
              className="px-2.5 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-primary)] flex items-center gap-1 disabled:opacity-40"
            >
              <Download className="w-3 h-3 text-[var(--accent)]" />
              Export Presence CSV
            </button>
          </div>

          <div className="grid grid-cols-2 gap-2 text-[10.5px]">
            <label className="text-[var(--text-muted)]">
              Bin Size (min)
              <input
                type="number"
                step={0.05}
                min={0.02}
                value={binMin}
                onChange={(e) => setBinMin(Math.max(0.02, Number(e.target.value) || 0.25))}
                className="mt-0.5 w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
              />
            </label>
            <label className="text-[var(--text-muted)]">
              Max Bout Gap (min)
              <input
                type="number"
                step={0.1}
                min={0.05}
                value={maxBoutGapMin}
                onChange={(e) => setMaxBoutGapMin(Math.max(0.05, Number(e.target.value) || 0.5))}
                className="mt-0.5 w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)]"
              />
            </label>
          </div>

          {presenceBusy ? (
            <div className="h-32 flex items-center justify-center text-[11px] text-[var(--text-muted)] gap-1.5">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent)]" />
              Computing presence bins &amp; bouts…
            </div>
          ) : presenceRes ? (
            <>
              <div className="grid grid-cols-3 gap-2">
                <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                  <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Presence</div>
                  <div className="text-[14px] font-mono-num font-semibold text-[var(--accent)]">
                    {(presenceRes.presence_pct ?? 0).toFixed(1)}% ({presenceRes.bins_present ?? 0}/{presenceRes.total_bins ?? 0})
                  </div>
                </div>
                <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                  <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Call Bouts</div>
                  <div className="text-[14px] font-mono-num font-semibold text-[var(--ok)]">
                    {presenceRes.bout_count ?? presenceRes.bouts.length}
                  </div>
                </div>
                <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)]">
                  <div className="text-[9.5px] uppercase text-[var(--text-muted)]">Mean Bout Dur</div>
                  <div className="text-[14px] font-mono-num font-semibold text-[var(--text-primary)]">
                    {(presenceRes.mean_bout_dur_sec ?? 0).toFixed(1)} s
                  </div>
                </div>
              </div>

              <div className="space-y-1">
                <div className="text-[10px] text-[var(--text-muted)] flex items-center justify-between">
                  <span>Presence Matrix (click any bin to jump in Workspace)</span>
                  <span className="font-mono-num">{presenceRes.bins.length} bins</span>
                </div>
                <div className="p-2 rounded-xs bg-[var(--canvas-bg)] border border-[var(--border)] flex flex-wrap gap-1 max-h-36 overflow-y-auto">
                  {presenceRes.bins.map((b) => {
                    const intensity = b.present ? Math.min(1, 0.35 + b.count * 0.15) : 0;
                    return (
                      <button
                        key={b.bin_idx}
                        type="button"
                        onClick={() => onJumpToTime?.(b.start_sec, Math.max(2, b.end_sec - b.start_sec))}
                        title={`Bin #${b.bin_idx + 1}: ${b.start_sec.toFixed(1)}–${b.end_sec.toFixed(1)} s · ${b.count} calls`}
                        className="w-5 h-5 rounded-xs border border-[var(--border)] text-[8.5px] font-mono-num flex items-center justify-center transition-transform hover:scale-110"
                        style={{
                          background: b.present ? 'var(--accent)' : 'var(--bg-elevated)',
                          opacity: b.present ? intensity : 0.55,
                          color: b.present ? 'var(--accent-text)' : 'var(--text-muted)',
                        }}
                      >
                        {b.count > 0 ? b.count : ''}
                      </button>
                    );
                  })}
                </div>
              </div>
            </>
          ) : (
            <div className="h-28 flex items-center justify-center text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
              Run a detector or add selections to populate the acoustic presence matrix.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
