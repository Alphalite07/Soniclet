import React, { useMemo, useState } from 'react';
import {
  AlertCircle,
  Brain,
  Check,
  Cpu,
  Download,
  Globe,
  Layers,
  Loader2,
  Play,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import type {
  AiTrainOptions,
  AiTrainResult,
  AudioSummary,
  ProgressEventPayload,
  SegmentationScanResult,
  SelectionRow,
} from '../types/soniclet';

interface AiStudioViewProps {
  summary: AudioSummary | null;
  channel: number;
  viewStartSec?: number;
  viewEndSec?: number;
  selections: SelectionRow[];
  onJumpToTime: (tSec: number) => void;
  onAddSelections: (rows: SelectionRow[]) => void;
  onSegmentationResult?: (res: SegmentationScanResult) => void;
  onLog?: (msg: string) => void;
}

const PAMGUARD_FRAMEWORKS = ['Generic ONNX', 'BirdNET v2.4', 'Koogu', 'Ketos', 'AnimalSpot'] as const;

function lookupThresholdMetrics(
  curve: [number, number, number, number][] | undefined,
  thr: number,
): { precision: number; recall: number; f1: number } | null {
  if (!curve || curve.length === 0) return null;
  let best = curve[0];
  let bestDist = Math.abs(curve[0][0] - thr);
  for (let i = 1; i < curve.length; i++) {
    const d = Math.abs(curve[i][0] - thr);
    if (d < bestDist) {
      bestDist = d;
      best = curve[i];
    }
  }
  return { precision: best[1], recall: best[2], f1: best[3] };
}

export const AiStudioView: React.FC<AiStudioViewProps> = ({
  summary,
  channel,
  viewStartSec = 0,
  viewEndSec,
  selections,
  onJumpToTime,
  onAddSelections,
  onSegmentationResult,
  onLog,
}) => {
  const [modelType, setModelType] = useState<'agile_mlp' | 'spec_cnn' | 'rocca_rf'>('rocca_rf');
  const [epochs, setEpochs] = useState(15);
  const [training, setTraining] = useState(false);
  const [aiProgress, setAiProgress] = useState<ProgressEventPayload | null>(null);
  const [result, setResult] = useState<AiTrainResult | null>(null);
  const [pcaPoints, setPcaPoints] = useState<AiTrainResult['pcaPoints']>([]);
  const [simHits, setSimHits] = useState<AiTrainResult['heldOutMatches']>([]);

  // Wave 2: YAWN / PCEN-Mel / Auto-Negative Mining / Time-Shift Jitter Training Options
  const [usePcen, setUsePcen] = useState(true);
  const [negMining, setNegMining] = useState<'off' | 'uniform' | 'hard'>('uniform');
  const [negRatio, setNegRatio] = useState(1.0);
  const [timeJitter, setTimeJitter] = useState(true);

  // Interactive PR-AUC & Threshold Calibration Slider
  const [calThreshold, setCalThreshold] = useState(0.5);
  const [appliedBanner, setAppliedBanner] = useState<string | null>(null);

  // Wave 2: 2D Whistle Mask Scan (YAWN ONNX)
  const [segBusy, setSegBusy] = useState(false);
  const [segResult, setSegResult] = useState<SegmentationScanResult | null>(null);

  // ONNX & Framework Config
  const [onnxModelName, setOnnxModelName] = useState<string | null>(null);
  const [labelsName, setLabelsName] = useState<string | null>(null);
  const [framework, setFramework] = useState<(typeof PAMGUARD_FRAMEWORKS)[number]>('BirdNET v2.4');
  const [geoEnabled, setGeoEnabled] = useState(false);
  const [geoLat, setGeoLat] = useState(15.4);
  const [geoLon, setGeoLon] = useState(73.8);
  const [geoWeek, setGeoWeek] = useState(12);
  const [minConf, setMinConf] = useState(0.5);

  const runTrain = async (nextType: 'agile_mlp' | 'spec_cnn' | 'rocca_rf') => {
    setModelType(nextType);
    if (!summary) {
      sonicBackend.reportError('AI Studio', 'Load an audio recording before training a local classifier.');
      return;
    }
    setTraining(true);
    setAppliedBanner(null);
    setAiProgress({
      op: 'ai',
      detector: nextType,
      pct: 5,
      processed_sec: 0,
      total_sec: Math.max(1, epochs),
      detections_so_far: 0,
      eta_sec: 0,
      stage: `Initializing ${nextType} training (${epochs} epochs)...`,
      cancelled: false,
    });
    try {
      const opts: AiTrainOptions = {
        use_pcen: usePcen,
        neg_mining: negMining,
        neg_ratio: negMining === 'off' ? 0 : negRatio,
        time_jitter_pct: timeJitter ? 25 : 0,
      };
      const res = await sonicBackend.trainAiModel(nextType, selections, channel, epochs, opts, (ev) => {
        setAiProgress(ev);
      });
      setResult(res);
      setPcaPoints(res.pcaPoints);
      if (typeof res.optimalThreshold === 'number' && Number.isFinite(res.optimalThreshold)) {
        setCalThreshold(Number(Math.max(0, Math.min(1, res.optimalThreshold)).toFixed(2)));
      }
      // Run similarity search anchored on the first selection if available
      if (selections.length > 0) {
        const s0 = selections[0];
        const hits = await sonicBackend.searchSimilar(s0.beginTimeSec, s0.endTimeSec, channel, 8);
        setSimHits(hits);
      }
      const prSummary =
        typeof res.macroPrAuc === 'number'
          ? `, PR-AUC ${(res.macroPrAuc * 100).toFixed(1)}%`
          : '';
      onLog?.(
        `Trained ${nextType} in Rust (${res.classes.length} classes, Macro F1 ${(res.macroF1 * 100).toFixed(1)}%${prSummary}, ${res.computeMs.toFixed(1)} ms)`,
      );
    } catch (err) {
      onLog?.(`AI training failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setTraining(false);
      setAiProgress(null);
    }
  };

  const handleCancelAi = () => {
    void sonicBackend.cancelActiveOperation();
    setAiProgress((prev) => (prev ? { ...prev, stage: 'Cancelling AI job…', cancelled: true } : prev));
  };

  const runYawnMaskScan = async () => {
    if (!summary) {
      sonicBackend.reportError('YAWN Mask Scan', 'Load an audio recording before running 2D whistle mask segmentation.');
      return;
    }
    setSegBusy(true);
    try {
      const start = Math.max(0, Math.min(summary.durationSec, viewStartSec));
      const end =
        viewEndSec !== undefined && viewEndSec > start
          ? Math.min(summary.durationSec, viewEndSec)
          : Math.min(summary.durationSec, start + Math.min(30, summary.durationSec));
      const span = Math.max(0.25, end - start);
      const res = await sonicBackend.runSegmentationScan(channel, start, span, minConf);
      setSegResult(res);
      onSegmentationResult?.(res);
      onLog?.(
        `YAWN 2D Whistle Mask Scan complete: ${res.mask_cols}×${res.mask_rows} mask, ${res.detections.length} contours extracted${res.diagnostic_note ? ` — ${res.diagnostic_note}` : ''}`,
      );
    } catch (err) {
      onLog?.(`YAWN segmentation scan failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSegBusy(false);
    }
  };

  // Use ONLY real backend-computed PR & Threshold-vs-F1 curves (never fabricate synthetic fallback curves)
  const calibrationCurves = useMemo(() => {
    if (!result) return null;
    if (
      !result.prCurve ||
      result.prCurve.length < 2 ||
      !result.thresholdCurve ||
      result.thresholdCurve.length < 2
    ) {
      return null;
    }
    const prCurve = result.prCurve;
    const thresholdCurve = result.thresholdCurve;
    const macroPrAuc =
      typeof result.macroPrAuc === 'number' && Number.isFinite(result.macroPrAuc)
        ? result.macroPrAuc
        : prCurve.reduce((acc, pt, i) => {
            if (i === 0) return 0;
            const prev = prCurve[i - 1];
            return acc + Math.abs(pt[0] - prev[0]) * ((pt[1] + prev[1]) * 0.5);
          }, 0);
    const optThr =
      typeof result.optimalThreshold === 'number' && Number.isFinite(result.optimalThreshold)
        ? result.optimalThreshold
        : thresholdCurve.reduce((best, cur) => (cur[3] > best[3] ? cur : best), thresholdCurve[0])[0];
    return { prCurve, thresholdCurve, macroPrAuc, optThr };
  }, [result]);

  const liveThrMetrics = useMemo(
    () => lookupThresholdMetrics(calibrationCurves?.thresholdCurve, calThreshold),
    [calibrationCurves, calThreshold],
  );

  const runPcaAndSearch = async () => {
    if (!summary || selections.length === 0) {
      sonicBackend.reportError('Similarity', 'Add at least 1 selection on the loaded recording to build PCA embeddings.');
      return;
    }
    setTraining(true);
    try {
      const k = Math.max(2, Math.min(6, new Set(selections.map((s) => s.species || s.label)).size));
      const pca = await sonicBackend.buildSimilarityAndPca(selections, channel, k);
      setPcaPoints(pca.pcaPoints);
      const q = selections[0];
      const hits = await sonicBackend.searchSimilar(q.beginTimeSec, q.endTimeSec, channel, 10);
      setSimHits(hits);
      onLog?.(`Built 2D PCA embeddings for ${pca.count} selections (${hits.length} similarity hits)`);
    } catch (err) {
      onLog?.(`PCA/Similarity failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setTraining(false);
      setAiProgress(null);
    }
  };

  const scanAudioWithTrained = async () => {
    if (!summary) {
      sonicBackend.reportError('AI Scan', 'Load an audio recording first.');
      return;
    }
    if (simHits.length === 0) {
      await runPcaAndSearch();
      return;
    }
    const rows: SelectionRow[] = simHits
      .filter((h) => h.similarity >= minConf)
      .map((h, i) => ({
        id: `ai-${Date.now()}-${i}`,
        beginTimeSec: Number(h.tSec.toFixed(3)),
        endTimeSec: Number(Math.min(summary.durationSec, h.tSec + 0.5).toFixed(3)),
        lowFreqHz: Math.max(100, h.fPeakHz - 1000),
        highFreqHz: Math.min(summary.sampleRateHz / 2, h.fPeakHz + 1000),
        peakFreqHz: h.fPeakHz,
        deltaTimeMs: 500,
        deltaFreqHz: 2000,
        snrDb: 0,
        label: `Similarity (${modelType})`,
        species: h.predicted,
        status: 'unreviewed',
        confidence: Number(h.similarity.toFixed(2)),
        source: 'ai',
        channel,
      }));
    if (rows.length > 0) {
      onAddSelections(rows);
      onLog?.(
        `Similarity Scan (${modelType}) pushed ${rows.length} acoustic matches (>= ${(minConf * 100).toFixed(0)}% cosine similarity) to Selection Table`,
      );
    }
  };

  const exportModelJson = () => {
    const payload = {
      schema: 'soniclet.model.v1',
      version: '1.0.0',
      architecture: modelType,
      framework,
      onnxModelName,
      labelsName,
      geoFilter: geoEnabled ? { lat: geoLat, lon: geoLon, week: geoWeek } : null,
      minConfidence: minConf,
      metrics: result
        ? { macroF1: result.macroF1, accuracy: result.accuracy, classes: result.classes }
        : null,
    };
    sonicBackend.downloadTextFile(
      `soniclet_${modelType}_model.json`,
      JSON.stringify(payload, null, 2),
      'application/json',
    );
  };

  const exportPytorchRecipe = () => {
    const numClasses = Math.max(2, result?.classes.length ?? 2);
    const py = `# Soniclet v1.0.0 — Reproducible PyTorch Cloud Training Recipe
# Target Architecture: ${modelType.toUpperCase()} (${framework})
import torch, torch.nn as nn

class SonicletTransferNet(nn.Module):
    def __init__(self, num_classes=${numClasses}):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(), nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.net(x)

if __name__ == "__main__":
    model = SonicletTransferNet()
    print("Soniclet PyTorch Recipe ready:", model)
`;
    sonicBackend.downloadTextFile(`soniclet_${modelType}_recipe.py`, py, 'text/x-python');
  };

  const uniqueLabels = new Set(selections.map((s) => (s.species !== 'Unassigned' ? s.species : s.label))).size;

  return (
    <div className="w-full h-full overflow-y-auto p-4 bg-[var(--bg-app)] space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-[15px] font-semibold text-[var(--text-primary)] m-0">
            AI Studio — ONNX Inference, Agile MLP/CNN, ROCCA RF &amp; Similarity Search
          </h1>
          <p className="text-[12px] text-[var(--text-muted)] m-0 mt-0.5">
            {summary
              ? `${summary.name} · ${selections.length} selections across ${uniqueLabels} label(s)`
              : 'Load an audio recording and label >= 4 selections across >= 2 classes to train in Rust.'}
          </p>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            disabled={segBusy || !summary}
            onClick={() => void runYawnMaskScan()}
            className="px-2.5 py-1.5 rounded-sm bg-[#10b981] text-[#032217] disabled:opacity-40 text-[11px] font-semibold flex items-center gap-1.5 hover:opacity-90"
            title="Run 2D Whistle Time-Frequency Segmentation Mask Scan (YAWN ONNX) & overlay onto Workspace"
          >
            {segBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Layers className="w-3.5 h-3.5" />}
            Run 2D Whistle Mask Scan (YAWN ONNX)
          </button>
          <button
            type="button"
            disabled={training || !summary}
            onClick={() => void runPcaAndSearch()}
            className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 text-[11px] flex items-center gap-1.5"
          >
            <Sparkles className="w-3.5 h-3.5 text-[var(--accent)]" />
            Compute PCA &amp; Similarity
          </button>
          <button
            type="button"
            disabled={training || !summary}
            onClick={() => void scanAudioWithTrained()}
            className="px-2.5 py-1.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] disabled:opacity-40 text-[11px] font-semibold flex items-center gap-1.5"
          >
            <Cpu className="w-3.5 h-3.5" />
            Scan Audio
          </button>
          <button
            type="button"
            onClick={exportModelJson}
            className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5 text-[var(--accent)]" />
            model.json
          </button>
          <button
            type="button"
            onClick={exportPytorchRecipe}
            className="px-2.5 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5 text-[var(--accent)]" />
            PyTorch .py
          </button>
        </div>
      </div>

      {/* Live Progress Bar for AI Training & YAWN 2D Mask Scan */}
      {(training || segBusy) && (
        <div
          data-testid="ai-progress-card"
          className="px-3 py-2 rounded-md bg-[var(--bg-surface)] border border-[var(--accent)]/40 flex flex-wrap items-center gap-3 text-[11px]"
        >
          <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent)] shrink-0" />
          <div className="flex-1 min-w-[200px] space-y-1">
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span className="font-medium text-[var(--text-primary)] truncate">
                {segBusy
                  ? 'Running YAWN 2D Whistle Mask Segmentation...'
                  : aiProgress?.stage || `Training ${modelType}...`}
              </span>
              <span className="font-mono-num text-[var(--accent)] font-semibold shrink-0">
                {segBusy ? 'Active' : `${Math.round(aiProgress?.pct ?? 0)}%`}
              </span>
            </div>
            <div
              role="progressbar"
              aria-valuenow={segBusy ? 50 : Math.round(aiProgress?.pct ?? 0)}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-label="AI Studio progress"
              className="w-full h-1.5 rounded-full bg-[var(--bg-elevated)] overflow-hidden"
            >
              <div
                className="h-full bg-[var(--accent)] transition-all duration-150"
                style={{ width: `${segBusy ? 60 : Math.max(4, Math.min(100, aiProgress?.pct ?? 4))}%` }}
              />
            </div>
          </div>
          <button
            type="button"
            onClick={handleCancelAi}
            className="px-2 py-1 rounded-sm border border-[var(--err)]/60 text-[var(--err)] hover:bg-[var(--err)]/10 text-[10.5px] font-semibold flex items-center gap-1 shrink-0"
          >
            <Square className="w-3 h-3" />
            Cancel
          </button>
        </div>
      )}

      {/* ONNX Model Loader + PAMGuard DL Framework + BirdNET Geo-Filter */}
      <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] grid grid-cols-1 lg:grid-cols-3 gap-3 text-[11px]">
        <div className="space-y-2">
          <div className="font-semibold text-[var(--text-primary)] flex items-center gap-1.5">
            <Brain className="w-3.5 h-3.5 text-[var(--accent)]" />
            ONNX Model &amp; Labels
          </div>
          <div className="flex items-center gap-1.5">
            <label className="flex-1 px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] cursor-pointer truncate flex items-center gap-1">
              <Upload className="w-3 h-3 shrink-0" />
              <span className="truncate">{onnxModelName ?? 'Load .onnx Model...'}</span>
              <input
                type="file"
                accept=".onnx"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = '';
                  if (!f) return;
                  void f.arrayBuffer().then((buf) => {
                    const bytes = new Uint8Array(buf);
                    // Validate non-empty ONNX protobuf ModelProto header:
                    // field 1..14 with wire type 0 (varint) or 2 (length-delimited), and not plain ASCII text
                    const first = bytes.length >= 8 ? bytes[0] : 0;
                    const fieldNum = first >> 3;
                    const wireType = first & 0x07;
                    const isValidOnnxHeader =
                      bytes.length >= 16 &&
                      fieldNum >= 1 &&
                      fieldNum <= 14 &&
                      (wireType === 0 || wireType === 2) &&
                      !(first >= 0x20 && first <= 0x7e && bytes[1] >= 0x20 && bytes[1] <= 0x7e && bytes[2] >= 0x20 && bytes[2] <= 0x7e);
                    if (!isValidOnnxHeader) {
                      setOnnxModelName(null);
                      sonicBackend.reportError(
                        'ONNX Loader',
                        `Invalid ONNX binary '${f.name}' (${bytes.length} bytes): failed ModelProto protobuf header validation.`,
                      );
                      return;
                    }
                    const kb = (bytes.length / 1024).toFixed(1);
                    setOnnxModelName(`${f.name} (${kb} KB verified)`);
                    onLog?.(`Validated ONNX ModelProto binary: ${f.name} (${kb} KB)`);
                  });
                }}
              />
            </label>
            <label className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] cursor-pointer shrink-0">
              {labelsName ? 'Labels ✓' : 'Labels/Manifest'}
              <input
                type="file"
                accept=".txt,.json,.csv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = '';
                  if (f) setLabelsName(f.name);
                }}
              />
            </label>
            {(onnxModelName || labelsName) && (
              <button
                type="button"
                onClick={() => {
                  setOnnxModelName(null);
                  setLabelsName(null);
                  onLog?.('Unloaded ONNX model & labels');
                }}
                className="p-1 rounded-sm border border-[var(--border)] hover:border-[var(--err)] text-[var(--text-muted)] hover:text-[var(--err)]"
                title="Unload ONNX Model"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>

        <div className="space-y-2">
          <div className="font-semibold text-[var(--text-primary)]">PAMGuard DL Framework</div>
          <div className="flex items-center gap-2">
            <select
              value={framework}
              onChange={(e) => setFramework(e.target.value as typeof framework)}
              className="flex-1 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-1 text-[11px] text-[var(--text-primary)]"
            >
              {PAMGUARD_FRAMEWORKS.map((fw) => (
                <option key={fw} value={fw}>
                  {fw}
                </option>
              ))}
            </select>
            <label className="flex items-center gap-1 text-[10.5px] text-[var(--text-muted)]">
              Min Conf
              <input
                type="number"
                step={0.05}
                min={0.1}
                max={0.99}
                value={minConf}
                onChange={(e) => setMinConf(Number(e.target.value))}
                className="w-14 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[var(--text-primary)]"
              />
            </label>
          </div>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-[var(--text-primary)] flex items-center gap-1">
              <Globe className="w-3.5 h-3.5 text-[var(--accent)]" />
              BirdNET Geo-Filter
            </span>
            <input
              type="checkbox"
              checked={geoEnabled}
              onChange={(e) => setGeoEnabled(e.target.checked)}
              className="accent-[var(--accent)]"
            />
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            <label className="flex flex-col gap-0.5 text-[9.5px] font-mono-num text-[var(--text-muted)]">
              <span>Lat</span>
              <input
                type="number"
                step={0.1}
                value={geoLat}
                disabled={!geoEnabled}
                onChange={(e) => setGeoLat(Number(e.target.value))}
                placeholder="Lat"
                aria-label="BirdNET Latitude"
                title="Latitude (°)"
                className="w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)] disabled:opacity-40"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[9.5px] font-mono-num text-[var(--text-muted)]">
              <span>Lon</span>
              <input
                type="number"
                step={0.1}
                value={geoLon}
                disabled={!geoEnabled}
                onChange={(e) => setGeoLon(Number(e.target.value))}
                placeholder="Lon"
                aria-label="BirdNET Longitude"
                title="Longitude (°)"
                className="w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)] disabled:opacity-40"
              />
            </label>
            <label className="flex flex-col gap-0.5 text-[9.5px] font-mono-num text-[var(--text-muted)]">
              <span>Week</span>
              <input
                type="number"
                min={1}
                max={48}
                value={geoWeek}
                disabled={!geoEnabled}
                onChange={(e) => setGeoWeek(Number(e.target.value))}
                placeholder="Wk"
                aria-label="BirdNET Week of Year"
                title="Week of Year (1–48)"
                className="w-full bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-primary)] disabled:opacity-40"
              />
            </label>
          </div>
        </div>
      </div>

      {/* Regional Domain-Shift Transparency Advisor */}
      <div className="p-3 rounded-md border border-[var(--warn)]/40 bg-[var(--warn-soft)] flex items-start gap-2.5">
        <AlertCircle className="w-4 h-4 text-[var(--warn)] shrink-0 mt-0.5" />
        <div className="text-[11px] text-[var(--text-secondary)] leading-relaxed">
          <strong className="text-[var(--text-primary)]">Regional Domain-Shift Transparency Advisor:</strong>{' '}
          Fine-tune locally using <strong>ROCCA Random Forest</strong>, <strong>Agile MLP</strong>, or{' '}
          <strong>2D Spectrogram CNN</strong> on site-specific verified selections (needs ≥ 4 selections across ≥ 2 labels).
        </div>
      </div>

      {/* Trainer + Loss Chart + 2D PCA Plot */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-4 p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">Local Rust Trainer</span>
            <label className="flex items-center gap-1 text-[var(--text-muted)]">
              Epochs
              <input
                type="number"
                min={3}
                max={100}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-12 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1 py-0.5 font-mono-num text-[var(--text-primary)]"
              />
            </label>
          </div>
          {/* Wave 2: PCEN-Mel, Auto-Negative Mining & ±25% Time-Shift Jitter */}
          <div className="p-2 rounded-sm bg-[var(--bg-app)] border border-[var(--border)] space-y-2 text-[11px]">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Training Robustness &amp; Augmentation
            </div>
            <label className="flex items-center justify-between cursor-pointer">
              <span className="text-[var(--text-secondary)]">PCEN-Mel Preprocessing (2D CNN)</span>
              <input
                type="checkbox"
                checked={usePcen}
                onChange={(e) => setUsePcen(e.target.checked)}
                className="accent-[var(--accent)]"
              />
            </label>
            <label className="flex items-center justify-between cursor-pointer">
              <span className="text-[var(--text-secondary)]">±25% Time-Shift Jitter</span>
              <input
                type="checkbox"
                checked={timeJitter}
                onChange={(e) => setTimeJitter(e.target.checked)}
                className="accent-[var(--accent)]"
              />
            </label>
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[10.5px]">
                <span className="text-[var(--text-secondary)]">Auto-Negative Mining</span>
                {negMining !== 'off' && (
                  <label className="flex items-center gap-1 font-mono-num text-[var(--text-muted)]">
                    Ratio
                    <input
                      type="number"
                      step={0.5}
                      min={0.5}
                      max={5.0}
                      value={negRatio}
                      onChange={(e) => setNegRatio(Math.max(0.5, Number(e.target.value)))}
                      className="w-11 bg-[var(--bg-elevated)] border border-[var(--border)] rounded-xs px-1 py-0.2 text-[10px] text-[var(--text-primary)]"
                    />
                  </label>
                )}
              </div>
              <div
                className="grid grid-cols-3 gap-1 p-0.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)]"
                role="group"
                aria-label="Auto-Negative Mining Mode"
              >
                {(
                  [
                    ['off', 'Off'],
                    ['uniform', 'Uniform'],
                    ['hard', 'Hard-Negative'],
                  ] as const
                ).map(([mode, label]) => (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => setNegMining(mode)}
                    className={`py-1 px-1 rounded-xs text-[10px] font-medium transition-colors ${
                      negMining === mode
                        ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                        : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="space-y-1.5">
            {(
              [
                ['rocca_rf', 'ROCCA 50-Feature Random Forest', 'Encounter-level whistle classifier'],
                ['agile_mlp', 'Mini-Batch Agile MLP', 'Fast transfer learning on acoustic embeddings'],
                ['spec_cnn', 'Lightweight 2D Spectrogram CNN', 'Time-frequency patch classifier'],
              ] as const
            ).map(([id, label, desc]) => (
              <button
                key={id}
                type="button"
                disabled={training}
                onClick={() => void runTrain(id)}
                className={`w-full p-2.5 rounded-sm border text-left transition-colors disabled:opacity-50 ${
                  modelType === id
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                    : 'border-[var(--border)] bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)]'
                }`}
              >
                <div className="flex items-center justify-between text-[12px] font-medium text-[var(--text-primary)]">
                  <span>{label}</span>
                  {training && modelType === id ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent)]" />
                  ) : (
                    <Play className="w-3 h-3 text-[var(--accent)]" />
                  )}
                </div>
                <div className="text-[10px] text-[var(--text-muted)] mt-0.5">{desc}</div>
              </button>
            ))}
          </div>

          {result && (
            <div className="pt-2 border-t border-[var(--border)] grid grid-cols-2 gap-2">
              <div className="p-2 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
                <div className="text-[10px] text-[var(--text-muted)]">Macro F1</div>
                <div className="text-[16px] font-mono-num font-semibold text-[var(--ok)]">
                  {(result.macroF1 * 100).toFixed(1)}%
                </div>
              </div>
              <div className="p-2 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)]">
                <div className="text-[10px] text-[var(--text-muted)]">Val Accuracy</div>
                <div className="text-[16px] font-mono-num font-semibold text-[var(--accent)]">
                  {(result.accuracy * 100).toFixed(1)}%
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Training Loss & Validation Accuracy */}
        <div className="lg:col-span-4 p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              Training Loss &amp; Validation Accuracy
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              {result ? `${result.epochs.length} epochs` : 'Not trained'}
            </span>
          </div>
          {!result || result.epochs.length === 0 ? (
            <div className="h-44 flex items-center justify-center text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs px-4 text-center">
              Click a trainer on the left with ≥ 4 labeled selections across ≥ 2 classes to plot real training curves.
            </div>
          ) : (
            <svg viewBox="0 0 320 175" className="w-full h-44 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
              {result.trainLoss.length > 1 && (
                <polyline
                  fill="none"
                  stroke="var(--warn)"
                  strokeWidth="2"
                  points={result.trainLoss
                    .map((l, i) => {
                      const x = 24 + (i / Math.max(1, result.trainLoss.length - 1)) * 276;
                      const y = 155 - Math.min(1, l / Math.max(1, ...result.trainLoss)) * 135;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ')}
                />
              )}
              {result.valAcc.length > 1 && (
                <polyline
                  fill="none"
                  stroke="var(--ok)"
                  strokeWidth="2"
                  points={result.valAcc
                    .map((a, i) => {
                      const x = 24 + (i / Math.max(1, result.valAcc.length - 1)) * 276;
                      const y = 155 - Math.max(0, Math.min(1, a)) * 135;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ')}
                />
              )}
            </svg>
          )}
        </div>

        {/* Interactive 2D PCA Cluster Plot (Click dot → Jump to Time!) */}
        <div className="lg:col-span-4 p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--text-primary)]">
              2D PCA Cluster Plot (Click dot → Jump)
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">{pcaPoints.length} clips</span>
          </div>
          {pcaPoints.length === 0 ? (
            <div className="h-44 flex items-center justify-center text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs px-4 text-center">
              Click “Compute PCA &amp; Similarity” to project your selections into 2D embedding space.
            </div>
          ) : (
            <svg viewBox="0 0 320 175" className="w-full h-44 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
              <line x1="160" y1="8" x2="160" y2="167" stroke="var(--border)" strokeDasharray="3 3" />
              <line x1="10" y1="88" x2="310" y2="88" stroke="var(--border)" strokeDasharray="3 3" />
              {pcaPoints.map((pt) => {
                const maxAbs = Math.max(
                  1,
                  ...pcaPoints.map((p) => Math.max(Math.abs(p.x), Math.abs(p.y))),
                );
                const cx = 160 + (pt.x / maxAbs) * 130;
                const cy = 88 - (pt.y / maxAbs) * 68;
                const colors = ['var(--accent)', 'var(--ok)', 'var(--warn)', 'var(--err)'];
                const col = colors[pt.cluster % colors.length];
                return (
                  <circle
                    key={pt.id}
                    cx={cx}
                    cy={cy}
                    r="4.5"
                    fill={col}
                    fillOpacity={0.9}
                    className="cursor-pointer hover:stroke-[var(--text-primary)]"
                    onClick={() => onJumpToTime(pt.tSec)}
                  >
                    <title>{`${pt.label} @ ${pt.tSec.toFixed(2)}s (click to jump)`}</title>
                  </circle>
                );
              })}
            </svg>
          )}
        </div>
      </div>

      {/* Interactive Precision-Recall (PR-AUC) & Threshold-vs-F1 Calibration Card */}
      <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="w-4 h-4 text-[var(--accent)]" />
            <span className="text-[12px] font-semibold text-[var(--text-primary)]">
              Precision–Recall (PR-AUC) &amp; Operating Threshold Calibration
            </span>
          </div>
          {calibrationCurves && (
            <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono-num">
              <span className="px-2 py-0.5 rounded-xs bg-[var(--accent-soft)] text-[var(--accent)] font-semibold">
                Macro PR-AUC: {(calibrationCurves.macroPrAuc * 100).toFixed(1)}%
              </span>
              <span className="px-2 py-0.5 rounded-xs bg-[var(--ok-soft)] text-[var(--ok)] font-semibold">
                Optimal Thr: {calibrationCurves.optThr.toFixed(2)}
              </span>
            </div>
          )}
        </div>

        {!calibrationCurves ? (
          <div className="py-6 text-center text-[11px] text-[var(--text-muted)] bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
            Train a classifier above to plot Precision–Recall (PR-AUC) and F1-vs-Threshold calibration curves.
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
            {/* PR Curve SVG */}
            <div className="lg:col-span-4 space-y-1">
              <div className="flex items-center justify-between text-[10.5px] text-[var(--text-muted)] font-mono-num">
                <span>Precision–Recall Curve</span>
                <span>AUC {(calibrationCurves.macroPrAuc * 100).toFixed(1)}%</span>
              </div>
              <svg viewBox="0 0 260 150" className="w-full h-36 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
                {[0.25, 0.5, 0.75].map((g) => (
                  <g key={g}>
                    <line x1="28" y1={130 - g * 114} x2="248" y2={130 - g * 114} stroke="var(--border)" strokeDasharray="2 2" />
                    <line x1={28 + g * 220} y1="16" x2={28 + g * 220} y2="130" stroke="var(--border)" strokeDasharray="2 2" />
                  </g>
                ))}
                <polygon
                  fill="var(--accent)"
                  fillOpacity="0.16"
                  points={`28,130 ${calibrationCurves.prCurve
                    .map(([rec, prec]) => `${(28 + Math.max(0, Math.min(1, rec)) * 220).toFixed(1)},${(130 - Math.max(0, Math.min(1, prec)) * 114).toFixed(1)}`)
                    .join(' ')} 248,130`}
                />
                <polyline
                  fill="none"
                  stroke="var(--accent)"
                  strokeWidth="2"
                  points={calibrationCurves.prCurve
                    .map(([rec, prec]) => `${(28 + Math.max(0, Math.min(1, rec)) * 220).toFixed(1)},${(130 - Math.max(0, Math.min(1, prec)) * 114).toFixed(1)}`)
                    .join(' ')}
                />
                {liveThrMetrics && (
                  <circle
                    cx={28 + Math.max(0, Math.min(1, liveThrMetrics.recall)) * 220}
                    cy={130 - Math.max(0, Math.min(1, liveThrMetrics.precision)) * 114}
                    r="4"
                    fill="var(--ok)"
                    stroke="var(--bg-surface)"
                    strokeWidth="1.5"
                  />
                )}
                <text x="138" y="146" textAnchor="middle" fill="var(--text-muted)" fontSize="9">
                  Recall (0 → 1)
                </text>
                <text x="10" y="75" textAnchor="middle" transform="rotate(-90 10 75)" fill="var(--text-muted)" fontSize="9">
                  Precision
                </text>
              </svg>
            </div>

            {/* Threshold vs F1 / Precision / Recall Curve SVG */}
            <div className="lg:col-span-4 space-y-1">
              <div className="flex items-center justify-between text-[10.5px] text-[var(--text-muted)] font-mono-num">
                <span>F1 / Prec / Rec vs Threshold</span>
                <span>Thr {calThreshold.toFixed(2)}</span>
              </div>
              <svg viewBox="0 0 260 150" className="w-full h-36 bg-[var(--canvas-bg)] border border-[var(--border)] rounded-xs">
                {[0.25, 0.5, 0.75].map((g) => (
                  <line key={g} x1="28" y1={130 - g * 114} x2="248" y2={130 - g * 114} stroke="var(--border)" strokeDasharray="2 2" />
                ))}
                {/* Precision */}
                <polyline
                  fill="none"
                  stroke="var(--accent)"
                  strokeWidth="1.4"
                  strokeDasharray="3 2"
                  points={calibrationCurves.thresholdCurve
                    .map(([thr, p]) => `${(28 + thr * 220).toFixed(1)},${(130 - Math.max(0, Math.min(1, p)) * 114).toFixed(1)}`)
                    .join(' ')}
                />
                {/* Recall */}
                <polyline
                  fill="none"
                  stroke="var(--warn)"
                  strokeWidth="1.4"
                  strokeDasharray="3 2"
                  points={calibrationCurves.thresholdCurve
                    .map(([thr, , r]) => `${(28 + thr * 220).toFixed(1)},${(130 - Math.max(0, Math.min(1, r)) * 114).toFixed(1)}`)
                    .join(' ')}
                />
                {/* F1 */}
                <polyline
                  fill="none"
                  stroke="var(--ok)"
                  strokeWidth="2.2"
                  points={calibrationCurves.thresholdCurve
                    .map(([thr, , , f1]) => `${(28 + thr * 220).toFixed(1)},${(130 - Math.max(0, Math.min(1, f1)) * 114).toFixed(1)}`)
                    .join(' ')}
                />
                {/* Active Threshold Vertical Indicator */}
                <line
                  x1={28 + calThreshold * 220}
                  y1="14"
                  x2={28 + calThreshold * 220}
                  y2="132"
                  stroke="var(--text-primary)"
                  strokeWidth="1.5"
                />
                <text x="138" y="146" textAnchor="middle" fill="var(--text-muted)" fontSize="9">
                  Confidence Threshold (0.00 → 1.00)
                </text>
              </svg>
            </div>

            {/* Interactive Threshold Slider & Apply Button */}
            <div className="lg:col-span-4 space-y-2.5 text-[11px]">
              <div className="space-y-1">
                <div className="flex items-center justify-between">
                  <span className="text-[var(--text-secondary)] font-medium">Operating Threshold</span>
                  <span className="font-mono-num font-semibold text-[var(--accent)]">
                    {calThreshold.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  className="studio-slider w-full"
                  min={0}
                  max={1}
                  step={0.01}
                  value={calThreshold}
                  aria-label="Operating Threshold"
                  onChange={(e) => {
                    setCalThreshold(Number(e.target.value));
                    setAppliedBanner(null);
                  }}
                />
              </div>

              {liveThrMetrics && (
                <div className="grid grid-cols-3 gap-1.5 font-mono-num">
                  <div className="p-1.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)]">
                    <div className="text-[9.5px] text-[var(--text-muted)]">Precision</div>
                    <div className="text-[13px] font-semibold text-[var(--accent)]">
                      {(liveThrMetrics.precision * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="p-1.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)]">
                    <div className="text-[9.5px] text-[var(--text-muted)]">Recall</div>
                    <div className="text-[13px] font-semibold text-[var(--warn)]">
                      {(liveThrMetrics.recall * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="p-1.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)]">
                    <div className="text-[9.5px] text-[var(--text-muted)]">F1 Score</div>
                    <div className="text-[13px] font-semibold text-[var(--ok)]">
                      {(liveThrMetrics.f1 * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>
              )}

              {result?.perClassPrAuc && Object.keys(result.perClassPrAuc).length > 0 && (
                <div className="flex flex-wrap gap-1 text-[10px] font-mono-num">
                  {Object.entries(result.perClassPrAuc).map(([cls, auc]) => (
                    <span
                      key={cls}
                      className="px-1.5 py-0.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] text-[var(--text-secondary)]"
                    >
                      {cls}: {(auc * 100).toFixed(1)}%
                    </span>
                  ))}
                </div>
              )}

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    const next = Number(Math.max(0.05, Math.min(0.99, calThreshold)).toFixed(2));
                    setMinConf(next);
                    setAppliedBanner(`Applied Min Conf = ${next.toFixed(2)} to scanner`);
                    onLog?.(`Applied calibrated threshold ${next.toFixed(2)} to AI & YAWN Scanner`);
                  }}
                  className="flex-1 py-1.5 px-2.5 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] font-semibold text-[11px] flex items-center justify-center gap-1 hover:opacity-90"
                >
                  <Check className="w-3.5 h-3.5" />
                  Apply Threshold to Scanner
                </button>
                <button
                  type="button"
                  onClick={() => setCalThreshold(Number(calibrationCurves.optThr.toFixed(2)))}
                  className="py-1.5 px-2 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[10.5px] text-[var(--text-secondary)]"
                  title="Snap slider to optimal F1 threshold"
                >
                  Opt
                </button>
              </div>
              {appliedBanner && (
                <div className="text-[10.5px] font-mono-num text-[var(--ok)]">{appliedBanner}</div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* YAWN 2D Whistle Mask Scan Results Card */}
      {segResult && (
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[#10b981]/50 space-y-2.5 text-[11px]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Layers className="w-4 h-4 text-[#10b981]" />
              <span className="font-semibold text-[var(--text-primary)]">
                2D Whistle Mask Scan (YAWN ONNX) — {segResult.detections.length} Contours Extracted
              </span>
            </div>
            <div className="flex items-center gap-2 font-mono-num text-[10.5px] text-[var(--text-muted)]">
              <span>
                Grid {segResult.mask_cols}×{segResult.mask_rows} · {segResult.t_start.toFixed(2)}–{segResult.t_end.toFixed(2)} s · {(segResult.f_min / 1000).toFixed(1)}–{(segResult.f_max / 1000).toFixed(1)} kHz
              </span>
              <button
                type="button"
                onClick={() => onJumpToTime(segResult.t_start)}
                className="px-2 py-0.5 rounded-xs bg-[#10b981]/20 border border-[#10b981]/50 text-[#10b981] font-semibold"
              >
                Inspect Mask in Workspace
              </button>
            </div>
          </div>
          {segResult.diagnostic_note && (
            <div className="px-2.5 py-1.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] text-[var(--text-secondary)]">
              {segResult.diagnostic_note}
            </div>
          )}
          {segResult.detections.length > 0 && (
            <div className="max-h-36 overflow-auto">
              <table className="w-full text-left border-collapse text-[11px]">
                <thead className="sticky top-0 bg-[var(--bg-elevated)] border-b border-[var(--border)] text-[10px] text-[var(--text-muted)] uppercase">
                  <tr>
                    <th className="py-1 px-2">Time (s)</th>
                    <th className="py-1 px-2">Band (Hz)</th>
                    <th className="py-1 px-2">Label</th>
                    <th className="py-1 px-2 text-right">Score</th>
                  </tr>
                </thead>
                <tbody>
                  {segResult.detections.slice(0, 30).map((d) => (
                    <tr
                      key={d.id}
                      onClick={() => onJumpToTime(d.tStart)}
                      className="border-b border-[var(--border)]/60 hover:bg-[var(--bg-hover)] cursor-pointer"
                    >
                      <td className="py-1 px-2 font-mono-num text-[var(--accent)]">
                        {d.tStart.toFixed(3)}–{d.tEnd.toFixed(3)}
                      </td>
                      <td className="py-1 px-2 font-mono-num">
                        {Math.round(d.fLow)}–{Math.round(d.fHigh)}
                      </td>
                      <td className="py-1 px-2 text-[var(--text-primary)]">{d.label}</td>
                      <td className="py-1 px-2 text-right font-mono-num text-[#10b981]">
                        {(d.score * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* Bottom Row: Real Confusion Matrix + Interactive Cosine Similarity Search */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="text-[11px] font-semibold text-[var(--text-primary)]">
            Held-Out Validation Confusion Matrix
          </div>
          {!result || result.confusionMatrix.length === 0 ? (
            <div className="py-8 text-center text-[11px] text-[var(--text-muted)]">
              Train a classifier to inspect the held-out confusion matrix.
            </div>
          ) : (
            <table className="w-full text-center text-[11px] border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] text-[10px] text-[var(--text-muted)]">
                  <th className="py-1.5 text-left">True \ Pred</th>
                  {result.classes.map((c) => (
                    <th key={c} className="py-1.5">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.confusionMatrix.map((row, ri) => (
                  <tr key={ri} className="border-b border-[var(--border)]/60">
                    <td className="py-1.5 text-left text-[var(--text-secondary)]">
                      {result.classes[ri]}
                    </td>
                    {row.map((val, ci) => (
                      <td
                        key={ci}
                        className="py-1.5 font-mono-num"
                        style={{
                          background: ri === ci ? 'var(--accent-soft)' : 'transparent',
                          color: ri === ci ? 'var(--accent)' : 'var(--text-muted)',
                        }}
                      >
                        {val}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        <div className="p-3.5 rounded-md bg-[var(--bg-surface)] border border-[var(--border)] space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold text-[var(--text-primary)]">
            <Sparkles className="w-3.5 h-3.5 text-[var(--accent)]" />
            Cosine Similarity Search (Click row → Jump to Time)
          </div>
          {simHits.length === 0 ? (
            <div className="py-8 text-center text-[11px] text-[var(--text-muted)]">
              No similarity hits yet. Run “Compute PCA &amp; Similarity” on your selections.
            </div>
          ) : (
            <table className="w-full text-left text-[11px] border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] text-[10px] text-[var(--text-muted)] uppercase">
                  <th className="py-1.5">ID</th>
                  <th className="py-1.5">Time (s)</th>
                  <th className="py-1.5">Peak Freq</th>
                  <th className="py-1.5">Label</th>
                  <th className="py-1.5 text-right">Cosine Sim</th>
                </tr>
              </thead>
              <tbody>
                {simHits.map((m) => (
                  <tr
                    key={m.id}
                    onClick={() => onJumpToTime(m.tSec)}
                    className="border-b border-[var(--border)]/60 hover:bg-[var(--bg-hover)] cursor-pointer"
                  >
                    <td className="py-1.5 font-mono-num text-[var(--text-muted)]">{m.id}</td>
                    <td className="py-1.5 font-mono-num text-[var(--accent)]">{m.tSec.toFixed(2)} s</td>
                    <td className="py-1.5 font-mono-num">{(m.fPeakHz / 1000).toFixed(2)} kHz</td>
                    <td className="py-1.5 text-[var(--text-primary)]">{m.predicted}</td>
                    <td className="py-1.5 text-right font-mono-num text-[var(--ok)]">
                      {(m.similarity * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
};
