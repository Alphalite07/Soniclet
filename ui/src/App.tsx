import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  ArrowRightToLine,
  AudioWaveform,
  BookOpen,
  Brain,
  ChevronDown,
  Clock,
  Command,
  ExternalLink,
  FolderKanban,
  GitBranch,
  HelpCircle,
  Layers,
  PanelLeft,
  Pause,
  Play,
  Radio,
  Repeat,
  Settings,
  ShieldCheck,
  Square,
  Terminal,
  Volume2,
  Waves,
  X,
} from 'lucide-react';
import { parseUrlLaunchConfig, sonicBackend } from './backend/SonicBackend';
import { type CommandItem, CommandPalette } from './components/CommandPalette';
import type { MicroscopeTarget } from './components/DetectionMicroscopeModal';
import { DiagnosticsDrawer } from './components/DiagnosticsDrawer';
import { PanelErrorBoundary } from './components/ErrorBoundary';
import { InspectorDrawer } from './components/InspectorDrawer';
import { SelectionDrawer } from './components/SelectionDrawer';
import { ShortcutsModal } from './components/ShortcutsModal';
import { DEMO_CLIPS, REGIONAL_PRESET_PACKS } from './data/presets';
import type {
  AudioSummary,
  CalibrationState,
  ClearCacheResult,
  DetectorHit,
  DetectorScope,
  DetectorTelemetryBundle,
  DiagnosticEntry,
  DspParams,
  GroundTruthEvent,
  HpssMode,
  HubTabId,
  PcenParams,
  PopoutSyncPayload,
  ProgressEventPayload,
  RecentFileEntry,
  SegmentationScanResult,
  SelectionRow,
  SelfTestReport,
  SpeciesPreset,
  SpectrogramTile,
  SubModeId,
  SyntheticSceneMeta,
  TelemetryState,
  ThemeId,
  UserSettings,
  ViewId,
  WaveformData,
  WorkspaceTool,
} from './types/soniclet';
import { computeAutoDbRange } from './webgl/SpectrogramWebGL';
import { WelcomeView } from './views/WelcomeView';
import { WorkspaceView } from './views/WorkspaceView';

const AiStudioView = React.lazy(() =>
  import('./views/AiStudioView').then((m) => ({ default: m.AiStudioView })),
);
const BatchQueueView = React.lazy(() =>
  import('./views/BatchQueueView').then((m) => ({ default: m.BatchQueueView })),
);
const ClickQaView = React.lazy(() =>
  import('./views/ClickQaView').then((m) => ({ default: m.ClickQaView })),
);
const FlowchartView = React.lazy(() =>
  import('./views/FlowchartView').then((m) => ({ default: m.FlowchartView })),
);
const LiveCaptureView = React.lazy(() =>
  import('./views/LiveCaptureView').then((m) => ({ default: m.LiveCaptureView })),
);
const ProofHubView = React.lazy(() =>
  import('./views/ProofHubView').then((m) => ({ default: m.ProofHubView })),
);
const SoundscapeView = React.lazy(() =>
  import('./views/SoundscapeView').then((m) => ({ default: m.SoundscapeView })),
);
const TutorialView = React.lazy(() =>
  import('./views/TutorialView').then((m) => ({ default: m.TutorialView })),
);
const SettingsModal = React.lazy(() =>
  import('./components/SettingsModal').then((m) => ({ default: m.SettingsModal })),
);
const DetectionMicroscopeModal = React.lazy(() =>
  import('./components/DetectionMicroscopeModal').then((m) => ({
    default: m.DetectionMicroscopeModal,
  })),
);

const DEFAULT_DSP: DspParams = {
  nfft: 1024,
  winLen: 1024,
  overlapPct: 75,
  windowType: 'hann',
  minDb: -92,
  maxDb: -22,
  brightness: 0,
  contrast: 1.08,
  colormap: 'ocean',
  logFreq: false,
  harmonics: 0,
  bypassFilters: false,
  filterEnabled: false,
  filterLowHz: 1500,
  filterHighHz: 18000,
  shrimpVetoEnabled: false,
  denoiseEnabled: false,
  denoiseStrength: 0.55,
  hpssMode: 'off',
  welchMode: 'mean',
  heterodyneEnabled: false,
  heterodyneHz: 4000,
  playbackSpeed: 1.0,
  volume: 0.85,
  loopPlayback: false,
};

const DEFAULT_CAL: CalibrationState = {
  enabled: false,
  hydrophoneSensDb: -172.0,
  preampGainDb: 20.0,
  vPeakFullScale: 1.0,
  tfFileName: null,
  tfText: null,
  standard: 'Uncalibrated (dBFS)',
};

const DEFAULT_PCEN: PcenParams = {
  timeConstantSec: 0.4,
  gain: 0.98,
  bias: 2.0,
  power: 0.5,
};

function parseTimeJumpInput(raw: string): number | null {
  const s = raw.trim();
  if (!s) return null;
  if (s.includes(':')) {
    const parts = s.split(':').map((p) => Number(p.trim()));
    if (parts.some((n) => !Number.isFinite(n) || n < 0)) return null;
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    return null;
  }
  const v = Number(s);
  return Number.isFinite(v) && v >= 0 ? v : null;
}

const SPEED_OPTIONS = [0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0, 20.0];

const RAIL_ITEMS: { id: ViewId; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'workspace', label: 'Workspace', icon: AudioWaveform },
  { id: 'flowchart', label: 'Flowchart', icon: GitBranch },
  { id: 'clickqa', label: 'Click & DetEdit QA', icon: Activity },
  { id: 'soundscape', label: 'Soundscape & Diel', icon: Waves },
  { id: 'ai', label: 'AI Studio', icon: Brain },
  { id: 'live', label: 'Live Capture', icon: Radio },
  { id: 'batch', label: 'Batch Queue', icon: FolderKanban },
  { id: 'proof', label: 'Proof & References', icon: ShieldCheck },
  { id: 'tutorial', label: 'Tutorial', icon: BookOpen },
];

const SESSION_STORAGE_KEY = 'soniclet.session.v1';
const SETTINGS_STORAGE_KEY = 'soniclet.settings.v1';
const FLOWCHART_STORAGE_KEY = 'soniclet.flowchart.v1';

const DEFAULT_USER_SETTINGS: UserSettings = {
  theme: 'obsidian',
  defaultColormap: 'ocean',
  defaultNfft: 1024,
  defaultWindow: 'hann',
  defaultOverlapPct: 75,
  defaultWelchMode: 'mean',
  defaultRegionPack: REGIONAL_PRESET_PACKS[0].pack_id,
  defaultScope: 'view',
  defaultReplaceDetections: true,
  defaultPlaybackSpeed: 1.0,
  defaultFollowPlayhead: true,
  autoSaveSession: true,
  ramLimitMb: 4096,
  recentFiles: [],
};

function parseUserSettings(raw: string | null): UserSettings | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as Partial<UserSettings>;
    if (!parsed || typeof parsed !== 'object') return null;
    return {
      ...DEFAULT_USER_SETTINGS,
      ...parsed,
      recentFiles: Array.isArray(parsed.recentFiles)
        ? parsed.recentFiles
            .filter((r) => r && typeof r.name === 'string' && typeof r.path === 'string')
            .slice(0, 8)
        : [],
    };
  } catch {
    return null;
  }
}

function loadLocalUserSettings(): UserSettings {
  try {
    if (typeof localStorage === 'undefined') return DEFAULT_USER_SETTINGS;
    return parseUserSettings(localStorage.getItem(SETTINGS_STORAGE_KEY)) ?? DEFAULT_USER_SETTINGS;
  } catch {
    return DEFAULT_USER_SETTINGS;
  }
}

interface SavedSessionSnapshot {
  theme?: ThemeId;
  packId?: string;
  fileName?: string;
  params?: Partial<DspParams>;
  calibration?: Partial<CalibrationState>;
  selections?: SelectionRow[];
  ramLimitMb?: number;
  lastNativePath?: string | null;
}

function loadSavedSession(): SavedSessionSnapshot {
  try {
    if (typeof localStorage === 'undefined') return {};
    const raw = localStorage.getItem(SESSION_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as SavedSessionSnapshot;
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

export const App: React.FC = () => {
  const launchCfg = useMemo(() => parseUrlLaunchConfig(), []);
  const initialSettings = useMemo(() => loadLocalUserSettings(), []);
  const savedSession = useMemo(() => loadSavedSession(), []);

  const [userSettings, setUserSettings] = useState<UserSettings>(initialSettings);
  const [theme, setTheme] = useState<ThemeId>(
    launchCfg.theme ?? savedSession.theme ?? initialSettings.theme,
  );
  const [view, setView] = useState<ViewId>(
    launchCfg.welcome ? 'welcome' : launchCfg.view ?? (launchCfg.demo ? 'workspace' : 'welcome'),
  );
  const [submode, setSubmode] = useState<SubModeId>(launchCfg.submode ?? 'studio');
  const [hubTab, setHubTab] = useState<HubTabId>(launchCfg.hubtab ?? 1);
  const [tutorialPdf, setTutorialPdf] = useState('Tutorial.pdf');
  const [tutorialMode, setTutorialMode] = useState<'guide' | 'pdf'>('guide');

  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [selectionDrawerOpen, setSelectionDrawerOpen] = useState(false);
  const [diagDrawerOpen, setDiagDrawerOpen] = useState(false);
  const [fileMenuOpen, setFileMenuOpen] = useState(false);
  const [audioPopOpen, setAudioPopOpen] = useState(false);
  const [popoutMenuOpen, setPopoutMenuOpen] = useState(false);

  const [packId, setPackId] = useState(
    savedSession.packId ?? initialSettings.defaultRegionPack ?? REGIONAL_PRESET_PACKS[0].pack_id,
  );
  const [activeSpecies, setActiveSpecies] = useState<SpeciesPreset | null>(() => {
    const targetPackId =
      savedSession.packId ?? initialSettings.defaultRegionPack ?? REGIONAL_PRESET_PACKS[0].pack_id;
    const found = REGIONAL_PRESET_PACKS.find((p) => p.pack_id === targetPackId);
    return found?.presets[0] ?? REGIONAL_PRESET_PACKS[0].presets[0];
  });

  const [summary, setSummary] = useState<AudioSummary | null>(null);
  const [activeChannel, setActiveChannel] = useState(0);
  const [params, setParams] = useState<DspParams>(() => ({
    ...DEFAULT_DSP,
    colormap: initialSettings.defaultColormap,
    nfft: initialSettings.defaultNfft,
    winLen: initialSettings.defaultNfft,
    windowType: initialSettings.defaultWindow,
    overlapPct: initialSettings.defaultOverlapPct,
    welchMode: initialSettings.defaultWelchMode,
    playbackSpeed: initialSettings.defaultPlaybackSpeed,
    ...(savedSession.params ?? {}),
  }));
  const [calibration, setCalibration] = useState<CalibrationState>(() => ({
    ...DEFAULT_CAL,
    ...(savedSession.calibration ?? {}),
  }));
  const [calVersion, setCalVersion] = useState(0);
  const [hpssVersion, setHpssVersion] = useState(0);
  const [pcenParams, setPcenParams] = useState<PcenParams>(DEFAULT_PCEN);
  const [pcenVersion, setPcenVersion] = useState(0);
  const [activeTool, setActiveTool] = useState<WorkspaceTool>('select');
  const [freqMinHz, setFreqMinHz] = useState(0);
  const [freqMaxHz, setFreqMaxHz] = useState(24000);
  const [segmentationMask, setSegmentationMask] = useState<SegmentationScanResult | null>(null);
  const [goToOpen, setGoToOpen] = useState(false);
  const [goToInput, setGoToInput] = useState('');
  const [goToError, setGoToError] = useState<string | null>(null);
  const [tile, setTile] = useState<SpectrogramTile | null>(null);
  const [ltsaTile, setLtsaTile] = useState<SpectrogramTile | null>(null);
  const [ltsaTaveSec, setLtsaTaveSec] = useState<number | null>(null);
  const [waveform, setWaveform] = useState<WaveformData | null>(null);
  const [lastDetectorConfig, setLastDetectorConfig] = useState<{
    method: string;
    lowHz: number;
    highHz: number;
    snrDb: number;
  }>({ method: 'spice', lowHz: 10000, highHz: 47000, snrDb: 12 });

  // Per-submode independent { minDb, maxDb } ranges so PCEN / Cepstrogram never poison STFT / Glass-Box
  const dbBucketForSubmode = useCallback((sm: SubModeId): 'stft' | 'pcen' | 'cepstrogram' => {
    if (sm === 'pcen') return 'pcen';
    if (sm === 'cepstrogram') return 'cepstrogram';
    return 'stft';
  }, []);
  const submodeDbRangesRef = useRef<Record<'stft' | 'pcen' | 'cepstrogram', { minDb: number; maxDb: number }>>({
    stft: { minDb: params.minDb, maxDb: params.maxDb },
    pcen: { minDb: -95, maxDb: -5 },
    cepstrogram: { minDb: -50, maxDb: 0 },
  });
  const handleChangeSubmode = useCallback(
    (next: SubModeId) => {
      const curBucket = dbBucketForSubmode(submode);
      submodeDbRangesRef.current[curBucket] = {
        minDb: latestTileCtxRef.current.params.minDb,
        maxDb: latestTileCtxRef.current.params.maxDb,
      };
      const nextBucket = dbBucketForSubmode(next);
      const restored = submodeDbRangesRef.current[nextBucket];
      if (curBucket !== nextBucket && restored) {
        setParams((p) => ({ ...p, minDb: restored.minDb, maxDb: restored.maxDb }));
      }
      setSubmode(next);
    },
    [submode, dbBucketForSubmode],
  );
  const handleChangeParamsScoped = useCallback(
    (patch: Partial<DspParams>) => {
      setParams((p) => {
        const next = { ...p, ...patch };
        if (patch.minDb !== undefined || patch.maxDb !== undefined) {
          const bucket = dbBucketForSubmode(latestTileCtxRef.current.submode);
          submodeDbRangesRef.current[bucket] = { minDb: next.minDb, maxDb: next.maxDb };
        }
        return next;
      });
    },
    [dbBucketForSubmode],
  );
  const [viewStartSec, setViewStartSec] = useState(0);
  const [viewEndSec, setViewEndSec] = useState(6);
  const [playheadSec, setPlayheadSec] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [followPlayhead, setFollowPlayhead] = useState(initialSettings.defaultFollowPlayhead);
  const [detectorBusy, setDetectorBusy] = useState(false);
  const [activeProgress, setActiveProgress] = useState<ProgressEventPayload | null>(null);
  const [showOverlays, setShowOverlays] = useState(true);
  const [replaceDetections, setReplaceDetections] = useState(
    initialSettings.defaultReplaceDetections,
  );
  const [toastBanner, setToastBanner] = useState<{ kind: 'ok' | 'info' | 'warn'; text: string } | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const viewRangeRef = useRef({ start: 0, end: 6 });
  viewRangeRef.current = { start: viewStartSec, end: viewEndSec };
  const followPlayheadRef = useRef(followPlayhead);
  followPlayheadRef.current = followPlayhead;
  const summaryRef = useRef(summary);
  summaryRef.current = summary;

  // Selections with bounded Undo / Redo history (restored on reload ONLY when the same file loads)
  const [selections, setSelections] = useState<SelectionRow[]>([]);
  const [undoStack, setUndoStack] = useState<SelectionRow[][]>([]);
  const [redoStack, setRedoStack] = useState<SelectionRow[][]>([]);
  const [selectedRowId, setSelectedRowId] = useState<string | null>(null);
  const [hits, setHits] = useState<DetectorHit[]>([]);
  const [densityHistogram, setDensityHistogram] = useState<number[] | undefined>(undefined);
  const [lastTelemetry, setLastTelemetry] = useState<DetectorTelemetryBundle | null>(null);
  const [lastDiagnosticNote, setLastDiagnosticNote] = useState<string | null>(null);
  const [groundTruth, setGroundTruth] = useState<GroundTruthEvent[]>([]);
  const [syntheticSceneMeta, setSyntheticSceneMeta] = useState<SyntheticSceneMeta | null>(null);
  const [microscopeTarget, setMicroscopeTarget] = useState<MicroscopeTarget | null>(null);

  // Strict 1-in-flight tile coalescer & lock-free scrubbing refs
  interface TileFetchRequest {
    gen: number;
    summaryId: string;
    channel: number;
    viewStartSec: number;
    viewEndSec: number;
    params: DspParams;
    dspMode: 'stft' | 'ltsa' | 'wavelet' | 'cepstrogram' | 'mel' | 'pcen';
    submode: SubModeId;
    interactive: boolean;
    paramsKey: string;
  }
  const tileRef = useRef<SpectrogramTile | null>(null);
  tileRef.current = tile;
  const ltsaTileRef = useRef<SpectrogramTile | null>(null);
  ltsaTileRef.current = ltsaTile;
  const tileParamsKeyRef = useRef<string | null>(null);
  const isScrubbingRef = useRef(false);
  const lastNavMsRef = useRef(0);
  const lastInteractiveDispatchRef = useRef(0);
  const interactiveCooldownTimerRef = useRef<number | null>(null);
  const tileInFlightRef = useRef(false);
  const tileGenRef = useRef(0);
  const pendingTileReqRef = useRef<TileFetchRequest | null>(null);
  const settledTimerRef = useRef<number | null>(null);
  const latestTileCtxRef = useRef<{
    summary: AudioSummary | null;
    channel: number;
    viewStartSec: number;
    viewEndSec: number;
    params: DspParams;
    submode: SubModeId;
    paramsKey: string;
  }>({
    summary: null,
    channel: 0,
    viewStartSec: 0,
    viewEndSec: 6,
    params,
    submode,
    paramsKey: '',
  });
  const resolveDspMode = useCallback(
    (sm: SubModeId): TileFetchRequest['dspMode'] =>
      sm === 'ltsa'
        ? 'ltsa'
        : sm === 'wavelet'
          ? 'wavelet'
          : sm === 'cepstrogram'
            ? 'cepstrogram'
            : sm === 'mel'
              ? 'mel'
              : sm === 'pcen'
                ? 'pcen'
                : 'stft',
    [],
  );
  const currentTileParamsKey = useMemo(() => {
    const dspMode = resolveDspMode(submode);
    return [
      summary?.id ?? '',
      activeChannel,
      dspMode,
      submode,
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
      hpssVersion,
      calVersion,
      pcenVersion,
    ].join('|');
  }, [
    summary?.id,
    activeChannel,
    submode,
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
    hpssVersion,
    calVersion,
    pcenVersion,
    resolveDspMode,
  ]);
  latestTileCtxRef.current = {
    summary,
    channel: activeChannel,
    viewStartSec,
    viewEndSec,
    params,
    submode,
    paramsKey: currentTileParamsKey,
  };

  // C7: Compute global waveform peak from summary for visually consistent zoomed amplitude
  const globalWaveformPeak = useMemo(() => {
    if (!summary) return undefined;
    let peak = 0.05;
    if (summary.waveformMax) {
      for (let i = 0; i < summary.waveformMax.length; i++) {
        const a = Math.abs(summary.waveformMax[i]);
        if (a > peak) peak = a;
      }
    }
    if (summary.waveformMin) {
      for (let i = 0; i < summary.waveformMin.length; i++) {
        const a = Math.abs(summary.waveformMin[i]);
        if (a > peak) peak = a;
      }
    }
    return peak;
  }, [summary]);

  const [selfTest, setSelfTest] = useState<SelfTestReport | null>(null);
  const [ramLimitMb, setRamLimitMb] = useState(
    savedSession.ramLimitMb ?? initialSettings.ramLimitMb ?? 4096,
  );
  const [lastNativePath, setLastNativePath] = useState<string | null>(savedSession.lastNativePath ?? null);
  const [telemetry, setTelemetry] = useState<TelemetryState>({
    dspMs: 0,
    cacheUsedMb: 0,
    cacheLimitMb: savedSession.ramLimitMb ?? initialSettings.ramLimitMb ?? 4096,
    audioCacheMb: 0,
    specCacheMb: 0,
    systemRamMb: 0,
    engineMode: sonicBackend.engineMode,
    fps: 120,
  });
  const [diagnostics, setDiagnostics] = useState<DiagnosticEntry[]>([
    {
      id: 'init-1',
      ts: new Date().toLocaleTimeString(),
      level: 'info',
      source: 'Core',
      message: `Soniclet v1.0.0 initialized (${sonicBackend.engineMode.toUpperCase()} backend, WebGL2 R32F guardrail active).`,
    },
  ]);
  const [errorBanner, setErrorBanner] = useState<{ source: string; message: string } | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const workspaceInputRef = useRef<HTMLInputElement | null>(null);
  const autoRangeFileIdRef = useRef<string | null>(null);
  const ltsaCacheKeyRef = useRef<string | null>(null);

  const logDiag = useCallback(
    (message: string, level: DiagnosticEntry['level'] = 'info', source = 'Studio') => {
      setDiagnostics((prev) => [
        {
          id: `d-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          ts: new Date().toLocaleTimeString(),
          level,
          source,
          message,
        },
        ...prev.slice(0, 149),
      ]);
    },
    [],
  );

  const showToast = useCallback((text: string, kind: 'ok' | 'info' | 'warn' = 'info') => {
    setToastBanner({ kind, text });
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToastBanner(null), 6500);
  }, []);

  const persistUserSettings = useCallback((next: UserSettings) => {
    const json = JSON.stringify(next, null, 2);
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(SETTINGS_STORAGE_KEY, json);
      }
    } catch {
      // Ignore storage quota errors in private browsing
    }
    void sonicBackend.saveUserSettingsFile(json);
  }, []);

  const recordRecentFile = useCallback(
    (path: string, name: string) => {
      if (!name) return;
      const entry: RecentFileEntry = {
        path: path || name,
        name,
        openedAt: new Date().toISOString(),
      };
      setUserSettings((prev) => {
        const filtered = prev.recentFiles.filter(
          (r) => !(r.path === entry.path && r.name === entry.name),
        );
        const next: UserSettings = {
          ...prev,
          recentFiles: [entry, ...filtered].slice(0, 8),
        };
        persistUserSettings(next);
        return next;
      });
    },
    [persistUserSettings],
  );

  const handleClearRecentFiles = useCallback(() => {
    setUserSettings((prev) => {
      const next: UserSettings = { ...prev, recentFiles: [] };
      persistUserSettings(next);
      return next;
    });
    showToast('Cleared recent files list.', 'info');
  }, [persistUserSettings, showToast]);

  const refreshTelemetry = useCallback(async () => {
    const snap = await sonicBackend.getTelemetry();
    if (snap) {
      setTelemetry((t) => ({
        ...t,
        cacheUsedMb: Number((snap.cache_used_mb ?? 0).toFixed(1)),
        cacheLimitMb: snap.total_budget_mb ?? t.cacheLimitMb,
        audioCacheMb:
          typeof snap.audio_cache_mb === 'number'
            ? Number(snap.audio_cache_mb.toFixed(1))
            : t.audioCacheMb,
        specCacheMb:
          typeof snap.spec_cache_mb === 'number'
            ? Number(snap.spec_cache_mb.toFixed(1))
            : t.specCacheMb,
        systemRamMb: snap.system_ram_mb ?? t.systemRamMb,
      }));
    }
  }, []);

  const skipNextSessionSaveRef = useRef(false);

  // Auto-persist session state across reloads (debounced 400 ms so 20k detections never stall UI)
  useEffect(() => {
    if (skipNextSessionSaveRef.current) {
      skipNextSessionSaveRef.current = false;
      return;
    }
    if (!userSettings.autoSaveSession) return;
    const timer = window.setTimeout(() => {
      try {
        if (typeof localStorage === 'undefined') return;
        let persistedSelections = selections;
        if (selections.length > 2000) {
          const step = selections.length / 2000;
          persistedSelections = Array.from(
            { length: 2000 },
            (_, i) => selections[Math.min(selections.length - 1, Math.floor(i * step))],
          );
        }
        const snap: SavedSessionSnapshot = {
          theme,
          packId,
          fileName: summary?.name,
          params,
          calibration: { ...calibration, tfText: null },
          selections: persistedSelections,
          ramLimitMb,
          lastNativePath,
        };
        localStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(snap));
      } catch {
        // Storage quota exceeded in private browsing; ignore without crashing
      }
    }, 400);
    return () => window.clearTimeout(timer);
  }, [
    userSettings.autoSaveSession,
    theme,
    packId,
    summary?.name,
    params,
    calibration,
    selections,
    ramLimitMb,
    lastNativePath,
  ]);

  // Sync theme to <html data-theme="...">
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  // Wire SonicBackend error reporting to Diagnostics Console + visible dismissible error banner
  useEffect(() => {
    sonicBackend.onError = (source, message) => {
      logDiag(message, 'error', source);
      setErrorBanner({ source, message });
    };
    return () => {
      sonicBackend.onError = undefined;
    };
  }, [logDiag]);

  // Multi-monitor Pop-Out live sync via BroadcastChannel
  useEffect(() => {
    if (typeof BroadcastChannel === 'undefined') return;
    const ch = new BroadcastChannel('soniclet-sync-v1');
    if (launchCfg.popout) {
      ch.onmessage = (ev: MessageEvent<PopoutSyncPayload>) => {
        const d = ev.data;
        if (!d) return;
        setTheme(d.theme);
        setParams(d.params);
        setCalibration(d.calibration);
        setSelections(d.selections);
        setActiveChannel(d.channel);
        setViewStartSec(d.viewStartSec);
        setViewEndSec(d.viewEndSec);
        if (d.summary) setSummary(d.summary);
      };
      ch.postMessage({ requestSync: true });
      return () => ch.close();
    }
    const syncedSelections =
      selections.length > 2000 ? selections.slice(0, 2000) : selections;
    ch.onmessage = (ev: MessageEvent<{ requestSync?: boolean }>) => {
      if (ev.data?.requestSync) {
        ch.postMessage({
          summary,
          viewStartSec,
          viewEndSec,
          channel: activeChannel,
          params,
          calibration,
          selections: syncedSelections,
          theme,
        } satisfies PopoutSyncPayload);
      }
    };
    ch.postMessage({
      summary,
      viewStartSec,
      viewEndSec,
      channel: activeChannel,
      params,
      calibration,
      selections: syncedSelections,
      theme,
    } satisfies PopoutSyncPayload);
    return () => ch.close();
  }, [launchCfg.popout, summary, viewStartSec, viewEndSec, activeChannel, params, calibration, selections, theme]);

  // Auto-hide Context Inspector on wide views (Flowchart, Proof Hub, Tutorial, Welcome)
  const effectiveInspectorOpen =
    inspectorOpen &&
    view !== 'welcome' &&
    view !== 'flowchart' &&
    view !== 'proof' &&
    view !== 'tutorial' &&
    !launchCfg.popout;

  const activePack = useMemo(
    () => REGIONAL_PRESET_PACKS.find((p) => p.pack_id === packId) ?? REGIONAL_PRESET_PACKS[0],
    [packId],
  );

  const pushSelectionHistory = useCallback(
    (next: SelectionRow[]) => {
      // Bound undo stack memory cleanly so 50k+ click sessions never OOM
      if (selections.length <= 5000) {
        setUndoStack((u) => [...u.slice(-11), selections]);
      }
      setRedoStack([]);
      setSelections(next);
    },
    [selections],
  );

  const handleUndo = useCallback(() => {
    if (undoStack.length === 0) return;
    const prev = undoStack[undoStack.length - 1];
    setRedoStack((r) => [...r, selections]);
    setUndoStack((u) => u.slice(0, -1));
    setSelections(prev);
  }, [undoStack, selections]);

  const handleRedo = useCallback(() => {
    if (redoStack.length === 0) return;
    const next = redoStack[redoStack.length - 1];
    setUndoStack((u) => [...u, selections]);
    setRedoStack((r) => r.slice(0, -1));
    setSelections(next);
  }, [redoStack, selections]);

  const isFirstBootLoadRef = useRef(true);

  const applyLoadedSummary = useCallback(
    (s: AudioSummary, switchView = true, note?: string, isBootRestore = false) => {
      sonicBackend.stopPlayback();
      const keepBootSelections =
        isBootRestore &&
        isFirstBootLoadRef.current &&
        Boolean(savedSession.fileName) &&
        savedSession.fileName === s.name &&
        Array.isArray(savedSession.selections) &&
        savedSession.selections.length > 0;
      isFirstBootLoadRef.current = false;
      if (keepBootSelections) {
        setSelections(savedSession.selections ?? []);
      } else {
        setSelections([]);
      }
      setUndoStack([]);
      setRedoStack([]);
      setSelectedRowId(null);
      setLastDiagnosticNote(null);
      setSummary(s);
      setActiveChannel(0);
      const initialEnd = Math.min(s.durationSec, 30.0);
      setViewStartSec(0);
      setViewEndSec(Math.max(0.05, initialEnd));
      setFreqMinHz(0);
      setFreqMaxHz(Math.max(100, s.sampleRateHz * 0.5));
      setSegmentationMask(null);
      setPlayheadSec(0);
      setIsPlaying(false);
      setIsPaused(false);
      setHits([]);
      setDensityHistogram(undefined);
      setLastTelemetry(null);
      setGroundTruth([]);
      setSyntheticSceneMeta(null);
      setMicroscopeTarget(null);
      setLtsaTile(null);
      ltsaTileRef.current = null;
      ltsaCacheKeyRef.current = null;
      tileRef.current = null;
      tileParamsKeyRef.current = null;
      autoRangeFileIdRef.current = s.id;
      tileGenRef.current++;
      pendingTileReqRef.current = null;
      if (settledTimerRef.current !== null) {
        window.clearTimeout(settledTimerRef.current);
        settledTimerRef.current = null;
      }
      if (interactiveCooldownTimerRef.current !== null) {
        window.clearTimeout(interactiveCooldownTimerRef.current);
        interactiveCooldownTimerRef.current = null;
      }
      setErrorBanner(null);
      if (switchView) setView('workspace');
      logDiag(
        note ??
          `Loaded ${s.name} (${s.format}, ${s.sampleRateHz} Hz, ${s.channels}ch, ${s.durationSec.toFixed(2)}s${s.sampleRepr ? `, ${s.sampleRepr}` : ''})`,
      );
    },
    [logDiag],
  );

  const handleCloseFile = useCallback(async () => {
    sonicBackend.stopPlayback();
    await sonicBackend.closeAudio();
    isFirstBootLoadRef.current = false;
    setSummary(null);
    setActiveChannel(0);
    setTile(null);
    tileRef.current = null;
    tileParamsKeyRef.current = null;
    setLtsaTile(null);
    ltsaTileRef.current = null;
    ltsaCacheKeyRef.current = null;
    setSegmentationMask(null);
    setFreqMinHz(0);
    setFreqMaxHz(24000);
    setWaveform(null);
    setSelections([]);
    setUndoStack([]);
    setRedoStack([]);
    setSelectedRowId(null);
    setHits([]);
    setDensityHistogram(undefined);
    setLastTelemetry(null);
    setGroundTruth([]);
    setSyntheticSceneMeta(null);
    setMicroscopeTarget(null);
    tileGenRef.current++;
    pendingTileReqRef.current = null;
    if (settledTimerRef.current !== null) {
      window.clearTimeout(settledTimerRef.current);
      settledTimerRef.current = null;
    }
    if (interactiveCooldownTimerRef.current !== null) {
      window.clearTimeout(interactiveCooldownTimerRef.current);
      interactiveCooldownTimerRef.current = null;
    }
    setIsPlaying(false);
    setIsPaused(false);
    setPlayheadSec(0);
    setView('welcome');
    logDiag('Closed active recording and freed audio/tile caches.');
  }, [logDiag]);

  const handleLoadDemo = useCallback(
    async (demoIndex: 1 | 2 | 3, switchView = true, isBootRestore = false) => {
      try {
        const s = await sonicBackend.loadDemoClip(demoIndex);
        recordRecentFile(s.path, s.name);
        applyLoadedSummary(
          s,
          switchView,
          `Loaded demo clip #${demoIndex}: ${s.name} (${s.sampleRateHz} Hz, ${s.channels}ch, ${s.durationSec.toFixed(2)}s)`,
          isBootRestore,
        );
      } catch (err) {
        logDiag(`Demo load failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'Demo');
      }
    },
    [applyLoadedSummary, recordRecentFile, logDiag],
  );

  const handleOpenLocalFile = useCallback(
    async (file: File) => {
      try {
        const s = await sonicBackend.loadLocalFile(file);
        recordRecentFile(file.name, s.name);
        applyLoadedSummary(s, true);
      } catch (err) {
        logDiag(`Local file load failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'IO');
      }
    },
    [applyLoadedSummary, recordRecentFile, logDiag],
  );

  const handleOpenAudioPath = useCallback(
    async (path: string) => {
      try {
        const s = await sonicBackend.openAudioPath(path);
        setLastNativePath(path);
        recordRecentFile(path, s.name);
        applyLoadedSummary(s, true, `Opened native file: ${s.name} (${s.sampleRateHz} Hz, ${s.durationSec.toFixed(2)}s)`);
      } catch (err) {
        logDiag(`Native file load failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'IO');
      }
    },
    [applyLoadedSummary, recordRecentFile, logDiag],
  );

  const handleOpenNativeDialog = useCallback(async () => {
    try {
      const s = await sonicBackend.openNativeFileDialog();
      if (s) {
        if (s.path) setLastNativePath(s.path);
        recordRecentFile(s.path, s.name);
        applyLoadedSummary(s, true, `Opened native file: ${s.name} (${s.sampleRateHz} Hz, ${s.durationSec.toFixed(2)}s)`);
      }
    } catch (err) {
      logDiag(`File dialog failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'IO');
    }
  }, [applyLoadedSummary, recordRecentFile, logDiag]);

  const handleOpenRecentFile = useCallback(
    (entry: RecentFileEntry) => {
      const demo = DEMO_CLIPS.find((c) => c.url === entry.path || c.fileName === entry.name);
      if (demo) {
        void handleLoadDemo(demo.index);
        return;
      }
      if (sonicBackend.isTauri && entry.path) {
        void handleOpenAudioPath(entry.path);
        return;
      }
      showToast(`Select "${entry.name}" in the file picker to reopen in browser mode.`, 'info');
      fileInputRef.current?.click();
    },
    [handleLoadDemo, handleOpenAudioPath, showToast],
  );

  const triggerOpenFile = useCallback(() => {
    if (sonicBackend.isTauri) {
      void handleOpenNativeDialog();
    } else {
      fileInputRef.current?.click();
    }
  }, [handleOpenNativeDialog]);

  const handleChangeCalibration = useCallback(
    (patch: Partial<CalibrationState>) => {
      setCalibration((prev) => {
        const next: CalibrationState = {
          ...prev,
          ...patch,
          standard:
            patch.enabled === false
              ? 'Uncalibrated (dBFS)'
              : patch.standard ?? (prev.tfFileName ? 'Triton .tf' : 'ISO 18405:2017'),
        };
        void sonicBackend
          .setCalibration(next)
          .then(() => {
            if (summary?.id) autoRangeFileIdRef.current = summary.id;
            setCalVersion((v) => v + 1);
            logDiag(
              next.enabled
                ? `Calibration applied: ${next.standard} (Sens ${next.hydrophoneSensDb} dB, Gain ${next.preampGainDb} dB, V_pk ${next.vPeakFullScale} V)`
                : 'Calibration set to Uncalibrated (dBFS)',
              'info',
              'Metrology',
            );
          })
          .catch((err) => {
            logDiag(`Calibration update failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'Metrology');
          });
        return next;
      });
    },
    [logDiag, summary?.id],
  );

  const handleLoadTfFile = useCallback(
    (name: string, text: string) => {
      void sonicBackend
        .loadTfFile(name, text)
        .then((info) => {
          setCalibration((prev) => ({
            ...prev,
            enabled: true,
            tfFileName: name,
            tfText: text,
            standard: 'Triton .tf',
          }));
          if (summary?.id) autoRangeFileIdRef.current = summary.id;
          setCalVersion((v) => v + 1);
          logDiag(
            `Loaded Triton .tf '${name}' (${info.pointCount} pts, ${info.minHz.toFixed(0)}–${info.maxHz.toFixed(0)} Hz)`,
            'info',
            'Metrology',
          );
        })
        .catch((err) => {
          logDiag(`Failed to parse .tf '${name}': ${err instanceof Error ? err.message : String(err)}`, 'error', 'Metrology');
        });
    },
    [logDiag, summary?.id],
  );

  const handleClearTfFile = useCallback(() => {
    void sonicBackend
      .clearCalibration()
      .then(() => {
        setCalibration(DEFAULT_CAL);
        if (summary?.id) autoRangeFileIdRef.current = summary.id;
        setCalVersion((v) => v + 1);
        logDiag('Unloaded calibration curve; reverted to Uncalibrated (dBFS)', 'info', 'Metrology');
      })
      .catch((err) => {
        logDiag(`Clear calibration failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'Metrology');
      });
  }, [logDiag, summary?.id]);

  const handleChangeHpssMode = useCallback(
    (mode: HpssMode) => {
      setParams((p) => ({ ...p, hpssMode: mode }));
      void sonicBackend
        .setHpssMode(mode)
        .then(() => {
          setHpssVersion((v) => v + 1);
          logDiag(`HPSS separation mode set to ${mode.toUpperCase()}`, 'info', 'DSP');
        })
        .catch((err) => {
          logDiag(`HPSS mode update failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'DSP');
        });
    },
    [logDiag],
  );

  const handleChangePcenParams = useCallback(
    (patch: Partial<PcenParams>) => {
      setPcenParams((prev) => {
        const next: PcenParams = { ...prev, ...patch };
        void sonicBackend
          .setPcenParams(next.timeConstantSec, next.gain, next.bias, next.power)
          .then(() => {
            setPcenVersion((v) => v + 1);
          })
          .catch((err) => {
            logDiag(`PCEN params update failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'DSP');
          });
        return next;
      });
    },
    [logDiag, summary?.id],
  );

  const handleAutoDb = useCallback(() => {
    const dur = summary?.durationSec ?? 0;
    const useFullLtsa =
      submode === 'ltsa' && dur > 0 && viewEndSec - viewStartSec >= dur * 0.92 && ltsaTile;
    const activeTile = useFullLtsa ? ltsaTile : (tileRef.current ?? ltsaTile);
    if (!activeTile) return;
    const fSpan = Math.max(1, activeTile.fMax - activeTile.fMin);
    const fMinN = (freqMinHz - activeTile.fMin) / fSpan;
    const fMaxN = (freqMaxHz - activeTile.fMin) / fSpan;
    const tSpan = Math.max(1e-6, activeTile.tEnd - activeTile.tStart);
    const tMinN = Math.max(0, Math.min(0.999, (viewStartSec - activeTile.tStart) / tSpan));
    const tMaxN = Math.max(tMinN + 0.001, Math.min(1, (viewEndSec - activeTile.tStart) / tSpan));
    const { minDb, maxDb } = computeAutoDbRange(activeTile, fMinN, fMaxN, tMinN, tMaxN);
    const bucket = dbBucketForSubmode(submode);
    submodeDbRangesRef.current[bucket] = { minDb, maxDb };
    setParams((p) => ({ ...p, minDb, maxDb }));
    showToast(`Auto-dB calibrated: ${minDb} to ${maxDb} dB`, 'info');
  }, [submode, summary?.durationSec, viewStartSec, viewEndSec, ltsaTile, freqMinHz, freqMaxHz, showToast, dbBucketForSubmode]);

  const handleChangeRamLimitMb = useCallback(
    (mb: number) => {
      setRamLimitMb(mb);
      setUserSettings((prev) => {
        if (prev.ramLimitMb === mb) return prev;
        const next = { ...prev, ramLimitMb: mb };
        persistUserSettings(next);
        return next;
      });
      void sonicBackend.setMemoryBudget(mb).then((snap) => {
        if (snap) {
          setTelemetry((t) => ({
            ...t,
            cacheUsedMb: Number((snap.cache_used_mb ?? 0).toFixed(1)),
            cacheLimitMb: snap.total_budget_mb ?? mb,
            audioCacheMb:
              typeof snap.audio_cache_mb === 'number'
                ? Number(snap.audio_cache_mb.toFixed(1))
                : t.audioCacheMb,
            specCacheMb:
              typeof snap.spec_cache_mb === 'number'
                ? Number(snap.spec_cache_mb.toFixed(1))
                : t.specCacheMb,
            systemRamMb: snap.system_ram_mb ?? t.systemRamMb,
          }));
        }
        logDiag(`LRU cache budget updated to ${mb} MB`, 'info', 'Memory');
      });
    },
    [persistUserSettings, logDiag],
  );

  const handleSaveSettings = useCallback(
    (next: UserSettings) => {
      setUserSettings(next);
      persistUserSettings(next);
      setTheme(next.theme);
      setPackId(next.defaultRegionPack);
      const foundPack = REGIONAL_PRESET_PACKS.find((p) => p.pack_id === next.defaultRegionPack);
      if (foundPack?.presets[0]) setActiveSpecies(foundPack.presets[0]);
      setReplaceDetections(next.defaultReplaceDetections);
      setFollowPlayhead(next.defaultFollowPlayhead);
      setParams((p) => ({
        ...p,
        colormap: next.defaultColormap,
        nfft: next.defaultNfft,
        winLen: next.defaultNfft,
        windowType: next.defaultWindow,
        overlapPct: next.defaultOverlapPct,
        welchMode: next.defaultWelchMode,
        playbackSpeed: next.defaultPlaybackSpeed,
      }));
      if (next.ramLimitMb !== ramLimitMb) {
        handleChangeRamLimitMb(next.ramLimitMb);
      }
      logDiag('Saved user settings and applied studio defaults.', 'info', 'Settings');
    },
    [persistUserSettings, ramLimitMb, handleChangeRamLimitMb, logDiag],
  );

  const handleClearCaches = useCallback(async (): Promise<ClearCacheResult> => {
    const res = await sonicBackend.clearCaches();
    await refreshTelemetry();
    logDiag(
      `Cleared caches: ${res.totalFreedMb.toFixed(1)} MB freed (Audio ${res.freedAudioMb.toFixed(1)} MB, FFT ${res.freedSpecMb.toFixed(1)} MB).`,
      'info',
      'Memory',
    );
    return res;
  }, [refreshTelemetry, logDiag]);

  const handleClearSavedSession = useCallback(() => {
    skipNextSessionSaveRef.current = true;
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.removeItem(SESSION_STORAGE_KEY);
        localStorage.removeItem(FLOWCHART_STORAGE_KEY);
      }
    } catch {
      // ignore
    }
    logDiag('Cleared saved session and flowchart cache (settings preserved).', 'info', 'Storage');
  }, [logDiag]);

  const handleClearCrashAndConsoleLogs = useCallback(async () => {
    const res = await sonicBackend.clearCrashLogs();
    setDiagnostics([]);
    return res;
  }, []);

  const handleResetDefaults = useCallback(() => {
    const nextSettings: UserSettings = {
      ...DEFAULT_USER_SETTINGS,
      recentFiles: userSettings.recentFiles,
    };
    setUserSettings(nextSettings);
    persistUserSettings(nextSettings);
    setTheme('obsidian');
    setPackId(DEFAULT_USER_SETTINGS.defaultRegionPack);
    setActiveSpecies(REGIONAL_PRESET_PACKS[0].presets[0]);
    setReplaceDetections(DEFAULT_USER_SETTINGS.defaultReplaceDetections);
    setFollowPlayhead(DEFAULT_USER_SETTINGS.defaultFollowPlayhead);
    setParams(DEFAULT_DSP);
    setCalibration(DEFAULT_CAL);
    handleChangeRamLimitMb(4096);
    void sonicBackend.clearCalibration().then(() => setCalVersion((v) => v + 1));
    logDiag('Reset all Studio Settings (Theme, DSP, Calibration, RAM Budget) to defaults.', 'info', 'Settings');
  }, [userSettings.recentFiles, persistUserSettings, handleChangeRamLimitMb, logDiag]);

  const handleFactoryReset = useCallback(async () => {
    try {
      await sonicBackend.clearCaches();
    } catch {
      // continue factory reset even if backend cache clear is unavailable
    }
    try {
      await sonicBackend.clearCrashLogs();
    } catch {
      // continue
    }
    skipNextSessionSaveRef.current = true;
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.removeItem(SESSION_STORAGE_KEY);
        localStorage.removeItem(FLOWCHART_STORAGE_KEY);
        localStorage.removeItem(SETTINGS_STORAGE_KEY);
      }
    } catch {
      // ignore
    }
    setUserSettings(DEFAULT_USER_SETTINGS);
    persistUserSettings(DEFAULT_USER_SETTINGS);
    setTheme(DEFAULT_USER_SETTINGS.theme);
    setPackId(DEFAULT_USER_SETTINGS.defaultRegionPack);
    setActiveSpecies(REGIONAL_PRESET_PACKS[0].presets[0]);
    setReplaceDetections(DEFAULT_USER_SETTINGS.defaultReplaceDetections);
    setFollowPlayhead(DEFAULT_USER_SETTINGS.defaultFollowPlayhead);
    setParams(DEFAULT_DSP);
    setCalibration(DEFAULT_CAL);
    setSelections([]);
    setUndoStack([]);
    setRedoStack([]);
    setSelectedRowId(null);
    setHits([]);
    setDensityHistogram(undefined);
    setLastNativePath(null);
    handleChangeRamLimitMb(DEFAULT_USER_SETTINGS.ramLimitMb);
    void sonicBackend.clearCalibration().then(() => setCalVersion((v) => v + 1));
    await refreshTelemetry();
    logDiag('Factory reset completed: cleared caches, session, recent files, and settings.', 'warn', 'Settings');
  }, [persistUserSettings, handleChangeRamLimitMb, refreshTelemetry, logDiag]);

  const handleRunSelfTest = useCallback(async () => {
    try {
      const report = await sonicBackend.runLiveSelfTest();
      setSelfTest(report);
      setView('proof');
      setHubTab(1);
      logDiag(`Live ${report.totalChecks}-Check Self-Test: ${report.totalPassed}/${report.totalChecks} PASS in ${report.totalDurationMs} ms`);
    } catch (err) {
      logDiag(`Self-test failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'SelfTest');
    }
  }, [logDiag]);

  // Wire Tauri v2 native OS drag-and-drop so dropped files stream zero-copy via open_audio_path
  useEffect(() => {
    if (!sonicBackend.isTauri) return;
    let unlisten: (() => void) | null = null;
    void (async () => {
      try {
        const { getCurrentWebview } = await import('@tauri-apps/api/webview');
        unlisten = await getCurrentWebview().onDragDropEvent((event) => {
          if (event.payload.type === 'drop' && event.payload.paths.length > 0) {
            void handleOpenAudioPath(event.payload.paths[0]);
          }
        });
      } catch (err) {
        logDiag(
          `Native drag-and-drop hook unavailable: ${err instanceof Error ? err.message : String(err)}`,
          'warn',
          'Tauri',
        );
      }
    })();
    return () => {
      unlisten?.();
    };
  }, [handleOpenAudioPath, logDiag]);

  // Initial boot: initialize backend, load desktop settings file, honor URL query parameters
  useEffect(() => {
    void (async () => {
      await sonicBackend.init();
      setTelemetry((t) => ({ ...t, engineMode: sonicBackend.engineMode }));

      const desktopSettingsRaw = await sonicBackend.loadUserSettingsFile();
      const desktopSettings = parseUserSettings(desktopSettingsRaw);
      if (desktopSettings) {
        setUserSettings(desktopSettings);
        try {
          if (typeof localStorage !== 'undefined') {
            localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(desktopSettings, null, 2));
          }
        } catch {
          // ignore
        }
        if (!launchCfg.theme && !savedSession.theme) {
          setTheme(desktopSettings.theme);
        }
        if (!savedSession.packId) {
          setPackId(desktopSettings.defaultRegionPack);
          const foundPack = REGIONAL_PRESET_PACKS.find(
            (p) => p.pack_id === desktopSettings.defaultRegionPack,
          );
          if (foundPack?.presets[0]) setActiveSpecies(foundPack.presets[0]);
        }
        if (!savedSession.params) {
          setParams((p) => ({
            ...p,
            colormap: desktopSettings.defaultColormap,
            nfft: desktopSettings.defaultNfft,
            winLen: desktopSettings.defaultNfft,
            windowType: desktopSettings.defaultWindow,
            overlapPct: desktopSettings.defaultOverlapPct,
            welchMode: desktopSettings.defaultWelchMode,
            playbackSpeed: desktopSettings.defaultPlaybackSpeed,
          }));
        }
        setReplaceDetections(desktopSettings.defaultReplaceDetections);
        setFollowPlayhead(desktopSettings.defaultFollowPlayhead);
        if (!savedSession.ramLimitMb) {
          setRamLimitMb(desktopSettings.ramLimitMb);
        }
        await sonicBackend.setMemoryBudget(
          savedSession.ramLimitMb ?? desktopSettings.ramLimitMb,
        );
      } else {
        await sonicBackend.setMemoryBudget(ramLimitMb);
      }
      await refreshTelemetry();

      if (launchCfg.demo) {
        await handleLoadDemo(launchCfg.demo, !launchCfg.view, true);
      } else if (!launchCfg.welcome && launchCfg.view && launchCfg.view !== 'welcome' && !launchCfg.popout) {
        await handleLoadDemo(1, false, true);
      }
      if (launchCfg.autorun) {
        try {
          const rep = await sonicBackend.runLiveSelfTest();
          setSelfTest(rep);
        } catch (err) {
          logDiag(`Autorun self-test failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'SelfTest');
        }
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Dedicated cached full-file LTSA streaming effect (populates zero-blank-edge WebGL2 underlay on file load!)
  useEffect(() => {
    if (!summary) return;
    const cacheKey = `${summary.id}|${summary.name}|${activeChannel}|${params.nfft}|${calVersion}|${ltsaTaveSec ?? 'auto'}`;
    if (ltsaCacheKeyRef.current === cacheKey) return;

    const showLtsaProgress = submode === 'triton' || submode === 'ltsa';
    let cancelled = false;
    let delayTimer: number | null = null;

    const kickOff = () => {
      if (cancelled) return;
      if (showLtsaProgress) {
        setActiveProgress({
          op: 'ltsa',
          detector: 'Full-File LTSA',
          pct: 0,
          processed_sec: 0,
          total_sec: summary.durationSec,
          detections_so_far: 0,
          eta_sec: null,
          stage: 'Streaming LTSA…',
          done: false,
        });
      }

      void sonicBackend
        .computeFullLtsaStreaming(activeChannel, params.nfft, ltsaTaveSec ?? undefined, (ev) => {
          if (!cancelled && showLtsaProgress) setActiveProgress(ev);
        })
        .then((nextLtsa) => {
          if (cancelled) return;
          ltsaCacheKeyRef.current = cacheKey;
          setLtsaTile(nextLtsa);
        })
        .catch((err) => {
          if (!cancelled && showLtsaProgress) {
            logDiag(
              `Full-file LTSA failed: ${err instanceof Error ? err.message : String(err)}`,
              'error',
              'LTSA',
            );
          }
        })
        .finally(() => {
          if (!cancelled && showLtsaProgress) {
            setActiveProgress((prev) => (prev?.op === 'ltsa' ? null : prev));
          }
        });
    };

    if (showLtsaProgress) {
      kickOff();
    } else {
      delayTimer = window.setTimeout(kickOff, 180);
    }

    return () => {
      cancelled = true;
      if (delayTimer !== null) window.clearTimeout(delayTimer);
      if (showLtsaProgress) {
        setActiveProgress((prev) => (prev?.op === 'ltsa' ? null : prev));
      }
    };
  }, [summary, activeChannel, params.nfft, calVersion, ltsaTaveSec, submode, logDiag]);

  // Strict 1-in-flight latest-wins tile coalescer with 2x buffered preload, 60 ms post-completion cooldown & 65 ms settled refresh
  const INTERACTIVE_COOLDOWN_MS = 60;

  const runTileRequest = useCallback(
    (req: TileFetchRequest) => {
      tileInFlightRef.current = true;
      if (req.interactive) {
        lastInteractiveDispatchRef.current = performance.now();
      } else if (interactiveCooldownTimerRef.current !== null) {
        window.clearTimeout(interactiveCooldownTimerRef.current);
        interactiveCooldownTimerRef.current = null;
      }

      // 2× Buffered Tile Preload on settled fetches when zoomed in (span < 85% duration)
      const dur = summaryRef.current?.durationSec ?? 0;
      const viewSpan = Math.max(0.05, req.viewEndSec - req.viewStartSec);
      const skipLtsaTile =
        req.submode === 'ltsa' && dur > 0 && viewSpan >= dur * 0.92 && ltsaTileRef.current !== null;
      const useBuffer = !req.interactive && !skipLtsaTile && dur > 0 && viewSpan < dur * 0.85;
      const fetchStart = useBuffer ? Math.max(0, req.viewStartSec - 0.5 * viewSpan) : req.viewStartSec;
      const fetchEnd = useBuffer ? Math.min(dur, req.viewEndSec + 0.5 * viewSpan) : req.viewEndSec;

      const jobs: [Promise<SpectrogramTile | null>, Promise<WaveformData>] = [
        skipLtsaTile
          ? Promise.resolve(null)
          : sonicBackend.computeSpectrogramTile(
              req.channel,
              fetchStart,
              fetchEnd,
              req.params,
              req.dspMode,
              req.interactive,
            ),
        sonicBackend.getWaveformAsync(req.channel, req.viewStartSec, req.viewEndSec, 1000),
      ];

      void Promise.all(jobs)
        .then(async ([nextTile, nextWaveform]) => {
          // Drop stale responses OR responses from a previous submode so rapid pans/tab switches never poison state
          if (
            req.gen < tileGenRef.current ||
            summaryRef.current?.id !== req.summaryId ||
            req.submode !== latestTileCtxRef.current.submode
          ) {
            return;
          }
          if (nextTile) {
            tileRef.current = nextTile;
            tileParamsKeyRef.current = req.paramsKey;
            setTile(nextTile);
          }
          setWaveform(nextWaveform);

          // Auto-calibrate minDb / maxDb from 5th and 99.5th percentiles once per newly loaded file (STFT bucket only!)
          if (autoRangeFileIdRef.current === req.summaryId && nextTile && nextTile.data.length > 0) {
            autoRangeFileIdRef.current = null;
            const { minDb, maxDb } = computeAutoDbRange(nextTile, 0, 1);
            const bucket = dbBucketForSubmode(req.submode);
            submodeDbRangesRef.current[bucket] = { minDb, maxDb };
            setParams((p) => ({ ...p, minDb, maxDb }));
          }

          if (nextTile) {
            setTelemetry((t) => ({ ...t, dspMs: Number(nextTile.computeMs.toFixed(1)) }));
          }

          // Only poll full backend telemetry on settled (non-interactive) fetches
          if (!req.interactive) {
            const snap = await sonicBackend.getTelemetry();
            if (req.gen >= tileGenRef.current && snap) {
              setTelemetry((t) => ({
                ...t,
                dspMs: nextTile ? Number(nextTile.computeMs.toFixed(1)) : t.dspMs,
                cacheUsedMb: Number((snap.cache_used_mb ?? 0).toFixed(1)),
                cacheLimitMb: snap.total_budget_mb ?? ramLimitMb,
                audioCacheMb:
                  typeof snap.audio_cache_mb === 'number'
                    ? Number(snap.audio_cache_mb.toFixed(1))
                    : t.audioCacheMb,
                specCacheMb:
                  typeof snap.spec_cache_mb === 'number'
                    ? Number(snap.spec_cache_mb.toFixed(1))
                    : t.specCacheMb,
                systemRamMb: snap.system_ram_mb ?? t.systemRamMb,
              }));
            }
          }
        })
        .catch((err) => {
          if (req.gen >= tileGenRef.current) {
            logDiag(
              `Tile compute failed: ${err instanceof Error ? err.message : String(err)}`,
              'error',
              'DSP',
            );
          }
        })
        .finally(() => {
          tileInFlightRef.current = false;
          if (req.interactive) {
            lastInteractiveDispatchRef.current = performance.now();
          }
          const pending = pendingTileReqRef.current;
          if (pending) {
            if (pending.interactive) {
              const elapsed = performance.now() - lastInteractiveDispatchRef.current;
              if (elapsed < INTERACTIVE_COOLDOWN_MS) {
                if (interactiveCooldownTimerRef.current === null) {
                  interactiveCooldownTimerRef.current = window.setTimeout(() => {
                    interactiveCooldownTimerRef.current = null;
                    if (tileInFlightRef.current) return;
                    const nextPending = pendingTileReqRef.current;
                    if (nextPending) {
                      pendingTileReqRef.current = null;
                      runTileRequest(nextPending);
                    }
                  }, Math.max(1, Math.ceil(INTERACTIVE_COOLDOWN_MS - elapsed)));
                }
                return;
              }
            }
            pendingTileReqRef.current = null;
            runTileRequest(pending);
            return;
          }
          if (req.interactive && !isScrubbingRef.current) {
            if (settledTimerRef.current !== null) {
              window.clearTimeout(settledTimerRef.current);
            }
            settledTimerRef.current = window.setTimeout(() => {
              settledTimerRef.current = null;
              const ctx = latestTileCtxRef.current;
              if (!ctx.summary || isScrubbingRef.current) return;
              if (interactiveCooldownTimerRef.current !== null) {
                window.clearTimeout(interactiveCooldownTimerRef.current);
                interactiveCooldownTimerRef.current = null;
              }
              const settledMode = resolveDspMode(ctx.submode);
              const settledReq: TileFetchRequest = {
                gen: ++tileGenRef.current,
                summaryId: ctx.summary.id,
                channel: ctx.channel,
                viewStartSec: ctx.viewStartSec,
                viewEndSec: ctx.viewEndSec,
                params: ctx.params,
                dspMode: settledMode,
                submode: ctx.submode,
                interactive: false,
                paramsKey: ctx.paramsKey,
              };
              if (tileInFlightRef.current) {
                pendingTileReqRef.current = settledReq;
              } else {
                runTileRequest(settledReq);
              }
            }, 65);
          }
        });
    },
    [ramLimitMb, logDiag, resolveDspMode],
  );

  const handleScrubbingChange = useCallback(
    (scrubbing: boolean) => {
      isScrubbingRef.current = scrubbing;
      if (!scrubbing) {
        if (settledTimerRef.current !== null) {
          window.clearTimeout(settledTimerRef.current);
          settledTimerRef.current = null;
        }
        if (interactiveCooldownTimerRef.current !== null) {
          window.clearTimeout(interactiveCooldownTimerRef.current);
          interactiveCooldownTimerRef.current = null;
        }
        pendingTileReqRef.current = null;
        const ctx = latestTileCtxRef.current;
        if (!ctx.summary) return;
        const cached = tileRef.current;
        const dur = ctx.summary.durationSec;
        const viewSpan = Math.max(0.05, ctx.viewEndSec - ctx.viewStartSec);
        const ltsaFullCovered =
          ctx.submode === 'ltsa' && dur > 0 && viewSpan >= dur * 0.92 && ltsaTileRef.current !== null;
        if (
          ltsaFullCovered ||
          (cached &&
            tileParamsKeyRef.current === ctx.paramsKey &&
            ctx.viewStartSec >= cached.tStart - 1e-4 &&
            ctx.viewEndSec <= cached.tEnd + 1e-4 &&
            cached.tEnd - cached.tStart <= viewSpan * 2.35)
        ) {
          // Already covered cleanly by the 2x buffered tile or full-file LTSA — 0 tile IPC needed!
          void sonicBackend
            .getWaveformAsync(ctx.channel, ctx.viewStartSec, ctx.viewEndSec, 1000)
            .then((wf) => setWaveform(wf))
            .catch(() => {});
          return;
        }
        const settledMode = resolveDspMode(ctx.submode);
        const settledReq: TileFetchRequest = {
          gen: ++tileGenRef.current,
          summaryId: ctx.summary.id,
          channel: ctx.channel,
          viewStartSec: ctx.viewStartSec,
          viewEndSec: ctx.viewEndSec,
          params: ctx.params,
          dspMode: settledMode,
          submode: ctx.submode,
          interactive: false,
          paramsKey: ctx.paramsKey,
        };
        if (tileInFlightRef.current) {
          pendingTileReqRef.current = settledReq;
        } else {
          runTileRequest(settledReq);
        }
      }
    },
    [runTileRequest, resolveDspMode],
  );

  // Enqueue viewport spectrogram tile & waveform via strict 1-in-flight coalescer + 2× buffered zero-IPC pan skip
  useEffect(() => {
    if (!summary) return;
    const dspMode = resolveDspMode(submode);

    // Zero-IPC 120 FPS Pan Skip: if viewport stays inside already-buffered [tile.tStart, tile.tEnd] with matching DSP & resolution, skip tile IPC!
    const cached = tileRef.current;
    const dur = summary.durationSec;
    const viewSpan = Math.max(0.05, viewEndSec - viewStartSec);
    const ltsaFullCovered =
      submode === 'ltsa' && dur > 0 && viewSpan >= dur * 0.92 && ltsaTileRef.current !== null;
    if (
      ltsaFullCovered ||
      (cached &&
        tileParamsKeyRef.current === currentTileParamsKey &&
        viewStartSec >= cached.tStart - 1e-4 &&
        viewEndSec <= cached.tEnd + 1e-4 &&
        cached.tEnd - cached.tStart <= viewSpan * 2.35)
    ) {
      if (!isScrubbingRef.current) {
        void sonicBackend
          .getWaveformAsync(activeChannel, viewStartSec, viewEndSec, 1000)
          .then((wf) => setWaveform(wf))
          .catch(() => {});
      }
      return;
    }

    const now = performance.now();
    const interactive = isScrubbingRef.current || now - lastNavMsRef.current < 120;
    lastNavMsRef.current = now;

    if (settledTimerRef.current !== null) {
      window.clearTimeout(settledTimerRef.current);
      settledTimerRef.current = null;
    }

    const req: TileFetchRequest = {
      gen: ++tileGenRef.current,
      summaryId: summary.id,
      channel: activeChannel,
      viewStartSec,
      viewEndSec,
      params: latestTileCtxRef.current.params,
      dspMode,
      submode,
      interactive,
      paramsKey: currentTileParamsKey,
    };

    if (!interactive) {
      if (interactiveCooldownTimerRef.current !== null) {
        window.clearTimeout(interactiveCooldownTimerRef.current);
        interactiveCooldownTimerRef.current = null;
      }
      if (tileInFlightRef.current) {
        pendingTileReqRef.current = req;
      } else {
        runTileRequest(req);
      }
      return;
    }

    // Active Minimap / Pan-Hand scrubbing: WebGL2 GPU UV shift + full-file LTSA underlay render every frame at 120 FPS;
    // coalesce onto a trailing 65 ms timer so rapid mousemove drags never stall the main thread on synchronous WASM FFTs.
    if (isScrubbingRef.current) {
      pendingTileReqRef.current = req;
      if (interactiveCooldownTimerRef.current !== null) {
        window.clearTimeout(interactiveCooldownTimerRef.current);
      }
      interactiveCooldownTimerRef.current = window.setTimeout(() => {
        interactiveCooldownTimerRef.current = null;
        if (tileInFlightRef.current) return;
        const nextPending = pendingTileReqRef.current;
        if (nextPending) {
          pendingTileReqRef.current = null;
          runTileRequest(nextPending);
        }
      }, 65);
      return;
    }

    const elapsed = now - lastInteractiveDispatchRef.current;
    if (tileInFlightRef.current || elapsed < INTERACTIVE_COOLDOWN_MS) {
      pendingTileReqRef.current = req;
      if (!tileInFlightRef.current && interactiveCooldownTimerRef.current === null) {
        interactiveCooldownTimerRef.current = window.setTimeout(() => {
          interactiveCooldownTimerRef.current = null;
          if (tileInFlightRef.current) return;
          const nextPending = pendingTileReqRef.current;
          if (nextPending) {
            pendingTileReqRef.current = null;
            runTileRequest(nextPending);
          }
        }, Math.max(1, Math.ceil(INTERACTIVE_COOLDOWN_MS - elapsed)));
      }
    } else {
      if (interactiveCooldownTimerRef.current !== null) {
        window.clearTimeout(interactiveCooldownTimerRef.current);
        interactiveCooldownTimerRef.current = null;
      }
      runTileRequest(req);
    }
  }, [
    summary,
    activeChannel,
    viewStartSec,
    viewEndSec,
    currentTileParamsKey,
    submode,
    runTileRequest,
    resolveDspMode,
  ]);

  // Playhead animation loop + Follow Playhead auto-paging (C8: paused while scrubbing)
  useEffect(() => {
    if (!isPlaying) return;
    let raf = 0;
    const tick = () => {
      const pos = sonicBackend.getPlayheadSec();
      if (pos === null) {
        setIsPlaying(false);
        return;
      }
      setPlayheadSec(pos);
      const curSummary = summaryRef.current;
      if (
        followPlayheadRef.current &&
        !isScrubbingRef.current &&
        curSummary &&
        curSummary.durationSec > 0
      ) {
        const { start: curStart, end: curEnd } = viewRangeRef.current;
        const span = Math.max(0.25, curEnd - curStart);
        const dur = curSummary.durationSec;
        if (pos >= curEnd - 0.05 * span && curEnd < dur - 0.01) {
          const nextStart = Math.max(0, Math.min(dur - span, pos - 0.05 * span));
          const nextEnd = Math.min(dur, nextStart + span);
          viewRangeRef.current = { start: nextStart, end: nextEnd };
          setViewStartSec(nextStart);
          setViewEndSec(nextEnd);
        } else if (pos < curStart) {
          const nextStart = Math.max(0, Math.min(dur - span, pos));
          const nextEnd = Math.min(dur, nextStart + span);
          viewRangeRef.current = { start: nextStart, end: nextEnd };
          setViewStartSec(nextStart);
          setViewEndSec(nextEnd);
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying]);

  // BUG-13: Live mid-playback volume + DSP/speed/bypass/channel/loop sync
  const activePlayEndSecRef = useRef<number | null>(null);
  const playbackDspKey = [
    params.bypassFilters ? 1 : 0,
    params.filterEnabled ? 1 : 0,
    params.filterLowHz,
    params.filterHighHz,
    params.shrimpVetoEnabled ? 1 : 0,
    params.denoiseEnabled ? 1 : 0,
    params.denoiseStrength,
    params.hpssMode ?? 'off',
    params.playbackSpeed,
    params.heterodyneEnabled ? 1 : 0,
    params.heterodyneHz,
    params.loopPlayback ? 1 : 0,
    activeChannel,
    hpssVersion,
  ].join('|');
  const lastAppliedPlayKeyRef = useRef(playbackDspKey);

  useEffect(() => {
    if (isPlaying) {
      sonicBackend.updatePlaybackVolume(params.volume);
    }
  }, [isPlaying, params.volume]);

  useEffect(() => {
    if (!isPlaying || !summary) {
      lastAppliedPlayKeyRef.current = playbackDspKey;
      return;
    }
    if (lastAppliedPlayKeyRef.current === playbackDspKey) return;
    lastAppliedPlayKeyRef.current = playbackDspKey;
    const curPos = sonicBackend.getPlayheadSec() ?? playheadSec;
    const targetEnd =
      activePlayEndSecRef.current !== null &&
      activePlayEndSecRef.current > curPos + 0.05 &&
      activePlayEndSecRef.current <= summary.durationSec
        ? activePlayEndSecRef.current
        : summary.durationSec;
    sonicBackend.startPlayback(
      curPos,
      targetEnd,
      activeChannel,
      params,
      params.loopPlayback,
      () => {
        setIsPlaying(false);
        setIsPaused(false);
      },
    );
  }, [isPlaying, summary, playbackDspKey, activeChannel, params, playheadSec]);

  const togglePlay = useCallback(() => {
    if (!summary) return;
    if (isPlaying) {
      const pos = sonicBackend.pausePlayback();
      setPlayheadSec(pos);
      setIsPlaying(false);
      setIsPaused(true);
    } else if (isPaused) {
      const targetEnd =
        activePlayEndSecRef.current !== null &&
        activePlayEndSecRef.current > playheadSec + 0.05 &&
        activePlayEndSecRef.current <= summary.durationSec
          ? activePlayEndSecRef.current
          : summary.durationSec;
      lastAppliedPlayKeyRef.current = playbackDspKey;
      sonicBackend.startPlayback(
        playheadSec,
        targetEnd,
        activeChannel,
        params,
        params.loopPlayback,
        () => {
          setIsPlaying(false);
          setIsPaused(false);
        },
      );
      setIsPlaying(true);
      setIsPaused(false);
    } else {
      const startAt =
        playheadSec >= summary.durationSec - 0.05 || playheadSec < 0
          ? viewStartSec
          : playheadSec;
      activePlayEndSecRef.current = summary.durationSec;
      lastAppliedPlayKeyRef.current = playbackDspKey;
      sonicBackend.startPlayback(
        startAt,
        summary.durationSec,
        activeChannel,
        params,
        params.loopPlayback,
        () => {
          setIsPlaying(false);
          setIsPaused(false);
        },
      );
      setIsPlaying(true);
      setIsPaused(false);
    }
  }, [summary, isPlaying, isPaused, playheadSec, viewStartSec, activeChannel, params, playbackDspKey]);

  const handlePlayRange = useCallback(
    (startSec: number, endSec: number, loop = false) => {
      if (!summary) return;
      activePlayEndSecRef.current = endSec;
      lastAppliedPlayKeyRef.current = playbackDspKey;
      setPlayheadSec(startSec);
      sonicBackend.startPlayback(
        startSec,
        endSec,
        activeChannel,
        params,
        loop,
        () => {
          setIsPlaying(false);
          setIsPaused(false);
        },
      );
      setIsPlaying(true);
      setIsPaused(false);
    },
    [summary, activeChannel, params, playbackDspKey],
  );

  const handleStop = useCallback(() => {
    sonicBackend.stopPlayback();
    activePlayEndSecRef.current = null;
    setIsPlaying(false);
    setIsPaused(false);
    setPlayheadSec(viewStartSec);
  }, [viewStartSec]);

  const handleApplySpecies = useCallback(
    (preset: SpeciesPreset) => {
      setActiveSpecies(preset);
      setParams((p) => ({
        ...p,
        nfft: preset.recommended_nfft,
        winLen: preset.recommended_nfft,
        filterEnabled: true,
        filterLowHz: preset.low_freq_hz,
        filterHighHz: Math.min((summary?.sampleRateHz ?? 48000) / 2, preset.high_freq_hz),
      }));
      logDiag(`Applied species preset: ${preset.common_name} (${preset.recommended_detector})`);
    },
    [summary, logDiag],
  );

  const handleRunDetector = useCallback(
    (
      detectorMethod?: string,
      snrDb = 6.0,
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
    ) => {
      if (!summary) {
        setErrorBanner({ source: 'Detector', message: 'Load an audio file before running a detector.' });
        return;
      }
      const det = detectorMethod ?? activeSpecies?.recommended_detector ?? 'WhistleMoan + ROCCA';
      const scope: DetectorScope =
        opts?.scope ?? (opts?.fullFile ? 'full' : userSettings.defaultScope);
      const fullFile = scope === 'full';
      const scanStart =
        scope === 'full'
          ? 0
          : scope === 'range'
            ? Math.max(0, Math.min(summary.durationSec, opts?.rangeStartSec ?? viewStartSec))
            : viewStartSec;
      const scanEnd =
        scope === 'full'
          ? summary.durationSec
          : scope === 'range'
            ? Math.max(scanStart + 0.1, Math.min(summary.durationSec, opts?.rangeEndSec ?? viewEndSec))
            : viewEndSec;
      const shouldReplace = opts?.replace ?? replaceDetections;

      setDetectorBusy(true);
      const nyqCfg = Math.max(50, summary.sampleRateHz * 0.5);
      setLastDetectorConfig({
        method: det,
        lowHz: opts?.lowHz ?? params.filterLowHz,
        highHz: opts?.highHz ?? Math.min(nyqCfg, params.filterHighHz),
        snrDb,
      });
      setActiveProgress({
        op: 'detector',
        detector: det,
        pct: 0,
        processed_sec: 0,
        total_sec: Math.max(0.1, scanEnd - scanStart),
        detections_so_far: 0,
        eta_sec: null,
        stage: 'Scanning…',
        done: false,
      });

      const effectiveParams =
        opts?.shrimpVetoOverride !== undefined
          ? { ...params, shrimpVetoEnabled: opts.shrimpVetoOverride }
          : params;

      void sonicBackend
        .runDetectorsAsync(det, activeChannel, scanStart, scanEnd, effectiveParams, snrDb, {
          lowHz: opts?.lowHz,
          highHz: opts?.highHz,
          fullFile,
          paramsJson: opts?.paramsJson,
          onProgress: (ev) => {
            setActiveProgress(ev);
          },
        })
        .then((res) => {
          setHits((prev) => (shouldReplace ? res.hits : [...prev, ...res.hits]));
          if (res.telemetry) {
            setLastTelemetry(res.telemetry);
            const sanityWarnings = res.telemetry.sanity_report?.warnings ?? [];
            for (const w of sanityWarnings) {
              logDiag(
                `[Sanity ${w.code}] ${w.title}: ${w.detail}`,
                w.severity === 'critical' ? 'error' : 'warn',
                'SanityGuard',
              );
            }
          } else if (shouldReplace) {
            setLastTelemetry(null);
          }
          if (res.densityHistogram && res.densityHistogram.length > 0) {
            setDensityHistogram(res.densityHistogram);
          } else if (shouldReplace) {
            setDensityHistogram(undefined);
          }
          const asRows: SelectionRow[] = res.hits.map((h) => ({
            id: h.id,
            beginTimeSec: Number(h.tStart.toFixed(3)),
            endTimeSec: Number(h.tEnd.toFixed(3)),
            lowFreqHz: Math.round(h.fLow),
            highFreqHz: Math.round(h.fHigh),
            peakFreqHz: Math.round(h.peakFreqHz ?? (h.fLow + h.fHigh) * 0.5),
            deltaTimeMs: Math.round((h.tEnd - h.tStart) * 1000),
            deltaFreqHz: Math.round(h.fHigh - h.fLow),
            snrDb: h.snrDb ?? 0,
            label: h.detector,
            species: h.label,
            status: 'unreviewed',
            confidence: h.score,
            source: 'detector',
            channel: activeChannel,
            notes: h.notes ?? '',
          }));

          const baseSelections = shouldReplace
            ? selections.filter((s) => s.source !== 'detector')
            : selections;
          if (asRows.length > 0 || (shouldReplace && baseSelections.length !== selections.length)) {
            pushSelectionHistory([...baseSelections, ...asRows]);
          }

          if (res.cancelled) {
            setLastDiagnosticNote(null);
            const msg = `Scan cancelled — kept ${res.hits.length.toLocaleString()} partial detections (${res.computeMs.toFixed(0)} ms)`;
            showToast(msg, 'info');
            logDiag(msg, 'warn', 'Detector');
          } else if (asRows.length > 0) {
            setLastDiagnosticNote(null);
            showToast(`${res.summary} (${res.computeMs.toFixed(1)} ms)`, 'ok');
            logDiag(`${res.summary} [${res.computeMs.toFixed(1)} ms]`, 'info', 'Detector');
          } else if (res.diagnosticNote) {
            setLastDiagnosticNote(`0 detections — ${res.diagnosticNote}`);
            showToast(`0 detections — ${res.diagnosticNote}`, 'warn');
            logDiag(`0 detections: ${res.diagnosticNote} [${res.computeMs.toFixed(1)} ms]`, 'warn', 'Detector');
          } else {
            setLastDiagnosticNote(
              `${res.summary} — try lowering the threshold, enabling Entire File scope, or widening the frequency band.`,
            );
            showToast(
              `${res.summary} (${res.computeMs.toFixed(1)} ms) — try lowering threshold or widening band`,
              'warn',
            );
            logDiag(`${res.summary} [${res.computeMs.toFixed(1)} ms]`, 'info', 'Detector');
          }
        })
        .catch((err) => {
          logDiag(`Detector failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 'Detector');
        })
        .finally(() => {
          setDetectorBusy(false);
          setActiveProgress(null);
        });
    },
    [
      summary,
      activeSpecies,
      activeChannel,
      viewStartSec,
      viewEndSec,
      params,
      replaceDetections,
      userSettings.defaultScope,
      pushSelectionHistory,
      selections,
      logDiag,
      showToast,
    ],
  );

  const handleLoadSyntheticScene = useCallback(
    async (sceneId: string, snrDb: number) => {
      try {
        const res = await sonicBackend.loadSyntheticProofScene(sceneId, snrDb);
        applyLoadedSummary(
          res.summary,
          true,
          `Loaded synthetic proof scene: ${res.scene.title} (+${res.scene.snr_db} dB)`,
        );
        setGroundTruth(res.ground_truth);
        setSyntheticSceneMeta(res.scene);

        const rec = (res.scene.recommended_detector ?? '').toLowerCase();
        const nyq = Math.max(50, res.summary.sampleRateHz * 0.5);
        let detId = 'bled';
        let lowHz = nyq <= 2500 ? 15 : 200;
        let highHz = nyq <= 2500 ? Math.min(nyq * 0.9, 300) : Math.min(nyq * 0.95, 4000);
        let detSnr = 6.0;
        if (rec.includes('whistle')) {
          detId = 'whistle';
          lowHz = Math.min(nyq * 0.25, 1500);
          highHz = Math.min(nyq * 0.96, 18000);
          detSnr = 6.0;
        } else if (rec.includes('spice') || rec.includes('click')) {
          detId = 'spice';
          lowHz = Math.min(nyq * 0.3, 10000);
          highHz = Math.min(nyq * 0.96, 48000);
          detSnr = 8.0;
        } else if (rec.includes('sperm') || rec.includes('ipi')) {
          detId = 'sperm_ipi';
          lowHz = Math.min(nyq * 0.2, 2000);
          highHz = Math.min(nyq * 0.95, 16000);
          detSnr = 6.0;
        } else if (rec.includes('bearing') || rec.includes('tdoa') || rec.includes('loc')) {
          detId = 'bearing';
          lowHz = Math.min(nyq * 0.1, 50);
          highHz = Math.min(nyq * 0.9, 4000);
          detSnr = 6.0;
        } else if (nyq <= 2500) {
          detId = 'bled';
          lowHz = 15;
          highHz = Math.min(nyq * 0.9, 300);
          detSnr = 5.0;
        }

        setDetectorBusy(true);
        setLastDetectorConfig({
          method: detId,
          lowHz,
          highHz,
          snrDb: detSnr,
        });
        try {
          const detOut = await sonicBackend.runDetectorsAsync(
            detId,
            0,
            0,
            res.summary.durationSec,
            params,
            detSnr,
            { lowHz, highHz, fullFile: false },
          );
          setHits(detOut.hits);
          setLastTelemetry(detOut.telemetry ?? null);
          if (detOut.densityHistogram && detOut.densityHistogram.length > 0) {
            setDensityHistogram(detOut.densityHistogram);
          }
          const rows: SelectionRow[] = detOut.hits.map((h) => ({
            id: h.id,
            beginTimeSec: Number(h.tStart.toFixed(3)),
            endTimeSec: Number(h.tEnd.toFixed(3)),
            lowFreqHz: Math.round(h.fLow),
            highFreqHz: Math.round(h.fHigh),
            peakFreqHz: Math.round(h.peakFreqHz ?? (h.fLow + h.fHigh) * 0.5),
            deltaTimeMs: Math.max(1, Math.round((h.tEnd - h.tStart) * 1000)),
            deltaFreqHz: Math.max(1, Math.round(h.fHigh - h.fLow)),
            snrDb: h.snrDb ?? 0,
            label: h.detector,
            species: h.label,
            status: 'unreviewed',
            confidence: h.score,
            source: 'detector',
            channel: 0,
            notes: h.notes ?? '',
          }));
          setSelections(rows);
          showToast(
            `${res.scene.title}: ${detOut.hits.length} detections vs ${res.ground_truth.length} ground-truth events`,
            'ok',
          );
          logDiag(
            `Glass-Box proof scene '${res.scene.id}' (+${res.scene.snr_db} dB): ran ${detId} → ${detOut.hits.length} hits vs ${res.ground_truth.length} GT [${detOut.computeMs.toFixed(1)} ms]`,
            'info',
            'GlassBox',
          );
        } finally {
          setDetectorBusy(false);
        }
      } catch (err) {
        logDiag(
          `Synthetic proof scene failed: ${err instanceof Error ? err.message : String(err)}`,
          'error',
          'GlassBox',
        );
      }
    },
    [applyLoadedSummary, params, showToast, logDiag],
  );

  const handleClearHits = useCallback(() => {
    setHits([]);
    setDensityHistogram(undefined);
    setLastTelemetry(null);
    const hasDetectorRows = selections.some((s) => s.source === 'detector');
    if (hasDetectorRows) {
      const remaining = selections.filter((s) => s.source !== 'detector');
      pushSelectionHistory(remaining);
      if (selectedRowId && !remaining.some((s) => s.id === selectedRowId)) {
        setSelectedRowId(null);
      }
    }
    showToast('Cleared detector hits and overlays.', 'info');
  }, [selections, selectedRowId, pushSelectionHistory, showToast]);

  const handleStepDetection = useCallback(
    (dir: -1 | 1) => {
      if (!summary || selections.length === 0) return;
      const ordered = [...selections].sort((a, b) => a.beginTimeSec - b.beginTimeSec);
      const curIdx = selectedRowId ? ordered.findIndex((s) => s.id === selectedRowId) : -1;
      const nextIdx =
        curIdx === -1
          ? dir === 1
            ? 0
            : ordered.length - 1
          : (curIdx + dir + ordered.length) % ordered.length;
      const target = ordered[nextIdx];
      if (!target) return;
      setSelectedRowId(target.id);
      const detDur = Math.max(0.05, target.endTimeSec - target.beginTimeSec);
      const curSpan = Math.max(0.5, viewEndSec - viewStartSec);
      const span = Math.min(summary.durationSec, Math.max(curSpan, detDur * 2.5));
      const mid = (target.beginTimeSec + target.endTimeSec) * 0.5;
      const nextStart = Math.max(0, Math.min(summary.durationSec - span, mid - span * 0.5));
      const nextEnd = Math.min(summary.durationSec, nextStart + span);
      setViewStartSec(nextStart);
      setViewEndSec(nextEnd);
      setPlayheadSec(target.beginTimeSec);
    },
    [summary, selections, selectedRowId, viewStartSec, viewEndSec],
  );

  const handleAddSelection = useCallback(
    (sel: Omit<SelectionRow, 'id'>) => {
      const id = `sel-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`;
      const row: SelectionRow = { ...sel, id, channel: activeChannel };
      pushSelectionHistory([...selections, row]);
      setSelectedRowId(id);
      if (summary) {
        void sonicBackend
          .computeSelectionMetrics(activeChannel, row.beginTimeSec, row.endTimeSec, row.lowFreqHz, row.highFreqHz)
          .then(({ peakFreqHz, snrDb }) => {
            setSelections((prev) =>
              prev.map((s) => (s.id === id ? { ...s, peakFreqHz, snrDb } : s)),
            );
          })
          .catch((err) => {
            logDiag(`Selection metrics failed: ${err instanceof Error ? err.message : String(err)}`, 'warn', 'Metrics');
          });
      }
    },
    [activeChannel, pushSelectionHistory, selections, summary, logDiag],
  );

  const handleUpdateSelection = useCallback(
    (id: string, patch: Partial<SelectionRow>) => {
      pushSelectionHistory(
        selections.map((s) => {
          if (s.id !== id) return s;
          const next = { ...s, ...patch };
          next.deltaTimeMs = Math.max(1, Math.round((next.endTimeSec - next.beginTimeSec) * 1000));
          next.deltaFreqHz = Math.max(1, Math.round(next.highFreqHz - next.lowFreqHz));
          return next;
        }),
      );
    },
    [pushSelectionHistory, selections],
  );

  const handleJumpToTime = useCallback(
    (tSec: number, spanSec?: number) => {
      if (!summary) return;
      const span = Math.min(summary.durationSec, Math.max(0.5, spanSec ?? Math.min(4, viewEndSec - viewStartSec)));
      const s = Math.max(0, Math.min(summary.durationSec - span, tSec - span * 0.5));
      const e = Math.min(summary.durationSec, s + span);
      setViewStartSec(s);
      setViewEndSec(e);
      setPlayheadSec(tSec);
      setView('workspace');
    },
    [summary, viewStartSec, viewEndSec],
  );

  const handleSaveWorkspaceJson = useCallback(() => {
    const ws = {
      schema: 'soniclet.workspace.v1',
      version: '1.0.0',
      theme,
      packId,
      activeChannel,
      viewStartSec,
      viewEndSec,
      params,
      calibration,
      selections,
    };
    sonicBackend.downloadTextFile(
      'session.soniclet.json',
      JSON.stringify(ws, null, 2),
      'application/json',
    );
    logDiag('Saved workspace snapshot to session.soniclet.json');
  }, [theme, packId, activeChannel, viewStartSec, viewEndSec, params, calibration, selections, logDiag]);

  const handleLoadWorkspaceFile = useCallback(
    async (file: File) => {
      try {
        const text = await file.text();
        const ws = JSON.parse(text) as {
          theme?: ThemeId;
          packId?: string;
          activeChannel?: number;
          viewStartSec?: number;
          viewEndSec?: number;
          params?: Partial<DspParams>;
          calibration?: Partial<CalibrationState>;
          selections?: SelectionRow[];
        };
        if (ws.theme) setTheme(ws.theme);
        if (ws.packId) setPackId(ws.packId);
        if (typeof ws.activeChannel === 'number') setActiveChannel(ws.activeChannel);
        if (typeof ws.viewStartSec === 'number' && typeof ws.viewEndSec === 'number' && ws.viewEndSec > ws.viewStartSec) {
          setViewStartSec(ws.viewStartSec);
          setViewEndSec(ws.viewEndSec);
        }
        if (ws.params) setParams((p) => ({ ...p, ...ws.params }));
        if (ws.calibration) {
          const nextCal: CalibrationState = { ...DEFAULT_CAL, ...ws.calibration };
          setCalibration(nextCal);
          await sonicBackend.setCalibration(nextCal);
          setCalVersion((v) => v + 1);
        }
        if (Array.isArray(ws.selections)) {
          pushSelectionHistory(ws.selections);
        }
        logDiag(`Restored workspace from ${file.name} (${ws.selections?.length ?? 0} selections)`);
      } catch (err) {
        sonicBackend.reportError('LoadWorkspace', err);
      }
    },
    [pushSelectionHistory, logDiag],
  );

  // Global keyboard shortcuts with bulletproof input/textarea/select/contentEditable guard
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        Boolean(target) &&
        (target!.tagName === 'INPUT' ||
          target!.tagName === 'TEXTAREA' ||
          target!.tagName === 'SELECT' ||
          target!.isContentEditable);

      if (e.key === 'Escape') {
        setPaletteOpen(false);
        setSettingsOpen(false);
        setShortcutsOpen(false);
        setGoToOpen(false);
        setFileMenuOpen(false);
        setAudioPopOpen(false);
        setPopoutMenuOpen(false);
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        setInspectorOpen((v) => !v);
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'o') {
        e.preventDefault();
        triggerOpenFile();
        return;
      }
      if (inInput) return;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'g') {
        e.preventDefault();
        if (summary) {
          setGoToInput(playheadSec.toFixed(2));
          setGoToError(null);
          setGoToOpen(true);
        }
        return;
      }

      if (e.key === '?') {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && e.shiftKey) {
        if (view !== 'flowchart') {
          e.preventDefault();
          handleRedo();
        }
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        if (view !== 'flowchart') {
          e.preventDefault();
          handleUndo();
        }
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        if (view !== 'flowchart') {
          e.preventDefault();
          handleRedo();
        }
        return;
      }
      if (e.code === 'Space' && view === 'workspace') {
        e.preventDefault();
        togglePlay();
      } else if (
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        view === 'workspace' &&
        (e.key === 's' || e.key === 'S')
      ) {
        e.preventDefault();
        setActiveTool('select');
      } else if (
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        view === 'workspace' &&
        (e.key === 'p' || e.key === 'P')
      ) {
        e.preventDefault();
        setActiveTool('pan');
      } else if (
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        view === 'workspace' &&
        (e.key === 'z' || e.key === 'Z')
      ) {
        e.preventDefault();
        setActiveTool('zoom');
      } else if (
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        view === 'workspace' &&
        (e.key === 'c' || e.key === 'C')
      ) {
        e.preventDefault();
        setActiveTool('trace');
      } else if (
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        view === 'workspace' &&
        (e.key === 'a' || e.key === 'A')
      ) {
        e.preventDefault();
        handleAutoDb();
      } else if (!e.ctrlKey && !e.metaKey && !e.altKey && e.key === '[' && view === 'workspace') {
        e.preventDefault();
        handleStepDetection(-1);
      } else if (!e.ctrlKey && !e.metaKey && !e.altKey && e.key === ']' && view === 'workspace') {
        e.preventDefault();
        handleStepDetection(1);
      } else if (
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        (e.key === 'h' || e.key === 'H') &&
        view === 'workspace'
      ) {
        e.preventDefault();
        setShowOverlays((v) => !v);
      } else if (
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        e.key === 'Enter' &&
        view === 'workspace' &&
        selectedRowId
      ) {
        const sel = selections.find((s) => s.id === selectedRowId);
        if (sel) {
          e.preventDefault();
          handlePlayRange(sel.beginTimeSec, sel.endTimeSec);
        }
      } else if (!e.ctrlKey && !e.metaKey && !e.altKey && (e.key === 'b' || e.key === 'B')) {
        e.preventDefault();
        setParams((p) => ({ ...p, bypassFilters: !p.bypassFilters }));
      } else if (
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        (e.key === 'Delete' || e.key === 'Backspace') &&
        selectedRowId &&
        view !== 'flowchart'
      ) {
        e.preventDefault();
        pushSelectionHistory(selections.filter((s) => s.id !== selectedRowId));
        setSelectedRowId(null);
      } else if (!e.ctrlKey && !e.metaKey && !e.altKey && (e.key === 'y' || e.key === 'Y') && selectedRowId) {
        pushSelectionHistory(
          selections.map((s) => (s.id === selectedRowId ? { ...s, status: 'accepted' } : s)),
        );
      } else if (!e.ctrlKey && !e.metaKey && !e.altKey && (e.key === 'n' || e.key === 'N') && selectedRowId) {
        pushSelectionHistory(
          selections.map((s) => (s.id === selectedRowId ? { ...s, status: 'rejected' } : s)),
        );
      } else if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && view === 'workspace' && summary) {
        e.preventDefault();
        const span = viewEndSec - viewStartSec;
        const delta = span * 0.25 * (e.key === 'ArrowRight' ? 1 : -1);
        const nextStart = Math.max(0, Math.min(summary.durationSec - span, viewStartSec + delta));
        setViewStartSec(nextStart);
        setViewEndSec(Math.min(summary.durationSec, nextStart + span));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    handleUndo,
    handleRedo,
    togglePlay,
    triggerOpenFile,
    handleStepDetection,
    handlePlayRange,
    handleAutoDb,
    playheadSec,
    view,
    selectedRowId,
    selections,
    pushSelectionHistory,
    summary,
    viewStartSec,
    viewEndSec,
  ]);

  // Command Palette items
  const commandItems: CommandItem[] = useMemo(
    () => [
      ...RAIL_ITEMS.map((r) => ({
        id: `view-${r.id}`,
        group: 'View',
        label: `Go to ${r.label}`,
        action: () => setView(r.id),
      })),
      ...(
        [
          ['studio', 'Spectrogram'],
          ['ltsa', 'LTSA'],
          ['multiline', 'Multi-Line'],
          ['mel', 'Mel'],
          ['pcen', 'PCEN'],
          ['wavelet', 'Wavelet'],
          ['cepstrogram', 'Cepstrogram'],
          ['surface3d', '3D Surface'],
          ['waveform', 'Waveform'],
          ['welch', 'Welch PSD'],
          ['triton', 'Triton 4-Panel'],
          ['raven', 'Raven Pro'],
          ['compare', 'Compare A | B'],
        ] as [SubModeId, string][]
      ).map(([id, label]) => ({
        id: `submode-${id}`,
        group: 'Submode',
        label: `Workspace Submode → ${label}`,
        action: () => {
          setView('workspace');
          handleChangeSubmode(id);
        },
      })),
      {
        id: 'go-to-time',
        group: 'Navigation',
        label: 'Go To Time (Ctrl+G)',
        hint: 'Ctrl+G',
        action: () => {
          if (summary) {
            setGoToInput(playheadSec.toFixed(2));
            setGoToError(null);
            setGoToOpen(true);
          }
        },
      },
      {
        id: 'auto-db',
        group: 'Display',
        label: 'Auto-Contrast Visible Window (A)',
        hint: 'A',
        action: () => handleAutoDb(),
      },
      {
        id: 'reset-freq-band',
        group: 'Display',
        label: 'Reset Frequency Band',
        action: () => {
          setFreqMinHz(0);
          setFreqMaxHz(Math.max(100, (summary?.sampleRateHz ?? 48000) * 0.5));
        },
      },
      ...DEMO_CLIPS.map((d) => ({
        id: `demo-${d.index}`,
        group: 'Demo',
        label: `Load Demo #${d.index}: ${d.title}`,
        hint: d.durationHint,
        action: () => void handleLoadDemo(d.index),
      })),
      ...REGIONAL_PRESET_PACKS.map((p) => ({
        id: `pack-${p.pack_id}`,
        group: 'Region',
        label: `Switch Regional Pack → ${p.name}`,
        action: () => {
          setPackId(p.pack_id);
          setActiveSpecies(p.presets[0] ?? null);
        },
      })),
      {
        id: 'det-run',
        group: 'Detector',
        label: 'Run Active Regional Detector',
        hint: activeSpecies?.recommended_detector,
        action: () => handleRunDetector(),
      },
      {
        id: 'ab-toggle',
        group: 'DSP',
        label: 'Toggle A/B Filter & Denoise Bypass',
        hint: 'B',
        action: () => setParams((p) => ({ ...p, bypassFilters: !p.bypassFilters })),
      },
      {
        id: 'selftest',
        group: 'Proof',
        label: 'Run Live 14-Check Metrology Self-Test',
        action: () => void handleRunSelfTest(),
      },
      {
        id: 'repro',
        group: 'Export',
        label: 'Export Journal Reproducibility Pack (.zip)',
        action: () => void sonicBackend.exportReproducibilityPackZip(summary, params, calibration, selections),
      },
      {
        id: 'shortcuts',
        group: 'Help',
        label: 'Open Keyboard Shortcuts Reference',
        hint: '?',
        action: () => setShortcutsOpen(true),
      },
      ...(summary
        ? [
            {
              id: 'close-file',
              group: 'File',
              label: 'Close Active Recording',
              action: () => void handleCloseFile(),
            },
          ]
        : []),
      ...(['obsidian', 'ocean', 'daylight', 'night'] as ThemeId[]).map((t) => ({
        id: `theme-${t}`,
        group: 'Theme',
        label: `Theme: ${t.charAt(0).toUpperCase() + t.slice(1)}`,
        action: () => setTheme(t),
      })),
    ],
    [
      activeSpecies,
      handleLoadDemo,
      handleRunDetector,
      handleRunSelfTest,
      handleCloseFile,
      handleAutoDb,
      playheadSec,
      summary,
      params,
      calibration,
      selections,
    ],
  );

  const openPopout = (kind: string, label: string) => {
    const targetView: ViewId = kind === 'surface3d' ? 'workspace' : (kind as ViewId);
    const targetSub: SubModeId | undefined = kind === 'surface3d' ? 'surface3d' : undefined;
    void sonicBackend.openPopoutWindow(kind, `Soniclet — ${label}`, targetView, targetSub, theme);
    setPopoutMenuOpen(false);
  };

  const formatTimecode = (sec: number) => {
    const mins = Math.floor(sec / 60);
    const rem = sec % 60;
    return `${String(mins).padStart(2, '0')}:${rem.toFixed(2).padStart(5, '0')}`;
  };

  const warnCount = diagnostics.filter((d) => d.level !== 'info').length;

  return (
    <div
      className="w-screen h-screen flex flex-col overflow-hidden bg-[var(--bg-app)] text-[var(--text-primary)]"
      onClick={() => {
        if (fileMenuOpen) setFileMenuOpen(false);
        if (audioPopOpen) setAudioPopOpen(false);
        if (popoutMenuOpen) setPopoutMenuOpen(false);
      }}
    >
      {/* Hidden local audio & workspace file inputs */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".wav,.flac,.ogg,.mp3,.xwav,.ltsa,.sud,.hrp"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = '';
          if (f) void handleOpenLocalFile(f);
        }}
      />
      <input
        ref={workspaceInputRef}
        type="file"
        accept=".json,.soniclet.json"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = '';
          if (f) void handleLoadWorkspaceFile(f);
        }}
      />

      {/* 38 px Quiet Top Studio Bar */}
      <header className="h-[38px] shrink-0 px-2 border-b border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between gap-2 select-none z-30">
        {/* Left Cluster: Logo + Sidebar Toggle + File Menu + Active File Pill + Channel + Regional Preset */}
        <div className="flex items-center gap-1.5 min-w-0">
          <button
            type="button"
            onClick={() => setView('welcome')}
            className="flex items-center gap-1.5 px-1.5 py-1 rounded-sm hover:bg-[var(--bg-hover)] shrink-0"
            title="Soniclet Welcome"
          >
            <img src="./assets/logo.svg" alt="Soniclet" className="w-5 h-5" />
            <span className="text-[12.5px] font-semibold tracking-tight text-[var(--text-primary)] hidden sm:inline">
              Soniclet
            </span>
          </button>

          <button
            type="button"
            onClick={() => setInspectorOpen((v) => !v)}
            className={`p-1.5 rounded-sm transition-colors ${
              effectiveInspectorOpen
                ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                : 'text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]'
            }`}
            title="Toggle Context Inspector (Ctrl+B)"
          >
            <PanelLeft className="w-4 h-4" />
          </button>

          {/* File Dropdown */}
          <div className="relative" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              onClick={() => setFileMenuOpen((v) => !v)}
              className="px-2 py-1 rounded-sm hover:bg-[var(--bg-hover)] text-[11.5px] text-[var(--text-secondary)] flex items-center gap-1"
            >
              File
              <ChevronDown className="w-3 h-3 text-[var(--text-muted)]" />
            </button>
            {fileMenuOpen && (
              <div className="absolute left-0 mt-1 w-64 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-xl py-1 text-[11.5px] z-50">
                <button
                  type="button"
                  onClick={() => {
                    setFileMenuOpen(false);
                    triggerOpenFile();
                  }}
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--text-primary)] flex justify-between"
                >
                  <span>Open Audio / LTSA...</span>
                  <span className="text-[10px] font-mono-num text-[var(--text-muted)]">Ctrl+O</span>
                </button>
                {summary && (
                  <button
                    type="button"
                    onClick={() => {
                      setFileMenuOpen(false);
                      void handleCloseFile();
                    }}
                    className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--err)]"
                  >
                    Close Active Recording
                  </button>
                )}
                {userSettings.recentFiles.length > 0 && (
                  <>
                    <div className="my-1 border-t border-[var(--border)]" />
                    <div className="px-3 py-1 flex items-center justify-between">
                      <span className="text-[10px] uppercase text-[var(--text-muted)]">
                        Recent Files
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          setFileMenuOpen(false);
                          handleClearRecentFiles();
                        }}
                        className="text-[10px] text-[var(--text-muted)] hover:text-[var(--err)]"
                      >
                        Clear Recent
                      </button>
                    </div>
                    {userSettings.recentFiles.slice(0, 8).map((entry) => (
                      <button
                        key={`${entry.path}-${entry.name}`}
                        type="button"
                        onClick={() => {
                          setFileMenuOpen(false);
                          handleOpenRecentFile(entry);
                        }}
                        title={entry.path}
                        className="w-full px-4 py-1 text-left hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] truncate"
                      >
                        {entry.name}
                      </button>
                    ))}
                  </>
                )}
                <div className="my-1 border-t border-[var(--border)]" />
                <div className="px-3 py-1 text-[10px] uppercase text-[var(--text-muted)]">
                  Load Real Demo Clip
                </div>
                {DEMO_CLIPS.map((clip) => (
                  <button
                    key={clip.index}
                    type="button"
                    onClick={() => {
                      setFileMenuOpen(false);
                      void handleLoadDemo(clip.index);
                    }}
                    className="w-full px-4 py-1 text-left hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] truncate"
                  >
                    {clip.index}. {clip.title}
                  </button>
                ))}
                <div className="my-1 border-t border-[var(--border)]" />
                <button
                  type="button"
                  onClick={() => {
                    setFileMenuOpen(false);
                    handleSaveWorkspaceJson();
                  }}
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
                >
                  Save Workspace (.soniclet.json)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setFileMenuOpen(false);
                    workspaceInputRef.current?.click();
                  }}
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
                >
                  Load Workspace (.soniclet.json)...
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setFileMenuOpen(false);
                    void sonicBackend.exportReproducibilityPackZip(summary, params, calibration, selections);
                  }}
                  className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--accent)]"
                >
                  Export Reproducibility Pack (.zip)
                </button>
              </div>
            )}
          </div>

          {/* Active File Pill + Close Button */}
          {summary && (
            <span
              className="hidden lg:inline-flex items-center gap-1 px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] text-[11px] font-mono-num text-[var(--text-secondary)] max-w-[190px]"
              title={summary.name}
            >
              <span className="truncate">{summary.name}</span>
              <button
                type="button"
                onClick={() => void handleCloseFile()}
                aria-label="Close active recording"
                title="Close Recording"
                className="p-0.5 rounded-xs hover:bg-[var(--bg-hover)] hover:text-[var(--err)] text-[var(--text-muted)] shrink-0"
              >
                <X className="w-3 h-3" />
              </button>
            </span>
          )}

          {/* Multi-Channel Selector */}
          {summary && summary.channels > 1 && (
            <select
              value={activeChannel}
              onChange={(e) => setActiveChannel(Number(e.target.value))}
              aria-label="Active Audio Channel"
              title="Switch Active Channel"
              className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--accent)] outline-none cursor-pointer"
            >
              {Array.from({ length: summary.channels }, (_, ch) => (
                <option key={ch} value={ch}>
                  Ch {ch + 1}
                </option>
              ))}
            </select>
          )}

          {/* Regional Preset Selector Pill */}
          <select
            value={packId}
            onChange={(e) => {
              const id = e.target.value;
              setPackId(id);
              const found = REGIONAL_PRESET_PACKS.find((p) => p.pack_id === id);
              setActiveSpecies(found?.presets[0] ?? null);
            }}
            aria-label="Regional Preset Pack"
            className="hidden md:block bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-2 py-0.5 text-[11px] text-[var(--accent)] outline-none cursor-pointer"
          >
            {REGIONAL_PRESET_PACKS.map((p) => (
              <option key={p.pack_id} value={p.pack_id}>
                {p.short_name}
              </option>
            ))}
          </select>
        </div>

        {/* Center Cluster: Compact Transport + Loop + Speed + A/B Bypass + Audio Popover + Timecode */}
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={togglePlay}
            disabled={!summary}
            className="p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 text-[var(--text-primary)]"
            title={isPlaying ? 'Pause (Space)' : isPaused ? 'Resume (Space)' : 'Play Window (Space)'}
            aria-label={isPlaying ? 'Pause' : 'Play'}
          >
            {isPlaying ? (
              <Pause className="w-3.5 h-3.5 text-[var(--accent)]" />
            ) : (
              <Play className="w-3.5 h-3.5" />
            )}
          </button>
          <button
            type="button"
            onClick={handleStop}
            disabled={!summary}
            className="p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] disabled:opacity-40 text-[var(--text-primary)]"
            title="Stop"
            aria-label="Stop"
          >
            <Square className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setParams((p) => ({ ...p, loopPlayback: !p.loopPlayback }))}
            disabled={!summary}
            className={`p-1.5 rounded-sm border disabled:opacity-40 transition-colors ${
              params.loopPlayback
                ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                : 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-[var(--text-primary)]'
            }`}
            title="Toggle Loop Playback"
            aria-label="Loop Playback"
          >
            <Repeat className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setFollowPlayhead((v) => !v)}
            disabled={!summary}
            className={`px-1.5 py-1 rounded-sm border disabled:opacity-40 text-[10.5px] font-medium flex items-center gap-1 transition-colors ${
              followPlayhead
                ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                : 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-[var(--text-primary)]'
            }`}
            title="Follow Playhead: Auto-page spectrogram & waveform during playback"
            aria-label="Follow Playhead"
          >
            <ArrowRightToLine className="w-3 h-3" />
            <span className="hidden md:inline">Follow</span>
          </button>

          <select
            value={params.playbackSpeed}
            onChange={(e) => setParams((p) => ({ ...p, playbackSpeed: Number(e.target.value) }))}
            className="bg-[var(--bg-elevated)] border border-[var(--border)] rounded-sm px-1.5 py-0.5 font-mono-num text-[11px] text-[var(--text-secondary)] outline-none"
            title="Playback Speed (0.05x – 20x)"
            aria-label="Playback Speed"
          >
            {SPEED_OPTIONS.map((spd) => (
              <option key={spd} value={spd}>
                {spd < 1 ? spd.toFixed(2) : spd % 1 === 0 ? `${spd.toFixed(0)}` : spd.toFixed(1)}x
              </option>
            ))}
          </select>

          {/* A/B Filter/Denoise Bypass Toggle Pill */}
          <button
            type="button"
            onClick={() => setParams((p) => ({ ...p, bypassFilters: !p.bypassFilters }))}
            className={`px-2 py-0.5 rounded-sm border text-[11px] font-mono-num transition-colors ${
              params.bypassFilters
                ? 'border-[var(--warn)] bg-[var(--warn-soft)] text-[var(--warn)]'
                : 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
            title="A/B Bypass Zero-Phase Filter, Shrimp Veto & Denoise (B)"
          >
            {params.bypassFilters ? 'A/B RAW' : 'A/B FX'}
          </button>

          {/* Audio Popover (Heterodyne + Volume) */}
          <div className="relative" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              onClick={() => setAudioPopOpen((v) => !v)}
              className="p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[var(--text-secondary)]"
              title="Audio Monitoring & Heterodyne"
            >
              <Volume2 className="w-3.5 h-3.5" />
            </button>
            {audioPopOpen && (
              <div className="absolute right-0 mt-1 w-56 p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-xl z-50 space-y-2.5 text-[11px]">
                <div className="space-y-1">
                  <div className="flex justify-between">
                    <span className="text-[var(--text-secondary)]">Monitor Volume</span>
                    <span className="font-mono-num">{Math.round(params.volume * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    className="studio-slider"
                    min={0}
                    max={1.2}
                    step={0.05}
                    value={params.volume}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setParams((p) => ({ ...p, volume: v }));
                      sonicBackend.updatePlaybackVolume(v);
                    }}
                  />
                </div>
                <label className="flex items-center justify-between pt-1 border-t border-[var(--border)]">
                  <span className="text-[var(--text-secondary)]">Ultrasonic Heterodyne</span>
                  <input
                    type="checkbox"
                    checked={params.heterodyneEnabled}
                    onChange={(e) => setParams((p) => ({ ...p, heterodyneEnabled: e.target.checked }))}
                    className="accent-[var(--accent)]"
                  />
                </label>
                {params.heterodyneEnabled && (
                  <div className="space-y-1">
                    <div className="flex justify-between">
                      <span className="text-[var(--text-muted)]">Carrier Freq</span>
                      <span className="font-mono-num">{(params.heterodyneHz / 1000).toFixed(1)} kHz</span>
                    </div>
                    <input
                      type="range"
                      className="studio-slider"
                      min={1000}
                      max={90000}
                      step={500}
                      value={params.heterodyneHz}
                      onChange={(e) => setParams((p) => ({ ...p, heterodyneHz: Number(e.target.value) }))}
                    />
                  </div>
                )}
              </div>
            )}
          </div>

          <span className="px-2 py-0.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)] font-mono-num text-[11px] text-[var(--accent)]">
            {formatTimecode(playheadSec)}
          </span>
        </div>

        {/* Right Cluster: Telemetry Pill + Pop Out + Shortcuts (?) + Command Palette */}
        <div className="flex items-center gap-1.5 shrink-0">
          <div className="hidden xl:flex items-center px-2 py-0.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border)] font-mono-num text-[10.5px] text-[var(--text-muted)]">
            DSP {telemetry.dspMs.toFixed(1)} ms · Cache {telemetry.cacheUsedMb.toFixed(1)} MB /{' '}
            {(telemetry.cacheLimitMb / 1024).toFixed(0)} GB
          </div>

          <div className="relative" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              onClick={() => setPopoutMenuOpen((v) => !v)}
              className="hidden sm:flex items-center gap-1 px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] text-[var(--text-secondary)]"
              title="Pop Out Independent Window"
            >
              <ExternalLink className="w-3 h-3" />
              Pop Out
            </button>
            {popoutMenuOpen && (
              <div className="absolute right-0 mt-1 w-44 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-xl py-1 text-[11px] z-50">
                {[
                  ['surface3d', '3D Surface Window'],
                  ['clickqa', 'Click QA Window'],
                  ['soundscape', 'Soundscape Window'],
                  ['flowchart', 'Flowchart Window'],
                ].map(([k, label]) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() => openPopout(k, label)}
                    className="w-full px-3 py-1.5 text-left hover:bg-[var(--bg-hover)] text-[var(--text-primary)]"
                  >
                    {label}
                  </button>
                ))}
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => setShortcutsOpen(true)}
            className="p-1.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[var(--text-secondary)]"
            title="Keyboard Shortcuts (?)"
            aria-label="Keyboard Shortcuts"
          >
            <HelpCircle className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            onClick={() => setPaletteOpen(true)}
            className="px-2 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[11px] font-mono-num text-[var(--text-secondary)] flex items-center gap-1"
            title="Command Palette (Ctrl+K)"
          >
            <Command className="w-3 h-3" />K
          </button>
        </div>
      </header>

      {/* Theme-Safe Visible Dismissible Error Banner */}
      {errorBanner && (
        <div
          role="alert"
          className="shrink-0 px-3 py-1.5 border-b text-[11.5px] flex items-center justify-between gap-3 z-20"
          style={{
            background: 'var(--err-soft)',
            borderColor: 'var(--err)',
            color: 'var(--text-primary)',
          }}
        >
          <div className="flex items-center gap-2 min-w-0">
            <AlertCircle className="w-4 h-4 shrink-0" style={{ color: 'var(--err)' }} />
            <span className="font-mono-num font-semibold shrink-0" style={{ color: 'var(--err)' }}>
              [{errorBanner.source}]
            </span>
            <span className="truncate" title={errorBanner.message}>
              {errorBanner.message}
            </span>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => {
                setDiagDrawerOpen(true);
                setSelectionDrawerOpen(false);
              }}
              className="px-2 py-0.5 rounded-xs bg-[var(--bg-surface)] hover:bg-[var(--bg-hover)] border border-[var(--border-strong)] text-[10.5px] text-[var(--text-primary)]"
            >
              Open Diagnostics
            </button>
            <button
              type="button"
              onClick={() => setErrorBanner(null)}
              aria-label="Dismiss error"
              className="p-0.5 rounded-xs hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Visible Auto-Dismissing Detector & Action Toast */}
      {toastBanner && (
        <div
          role="status"
          className="shrink-0 px-3 py-1.5 border-b text-[11.5px] flex items-center justify-between gap-3 z-20"
          style={{
            background:
              toastBanner.kind === 'ok'
                ? 'var(--ok-soft)'
                : toastBanner.kind === 'warn'
                  ? 'var(--warn-soft)'
                  : 'var(--accent-soft)',
            borderColor:
              toastBanner.kind === 'ok'
                ? 'var(--ok)'
                : toastBanner.kind === 'warn'
                  ? 'var(--warn)'
                  : 'var(--accent)',
            color: 'var(--text-primary)',
          }}
        >
          <span className="font-mono-num truncate" title={toastBanner.text}>
            {toastBanner.text}
          </span>
          <button
            type="button"
            onClick={() => setToastBanner(null)}
            aria-label="Dismiss notification"
            className="p-0.5 rounded-xs hover:bg-[var(--bg-hover)] text-[var(--text-secondary)] shrink-0"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Main Studio Body: 48px Left Rail + 276px Context Inspector + Active View */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* 48 px Icon-Only Left Activity Rail */}
        {!launchCfg.popout && (
          <nav className="w-[48px] shrink-0 border-r border-[var(--border)] bg-[var(--bg-surface)] flex flex-col items-center justify-between py-2 select-none">
            <div className="flex flex-col items-center gap-1">
              {RAIL_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = view === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setView(item.id)}
                    title={item.label}
                    aria-label={item.label}
                    className={`w-9 h-9 rounded-md flex items-center justify-center relative transition-colors ${
                      active
                        ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                        : 'text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]'
                    }`}
                  >
                    {active && (
                      <span className="absolute left-0 top-2 bottom-2 w-0.5 rounded-r bg-[var(--accent)]" />
                    )}
                    <Icon className="w-4 h-4" />
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              title="Settings & Themes"
              aria-label="Settings"
              className="w-9 h-9 rounded-md flex items-center justify-center text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
            >
              <Settings className="w-4 h-4" />
            </button>
          </nav>
        )}

        {/* 276 px Slide-Over Context Inspector */}
        <InspectorDrawer
          open={effectiveInspectorOpen}
          summary={summary}
          params={params}
          calibration={calibration}
          activePack={activePack}
          activeSpecies={activeSpecies}
          onChangeParams={(patch) => setParams((p) => ({ ...p, ...patch }))}
          onChangeHpssMode={handleChangeHpssMode}
          onAutoDb={handleAutoDb}
          onChangeCalibration={handleChangeCalibration}
          onLoadTfFile={handleLoadTfFile}
          onClearTfFile={handleClearTfFile}
          onApplySpecies={handleApplySpecies}
        />

        {/* Main Content + Bottom Drawers */}
        <div className="flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden">
          <main className="flex-1 min-h-0 overflow-hidden">
            <PanelErrorBoundary
              key={view}
              panelName={view.toUpperCase()}
              onErrorLog={(panel, msg) => logDiag(msg, 'error', `ErrorBoundary:${panel}`)}
            >
            <React.Suspense
              fallback={
                <div className="w-full h-full flex items-center justify-center text-[11px] text-[var(--text-muted)]">
                  Loading view…
                </div>
              }
            >
            {view === 'welcome' && (
              <WelcomeView
                onOpenFile={(f) => void handleOpenLocalFile(f)}
                onOpenNativeDialog={() => void handleOpenNativeDialog()}
                onLoadDemo={(idx) => void handleLoadDemo(idx)}
                onRunSelfTest={() => void handleRunSelfTest()}
                recentFiles={userSettings.recentFiles}
                onOpenRecentFile={handleOpenRecentFile}
                onClearRecentFiles={handleClearRecentFiles}
                isTauri={sonicBackend.isTauri}
              />
            )}
            {view === 'workspace' && (
              <WorkspaceView
                submode={submode}
                summary={summary}
                tile={tile}
                ltsaTile={ltsaTile}
                ltsaTaveSec={ltsaTaveSec}
                onChangeLtsaTaveSec={setLtsaTaveSec}
                lastDetectorConfig={lastDetectorConfig}
                waveform={waveform}
                params={params}
                pcenParams={pcenParams}
                calibration={calibration}
                channel={activeChannel}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                freqMinHz={freqMinHz}
                freqMaxHz={freqMaxHz}
                activeTool={activeTool}
                playheadSec={playheadSec}
                selections={selections}
                selectedRowId={selectedRowId}
                hits={hits}
                telemetry={lastTelemetry}
                groundTruth={groundTruth}
                syntheticSceneMeta={syntheticSceneMeta}
                densityHistogram={densityHistogram}
                segmentationMask={segmentationMask}
                globalWaveformPeak={globalWaveformPeak}
                defaultScope={userSettings.defaultScope}
                detectorBusy={detectorBusy}
                activeProgress={activeProgress}
                showOverlays={showOverlays}
                replaceDetections={replaceDetections}
                onChangeSubmode={handleChangeSubmode}
                onChangeParams={handleChangeParamsScoped}
                onChangePcenParams={handleChangePcenParams}
                onChangeViewRange={(s, e) => {
                  setViewStartSec(s);
                  setViewEndSec(e);
                }}
                onChangeFreqRange={(fLo, fHi) => {
                  setFreqMinHz(fLo);
                  setFreqMaxHz(fHi);
                }}
                onChangeTool={setActiveTool}
                onAutoDb={handleAutoDb}
                onOpenGoToTime={() => {
                  if (summary) {
                    setGoToInput(playheadSec.toFixed(2));
                    setGoToError(null);
                    setGoToOpen(true);
                  }
                }}
                onClearSegmentationMask={() => setSegmentationMask(null)}
                onScrubbingChange={handleScrubbingChange}
                onSeek={(sec) => {
                  setPlayheadSec(sec);
                  if (isPlaying && summary) {
                    activePlayEndSecRef.current = summary.durationSec;
                    lastAppliedPlayKeyRef.current = playbackDspKey;
                    sonicBackend.startPlayback(
                      sec,
                      summary.durationSec,
                      activeChannel,
                      params,
                      params.loopPlayback,
                      () => {
                        setIsPlaying(false);
                        setIsPaused(false);
                      },
                    );
                  }
                }}
                onAddSelection={handleAddSelection}
                onSelectSelection={setSelectedRowId}
                onTriageSelection={(id, status) =>
                  pushSelectionHistory(selections.map((s) => (s.id === id ? { ...s, status } : s)))
                }
                onDeleteSelection={(id) => {
                  pushSelectionHistory(selections.filter((s) => s.id !== id));
                  if (selectedRowId === id) setSelectedRowId(null);
                }}
                onUpdateSelection={handleUpdateSelection}
                onPlaySelection={(sel) => handlePlayRange(sel.beginTimeSec, sel.endTimeSec, false)}
                onPlaySelectionLoop={(sel) => handlePlayRange(sel.beginTimeSec, sel.endTimeSec, true)}
                onToggleShowOverlays={() => setShowOverlays((v) => !v)}
                onToggleReplaceDetections={() => setReplaceDetections((v) => !v)}
                onClearHits={handleClearHits}
                onStepDetection={handleStepDetection}
                onRunDetector={handleRunDetector}
                onCancelDetector={() => void sonicBackend.cancelActiveOperation()}
                onExportRaven={() => {
                  showToast(`Exporting ${selections.length.toLocaleString()} selections to Raven TSV…`, 'info');
                  void sonicBackend
                    .exportSelections('raven_tsv', selections)
                    .then(() => showToast('Exported Raven TSV selection table.', 'ok'));
                }}
                onLoadDemo={(idx) => void handleLoadDemo(idx)}
                onOpenFile={triggerOpenFile}
                onInspectDetection={setMicroscopeTarget}
                onLoadSyntheticScene={handleLoadSyntheticScene}
                onClearGroundTruth={() => {
                  setGroundTruth([]);
                  setSyntheticSceneMeta(null);
                }}
                lastDiagnosticNote={lastDiagnosticNote}
                onClearDiagnosticNote={() => setLastDiagnosticNote(null)}
                onIsolateMhtTrains={async () => {
                  try {
                    const res = await sonicBackend.reclassifyClicksOffline('mht');
                    const trains = res.mht?.trains ?? [];
                    if (trains.length === 0) {
                      showToast(
                        'MHT found 0 regular click trains (likely irregular coastal snapping shrimp)',
                        'info',
                      );
                      logDiag(res.summary, 'info', 'MHT');
                      return;
                    }
                    const trainSpans = trains.map((tr) => [
                      tr.start_sec - 0.005,
                      tr.end_sec + 0.005,
                    ] as const);
                    const inTrain = (t: number) =>
                      trainSpans.some(([s, e]) => t >= s && t <= e);
                    const keptHits = hits.filter((h) => inTrain((h.tStart + h.tEnd) * 0.5));
                    setHits(keptHits);
                    pushSelectionHistory(
                      selections.filter(
                        (s) => s.source !== 'detector' || inTrain((s.beginTimeSec + s.endTimeSec) * 0.5),
                      ),
                    );
                    showToast(
                      `Isolated ${trains.length} regular MHT click train${trains.length === 1 ? '' : 's'} (${keptHits.length} clicks retained)`,
                      'ok',
                    );
                    logDiag(res.summary, 'info', 'MHT');
                  } catch (err) {
                    const msg = err instanceof Error ? err.message : String(err);
                    showToast(`MHT isolation unavailable: ${msg}`, 'warn');
                  }
                }}
              />
            )}
            {view === 'flowchart' && (
              <FlowchartView
                summary={summary}
                channel={activeChannel}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                onAddDetections={(detHits) => {
                  setHits(detHits);
                  const rows: SelectionRow[] = detHits.map((h) => ({
                    id: h.id,
                    beginTimeSec: Number(h.tStart.toFixed(3)),
                    endTimeSec: Number(h.tEnd.toFixed(3)),
                    lowFreqHz: Math.round(h.fLow),
                    highFreqHz: Math.round(h.fHigh),
                    peakFreqHz: Math.round(h.peakFreqHz ?? (h.fLow + h.fHigh) * 0.5),
                    deltaTimeMs: Math.round((h.tEnd - h.tStart) * 1000),
                    deltaFreqHz: Math.round(h.fHigh - h.fLow),
                    snrDb: h.snrDb ?? 0,
                    label: h.detector,
                    species: h.label,
                    status: 'unreviewed',
                    confidence: h.score,
                    source: 'detector',
                    channel: activeChannel,
                    notes: h.notes ?? '',
                  }));
                  if (rows.length > 0) pushSelectionHistory([...selections, ...rows]);
                }}
                onLog={(m, lvl) => logDiag(m, lvl ?? 'info', 'Flowchart')}
              />
            )}
            {view === 'clickqa' && (
              <ClickQaView
                summary={summary}
                channel={activeChannel}
                params={params}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                shrimpVetoEnabled={params.shrimpVetoEnabled}
                onToggleShrimpVeto={(v) => setParams((p) => ({ ...p, shrimpVetoEnabled: v }))}
                onPlayRange={handlePlayRange}
                onPushSelections={(rows) => pushSelectionHistory([...selections, ...rows])}
                onLog={(m) => logDiag(m, 'info', 'ClickQA')}
              />
            )}
            {view === 'soundscape' && (
              <SoundscapeView
                calibration={calibration}
                summary={summary}
                channel={activeChannel}
                selections={selections}
                welchMode={params.welchMode}
                onChangeWelchMode={(mode) => setParams((p) => ({ ...p, welchMode: mode }))}
                onJumpToTime={handleJumpToTime}
              />
            )}
            {view === 'ai' && (
              <AiStudioView
                summary={summary}
                channel={activeChannel}
                viewStartSec={viewStartSec}
                viewEndSec={viewEndSec}
                selections={selections}
                onJumpToTime={handleJumpToTime}
                onAddSelections={(rows) => pushSelectionHistory([...selections, ...rows])}
                onSegmentationResult={(res) => {
                  setSegmentationMask(res);
                  if (res.detections.length > 0) {
                    setHits((prev) => [...prev, ...res.detections]);
                    const rows: SelectionRow[] = res.detections.map((h) => ({
                      id: h.id,
                      beginTimeSec: Number(h.tStart.toFixed(3)),
                      endTimeSec: Number(h.tEnd.toFixed(3)),
                      lowFreqHz: Math.round(h.fLow),
                      highFreqHz: Math.round(h.fHigh),
                      peakFreqHz: Math.round(h.peakFreqHz ?? (h.fLow + h.fHigh) * 0.5),
                      deltaTimeMs: Math.max(1, Math.round((h.tEnd - h.tStart) * 1000)),
                      deltaFreqHz: Math.max(1, Math.round(h.fHigh - h.fLow)),
                      snrDb: h.snrDb ?? 0,
                      label: h.detector,
                      species: h.label,
                      status: 'unreviewed',
                      confidence: h.score,
                      source: 'ai',
                      channel: activeChannel,
                      notes: h.notes ?? 'YAWN 2D Mask',
                    }));
                    pushSelectionHistory([...selections, ...rows]);
                  }
                  showToast(
                    `YAWN 2D Mask ready (${res.detections.length} contours)${res.diagnostic_note ? ` — ${res.diagnostic_note}` : ''}`,
                    res.detections.length > 0 ? 'ok' : 'info',
                  );
                }}
                onLog={(m) => logDiag(m, 'info', 'AI Studio')}
              />
            )}
            {view === 'live' && (
              <LiveCaptureView
                onOpenRecordedFile={(f) => void handleOpenLocalFile(f)}
                onSummaryLoaded={(s) => applyLoadedSummary(s, true, `Opened live recording: ${s.name}`)}
                onLog={(m, lvl) => logDiag(m, lvl ?? 'info', 'LiveCapture')}
              />
            )}
            {view === 'batch' && (
              <BatchQueueView onLog={(m, lvl) => logDiag(m, lvl ?? 'info', 'Batch')} />
            )}
            {view === 'proof' && (
              <ProofHubView
                hubTab={hubTab}
                selfTest={selfTest}
                onChangeHubTab={setHubTab}
                onRunSelfTest={() => void handleRunSelfTest()}
                onExportReproPack={() => {
                  showToast('Building Reproducibility Pack (.zip)…', 'info');
                  void sonicBackend
                    .exportReproducibilityPackZip(summary, params, calibration, selections)
                    .then(() => showToast('Exported Reproducibility Pack (.zip).', 'ok'));
                }}
                onOpenDocInTutorial={(docFile) => {
                  setTutorialPdf(docFile);
                  setTutorialMode('pdf');
                  setView('tutorial');
                }}
              />
            )}
            {view === 'tutorial' && (
              <TutorialView initialPdf={tutorialPdf} initialMode={tutorialMode} />
            )}
            </React.Suspense>
            </PanelErrorBoundary>
          </main>

          <SelectionDrawer
            open={selectionDrawerOpen}
            selections={selections}
            selectedId={selectedRowId}
            canUndo={undoStack.length > 0}
            canRedo={redoStack.length > 0}
            hasAudio={Boolean(summary)}
            sampleRateHz={summary?.sampleRateHz}
            onSelect={setSelectedRowId}
            onJump={(sel) =>
              handleJumpToTime(
                (sel.beginTimeSec + sel.endTimeSec) * 0.5,
                Math.max(1.0, (sel.endTimeSec - sel.beginTimeSec) * 4),
              )
            }
            onPlay={(sel) => handlePlayRange(sel.beginTimeSec, sel.endTimeSec)}
            onUpdate={handleUpdateSelection}
            onTriage={(id, status) =>
              pushSelectionHistory(selections.map((s) => (s.id === id ? { ...s, status } : s)))
            }
            onDelete={(id) => {
              pushSelectionHistory(selections.filter((s) => s.id !== id));
              if (selectedRowId === id) setSelectedRowId(null);
            }}
            onDeleteMany={(ids) => {
              const set = new Set(ids);
              pushSelectionHistory(selections.filter((s) => !set.has(s.id)));
              if (selectedRowId && set.has(selectedRowId)) setSelectedRowId(null);
            }}
            onClearAll={() => {
              pushSelectionHistory([]);
              setSelectedRowId(null);
            }}
            onImportSelections={(rows) => {
              pushSelectionHistory([...selections, ...rows]);
              logDiag(`Imported ${rows.length} selections`, 'info', 'Selections');
            }}
            onNotify={showToast}
            onUndo={handleUndo}
            onRedo={handleRedo}
            onExportFormat={(fmt) => void sonicBackend.exportSelections(fmt, selections)}
            onExportWavClip={(sel) => void sonicBackend.exportSelectionWavClip(sel, activeChannel, params)}
            onClose={() => setSelectionDrawerOpen(false)}
          />

          <DiagnosticsDrawer
            open={diagDrawerOpen}
            entries={diagnostics}
            onClear={() => setDiagnostics([])}
            onClose={() => setDiagDrawerOpen(false)}
          />
        </div>
      </div>

      {/* 26 px Quiet Bottom Status Bar */}
      <footer className="h-[26px] shrink-0 px-3 border-t border-[var(--border)] bg-[var(--bg-surface)] flex items-center justify-between text-[11px] font-mono-num text-[var(--text-muted)] select-none">
        <div className="flex items-center gap-3 truncate">
          <span>
            {summary
              ? `${summary.format} · ${(summary.sampleRateHz / 1000).toFixed(1)} kHz · ${summary.channels}ch (Ch ${activeChannel + 1}) · ${summary.durationSec.toFixed(2)}s`
              : 'No recording loaded · Ready'}
          </span>
          <span className="hidden md:inline">
            {calibration.enabled
              ? `CAL: ${calibration.standard}`
              : summary?.sampleRepr?.startsWith('raw_adc')
                ? 'UNCALIBRATED (RAW ADC)'
                : 'UNCALIBRATED (dBFS)'}
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => {
              setSelectionDrawerOpen((v) => !v);
              setDiagDrawerOpen(false);
            }}
            className={`px-2 py-0.5 rounded-xs flex items-center gap-1 transition-colors ${
              selectionDrawerOpen
                ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                : 'hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]'
            }`}
          >
            <Layers className="w-3 h-3" />
            Selections: {selections.length}
          </button>

          <button
            type="button"
            onClick={() => {
              setDiagDrawerOpen((v) => !v);
              setSelectionDrawerOpen(false);
            }}
            className={`px-2 py-0.5 rounded-xs flex items-center gap-1 transition-colors ${
              diagDrawerOpen
                ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                : 'hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]'
            }`}
          >
            <Terminal className="w-3 h-3" />
            Diagnostics
            <span
              className="w-1.5 h-1.5 rounded-full ml-0.5"
              style={{ background: warnCount > 0 ? 'var(--warn)' : 'var(--ok)' }}
            />
          </button>
        </div>
      </footer>

      {/* Modals */}
      <CommandPalette
        open={paletteOpen}
        items={commandItems}
        onClose={() => setPaletteOpen(false)}
      />

      <React.Suspense fallback={null}>
        {settingsOpen && (
          <SettingsModal
            open={settingsOpen}
            settings={{ ...userSettings, theme, ramLimitMb }}
            telemetry={telemetry}
            onSaveSettings={handleSaveSettings}
            onChangeThemeLive={setTheme}
            onChangeRamLimitMb={handleChangeRamLimitMb}
            onClearCaches={handleClearCaches}
            onClearSavedSession={handleClearSavedSession}
            onClearCrashAndConsoleLogs={handleClearCrashAndConsoleLogs}
            onResetSettingsDefaults={handleResetDefaults}
            onFactoryReset={handleFactoryReset}
            onNotify={showToast}
            onClose={() => setSettingsOpen(false)}
          />
        )}
      </React.Suspense>

      <ShortcutsModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />

      {microscopeTarget && (() => {
        const microscopeItems: MicroscopeTarget[] =
          selections.length > 0
            ? selections.map((s) => ({
                tStart: s.beginTimeSec,
                tEnd: s.endTimeSec,
                fLow: s.lowFreqHz,
                fHigh: s.highFreqHz,
                label: s.species !== 'Unassigned' ? s.species : s.label,
                detector: s.label,
                snrDb: s.snrDb,
                selectionId: s.id,
              }))
            : hits.map((h) => ({
                tStart: h.tStart,
                tEnd: h.tEnd,
                fLow: h.fLow,
                fHigh: h.fHigh,
                label: h.label,
                detector: h.detector,
                snrDb: h.snrDb,
              }));
        const microscopeIdx = microscopeItems.findIndex((it) =>
          microscopeTarget.selectionId
            ? it.selectionId === microscopeTarget.selectionId
            : Math.abs(it.tStart - microscopeTarget.tStart) < 1e-3 &&
              Math.abs(it.tEnd - microscopeTarget.tEnd) < 1e-3,
        );
        const microDbUnit = calibration.enabled
          ? 'dB re 1 µPa²/Hz'
          : summary?.sampleRepr?.startsWith('raw_adc')
            ? 'dB re cnt²/Hz'
            : 'dBFS/Hz';
        return (
          <React.Suspense fallback={null}>
            <DetectionMicroscopeModal
              target={microscopeTarget}
              items={microscopeItems}
              activeIndex={microscopeIdx}
              onSelectIndex={(nextIdx) => {
                const next = microscopeItems[nextIdx];
                if (!next) return;
                setMicroscopeTarget(next);
                if (next.selectionId) setSelectedRowId(next.selectionId);
              }}
              channel={activeChannel}
              colormap={params.colormap}
              dbUnitLabel={microDbUnit}
              onClose={() => setMicroscopeTarget(null)}
              onPlayRange={(s, e) => handlePlayRange(s, e, false)}
              onVerifySelection={(id, status) =>
                pushSelectionHistory(selections.map((row) => (row.id === id ? { ...row, status } : row)))
              }
              onRelabelSelection={(id, sp) => handleUpdateSelection(id, { species: sp })}
            />
          </React.Suspense>
        );
      })()}

      {/* Go To Time Quick Jump Popover (Ctrl+G) */}
      {goToOpen && summary && (
        <div
          className="fixed inset-0 z-50 bg-black/50 flex items-start justify-center pt-24 px-4"
          role="dialog"
          aria-modal="true"
          aria-label="Go To Time"
          onClick={() => setGoToOpen(false)}
        >
          <form
            className="w-full max-w-sm rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] shadow-2xl p-4 space-y-3"
            onClick={(e) => e.stopPropagation()}
            onSubmit={(e) => {
              e.preventDefault();
              const sec = parseTimeJumpInput(goToInput);
              if (sec === null) {
                setGoToError('Enter MM:SS, HH:MM:SS, or decimal seconds (e.g. 872.5)');
                return;
              }
              const clamped = Math.max(0, Math.min(summary.durationSec, sec));
              const span = Math.min(summary.durationSec, Math.max(0.25, viewEndSec - viewStartSec));
              const nextStart = Math.max(0, Math.min(summary.durationSec - span, clamped - span * 0.5));
              setViewStartSec(nextStart);
              setViewEndSec(Math.min(summary.durationSec, nextStart + span));
              setPlayheadSec(clamped);
              setView('workspace');
              setGoToOpen(false);
            }}
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)]">
                <Clock className="w-4 h-4 text-[var(--accent)]" />
                Go To Time
              </div>
              <span className="text-[10px] font-mono-num text-[var(--text-muted)]">
                0.00 – {summary.durationSec.toFixed(2)} s · Ctrl+G
              </span>
            </div>
            <input
              type="text"
              autoFocus
              value={goToInput}
              onChange={(e) => {
                setGoToInput(e.target.value);
                setGoToError(null);
              }}
              placeholder="MM:SS, HH:MM:SS, or 872.5"
              aria-label="Jump timestamp"
              className="w-full px-2.5 py-1.5 rounded-sm bg-[var(--bg-app)] border border-[var(--border-strong)] focus:border-[var(--accent)] outline-none font-mono-num text-[13px] text-[var(--text-primary)]"
            />
            {goToError && (
              <div className="text-[11px] text-[var(--err)]">{goToError}</div>
            )}
            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setGoToOpen(false)}
                className="px-2.5 py-1 rounded-sm bg-[var(--bg-surface)] border border-[var(--border)] text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-3 py-1 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11px] font-semibold hover:opacity-90"
              >
                Jump
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};

export default App;
