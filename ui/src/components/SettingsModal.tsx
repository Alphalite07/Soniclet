import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Calculator,
  Check,
  Cpu,
  Database,
  Download,
  HardDrive,
  Palette,
  RefreshCw,
  RotateCcw,
  Save,
  Sliders,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { sonicBackend } from '../backend/SonicBackend';
import { REGIONAL_PRESET_PACKS } from '../data/presets';
import type {
  ClearCacheResult,
  ColormapId,
  DetectorScope,
  StorageStats,
  TelemetryState,
  ThemeId,
  UserSettings,
  WindowFn,
} from '../types/soniclet';

type SettingsTabId = 'general' | 'memory' | 'backup';

export interface SettingsModalProps {
  open: boolean;
  settings: UserSettings;
  telemetry: TelemetryState;
  onSaveSettings: (next: UserSettings) => void;
  onChangeThemeLive: (theme: ThemeId) => void;
  onChangeRamLimitMb: (mb: number) => void;
  onClearCaches: () => Promise<ClearCacheResult>;
  onClearSavedSession: () => void;
  onClearCrashAndConsoleLogs: () => Promise<{ deletedCount: number; freedKb: number }>;
  onResetSettingsDefaults: () => void;
  onFactoryReset: () => Promise<void>;
  onNotify: (text: string, kind?: 'ok' | 'info' | 'warn') => void;
  onClose: () => void;
}

const THEMES: { id: ThemeId; name: string; desc: string; swatch: [string, string, string] }[] = [
  {
    id: 'obsidian',
    name: 'Obsidian Studio',
    desc: 'Default dark mastering slate with calm ocean cyan accent',
    swatch: ['#0A0D12', '#11161F', '#38BDF8'],
  },
  {
    id: 'ocean',
    name: 'Deep Ocean',
    desc: 'Abyssal marine navy with bioluminescent teal accent',
    swatch: ['#07131E', '#0D1E2E', '#2DD4BF'],
  },
  {
    id: 'daylight',
    name: 'Daylight Print',
    desc: 'High-contrast light studio theme for publications & sunlight',
    swatch: ['#F8FAFC', '#FFFFFF', '#0284C7'],
  },
  {
    id: 'night',
    name: 'Ship Bridge Night-Watch',
    desc: 'Dark-adapted crimson/amber palette for bridge & field watches',
    swatch: ['#0B0707', '#160D0D', '#F59E0B'],
  },
];

const COLORMAPS: { id: ColormapId; label: string }[] = [
  { id: 'ocean', label: 'Ocean' },
  { id: 'viridis', label: 'Viridis' },
  { id: 'magma', label: 'Magma' },
  { id: 'inferno', label: 'Inferno' },
  { id: 'plasma', label: 'Plasma' },
  { id: 'grayscale', label: 'Grayscale' },
  { id: 'inverted_gray', label: 'Inverted Gray' },
];

const NFFT_OPTIONS = [256, 512, 1024, 2048, 4096, 8192];

const WINDOW_OPTIONS: { id: WindowFn; label: string }[] = [
  { id: 'hann', label: 'Hann' },
  { id: 'hamming', label: 'Hamming' },
  { id: 'blackman', label: 'Blackman' },
  { id: 'blackman_harris', label: 'Blackman-Harris' },
  { id: 'kaiser', label: 'Kaiser' },
];

const OVERLAP_OPTIONS = [25, 50, 75, 87.5, 90];

const SPEED_OPTIONS = [0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0, 20.0];

const RAM_PRESETS: { mb: number; label: string }[] = [
  { mb: 1024, label: '1 GB' },
  { mb: 2048, label: '2 GB' },
  { mb: 4096, label: '4 GB' },
  { mb: 8192, label: '8 GB' },
  { mb: 16384, label: '16 GB' },
];

function computeSessionStorageKb(): number {
  try {
    if (typeof localStorage === 'undefined') return 0;
    const keys = ['soniclet.session.v1', 'soniclet.flowchart.v1'];
    let bytes = 0;
    for (const k of keys) {
      const val = localStorage.getItem(k);
      if (val) bytes += new Blob([val]).size;
    }
    return Number((bytes / 1024).toFixed(2));
  } catch {
    return 0;
  }
}

export const SettingsModal: React.FC<SettingsModalProps> = ({
  open,
  settings,
  telemetry,
  onSaveSettings,
  onChangeThemeLive,
  onChangeRamLimitMb,
  onClearCaches,
  onClearSavedSession,
  onClearCrashAndConsoleLogs,
  onResetSettingsDefaults,
  onFactoryReset,
  onNotify,
  onClose,
}) => {
  const [tab, setTab] = useState<SettingsTabId>('general');
  const [draft, setDraft] = useState<UserSettings>(settings);
  const [savedFlash, setSavedFlash] = useState(false);

  // Calibration converter local state
  const [vpp, setVpp] = useState('2.0');
  const [mvPa, setMvPa] = useState('0.251');

  // Memory & Cache live stats
  const [storageStats, setStorageStats] = useState<StorageStats | null>(null);
  const [sessionKb, setSessionKb] = useState(0);
  const [liveAudioCacheMb, setLiveAudioCacheMb] = useState<number>(telemetry.audioCacheMb ?? 0);
  const [liveSpecCacheMb, setLiveSpecCacheMb] = useState<number>(telemetry.specCacheMb ?? 0);
  const [liveSystemRamMb, setLiveSystemRamMb] = useState<number>(telemetry.systemRamMb ?? 0);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  // Backup & Reset state
  const [confirmFactory, setConfirmFactory] = useState(false);
  const importInputRef = useRef<HTMLInputElement | null>(null);

  // Sync draft when modal opens or external settings reset
  useEffect(() => {
    if (open) {
      setDraft(settings);
      setConfirmFactory(false);
    }
  }, [open, settings]);

  // Escape key closes modal cleanly
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [open, onClose]);

  const refreshMemoryStats = useCallback(async () => {
    setSessionKb(computeSessionStorageKb());
    try {
      const [stats, snap] = await Promise.all([
        sonicBackend.getStorageStats(),
        sonicBackend.getTelemetry(),
      ]);
      setStorageStats(stats);
      if (snap) {
        setLiveSystemRamMb(snap.system_ram_mb ?? 0);
        if (typeof snap.audio_cache_mb === 'number') {
          setLiveAudioCacheMb(snap.audio_cache_mb);
        }
        if (typeof snap.spec_cache_mb === 'number') {
          setLiveSpecCacheMb(snap.spec_cache_mb);
        } else if (typeof snap.audio_cache_mb !== 'number') {
          setLiveSpecCacheMb(snap.cache_used_mb ?? 0);
        }
      }
    } catch {
      // Errors already logged by SonicBackend
    }
  }, []);

  useEffect(() => {
    if (open && tab === 'memory') {
      void refreshMemoryStats();
    }
  }, [open, tab, refreshMemoryStats]);

  if (!open) return null;

  const vPeak = (Number(vpp) || 0) / 2;
  const sensDb = Number(mvPa) > 0 ? 20 * Math.log10((Number(mvPa) * 1e-3) / 1e6) : -172;

  const updateDraft = <K extends keyof UserSettings>(key: K, value: UserSettings[K]) => {
    setDraft((prev) => ({ ...prev, [key]: value }));
  };

  const handleSave = () => {
    onSaveSettings(draft);
    setSavedFlash(true);
    onNotify('Settings saved and applied as studio defaults.', 'ok');
    window.setTimeout(() => setSavedFlash(false), 1800);
  };

  const handleClearCachesClick = async () => {
    setBusyAction('cache');
    try {
      const res = await onClearCaches();
      await refreshMemoryStats();
      onNotify(
        `Cleared ${res.totalFreedMb.toFixed(1)} MB from audio & spectrogram caches`,
        'ok',
      );
    } catch (err) {
      onNotify(
        `Cache clear failed: ${err instanceof Error ? err.message : String(err)}`,
        'warn',
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleClearSessionClick = () => {
    onClearSavedSession();
    setSessionKb(computeSessionStorageKb());
    onNotify('Cleared saved session & flowchart cache (settings preserved).', 'ok');
  };

  const handleClearLogsClick = async () => {
    setBusyAction('logs');
    try {
      const res = await onClearCrashAndConsoleLogs();
      await refreshMemoryStats();
      onNotify(
        res.deletedCount > 0
          ? `Cleared diagnostics console & ${res.deletedCount} crash log(s) (${res.freedKb.toFixed(1)} KB).`
          : 'Cleared diagnostics console logs.',
        'ok',
      );
    } catch (err) {
      onNotify(
        `Failed to clear crash logs: ${err instanceof Error ? err.message : String(err)}`,
        'warn',
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleExportSettingsJson = () => {
    const payload = {
      schema: 'soniclet.settings.v1',
      version: '1.0.0',
      exportedAtUtc: new Date().toISOString(),
      settings: draft,
    };
    sonicBackend.downloadTextFile(
      'soniclet_settings_profile.json',
      JSON.stringify(payload, null, 2),
      'application/json',
    );
    onNotify('Exported portable settings profile (.json).', 'ok');
  };

  const handleImportSettingsFile = async (file: File) => {
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Record<string, unknown>;
      const incoming = (
        parsed && typeof parsed === 'object' && parsed.settings && typeof parsed.settings === 'object'
          ? parsed.settings
          : parsed
      ) as Partial<UserSettings>;

      if (!incoming || typeof incoming !== 'object') {
        throw new Error('Invalid Soniclet settings JSON structure.');
      }

      const merged: UserSettings = {
        ...draft,
        ...incoming,
        recentFiles: Array.isArray(incoming.recentFiles)
          ? incoming.recentFiles.slice(0, 8)
          : draft.recentFiles,
      };
      setDraft(merged);
      onSaveSettings(merged);
      onChangeThemeLive(merged.theme);
      onChangeRamLimitMb(merged.ramLimitMb);
      onNotify(`Imported settings profile from ${file.name}.`, 'ok');
    } catch (err) {
      onNotify(
        `Import failed: ${err instanceof Error ? err.message : String(err)}`,
        'warn',
      );
    }
  };

  const handleConfirmFactoryReset = async () => {
    setBusyAction('factory');
    try {
      await onFactoryReset();
      setConfirmFactory(false);
      await refreshMemoryStats();
      onNotify('Factory reset complete: cleared caches, saved session, and restored defaults.', 'ok');
    } finally {
      setBusyAction(null);
    }
  };

  const ramCapLabel =
    draft.ramLimitMb >= 1024
      ? `${(draft.ramLimitMb / 1024).toFixed(1)} GB`
      : `${draft.ramLimitMb} MB`;
  const sysRamLabel =
    liveSystemRamMb > 0 ? `${(liveSystemRamMb / 1024).toFixed(1)} GB` : 'Auto';

  return (
    <div
      className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-3 sm:p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-3xl max-h-[88vh] rounded-lg bg-[var(--bg-surface)] border border-[var(--border-strong)] shadow-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-label="Studio Settings"
      >
        {/* Modal Header */}
        <div className="h-11 px-4 border-b border-[var(--border)] flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <Sliders className="w-4 h-4 text-[var(--accent)] shrink-0" />
            <span className="text-[13px] font-semibold text-[var(--text-primary)] truncate">
              Studio Settings &amp; Preferences
            </span>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={handleSave}
              className="px-3 py-1 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] text-[11.5px] font-semibold hover:opacity-90 transition-opacity flex items-center gap-1.5"
            >
              {savedFlash ? <Check className="w-3.5 h-3.5" /> : <Save className="w-3.5 h-3.5" />}
              {savedFlash ? 'Saved' : 'Save Settings'}
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close settings"
              className="p-1 rounded-sm text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* 3 Clean Tabs */}
        <div
          role="tablist"
          aria-label="Settings sections"
          className="px-4 border-b border-[var(--border)] bg-[var(--bg-app)]/60 flex items-center gap-1 shrink-0"
        >
          {(
            [
              { id: 'general', label: 'General & Defaults', icon: Palette },
              { id: 'memory', label: 'Memory & Cache', icon: Cpu },
              { id: 'backup', label: 'Backup & Reset', icon: Database },
            ] as const
          ).map((t) => {
            const Icon = t.icon;
            const active = tab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setTab(t.id)}
                className={`px-3 py-2 text-[11.5px] font-medium flex items-center gap-1.5 border-b-2 transition-colors ${
                  active
                    ? 'border-[var(--accent)] text-[var(--accent)]'
                    : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{t.label}</span>
              </button>
            );
          })}
        </div>

        {/* Scrollable Tab Body */}
        <div className="flex-1 overflow-y-auto p-4 space-y-5">
          {/* TAB 1: GENERAL & DEFAULTS */}
          {tab === 'general' && (
            <>
              {/* 4 Refined Themes */}
              <section className="space-y-2">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  <Palette className="w-3.5 h-3.5 text-[var(--accent)]" />
                  Appearance Theme
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {THEMES.map((t) => {
                    const active = draft.theme === t.id;
                    return (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => {
                          updateDraft('theme', t.id);
                          onChangeThemeLive(t.id);
                        }}
                        className={`p-3 rounded-md border text-left transition-colors ${
                          active
                            ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                            : 'border-[var(--border)] bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)]'
                        }`}
                      >
                        <div className="flex items-center justify-between mb-1 gap-2">
                          <span className="text-[12px] font-semibold text-[var(--text-primary)]">
                            {t.name}
                          </span>
                          <div className="flex items-center gap-1 shrink-0">
                            {t.swatch.map((hex) => (
                              <span
                                key={hex}
                                className="w-3 h-3 rounded-full border border-[var(--border-strong)]"
                                style={{ background: hex }}
                              />
                            ))}
                          </div>
                        </div>
                        <p className="text-[11px] text-[var(--text-muted)] m-0">{t.desc}</p>
                      </button>
                    );
                  })}
                </div>
              </section>

              {/* Default DSP & Analysis Grid */}
              <section className="space-y-2.5 pt-3 border-t border-[var(--border)]">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  <Sliders className="w-3.5 h-3.5 text-[var(--accent)]" />
                  Default DSP &amp; Analysis
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <label className="space-y-1 text-[11px]">
                    <span className="text-[var(--text-secondary)] block">Default Colormap</span>
                    <select
                      value={draft.defaultColormap}
                      onChange={(e) => updateDraft('defaultColormap', e.target.value as ColormapId)}
                      className="w-full bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1.5 text-[11.5px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
                    >
                      {COLORMAPS.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.label}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1 text-[11px]">
                    <span className="text-[var(--text-secondary)] block">Default NFFT</span>
                    <select
                      value={draft.defaultNfft}
                      onChange={(e) => updateDraft('defaultNfft', Number(e.target.value))}
                      className="w-full bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1.5 font-mono-num text-[11.5px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
                    >
                      {NFFT_OPTIONS.map((n) => (
                        <option key={n} value={n}>
                          {n} pts
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1 text-[11px]">
                    <span className="text-[var(--text-secondary)] block">Default Window Function</span>
                    <select
                      value={draft.defaultWindow}
                      onChange={(e) => updateDraft('defaultWindow', e.target.value as WindowFn)}
                      className="w-full bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1.5 text-[11.5px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
                    >
                      {WINDOW_OPTIONS.map((w) => (
                        <option key={w.id} value={w.id}>
                          {w.label}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1 text-[11px]">
                    <span className="text-[var(--text-secondary)] block">Default Overlap %</span>
                    <select
                      value={draft.defaultOverlapPct}
                      onChange={(e) => updateDraft('defaultOverlapPct', Number(e.target.value))}
                      className="w-full bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1.5 font-mono-num text-[11.5px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
                    >
                      {OVERLAP_OPTIONS.map((pct) => (
                        <option key={pct} value={pct}>
                          {pct}%
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1 text-[11px]">
                    <span className="text-[var(--text-secondary)] block">Default Welch PSD Mode</span>
                    <select
                      value={draft.defaultWelchMode}
                      onChange={(e) =>
                        updateDraft('defaultWelchMode', e.target.value as 'mean' | 'median')
                      }
                      className="w-full bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1.5 text-[11.5px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
                    >
                      <option value="mean">ISO Mean</option>
                      <option value="median">Unbiased Median (+1.59 dB)</option>
                    </select>
                  </label>

                  <label className="space-y-1 text-[11px]">
                    <span className="text-[var(--text-secondary)] block">
                      Default Regional Species Preset
                    </span>
                    <select
                      value={draft.defaultRegionPack}
                      onChange={(e) => updateDraft('defaultRegionPack', e.target.value)}
                      className="w-full bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1.5 text-[11.5px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
                    >
                      {REGIONAL_PRESET_PACKS.map((p) => (
                        <option key={p.pack_id} value={p.pack_id}>
                          {p.name}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1 text-[11px]">
                    <span className="text-[var(--text-secondary)] block">Default Detection Scope</span>
                    <select
                      value={draft.defaultScope}
                      onChange={(e) => updateDraft('defaultScope', e.target.value as DetectorScope)}
                      className="w-full bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1.5 text-[11.5px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
                    >
                      <option value="view">View (Visible Window)</option>
                      <option value="full">Entire File (Streaming)</option>
                    </select>
                  </label>

                  <label className="space-y-1 text-[11px]">
                    <span className="text-[var(--text-secondary)] block">
                      Default Detector Output Mode
                    </span>
                    <select
                      value={draft.defaultReplaceDetections ? 'replace' : 'append'}
                      onChange={(e) =>
                        updateDraft('defaultReplaceDetections', e.target.value === 'replace')
                      }
                      className="w-full bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1.5 text-[11.5px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
                    >
                      <option value="replace">Replace Previous Detector Hits</option>
                      <option value="append">Append to Existing Detections</option>
                    </select>
                  </label>

                  <label className="space-y-1 text-[11px]">
                    <span className="text-[var(--text-secondary)] block">Default Playback Speed</span>
                    <select
                      value={draft.defaultPlaybackSpeed}
                      onChange={(e) => updateDraft('defaultPlaybackSpeed', Number(e.target.value))}
                      className="w-full bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1.5 font-mono-num text-[11.5px] text-[var(--text-primary)] outline-none focus:border-[var(--accent)]"
                    >
                      {SPEED_OPTIONS.map((spd) => (
                        <option key={spd} value={spd}>
                          {spd < 1
                            ? `${spd.toFixed(2)}x`
                            : spd % 1 === 0
                              ? `${spd.toFixed(0)}x`
                              : `${spd.toFixed(1)}x`}
                        </option>
                      ))}
                    </select>
                  </label>

                  {/* Toggles */}
                  <div className="flex flex-col justify-center gap-2 pt-1">
                    <label className="flex items-center justify-between gap-2 text-[11.5px] cursor-pointer">
                      <span className="text-[var(--text-secondary)]">Default Follow Playhead</span>
                      <button
                        type="button"
                        role="switch"
                        aria-checked={draft.defaultFollowPlayhead}
                        onClick={() =>
                          updateDraft('defaultFollowPlayhead', !draft.defaultFollowPlayhead)
                        }
                        className={`px-2.5 py-0.5 rounded-sm border font-mono-num text-[10.5px] font-semibold transition-colors ${
                          draft.defaultFollowPlayhead
                            ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                            : 'border-[var(--border)] bg-[var(--bg-app)] text-[var(--text-muted)]'
                        }`}
                      >
                        {draft.defaultFollowPlayhead ? 'ON' : 'OFF'}
                      </button>
                    </label>

                    <label className="flex items-center justify-between gap-2 text-[11.5px] cursor-pointer">
                      <span className="text-[var(--text-secondary)] font-medium">
                        Auto-Save Session Across Reloads
                      </span>
                      <button
                        type="button"
                        role="switch"
                        aria-checked={draft.autoSaveSession}
                        onClick={() => updateDraft('autoSaveSession', !draft.autoSaveSession)}
                        className={`px-2.5 py-0.5 rounded-sm border font-mono-num text-[10.5px] font-semibold transition-colors ${
                          draft.autoSaveSession
                            ? 'border-[var(--ok)] bg-[var(--ok-soft)] text-[var(--ok)]'
                            : 'border-[var(--border)] bg-[var(--bg-app)] text-[var(--text-muted)]'
                        }`}
                      >
                        {draft.autoSaveSession ? 'ON' : 'OFF'}
                      </button>
                    </label>
                  </div>
                </div>
              </section>

              {/* Compact ISO 18405 Calibration Unit Converter */}
              <section className="space-y-2 pt-3 border-t border-[var(--border)]">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  <Calculator className="w-3.5 h-3.5 text-[var(--accent)]" />
                  Calibration Unit Converter (ISO 18405)
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)]">
                  <div className="space-y-1">
                    <label className="text-[11px] text-[var(--text-secondary)] block">
                      ADC Full-Scale V_pp → V_peak
                    </label>
                    <div className="flex items-center gap-2">
                      <input
                        type="number"
                        step={0.1}
                        value={vpp}
                        onChange={(e) => setVpp(e.target.value)}
                        className="w-24 bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1 font-mono-num text-[12px] text-[var(--text-primary)]"
                      />
                      <span className="font-mono-num text-[12px] text-[var(--accent)]">
                        = {vPeak.toFixed(3)} V_peak
                      </span>
                    </div>
                  </div>
                  <div className="space-y-1">
                    <label className="text-[11px] text-[var(--text-secondary)] block">
                      Hydrophone mV/Pa → dB re 1 V/μPa
                    </label>
                    <div className="flex items-center gap-2">
                      <input
                        type="number"
                        step={0.01}
                        value={mvPa}
                        onChange={(e) => setMvPa(e.target.value)}
                        className="w-24 bg-[var(--bg-app)] border border-[var(--border)] rounded-sm px-2 py-1 font-mono-num text-[12px] text-[var(--text-primary)]"
                      />
                      <span className="font-mono-num text-[12px] text-[var(--accent)]">
                        = {sensDb.toFixed(2)} dB
                      </span>
                    </div>
                  </div>
                </div>
              </section>
            </>
          )}

          {/* TAB 2: MEMORY & CACHE */}
          {tab === 'memory' && (
            <>
              {/* Live Memory & Storage Breakdown Card */}
              <section className="space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    <HardDrive className="w-3.5 h-3.5 text-[var(--accent)]" />
                    Live Memory &amp; Storage Breakdown
                  </span>
                  <button
                    type="button"
                    onClick={() => void refreshMemoryStats()}
                    className="px-2 py-0.5 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-[10.5px] text-[var(--text-secondary)] flex items-center gap-1"
                  >
                    <RefreshCw className="w-3 h-3" />
                    Refresh
                  </button>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                  <div className="p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)]">
                    <div className="text-[10.5px] text-[var(--text-muted)]">Audio Cache</div>
                    <div className="font-mono-num text-[14px] font-semibold text-[var(--text-primary)] mt-0.5">
                      {liveAudioCacheMb.toFixed(1)} MB
                    </div>
                  </div>
                  <div className="p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)]">
                    <div className="text-[10.5px] text-[var(--text-muted)]">FFT Tile Cache</div>
                    <div className="font-mono-num text-[14px] font-semibold text-[var(--text-primary)] mt-0.5">
                      {liveSpecCacheMb.toFixed(1)} MB
                    </div>
                  </div>
                  <div className="p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)]">
                    <div className="text-[10.5px] text-[var(--text-muted)]">RAM Cap / System</div>
                    <div className="font-mono-num text-[14px] font-semibold text-[var(--accent)] mt-0.5">
                      {ramCapLabel} / {sysRamLabel}
                    </div>
                  </div>
                  <div className="p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)]">
                    <div className="text-[10.5px] text-[var(--text-muted)]">Session Storage</div>
                    <div className="font-mono-num text-[13px] font-semibold text-[var(--text-primary)] mt-0.5">
                      {sessionKb.toFixed(2)} KB
                    </div>
                  </div>
                  <div className="p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)]">
                    <div className="text-[10.5px] text-[var(--text-muted)]">Crash Logs</div>
                    <div className="font-mono-num text-[13px] font-semibold text-[var(--text-primary)] mt-0.5">
                      {storageStats?.crashLogCount ?? 0} ({(storageStats?.crashLogKb ?? 0).toFixed(1)}{' '}
                      KB)
                    </div>
                  </div>
                  <div className="p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)]">
                    <div className="text-[10.5px] text-[var(--text-muted)]">Settings File</div>
                    <div className="font-mono-num text-[13px] font-semibold text-[var(--text-primary)] mt-0.5">
                      {(storageStats?.settingsKb ?? 0).toFixed(2)} KB
                    </div>
                  </div>
                </div>
                {storageStats?.settingsPath && (
                  <div className="text-[10.5px] font-mono-num text-[var(--text-muted)] truncate">
                    Settings Store: {storageStats.settingsPath}
                  </div>
                )}
              </section>

              {/* RAM Budget Presets + Custom Slider */}
              <section className="space-y-2.5 pt-3 border-t border-[var(--border)]">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    <Cpu className="w-3.5 h-3.5 text-[var(--accent)]" />
                    LRU Audio &amp; Spectrogram RAM Budget
                  </span>
                  <span className="font-mono-num text-[12px] font-semibold text-[var(--accent)]">
                    {ramCapLabel}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  {RAM_PRESETS.map((p) => {
                    const active = draft.ramLimitMb === p.mb;
                    return (
                      <button
                        key={p.mb}
                        type="button"
                        onClick={() => {
                          updateDraft('ramLimitMb', p.mb);
                          onChangeRamLimitMb(p.mb);
                        }}
                        className={`px-3 py-1 rounded-sm border font-mono-num text-[11px] transition-colors ${
                          active
                            ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                            : 'border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)]'
                        }`}
                      >
                        {p.label}
                      </button>
                    );
                  })}
                </div>

                <input
                  type="range"
                  className="studio-slider"
                  min={512}
                  max={32768}
                  step={512}
                  value={draft.ramLimitMb}
                  onChange={(e) => {
                    const mb = Number(e.target.value);
                    updateDraft('ramLimitMb', mb);
                    onChangeRamLimitMb(mb);
                  }}
                />
                <div className="flex justify-between text-[10px] font-mono-num text-[var(--text-muted)]">
                  <span>512 MB (Low-RAM Laptop)</span>
                  <span>4 GB (Default)</span>
                  <span>32 GB (Workstation)</span>
                </div>
              </section>

              {/* Cache & Storage Cleanup Actions */}
              <section className="space-y-2.5 pt-3 border-t border-[var(--border)]">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  Immediate Cleanup Actions
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={() => void handleClearCachesClick()}
                    className="p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--accent)] text-left transition-colors disabled:opacity-50"
                  >
                    <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)]">
                      <Trash2 className="w-3.5 h-3.5 text-[var(--accent)]" />
                      Clear RAM &amp; Tile Cache
                    </div>
                    <p className="text-[10.5px] text-[var(--text-muted)] mt-1 mb-0">
                      Frees audio &amp; FFT tile memory immediately without closing the active file.
                    </p>
                  </button>

                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={handleClearSessionClick}
                    className="p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--warn)] text-left transition-colors disabled:opacity-50"
                  >
                    <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)]">
                      <RotateCcw className="w-3.5 h-3.5 text-[var(--warn)]" />
                      Clear Saved Session
                    </div>
                    <p className="text-[10.5px] text-[var(--text-muted)] mt-1 mb-0">
                      Wipes saved session &amp; flowchart state while keeping your studio settings.
                    </p>
                  </button>

                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={() => void handleClearLogsClick()}
                    className="p-3 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)] hover:border-[var(--warn)] text-left transition-colors disabled:opacity-50"
                  >
                    <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)]">
                      <Trash2 className="w-3.5 h-3.5 text-[var(--warn)]" />
                      Clear Crash &amp; Console Logs
                    </div>
                    <p className="text-[10.5px] text-[var(--text-muted)] mt-1 mb-0">
                      Clears the Diagnostics drawer and removes desktop crash log files.
                    </p>
                  </button>
                </div>
              </section>
            </>
          )}

          {/* TAB 3: BACKUP & RESET */}
          {tab === 'backup' && (
            <>
              <input
                ref={importInputRef}
                type="file"
                accept=".json,application/json"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = '';
                  if (f) void handleImportSettingsFile(f);
                }}
              />

              {/* Portable Team Lab Profile Export / Import */}
              <section className="space-y-2.5">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  <Database className="w-3.5 h-3.5 text-[var(--accent)]" />
                  Portable Lab Profile (.json)
                </div>
                <p className="text-[11.5px] text-[var(--text-secondary)] m-0">
                  Export or import your studio defaults (theme, NFFT, colormap, Welch mode, regional
                  preset, and RAM budget) for consistent team lab setups on Desktop &amp; Web.
                </p>
                <div className="flex flex-wrap items-center gap-2.5 pt-1">
                  <button
                    type="button"
                    onClick={handleExportSettingsJson}
                    className="px-3.5 py-2 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] hover:border-[var(--accent)] text-[12px] font-medium text-[var(--text-primary)] flex items-center gap-1.5 transition-colors"
                  >
                    <Download className="w-3.5 h-3.5 text-[var(--accent)]" />
                    Export Settings (.json)
                  </button>

                  <button
                    type="button"
                    onClick={() => importInputRef.current?.click()}
                    className="px-3.5 py-2 rounded-md bg-[var(--bg-elevated)] border border-[var(--border-strong)] hover:border-[var(--accent)] text-[12px] font-medium text-[var(--text-primary)] flex items-center gap-1.5 transition-colors"
                  >
                    <Upload className="w-3.5 h-3.5 text-[var(--accent)]" />
                    Import Settings (.json)
                  </button>
                </div>
              </section>

              {/* Reset Settings to Defaults */}
              <section className="space-y-2.5 pt-4 border-t border-[var(--border)]">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  Restore Default Preferences
                </div>
                <div className="p-3.5 rounded-md bg-[var(--bg-elevated)] border border-[var(--border)] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div>
                    <div className="text-[12px] font-semibold text-[var(--text-primary)]">
                      Reset Settings to Defaults
                    </div>
                    <p className="text-[11px] text-[var(--text-muted)] mt-0.5 mb-0">
                      Restores Obsidian theme, default DSP parameters, 4 GB RAM cap, and calibration
                      without wiping your current selections.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      onResetSettingsDefaults();
                      onNotify('Restored default studio settings.', 'info');
                    }}
                    className="px-3 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--border-strong)] hover:border-[var(--warn)] text-[11.5px] font-medium text-[var(--text-primary)] flex items-center gap-1.5 shrink-0"
                  >
                    <RotateCcw className="w-3.5 h-3.5 text-[var(--warn)]" />
                    Reset Settings to Defaults
                  </button>
                </div>
              </section>

              {/* Factory Reset with Inline Two-Step Confirmation */}
              <section className="space-y-2.5 pt-4 border-t border-[var(--border)]">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--err)]">
                  <AlertTriangle className="w-3.5 h-3.5" />
                  Danger Zone
                </div>
                <div
                  className="p-3.5 rounded-md border space-y-3"
                  style={{
                    background: 'var(--err-soft)',
                    borderColor: 'var(--err)',
                  }}
                >
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <div className="text-[12px] font-semibold text-[var(--text-primary)]">
                        Factory Reset (Clear All Caches + Session + Settings)
                      </div>
                      <p className="text-[11px] text-[var(--text-secondary)] mt-0.5 mb-0">
                        Clears RAM &amp; spectrogram tile caches, deletes saved session &amp;
                        flowchart state, clears recent files, and resets all settings to factory
                        defaults.
                      </p>
                    </div>
                    {!confirmFactory && (
                      <button
                        type="button"
                        onClick={() => setConfirmFactory(true)}
                        className="px-3 py-1.5 rounded-sm bg-[var(--bg-surface)] border border-[var(--err)] text-[var(--err)] hover:bg-[var(--bg-hover)] text-[11.5px] font-semibold shrink-0"
                      >
                        Factory Reset...
                      </button>
                    )}
                  </div>

                  {confirmFactory && (
                    <div className="pt-2.5 border-t border-[var(--err)]/40 flex flex-wrap items-center justify-between gap-2">
                      <span className="text-[11.5px] font-medium text-[var(--text-primary)]">
                        Are you sure? This wipes all saved sessions, recent files, and settings.
                      </span>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => setConfirmFactory(false)}
                          className="px-3 py-1 rounded-sm bg-[var(--bg-surface)] border border-[var(--border-strong)] text-[11.5px] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                        >
                          Cancel
                        </button>
                        <button
                          type="button"
                          disabled={busyAction === 'factory'}
                          onClick={() => void handleConfirmFactoryReset()}
                          className="px-3 py-1 rounded-sm bg-[var(--err)] text-white text-[11.5px] font-semibold hover:opacity-90 disabled:opacity-50"
                        >
                          {busyAction === 'factory' ? 'Resetting...' : 'Confirm Factory Reset'}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              </section>
            </>
          )}
        </div>

        {/* Footer */}
        <div className="h-11 px-4 border-t border-[var(--border)] bg-[var(--bg-app)]/50 flex items-center justify-between gap-2 shrink-0 text-[11px]">
          <span className="text-[var(--text-muted)]">
            Press <kbd className="px-1 py-0.5 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] font-mono-num text-[10px]">Esc</kbd> to close
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="px-3 py-1 rounded-sm bg-[var(--bg-elevated)] border border-[var(--border)] hover:bg-[var(--bg-hover)] text-[var(--text-secondary)]"
            >
              Close
            </button>
            <button
              type="button"
              onClick={handleSave}
              className="px-3 py-1 rounded-sm bg-[var(--accent)] text-[var(--accent-text)] font-semibold hover:opacity-90 flex items-center gap-1"
            >
              {savedFlash ? <Check className="w-3.5 h-3.5" /> : <Save className="w-3.5 h-3.5" />}
              {savedFlash ? 'Saved!' : 'Save Settings'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
