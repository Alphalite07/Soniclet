import React from 'react';
import { AlertTriangle, Info, ShieldAlert, X } from 'lucide-react';
import type { DetectorSanityReport, SanitySeverity } from '../types/soniclet';

interface SanityGuardBannerProps {
  report: DetectorSanityReport | null | undefined;
  onAction: (actionParam: string) => void;
  onDismiss?: () => void;
}

const SEVERITY_RANK: Record<SanitySeverity, number> = {
  critical: 0,
  warn: 1,
  info: 2,
};

export const SanityGuardBanner: React.FC<SanityGuardBannerProps> = ({
  report,
  onAction,
  onDismiss,
}) => {
  if (!report || !report.warnings || report.warnings.length === 0) {
    return null;
  }

  const ordered = [...report.warnings].sort(
    (a, b) => (SEVERITY_RANK[a.severity] ?? 3) - (SEVERITY_RANK[b.severity] ?? 3),
  );
  const topSeverity = ordered[0].severity;

  const containerStyle =
    topSeverity === 'critical'
      ? 'border-[var(--err)]/45 bg-[var(--err)]/10'
      : topSeverity === 'warn'
        ? 'border-[var(--warn)]/45 bg-[var(--warn-soft)]'
        : 'border-[var(--accent)]/40 bg-[var(--accent-soft)]';

  return (
    <div
      data-testid="sanity-guard-banner"
      role="status"
      aria-live="polite"
      className={`shrink-0 px-3 py-1.5 border-b ${containerStyle} flex flex-col gap-1 text-[11px]`}
    >
      {ordered.map((w, idx) => {
        const isCrit = w.severity === 'critical';
        const isWarn = w.severity === 'warn';
        const badgeCls = isCrit
          ? 'bg-[var(--err)] text-white'
          : isWarn
            ? 'bg-[var(--warn)] text-[var(--bg-app)]'
            : 'bg-[var(--accent)] text-[var(--accent-text)]';
        const Icon = isCrit ? ShieldAlert : isWarn ? AlertTriangle : Info;
        const iconColor = isCrit
          ? 'text-[var(--err)]'
          : isWarn
            ? 'text-[var(--warn)]'
            : 'text-[var(--accent)]';

        const statPill =
          w.code === 'SATURATION_LOCKOUT'
            ? `${report.detections_per_sec.toFixed(1)} det/s · ${report.lockout_saturation_pct.toFixed(0)}% lockout`
            : w.code === 'SHRIMP_DOMINATED'
              ? `veto ${report.veto_rate_pct.toFixed(0)}%`
              : w.code === 'CLIPPING_HIGH'
                ? `${report.clipping_pct.toFixed(2)}% clipped`
                : null;

        return (
          <div
            key={`${w.code}-${idx}`}
            title={w.detail}
            className="flex flex-wrap items-center justify-between gap-2 min-w-0"
          >
            <div className="flex flex-wrap items-center gap-1.5 min-w-0 flex-1">
              <Icon className={`w-3.5 h-3.5 shrink-0 ${iconColor}`} />
              <span
                className={`px-1.5 py-0.2 rounded-xs font-mono-num text-[9.5px] font-bold uppercase tracking-wide shrink-0 ${badgeCls}`}
              >
                {w.severity}
              </span>
              <span className="font-semibold text-[var(--text-primary)] truncate">
                {w.title}
              </span>
              {statPill && (
                <span className="px-1.5 py-0.2 rounded-xs bg-[var(--bg-elevated)] border border-[var(--border)] font-mono-num text-[10px] text-[var(--text-secondary)] shrink-0">
                  {statPill}
                </span>
              )}
              <span className="hidden xl:inline text-[10.5px] text-[var(--text-secondary)] truncate">
                — {w.detail}
              </span>
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              {w.action_param && (
                <button
                  type="button"
                  data-testid={`sanity-action-${w.action_param}`}
                  onClick={() => onAction(w.action_param!)}
                  className={`px-2 py-0.5 rounded-sm text-[10.5px] font-semibold border transition-opacity hover:opacity-90 ${
                    isCrit
                      ? 'bg-[var(--err)] text-white border-[var(--err)]'
                      : 'bg-[var(--bg-elevated)] text-[var(--text-primary)] border-[var(--border-strong)] hover:border-[var(--accent)]'
                  }`}
                >
                  {w.suggested_action}
                </button>
              )}
              {idx === 0 && onDismiss && (
                <button
                  type="button"
                  onClick={onDismiss}
                  aria-label="Dismiss sanity warning"
                  title="Dismiss warning"
                  className="p-0.5 rounded-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-elevated)]"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
};
