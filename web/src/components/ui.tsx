/**
 * Shared UI primitives.
 *
 * Deliberately small and unstyled-by-default rather than a component library.
 * The console has five pages; a dependency here would cost more than it saves,
 * and these encode project-specific meaning (risk bands, PSI thresholds) that no
 * generic library knows about.
 */

import type { ReactNode } from "react";
import type { DriftStatus, RiskBand } from "@/types/api";

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}

/* -------------------------------------------------------------- formatting */

export const fmt = {
  /** Currency. Fraud amounts are read at a glance, so no trailing noise. */
  money: (value: number): string =>
    new Intl.NumberFormat("en-GB", {
      style: "currency",
      currency: "GBP",
      maximumFractionDigits: 2,
    }).format(value),

  percent: (value: number, digits = 2): string => `${(value * 100).toFixed(digits)}%`,

  number: (value: number, digits = 0): string =>
    new Intl.NumberFormat("en-GB", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(value),

  /** Compact relative time. A queue of absolute timestamps is unreadable. */
  ago: (iso: string): string => {
    const seconds = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
    if (seconds < 60) return `${Math.floor(seconds)}s ago`;
    if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
    if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`;
    return `${Math.floor(seconds / 86400)}d ago`;
  },

  time: (iso: string): string =>
    new Date(iso).toLocaleTimeString("en-GB", { hour12: false }),
};

/* ------------------------------------------------------------------- bands */

const BAND_STYLES: Record<RiskBand, string> = {
  approve: "bg-band-approve/12 text-band-approve border-band-approve/30",
  challenge: "bg-band-challenge/12 text-band-challenge border-band-challenge/30",
  review: "bg-band-review/12 text-band-review border-band-review/30",
  block: "bg-band-block/12 text-band-block border-band-block/30",
};

export const BAND_COLOR: Record<RiskBand, string> = {
  approve: "var(--color-band-approve)",
  challenge: "var(--color-band-challenge)",
  review: "var(--color-band-review)",
  block: "var(--color-band-block)",
};

export function BandChip({ band, size = "sm" }: { band: RiskBand; size?: "sm" | "md" }) {
  return (
    <span
      className={cx(
        "inline-flex items-center rounded border font-medium uppercase tracking-wide",
        size === "sm" ? "px-1.5 py-0.5 text-[10px]" : "px-2.5 py-1 text-xs",
        BAND_STYLES[band],
      )}
    >
      {band}
    </span>
  );
}

/* ------------------------------------------------------------------- drift */

const DRIFT_STYLES: Record<DriftStatus, string> = {
  stable: "text-band-approve",
  moderate: "text-band-challenge",
  significant: "text-band-block",
  insufficient_data: "text-ink-400",
};

export function DriftBadge({ status }: { status: DriftStatus }) {
  const label = status === "insufficient_data" ? "insufficient data" : status;
  return <span className={cx("text-xs font-medium", DRIFT_STYLES[status])}>{label}</span>;
}

/* ------------------------------------------------------------------ layout */

export function Card({
  title,
  subtitle,
  actions,
  children,
  className,
}: {
  title?: string;
  subtitle?: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section
      className={cx(
        "rounded-lg border border-ink-700 bg-ink-900 overflow-hidden",
        className,
      )}
    >
      {(title || actions) && (
        <header className="flex items-start justify-between gap-4 border-b border-ink-800 px-4 py-3">
          <div>
            {title && <h2 className="text-sm font-semibold text-ink-100">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs text-ink-400">{subtitle}</p>}
          </div>
          {actions}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Stat({
  label,
  value,
  hint,
  tone = "default",
}: {
  label: string;
  value: string;
  hint?: string;
  tone?: "default" | "good" | "warn" | "bad";
}) {
  const tones = {
    default: "text-ink-100",
    good: "text-band-approve",
    warn: "text-band-challenge",
    bad: "text-band-block",
  };
  return (
    <div className="rounded-lg border border-ink-700 bg-ink-900 px-4 py-3">
      <div className="text-[11px] uppercase tracking-wider text-ink-400">{label}</div>
      <div className={cx("mt-1 text-2xl font-semibold tabular", tones[tone])}>{value}</div>
      {hint && <div className="mt-0.5 text-xs text-ink-500">{hint}</div>}
    </div>
  );
}

export function Empty({ message, hint }: { message: string; hint?: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-1 px-4 py-12 text-center">
      <p className="text-sm text-ink-300">{message}</p>
      {hint && <p className="max-w-md text-xs text-ink-500">{hint}</p>}
    </div>
  );
}

export function Spinner({ label = "Loading" }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 px-4 py-8 text-sm text-ink-400">
      <span
        className="size-3 animate-spin rounded-full border-2 border-ink-600 border-t-accent"
        aria-hidden
      />
      {label}…
    </div>
  );
}

export function ErrorNote({ error }: { error: unknown }) {
  const message = error instanceof Error ? error.message : String(error);
  return (
    <div className="rounded-lg border border-band-block/40 bg-band-block/10 px-4 py-3 text-sm text-band-block">
      {message}
    </div>
  );
}

/** Connection indicator for the live stream. */
export function StreamPill({ state }: { state: string }) {
  const styles: Record<string, string> = {
    open: "bg-band-approve/12 text-band-approve border-band-approve/30",
    connecting: "bg-band-challenge/12 text-band-challenge border-band-challenge/30",
    closed: "bg-ink-800 text-ink-400 border-ink-600",
    error: "bg-band-block/12 text-band-block border-band-block/30",
  };
  return (
    <span
      className={cx(
        "inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium",
        styles[state] ?? styles.closed,
      )}
    >
      <span
        className={cx(
          "size-1.5 rounded-full",
          state === "open" ? "bg-band-approve animate-pulse" : "bg-current",
        )}
        aria-hidden
      />
      {state === "open" ? "live" : state}
    </span>
  );
}

/** A labelled horizontal bar. Used for band mix and category breakdowns. */
export function BarRow({
  label,
  value,
  total,
  color,
  suffix,
}: {
  label: string;
  value: number;
  total: number;
  color: string;
  suffix?: string;
}) {
  const pct = total > 0 ? (value / total) * 100 : 0;
  return (
    <div className="flex items-center gap-3 py-1">
      <span className="w-24 shrink-0 text-xs text-ink-300">{label}</span>
      <div className="h-2 flex-1 overflow-hidden rounded-full bg-ink-800">
        <div
          className="h-full rounded-full transition-[width] duration-500"
          style={{ width: `${pct}%`, backgroundColor: color }}
        />
      </div>
      <span className="w-20 shrink-0 text-right text-xs tabular text-ink-300">
        {fmt.number(value)}
        {suffix}
      </span>
    </div>
  );
}
