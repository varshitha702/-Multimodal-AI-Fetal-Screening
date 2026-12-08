"use client";

import { useState } from "react";

import type { Series, SeriesPoint, Timeline } from "@/lib/pregnancy";
import { cn } from "@/lib/utils";

// Small multiples on one shared gestational-age axis (one measure per panel, never two y-scales).
const W = 720;
const H = 120;
const PAD = { l: 52, r: 64, t: 12, b: 22 };
const GA_MIN = 8;
const GA_MAX = 42;
const gx = (w: number) => PAD.l + ((Math.min(Math.max(w, GA_MIN), GA_MAX) - GA_MIN) / (GA_MAX - GA_MIN)) * (W - PAD.l - PAD.r);

function domain(s: Series): [number, number] {
  const vals = s.points.map((p) => p.value);
  if (s.band) vals.push(...s.band);
  if (s.key === "maternal_p_high") return [0, 1];
  if (s.key === "hc_centile") return [0, 100];
  let lo = Math.min(...vals);
  let hi = Math.max(...vals);
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.15;
  lo -= pad;
  hi += pad;
  return [lo, hi];
}

const fmt = (s: Series, v: number) =>
  s.unit === "bpm" ? `${v.toFixed(0)} bpm` : s.unit === "centile" ? `centile ${v.toFixed(1)}` : v.toFixed(s.unit === "probability" ? 2 : 3);

function Panel({ s, todayWeeks }: { s: Series; todayWeeks: number | null }) {
  const [lo, hi] = domain(s);
  const y = (v: number) => PAD.t + (1 - (v - lo) / (hi - lo)) * (H - PAD.t - PAD.b);
  const sources = [...new Set(s.points.map((p) => p.module))];
  const path = (pts: SeriesPoint[]) => pts.map((p, i) => `${i ? "L" : "M"}${gx(p.ga_weeks).toFixed(1)},${y(p.value).toFixed(1)}`).join(" ");
  const last = s.points.at(-1);
  return (
    <figure className="border-[1.5px] border-foreground/25 bg-card p-3" data-testid={`series-${s.key}`}>
      <figcaption className="mb-1 flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
        <span className="font-display text-base font-semibold">{s.label}</span>
        <span className="text-xs text-muted-foreground">{s.reference}</span>
      </figcaption>
      {s.points.length === 0 ? (
        <p className="py-6 text-center text-xs text-muted-foreground">Not measured yet</p>
      ) : (
        <svg viewBox={`0 0 ${W} ${H}`} className="chart-paper h-auto w-full" role="img"
          aria-label={`${s.label}: ${s.points.map((p) => `${fmt(s, p.value)} at ${p.ga_weeks.toFixed(1)} weeks`).join("; ")}`}>
          {s.band && (
            <rect x={PAD.l} width={W - PAD.l - PAD.r} y={y(Math.min(s.band[1], hi))}
              height={Math.max(0, y(Math.max(s.band[0], lo)) - y(Math.min(s.band[1], hi)))} className="fill-primary/10" />
          )}
          {s.band?.map((b) =>
            b > lo && b < hi ? (
              <g key={b}>
                <line x1={PAD.l} x2={W - PAD.r} y1={y(b)} y2={y(b)} className="stroke-primary/40" strokeDasharray="4 3" />
                <text x={PAD.l - 6} y={y(b) + 4} textAnchor="end" className="fill-muted-foreground text-[10px]">{b}</text>
              </g>
            ) : null,
          )}
          <line x1={PAD.l} x2={W - PAD.r} y1={H - PAD.b} y2={H - PAD.b} className="stroke-border" />
          {[12, 16, 20, 24, 28, 32, 36, 40].map((w) => (
            <text key={w} x={gx(w)} y={H - 6} textAnchor="middle" className="fill-muted-foreground text-[10px]">{w}</text>
          ))}
          {todayWeeks !== null && todayWeeks <= GA_MAX && (
            <line x1={gx(todayWeeks)} x2={gx(todayWeeks)} y1={PAD.t} y2={H - PAD.b} className="stroke-muted-foreground/50" strokeDasharray="2 3" />
          )}
          {sources.map((m) => (
            <path key={m} d={path(s.points.filter((p) => p.module === m))} className="fill-none stroke-primary" strokeWidth={2} />
          ))}
          {s.points.map((p) => {
            const cx = gx(p.ga_weeks);
            const cy = y(p.value);
            const cls = p.flagged ? "fill-warn" : "fill-primary";
            return (
              <g key={`${p.visit_id}-${p.module}`}>
                <circle cx={cx} cy={cy} r={12} className="fill-transparent" />
                {p.module === "heartbeat" ? (
                  <rect x={cx - 5} y={cy - 5} width={10} height={10} rx={2} className={cls} stroke="hsl(var(--card))" strokeWidth={2} />
                ) : (
                  <circle cx={cx} cy={cy} r={5.5} className={cls} stroke="hsl(var(--card))" strokeWidth={2} />
                )}
                <title>{`${fmt(s, p.value)} at ${p.ga_weeks.toFixed(1)} weeks (${p.visit_date})${p.flagged ? ", outside the reference" : ""}`}</title>
              </g>
            );
          })}
          {last && (
            <text x={gx(last.ga_weeks) + 9} y={y(last.value) + 4} className="fill-foreground text-[11px]">{fmt(s, last.value)}</text>
          )}
        </svg>
      )}
      {s.key === "fhr" && s.points.length > 0 && (
        <p className="mt-1 text-[11px] text-muted-foreground">● CTG baseline · ■ recording median · amber = outside the band</p>
      )}
    </figure>
  );
}

/** Per-patient timeline, heart first; x = gestational weeks; shaded band = cited reference range. */
export function TimelineChart({ timeline }: { timeline: Timeline }) {
  const [table, setTable] = useState(false);
  const today = timeline.ga_days_today === null ? null : timeline.ga_days_today / 7;
  return (
    <div className="space-y-3" data-testid="timeline">
      <div className="flex items-center justify-between">
        <p className="text-xs text-muted-foreground">
          x-axis: gestational age (weeks); dotted line: today. Measurements that need a repeat are left out.
        </p>
        <button className="text-xs text-primary underline-offset-4 hover:underline print:hidden" onClick={() => setTable((t) => !t)}>
          {table ? "Show charts" : "Show as table"}
        </button>
      </div>
      {table ? (
        <table className="w-full text-sm" data-testid="timeline-table">
          <thead className="text-left text-xs text-muted-foreground">
            <tr><th className="py-1">Measure</th><th>GA (weeks)</th><th>Date</th><th>Value</th><th>Reference</th></tr>
          </thead>
          <tbody>
            {timeline.series.flatMap((s) =>
              s.points.map((p) => (
                <tr key={`${s.key}-${p.visit_id}-${p.module}`} className={cn("border-t", p.flagged && "text-warn")}>
                  <td className="py-1">{s.label}</td>
                  <td>{p.ga_weeks.toFixed(1)}</td>
                  <td>{p.visit_date}</td>
                  <td>{fmt(s, p.value)}{p.flagged ? " (outside)" : ""}</td>
                  <td>{s.band ? `${s.band[0]}–${s.band[1]}` : "none"}</td>
                </tr>
              )),
            )}
          </tbody>
        </table>
      ) : (
        <div className="grid gap-3">
          {timeline.series.map((s) => (
            <Panel key={s.key} s={s} todayWeeks={today} />
          ))}
        </div>
      )}
    </div>
  );
}
