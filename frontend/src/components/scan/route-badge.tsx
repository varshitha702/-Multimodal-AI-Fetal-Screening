"use client";

import { Brain, HeartPulse, Loader2, RotateCcw } from "lucide-react";

import type { RequestedAnalysis, Routing } from "@/lib/api";
import { cn } from "@/lib/utils";

const STYLE = {
  heart: { label: "HEART", title: "Heart view detected", icon: HeartPulse, box: "border-alarm/40 bg-alarm/[0.06]", pill: "bg-alarm text-white", icon_c: "text-alarm" },
  head: { label: "HEAD", title: "Head (trans-thalamic) detected", icon: Brain, box: "border-echo/40 bg-echo/[0.06]", pill: "bg-echo text-black", icon_c: "text-echo" },
  rejected: { label: "RE-ACQUIRE", title: "Not a heart or head standard view", icon: RotateCcw, box: "border-warn/50 bg-warn/[0.06]", pill: "bg-warn text-black", icon_c: "text-warn" },
} as const;

const pct = (v: number | null) => (v === null ? "—" : `${(v * 100).toFixed(0)}%`);

/** "What is this image?" Routing result shown before any measurement, with the option to choose explicitly. */
export function RouteBadge({
  routing,
  onChoose,
  busy,
}: {
  routing: Routing;
  onChoose: (a: RequestedAnalysis) => void;
  busy: RequestedAnalysis | null;
}) {
  const s = STYLE[routing.analysis_type];
  const Icon = s.icon;
  const alternatives = (["heart", "head"] as const).filter((a) => a !== routing.analysis_type);
  return (
    <div className={cn("rounded-2xl border p-4", s.box)} data-testid="route-badge" data-route={routing.analysis_type}>
      <div className="flex items-center gap-3">
        <Icon className={cn("size-6 shrink-0", s.icon_c)} aria-hidden />
        <span className={cn("rounded px-2 py-0.5 text-xs font-bold tracking-wide", s.pill)}>{s.label}</span>
        <p className="min-w-0 flex-1 font-semibold leading-tight">{routing.overridden ? `Analysed as ${routing.analysis_type} (your choice)` : s.title}</p>
      </div>
      {routing.detected !== "unavailable" && routing.p_thorax !== null && (
        <dl className="mt-3 grid grid-cols-2 gap-2 font-mono text-[11px]">
          <div className="rounded-md border bg-card/50 px-2 py-1">
            <dt className="text-muted-foreground">P(thorax)</dt>
            <dd>
              {pct(routing.p_thorax)} <span className="text-muted-foreground">/ ≥ {pct(routing.heart_threshold)}</span>
            </dd>
          </div>
          <div className="rounded-md border bg-card/50 px-2 py-1">
            <dt className="text-muted-foreground">P(trans-thalamic)</dt>
            <dd>
              {pct(routing.tt_probability)} <span className="text-muted-foreground">/ ≥ {pct(routing.tt_threshold)}</span>
            </dd>
          </div>
        </dl>
      )}
      <p className="mt-3 text-sm">{routing.message}</p>
      <div className="mt-3 flex flex-wrap items-center gap-2 print:hidden">
        <span className="text-xs text-muted-foreground">Not right?</span>
        {alternatives.map((a) => (
          <button
            key={a}
            type="button"
            onClick={() => onChoose(a)}
            disabled={busy !== null}
            data-testid={`choose-${a}`}
            className="inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-xs hover:border-primary/50 disabled:opacity-50"
          >
            {busy === a && <Loader2 className="size-3 animate-spin" />} Analyse as {a}
          </button>
        ))}
      </div>
    </div>
  );
}
