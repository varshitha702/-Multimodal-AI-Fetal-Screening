"use client";

import { AlertTriangle, CheckCircle2, HeartPulse, Info } from "lucide-react";

import { PanelTitle } from "@/components/console";
import { MetricCard } from "@/components/metric-card";
import type { HeartPrediction } from "@/lib/api";

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export function ctrLabel(h: HeartPrediction) {
  if (h.ctr === null) return "—";
  const sd = h.uncertainty?.ctr_sd;
  return sd != null ? `${h.ctr.toFixed(3)} ± ${sd.toFixed(3)}` : h.ctr.toFixed(3);
}

/** Metric cards and details for the heart pipeline (centre column). */
export function HeartMetrics({ h }: { h: HeartPrediction }) {
  const u = h.uncertainty;
  const c = h.cardiac_ellipse;
  const t = h.thorax_ellipse;
  return (
    <>
      <div className="grid grid-cols-2 gap-3" data-testid="heart-results">
        <MetricCard
          label="Cardiothoracic ratio"
          value={ctrLabel(h)}
          hint={h.ctr === null ? "heart or thorax not found" : h.ctr_source === "tta_mean" ? "TTA mean ± SD (8 passes)" : "single pass"}
          highlight
        />
        <MetricCard
          label="Area ratio"
          value={h.ctar !== null ? h.ctar.toFixed(3) : "—"}
          hint={h.ctar !== null && h.ctar >= 0.34 ? "at or above 0.34: review recommended (ASE 2023 normal < 0.34)" : "heart / thorax area · normal < 0.34 (ASE 2023)"}
          tone={h.ctar !== null && h.ctar >= 0.34 ? "warn" : undefined}
        />
        {u ? (
          <MetricCard
            label="Reliability"
            value={u.low_reliability ? "Low: re-scan" : "OK"}
            tone={u.low_reliability ? "warn" : "ok"}
            hint={`SD ${u.ctr_sd !== null ? u.ctr_sd.toFixed(3) : "—"} · disagreement ${pct(u.disagreement_fraction)} · ${h.inference_ms.toFixed(0)} ms`}
          />
        ) : (
          <MetricCard label="Model confidence" value={pct(h.mean_confidence)} hint={`${h.inference_ms.toFixed(0)} ms`} />
        )}
        <MetricCard label="Reference range" value="Not established" hint="value reported, never labelled abnormal" />
      </div>

      <div className="panel">
        <PanelTitle icon={<HeartPulse className="size-4 text-alarm" />}>Heart measurement details</PanelTitle>
        <dl className="grid grid-cols-2 gap-x-6 gap-y-3 p-4 text-sm sm:grid-cols-4">
          {[
            ["Heart minor axis", c ? `${(2 * c.semi_minor_px).toFixed(0)} px` : "—"],
            ["Thorax minor axis", t ? `${(2 * t.semi_minor_px).toFixed(0)} px` : "—"],
            ["Single-pass CTR", h.ctr_single_pass !== null ? h.ctr_single_pass.toFixed(3) : "—"],
            ["Heart inside thorax", pct(h.heart_inside_thorax)],
            ["Model confidence", pct(h.mean_confidence)],
            ["Image size", `${h.image_width} × ${h.image_height} px`],
            ...(u?.ctr_mean != null ? [["TTA passes", `${u.n_passes}, ${u.ctr_passes.filter((v) => v !== null).length} with a ratio`]] : []),
            ["Model", h.model_version],
          ].map(([k, v]) => (
            <div key={k}>
              <dt className="readout normal-case tracking-normal">{k}</dt>
              <dd className="font-mono text-[13px]">{v}</dd>
            </div>
          ))}
        </dl>
        <p className="border-t px-4 py-3 text-xs text-muted-foreground">
          {h.ctr_definition} No pixel spacing is needed (a ratio of lengths in the same image).
          {u && " ± is the SD over test-time-augmented passes; on the test set it does not track the per-image error, the low-reliability flag does."}
        </p>
      </div>
    </>
  );
}

/** Flags and the reference-range note (right column). */
export function HeartFindings({ h }: { h: HeartPrediction }) {
  return (
    <div className="panel">
      <PanelTitle icon={h.flags.length ? <AlertTriangle className="size-4 text-warn" /> : <CheckCircle2 className="size-4 text-ok" />}>
        {h.ctr === null ? "No cardiothoracic ratio" : "Heart and thorax segmented"}
      </PanelTitle>
      <div className="space-y-3 p-4 text-sm">
        {h.flags.length ? (
          <ul className="space-y-2">
            {h.flags.map((f) => (
              <li key={f} className="flex gap-2">
                <span className="mt-1.5 size-1.5 shrink-0 rounded-full bg-warn" />
                <span>{f}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-muted-foreground">
            <span className="font-medium text-foreground">Quality checks passed.</span> Heart inside the thorax, confident
            segmentation, thorax fully in view.
          </p>
        )}
        <p className="flex gap-2 rounded-lg border border-dashed p-3 text-xs text-muted-foreground" data-testid="reference-note">
          <Info className="mt-0.5 size-3.5 shrink-0" /> {h.reference_range}
        </p>
      </div>
    </div>
  );
}
