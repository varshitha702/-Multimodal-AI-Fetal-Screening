import { MODULE_LABEL, type ModuleResult } from "@/lib/pregnancy";

const pct = (v: number) => `${Math.round(v * 100)} %`;

/** One-line headline of a stored module result (doctor view). */
export function resultText(r: ModuleResult): string {
  switch (r.module) {
    case "ctg":
      return [
        `FIGO 2015: ${(r.figo_category ?? "not assessable").replace("_", " ")}`,
        r.fhr_baseline_bpm !== null ? `baseline ${r.fhr_baseline_bpm.toFixed(0)} bpm` : null,
        r.signal_loss_pct !== null ? `signal loss ${r.signal_loss_pct.toFixed(1)} %` : null,
      ].filter(Boolean).join(" · ");
    case "heartbeat":
      return [
        r.fhr_bpm !== null ? `FHR ${r.fhr_bpm.toFixed(0)} bpm (median of 10-s windows)` : "no heart rate found",
        r.fhr_coverage !== null ? `rate found in ${pct(r.fhr_coverage)} of windows` : null,
      ].filter(Boolean).join(" · ");
    case "heart_us":
      if (r.ctr === null) return "heart or thorax not found";
      return [
        `area ratio ${r.ctar?.toFixed(3) ?? "n/a"} (normal < 0.34, ASE 2023)`,
        `CTR ${r.ctr.toFixed(3)} (information only)`,
        r.low_reliability ? "low reliability (TTA)" : null,
      ].filter(Boolean).join(" · ");
    case "head_us":
      return [
        r.hc_mm !== null ? `HC ${r.hc_mm.toFixed(1)} mm` : "HC not measured (no pixel spacing)",
        r.hc_centile !== null ? `centile ${r.hc_centile.toFixed(1)} (INTERGROWTH-21st)` : null,
        r.plane_ok === false ? "plane not confirmed" : r.plane_ok === null ? "plane check unavailable" : null,
        r.low_reliability ? "low reliability (TTA)" : null,
      ].filter(Boolean).join(" · ");
    case "maternal":
      return `${r.maternal_risk ?? "n/a"} (P(high) ${r.maternal_p_high?.toFixed(2) ?? "n/a"}; context, not a diagnosis)`;
  }
}

export function ResultLine({ r }: { r: ModuleResult }) {
  return (
    <li className="flex flex-col gap-0.5 sm:flex-row sm:gap-3" data-testid={`result-${r.module}`}>
      <span className="w-40 shrink-0 font-medium">{MODULE_LABEL[r.module]}</span>
      <span className="text-muted-foreground">
        {resultText(r)}
        {r.source && <span className="ml-1 font-mono text-[11px] text-muted-foreground/70">[{r.source}]</span>}
      </span>
    </li>
  );
}
