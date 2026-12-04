import { dataUrl, formatGa, type AnalyzeResponse, type CtgPrediction, type ScreeningSummary } from "@/lib/api";

interface Props {
  analysis: AnalyzeResponse;
  originalUrl: string;
  fileName: string;
  ctg?: CtgPrediction | null;
  summary?: ScreeningSummary | null;
}

type Row = [string, string];

function heartRows(a: AnalyzeResponse): Row[] {
  const h = a.heart!;
  const u = h.uncertainty;
  return [
    ["Cardiothoracic ratio", h.ctr !== null ? `${h.ctr.toFixed(3)}${u?.ctr_sd != null ? ` ± ${u.ctr_sd.toFixed(3)} (SD over ${u.n_passes} TTA passes)` : ""}` : "not measured (heart or thorax not found)"],
    ["Single-pass CTR", h.ctr_single_pass !== null ? h.ctr_single_pass.toFixed(3) : "—"],
    ["Area ratio", h.ctar !== null ? h.ctar.toFixed(3) : "—"],
    ["Reference range", h.reference_range],
    ...(u
      ? ([["Reliability", u.low_reliability ? `LOW, re-scan recommended: ${u.reasons.join(" ")}` : `OK (SD ${u.ctr_sd?.toFixed(3) ?? "—"}, disagreement ${(u.disagreement_fraction * 100).toFixed(1)}%)`]] as Row[])
      : []),
    ["Model confidence", `${(h.mean_confidence * 100).toFixed(1)}%`],
    ["Model version", h.model_version],
  ];
}

function headRows(a: AnalyzeResponse): Row[] {
  const r = a.head!;
  const e = r.ellipse;
  return [
    ["Pixel spacing", r.pixel_size_mm ? `${r.pixel_size_mm} mm/px` : "not provided"],
    ["Plane check", `${r.plane_check.status.toUpperCase()}${r.plane_check.overridden ? " (overridden)" : ""}: ${r.plane_check.message}`],
    ["Head circumference", r.head_circumference_mm !== null ? `${r.head_circumference_mm.toFixed(1)} mm${r.uncertainty?.hc_sd_mm != null ? ` ± ${r.uncertainty.hc_sd_mm.toFixed(1)} mm (SD over ${r.uncertainty.n_passes} TTA passes)` : ""}` : "—"],
    ...(r.uncertainty
      ? ([["Reliability", r.uncertainty.low_reliability ? `LOW, re-scan recommended: ${r.uncertainty.reasons.join(" ")}` : `OK (CV ${r.uncertainty.hc_cv_percent?.toFixed(2) ?? "—"}%, disagreement ${(r.uncertainty.disagreement_fraction * 100).toFixed(1)}%)`]] as Row[])
      : []),
    ["Ellipse diameters", e?.semi_major_mm ? `${(2 * e.semi_major_mm).toFixed(1)} × ${(2 * e.semi_minor_mm!).toFixed(1)} mm` : "—"],
    ...(r.growth
      ? ([
          ["Gestational age", `${formatGa(r.growth.gestational_age_weeks)} weeks`],
          ["HC centile (INTERGROWTH-21st)", `${r.growth.centile.toFixed(1)} (z ${r.growth.z_score.toFixed(2)}); median ${r.growth.median_mm.toFixed(1)} mm, 3rd–97th ${r.growth.p3_mm.toFixed(1)}–${r.growth.p97_mm.toFixed(1)} mm`],
        ] as Row[])
      : []),
    ["Model confidence", `${(r.quality.mean_confidence * 100).toFixed(1)}%`],
    ["Model version", r.model_version],
  ];
}

/** Report layout that is only visible when printing (Ctrl+P / "Print report" -> Save as PDF). Heart first. */
export function PrintReport({ analysis, originalUrl, fileName, ctg, summary }: Props) {
  const heart = analysis.heart;
  const head = analysis.head;
  const overlay = heart?.overlay_png_base64 ?? head?.overlay_png_base64;
  const size = heart ?? head;
  const rows: Row[] = [
    ["Image", `${fileName}${size ? ` (${size.image_width} × ${size.image_height} px)` : ""}`],
    ["Image type", `${analysis.routing.analysis_type.toUpperCase()}${analysis.routing.overridden ? " (chosen by the user)" : ""}: ${analysis.routing.message}`],
    ...(heart ? heartRows(analysis) : head ? headRows(analysis) : []),
  ];
  const flags = heart?.flags ?? head?.quality.flags ?? [];
  return (
    <article className="hidden text-black print:block" data-testid="print-report">
      <header className="mb-4 flex items-end justify-between border-b-2 border-black pb-2">
        <div>
          <h1 className="text-2xl font-bold">CarmentaAI · Fetal Heart &amp; Health Screening report</h1>
          <p className="text-sm">Heart first: heart (CTR, fetal heart rate) → growth (HC) → image quality · research prototype</p>
        </div>
        <p className="text-sm">{new Date().toLocaleString()}</p>
      </header>
      <p className="mb-4 border border-black p-2 text-sm font-semibold">{analysis.disclaimer}</p>

      {summary && (
        <div className="mb-4 border-2 border-black p-2 text-sm" data-testid="print-summary">
          <p className="font-bold">{summary.title ?? "Fetal health summary"}: {summary.level}</p>
          {(summary.sections ?? []).map((s) => (
            <div key={s.name} className="mt-1">
              <p className="font-semibold">{s.name}</p>
              {s.findings.map((d) => (
                <p key={d.rule + d.input}>
                  {d.input}: {d.finding} ({d.rule}, {d.level})
                </p>
              ))}
              {s.informational.map((i) => (
                <p key={i}>{i}</p>
              ))}
              {s.not_assessed.length > 0 && <p>Not assessed: {s.not_assessed.join("; ")}.</p>}
            </div>
          ))}
          <p className="mt-1 text-xs">{summary.caveats[0]}</p>
        </div>
      )}

      <div className="mb-4 grid grid-cols-2 gap-4">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={originalUrl} alt="Original" className="w-full border" />
        {/* eslint-disable-next-line @next/next/no-img-element */}
        {overlay && <img src={dataUrl(overlay)} alt="Overlay" className="w-full border" />}
      </div>
      <h2 className="font-semibold">{heart ? "Heart ultrasound" : "Head ultrasound"}</h2>
      <table className="mb-4 w-full border-collapse text-sm">
        <tbody>
          {rows.map(([k, v]) => (
            <tr key={k} className="border-b">
              <th className="w-1/3 py-1 pr-4 text-left font-semibold">{k}</th>
              <td className="py-1">{v}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {flags.length > 0 && (
        <>
          <h2 className="font-semibold">Quality warnings</h2>
          <ul className="mb-4 list-disc pl-5 text-sm">
            {flags.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
        </>
      )}
      {ctg && (
        <>
          <h2 className="font-semibold">Fetal heart rate (CTG)</h2>
          <p className="mb-2 text-sm">
            {ctg.predicted_class} (Normal {(ctg.probabilities.Normal * 100).toFixed(1)}%, Suspect {(ctg.probabilities.Suspect * 100).toFixed(1)}%,
            Pathological {(ctg.probabilities.Pathological * 100).toFixed(1)}%). Top factors:{" "}
            {ctg.top_factors
              .slice(0, 3)
              .map((f) => `${f.feature} = ${Number(f.value.toPrecision(4))} (${f.shap > 0 ? "+" : ""}${f.shap.toFixed(2)})`)
              .join(", ")}
            .
          </p>
        </>
      )}
      <p className="text-xs">
        {heart
          ? "Method: two-channel U-Net (heart, thorax) trained on the FOCUS four-chamber dataset (Wu et al., Zenodo 14597550); ellipses fitted to both regions; CTR = heart minor axis / thorax minor axis, as defined by FOCUS."
          : "Method: U-Net segmentation, ellipse fit, perimeter by Ramanujan's approximation × pixel spacing. Trained on the HC18 dataset (van den Heuvel et al., PLoS ONE 2018)."}
        {head?.growth && " Centile: INTERGROWTH-21st fetal growth standard (Papageorghiou et al., Lancet 2014;384:869-79); a comparison with a population standard, not a diagnosis."}
      </p>
    </article>
  );
}
