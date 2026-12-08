"use client";

// FHR trace (1-s means of the uploaded CSV, signal loss left as gaps) with the FIGO 2015 baseline per minute from the
// API and the 110-160 bpm normal-baseline band (FIGO 2015, 4.1.1).
const W = 760;
const H = 220;
const PAD = { l: 44, r: 12, t: 10, b: 28 };
const Y_MIN = 50;
const Y_MAX = 210;

/** Parse a CTG CSV in the browser (same layout the API accepts) into 1-s mean FHR values (NaN = signal loss). */
export function fhrPerSecond(text: string, fsDefault = 4): number[] {
  const rows = text.trim().split(/\r?\n/).map((r) => r.split(","));
  let header: string[] | null = null;
  if (rows.length && rows[0].some((c) => Number.isNaN(Number(c)))) header = rows.shift()!.map((c) => c.trim().toLowerCase());
  const fi = header ? header.indexOf("fhr") : rows[0]?.length === 2 ? 1 : 0;
  const ti = header ? ["time_s", "time", "t"].map((n) => header!.indexOf(n)).find((i) => i >= 0) ?? -1 : rows[0]?.length === 2 ? 0 : -1;
  const fs = ti >= 0 && rows.length > 1 ? 1 / (Number(rows[1][ti]) - Number(rows[0][ti])) : fsDefault;
  const n = Math.max(1, Math.round(fs));
  const out: number[] = [];
  for (let i = 0; i < rows.length; i += n) {
    const vals = rows.slice(i, i + n).map((r) => Number(r[fi])).filter((v) => Number.isFinite(v) && v > 0);
    out.push(vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : NaN);
  }
  return out;
}

export function FhrTrace({ perSecond, baselinePerMin }: { perSecond: number[]; baselinePerMin: (number | null)[] }) {
  const minutes = Math.max(perSecond.length / 60, baselinePerMin.length, 1);
  const x = (m: number) => PAD.l + (m / minutes) * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - (Math.min(Math.max(v, Y_MIN), Y_MAX) - Y_MIN) / (Y_MAX - Y_MIN)) * (H - PAD.t - PAD.b);
  let d = "";
  perSecond.forEach((v, i) => {
    if (!Number.isFinite(v)) return;
    const pen = i === 0 || !Number.isFinite(perSecond[i - 1]) ? "M" : "L";
    d += `${pen}${x(i / 60).toFixed(1)},${y(v).toFixed(1)}`;
  });
  let base = "";
  baselinePerMin.forEach((v, i) => {
    if (v === null) return;
    const pen = i === 0 || baselinePerMin[i - 1] === null ? "M" : "L";
    base += `${pen}${x(i + 0.5).toFixed(1)},${y(v).toFixed(1)}`;
  });
  const step = minutes > 60 ? 20 : 10;
  return (
    <figure data-testid="fhr-trace">
      <svg viewBox={`0 0 ${W} ${H}`} className="chart-paper h-auto w-full border-[1.5px] border-foreground/40" role="img" aria-label="Fetal heart-rate trace with the FIGO baseline">
        <rect x={PAD.l} width={W - PAD.l - PAD.r} y={y(160)} height={y(110) - y(160)} className="fill-primary/10" />
        {[60, 110, 160, 200].map((v) => (
          <g key={v}>
            <line x1={PAD.l} x2={W - PAD.r} y1={y(v)} y2={y(v)} className={v === 110 || v === 160 ? "stroke-primary/40" : "stroke-border"} strokeDasharray={v === 110 || v === 160 ? "4 3" : undefined} />
            <text x={PAD.l - 6} y={y(v) + 4} textAnchor="end" className="fill-muted-foreground text-[10px]">{v}</text>
          </g>
        ))}
        {Array.from({ length: Math.floor(minutes / step) + 1 }, (_, i) => i * step).map((m) => (
          <text key={m} x={x(m)} y={H - 10} textAnchor="middle" className="fill-muted-foreground text-[10px]">{m}</text>
        ))}
        <path d={d} className="fill-none stroke-foreground" strokeWidth={1.1} />
        <path d={base} className="fill-none stroke-primary" strokeWidth={2.5} />
      </svg>
      <figcaption className="mt-1 text-xs text-muted-foreground">
        x: minutes, y: bpm. Ink: FHR (1-s means; gaps = signal loss). Blue: FIGO baseline per minute (API). Band: 110–160 bpm normal baseline (FIGO 2015, 4.1.1).
      </figcaption>
    </figure>
  );
}
