"use client";

import trace from "@/lib/hero-trace.json";

// The landing page opens on a real record: 20 minutes of CTU-UHB 1004 (first stage), at 1 Hz, with the FIGO 2015
// analysis of exactly this window from ml/figo.py (scripts/make_web_samples.py). Every handwritten note quotes it.
const W = 1200;
const H = 300;
const PAD = { l: 46, r: 16, t: 18, b: 30 };
const Y0 = 100;
const Y1 = 170;
const n = trace.fhr.length;
const x = (s: number) => PAD.l + (s / (n - 1)) * (W - PAD.l - PAD.r);
const y = (v: number) => PAD.t + (1 - (v - Y0) / (Y1 - Y0)) * (H - PAD.t - PAD.b);

function path(): string {
  let d = "";
  trace.fhr.forEach((v, i) => {
    if (v === null) return;
    d += `${i === 0 || trace.fhr[i - 1] === null ? "M" : "L"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
  });
  return d;
}
const D = path();

export function ChartHero() {
  const acc = trace.accelerations[0];
  const peak = acc ? (trace.fhr[Math.round(acc.peak_s)] ?? trace.baseline_bpm + acc.amplitude_bpm) : null;
  return (
    <figure className="relative" data-testid="hero-chart">
      <div className="perforated relative border-y-[1.5px] border-foreground bg-card py-0 pl-6 shadow-chart-lg">
        <svg viewBox={`0 0 ${W} ${H}`} className="chart-paper block h-auto w-full" role="img"
          aria-label={`Real fetal heart-rate trace, ${trace.source}: baseline ${trace.baseline_bpm} bpm, FIGO 2015 ${trace.figo_category}`}>
          {/* FIGO 2015 normal-baseline band */}
          <rect x={PAD.l} y={y(160)} width={W - PAD.l - PAD.r} height={y(110) - y(160)} className="fill-primary/[0.06]" />
          {[110, 120, 130, 140, 150, 160].map((v) => (
            <text key={v} x={PAD.l - 8} y={y(v) + 4} textAnchor="end" className="fill-muted-foreground font-mono text-[11px]">{v}</text>
          ))}
          {[0, 5, 10, 15, 20].map((m) => (
            <text key={m} x={x(m * 60)} y={H - 8} textAnchor={m === 0 ? "start" : m === 20 ? "end" : "middle"} className="fill-muted-foreground font-mono text-[11px]">
              {m + 15} min
            </text>
          ))}
          {/* baseline from ml/figo.py, in blue pen */}
          <line x1={PAD.l} x2={W - PAD.r} y1={y(trace.baseline_bpm)} y2={y(trace.baseline_bpm)}
            className="stroke-primary" strokeWidth={1.6} strokeDasharray="10 6" />
          {/* the trace itself, drawing in */}
          <path d={D} fill="none" className="animate-draw stroke-foreground" strokeWidth={1.6} strokeLinejoin="round"
            style={{ ["--len" as string]: 9000 }} />
          {/* acceleration, circled by hand */}
          {acc && peak !== null && (
            <g className="animate-ink" style={{ animationDelay: "2.4s" }}>
              <ellipse cx={x((acc.start_s + acc.end_s) / 2)} cy={y(peak) + 10} rx={(x(acc.end_s) - x(acc.start_s)) / 2 + 14} ry={30}
                fill="none" className="stroke-primary" strokeWidth={2} transform={`rotate(-4 ${x(acc.peak_s)} ${y(peak)})`} />
            </g>
          )}
        </svg>
        {/* handwritten notes (HTML so the handwriting face renders crisply) */}
        {acc && (
          <p className="hand animate-ink absolute text-[clamp(1rem,2.2vw,1.7rem)]" style={{ left: "9%", top: "2%", animationDelay: "2.6s" }}>
            ↙ acceleration, +{acc.amplitude_bpm} bpm
          </p>
        )}
        <p className="hand animate-ink absolute text-[clamp(1rem,2.2vw,1.7rem)]" style={{ right: "4%", top: "26%", animationDelay: "3.4s" }}>
          baseline {Math.round(trace.baseline_bpm)} bpm ↓
        </p>
        <p className="hand animate-ink absolute text-[clamp(1rem,2vw,1.5rem)]" style={{ left: "38%", bottom: "16%", animationDelay: "4.2s" }}>
          variability {trace.variability_bpm} bpm, no decelerations
        </p>
        <span className="stamp stamp-lg animate-thump absolute right-[5%] top-[60%] bg-card/80 text-ok" style={{ animationDelay: "5.4s" }}>
          FIGO 2015 · {trace.figo_category}
        </span>
      </div>
      <figcaption className="mt-3 flex flex-wrap justify-between gap-2 pl-6 font-mono text-[11px] text-muted-foreground">
        <span>Real data: {trace.source} ({trace.licence}). Fetal heart rate, bpm. Shaded: 110–160 bpm (FIGO 2015).</span>
        <span>Notes and stamp computed by <code>ml/figo.py</code> on this window.</span>
      </figcaption>
    </figure>
  );
}
