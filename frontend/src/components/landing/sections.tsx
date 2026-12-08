"use client";

import { Activity, ArrowRight, Crosshair, GitMerge, HeartPulse, ShieldCheck, Sigma, Waves } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";

import { spotlightHandler, useCountUp, useInView, useReveal } from "@/lib/hooks";
import { cn } from "@/lib/utils";

// Every number on this page comes from outputs/*.json in the repository (held-out evaluations).
const STAGES = [
  {
    id: "route",
    icon: ShieldCheck,
    title: "Route",
    tag: "EfficientNet-B0 · heart / head / re-acquire",
    body: "First question: what does this image show? A classifier trained on FETAL_PLANES_DB (split by patient) sends thorax views to the heart pipeline, trans-thalamic heads to the head pipeline, and asks for anything else to be re-acquired. The heart threshold was fixed on validation data.",
    metric: "96.8 %",
    metricLabel: "of unseen FOCUS heart images routed to heart · 0.4 % false heart",
  },
  {
    id: "heart",
    icon: HeartPulse,
    title: "Heart",
    tag: "Two-channel U-Net · FOCUS",
    body: "Heart and thorax are segmented together, ellipses are fitted to both, and the cardiothoracic ratio is their minor-axis ratio, exactly as the FOCUS dataset defines it. Heart size is judged on the area ratio against the ASE 2023 guideline (normal < 0.34); the diameter ratio is reported, not labelled.",
    metric: "0.920",
    metricLabel: "heart Dice (thorax 0.948) · P_CTR 91.1 % on the official test set",
  },
  {
    id: "head",
    icon: Crosshair,
    title: "Head",
    tag: "Plane gate · U-Net · Ramanujan",
    body: "The head is one part: the trans-thalamic plane is confirmed, the skull is segmented on HC18, an ellipse gives HC in millimetres, and INTERGROWTH-21st places it on the growth standard for the gestational age.",
    metric: "2.18 mm",
    metricLabel: "mean absolute HC error (151 test images) · Dice 0.973",
  },
  {
    id: "trust",
    icon: Sigma,
    title: "Trust",
    tag: "8-pass test-time augmentation",
    body: "Every image is re-measured under flips, zooms and contrast changes. The spread becomes CTR ± SD or HC ± SD and an uncertainty map; large spreads raise a re-scan flag with thresholds fixed on validation.",
    metric: "2.3×",
    metricLabel: "larger CTR error on flagged images (0.068 vs 0.029)",
  },
  {
    id: "fuse",
    icon: GitMerge,
    title: "Fuse",
    tag: "XGBoost + SHAP · rules R1–R9",
    body: "The CTG gives the fetal heart rate class with the features that drove it. A documented rule set builds the Fetal health summary, heart first: heart → growth → image quality, with everything not assessed listed.",
    metric: "0.963",
    metricLabel: "CTG macro-F1 · 27/27 pathological caught",
  },
];

export function Pipeline() {
  const [active, setActive] = useState(0);
  const [paused, setPaused] = useState(false);
  const ref = useReveal<HTMLElement>();
  useEffect(() => {
    if (paused) return;
    const id = setInterval(() => setActive((a) => (a + 1) % STAGES.length), 4200);
    return () => clearInterval(id);
  }, [paused]);
  const s = STAGES[active];
  const Icon = s.icon;
  return (
    <section ref={ref} id="pipeline" className="mx-auto max-w-7xl px-4 py-24" data-testid="pipeline">
      <div className="reveal max-w-2xl">
        <p className="readout text-primary">01 · The pipeline</p>
        <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight sm:text-4xl">
          Five stages between an image and a decision, heart first.
        </h2>
        <p className="mt-3 text-muted-foreground">
          Each stage is a separate, tested module with its own held-out evaluation. Pick a stage.
        </p>
      </div>
      <div
        className="reveal mt-10 grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)]"
        onMouseEnter={() => setPaused(true)}
        onMouseLeave={() => setPaused(false)}
      >
        <ol className="relative space-y-2">
          <span className="absolute bottom-6 left-[27px] top-6 w-px bg-gradient-to-b from-primary/60 via-border to-transparent" aria-hidden />
          {STAGES.map((st, i) => {
            const I = st.icon;
            const on = i === active;
            return (
              <li key={st.id}>
                <button
                  type="button"
                  onClick={() => setActive(i)}
                  aria-pressed={on}
                  className={cn(
                    "relative flex w-full items-center gap-4 rounded-xl border px-3 py-3 text-left transition-all",
                    on ? "border-primary/50 bg-primary/[0.06]" : "border-transparent hover:bg-muted/40",
                  )}
                >
                  <span
                    className={cn(
                      "relative z-10 grid size-10 shrink-0 place-items-center rounded-lg border bg-background transition-all",
                      on && "border-primary text-primary glow-ring",
                    )}
                  >
                    <I className="size-5" />
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className="flex items-center gap-2">
                      <span className="font-mono text-[10px] text-muted-foreground">0{i + 1}</span>
                      <span className="font-display font-medium">{st.title}</span>
                    </span>
                    <span className="block truncate text-xs text-muted-foreground">{st.tag}</span>
                  </span>
                  {on && (
                    <span className="absolute inset-x-3 bottom-0 h-px overflow-hidden">
                      <span key={`${active}-${paused}`} className={cn("block h-px bg-primary", !paused && "animate-[grow_4.2s_linear]")} />
                    </span>
                  )}
                </button>
              </li>
            );
          })}
        </ol>
        <div className="panel grain relative overflow-hidden p-8" onMouseMove={spotlightHandler}>
          <div className="spotlight pointer-events-none absolute inset-0" />
          <div className="bg-grid bg-grid-fade pointer-events-none absolute inset-0 opacity-60" />
          <div key={s.id} className="relative animate-in fade-in slide-in-from-bottom-2 duration-500">
            <div className="flex items-center gap-3">
              <span className="grid size-12 place-items-center rounded-xl bg-primary/10 text-primary">
                <Icon className="size-6" />
              </span>
              <div>
                <p className="readout">Stage 0{active + 1}</p>
                <h3 className="font-display text-2xl font-semibold">{s.title}</h3>
              </div>
            </div>
            <p className="mt-6 max-w-xl text-[15px] leading-relaxed text-muted-foreground">{s.body}</p>
            <div className="mt-8 flex items-end gap-4 border-t pt-6">
              <span className="font-display text-5xl font-semibold tracking-tight text-glow text-primary">{s.metric}</span>
              <span className="pb-2 text-sm text-muted-foreground">{s.metricLabel}</span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

const QUESTIONS = [
  {
    q: "What is this image?",
    a: "Scanners measure whatever they are shown. CarmentaAI identifies the view first: heart, head or re-acquire. It never reports a heart ratio on a femur or a head circumference on the wrong plane, unless the user explicitly chooses.",
    stat: "96.8 %",
    statLabel: "unseen heart views recognised · 0.4 % false heart",
    icon: ShieldCheck,
  },
  {
    q: "How much should I trust this number?",
    a: "Every CTR and HC comes with ± SD from eight re-measurements and a map of where the outline is uncertain. Thresholds were fixed on validation data before testing, and the weaknesses are reported.",
    stat: "2.3×",
    statLabel: "CTR error on flagged vs unflagged images",
    icon: Waves,
  },
  {
    q: "What does the heart say?",
    a: "The heart is seen twice: its size in the chest (cardiothoracic ratio) and its rhythm (CTG class with SHAP reasons). A transparent rule set puts both first in one Fetal health summary that lists what drove it and what was not assessed.",
    stat: "27 / 27",
    statLabel: "pathological CTGs caught on test",
    icon: Activity,
  },
];

export function Questions() {
  const ref = useReveal<HTMLElement>();
  return (
    <section ref={ref} className="relative border-y bg-muted/20 py-24">
      <div className="mx-auto max-w-7xl px-4">
        <div className="reveal max-w-2xl">
          <p className="readout text-primary">02 · What is different</p>
          <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight sm:text-4xl">
            Three questions an ultrasound machine does not ask.
          </h2>
        </div>
        <div className="mt-12 grid gap-5 md:grid-cols-3">
          {QUESTIONS.map((x, i) => {
            const I = x.icon;
            return (
              <article
                key={x.q}
                onMouseMove={spotlightHandler}
                className="reveal panel group relative overflow-hidden p-6 transition-transform duration-300 hover:-translate-y-1"
                style={{ transitionDelay: `${i * 90}ms` }}
              >
                <div className="spotlight pointer-events-none absolute inset-0 opacity-0 transition-opacity group-hover:opacity-100" />
                <div className="relative">
                  <div className="flex items-center justify-between">
                    <I className="size-5 text-primary" />
                    <span className="font-mono text-[10px] text-muted-foreground">Q.0{i + 1}</span>
                  </div>
                  <h3 className="mt-6 font-display text-xl font-semibold leading-snug">{x.q}</h3>
                  <p className="mt-3 text-sm leading-relaxed text-muted-foreground">{x.a}</p>
                  <div className="mt-6 border-t pt-4">
                    <span className="font-display text-3xl font-semibold text-primary">{x.stat}</span>
                    <p className="text-xs text-muted-foreground">{x.statLabel}</p>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      </div>
    </section>
  );
}

function Counter({ value, decimals = 0, suffix = "", label, sub }: { value: number; decimals?: number; suffix?: string; label: string; sub: string }) {
  const [ref, seen] = useInView<HTMLDivElement>();
  const v = useCountUp(value, seen);
  return (
    <div ref={ref} className="relative border-l pl-5">
      <span className="absolute -left-px top-0 h-8 w-px bg-primary" />
      <div className="font-display text-4xl font-semibold tracking-tight tabular-nums sm:text-5xl">
        {v.toFixed(decimals)}
        <span className="text-2xl text-primary">{suffix}</span>
      </div>
      <p className="mt-2 text-sm font-medium">{label}</p>
      <p className="text-xs text-muted-foreground">{sub}</p>
    </div>
  );
}

export function MetricsWall() {
  const ref = useReveal<HTMLElement>();
  return (
    <section ref={ref} className="mx-auto max-w-7xl px-4 py-24">
      <div className="reveal flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-2xl">
          <p className="readout text-primary">03 · Measured, not claimed</p>
          <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight sm:text-4xl">Held-out numbers.</h2>
          <p className="mt-3 text-muted-foreground">
            Every figure was produced on data the models never saw during training or tuning.
          </p>
        </div>
        <Link href="/evidence" className="group inline-flex items-center gap-2 text-sm text-primary">
          Open the evidence <ArrowRight className="size-4 transition-transform group-hover:translate-x-1" />
        </Link>
      </div>
      <div className="reveal mt-12 grid gap-10 sm:grid-cols-2 lg:grid-cols-4">
        <Counter value={0.92} decimals={3} label="Dice, heart" sub="FOCUS official test, n = 50 (thorax 0.948)" />
        <Counter value={91.1} decimals={1} suffix=" %" label="CTR precision (P_CTR)" sub="published U-Net baseline 90.2 %" />
        <Counter value={96.8} decimals={1} suffix=" %" label="Heart views routed to heart" sub="FOCUS images unseen by the router, n = 123" />
        <Counter value={0.973} decimals={3} label="Dice, head" sub="HC18 test split, n = 151" />
        <Counter value={2.18} decimals={2} suffix=" mm" label="HC mean absolute error" sub="Bland–Altman bias −0.10 mm" />
        <Counter value={94.0} decimals={1} suffix=" %" label="Plane accuracy" sub="FETAL_PLANES_DB official test, n = 5,271" />
        <Counter value={0.963} decimals={3} label="CTG macro-F1" sub="UCI CTG test split, n = 321" />
        <Counter value={TESTS_TOTAL} label="Automated tests" sub="unit, API, browser end-to-end" />
      </div>
    </section>
  );
}

const TESTS_TOTAL = 246; // docs/TESTING.md summary table: 219 Python + 3 smoke + 24 browser end-to-end

const DATASETS = [
  { name: "FOCUS", what: "Four-chamber heart ultrasound, heart + thorax ellipses", n: "300 images · 215 patients", role: "Heart + CTR" },
  { name: "HC18", what: "Fetal head ultrasound with HC annotations", n: "999 images · 806 exams", role: "Segment + measure" },
  { name: "FETAL_PLANES_DB", what: "Six maternal-fetal planes, brain sub-planes", n: "12,400 images · 1,792 patients", role: "Routing + plane gate" },
  { name: "UCI Cardiotocography", what: "21 SisPorto CTG features, expert NSP labels", n: "2,126 records", role: "CTG branch" },
];

export function Datasets() {
  const ref = useReveal<HTMLElement>();
  return (
    <section ref={ref} className="mx-auto max-w-7xl px-4 pb-24">
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        {DATASETS.map((d, i) => (
          <div key={d.name} className="reveal panel p-5" style={{ transitionDelay: `${i * 80}ms` }}>
            <p className="readout">{d.role}</p>
            <h3 className="mt-2 font-display text-lg font-semibold">{d.name}</h3>
            <p className="mt-1 text-sm text-muted-foreground">{d.what}</p>
            <p className="mt-4 font-mono text-xs text-primary">{d.n}</p>
          </div>
        ))}
      </div>
    </section>
  );
}

const NOT_CLAIMED = [
  ["Clinical validation", "Trained and tested on public research datasets only. Not a medical device."],
  ["Detecting heart disease", "Congenital heart disease detection from images is Phase-2: it needs hospital data and clinical validation. Only heart size (area ratio vs ASE 2023) is checked."],
  ["Four-chamber specificity", "FETAL_PLANES_DB labels only \"thorax\", so another thorax view can reach the heart pipeline."],
  ["Plane gate everywhere", "Accepts only 60.3 % of HC18 images (31.5 % of early-gestation heads): different machines, earlier pregnancies."],
  ["A calibrated combined risk", "Heart, head and CTG data come from different patients, so the summary is rule-based and illustrative."],
  ["Perfect uncertainty", "The CTR SD does not track the per-image error (only the flag does); the HC SD only modestly (ρ 0.27)."],
];

export function Honesty() {
  const ref = useReveal<HTMLElement>();
  return (
    <section ref={ref} className="border-y bg-[repeating-linear-gradient(135deg,transparent_0_14px,hsl(var(--warn)/0.035)_14px_15px)] py-24">
      <div className="mx-auto grid max-w-7xl gap-10 px-4 lg:grid-cols-[1fr_1.4fr]">
        <div className="reveal">
          <p className="readout text-warn">04 · What we do not claim</p>
          <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight sm:text-4xl">
            The limits are part of the result.
          </h2>
          <p className="mt-3 text-muted-foreground">
            A model that hides its failure modes is not finished. These are measured and written into the model cards.
          </p>
        </div>
        <ul className="grid gap-3 sm:grid-cols-2">
          {NOT_CLAIMED.map(([t, d], i) => (
            <li key={t} className="reveal rounded-xl border border-warn/25 bg-card/60 p-5" style={{ transitionDelay: `${i * 70}ms` }}>
              <p className="flex items-center gap-2 font-display font-semibold">
                <span className="font-mono text-xs text-warn">✕</span> {t}
              </p>
              <p className="mt-2 text-sm text-muted-foreground">{d}</p>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}

const STACK = ["PyTorch 2.5 · CUDA", "Two-channel U-Net", "U-Net", "EfficientNet-B0", "Routing", "Temperature scaling", "Test-time augmentation", "XGBoost", "SHAP", "FastAPI", "Pydantic v2", "Next.js 15", "React 19", "TypeScript", "Tailwind", "Docker Compose", "pytest", "Playwright", "GitHub Actions"];

export function StackMarquee() {
  return (
    <div className="relative overflow-hidden border-b py-5 [mask-image:linear-gradient(90deg,transparent,black_12%,black_88%,transparent)]">
      <div className="flex w-max animate-marquee gap-10 font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
        {[...STACK, ...STACK].map((s, i) => (
          <span key={i} className="flex items-center gap-10">
            {s} <span className="text-primary">◆</span>
          </span>
        ))}
      </div>
    </div>
  );
}

const TEAM = [
  ["Pujari Varshitha", "Data and preprocessing", "FOCUS, HC18 and FETAL_PLANES_DB pipelines, splits"],
  ["Nachiketha K G", "Models and evaluation", "Heart and head U-Nets, plane classifier and routing, TTA"],
  ["Vishwas K", "Backend and integration", "FastAPI, routing and heart APIs, Fetal health summary"],
  ["Rakshitha V", "Frontend", "Heart-first web app, workstation, report"],
  ["Yashwanth Gowda M N", "Testing and CTG", "Test suites, CI, CTG model, documentation"],
];

export function Team() {
  const ref = useReveal<HTMLElement>();
  return (
    <section ref={ref} id="team" className="mx-auto max-w-7xl scroll-mt-20 px-4 py-24">
      <div className="reveal max-w-2xl">
        <p className="readout text-primary">05 · Team</p>
        <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight sm:text-4xl">B.Tech Major Project, REVA University.</h2>
      </div>
      <div className="mt-10 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        {TEAM.map(([n, r, d], i) => (
          <div key={n} className="reveal panel p-5" style={{ transitionDelay: `${i * 60}ms` }}>
            <div className="grid size-10 place-items-center rounded-full border border-primary/40 bg-primary/10 font-display text-sm font-semibold text-primary">
              {n.split(" ").map((w) => w[0]).slice(0, 2).join("")}
            </div>
            <p className="mt-4 font-display font-semibold leading-tight">{n}</p>
            <p className="text-xs text-primary">{r}</p>
            <p className="mt-2 text-xs text-muted-foreground">{d}</p>
          </div>
        ))}
      </div>
    </section>
  );
}
