"use client";

import { ArrowRight } from "lucide-react";
import Link from "next/link";

import { HeroScan } from "@/components/landing/hero-scan";
import { useReveal } from "@/lib/hooks";
import { cn } from "@/lib/utils";

// The 40-week story. Every number is a held-out result from docs/MODEL_CARD.md (or the cited standard).

function Chapter({ week, title, kicker, children, note, id }: {
  week: string;
  title: React.ReactNode;
  kicker: string;
  children: React.ReactNode;
  note?: string;
  id?: string;
}) {
  const ref = useReveal<HTMLElement>();
  return (
    <section ref={ref} id={id} className="relative mx-auto grid max-w-7xl gap-x-10 px-4 py-20 lg:grid-cols-[180px_1fr]">
      {/* the margin: gestational week, like the time stamp at the edge of a chart */}
      <div className="reveal lg:sticky lg:top-28 lg:self-start">
        <p className="font-display text-[clamp(4.5rem,10vw,8rem)] font-black italic leading-[0.8] tracking-tighter text-foreground">
          {week}
        </p>
        <p className="readout mt-2">gestational week</p>
        {note && <p className="hand mt-4 hidden max-w-[11rem] text-2xl lg:block">{note}</p>}
      </div>
      <div className="reveal mt-6 border-t-[3px] border-foreground pt-6 lg:mt-0">
        <p className="readout text-primary">{kicker}</p>
        <h2 className="mt-2 max-w-3xl font-display text-[clamp(2rem,4.4vw,3.6rem)] font-semibold leading-[1.02] tracking-tight">{title}</h2>
        <div className="mt-8">{children}</div>
      </div>
    </section>
  );
}

function Figure({ value, label, sub, tone }: { value: string; label: string; sub?: string; tone?: "ok" | "warn" }) {
  return (
    <div className="border-l-[3px] border-foreground pl-4">
      <p className={cn("font-mono text-[clamp(1.8rem,3.4vw,2.8rem)] font-semibold leading-none tracking-tight", tone === "warn" && "text-warn")}>{value}</p>
      <p className="mt-2 text-sm font-medium">{label}</p>
      {sub && <p className="mt-0.5 text-xs text-muted-foreground">{sub}</p>}
    </div>
  );
}

export function Chapters() {
  return (
    <div className="relative">
      {/* the 280-day ribbon down the left edge (decorative) */}
      <div aria-hidden className="pointer-events-none absolute inset-y-0 left-[max(1rem,calc(50%-40rem))] hidden w-px bg-foreground/25 xl:block" />

      <Chapter week="12" kicker="Booking · the mother" note="her vitals give context, never a verdict"
        title={<>Before the baby is measured, <span className="marker">the mother is.</span></>}>
        <div className="grid gap-10 lg:grid-cols-[1.1fr_1fr]">
          <div className="sheet relative rotate-[-0.6deg] bg-card p-6">
            <p className="readout">Intake card · six vitals</p>
            <dl className="mt-4 grid grid-cols-2 gap-x-6 gap-y-3 font-mono text-sm">
              {["Age", "Systolic BP", "Diastolic BP", "Blood glucose", "Body temperature", "Heart rate"].map((f) => (
                <div key={f} className="flex items-end justify-between gap-2 border-b border-dashed border-foreground/40 pb-1">
                  <dt className="text-muted-foreground">{f}</dt>
                  <dd className="hand text-xl">✓</dd>
                </div>
              ))}
            </dl>
            <p className="mt-5 text-sm text-muted-foreground">
              A calibrated model (UCI Maternal Health Risk) gives low / mid / high risk with the three vitals that pushed it.
              The dataset repeats most rows, so we split by unique vitals; a naive split would have scored 0.83.
            </p>
          </div>
          <div className="grid content-start gap-8 sm:grid-cols-2 lg:grid-cols-1">
            <Figure value="0.65" label="macro-F1 on unseen vitals" sub="95 % CI 0.56–0.75" />
            <Figure value="21/23" label="high-risk mothers flagged" sub="mid risk is the hard class: 4/21" tone="warn" />
          </div>
        </div>
      </Chapter>

      <Chapter week="20" kicker="The anomaly scan · heart first, then the head" note="it says what it sees before it measures"
        title={<>The scan first asks: <span className="marker">is this even a heart?</span></>}>
        <div className="grid items-start gap-10 lg:grid-cols-[1fr_1fr]">
          <div className="sheet rotate-[0.5deg] bg-black p-2">
            <HeroScan />
          </div>
          <div className="space-y-8">
            <p className="max-w-lg text-lg leading-relaxed">
              Every image is routed: <strong>heart</strong>, <strong>head</strong> or <strong>re-acquire</strong>. On a
              four-chamber view the heart and the chest are outlined and compared; the head is measured as one part
              of the scan, against the INTERGROWTH-21st standard.
            </p>
            <div className="grid gap-8 sm:grid-cols-2">
              <Figure value="96.8 %" label="heart views recognised" sub="123 FOCUS images the router never saw" />
              <Figure value="0.920" label="heart Dice (test)" sub="± 0.031, FOCUS test set" />
              <Figure value="< 0.34" label="heart-to-chest area ratio" sub="normal, ASE 2023 Table 3" />
              <Figure value="8 ×" label="test-time augmentation" sub="every number ± SD, or 're-scan'" />
            </div>
          </div>
        </div>
      </Chapter>

      <Chapter week="32" kicker="Listening between scans" note="a heart rate is a number per 10 seconds, not a guess"
        title={<>Between scans, <span className="marker">the heartbeat is recorded.</span></>}>
        <div className="grid gap-8 sm:grid-cols-3">
          <Figure value="2.95" label="bpm mean error, pregnancy" sub="abdominal ECG, 10 held-out recordings, 94.5 % within ± 5" />
          <Figure value="1.18" label="bpm mean error, labour" sub="abdominal ECG, 7 held-out records, 96.9 % within ± 5" />
          <Figure value="5.28" label="bpm mean error, heart sounds" sub="rate found in only 46 % of windows: experimental" tone="warn" />
        </div>
        <p className="mt-8 max-w-2xl text-muted-foreground">
          The mother&apos;s own heartbeat is subtracted first. Each 10-second window gives a rate or honestly gives none;
          a recording where fewer than half the windows work is sent back as <em>re-scan</em>.
        </p>
      </Chapter>

      <Chapter week="40" kicker="Labour · the trace" note="FIGO 2015, every threshold quoted with its page"
        title={<>In labour, the trace is <span className="marker">read the way a midwife reads it.</span></>}>
        <div className="grid gap-10 lg:grid-cols-[1fr_1fr]">
          <div>
            <p className="max-w-lg text-lg leading-relaxed">
              Baseline, variability, accelerations, decelerations and contractions, from the raw CTU-UHB traces, then the
              FIGO 2015 category with every reason and everything it could not assess.
            </p>
            <div className="mt-6 flex h-10 w-full overflow-hidden border-[1.5px] border-foreground" aria-label="CTU-UHB first stage: FIGO categories">
              {[
                ["normal", 151, "bg-ok/70"],
                ["suspicious", 204, "bg-warn/70"],
                ["pathological", 143, "bg-alarm/70"],
                ["n.a.", 8, "bg-muted-foreground/50"],
              ].map(([k, v, c]) => (
                <div key={k as string} className={cn("flex items-center justify-center border-r-2 border-card font-mono text-[11px] font-semibold last:border-r-0", c as string)}
                  style={{ width: `${((v as number) / 506) * 100}%` }} title={`${k}: ${v} of 506`}>
                  {(v as number) > 20 ? `${k} ${v}` : ""}
                </div>
              ))}
            </div>
            <p className="mt-2 font-mono text-[11px] text-muted-foreground">CTU-UHB first stage, 506 recordings, FIGO 2015 category</p>
          </div>
          <div className="space-y-6">
            <Figure value="27/27" label="pathological CTGs caught" sub="SisPorto-feature model, UCI CTG test split" />
            <div className="border-[1.5px] border-dashed border-foreground/60 p-4">
              <p className="stamp text-alarm">Cut</p>
              <p className="mt-3 text-sm">
                We trained an acidaemia (pH ≤ 7.05) predictor too. Its signal came from caesarean recordings, not the
                heart: on the heart rate alone it scored <strong className="font-mono">AUC 0.52</strong>. It is not in
                the product.
              </p>
            </div>
          </div>
        </div>
      </Chapter>

      <Chapter id="alerts" week="∞" kicker="Every visit · the alert" note="one chart, two readers"
        title={<>The same finding, <span className="marker">written twice.</span></>}>
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="sheet bg-card p-6">
            <p className="readout">For the doctor</p>
            <p className="stamp stamp-lg mt-4 text-alarm">Urgent · A1</p>
            <p className="mt-4 font-medium">CTG classified pathological (FIGO 2015) (GA 40+1)</p>
            <p className="mt-2 text-sm text-muted-foreground"><strong className="text-foreground">Next step:</strong> Inform the doctor now; assess the mother and baby today.</p>
            <div className="mt-5 flex flex-wrap gap-2">
              <span className="stamp text-warn">Review · A7 heart</span>
              <span className="stamp text-warn">Review · A9 head</span>
              <span className="stamp text-echo">Re-scan · A8</span>
            </div>
          </div>
          <div className="sheet rotate-[0.8deg] bg-card p-6">
            <p className="readout">For the parent</p>
            <p className="mt-4 font-display text-2xl leading-snug">
              “Your baby&apos;s heart-rate tracing needs to be checked by your doctor today. Please contact the clinic now.”
            </p>
            <p className="hand mt-5 text-2xl">no numbers, no diagnosis, never &ldquo;normal&rdquo; by default</p>
          </div>
        </div>
        <div className="mt-10 flex flex-wrap gap-3">
          <Link href="/login" className="inline-flex h-12 items-center gap-2 border-[1.5px] border-foreground bg-foreground px-6 font-semibold text-background shadow-chart transition-transform hover:-translate-y-0.5">
            Open the pregnancy monitor <ArrowRight className="size-4" />
          </Link>
        </div>
      </Chapter>
    </div>
  );
}
