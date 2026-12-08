import { ArrowRight, FileBarChart2, ScanLine } from "lucide-react";
import Link from "next/link";

import { Chapters } from "@/components/landing/chapters";
import { ChartHero } from "@/components/landing/chart-hero";
import { Datasets, Honesty, MetricsWall, Pipeline, Questions, Team } from "@/components/landing/sections";

export default function Landing() {
  return (
    <>
      {/* ---------- cover: the chart opens on a real heartbeat ---------- */}
      <section className="relative overflow-hidden pb-16">
        <div className="mx-auto max-w-7xl px-4 pt-12 lg:pt-16">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b-[1.5px] border-foreground pb-2 font-mono text-[11px] uppercase tracking-[0.18em] text-muted-foreground">
            <span>Fetal Heart &amp; Health Screening · research prototype</span>
            <span className="hidden sm:inline">Chart no. 0001 · weeks 0–40 · heart first</span>
          </div>
          <div className="mt-8 grid items-end gap-8 lg:grid-cols-[1.35fr_1fr]">
            <h1 className="font-display text-[clamp(3.4rem,9.5vw,8.6rem)] font-semibold leading-[0.86] tracking-[-0.035em]">
              Forty weeks.
              <br />
              <span className="italic text-primary">One heart,</span>
              <br />
              listened to first.
            </h1>
            <div className="space-y-5 lg:pb-3">
              <p className="hand -rotate-2 text-[clamp(1.7rem,3vw,2.4rem)]">Measure only what you can trust.</p>
              <p className="max-w-md text-lg leading-relaxed text-muted-foreground">
                CarmentaAI is a pregnancy chart. At every visit it listens to the baby&apos;s heart first (the CTG trace,
                a heartbeat recording, the heart on ultrasound), then the mother, then the head, and writes one
                explained alert for the doctor and one plain sentence for the parent.
              </p>
              <div className="flex flex-wrap gap-3">
                <Link
                  href="/login"
                  className="inline-flex h-12 items-center gap-2 border-[1.5px] border-foreground bg-foreground px-5 font-semibold text-background shadow-chart transition-transform hover:-translate-y-0.5"
                >
                  Open the pregnancy monitor <ArrowRight className="size-4" />
                </Link>
                <Link
                  href="/scan"
                  className="inline-flex h-12 items-center gap-2 border-[1.5px] border-foreground bg-card px-5 font-semibold shadow-chart transition-transform hover:-translate-y-0.5"
                >
                  <ScanLine className="size-4" /> Open the workstation
                </Link>
                <Link href="/evidence" className="inline-flex h-12 items-center gap-2 px-2 font-semibold underline decoration-primary decoration-2 underline-offset-4">
                  <FileBarChart2 className="size-4" /> See the evidence
                </Link>
              </div>
            </div>
          </div>
        </div>
        <div className="mx-auto mt-12 max-w-[1400px] px-0 sm:px-4">
          <ChartHero />
        </div>
      </section>

      <Chapters />

      <div className="border-y-[3px] border-foreground bg-card/60">
        <Pipeline />
      </div>
      <Questions />
      <MetricsWall />
      <Datasets />
      <Honesty />
      <Team />

      {/* ---------- end of chart ---------- */}
      <section className="mx-auto max-w-7xl px-4 py-20">
        <div className="sheet relative bg-card p-10 sm:p-14">
          <p className="stamp absolute right-6 top-6 text-primary">Your turn</p>
          <h2 className="max-w-3xl font-display text-[clamp(2.2rem,5vw,4rem)] font-semibold leading-[0.98] tracking-tight">
            Drop any fetal scan. Watch it decide: <span className="italic text-primary">heart, head or re-acquire.</span>
          </h2>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link href="/scan" className="inline-flex h-12 items-center gap-2 border-[1.5px] border-foreground bg-foreground px-5 font-semibold text-background shadow-chart">
              Start with an ultrasound <ArrowRight className="size-4" />
            </Link>
            <Link href="/ctg" className="inline-flex h-12 items-center gap-2 border-[1.5px] border-foreground bg-card px-5 font-semibold shadow-chart">
              Or the fetal heart rate (CTG)
            </Link>
          </div>
        </div>
      </section>
    </>
  );
}
