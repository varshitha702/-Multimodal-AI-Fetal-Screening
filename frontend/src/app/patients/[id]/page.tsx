"use client";

import { ArrowLeft, Baby, Plus, Printer } from "lucide-react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";

import { AlertList } from "@/components/pregnancy/alert-list";
import { DemoTag, LevelBadge } from "@/components/pregnancy/level-badge";
import { ResultLine } from "@/components/pregnancy/result-line";
import { TimelineChart } from "@/components/pregnancy/timeline-chart";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError } from "@/lib/api";
import { useRequireRole } from "@/lib/auth";
import {
  createVisit,
  fmtDate,
  getPatient,
  getTimeline,
  listAlerts,
  MODULE_LABEL,
  type Alert,
  type PatientDetail,
  type Timeline,
} from "@/lib/pregnancy";

const ORDER = ["ctg", "heartbeat", "heart_us", "head_us", "maternal"];

export default function PatientPage() {
  const user = useRequireRole("doctor");
  const id = Number(useParams<{ id: string }>().id);
  const router = useRouter();
  const [data, setData] = useState<PatientDetail | null>(null);
  const [timeline, setTimeline] = useState<Timeline | null>(null);
  const [history, setHistory] = useState<Alert[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    if (!user) return;
    Promise.all([getPatient(user.token, id), getTimeline(user.token, id), listAlerts(user.token, "resolved", id)])
      .then(([d, t, h]) => {
        setData(d);
        setTimeline(t);
        setHistory(h);
      })
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load the patient"));
  }, [user, id]);
  useEffect(load, [load]);

  async function newVisit() {
    if (!user) return;
    setBusy(true);
    try {
      const v = await createVisit(user.token, id, {});
      router.push(`/patients/${id}/visit/${v.id}`);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not create the visit");
      setBusy(false);
    }
  }

  if (!user) return null;
  if (error) return <p className="mx-auto max-w-7xl px-4 py-8 text-sm text-alarm" role="alert">{error}</p>;
  if (!data || !timeline)
    return <div className="mx-auto max-w-7xl space-y-3 px-4 py-8"><Skeleton className="h-24" /><Skeleton className="h-64" /></div>;
  const p = data.patient;
  const visits = [...data.visits].reverse();

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 print:py-0">
      <Link href="/patients" className="inline-flex items-center gap-1 text-sm text-muted-foreground hover:text-foreground print:hidden">
        <ArrowLeft className="size-4" /> All pregnancies
      </Link>
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <p className="readout">Pregnancy #{p.id} · report, heart first</p>
          <h1 className="mt-1 flex flex-wrap items-center gap-3 font-display text-[clamp(2.2rem,5vw,4rem)] font-semibold leading-[0.95] tracking-tight" data-testid="patient-name">
            {p.display_name} {p.is_demo && <DemoTag />}
          </h1>
          <p className="mt-2 font-mono text-sm text-muted-foreground">
            {p.ga_label_today ? `GA ${p.ga_label_today} today` : "Beyond 45 weeks"} · LMP {fmtDate(p.lmp)} · EDD {fmtDate(p.edd)}
          </p>
          {p.demo_note && <p className="mt-1 max-w-3xl text-xs text-muted-foreground">{p.demo_note}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-2 print:hidden">
          <LevelBadge level={data.evaluation.level} large className="mr-2" />
          <Button onClick={newVisit} disabled={busy || !p.ga_label_today} data-testid="new-visit"><Plus /> New visit</Button>
          <Button variant="outline" asChild><Link href={`/parent/${p.id}`}><Baby /> Parent view</Link></Button>
          <Button variant="outline" onClick={() => window.print()}><Printer /> Print</Button>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-[1fr_1.6fr]">
        <Card>
          <CardHeader className="pb-3"><CardTitle>Active alerts</CardTitle></CardHeader>
          <CardContent className="space-y-3">
            <AlertList alerts={data.evaluation.alerts} token={user.token} onChange={load} />
            {data.evaluation.not_assessed.length > 0 && (
              <div data-testid="not-assessed">
                <p className="text-xs font-medium uppercase tracking-wider text-muted-foreground">Not assessed at the latest visit</p>
                <ul className="mt-1 list-inside list-disc text-sm text-muted-foreground">
                  {data.evaluation.not_assessed.map((n) => <li key={n}>{n}</li>)}
                </ul>
              </div>
            )}
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="pb-3"><CardTitle>Timeline</CardTitle></CardHeader>
          <CardContent><TimelineChart timeline={timeline} /></CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader className="pb-3"><CardTitle>Visits</CardTitle></CardHeader>
        <CardContent>
          {visits.length === 0 ? (
            <p className="text-sm text-muted-foreground">No visits yet.</p>
          ) : (
            <ol className="space-y-4" data-testid="visit-list">
              {visits.map((v) => (
                <li key={v.id} className="border-l-[3px] border-foreground pl-4">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-display text-lg font-semibold">{fmtDate(v.visit_date)}</span>
                    <span className="font-mono text-xs text-muted-foreground">GA {v.ga_label} · trimester {v.trimester}</span>
                    <Link href={`/patients/${p.id}/visit/${v.id}`} className="ml-auto text-xs text-primary hover:underline print:hidden">
                      Add results
                    </Link>
                  </div>
                  <ul className="mt-2 space-y-1 text-sm">
                    {[...v.results].sort((a, b) => ORDER.indexOf(a.module) - ORDER.indexOf(b.module)).map((r) => <ResultLine key={r.id} r={r} />)}
                  </ul>
                  {v.not_done.length > 0 && (
                    <p className="mt-1 text-xs text-muted-foreground">Not done: {v.not_done.join(", ")}</p>
                  )}
                </li>
              ))}
            </ol>
          )}
        </CardContent>
      </Card>

      <details className="rounded-lg border p-4">
        <summary className="cursor-pointer text-sm font-medium">Alert history ({history.length} resolved)</summary>
        <div className="mt-3">
          <AlertList alerts={history} empty="No resolved alerts." />
        </div>
      </details>
      <p className="hidden text-xs print:block">
        {data.disclaimer} Modules: {ORDER.map((m) => MODULE_LABEL[m as keyof typeof MODULE_LABEL]).join(" → ")}.
      </p>
    </div>
  );
}
