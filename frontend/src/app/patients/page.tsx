"use client";

import { ChevronRight, Plus } from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

import { AlertList } from "@/components/pregnancy/alert-list";
import { DemoTag, LevelBadge } from "@/components/pregnancy/level-badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError } from "@/lib/api";
import { useRequireRole } from "@/lib/auth";
import { createPatient, fmtDate, listAlerts, listPatients, type Alert, type PatientSummary } from "@/lib/pregnancy";

function NewPatient({ token, onCreated }: { token: string; onCreated: () => void }) {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [kind, setKind] = useState<"lmp" | "edd">("lmp");
  const [date, setDate] = useState("");
  const [error, setError] = useState<string | null>(null);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    try {
      await createPatient(token, { display_name: name, [kind]: date });
      setOpen(false);
      setName("");
      setDate("");
      onCreated();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not create the patient");
    }
  }

  if (!open)
    return (
      <Button variant="outline" onClick={() => setOpen(true)} data-testid="new-patient">
        <Plus /> New pregnancy
      </Button>
    );
  return (
    <form onSubmit={submit} className="grid gap-3 border-[1.5px] border-dashed border-foreground/60 bg-card p-4 sm:grid-cols-[1.5fr_auto_1fr_auto]" data-testid="new-patient-form">
      <div className="space-y-1">
        <Label htmlFor="pname">Name (no real patients)</Label>
        <Input id="pname" required value={name} onChange={(e) => setName(e.target.value)} />
      </div>
      <div className="space-y-1">
        <Label htmlFor="pkind">Date given</Label>
        <select id="pkind" value={kind} onChange={(e) => setKind(e.target.value as "lmp" | "edd")}
          className="h-9 rounded-md border border-input bg-background px-2 text-sm">
          <option value="lmp">Last menstrual period</option>
          <option value="edd">Due date (EDD)</option>
        </select>
      </div>
      <div className="space-y-1">
        <Label htmlFor="pdate">Date</Label>
        <Input id="pdate" type="date" required value={date} onChange={(e) => setDate(e.target.value)} />
      </div>
      <div className="flex items-end gap-2">
        <Button type="submit">Create</Button>
        <Button type="button" variant="ghost" onClick={() => setOpen(false)}>Cancel</Button>
      </div>
      <p className="text-xs text-muted-foreground sm:col-span-4">EDD = LMP + 280 days (Naegele&apos;s rule). {error && <span className="text-alarm" role="alert">{error}</span>}</p>
    </form>
  );
}

export default function PatientsPage() {
  const user = useRequireRole("doctor");
  const [patients, setPatients] = useState<PatientSummary[] | null>(null);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    if (!user) return;
    Promise.all([listPatients(user.token), listAlerts(user.token)])
      .then(([p, a]) => {
        setPatients(p);
        setAlerts(a);
        setError(null);
      })
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load patients"));
  }, [user]);

  useEffect(load, [load]);
  if (!user) return null;
  const names = new Map(patients?.map((p) => [p.id, p.display_name]));

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="readout">Doctor dashboard · the ward board</p>
          <h1 className="mt-1 font-display text-[clamp(2.8rem,6vw,5rem)] font-semibold leading-[0.9] tracking-tight">Pregnancies</h1>
          <p className="hand mt-2 -rotate-1 text-2xl">most urgent first: Urgent → Review → Re-scan → none</p>
        </div>
        <NewPatient token={user.token} onCreated={load} />
      </div>
      {error && <p className="text-sm text-alarm" role="alert">{error}</p>}
      <div className="grid items-start gap-6 lg:grid-cols-[1.6fr_1fr]">
        <Card>
          <CardContent className="p-0">
            {!patients ? (
              <div className="space-y-2 p-4">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-14" />)}</div>
            ) : patients.length === 0 ? (
              <p className="p-6 text-sm text-muted-foreground">
                No pregnancies yet. Create one, or load the demo data: <code>python -m backend.app.db.seed</code>.
              </p>
            ) : (
              <ul className="divide-y-[1.5px] divide-foreground/20" data-testid="patient-list">
                {patients.map((p) => (
                  <li key={p.id}>
                    <Link href={`/patients/${p.id}`} className="group flex items-center gap-4 px-4 py-4 transition-colors hover:bg-accent/40" data-testid="patient-row">
                      <span className="w-10 shrink-0 font-mono text-2xl font-semibold text-muted-foreground/70 group-hover:text-primary">
                        {String(p.id).padStart(2, "0")}
                      </span>
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-3">
                          <span className="font-display text-xl font-semibold leading-tight">{p.display_name}</span>
                          {p.is_demo && <DemoTag />}
                        </div>
                        <p className="mt-1 font-mono text-[11px] text-muted-foreground">
                          {p.ga_label_today ? `GA ${p.ga_label_today} today` : "Pregnancy over (beyond 45 weeks)"} · EDD {fmtDate(p.edd)} ·{" "}
                          {p.visits} visit{p.visits === 1 ? "" : "s"}
                          {p.last_visit_date && `, last ${fmtDate(p.last_visit_date)}`}
                        </p>
                      </div>
                      <div className="flex shrink-0 items-center gap-2">
                        {p.open_alerts > 0 && <span className="text-xs text-muted-foreground">{p.open_alerts} open</span>}
                        <LevelBadge level={p.highest_open_level} />
                        <ChevronRight className="size-4 text-muted-foreground" />
                      </div>
                    </Link>
                  </li>
                ))}
              </ul>
            )}
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="pb-3">
            <CardTitle>Active alerts <span className="font-sans text-sm font-normal text-muted-foreground">(all patients)</span></CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <AlertList
              alerts={alerts.slice(0, 8)}
              token={user.token}
              onChange={load}
              patientNames={names}
              empty="No active alerts."
            />
            {alerts.length > 8 && <p className="text-xs text-muted-foreground">{alerts.length - 8} more on the patient pages.</p>}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
