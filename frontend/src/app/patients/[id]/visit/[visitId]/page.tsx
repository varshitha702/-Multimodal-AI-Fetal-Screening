"use client";

import { ArrowLeft, ArrowRight, Check, Loader2, SkipForward, Upload } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

import { AlertList } from "@/components/pregnancy/alert-list";
import { FhrTrace, fhrPerSecond } from "@/components/pregnancy/fhr-trace";
import { LevelBadge } from "@/components/pregnancy/level-badge";
import { resultText } from "@/components/pregnancy/result-line";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ApiError, type RequestedAnalysis } from "@/lib/api";
import { useRequireRole } from "@/lib/auth";
import { lookupPixelSize } from "@/lib/pixel-size";
import {
  fmtDate,
  getPatient,
  getVisit,
  uploadCtg,
  uploadHeartbeat,
  uploadMaternal,
  uploadUltrasound,
  type Evaluation,
  type MaternalVitals,
  type Module,
  type ModuleResult,
  type UploadResponse,
  type Visit,
} from "@/lib/pregnancy";
import { cn } from "@/lib/utils";

// Heart first: heart rate, heartbeat recording, heart scan, then the mother, then the head (growth) last.
const STEPS: { key: Module | "summary"; title: string; hint: string }[] = [
  { key: "ctg", title: "Heart rate (CTG)", hint: "CTG trace → FIGO 2015 baseline, variability, decelerations, category" },
  { key: "heartbeat", title: "Heartbeat recording", hint: "Abdominal ECG or heart sounds → fetal heart rate per 10-s window" },
  { key: "heart_us", title: "Heart ultrasound", hint: "Four-chamber view → heart and thorax, area ratio (ASE 2023: normal < 0.34)" },
  { key: "maternal", title: "Maternal vitals", hint: "Six vitals → maternal risk (context for the baby, not a diagnosis)" },
  { key: "head_us", title: "Head and growth", hint: "Trans-thalamic view → head circumference, INTERGROWTH-21st centile" },
  { key: "summary", title: "Visit summary", hint: "Alerts with reasons and next steps" },
];

interface Sample {
  label: string;
  url: string;
  name: string;
  type: string;
  note: string;
}

async function sampleFile(s: Sample): Promise<File> {
  const blob = await (await fetch(s.url)).blob();
  return new File([blob], s.name, { type: s.type });
}

function FileField({ id, accept, file, onFile, samples }: {
  id: string;
  accept: string;
  file: File | null;
  onFile: (f: File | null, sample?: Sample) => void;
  samples: Sample[];
}) {
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>File</Label>
      <Input id={id} type="file" accept={accept} onChange={(e) => onFile(e.target.files?.[0] ?? null)} data-testid={`${id}-input`} />
      {file && <p className="text-xs text-muted-foreground">Selected: {file.name} ({(file.size / 1024).toFixed(0)} KB)</p>}
      {samples.length > 0 && (
        <div className="flex flex-wrap gap-2" data-testid={`${id}-samples`}>
          {samples.map((s) => (
            <Button key={s.url} type="button" size="sm" variant="secondary" title={s.note}
              onClick={async () => onFile(await sampleFile(s), s)}>
              Sample: {s.label}
            </Button>
          ))}
        </div>
      )}
    </div>
  );
}

function Stored({ r }: { r: ModuleResult | undefined }) {
  if (!r) return null;
  return (
    <div className="relative border-[1.5px] border-dashed border-primary/70 bg-accent/30 p-3 text-sm" data-testid={`stored-${r.module}`}>
      <p className="flex items-center gap-1.5 font-semibold"><Check className="size-4 text-primary" /> Stored for this visit</p>
      <span className="hand absolute -top-4 right-3 rotate-3 text-xl">filed ✓</span>
      <p className="mt-1 text-muted-foreground">{resultText(r)}</p>
      {r.source && <p className="mt-0.5 font-mono text-[11px] text-muted-foreground/70">{r.source}</p>}
    </div>
  );
}

type Submit = (run: () => Promise<UploadResponse>) => Promise<void>;

// ---------------------------------------------------------------- steps
function CtgStep({ token, visitId, stored, submit }: StepProps) {
  const [file, setFile] = useState<File | null>(null);
  const [trace, setTrace] = useState<number[] | null>(null);
  const r = stored.ctg;
  async function pick(f: File | null) {
    setFile(f);
    setTrace(f ? fhrPerSecond(await f.text()) : null);
  }
  const p = r?.payload;
  return (
    <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); if (file) submit(() => uploadCtg(token, visitId, file)); }}>
      <FileField id="ctg" accept=".csv,text/csv" file={file} onFile={pick} samples={[
        { label: "CTU-UHB 1004", url: "/samples/ctg_CTU-UHB_1004_stage1.csv", name: "ctg_CTU-UHB_1004_stage1.csv", type: "text/csv", note: "CTU-UHB record 1004, first stage, 60 min, FHR + UC" },
        { label: "CTU-UHB 1007", url: "/samples/ctg_CTU-UHB_1007_stage1.csv", name: "ctg_CTU-UHB_1007_stage1.csv", type: "text/csv", note: "CTU-UHB record 1007, first stage, 60 min, FHR + UC" },
      ]} />
      <p className="text-xs text-muted-foreground">CSV columns <code>fhr</code> (bpm), optional <code>uc</code> and <code>time_s</code> (4 Hz if no time column). At least 10 minutes.</p>
      <Button type="submit" disabled={!file}><Upload /> Analyse trace</Button>
      <Stored r={r} />
      {p && (
        <div className="space-y-2" data-testid="figo-result">
          {trace && <FhrTrace perSecond={trace} baselinePerMin={p.baseline_per_min ?? []} />}
          <p className="text-sm"><span className="font-medium">Why:</span> {(p.reasons as string[]).join("; ")}</p>
          <p className="text-xs text-muted-foreground">
            Accelerations {p.accelerations} · decelerations {p.decelerations} · contractions {p.uc_channel ? p.contractions : "no UC channel"} ·
            variability {p.variability_bpm?.toFixed?.(1) ?? "n/a"} bpm · usable signal {p.trace?.usable_pct} %
          </p>
          <p className="text-xs text-muted-foreground">Not assessed: {(p.not_assessed as string[]).join("; ")}</p>
        </div>
      )}
    </form>
  );
}

function HeartbeatStep({ token, visitId, stored, submit }: StepProps) {
  const [file, setFile] = useState<File | null>(null);
  const [kind, setKind] = useState<"abdominal_ecg" | "pcg">("abdominal_ecg");
  const [fs, setFs] = useState("500");
  const r = stored.heartbeat;
  return (
    <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); if (file) submit(() => uploadHeartbeat(token, visitId, file, kind, kind === "abdominal_ecg" ? Number(fs) : undefined)); }}>
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="space-y-1">
          <Label htmlFor="hbkind">Recording type</Label>
          <select id="hbkind" value={kind} onChange={(e) => setKind(e.target.value as "abdominal_ecg" | "pcg")}
            className="h-9 w-full rounded-md border border-input bg-background px-2 text-sm">
            <option value="abdominal_ecg">Abdominal ECG (CSV, one column per channel)</option>
            <option value="pcg">Heart sounds (WAV; experimental)</option>
          </select>
        </div>
        {kind === "abdominal_ecg" && (
          <div className="space-y-1">
            <Label htmlFor="hbfs">Sample rate (Hz)</Label>
            <Input id="hbfs" inputMode="decimal" value={fs} onChange={(e) => setFs(e.target.value)} />
          </div>
        )}
      </div>
      <FileField id="heartbeat" accept={kind === "pcg" ? ".wav,audio/wav" : ".csv,text/csv"} file={file}
        onFile={(f, s) => { setFile(f); if (s) { setKind("abdominal_ecg"); setFs("500"); } }} samples={[
          { label: "Matonia B1-05 (60 s)", url: "/samples/heartbeat_Matonia_B1_05_60s.csv", name: "heartbeat_Matonia_B1_05_60s.csv", type: "text/csv", note: "Matonia et al. 2020, B1_Pregnancy_05, 4 channels, 500 Hz" },
        ]} />
      <p className="text-xs text-muted-foreground">
        Validation (MODEL_CARD M2): abdominal ECG MAE 1.2–3.0 bpm, about 95 % of windows within ±5 bpm; heart sounds 5.3 bpm, 76 %, rate found in only 46 % of windows.
      </p>
      <Button type="submit" disabled={!file}><Upload /> Estimate heart rate</Button>
      <Stored r={r} />
    </form>
  );
}

function UltrasoundStep({ token, visitId, stored, submit, head }: StepProps & { head?: boolean }) {
  const [file, setFile] = useState<File | null>(null);
  const [analysis, setAnalysis] = useState<RequestedAnalysis>(head ? "head" : "auto");
  const [pixel, setPixel] = useState("");
  const [uncertainty, setUncertainty] = useState(true);
  const r = head ? stored.head_us : stored.heart_us ?? stored.head_us;
  const routing = r?.payload?.routing;
  async function pick(f: File | null) {
    setFile(f);
    if (f && head) {
      const m = await lookupPixelSize(f);
      if (m) setPixel(String(m.pixelSizeMm));
    }
  }
  const samples: Sample[] = head
    ? [{ label: "HC18 544", url: "/demo/head_HC18_544_HC.png", name: "head_HC18_544_HC.png", type: "image/png", note: "HC18 test split; pixel spacing filled in automatically" }]
    : [
        { label: "FOCUS 008", url: "/demo/heart_FOCUS_test_008.png", name: "heart_FOCUS_test_008.png", type: "image/png", note: "FOCUS test split" },
        { label: "FOCUS 044", url: "/demo/heart_FOCUS_test_044.png", name: "heart_FOCUS_test_044.png", type: "image/png", note: "FOCUS test split; worst CTR error, flagged low reliability" },
      ];
  return (
    <form className="space-y-4" onSubmit={(e) => {
      e.preventDefault();
      if (file) submit(() => uploadUltrasound(token, visitId, file, analysis, pixel ? Number(pixel) : null, uncertainty));
    }}>
      <FileField id={head ? "head" : "heart"} accept="image/png,image/jpeg" file={file} onFile={pick} samples={samples} />
      <div className="grid gap-3 sm:grid-cols-3">
        <div className="space-y-1">
          <Label htmlFor={`${head ? "h" : "c"}an`}>What is the image?</Label>
          <select id={`${head ? "h" : "c"}an`} value={analysis} onChange={(e) => setAnalysis(e.target.value as RequestedAnalysis)}
            className="h-9 w-full rounded-md border border-input bg-background px-2 text-sm" data-testid="routing-choice">
            <option value="auto">Detect automatically</option>
            <option value="heart">Heart (override)</option>
            <option value="head">Head (override)</option>
          </select>
        </div>
        {head && (
          <div className="space-y-1">
            <Label htmlFor="px">Pixel spacing (mm/pixel)</Label>
            <Input id="px" inputMode="decimal" value={pixel} onChange={(e) => setPixel(e.target.value)} placeholder="needed for HC in mm" />
          </div>
        )}
        <label className="flex items-end gap-2 pb-2 text-sm">
          <input type="checkbox" checked={uncertainty} onChange={(e) => setUncertainty(e.target.checked)} />
          Uncertainty (8 TTA passes)
        </label>
      </div>
      <p className="text-xs text-muted-foreground">The visit&apos;s gestational age is used for the head centile. Images that are neither view are not stored.</p>
      <Button type="submit" disabled={!file}><Upload /> Analyse image</Button>
      {routing && <p className="text-xs text-muted-foreground" data-testid="routing-message">Routing: {routing.message}</p>}
      <Stored r={r} />
    </form>
  );
}

const EXAMPLES: Record<string, MaternalVitals> = {
  "example A": { Age: 25, SystolicBP: 120, DiastolicBP: 80, BS: 7.5, BodyTemp: 98, HeartRate: 76 },
  "example B": { Age: 35, SystolicBP: 140, DiastolicBP: 100, BS: 15, BodyTemp: 98, HeartRate: 90 },
};
const FIELDS: { k: keyof MaternalVitals; label: string }[] = [
  { k: "Age", label: "Age (years)" },
  { k: "SystolicBP", label: "Systolic BP (mmHg)" },
  { k: "DiastolicBP", label: "Diastolic BP (mmHg)" },
  { k: "BS", label: "Blood glucose (mmol/L)" },
  { k: "BodyTemp", label: "Body temperature (°F)" },
  { k: "HeartRate", label: "Heart rate (bpm)" },
];

function MaternalStep({ token, visitId, stored, submit }: StepProps) {
  const [v, setV] = useState<Record<string, string>>({});
  const r = stored.maternal;
  const complete = FIELDS.every((f) => v[f.k] !== undefined && v[f.k] !== "" && Number.isFinite(Number(v[f.k])));
  const factors = r?.payload?.top_factors as { feature: string; value: number; direction: string }[] | undefined;
  return (
    <form className="space-y-4" onSubmit={(e) => {
      e.preventDefault();
      if (complete) submit(() => uploadMaternal(token, visitId, Object.fromEntries(FIELDS.map((f) => [f.k, Number(v[f.k])])) as unknown as MaternalVitals));
    }}>
      <div className="grid gap-3 sm:grid-cols-3">
        {FIELDS.map((f) => (
          <div key={f.k} className="space-y-1">
            <Label htmlFor={f.k}>{f.label}</Label>
            <Input id={f.k} inputMode="decimal" value={v[f.k] ?? ""} onChange={(e) => setV((s) => ({ ...s, [f.k]: e.target.value }))} />
          </div>
        ))}
      </div>
      <div className="flex flex-wrap gap-2">
        {Object.entries(EXAMPLES).map(([name, ex]) => (
          <Button key={name} type="button" size="sm" variant="secondary" onClick={() => setV(Object.fromEntries(Object.entries(ex).map(([k, x]) => [k, String(x)])))}>
            Fill {name}
          </Button>
        ))}
      </div>
      <p className="text-xs text-muted-foreground">
        Model: UCI Maternal Health Risk (labels from the dataset; macro-F1 0.65 on held-out vectors). Context for the baby&apos;s risk, not a diagnosis.
      </p>
      <Button type="submit" disabled={!complete}><Upload /> Assess</Button>
      <Stored r={r} />
      {factors && (
        <p className="text-xs text-muted-foreground" data-testid="maternal-factors">
          Pushed the prediction most: {factors.map((f) => `${f.feature} ${f.value} (${f.direction})`).join(", ")}
          {r?.payload?.outside_training_range?.length ? `. Outside the training range: ${r.payload.outside_training_range.join(", ")}` : ""}
        </p>
      )}
    </form>
  );
}

interface StepProps {
  token: string;
  visitId: number;
  stored: Partial<Record<Module, ModuleResult>>;
  submit: Submit;
}

// ---------------------------------------------------------------- page
export default function VisitPage() {
  const user = useRequireRole("doctor");
  const params = useParams<{ id: string; visitId: string }>();
  const patientId = Number(params.id);
  const visitId = Number(params.visitId);
  const [visit, setVisit] = useState<Visit | null>(null);
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [step, setStep] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const top = useRef<HTMLDivElement>(null);

  const load = useCallback(() => {
    if (!user) return;
    Promise.all([getVisit(user.token, visitId), getPatient(user.token, patientId)])
      .then(([v, p]) => {
        setVisit(v);
        setEvaluation(p.evaluation);
      })
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load the visit"));
  }, [user, visitId, patientId]);
  useEffect(load, [load]);

  const submit: Submit = async (run) => {
    setBusy(true);
    setError(null);
    try {
      const res = await run();
      setEvaluation(res.evaluation);
      if (user) setVisit(await getVisit(user.token, visitId));
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Upload failed");
    } finally {
      setBusy(false);
    }
  };

  if (!user) return null;
  if (!visit) return <p className="mx-auto max-w-5xl px-4 py-8 text-sm text-muted-foreground">{error ?? "Loading visit..."}</p>;
  const stored = Object.fromEntries(visit.results.map((r) => [r.module, r])) as Partial<Record<Module, ModuleResult>>;
  const cur = STEPS[step];
  const props: StepProps = { token: user.token, visitId, stored, submit };
  const go = (i: number) => {
    setError(null);
    setStep(i);
    top.current?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <div ref={top} className="mx-auto max-w-5xl space-y-6 px-4 py-8">
      <Link href={`/patients/${patientId}`} className="inline-flex items-center gap-1 text-sm text-muted-foreground hover:text-foreground">
        <ArrowLeft className="size-4" /> Back to the patient
      </Link>
      <div>
        <p className="readout">Visit {fmtDate(visit.visit_date)} · GA {visit.ga_label}</p>
        <h1 className="mt-1 font-display text-[clamp(2.4rem,5.5vw,4.4rem)] font-semibold leading-[0.92] tracking-tight">
          New visit, <span className="italic text-primary">heart first.</span>
        </h1>
      </div>
      <ol className="grid grid-cols-3 gap-1.5 sm:grid-cols-6" data-testid="visit-steps">
        {STEPS.map((s, i) => {
          const done = s.key !== "summary" && !!stored[s.key as Module];
          return (
            <li key={s.key}>
              <button onClick={() => go(i)} aria-current={i === step ? "step" : undefined}
                className={cn("w-full border-[1.5px] px-2 py-2 text-left text-xs transition-colors",
                  i === step ? "border-foreground bg-foreground text-background" : "border-foreground/30 bg-card hover:border-foreground")}>
                <span className="font-mono text-[10px] text-muted-foreground">{i + 1}</span>{" "}
                {done && <Check className="inline size-3 text-primary" aria-label="done" />} {s.title}
              </button>
            </li>
          );
        })}
      </ol>
      <Card>
        <CardHeader>
          <CardTitle data-testid="step-title" className="text-2xl">{step + 1}. {cur.title}</CardTitle>
          <CardDescription>{cur.hint}</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {cur.key === "ctg" && <CtgStep {...props} />}
          {cur.key === "heartbeat" && <HeartbeatStep {...props} />}
          {cur.key === "heart_us" && <UltrasoundStep {...props} />}
          {cur.key === "maternal" && <MaternalStep {...props} />}
          {cur.key === "head_us" && <UltrasoundStep {...props} head />}
          {cur.key === "summary" && evaluation && (
            <div className="space-y-4" data-testid="visit-summary">
              <div className="flex items-center gap-2"><span className="text-sm">Overall:</span> <LevelBadge level={evaluation.level} /></div>
              <AlertList alerts={evaluation.alerts} token={user.token} onChange={load} />
              {evaluation.not_assessed.length > 0 && (
                <p className="text-sm text-muted-foreground">Not assessed at this visit: {evaluation.not_assessed.join("; ")}.</p>
              )}
              <Button asChild><Link href={`/patients/${patientId}`}>Open the patient timeline</Link></Button>
            </div>
          )}
          {busy && <p className="flex items-center gap-2 text-sm text-muted-foreground"><Loader2 className="size-4 animate-spin" /> Analysing...</p>}
          {error && <p className="text-sm text-alarm" role="alert" data-testid="step-error">{error}</p>}
        </CardContent>
      </Card>
      {cur.key !== "summary" && (
        <div className="flex justify-between">
          <Button variant="ghost" disabled={step === 0} onClick={() => go(step - 1)}><ArrowLeft /> Back</Button>
          <Button variant={stored[cur.key as Module] ? "default" : "outline"} onClick={() => go(step + 1)} data-testid="next-step">
            {stored[cur.key as Module] ? <>Next <ArrowRight /></> : <>Skip <SkipForward /></>}
          </Button>
        </div>
      )}
    </div>
  );
}
