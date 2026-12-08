// Typed client for the pregnancy tool (backend/app/api/v1/pregnancy_routes.py, docs/API.md "Pregnancy tool").
import { request, type AnalyzeResponse, type RequestedAnalysis } from "@/lib/api";

export type Role = "doctor" | "parent";
export type Level = "Urgent" | "Review" | "Re-scan";
export type Module = "ctg" | "heartbeat" | "heart_us" | "head_us" | "maternal";
export type AlertStatus = "open" | "acknowledged" | "resolved";

export const LEVEL_ORDER: Level[] = ["Urgent", "Review", "Re-scan"];
export const MODULE_LABEL: Record<Module, string> = {
  ctg: "CTG trace",
  heartbeat: "Heartbeat recording",
  heart_us: "Heart ultrasound",
  head_us: "Head ultrasound",
  maternal: "Maternal vitals",
};

export interface LoginResponse {
  token: string;
  role: Role;
  patient_id: number | null;
  expires_at: number;
}

export interface PatientSummary {
  id: number;
  display_name: string;
  lmp: string;
  edd: string;
  is_demo: boolean;
  demo_note: string | null;
  ga_days_today: number | null;
  ga_label_today: string | null;
  visits: number;
  last_visit_date: string | null;
  open_alerts: number;
  highest_open_level: Level | null;
}

export interface Alert {
  id: number;
  patient_id: number;
  visit_id: number | null;
  level: Level;
  rule: string;
  module: Module;
  reason: string;
  next_step: string;
  parent_text: string;
  status: AlertStatus;
  created_at: string;
  acknowledged_at: string | null;
  resolved_at: string | null;
}

export interface ModuleResult {
  id: number;
  visit_id: number;
  module: Module;
  source: string | null;
  figo_category: string | null;
  fhr_baseline_bpm: number | null;
  signal_loss_pct: number | null;
  fhr_bpm: number | null;
  fhr_coverage: number | null;
  ctr: number | null;
  ctar: number | null;
  low_reliability: boolean | null;
  hc_mm: number | null;
  hc_z: number | null;
  hc_centile: number | null;
  plane_ok: boolean | null;
  maternal_risk: string | null;
  maternal_p_high: number | null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  payload: Record<string, any> | null;
  created_at: string;
}

export interface Visit {
  id: number;
  patient_id: number;
  visit_date: string;
  ga_days: number;
  ga_label: string;
  trimester: number;
  note: string | null;
  results: ModuleResult[];
  not_done: string[];
}

export interface Evaluation {
  level: Level | null;
  alerts: Alert[];
  not_assessed: string[];
}

export interface PatientDetail {
  patient: PatientSummary;
  visits: Visit[];
  evaluation: Evaluation;
  disclaimer: string;
}

export interface UploadResponse {
  result: ModuleResult;
  evaluation: Evaluation;
}

export interface SeriesPoint {
  visit_id: number;
  visit_date: string;
  ga_days: number;
  ga_weeks: number;
  value: number;
  module: Module;
  flagged: boolean;
}

export interface Series {
  key: string;
  label: string;
  unit: string;
  reference: string;
  band: [number, number] | null;
  points: SeriesPoint[];
}

export interface Timeline {
  patient_id: number;
  ga_days_today: number | null;
  edd: string;
  series: Series[];
}

export interface ParentView {
  display_name: string;
  ga_label_today: string | null;
  edd: string;
  trimester: number | null;
  messages: string[];
  visits: { visit_date: string; ga_label: string; checks: string[] }[];
  note: string;
  disclaimer: string;
}

export interface MaternalVitals {
  Age: number;
  SystolicBP: number;
  DiastolicBP: number;
  BS: number;
  BodyTemp: number;
  HeartRate: number;
}

const auth = (token: string) => ({ Authorization: `Bearer ${token}` });
const json = (token: string, body: unknown): RequestInit => ({
  method: "POST",
  headers: { ...auth(token), "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const demoLogin = (role: Role, patientId?: number) =>
  request<LoginResponse>("/api/v1/auth/demo-login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ role, patient_id: patientId ?? null }),
  });

export const listPatients = (t: string) => request<PatientSummary[]>("/api/v1/patients", { headers: auth(t) });
export const createPatient = (t: string, body: { display_name: string; lmp?: string; edd?: string }) =>
  request<PatientSummary>("/api/v1/patients", json(t, body));
export const getPatient = (t: string, id: number) => request<PatientDetail>(`/api/v1/patients/${id}`, { headers: auth(t) });
export const createVisit = (t: string, patientId: number, body: { visit_date?: string; note?: string }) =>
  request<Visit>(`/api/v1/patients/${patientId}/visits`, json(t, body));
export const getVisit = (t: string, id: number) => request<Visit>(`/api/v1/visits/${id}`, { headers: auth(t) });
export const getTimeline = (t: string, id: number) =>
  request<Timeline>(`/api/v1/patients/${id}/timeline`, { headers: auth(t) });
export const listAlerts = (t: string, status = "active", patientId?: number) =>
  request<Alert[]>(`/api/v1/alerts?status=${status}${patientId ? `&patient_id=${patientId}` : ""}`, { headers: auth(t) });
export const alertAction = (t: string, id: number, action: "acknowledge" | "resolve") =>
  request<Alert>(`/api/v1/alerts/${id}/${action}`, { method: "POST", headers: auth(t) });
export const getParentView = (t: string, id: number) =>
  request<ParentView>(`/api/v1/patients/${id}/parent`, { headers: auth(t) });

function upload(t: string, visitId: number, module: string, form: FormData) {
  return request<UploadResponse>(`/api/v1/visits/${visitId}/${module}`, { method: "POST", headers: auth(t), body: form });
}

export function uploadCtg(t: string, visitId: number, file: File, fsHz?: number) {
  const f = new FormData();
  f.append("file", file);
  if (fsHz) f.append("fs_hz", String(fsHz));
  return upload(t, visitId, "ctg", f);
}

export function uploadHeartbeat(t: string, visitId: number, file: File, kind: "abdominal_ecg" | "pcg", fsHz?: number) {
  const f = new FormData();
  f.append("file", file);
  f.append("kind", kind);
  if (fsHz) f.append("fs_hz", String(fsHz));
  return upload(t, visitId, "heartbeat", f);
}

export function uploadUltrasound(
  t: string,
  visitId: number,
  file: File,
  analysis: RequestedAnalysis,
  pixelSizeMm: number | null,
  uncertainty: boolean,
) {
  const f = new FormData();
  f.append("file", file);
  f.append("analysis", analysis);
  f.append("uncertainty", String(uncertainty));
  if (pixelSizeMm !== null) f.append("pixel_size_mm", String(pixelSizeMm));
  return upload(t, visitId, "ultrasound", f);
}

export const uploadMaternal = (t: string, visitId: number, v: MaternalVitals) =>
  request<UploadResponse>(`/api/v1/visits/${visitId}/maternal`, json(t, v));

/** The stored ultrasound payload is the /analyze response without its images. */
export const ultrasoundPayload = (r: ModuleResult) => r.payload as unknown as AnalyzeResponse | null;

export const fmtDate = (iso: string) =>
  new Date(`${iso}T00:00:00`).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
