"use client";

import { Check, CheckCheck } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { LevelBadge } from "@/components/pregnancy/level-badge";
import { Button } from "@/components/ui/button";
import { ApiError } from "@/lib/api";
import { alertAction, MODULE_LABEL, type Alert } from "@/lib/pregnancy";

/** Alerts with reason, next step and (doctor) acknowledge / resolve. */
export function AlertList({
  alerts,
  token,
  onChange,
  empty = "No active alerts.",
  patientNames,
}: {
  alerts: Alert[];
  token?: string;
  onChange?: () => void;
  empty?: string;
  patientNames?: Map<number, string>;
}) {
  const [busy, setBusy] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function act(id: number, action: "acknowledge" | "resolve") {
    if (!token) return;
    setBusy(id);
    setError(null);
    try {
      await alertAction(token, id, action);
      onChange?.();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Action failed");
    } finally {
      setBusy(null);
    }
  }

  if (!alerts.length) return <p className="text-sm text-muted-foreground" data-testid="no-alerts">{empty}</p>;
  return (
    <ul className="space-y-2" data-testid="alert-list">
      {error && <li className="text-sm text-alarm" role="alert">{error}</li>}
      {alerts.map((a) => (
        <li key={a.id} className="border-[1.5px] border-foreground/30 bg-card p-3" data-testid={`alert-${a.rule}`}>
          <div className="flex flex-wrap items-center gap-2">
            <LevelBadge level={a.level} />
            <span className="font-mono text-xs text-muted-foreground">
              {a.rule} · {MODULE_LABEL[a.module]}
            </span>
            <span className="ml-auto font-mono text-[11px] uppercase tracking-wider text-muted-foreground" data-testid="alert-status">
              {a.status}
            </span>
          </div>
          {patientNames?.has(a.patient_id) && (
            <Link href={`/patients/${a.patient_id}`} className="mt-1 block text-sm font-medium hover:text-primary">
              {patientNames.get(a.patient_id)}
            </Link>
          )}
          <p className="mt-2 text-sm">{a.reason}</p>
          <p className="mt-1 text-sm text-muted-foreground">
            <span className="font-medium text-foreground">Next step:</span> {a.next_step}
          </p>
          {token && a.status !== "resolved" && (
            <div className="mt-2 flex gap-2 print:hidden">
              {a.status === "open" && (
                <Button size="sm" variant="outline" disabled={busy === a.id} onClick={() => act(a.id, "acknowledge")}>
                  <Check /> Acknowledge
                </Button>
              )}
              <Button size="sm" variant="outline" disabled={busy === a.id} onClick={() => act(a.id, "resolve")}>
                <CheckCheck /> Resolve
              </Button>
            </div>
          )}
        </li>
      ))}
    </ul>
  );
}
