"use client";

import { CalendarHeart, HeartPulse, MessageCircleHeart } from "lucide-react";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError } from "@/lib/api";
import { useRequireRole } from "@/lib/auth";
import { fmtDate, getParentView, type ParentView } from "@/lib/pregnancy";

/** The parent's view: plain language only (no numbers, findings or diagnoses); the disclaimer is always shown. */
export default function ParentPage() {
  const user = useRequireRole("parent"); // a doctor may preview
  const id = Number(useParams<{ id: string }>().id);
  const [data, setData] = useState<ParentView | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!user) return;
    getParentView(user.token, id)
      .then(setData)
      .catch((e) => setError(e instanceof ApiError ? (e.status === 403 ? "You can only see your own pregnancy." : e.message) : "Could not load"));
  }, [user, id]);

  if (!user) return null;
  return (
    <div className="mx-auto max-w-2xl space-y-5 px-4 py-8">
      {user.role === "doctor" && (
        <p className="rounded-md border border-dashed px-3 py-2 text-xs text-muted-foreground">Doctor preview of the parent view.</p>
      )}
      {error && <p className="text-sm text-alarm" role="alert">{error}</p>}
      {!data && !error && <Skeleton className="h-48" />}
      {data && (
        <>
          <div>
            <p className="readout">Your pregnancy</p>
            <h1 className="mt-1 font-display text-[clamp(2.6rem,7vw,4.4rem)] font-semibold italic leading-[0.95] tracking-tight" data-testid="parent-name">{data.display_name}</h1>
            <p className="mt-2 text-muted-foreground">
              {data.ga_label_today ? `You are ${data.ga_label_today.replace("+", " weeks and ")} days pregnant` : "Your pregnancy record"}
              {data.trimester ? ` (trimester ${data.trimester})` : ""}. Due date: {fmtDate(data.edd)}.
            </p>
          </div>
          <Card data-testid="parent-messages">
            <CardHeader className="pb-2">
              <CardTitle className="flex items-center gap-2 text-base"><MessageCircleHeart className="size-5 text-primary" /> From your care team</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
              {data.messages.length === 0 ? (
                <p>No follow-up has been asked for after your latest checks. Keep your next appointment as planned.</p>
              ) : (
                data.messages.map((m) => (
                  <p key={m} className="rounded-md bg-accent/50 p-3">{m}</p>
                ))
              )}
              <p className="text-sm text-muted-foreground">{data.note}</p>
            </CardContent>
          </Card>
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="flex items-center gap-2 text-base"><CalendarHeart className="size-5 text-primary" /> Your visits</CardTitle>
            </CardHeader>
            <CardContent>
              {data.visits.length === 0 ? (
                <p className="text-muted-foreground">No visits recorded yet.</p>
              ) : (
                <ol className="space-y-2" data-testid="parent-visits">
                  {[...data.visits].reverse().map((v) => (
                    <li key={`${v.visit_date}-${v.ga_label}`} className="flex gap-3">
                      <HeartPulse className="mt-0.5 size-4 shrink-0 text-primary" />
                      <span>
                        <span className="font-medium">{fmtDate(v.visit_date)}</span> ({v.ga_label.replace("+", " weeks ")} days):{" "}
                        {v.checks.length ? v.checks.join(", ") : "visit, no checks recorded"}
                      </span>
                    </li>
                  ))}
                </ol>
              )}
            </CardContent>
          </Card>
          <p className="text-xs text-muted-foreground" role="note">{data.disclaimer} If you are worried at any time, contact your doctor or midwife.</p>
        </>
      )}
    </div>
  );
}
