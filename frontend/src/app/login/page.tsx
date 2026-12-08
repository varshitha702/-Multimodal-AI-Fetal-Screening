"use client";

import { Baby, Stethoscope } from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ApiError } from "@/lib/api";
import { useAuth } from "@/lib/auth";

function LoginForm() {
  const { login } = useAuth();
  const router = useRouter();
  const next = useSearchParams().get("next");
  const [pregnancy, setPregnancy] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function go(role: "doctor" | "parent") {
    setError(null);
    const id = Number(pregnancy);
    if (role === "parent" && (!Number.isInteger(id) || id < 1)) {
      setError("Enter the pregnancy number your clinic gave you.");
      return;
    }
    setBusy(true);
    try {
      const u = await login(role, role === "parent" ? id : undefined);
      const fallback = u.role === "doctor" ? "/patients" : `/parent/${u.patientId}`;
      router.push(next && next.startsWith(`/${u.role === "doctor" ? "patients" : "parent"}`) ? next : fallback);
    } catch (e) {
      setError(e instanceof ApiError ? (e.status === 404 ? "No pregnancy with that number." : e.message) : "Login failed");
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto max-w-3xl px-4 py-12">
      <p className="readout">Pregnancy monitor</p>
      <h1 className="mt-2 font-display text-[clamp(2.8rem,7vw,5rem)] font-semibold leading-[0.9] tracking-tight">
        Who is reading <span className="italic text-primary">the chart?</span>
      </h1>
      <p className="mt-2 max-w-xl text-sm text-muted-foreground">
        Demo login: choose a role. There are no passwords and no accounts; this is <strong>not real authentication</strong>.
        The demo pregnancies are fictional, assembled from public research datasets. Do not enter real patient data.
      </p>
      <div className="mt-8 grid gap-4 sm:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2"><Stethoscope className="size-5 text-primary" /> Doctor</CardTitle>
            <CardDescription>Patient list by alert level, timelines, new visits (heart first), alerts.</CardDescription>
          </CardHeader>
          <CardContent>
            <Button className="w-full" disabled={busy} onClick={() => go("doctor")} data-testid="login-doctor">
              Continue as doctor
            </Button>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2"><Baby className="size-5 text-primary" /> Parent</CardTitle>
            <CardDescription>Your pregnancy in plain language: visits, checks done and any follow-up.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-2">
            <Label htmlFor="pregnancy">Pregnancy number</Label>
            <Input id="pregnancy" inputMode="numeric" placeholder="e.g. 2" value={pregnancy}
              onChange={(e) => setPregnancy(e.target.value.trim())} data-testid="pregnancy-number" />
            <Button className="w-full" variant="outline" disabled={busy} onClick={() => go("parent")} data-testid="login-parent">
              Continue as parent
            </Button>
          </CardContent>
        </Card>
      </div>
      {error && <p className="mt-4 text-sm text-alarm" role="alert">{error}</p>}
    </div>
  );
}

export default function LoginPage() {
  return (
    <Suspense fallback={null}>
      <LoginForm />
    </Suspense>
  );
}
