"use client";

// Demo login state (docs/API.md "Demo login"). NOT real authentication: the token only selects the doctor or parent
// view. Kept in sessionStorage so a page reload keeps the role; closing the tab logs out.
import { useRouter } from "next/navigation";
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

import { demoLogin, type Role } from "@/lib/pregnancy";

interface AuthUser {
  token: string;
  role: Role;
  patientId: number | null;
  expiresAt: number;
}

interface Auth {
  user: AuthUser | null;
  ready: boolean;
  login: (role: Role, patientId?: number) => Promise<AuthUser>;
  logout: () => void;
}

const KEY = "carmentaai.demo-login";
const AuthContext = createContext<Auth | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    try {
      const raw = sessionStorage.getItem(KEY);
      const u = raw ? (JSON.parse(raw) as AuthUser) : null;
      if (u && u.expiresAt * 1000 > Date.now()) setUser(u);
    } catch {
      /* storage unavailable: stay logged out */
    }
    setReady(true);
  }, []);

  const login = useCallback(async (role: Role, patientId?: number) => {
    const r = await demoLogin(role, patientId);
    const u = { token: r.token, role: r.role, patientId: r.patient_id, expiresAt: r.expires_at };
    sessionStorage.setItem(KEY, JSON.stringify(u));
    setUser(u);
    return u;
  }, []);

  const logout = useCallback(() => {
    sessionStorage.removeItem(KEY);
    setUser(null);
  }, []);

  const value = useMemo(() => ({ user, ready, login, logout }), [user, ready, login, logout]);
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): Auth {
  const a = useContext(AuthContext);
  if (!a) throw new Error("useAuth must be used inside <AuthProvider>");
  return a;
}

/** The token for a page that needs a role; sends the user to the login page otherwise. */
export function useRequireRole(role: Role): AuthUser | null {
  const { user, ready } = useAuth();
  const router = useRouter();
  const ok = !!user && (user.role === role || (role === "parent" && user.role === "doctor"));
  useEffect(() => {
    if (ready && !ok) router.replace(`/login?next=${encodeURIComponent(window.location.pathname)}`);
  }, [ready, ok, router]);
  return ok ? user : null;
}
