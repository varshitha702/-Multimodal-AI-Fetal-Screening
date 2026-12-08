"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { ApiStatus } from "@/components/api-status";
import { LogoMark, Wordmark } from "@/components/brand";
import { ThemeToggle } from "@/components/theme-toggle";
import { useAuth } from "@/lib/auth";
import { useSession } from "@/lib/session";
import { cn } from "@/lib/utils";

// The chart's index tabs. Labels stay stable (tests and docs refer to them).
export const NAV = [
  { href: "/", label: "Overview", code: "00" },
  { href: "/patients", label: "Patients", code: "P" },
  { href: "/scan", label: "Ultrasound", code: "01" },
  { href: "/ctg", label: "Heart rate", code: "02" },
  { href: "/report", label: "Health summary", code: "03" },
  { href: "/evidence", label: "Evidence", code: "04" },
];

const LEVEL_INK: Record<string, string> = {
  Routine: "text-ok",
  "Review recommended": "text-warn",
  "Urgent review": "text-alarm",
  "Insufficient data": "text-muted-foreground",
};

/** Session tray: what has been analysed in this session (workspace pages). */
function SessionTray() {
  const { scan, ctg, summary } = useSession();
  const items = [
    { label: scan.result?.routing.analysis_type === "head" ? "Head" : scan.result?.routing.analysis_type === "heart" ? "Heart" : "Scan", done: !!scan.result },
    { label: "CTG", done: !!ctg.result },
  ];
  return (
    <Link
      href="/report"
      data-testid="session-tray"
      className="hidden items-center gap-3 border-[1.5px] border-foreground/70 bg-card px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider text-muted-foreground transition-colors hover:border-primary lg:flex"
      title="Current session: open the Fetal health summary"
    >
      {items.map((i) => (
        <span key={i.label} className={cn("flex items-center gap-1", i.done && "text-foreground")}>
          <span aria-hidden>{i.done ? "■" : "□"}</span>
          {i.label}
        </span>
      ))}
      <span className="h-3 w-px bg-foreground/30" />
      <span className={cn("font-bold", summary ? LEVEL_INK[summary.level] : "")}>{summary ? summary.level : "No report"}</span>
    </Link>
  );
}

/** Demo role chip: log in / who is logged in / log out (pregnancy monitor pages). */
function RoleChip() {
  const { user, ready, logout } = useAuth();
  if (!ready) return null;
  if (!user)
    return (
      <Link href="/login" className="border-[1.5px] border-foreground px-2.5 py-1 font-mono text-[10px] font-bold uppercase tracking-wider hover:bg-foreground hover:text-background" data-testid="login-link">
        Log in
      </Link>
    );
  return (
    <span className="flex items-center gap-2 border-[1.5px] border-foreground/70 bg-card px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider" data-testid="role-chip">
      <span className="font-bold text-primary">{user.role}</span>
      <Link href="/login" onClick={logout} className="text-muted-foreground underline-offset-2 hover:text-foreground hover:underline">
        Log out
      </Link>
    </span>
  );
}

export function SiteHeader() {
  const pathname = usePathname();
  const pregnancy = ["/patients", "/parent", "/login"].some((p) => pathname.startsWith(p));
  return (
    <header className="sticky top-0 z-40 border-b-[3px] border-foreground bg-background/95 backdrop-blur print:hidden">
      <div className="mx-auto flex max-w-[1560px] items-end gap-3 px-4 pt-2">
        <Link href="/" className="mb-2 flex shrink-0 items-center gap-2.5" aria-label="CarmentaAI home">
          <LogoMark />
          <Wordmark />
        </Link>
        <nav className="-mb-[3px] flex min-w-0 flex-1 items-end gap-1 overflow-x-auto overflow-y-hidden pl-2 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden sm:ml-2" aria-label="Main">
          {NAV.map((l) => {
            const active = l.href === "/" ? pathname === "/" : pathname.startsWith(l.href);
            return (
              <Link
                key={l.href}
                href={l.href}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "group relative flex shrink-0 items-baseline gap-1.5 border-[1.5px] border-b-0 px-2.5 pb-2 pt-1.5 text-sm transition-colors",
                  active
                    ? "border-foreground bg-background font-semibold text-foreground after:absolute after:inset-x-0 after:-bottom-[3px] after:h-[3px] after:bg-background"
                    : "border-transparent text-muted-foreground hover:border-foreground/30 hover:text-foreground",
                )}
              >
                <span className={cn("hidden font-mono text-[10px] md:inline", active ? "text-primary" : "text-muted-foreground/70")}>{l.code}</span>
                {l.label}
              </Link>
            );
          })}
        </nav>
        <div className="mb-2 ml-auto flex shrink-0 items-center gap-2">
          {/* one chip at a time keeps the tabs readable: the analysis session on the workspace pages, the demo role
              on the pregnancy monitor */}
          {pregnancy ? <RoleChip /> : <SessionTray />}
          <ApiStatus />
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
}
