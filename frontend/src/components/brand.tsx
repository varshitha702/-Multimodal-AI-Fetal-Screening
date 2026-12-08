import { cn } from "@/lib/utils";

/** Logo mark: a heartbeat trace that draws a heart, inside a chart-paper square. */
export function LogoMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={cn("size-8", className)} aria-hidden>
      <rect x="1" y="1" width="30" height="30" rx="2" className="fill-card stroke-foreground" strokeWidth="1.6" />
      <path d="M1 11 H31 M1 21 H31 M11 1 V31 M21 1 V31" className="stroke-[hsl(var(--grid))]" strokeWidth="0.6" opacity="0.7" />
      <path
        d="M3 17 H8 L10 14 L12 20 L14 9 L16 25 C 18 22 25 18 24.5 13.2 C 24 9.8 19.6 9.4 16 13.6"
        fill="none"
        className="stroke-foreground"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="16" cy="13.6" r="1.6" className="fill-[hsl(var(--alarm))]" />
    </svg>
  );
}

export function Wordmark() {
  return (
    <span className="flex flex-col leading-none">
      <span className="font-display text-[21px] font-semibold italic tracking-tight">
        Carmenta<span className="ml-0.5 align-top font-mono text-[10px] font-bold not-italic tracking-widest text-primary">AI</span>
      </span>
      <span className="hidden font-mono text-[9px] uppercase tracking-[0.16em] text-muted-foreground sm:block">
        Fetal heart &amp; health chart
      </span>
    </span>
  );
}
