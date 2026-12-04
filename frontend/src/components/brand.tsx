import { cn } from "@/lib/utils";

/** Logo mark: an ultrasound sector fan with a heart inside. */
export function LogoMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={cn("size-7", className)} aria-hidden>
      <defs>
        <linearGradient id="lm" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="hsl(var(--primary))" />
          <stop offset="1" stopColor="hsl(var(--echo))" />
        </linearGradient>
      </defs>
      <path d="M16 3 L29 26 A15 15 0 0 1 3 26 Z" fill="url(#lm)" opacity="0.18" />
      <path d="M16 3 L29 26 A15 15 0 0 1 3 26 Z" fill="none" stroke="url(#lm)" strokeWidth="1.4" />
      <path d="M16 24.5 C10 20.5 9.2 15.6 12.4 14.4 C14.2 13.8 15.4 14.8 16 16 C16.6 14.8 17.8 13.8 19.6 14.4 C22.8 15.6 22 20.5 16 24.5 Z" fill="none" stroke="url(#lm)" strokeWidth="1.7" strokeLinejoin="round" />
      <circle cx="16" cy="3" r="1.6" fill="hsl(var(--echo))" />
    </svg>
  );
}

export function Wordmark() {
  return (
    <span className="flex flex-col leading-none">
      <span className="font-display text-[17px] font-semibold tracking-tight">
        Carmenta<span className="text-primary">AI</span>
      </span>
      <span className="hidden font-mono text-[9px] uppercase tracking-[0.14em] text-muted-foreground sm:block">Heart &amp; Health Screening</span>
    </span>
  );
}
