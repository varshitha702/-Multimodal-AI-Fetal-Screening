import { AlertOctagon, AlertTriangle, CheckCircle2, RotateCcw } from "lucide-react";

import type { Level } from "@/lib/pregnancy";
import { cn } from "@/lib/utils";

const STYLE: Record<Level, { cls: string; Icon: typeof AlertOctagon }> = {
  Urgent: { cls: "text-alarm", Icon: AlertOctagon },
  Review: { cls: "text-warn", Icon: AlertTriangle },
  "Re-scan": { cls: "text-echo", Icon: RotateCcw },
};

/** Alert level as a rubber stamp: icon + word, never colour alone. `null` = no open alert. */
export function LevelBadge({ level, className, large }: { level: Level | null; className?: string; large?: boolean }) {
  if (!level)
    return (
      <span className={cn("inline-flex items-center gap-1 font-mono text-[11px] font-semibold uppercase tracking-wider text-ok", className)}>
        <CheckCircle2 className="size-3.5" aria-hidden /> No open alert
      </span>
    );
  const { cls, Icon } = STYLE[level];
  return (
    <span className={cn("stamp", large && "stamp-lg", cls, className)}>
      <Icon className={large ? "size-4" : "size-3.5"} aria-hidden /> {level}
    </span>
  );
}

export function DemoTag() {
  return (
    <span
      className="hand -rotate-3 text-lg leading-none text-primary"
      title="Fictional pregnancy assembled from public research datasets"
    >
      demo data
    </span>
  );
}
