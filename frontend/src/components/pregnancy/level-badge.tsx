import { AlertOctagon, AlertTriangle, CheckCircle2, RotateCcw } from "lucide-react";

import type { Level } from "@/lib/pregnancy";
import { cn } from "@/lib/utils";

const STYLE: Record<Level, { cls: string; Icon: typeof AlertOctagon }> = {
  Urgent: { cls: "border-alarm/40 bg-alarm/10 text-alarm", Icon: AlertOctagon },
  Review: { cls: "border-warn/40 bg-warn/10 text-warn", Icon: AlertTriangle },
  "Re-scan": { cls: "border-echo/40 bg-echo/10 text-echo", Icon: RotateCcw },
};

/** Alert level with icon and words (never colour alone). `null` = no open alert. */
export function LevelBadge({ level, className }: { level: Level | null; className?: string }) {
  if (!level)
    return (
      <span className={cn("inline-flex items-center gap-1 rounded-md border border-ok/40 bg-ok/10 px-2 py-0.5 text-xs font-medium text-ok", className)}>
        <CheckCircle2 className="size-3.5" aria-hidden /> No open alert
      </span>
    );
  const { cls, Icon } = STYLE[level];
  return (
    <span className={cn("inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-xs font-semibold", cls, className)}>
      <Icon className="size-3.5" aria-hidden /> {level}
    </span>
  );
}

export function DemoTag() {
  return (
    <span
      className="rounded border border-dashed border-muted-foreground/50 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-muted-foreground"
      title="Fictional pregnancy assembled from public research datasets"
    >
      Demo data
    </span>
  );
}
