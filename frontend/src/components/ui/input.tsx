import * as React from "react";

import { cn } from "@/lib/utils";

const Input = React.forwardRef<HTMLInputElement, React.ComponentProps<"input">>(
  ({ className, type, ...props }, ref) => (
    <input
      type={type}
      className={cn(
        "flex h-9 w-full rounded-none border-0 border-b-[1.5px] border-foreground/70 bg-card/70 px-2 py-1 font-mono text-base transition-colors placeholder:font-sans placeholder:text-muted-foreground focus-visible:border-primary focus-visible:bg-accent/40 focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50 md:text-sm",
        className,
      )}
      ref={ref}
      {...props}
    />
  ),
);
Input.displayName = "Input";

export { Input };
