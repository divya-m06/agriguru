import React, { useEffect, useState } from "react";
import { cn } from "../lib/utils";

export interface ResultBarItem {
  label: string;
  probability: number;
  percentage: string;
  subtitle?: string;
}

interface ResultBarsProps {
  items: ResultBarItem[];
  className?: string;
}

export const ResultBars: React.FC<ResultBarsProps> = ({ items, className }) => {
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReducedMotion) {
      setMounted(true);
      return;
    }
    const timer = setTimeout(() => setMounted(true), 40);
    return () => clearTimeout(timer);
  }, []);

  return (
    <div className={cn("flex flex-col gap-3", className)}>
      {items.map((item, idx) => {
        const isTop = idx === 0;
        const widthRatio = Math.max(0.02, Math.min(1, item.probability));

        return (
          <div key={item.label} className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className={cn("font-medium flex items-center gap-1.5", isTop ? "text-text" : "text-muted")}>
                {item.label}
                {isTop && (
                  <span className="px-1.5 py-0.5 rounded-full text-[10px] font-semibold bg-accent-deep text-accent border border-accent/20">
                    Top
                  </span>
                )}
                {item.subtitle && (
                  <span className="font-normal text-muted text-[11px]">
                    ({item.subtitle})
                  </span>
                )}
              </span>
              <span className="tabular-nums font-semibold text-text">
                {item.percentage}
              </span>
            </div>

            {/* Track & Animated Bar */}
            <div className="h-2 w-full rounded-full bg-surface-2 overflow-hidden border border-border/50">
              <div
                className={cn(
                  "h-full rounded-full origin-left",
                  // Not bg-muted/40: Tailwind cannot add alpha to a var() colour and drops the class.
                  isTop ? "bg-accent" : "bg-muted opacity-40"
                )}
                style={{
                  transform: mounted ? `scaleX(${widthRatio})` : "scaleX(0)",
                  transition: `transform 400ms cubic-bezier(0.16, 1, 0.3, 1) ${idx * 60}ms`,
                }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
};
