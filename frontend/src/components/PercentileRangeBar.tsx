import React from "react";
import { cn } from "../lib/utils";

interface PercentileRangeBarProps {
  prediction: number;
  interval: [number, number]; // [10th percentile, 90th percentile]
  unit?: string;
  className?: string;
}

export const PercentileRangeBar: React.FC<PercentileRangeBarProps> = ({
  prediction,
  interval,
  unit = "t/ha",
  className,
}) => {
  const [min, max] = interval;
  // Span padding for visualization: expand 10% on each side
  const span = max - min || 1;
  const viewMin = Math.max(0, min - span * 0.15);
  const viewMax = max + span * 0.15;
  const viewSpan = viewMax - viewMin || 1;

  const leftPct = ((min - viewMin) / viewSpan) * 100;
  const widthPct = ((max - min) / viewSpan) * 100;
  const predPct = Math.max(0, Math.min(100, ((prediction - viewMin) / viewSpan) * 100));

  return (
    <div className={cn("flex flex-col gap-2 rounded-md bg-surface-2 p-3.5 border border-border", className)}>
      <div className="flex items-center justify-between text-xs">
        <span className="font-semibold text-text">80% Prediction Interval</span>
        <span className="tabular-nums text-muted text-[11px]">
          10th–90th percentile: {min.toFixed(2)} – {max.toFixed(2)} {unit}
        </span>
      </div>

      {/* Visual Bar Track */}
      <div className="relative h-6 w-full flex items-center my-1 select-none">
        {/* Full baseline */}
        <div className="absolute inset-x-0 h-1.5 rounded-full bg-surface border border-border/50" />

        {/* 80% confidence interval block */}
        <div
          className="absolute h-2.5 rounded bg-accent-deep border border-accent/40"
          style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
        />

        {/* Prediction marker */}
        <div
          className="absolute top-1/2 -mt-3 -ml-1.5 w-3 h-6 flex flex-col items-center z-10"
          style={{ left: `${predPct}%` }}
        >
          <div className="w-1.5 h-full rounded-full bg-accent border border-on-accent shadow-sm" />
        </div>
      </div>

      <div className="flex items-center justify-between text-[11px] text-muted tabular-nums">
        <span>{min.toFixed(2)} {unit}</span>
        <span className="font-semibold text-accent">Prediction: {prediction.toFixed(2)} {unit}</span>
        <span>{max.toFixed(2)} {unit}</span>
      </div>
    </div>
  );
};
