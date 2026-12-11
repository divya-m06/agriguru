import React, { useEffect, useState } from "react";

interface ConfidenceRingProps {
  percentage: number; // 0 to 100
  size?: number;
  strokeWidth?: number;
  label?: string;
}

export const ConfidenceRing: React.FC<ConfidenceRingProps> = ({
  percentage,
  size = 72,
  strokeWidth = 6,
  label,
}) => {
  const [animatedPct, setAnimatedPct] = useState(0);

  useEffect(() => {
    // Check prefers-reduced-motion
    const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReducedMotion) {
      setAnimatedPct(percentage);
      return;
    }

    const timer = setTimeout(() => {
      setAnimatedPct(percentage);
    }, 50);
    return () => clearTimeout(timer);
  }, [percentage]);

  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (animatedPct / 100) * circumference;

  return (
    <div className="flex flex-col items-center justify-center">
      <div className="relative" style={{ width: size, height: size }}>
        <svg width={size} height={size} className="transform -rotate-90">
          {/* Background Track */}
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            stroke="var(--color-accent-deep)"
            strokeWidth={strokeWidth}
            fill="transparent"
          />
          {/* Animated Accent Arc */}
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            stroke="var(--color-accent)"
            strokeWidth={strokeWidth}
            fill="transparent"
            strokeDasharray={circumference}
            strokeDashoffset={offset}
            strokeLinecap="round"
            style={{
              transition: "stroke-dashoffset 600ms cubic-bezier(0.16, 1, 0.3, 1)",
            }}
          />
        </svg>
        <div className="absolute inset-0 flex items-center justify-center">
          <span className="text-xs font-semibold tabular-nums text-text">
            {animatedPct.toFixed(1)}%
          </span>
        </div>
      </div>
      {label && <span className="text-[10px] text-muted mt-1">{label}</span>}
    </div>
  );
};
