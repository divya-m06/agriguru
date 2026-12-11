import React, { useState, useRef, useCallback } from "react";
import { cn } from "../lib/utils";

interface CompareSliderProps {
  originalSrc: string;
  overlaySrc: string;
  className?: string;
}

type ViewMode = "split" | "original" | "overlay" | "heatmap";

export const CompareSlider: React.FC<CompareSliderProps> = ({
  originalSrc,
  overlaySrc,
  className,
}) => {
  const [mode, setMode] = useState<ViewMode>("split");
  const [splitPos, setSplitPos] = useState(50); // percentage 0-100
  const [opacity, setOpacity] = useState(70);
  const containerRef = useRef<HTMLDivElement>(null);
  const isDragging = useRef(false);

  const updateSplit = useCallback((clientX: number) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(clientX - rect.left, rect.width));
    setSplitPos((x / rect.width) * 100);
  }, []);

  const handleMouseDown = () => {
    isDragging.current = true;
    const handleMouseMove = (e: MouseEvent) => {
      if (isDragging.current) updateSplit(e.clientX);
    };
    const handleMouseUp = () => {
      isDragging.current = false;
      window.removeEventListener("mousemove", handleMouseMove);
      window.removeEventListener("mouseup", handleMouseUp);
    };
    window.addEventListener("mousemove", handleMouseMove);
    window.addEventListener("mouseup", handleMouseUp);
  };

  const handleTouchMove = (e: React.TouchEvent) => {
    if (e.touches[0]) updateSplit(e.touches[0].clientX);
  };

  return (
    <div className={cn("flex flex-col gap-3", className)}>
      {/* Mode Controls Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center rounded-md border border-border bg-surface p-0.5">
          {(["split", "original", "overlay", "heatmap"] as ViewMode[]).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setMode(m)}
              className={cn(
                "px-2.5 py-1 rounded-sm text-[11px] font-medium capitalize transition-colors",
                mode === m
                  ? "bg-surface-2 text-text border border-border"
                  : "text-muted hover:text-text"
              )}
            >
              {m}
            </button>
          ))}
        </div>

        {mode === "overlay" && (
          <div className="flex items-center gap-2 text-[11px] text-muted">
            <span>Opacity:</span>
            <input
              type="range"
              min="0"
              max="100"
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
              className="w-20 h-1 bg-surface-2 rounded-lg appearance-none cursor-pointer accent-accent"
            />
            <span className="tabular-nums w-7">{opacity}%</span>
          </div>
        )}
      </div>

      {/* Visual Container */}
      <div
        ref={containerRef}
        className="relative h-64 sm:h-72 w-full rounded-card border border-border bg-surface overflow-hidden select-none"
        onTouchMove={handleTouchMove}
      >
        {mode === "original" && (
          <img src={originalSrc} alt="Original Leaf" className="h-full w-full object-contain" />
        )}

        {mode === "heatmap" && (
          <img src={overlaySrc} alt="Grad-CAM Heatmap" className="h-full w-full object-contain" />
        )}

        {mode === "overlay" && (
          <div className="relative h-full w-full">
            <img src={originalSrc} alt="Original leaf" className="absolute inset-0 h-full w-full object-contain" />
            <img
              src={overlaySrc}
              alt="Grad-CAM attention overlay"
              className="absolute inset-0 h-full w-full object-contain"
              style={{ opacity: opacity / 100 }}
            />
          </div>
        )}

        {mode === "split" && (
          <div className="relative h-full w-full">
            {/* Under layer: Overlay */}
            <div className="relative h-full w-full">
              <img src={originalSrc} alt="Original base" className="absolute inset-0 h-full w-full object-contain" />
              <img src={overlaySrc} alt="Attention overlay" className="absolute inset-0 h-full w-full object-contain opacity-80" />
            </div>

            {/* Over layer: Original with clipPath */}
            <div
              className="absolute inset-0 overflow-hidden"
              style={{ clipPath: `inset(0 ${100 - splitPos}% 0 0)` }}
            >
              <img src={originalSrc} alt="Original leaf crop" className="h-full w-full object-contain" />
            </div>

            {/* Draggable Divider Line */}
            <div
              role="slider"
              aria-label="Before after comparison divider"
              aria-valuenow={Math.round(splitPos)}
              tabIndex={0}
              onMouseDown={handleMouseDown}
              onKeyDown={(e) => {
                if (e.key === "ArrowLeft") setSplitPos((p) => Math.max(0, p - 5));
                if (e.key === "ArrowRight") setSplitPos((p) => Math.min(100, p + 5));
              }}
              style={{ left: `${splitPos}%` }}
              className="absolute inset-y-0 -ml-2.5 w-5 flex items-center justify-center cursor-ew-resize z-20 focus:outline-none"
            >
              <div className="w-0.5 h-full bg-accent shadow-sm" />
              <div className="absolute h-6 w-6 rounded-full bg-surface border border-accent text-accent flex items-center justify-center text-[10px] shadow-sm select-none">
                ↔
              </div>
            </div>

            {/* Labels */}
            <span className="absolute bottom-2 left-2 text-[10px] font-medium bg-background/80 text-muted px-1.5 py-0.5 rounded border border-border pointer-events-none">
              Original
            </span>
            <span className="absolute bottom-2 right-2 text-[10px] font-medium bg-background/80 text-accent px-1.5 py-0.5 rounded border border-border pointer-events-none">
              Attention
            </span>
          </div>
        )}
      </div>
    </div>
  );
};
