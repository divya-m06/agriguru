import { useEffect, useState } from "react";

/**
 * Animate a number from 0 to `target` for display only. Returns the formatted
 * string; the exact value is always shown elsewhere, so nothing is rounded
 * for calculation.
 */
export function useCountUp(target: number, durationMs = 600, decimals = 2): string {
  const [value, setValue] = useState(target);

  useEffect(() => {
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced || !Number.isFinite(target)) {
      setValue(target);
      return;
    }
    let frame = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / durationMs);
      const eased = 1 - Math.pow(1 - t, 3);
      setValue(target * eased);
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target, durationMs]);

  return value.toFixed(decimals);
}
