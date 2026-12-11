import React from "react";

interface SliderProps {
  label: string;
  value: number;
  onChange: (val: number) => void;
  min: number;
  max: number;
  step?: number;
  unit?: string;
  hint?: string;
  error?: string;
  required?: boolean;
}

export const Slider: React.FC<SliderProps> = ({
  label,
  value,
  onChange,
  min,
  max,
  step = 1,
  unit,
  hint,
  error,
  required,
}) => {
  const safeVal = Number.isFinite(value) ? value : min;
  const pct = Math.max(0, Math.min(100, ((safeVal - min) / (max - min || 1)) * 100));

  const handleTextChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const parsed = parseFloat(e.target.value);
    if (!isNaN(parsed)) {
      onChange(parsed);
    }
  };

  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center justify-between text-xs font-medium">
        <label className="text-text select-none">
          {label}
          {required && <span className="text-error ml-0.5">*</span>}
        </label>
        {hint && <span className="text-[11px] text-muted">{hint}</span>}
      </div>

      <div className="flex items-center gap-3">
        {/* Slider input */}
        <div className="flex-1 relative flex items-center">
          <input
            type="range"
            min={min}
            max={max}
            step={step}
            value={safeVal}
            onChange={(e) => onChange(parseFloat(e.target.value))}
            style={{
              background: `linear-gradient(to right, var(--color-accent) 0%, var(--color-accent) ${pct}%, var(--color-surface-2) ${pct}%, var(--color-surface-2) 100%)`,
            }}
            className="w-full h-1.5 rounded-lg appearance-none cursor-pointer accent-accent focus:outline-none focus:ring-1 focus:ring-accent"
          />
        </div>

        {/* Synced Number Input Box */}
        <div className="flex items-center h-8 w-24 rounded-md border border-border bg-surface px-2 transition-colors focus-within:border-accent focus-within:ring-1 focus-within:ring-accent shrink-0">
          <input
            type="number"
            step={step}
            value={Number.isFinite(value) ? value : ""}
            onChange={handleTextChange}
            className="w-full bg-transparent text-xs tabular-nums text-text text-right focus:outline-none [appearance:textfield] [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none"
          />
          {unit && (
            <span className="ml-1 text-[11px] text-muted select-none shrink-0">{unit}</span>
          )}
        </div>
      </div>

      {/* Min / Max bounds footer */}
      <div className="flex items-center justify-between text-[10px] text-muted tabular-nums -mt-0.5">
        <span>{min}</span>
        <span>{max}</span>
      </div>

      {error && <span className="text-xs text-error mt-0.5">{error}</span>}
    </div>
  );
};
