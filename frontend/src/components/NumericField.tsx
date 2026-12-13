import React from "react";
import { cn } from "../lib/utils";
import { NumericRange, trainingRangeText } from "../lib/numeric";

interface NumericFieldProps {
  id: string;
  label: string;
  value: string;
  onChange: (raw: string) => void;
  onBlur: () => void;
  unit?: string;
  range?: NumericRange;
  /** Start of the helper text, "Training data" by default. */
  rangeLabel?: string;
  integer?: boolean;
  error?: string;
}

/**
 * A text field for an exact numeric model input. It never rounds, snaps or
 * rewrites what the user typed; parsing happens only on blur/submit.
 */
export const NumericField: React.FC<NumericFieldProps> = ({
  id,
  label,
  value,
  onChange,
  onBlur,
  unit,
  range,
  rangeLabel,
  integer,
  error,
}) => {
  const helpId = `${id}-help`;
  const errorId = `${id}-error`;

  return (
    <div className="flex flex-col gap-1.5">
      <label htmlFor={id} className="text-xs font-medium text-text">
        {label}
        <span className="text-error ml-0.5" aria-hidden="true">*</span>
      </label>
      <div
        className={cn(
          "flex items-center h-10 sm:h-9 w-full rounded-md border bg-surface px-2.5 transition-colors",
          "focus-within:border-accent focus-within:ring-1 focus-within:ring-accent",
          error ? "border-error" : "border-border"
        )}
      >
        <input
          id={id}
          name={id}
          type="text"
          inputMode={integer ? "numeric" : "decimal"}
          autoComplete="off"
          spellCheck={false}
          required
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onBlur={onBlur}
          aria-invalid={error ? true : undefined}
          aria-describedby={error ? `${errorId} ${helpId}` : helpId}
          className="w-full min-w-0 bg-transparent text-sm tabular-nums text-text focus:outline-none"
        />
        {unit && (
          <span className="ml-2 shrink-0 text-xs text-muted select-none" aria-hidden="true">
            {unit}
          </span>
        )}
      </div>
      {error && (
        <span id={errorId} role="alert" className="text-xs text-error">
          {error}
        </span>
      )}
      <span id={helpId} className="text-[11px] text-muted tabular-nums">
        {(range && trainingRangeText(range, unit, rangeLabel)) || "\u00a0"}
      </span>
    </div>
  );
};
