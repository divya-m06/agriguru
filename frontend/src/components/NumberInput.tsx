import React, { forwardRef } from "react";
import { cn } from "../lib/utils";

export interface NumberInputProps
  extends Omit<React.InputHTMLAttributes<HTMLInputElement>, "onChange"> {
  unit?: string;
  hasError?: boolean;
  onChange?: (value: number | undefined) => void;
}

export const NumberInput = forwardRef<HTMLInputElement, NumberInputProps>(
  ({ unit, hasError, className, value, onChange, ...props }, ref) => {
    const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
      const valStr = e.target.value;
      if (valStr === "") {
        onChange?.(undefined);
      } else {
        const num = parseFloat(valStr);
        onChange?.(isNaN(num) ? undefined : num);
      }
    };

    return (
      <div
        className={cn(
          "flex items-center h-8 w-full rounded border border-border bg-background px-2.5 transition-colors",
          "focus-within:border-accent focus-within:ring-1 focus-within:ring-accent",
          hasError && "border-error-text focus-within:border-error-text focus-within:ring-error-text",
          className
        )}
      >
        <input
          ref={ref}
          type="number"
          step="any"
          value={value ?? ""}
          onChange={handleChange}
          className="w-full bg-transparent text-sm tabular-nums text-text placeholder:text-muted focus:outline-none [appearance:textfield] [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none"
          {...props}
        />
        {unit && (
          <span className="ml-1 text-xs text-muted select-none pointer-events-none">
            {unit}
          </span>
        )}
      </div>
    );
  }
);

NumberInput.displayName = "NumberInput";
