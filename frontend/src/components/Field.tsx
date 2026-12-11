import React from "react";
import { cn } from "../lib/utils";

interface FieldProps {
  label: string;
  id?: string;
  hint?: string;
  error?: string;
  required?: boolean;
  className?: string;
  children: React.ReactNode;
}

export const Field: React.FC<FieldProps> = ({
  label,
  id,
  hint,
  error,
  required,
  className,
  children,
}) => {
  return (
    <div className={cn("flex flex-col gap-1.5", className)}>
      <div className="flex items-center justify-between text-xs font-medium text-muted">
        <label htmlFor={id} className="text-text select-none">
          {label}
          {required && <span className="text-error-text ml-0.5">*</span>}
        </label>
        {hint && <span className="text-[11px] text-muted">{hint}</span>}
      </div>
      {children}
      {error && <span className="text-xs text-error-text">{error}</span>}
    </div>
  );
};
