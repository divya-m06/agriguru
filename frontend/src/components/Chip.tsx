import React from "react";
import { cn } from "../lib/utils";

interface ChipProps {
  label: string;
  active?: boolean;
  onClick?: () => void;
  dotColor?: string;
  className?: string;
}

export const Chip: React.FC<ChipProps> = ({
  label,
  active = false,
  onClick,
  dotColor,
  className,
}) => {
  return (
    <button
      type="button"
      onClick={onClick}
      className={cn(
        "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium transition-colors select-none",
        active
          ? "bg-accent-deep text-accent border border-accent/40"
          : "bg-surface text-muted border border-border hover:bg-surface-2 hover:text-text",
        className
      )}
    >
      {dotColor && (
        <span
          className="h-2 w-2 rounded-full shrink-0"
          style={{ backgroundColor: dotColor }}
        />
      )}
      <span>{label}</span>
    </button>
  );
};
