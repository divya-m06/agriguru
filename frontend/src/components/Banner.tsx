import React from "react";
import { AlertCircle, AlertTriangle, Info } from "lucide-react";
import { cn } from "../lib/utils";

interface BannerProps {
  type?: "warning" | "error" | "info";
  title?: string;
  message: string;
  className?: string;
}

export const Banner: React.FC<BannerProps> = ({
  type = "warning",
  title,
  message,
  className,
}) => {
  const configs = {
    warning: {
      border: "border-border border-l-2 border-l-warning",
      bg: "bg-warning-bg text-text",
      icon: <AlertTriangle className="h-4 w-4 text-warning shrink-0" />,
    },
    error: {
      border: "border-border border-l-2 border-l-error",
      bg: "bg-error-bg text-text",
      icon: <AlertCircle className="h-4 w-4 text-error shrink-0" />,
    },
    info: {
      border: "border-border border-l-2 border-l-accent",
      bg: "bg-surface-2 text-text",
      icon: <Info className="h-4 w-4 text-accent shrink-0" />,
    },
  };

  const current = configs[type];

  return (
    <div
      role="alert"
      className={cn(
        "rounded-md border p-3 text-xs leading-relaxed flex items-start gap-2.5",
        current.border,
        current.bg,
        className
      )}
    >
      {current.icon}
      <div className="flex-1 min-w-0">
        {title && <div className="font-semibold text-text mb-0.5">{title}</div>}
        <div className="text-muted leading-relaxed">{message}</div>
      </div>
    </div>
  );
};
