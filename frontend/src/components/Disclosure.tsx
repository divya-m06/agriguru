import React, { useState } from "react";
import { ChevronRight } from "lucide-react";
import { cn, formatDateTime } from "../lib/utils";
import { ModelDetailItem } from "../api/types";

interface DisclosureProps {
  model?: ModelDetailItem;
  className?: string;
}

export const Disclosure: React.FC<DisclosureProps> = ({ model, className }) => {
  const [isOpen, setIsOpen] = useState(false);

  if (!model) return null;

  return (
    <div className={cn("rounded border border-border bg-surface/40 text-xs", className)}>
      <button
        type="button"
        onClick={() => setIsOpen(!isOpen)}
        className="flex w-full items-center justify-between px-3 py-2 text-left font-medium text-muted hover:text-text focus:outline-none focus:ring-1 focus:ring-accent rounded transition-colors"
      >
        <span>About this model</span>
        <ChevronRight
          className={cn("h-3.5 w-3.5 transition-transform duration-120", isOpen && "rotate-90")}
        />
      </button>

      {isOpen && (
        <div className="border-t border-border px-3 py-2.5 flex flex-col gap-2.5 text-text">
          <div className="grid grid-cols-2 gap-2 text-[11px]">
            <div>
              <span className="text-muted block">Algorithm / Architecture</span>
              <span className="font-medium">{model.name}</span>
            </div>
            <div>
              <span className="text-muted block">Artifact Version</span>
              <span className="font-medium">{model.version}</span>
            </div>
            {model.training_date && (
              <div className="col-span-2">
                <span className="text-muted block">Training / Export Date</span>
                <span className="font-medium">{formatDateTime(model.training_date)}</span>
              </div>
            )}
          </div>

          {model.headline_metrics && Object.keys(model.headline_metrics).length > 0 && (
            <div>
              <span className="text-muted text-[11px] block mb-1">Headline Metrics</span>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5 bg-background p-2 rounded border border-border text-[11px]">
                {Object.entries(model.headline_metrics).map(([k, v]) => (
                  <div key={k}>
                    <span className="text-muted block truncate">{k}</span>
                    <span className="tabular-nums font-medium">
                      {typeof v === "number" ? v.toFixed(4) : String(v)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div>
            <span className="text-muted text-[11px] block mb-0.5">Agronomic Boundaries & Limitations</span>
            <p className="text-xs text-muted leading-relaxed bg-background p-2 rounded border border-border">
              {model.limitations}
            </p>
          </div>
        </div>
      )}
    </div>
  );
};
