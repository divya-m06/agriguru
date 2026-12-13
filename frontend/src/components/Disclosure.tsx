import React, { useState } from "react";
import { ChevronRight } from "lucide-react";
import { algorithmName, capitalise, formatVersion, readableMetrics } from "../lib/format";
import { cn, formatDateTime } from "../lib/utils";
import { ModelDetailItem } from "../api/types";

interface DisclosureProps {
  model?: ModelDetailItem;
  className?: string;
}

export const Disclosure: React.FC<DisclosureProps> = ({ model, className }) => {
  const [isOpen, setIsOpen] = useState(false);

  if (!model) return null;
  const metrics = readableMetrics(model.headline_metrics);

  return (
    <div className={cn("rounded border border-border bg-surface text-xs", className)}>
      <button
        type="button"
        onClick={() => setIsOpen(!isOpen)}
        aria-expanded={isOpen}
        className="flex w-full items-center justify-between px-3 py-2 text-left font-medium text-muted hover:text-text focus:outline-none focus:ring-1 focus:ring-accent rounded transition-colors"
      >
        <span>About this model</span>
        <ChevronRight
          className={cn("h-3.5 w-3.5 transition-transform duration-120", isOpen && "rotate-90")}
        />
      </button>

      {isOpen && (
        <div className="border-t border-border px-3 py-2.5 flex flex-col gap-2.5 text-text">
          <dl className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-[11px]">
            <div>
              <dt className="text-muted">Algorithm</dt>
              <dd className="font-medium">{algorithmName(model.name)}</dd>
            </div>
            <div>
              <dt className="text-muted">Model</dt>
              <dd className="font-medium">{capitalise(formatVersion(model.version))}</dd>
            </div>
            {model.training_date && (
              <div>
                <dt className="text-muted">Trained</dt>
                <dd className="font-medium">{formatDateTime(model.training_date)}</dd>
              </div>
            )}
          </dl>

          {metrics.length > 0 && (
            <div>
              <span className="text-muted text-[11px] block mb-1">Test results</span>
              <dl className="grid grid-cols-2 sm:grid-cols-3 gap-2 bg-background p-2 rounded border border-border text-[11px]">
                {metrics.map((m) => (
                  <div key={m.label}>
                    <dt className="text-muted">{m.label}</dt>
                    <dd className="tabular-nums font-medium">{m.value}</dd>
                  </div>
                ))}
              </dl>
            </div>
          )}

          <div>
            <span className="text-muted text-[11px] block mb-0.5">Limitations</span>
            <p className="text-xs text-muted leading-relaxed">{model.limitations}</p>
          </div>
        </div>
      )}
    </div>
  );
};
