import React from "react";
import { ModelKey } from "../api/types";
import { useModelStatus } from "../lib/useModelStatus";
import { Banner } from "./Banner";

/** Explains why a model cannot be used (or that it is a quick training run). */
export const ModelStatusBanner: React.FC<{ modelKey: ModelKey; className?: string }> = ({ modelKey, className }) => {
  const { loaded, error, runMode } = useModelStatus(modelKey);
  if (loaded === false) {
    return (
      <Banner
        type="error"
        title="This model is unavailable"
        message={`The backend could not load it, so predictions are disabled. Reason: ${error || "unknown"}`}
        className={className}
      />
    );
  }
  if (loaded && runMode === "quick") {
    return (
      <Banner
        type="info"
        title="Quick training run"
        message="This model comes from a shortened (quick) training run, so it is less accurate than a full run."
        className={className}
      />
    );
  }
  return null;
};

export const SubmitButton: React.FC<{ pending: boolean; disabled?: boolean; label: string; pendingLabel: string }> = ({
  pending,
  disabled,
  label,
  pendingLabel,
}) => (
  <button
    type="submit"
    disabled={pending || disabled}
    aria-busy={pending}
    className="h-10 sm:h-9 px-5 rounded-md bg-accent text-on-accent font-semibold text-xs hover:bg-accent-strong transition-colors flex items-center justify-center gap-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background disabled:opacity-50 disabled:cursor-not-allowed w-full sm:w-auto shadow-sm"
  >
    {pending ? (
      <>
        <span className="h-3 w-3 border-2 border-on-accent/30 border-t-on-accent rounded-full animate-spin" aria-hidden="true" />
        <span>{pendingLabel}</span>
      </>
    ) : (
      label
    )}
  </button>
);

export const FormToolbar: React.FC<{ title: string; onExample: () => void; onReset: () => void }> = ({
  title,
  onExample,
  onReset,
}) => (
  <div className="flex items-center justify-between gap-2 pb-1 border-b border-border/60">
    <span className="text-xs font-semibold text-muted uppercase tracking-wider">{title}</span>
    <div className="flex items-center gap-2">
      <button type="button" onClick={onExample} className="text-xs text-accent hover:text-accent-strong font-medium transition-colors px-1 py-1">
        Fill example
      </button>
      <span className="text-border" aria-hidden="true">•</span>
      <button type="button" onClick={onReset} className="text-xs text-muted hover:text-text transition-colors px-1 py-1">
        Reset
      </button>
    </div>
  </div>
);
