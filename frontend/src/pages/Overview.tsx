import React, { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, Sprout, ScanEye, TrendingUp, FlaskConical } from "lucide-react";
import { api } from "../api/client";
import { MetaOptionsResponse } from "../api/types";
import { formatRelativeTime, formatDateTime } from "../lib/utils";

const TOOLS = [
  {
    path: "/crop",
    name: "Crop recommendation",
    description: "Evaluates soil nitrogen, phosphorus, potassium, and climate data to suggest the best crops.",
    icon: Sprout,
    dotColor: "var(--tool-crop)",
    stat: (o?: MetaOptionsResponse) => (o ? `${o.crop_recommendation.classes.length} crops` : ""),
  },
  {
    path: "/disease",
    name: "Disease detection",
    description: "Diagnoses plant diseases from leaf photographs with Grad-CAM visual attention overlays.",
    icon: ScanEye,
    dotColor: "var(--tool-disease)",
    stat: (o?: MetaOptionsResponse) =>
      o?.disease_detection.num_classes ? `${o.disease_detection.num_classes} leaf classes • uncertainty flag` : "Uncertainty flag • Grad-CAM",
  },
  {
    path: "/yield",
    name: "Yield forecast",
    description: "Forecasts national average crop yield in t/ha (and hg/ha) with a 10th–90th percentile range.",
    icon: TrendingUp,
    dotColor: "var(--tool-yield)",
    stat: (o?: MetaOptionsResponse) =>
      o ? `${o.yield_prediction.crops.length} crops • ${o.yield_prediction.areas.length} countries • t/ha and hg/ha` : "",
  },
  {
    path: "/fertilizer",
    name: "Fertilizer recommendation",
    description: "Identifies soil nutrient deficiencies and suggests chemical fertilizers tailored to soil and crop types.",
    icon: FlaskConical,
    dotColor: "var(--tool-fertilizer)",
    stat: (o?: MetaOptionsResponse) =>
      o ? `${o.fertilizer_recommendation.classes.length} fertilizers • ${o.fertilizer_recommendation.soil_types.length} soil types` : "",
  },
];

const TOOL_DOTS: Record<string, string> = {
  crop_recommendation: "var(--tool-crop)",
  disease_detection: "var(--tool-disease)",
  yield_prediction: "var(--tool-yield)",
  fertilizer_recommendation: "var(--tool-fertilizer)",
};

export const OverviewPage: React.FC = () => {
  const [showStatusTooltip, setShowStatusTooltip] = useState(false);

  const { data: health, isError: isHealthError } = useQuery({
    queryKey: ["health"],
    queryFn: api.getHealth,
    refetchInterval: 30_000,
  });

  const { data: historyData, isLoading: historyLoading, isError: historyError } = useQuery({
    queryKey: ["history", "recent", 5],
    queryFn: () => api.getHistory({ limit: 5 }),
  });

  const { data: options } = useQuery({ queryKey: ["metaOptions"], queryFn: api.getMetaOptions });

  const loadedCount = health
    ? Object.values(health.models).filter((m) => m.loaded).length
    : 0;
  const totalCount = health ? Object.keys(health.models).length : 4;

  const formatSummary = (item: { model: string; input: Record<string, unknown> }) => {
    const inp = item.input || {};
    if (item.model === "yield_prediction") {
      const parts = [inp.crop, inp.year, inp.rainfall_mm ? `${inp.rainfall_mm} mm` : null, inp.area].filter(Boolean);
      return parts.length ? parts.join(", ") : "Yield simulation";
    }
    if (item.model === "crop_recommendation") {
      const n = inp.N !== undefined ? `N:${inp.N}` : null;
      const p = inp.P !== undefined ? `P:${inp.P}` : null;
      const k = inp.K !== undefined ? `K:${inp.K}` : null;
      const rain = inp.rainfall !== undefined ? `${inp.rainfall} mm` : null;
      return [n, p, k, rain].filter(Boolean).join(", ") || "Soil nutrient assay";
    }
    if (item.model === "fertilizer_recommendation") {
      return [inp.soil_type ? `${inp.soil_type} soil` : null, inp.crop_type].filter(Boolean).join(", ") || "Soil macronutrient test";
    }
    if (item.model === "disease_detection") {
      return (inp.filename as string) || "Leaf photograph upload";
    }
    return Object.values(inp).slice(0, 3).join(", ");
  };

  return (
    <div>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-6">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-text">Overview</h1>
          <p className="mt-1 text-xs text-muted">
            Agronomic machine learning platform for crop selection, pathology identification, and harvest projections.
          </p>
        </div>

        {/* Model status pill with tooltip */}
        <div className="relative inline-block self-start sm:self-auto">
          <button
            type="button"
            onMouseEnter={() => setShowStatusTooltip(true)}
            onMouseLeave={() => setShowStatusTooltip(false)}
            onFocus={() => setShowStatusTooltip(true)}
            onBlur={() => setShowStatusTooltip(false)}
            aria-expanded={showStatusTooltip}
            aria-controls="model-status-tooltip"
            className="flex items-center gap-2 px-2.5 py-1 rounded-full border border-border bg-surface text-xs text-text hover:border-border-strong transition-colors"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                loadedCount === totalCount && loadedCount > 0 ? "bg-accent" : "bg-warning"
              }`}
            />
            <span className="font-medium text-[11px] tabular-nums">
              {health ? `${loadedCount}/${totalCount} models ready` : isHealthError ? "Backend offline" : "Checking…"}
            </span>
          </button>

          {/* Status Tooltip */}
          {showStatusTooltip && health && (
            <div id="model-status-tooltip" role="status" className="absolute right-0 top-full mt-2 w-72 rounded-md border border-border bg-surface shadow-overlay p-3 text-xs z-30 animate-slide-up">
              <div className="text-[11px] font-semibold text-text mb-2 border-b border-border pb-1">
                Model Service Status
              </div>
              <div className="space-y-1.5">
                {Object.entries(health.models).map(([key, val]) => (
                  <div key={key} className="flex items-center justify-between text-[11px]">
                    <span className="text-muted capitalize truncate max-w-[140px]">
                      {key.replace(/_/g, " ")}
                    </span>
                    <span className={val.loaded ? "text-accent font-medium" : "text-error"}>
                      {val.loaded ? (val.run_mode === "quick" ? "Loaded (quick run)" : "Loaded") : "Unavailable"}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="h-px w-full bg-border mb-6" />


      {/* Interactive Tool Cards */}
      <section className="mb-8">
        <h2 className="text-xs font-semibold text-muted uppercase tracking-wider mb-3">
          Diagnostic & Planning Tools
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
          {TOOLS.map((tool) => (
            <Link
              key={tool.path}
              to={tool.path}
              className="group flex flex-col justify-between p-4 rounded-card border border-border bg-surface hover:bg-surface-2 hover:border-border-strong transition-all duration-150"
            >
              <div>
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center gap-2">
                    <span
                      className="h-2 w-2 rounded-full shrink-0"
                      style={{ backgroundColor: tool.dotColor }}
                    />
                    <span className="text-sm font-semibold text-text group-hover:text-accent transition-colors">
                      {tool.name}
                    </span>
                  </div>
                  <ArrowRight className="h-3.5 w-3.5 text-muted group-hover:text-accent transition-transform duration-150 group-hover:translate-x-1" />
                </div>
                <p className="text-xs text-muted leading-relaxed line-clamp-2">
                  {tool.description}
                </p>
              </div>

              <div className="mt-3 pt-2.5 border-t border-border/60 text-[11px] text-muted font-medium">
                {tool.stat(options) || "\u00a0"}
              </div>
            </Link>
          ))}
        </div>
      </section>

      {/* Recent Predictions */}
      <section>
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-xs font-semibold text-muted uppercase tracking-wider">
            Recent Predictions
          </h2>
          <Link
            to="/history"
            className="text-xs text-accent hover:text-accent-strong font-medium transition-colors"
          >
            View all logs →
          </Link>
        </div>

        {historyError ? (
          <div className="rounded-card border border-border p-6 text-center text-xs text-muted bg-surface">
            Recent predictions are unavailable while the backend is offline.
          </div>
        ) : historyLoading ? (
          <div className="rounded-card border border-border p-6 text-center text-xs text-muted bg-surface">
            Loading recent inferences...
          </div>
        ) : historyData && historyData.items.length > 0 ? (
          <div className="rounded-card border border-border overflow-hidden bg-surface">
            <div className="divide-y divide-border">
              {historyData.items.map((item) => {
                let topResult = "—";
                if (item.model === "crop_recommendation") {
                  topResult = String(item.output.top_crop_display_name || item.output.top_crop || "—");
                } else if (item.model === "yield_prediction") {
                  topResult = `${item.output.yield_t_ha} t/ha`;
                } else if (item.model === "fertilizer_recommendation") {
                  topResult = String(item.output.top_fertilizer || "—");
                } else if (item.model === "disease_detection") {
                  topResult = item.output.uncertain
                    ? `Uncertain — possibly ${item.output.predicted_disease}`
                    : `${item.output.predicted_crop} — ${item.output.predicted_disease}`;
                }

                return (
                  <div
                    key={item.id}
                    className="p-3 sm:px-4 flex items-center justify-between gap-3 hover:bg-surface-2 transition-colors text-xs"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span
                        className="h-2 w-2 rounded-full shrink-0"
                        style={{ backgroundColor: TOOL_DOTS[item.model] || "var(--color-accent)" }}
                      />
                      <div className="min-w-0">
                        <div className="font-semibold text-text truncate">
                          {topResult}
                        </div>
                        <div className="text-[11px] text-muted truncate">
                          {formatSummary(item)}
                        </div>
                      </div>
                    </div>

                    <div className="text-right shrink-0">
                      <span
                        className="text-[11px] text-muted tabular-nums cursor-help"
                        title={formatDateTime(item.created_at)}
                      >
                        {formatRelativeTime(item.created_at)}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        ) : (
          <div className="rounded-card border border-border p-8 text-center bg-surface">
            <div className="text-xs font-semibold text-text mb-1">
              No recent predictions found
            </div>
            <p className="text-xs text-muted max-w-sm mx-auto">
              Select one of the planning tools above to run an inference. Results will automatically appear here.
            </p>
          </div>
        )}
      </section>
    </div>
  );
};
