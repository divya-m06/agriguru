import React, { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight } from "lucide-react";
import { api } from "../api/client";
import { MetaOptionsResponse, ModelKey } from "../api/types";
import { inputSummary, resultSummary } from "../lib/history";
import { APP_NAME, TOOLS, toolFor } from "../lib/tools";
import { formatRelativeTime, formatDateTime } from "../lib/utils";

const CARDS: Record<ModelKey, { description: string; stat: (o: MetaOptionsResponse) => string }> = {
  crop_recommendation: {
    description: "Ranks the crops that fit your soil nutrients, pH and climate best.",
    stat: (o) => `${o.crop_recommendation.classes.length} crops`,
  },
  disease_detection: {
    description: "Suggests the most likely disease from a photo of a leaf and shows where the model looked.",
    stat: (o) => `${o.disease_detection.num_classes} leaf conditions`,
  },
  yield_prediction: {
    description: "Forecasts the national average yield of a crop, with a likely range.",
    stat: (o) => `${o.yield_prediction.crops.length} crops, ${o.yield_prediction.areas.length} countries`,
  },
  fertilizer_recommendation: {
    description: "Ranks fertilizers from nutrient values, soil type, crop and weather.",
    stat: (o) =>
      `${o.fertilizer_recommendation.classes.length} fertilizers, ${o.fertilizer_recommendation.soil_types.length} soil types`,
  },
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

  const statuses = health ? Object.values(health.models) : [];
  const loadedCount = statuses.filter((m) => m.loaded).length;
  const allLoaded = statuses.length > 0 && loadedCount === statuses.length;

  return (
    <div>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-6">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-text">Overview</h1>
          <p className="mt-1 text-sm text-muted">
            {APP_NAME}: prediction tools for crops, leaf diseases, yields and fertilizers.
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
                allLoaded ? "bg-accent" : "bg-warning"
              }`}
            />
            <span className="font-medium text-[11px] tabular-nums">
              {health ? `${loadedCount} of ${statuses.length} models ready` : isHealthError ? "Not connected" : "Checking…"}
            </span>
          </button>

          {/* Status Tooltip */}
          {showStatusTooltip && health && (
            <div id="model-status-tooltip" role="status" className="absolute right-0 top-full mt-2 w-72 rounded-md border border-border bg-surface shadow-overlay p-3 text-xs z-30 animate-slide-up">
              <div className="text-[11px] font-semibold text-text mb-2 border-b border-border pb-1">
                Model status
              </div>
              <div className="space-y-1.5">
                {Object.entries(health.models).map(([key, val]) => (
                  <div key={key} className="flex items-center justify-between text-[11px]">
                    <span className="text-muted truncate">
                      {toolFor(key)?.label ?? key}
                    </span>
                    <span className={val.loaded ? "text-accent font-medium" : "text-error"}>
                      {val.loaded ? (val.run_mode === "quick" ? "Ready (quick run)" : "Ready") : "Unavailable"}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="h-px w-full bg-border mb-6" />

      {/* Tool cards */}
      <section className="mb-8">
        <h2 className="text-xs font-semibold text-muted uppercase tracking-wider mb-3">
          Tools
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
                      style={{ backgroundColor: tool.color }}
                    />
                    <span className="text-sm font-semibold text-text group-hover:text-accent transition-colors">
                      {tool.label}
                    </span>
                  </div>
                  <ArrowRight className="h-3.5 w-3.5 text-muted group-hover:text-accent transition-transform duration-150 group-hover:translate-x-1" />
                </div>
                <p className="text-xs text-muted leading-relaxed line-clamp-2">
                  {CARDS[tool.key].description}
                </p>
              </div>

              <div className="mt-3 pt-2.5 border-t border-border/60 text-[11px] text-muted font-medium">
                {options ? CARDS[tool.key].stat(options) : "\u00a0"}
              </div>
            </Link>
          ))}
        </div>
      </section>

      {/* Recent Predictions */}
      <section>
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-xs font-semibold text-muted uppercase tracking-wider">
            Recent predictions
          </h2>
          <Link
            to="/history"
            className="text-xs text-accent hover:text-accent-strong font-medium transition-colors"
          >
            View all
          </Link>
        </div>

        {historyError ? (
          <div className="rounded-card border border-border p-6 text-center text-xs text-muted bg-surface">
            Recent predictions cannot be loaded right now.
          </div>
        ) : historyLoading ? (
          <div className="rounded-card border border-border p-6 text-center text-xs text-muted bg-surface">
            Loading recent predictions…
          </div>
        ) : historyData && historyData.items.length > 0 ? (
          <div className="rounded-card border border-border overflow-hidden bg-surface">
            <div className="divide-y divide-border">
              {historyData.items.map((item) => {
                return (
                  <div
                    key={item.id}
                    className="p-3 sm:px-4 flex items-center justify-between gap-3 hover:bg-surface-2 transition-colors text-xs"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span
                        className="h-2 w-2 rounded-full shrink-0"
                        style={{ backgroundColor: toolFor(item.model)?.color }}
                      />
                      <div className="min-w-0">
                        <div className="font-semibold text-text truncate">
                          {resultSummary(item)}
                        </div>
                        <div className="text-[11px] text-muted truncate">
                          {inputSummary(item, options?.crop_names ?? {})}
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
              No predictions yet
            </div>
            <p className="text-xs text-muted max-w-sm mx-auto">
              Choose a tool above. Your results will appear here.
            </p>
          </div>
        )}
      </section>
    </div>
  );
};
