import React, { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { ChevronDown, ChevronRight, Trash2, Search } from "lucide-react";
import { api, errorMessage } from "../api/client";
import { HistoryItem, ModelKey } from "../api/types";
import { PageHeader } from "../components/PageHeader";
import { Chip } from "../components/Chip";
import { Banner } from "../components/Banner";
import { formatDateTime, formatRelativeTime } from "../lib/utils";
import { useToast } from "../components/Toast";

const TOOL_CONFIG: Record<string, { label: string; dotColor: string; borderRule: string }> = {
  crop_recommendation: {
    label: "Crop recommendation",
    dotColor: "var(--tool-crop)",
    borderRule: "border-l-2 border-l-[var(--tool-crop)]",
  },
  disease_detection: {
    label: "Disease detection",
    dotColor: "var(--tool-disease)",
    borderRule: "border-l-2 border-l-[var(--tool-disease)]",
  },
  yield_prediction: {
    label: "Yield forecast",
    dotColor: "var(--tool-yield)",
    borderRule: "border-l-2 border-l-[var(--tool-yield)]",
  },
  fertilizer_recommendation: {
    label: "Fertilizer",
    dotColor: "var(--tool-fertilizer)",
    borderRule: "border-l-2 border-l-[var(--tool-fertilizer)]",
  },
};

/** One-line result summary for a history row. */
function summarize(item: HistoryItem): string {
  const out = item.output || {};
  switch (item.model) {
    case "crop_recommendation":
      return String(out.top_crop_display_name ?? out.top_crop ?? "—");
    case "yield_prediction":
      return out.yield_t_ha !== undefined ? `${out.yield_t_ha} t/ha` : "—";
    case "fertilizer_recommendation":
      return String(out.top_fertilizer ?? "—");
    case "disease_detection":
      return out.uncertain ? `Uncertain (${String(out.predicted_disease ?? "")})` : String(out.predicted_disease ?? "—");
    default:
      return "—";
  }
}

export const HistoryPage: React.FC = () => {
  const queryClient = useQueryClient();
  const { showUndo } = useToast();
  const [selectedTools, setSelectedTools] = useState<ModelKey[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [page, setPage] = useState(0);
  const [expandedId, setExpandedId] = useState<number | null>(null);
  const [pendingDeleteIds, setPendingDeleteIds] = useState<number[]>([]);

  const limit = 20;
  const offset = page * limit;

  // If exactly one tool is selected, pass it to the backend endpoint
  const backendModelFilter = selectedTools.length === 1 ? selectedTools[0] : undefined;

  const { data, isLoading, isError, error } = useQuery({
    queryKey: ["history", backendModelFilter, offset, limit],
    queryFn: () => api.getHistory({ model: backendModelFilter, limit, offset }),
  });

  const deleteMutation = useMutation({
    mutationFn: (id: number) => api.deleteHistory(id),
    onSettled: (_data, err, id) => {
      if (err) setPendingDeleteIds((prev) => prev.filter((x) => x !== id)); // show the row again
      queryClient.invalidateQueries({ queryKey: ["history"] });
    },
  });

  const toggleToolFilter = (key: ModelKey) => {
    setSelectedTools((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]
    );
    setPage(0);
  };

  const handleDeleteWithUndo = (item: HistoryItem) => {
    // Immediately hide from UI
    setPendingDeleteIds((prev) => [...prev, item.id]);

    showUndo(
      `Deleted ${TOOL_CONFIG[item.model]?.label || item.model} record`,
      () => {
        // Commits after 5 seconds
        deleteMutation.mutate(item.id);
      },
      () => {
        // User clicked Undo
        setPendingDeleteIds((prev) => prev.filter((id) => id !== item.id));
      }
    );
  };

  const rawItems = (data?.items || []).filter((item) => !pendingDeleteIds.includes(item.id));

  // Client-side multi-select & search filter
  const items = rawItems.filter((item) => {
    if (selectedTools.length > 1 && !selectedTools.includes(item.model as ModelKey)) return false;
    if (!searchQuery.trim()) return true;
    const q = searchQuery.toLowerCase();
    const str = `${item.model} ${JSON.stringify(item.input)} ${JSON.stringify(item.output)}`.toLowerCase();
    return str.includes(q);
  });

  const total = data?.total || 0;
  const totalPages = Math.ceil(total / limit);

  return (
    <div>
      <PageHeader
        title="Prediction history"
        description="Audit log of inferences across all four agricultural models, stored locally in SQLite."
      />

      {/* Filter Chips & Search Toolbar */}
      <div className="space-y-3 mb-5">
        <div className="flex flex-wrap items-center gap-2">
          <Chip
            label="All tools"
            active={selectedTools.length === 0}
            onClick={() => setSelectedTools([])}
          />
          {Object.entries(TOOL_CONFIG).map(([key, cfg]) => (
            <Chip
              key={key}
              label={cfg.label}
              dotColor={cfg.dotColor}
              active={selectedTools.includes(key as ModelKey)}
              onClick={() => toggleToolFilter(key as ModelKey)}
            />
          ))}
        </div>

        <div className="flex items-center justify-between gap-3">
          <div className="relative flex-1 max-w-sm">
            <Search className="h-3.5 w-3.5 text-muted absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="search"
              aria-label="Search history on this page"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search parameters or results..."
              className="w-full h-8 pl-8 pr-3 rounded-md border border-border bg-surface text-xs text-text placeholder:text-muted focus:outline-none focus:border-accent"
            />
          </div>

          <div className="text-xs text-muted tabular-nums shrink-0">
            {total === 0 ? "0 entries" : `Showing ${offset + 1}–${Math.min(offset + limit, total)} of ${total}`}
          </div>
        </div>
      </div>

      {isError && (
        <Banner
          type="error"
          title="Failed to Load History"
          message={errorMessage(error)}
          className="mb-6"
        />
      )}

      {deleteMutation.isError && (
        <Banner type="error" title="Delete failed" message={errorMessage(deleteMutation.error)} className="mb-6" />
      )}

      {/* History Table Container */}
      <div className="rounded-card border border-border bg-surface overflow-hidden shadow-sm">
        {isLoading ? (
          <div className="p-8 text-center text-xs text-muted">Loading inference audit log...</div>
        ) : items.length === 0 ? (
          <div className="p-8 text-center text-xs text-muted">No prediction records found.</div>
        ) : (
          <div className="divide-y divide-border">
            {items.map((item: HistoryItem) => {
              const isExpanded = expandedId === item.id;
              const cfg = TOOL_CONFIG[item.model];

              return (
                <div key={item.id} className="transition-colors hover:bg-surface-2">
                  <div
                    className={`p-3.5 sm:px-4 flex items-center justify-between gap-3 select-none ${
                      cfg?.borderRule || ""
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => setExpandedId(isExpanded ? null : item.id)}
                      aria-expanded={isExpanded}
                      aria-controls={`history-details-${item.id}`}
                      className="flex flex-1 items-center gap-3 min-w-0 text-left rounded focus:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                    >
                      <span className="text-muted hover:text-text shrink-0">
                        {isExpanded ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
                      </span>
                      <div className="min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span
                            className="h-2 w-2 rounded-full shrink-0"
                            style={{ backgroundColor: cfg?.dotColor }}
                          />
                          <span className="text-xs font-semibold text-text">
                            {cfg?.label || item.model}
                          </span>
                          <span className="text-[10px] text-muted px-1.5 py-0.5 rounded border border-border bg-surface-2">
                            v{item.model_version}
                          </span>
                        </div>
                        <span
                          className="text-[11px] text-muted block mt-0.5"
                          title={formatDateTime(item.created_at)}
                        >
                          {summarize(item)} · {formatRelativeTime(item.created_at)}
                        </span>
                      </div>
                    </button>

                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        onClick={() => handleDeleteWithUndo(item)}
                        aria-label={`Delete ${cfg?.label || item.model} record #${item.id}`}
                        title="Delete with 5s undo"
                        className="p-1.5 rounded-md text-muted hover:text-error hover:bg-surface-2 transition-colors"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>

                  {/* Expanded JSON details with smooth appearance */}
                  {isExpanded && (
                    <div id={`history-details-${item.id}`} className="bg-surface-2/70 border-t border-border p-4 text-xs font-mono space-y-3 animate-slide-up">
                      <div>
                        <span className="text-[11px] font-sans font-semibold text-muted block mb-1">
                          Input Parameters
                        </span>
                        <pre className="p-3 rounded-md bg-surface border border-border overflow-x-auto text-[11px] leading-relaxed text-text">
                          {JSON.stringify(item.input, null, 2)}
                        </pre>
                      </div>

                      <div>
                        <span className="text-[11px] font-sans font-semibold text-muted block mb-1">
                          Output Predictions
                        </span>
                        <pre className="p-3 rounded-md bg-surface border border-border overflow-x-auto text-[11px] leading-relaxed text-text">
                          {JSON.stringify(item.output, null, 2)}
                        </pre>
                      </div>

                      <div className="text-[10px] text-muted font-sans pt-1">
                        Recorded {formatDateTime(item.created_at)} (your local time) • ID #{item.id}
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Pagination controls */}
      {totalPages > 1 && (
        <div className="flex items-center justify-between mt-4 text-xs">
          <button
            type="button"
            onClick={() => setPage((p) => Math.max(0, p - 1))}
            disabled={page === 0}
            className="h-7 px-3 rounded-md border border-border bg-surface text-text font-medium hover:bg-surface-2 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            Previous
          </button>
          <span className="text-muted tabular-nums">
            Page {page + 1} of {totalPages}
          </span>
          <button
            type="button"
            onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
            disabled={page >= totalPages - 1}
            className="h-7 px-3 rounded-md border border-border bg-surface text-text font-medium hover:bg-surface-2 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            Next
          </button>
        </div>
      )}
    </div>
  );
};
