import React, { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { ChevronDown, ChevronRight, Trash2, Search } from "lucide-react";
import { api, errorMessage } from "../api/client";
import { HistoryItem, ModelKey } from "../api/types";
import { PageHeader } from "../components/PageHeader";
import { Chip } from "../components/Chip";
import { Banner } from "../components/Banner";
import { formatVersion } from "../lib/format";
import { DetailRow, inputRows, inputSummary, resultRows, resultSummary, savedWarnings } from "../lib/history";
import { TOOLS, toolFor } from "../lib/tools";
import { formatDateTime, formatRelativeTime } from "../lib/utils";
import { RangeWarnings } from "../components/RangeWarnings";
import { useToast } from "../components/Toast";

const Details: React.FC<{ title: string; rows: DetailRow[] }> = ({ title, rows }) => (
  <div className="min-w-0">
    <h3 className="text-[11px] font-semibold text-muted mb-1.5">{title}</h3>
    <dl className="rounded-md bg-surface border border-border p-3 space-y-1.5 text-xs">
      {rows.map((row) => (
        <div key={row.label} className="flex items-baseline justify-between gap-3">
          <dt className="text-muted">{row.label}</dt>
          <dd className="font-medium text-text tabular-nums text-right break-words min-w-0">{row.value}</dd>
        </div>
      ))}
    </dl>
  </div>
);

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

  const { data: options } = useQuery({ queryKey: ["metaOptions"], queryFn: api.getMetaOptions });
  const cropNames = options?.crop_names ?? {};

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
      `Deleted: ${resultSummary(item)}`,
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
    const shown = [toolFor(item.model)?.label, resultSummary(item), inputSummary(item, cropNames)].join(" ");
    return shown.toLowerCase().includes(searchQuery.trim().toLowerCase());
  });

  const total = data?.total || 0;
  const totalPages = Math.ceil(total / limit);

  return (
    <div>
      <PageHeader
        title="Prediction history"
        description="Every saved prediction, newest first. The history is stored on this computer."
      />

      {/* Filter Chips & Search Toolbar */}
      <div className="space-y-3 mb-5">
        <div className="flex flex-wrap items-center gap-2">
          <Chip
            label="All tools"
            active={selectedTools.length === 0}
            onClick={() => setSelectedTools([])}
          />
          {TOOLS.map((tool) => (
            <Chip
              key={tool.key}
              label={tool.label}
              dotColor={tool.color}
              active={selectedTools.includes(tool.key)}
              onClick={() => toggleToolFilter(tool.key)}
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
              placeholder="Search this page…"
              className="w-full h-8 pl-8 pr-3 rounded-md border border-border bg-surface text-xs text-text placeholder:text-muted focus:outline-none focus:border-accent"
            />
          </div>

          <div className="text-xs text-muted tabular-nums shrink-0">
            {total === 0 ? "" : `${offset + 1} to ${Math.min(offset + limit, total)} of ${total}`}
          </div>
        </div>
      </div>

      {isError && (
        <Banner
          type="error"
          title="History could not be loaded"
          message={errorMessage(error)}
          className="mb-6"
        />
      )}

      {deleteMutation.isError && (
        <Banner type="error" title="Delete failed" message={errorMessage(deleteMutation.error)} className="mb-6" />
      )}

      {/* History Table Container */}
      {!isError && (
        <div className="rounded-card border border-border bg-surface overflow-hidden shadow-sm">
          {isLoading ? (
            <div className="p-8 text-center text-xs text-muted">Loading predictions…</div>
          ) : items.length === 0 ? (
            <div className="p-8 text-center text-xs text-muted">{total === 0 ? "No predictions yet. Use one of the tools and the result will appear here." : "No prediction matches your search."}</div>
          ) : (
            <div className="divide-y divide-border">
              {items.map((item: HistoryItem) => {
                const isExpanded = expandedId === item.id;
                const tool = toolFor(item.model);

                return (
                  <div key={item.id} className="transition-colors hover:bg-surface-2">
                    <div
                      className="p-3.5 sm:px-4 flex items-center justify-between gap-3 select-none border-l-2"
                      style={{ borderLeftColor: tool?.color }}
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
                          <span className="text-xs font-semibold text-text block truncate">{resultSummary(item)}</span>
                          <span className="text-[11px] text-muted block mt-0.5" title={formatDateTime(item.created_at)}>
                            {[tool?.label, inputSummary(item, cropNames), formatRelativeTime(item.created_at)].filter(Boolean).join(" · ")}
                          </span>
                        </div>
                      </button>

                      <div className="flex items-center gap-3">
                        <button
                          type="button"
                          onClick={() => handleDeleteWithUndo(item)}
                          aria-label={`Delete ${resultSummary(item)}`}
                          title="Delete"
                          className="p-1.5 rounded-md text-muted hover:text-error hover:bg-surface-2 transition-colors"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>

                    {isExpanded && (
                      <div id={`history-details-${item.id}`} className="bg-surface-2/70 border-t border-border p-4 space-y-3 animate-slide-up">
                        <RangeWarnings warnings={savedWarnings(item)} />
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 items-start">
                          <Details title="Inputs" rows={inputRows(item, cropNames)} />
                          <Details title="Result" rows={resultRows(item)} />
                        </div>
                        <div className="text-[11px] text-muted">
                          {formatDateTime(item.created_at)}, model {formatVersion(item.model_version)}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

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
