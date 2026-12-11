import React, { useState, useEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Search, Sprout, ScanEye, TrendingUp, FlaskConical, Clock, LayoutGrid } from "lucide-react";
import { api } from "../api/client";
import { formatRelativeTime } from "../lib/utils";

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
}

interface PaletteItem {
  id: string;
  label: string;
  path: string;
  icon: React.ComponentType<{ className?: string }>;
  group: string;
  subtext?: string;
}

const STATIC_PAGES: PaletteItem[] = [
  { id: "p-overview", label: "Overview", path: "/", icon: LayoutGrid, group: "Navigation" },
  { id: "p-crop", label: "Crop recommendation", path: "/crop", icon: Sprout, group: "Navigation" },
  { id: "p-disease", label: "Disease detection", path: "/disease", icon: ScanEye, group: "Navigation" },
  { id: "p-yield", label: "Yield forecast", path: "/yield", icon: TrendingUp, group: "Navigation" },
  { id: "p-fertilizer", label: "Fertilizer", path: "/fertilizer", icon: FlaskConical, group: "Navigation" },
  { id: "p-history", label: "Prediction history", path: "/history", icon: Clock, group: "Navigation" },
];

export const CommandPalette: React.FC<CommandPaletteProps> = ({ open, onClose }) => {
  const [query, setQuery] = useState("");
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const navigate = useNavigate();

  const { data: historyData } = useQuery({
    queryKey: ["history", "palette", 10],
    queryFn: () => api.getHistory({ limit: 10 }),
    enabled: open,
  });

  const recentItems: PaletteItem[] = (historyData?.items || []).map((item) => {
    let summary = item.model.replace(/_/g, " ");
    if (item.model === "crop_recommendation" && item.output?.top_crop) {
      summary = `Crop: ${String(item.output.top_crop)}`;
    } else if (item.model === "disease_detection" && item.output?.predicted_disease) {
      summary = `Disease: ${String(item.output.predicted_crop)} - ${String(item.output.predicted_disease)}`;
    } else if (item.model === "yield_prediction" && item.output?.yield_t_ha) {
      summary = `Yield: ${Number(item.output.yield_t_ha).toFixed(1)} t/ha (${String(item.output.crop || "")})`;
    } else if (item.model === "fertilizer_recommendation" && item.output?.top_fertilizer) {
      summary = `Fertilizer: ${String(item.output.top_fertilizer)}`;
    }

    return {
      id: `h-${item.id}`,
      label: summary,
      path: "/history",
      subtext: formatRelativeTime(item.created_at),
      icon: Clock,
      group: "Recent predictions",
    };
  });

  const allItems = [
    ...STATIC_PAGES.filter((p) => p.label.toLowerCase().includes(query.toLowerCase())),
    ...recentItems.filter((h) => h.label.toLowerCase().includes(query.toLowerCase())),
  ];

  useEffect(() => {
    if (open) {
      setQuery("");
      setSelectedIndex(0);
      setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  useEffect(() => {
    setSelectedIndex(0);
  }, [query]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelectedIndex((prev) => (allItems.length ? (prev + 1) % allItems.length : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelectedIndex((prev) => (allItems.length ? (prev - 1 + allItems.length) % allItems.length : 0));
    } else if (e.key === "Enter") {
      e.preventDefault();
      const target = allItems[selectedIndex];
      if (target) {
        navigate(target.path);
        onClose();
      }
    }
  };

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Command palette"
      className="fixed inset-0 z-50 flex items-start justify-center pt-20 px-4 bg-background/80 backdrop-blur-none"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg rounded-card border border-border-strong bg-surface shadow-overlay overflow-hidden animate-slide-up"
        onClick={(e) => e.stopPropagation()}
        onKeyDown={handleKeyDown}
      >
        <div className="flex items-center gap-2.5 px-3.5 py-3 border-b border-border">
          <Search className="h-4 w-4 text-muted shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label="Search pages or recent predictions"
            placeholder="Search pages or recent predictions..."
            className="w-full bg-transparent text-sm text-text placeholder:text-muted focus:outline-none"
          />
          <span className="text-[10px] text-muted border border-border px-1.5 py-0.5 rounded bg-surface-2 font-mono">
            ESC
          </span>
        </div>

        <div className="max-h-72 overflow-y-auto p-1.5 divide-y divide-border/40">
          {allItems.length === 0 ? (
            <div className="p-6 text-center text-xs text-muted">No matching results found.</div>
          ) : (
            allItems.map((item, index) => {
              const isSelected = index === selectedIndex;
              const Icon = item.icon;
              return (
                <div
                  key={item.id}
                  onClick={() => {
                    navigate(item.path);
                    onClose();
                  }}
                  onMouseEnter={() => setSelectedIndex(index)}
                  className={`flex items-center justify-between px-3 py-2 rounded-md cursor-pointer text-xs transition-colors ${
                    isSelected ? "bg-surface-2 text-text" : "text-muted hover:text-text"
                  }`}
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <Icon className={`h-3.5 w-3.5 shrink-0 ${isSelected ? "text-accent" : "text-muted"}`} />
                    <span className="truncate font-medium">{item.label}</span>
                  </div>
                  {item.subtext && (
                    <span className="text-[11px] text-muted shrink-0 ml-2">{item.subtext}</span>
                  )}
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
};
