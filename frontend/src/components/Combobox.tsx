import React, { useState, useRef, useEffect } from "react";
import { ChevronDown, Check, X } from "lucide-react";
import { cn } from "../lib/utils";

interface ComboboxOption {
  value: string;
  label: string;
}

interface ComboboxProps {
  options: ComboboxOption[];
  value: string;
  onChange: (val: string) => void;
  placeholder?: string;
  emptyText?: string;
  className?: string;
}

export const Combobox: React.FC<ComboboxProps> = ({
  options,
  value,
  onChange,
  placeholder = "Select or search...",
  emptyText = "No matches found.",
  className,
}) => {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [highlightIndex, setHighlightIndex] = useState(0);
  const containerRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const selectedOption = options.find((o) => o.value === value);

  const filtered = options.filter((o) =>
    o.label.toLowerCase().includes(query.toLowerCase())
  );

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (!open) {
      if (e.key === "Enter" || e.key === "ArrowDown") {
        e.preventDefault();
        setOpen(true);
      }
      return;
    }

    if (e.key === "ArrowDown") {
      e.preventDefault();
      setHighlightIndex((prev) => (filtered.length ? (prev + 1) % filtered.length : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setHighlightIndex((prev) => (filtered.length ? (prev - 1 + filtered.length) % filtered.length : 0));
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (filtered[highlightIndex]) {
        onChange(filtered[highlightIndex].value);
        setOpen(false);
        setQuery("");
      }
    } else if (e.key === "Escape") {
      e.preventDefault();
      setOpen(false);
    }
  };

  return (
    <div ref={containerRef} className={cn("relative w-full text-xs", className)} onKeyDown={handleKeyDown}>
      <div
        onClick={() => {
          setOpen((prev) => !prev);
          setTimeout(() => inputRef.current?.focus(), 20);
        }}
        className="flex items-center justify-between h-8 w-full rounded-md border border-border bg-surface px-2.5 cursor-pointer hover:border-border-strong transition-colors"
      >
        <span className={selectedOption ? "text-text font-medium truncate" : "text-muted truncate"}>
          {selectedOption ? selectedOption.label : placeholder}
        </span>
        <div className="flex items-center gap-1 text-muted">
          {value && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onChange("");
              }}
              className="hover:text-text p-0.5"
            >
              <X className="h-3 w-3" />
            </button>
          )}
          <ChevronDown className="h-3.5 w-3.5" />
        </div>
      </div>

      {open && (
        <div className="absolute top-full left-0 mt-1 w-full rounded-md border border-border-strong bg-surface shadow-overlay z-40 p-1 animate-slide-up">
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setHighlightIndex(0);
            }}
            placeholder="Type to filter..."
            className="w-full px-2 py-1.5 mb-1 bg-surface-2 rounded border border-border text-xs text-text placeholder:text-muted focus:outline-none focus:border-accent"
          />

          <div className="max-h-48 overflow-y-auto divide-y divide-border/30">
            {filtered.length === 0 ? (
              <div className="p-3 text-center text-muted text-[11px]">{emptyText}</div>
            ) : (
              filtered.map((item, idx) => {
                const isSelected = item.value === value;
                const isHighlighted = idx === highlightIndex;
                return (
                  <div
                    key={item.value}
                    onClick={() => {
                      onChange(item.value);
                      setOpen(false);
                      setQuery("");
                    }}
                    onMouseEnter={() => setHighlightIndex(idx)}
                    className={cn(
                      "flex items-center justify-between px-2.5 py-1.5 rounded cursor-pointer transition-colors text-[11px]",
                      isHighlighted ? "bg-surface-2 text-text" : "text-muted hover:text-text"
                    )}
                  >
                    <span className={isSelected ? "font-semibold text-accent" : ""}>
                      {item.label}
                    </span>
                    {isSelected && <Check className="h-3 w-3 text-accent shrink-0" />}
                  </div>
                );
              })
            )}
          </div>
        </div>
      )}
    </div>
  );
};
