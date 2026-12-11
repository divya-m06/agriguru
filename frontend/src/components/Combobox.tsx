import React, { useEffect, useId, useRef, useState } from "react";
import { Check, ChevronDown, X } from "lucide-react";
import { cn } from "../lib/utils";

interface ComboboxOption {
  value: string;
  label: string;
}

interface ComboboxProps {
  options: ComboboxOption[];
  value: string;
  onChange: (val: string) => void;
  labelId?: string;
  placeholder?: string;
  emptyText?: string;
  className?: string;
}

/** Searchable select. Keyboard: Enter/ArrowDown opens, arrows move, Enter picks, Escape closes. */
export const Combobox: React.FC<ComboboxProps> = ({
  options,
  value,
  onChange,
  labelId,
  placeholder = "Select or search...",
  emptyText = "No matches found.",
  className,
}) => {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [highlightIndex, setHighlightIndex] = useState(0);
  const containerRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const listId = useId();

  const selectedOption = options.find((o) => o.value === value);
  const filtered = options.filter((o) => o.label.toLowerCase().includes(query.toLowerCase()));

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  useEffect(() => {
    if (open) inputRef.current?.focus();
  }, [open]);

  const choose = (val: string) => {
    onChange(val);
    setOpen(false);
    setQuery("");
    triggerRef.current?.focus();
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (!open) {
      if (e.key === "ArrowDown") {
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
      if (filtered[highlightIndex]) choose(filtered[highlightIndex].value);
    } else if (e.key === "Escape") {
      e.preventDefault();
      setOpen(false);
      triggerRef.current?.focus();
    }
  };

  return (
    <div ref={containerRef} className={cn("relative w-full text-xs", className)} onKeyDown={handleKeyDown}>
      <button
        ref={triggerRef}
        type="button"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        aria-labelledby={labelId}
        onClick={() => setOpen((prev) => !prev)}
        className="relative flex items-center justify-between h-10 sm:h-9 w-full rounded-md border border-border bg-surface pl-2.5 pr-8 text-left hover:border-border-strong transition-colors focus:outline-none focus-visible:ring-1 focus-visible:ring-accent focus-visible:border-accent"
      >
        <span className={selectedOption ? "text-text text-sm truncate" : "text-muted text-sm truncate"}>
          {selectedOption ? selectedOption.label : placeholder}
        </span>
        <ChevronDown className="absolute right-2.5 h-3.5 w-3.5 text-muted" aria-hidden="true" />
      </button>
      {value && (
        <button
          type="button"
          onClick={() => choose("")}
          aria-label="Clear selection"
          className="absolute right-7 top-1/2 -translate-y-1/2 p-1 text-muted hover:text-text rounded"
        >
          <X className="h-3 w-3" aria-hidden="true" />
        </button>
      )}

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
            aria-label="Filter options"
            aria-controls={listId}
            className="w-full px-2 py-1.5 mb-1 bg-surface-2 rounded border border-border text-xs text-text placeholder:text-muted focus:outline-none focus:border-accent"
          />
          <ul id={listId} role="listbox" aria-labelledby={labelId} className="max-h-48 overflow-y-auto">
            {filtered.length === 0 ? (
              <li className="p-3 text-center text-muted text-[11px]">{emptyText}</li>
            ) : (
              filtered.map((item, idx) => {
                const isSelected = item.value === value;
                return (
                  <li
                    key={item.value}
                    role="option"
                    aria-selected={isSelected}
                    onClick={() => choose(item.value)}
                    onMouseEnter={() => setHighlightIndex(idx)}
                    className={cn(
                      "flex items-center justify-between px-2.5 py-1.5 rounded cursor-pointer transition-colors text-xs",
                      idx === highlightIndex ? "bg-surface-2 text-text" : "text-muted"
                    )}
                  >
                    <span className={isSelected ? "font-semibold text-accent" : ""}>{item.label}</span>
                    {isSelected && <Check className="h-3 w-3 text-accent shrink-0" aria-hidden="true" />}
                  </li>
                );
              })
            )}
          </ul>
        </div>
      )}
    </div>
  );
};
