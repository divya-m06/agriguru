import React, { createContext, useContext, useState, useCallback } from "react";
import { CheckCircle2, AlertCircle, X } from "lucide-react";
import { cn } from "../lib/utils";

export interface ToastItem {
  id: string;
  type: "success" | "error" | "undo";
  message: string;
  onUndo?: () => void;
  onDismiss?: () => void;
  duration?: number;
}

interface ToastContextType {
  toasts: ToastItem[];
  addToast: (toast: Omit<ToastItem, "id">) => string;
  removeToast: (id: string) => void;
  showSuccess: (message: string) => void;
  showError: (message: string) => void;
  showUndo: (message: string, onCommit: () => void, onUndo?: () => void) => void;
}

const ToastContext = createContext<ToastContextType | undefined>(undefined);

export const ToastProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const removeToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const addToast = useCallback(
    (item: Omit<ToastItem, "id">) => {
      const id = Math.random().toString(36).slice(2, 9);
      const duration = item.duration ?? 4000;
      const newToast: ToastItem = { ...item, id };

      setToasts((prev) => [...prev, newToast]);

      if (duration > 0) {
        setTimeout(() => {
          removeToast(id);
          item.onDismiss?.();
        }, duration);
      }
      return id;
    },
    [removeToast]
  );

  const showSuccess = useCallback(
    (message: string) => {
      addToast({ type: "success", message, duration: 3000 });
    },
    [addToast]
  );

  const showError = useCallback(
    (message: string) => {
      addToast({ type: "error", message, duration: 5000 });
    },
    [addToast]
  );

  const showUndo = useCallback(
    (message: string, onCommit: () => void, onUndo?: () => void) => {
      let undone = false;
      const id = Math.random().toString(36).slice(2, 9);

      const timer = setTimeout(() => {
        if (!undone) {
          onCommit();
        }
        removeToast(id);
      }, 5000);

      const handleUndoAction = () => {
        undone = true;
        clearTimeout(timer);
        onUndo?.();
        removeToast(id);
      };

      setToasts((prev) => [
        ...prev,
        {
          id,
          type: "undo",
          message,
          onUndo: handleUndoAction,
          duration: 5000,
        },
      ]);
    },
    [removeToast]
  );

  return (
    <ToastContext.Provider
      value={{ toasts, addToast, removeToast, showSuccess, showError, showUndo }}
    >
      {children}
      {/* Toast viewport at bottom right */}
      <div
        aria-live="polite"
        className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-sm w-full pointer-events-none px-4 sm:px-0"
      >
        {toasts.map((t) => (
          <div
            key={t.id}
            className={cn(
              "pointer-events-auto flex items-center justify-between gap-3 p-3 rounded-md border text-xs shadow-overlay animate-slide-up transition-all",
              t.type === "success" && "bg-surface border-border text-text",
              t.type === "error" && "bg-surface border-error text-error",
              t.type === "undo" && "bg-surface-2 border-border-strong text-text"
            )}
          >
            <div className="flex items-center gap-2.5 min-w-0">
              {t.type === "success" && <CheckCircle2 className="h-4 w-4 text-accent shrink-0" />}
              {t.type === "error" && <AlertCircle className="h-4 w-4 text-error shrink-0" />}
              <span className="truncate">{t.message}</span>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              {t.type === "undo" && (
                <button
                  type="button"
                  onClick={t.onUndo}
                  className="px-2 py-0.5 rounded text-[11px] font-medium bg-accent text-on-accent hover:bg-accent-strong transition-colors"
                >
                  Undo
                </button>
              )}
              <button
                type="button"
                onClick={() => removeToast(t.id)}
                className="text-muted hover:text-text p-0.5 rounded"
                aria-label="Dismiss toast"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
};

// eslint-disable-next-line react-refresh/only-export-components
export const useToast = () => {
  const ctx = useContext(ToastContext);
  if (!ctx) throw new Error("useToast must be used within ToastProvider");
  return ctx;
};
