import React, { useEffect, useState } from "react";
import { Moon, Sun, Laptop } from "lucide-react";
import { cn } from "../lib/utils";

type ThemeMode = "dark" | "light" | "system";

interface ThemeSwitcherProps {
  collapsed?: boolean;
}

export const ThemeSwitcher: React.FC<ThemeSwitcherProps> = ({ collapsed }) => {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    return (localStorage.getItem("sfa-theme") as ThemeMode) || "dark";
  });

  useEffect(() => {
    const applyTheme = (mode: ThemeMode) => {
      const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
      const isDark = mode === "dark" || (mode === "system" && prefersDark);

      if (isDark) {
        document.documentElement.classList.remove("light");
        document.documentElement.classList.add("dark");
      } else {
        document.documentElement.classList.remove("dark");
        document.documentElement.classList.add("light");
      }
      localStorage.setItem("sfa-theme", mode);
    };

    applyTheme(theme);

    const mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
    const handler = () => {
      if (theme === "system") applyTheme("system");
    };

    mediaQuery.addEventListener("change", handler);
    return () => mediaQuery.removeEventListener("change", handler);
  }, [theme]);

  const cycleTheme = () => {
    const next: Record<ThemeMode, ThemeMode> = {
      dark: "light",
      light: "system",
      system: "dark",
    };
    setTheme(next[theme]);
  };

  if (collapsed) {
    return (
      <button
        type="button"
        onClick={cycleTheme}
        title={`Theme: ${theme}. Click to switch.`}
        className="h-8 w-8 mx-auto flex items-center justify-center rounded-md border border-border bg-surface text-muted hover:text-text hover:bg-surface-2 transition-colors"
        aria-label="Cycle theme"
      >
        {theme === "dark" && <Moon className="h-3.5 w-3.5 text-accent" />}
        {theme === "light" && <Sun className="h-3.5 w-3.5 text-accent" />}
        {theme === "system" && <Laptop className="h-3.5 w-3.5 text-muted" />}
      </button>
    );
  }

  return (
    <div className="flex items-center rounded-md border border-border bg-surface p-0.5 text-xs">
      <button
        type="button"
        onClick={() => setTheme("dark")}
        className={cn(
          "flex-1 flex items-center justify-center gap-1.5 py-1 px-2 rounded-sm text-[11px] font-medium transition-colors",
          theme === "dark"
            ? "bg-surface-2 text-text border border-border"
            : "text-muted hover:text-text"
        )}
      >
        <Moon className="h-3 w-3" />
        <span>Dark</span>
      </button>

      <button
        type="button"
        onClick={() => setTheme("light")}
        className={cn(
          "flex-1 flex items-center justify-center gap-1.5 py-1 px-2 rounded-sm text-[11px] font-medium transition-colors",
          theme === "light"
            ? "bg-surface-2 text-text border border-border"
            : "text-muted hover:text-text"
        )}
      >
        <Sun className="h-3 w-3" />
        <span>Light</span>
      </button>

      <button
        type="button"
        onClick={() => setTheme("system")}
        className={cn(
          "flex-1 flex items-center justify-center gap-1.5 py-1 px-2 rounded-sm text-[11px] font-medium transition-colors",
          theme === "system"
            ? "bg-surface-2 text-text border border-border"
            : "text-muted hover:text-text"
        )}
      >
        <Laptop className="h-3 w-3" />
        <span>System</span>
      </button>
    </div>
  );
};
