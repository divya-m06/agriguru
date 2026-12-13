import React, { useState, useEffect } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  LayoutGrid,
  Clock,
  Menu,
  X,
  Search,
  PanelLeftClose,
  PanelLeftOpen,
} from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { api, errorMessage } from "../api/client";
import { APP_NAME, TOOLS } from "../lib/tools";
import { cn } from "../lib/utils";
import { Banner } from "./Banner";
import { ThemeSwitcher } from "./ThemeSwitcher";
import { CommandPalette } from "./CommandPalette";

const NAV_ITEMS = [
  { path: "/", label: "Overview", icon: LayoutGrid },
  ...TOOLS,
  { path: "/history", label: "Prediction history", icon: Clock },
];

export const Layout: React.FC = () => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [collapsed, setCollapsed] = useState<boolean>(() => {
    return localStorage.getItem("sfa-sidebar-collapsed") === "true";
  });
  const [paletteOpen, setPaletteOpen] = useState(false);
  const location = useLocation();
  const { isError: backendDown, error: healthError } = useQuery({
    queryKey: ["health"],
    queryFn: api.getHealth,
    refetchInterval: 30_000,
  });

  useEffect(() => {
    const handleGlobalKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
      }
    };
    window.addEventListener("keydown", handleGlobalKeyDown);
    return () => window.removeEventListener("keydown", handleGlobalKeyDown);
  }, []);

  useEffect(() => {
    const page = NAV_ITEMS.find((item) => item.path === location.pathname);
    document.title = page && page.path !== "/" ? `${page.label} | ${APP_NAME}` : APP_NAME;
  }, [location.pathname]);

  const toggleCollapsed = () => {
    const next = !collapsed;
    setCollapsed(next);
    localStorage.setItem("sfa-sidebar-collapsed", String(next));
  };

  return (
    <div className="min-h-screen bg-background text-text flex flex-col md:flex-row transition-colors">
      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} />

      {/* Mobile Top Bar */}
      <div className="md:hidden flex items-center justify-between h-14 px-4 border-b border-border bg-surface sticky top-0 z-30">
        <div className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-accent" />
          <span className="font-semibold text-sm text-text">{APP_NAME}</span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setPaletteOpen(true)}
            className="p-2 text-muted hover:text-text rounded-md border border-border bg-surface-2"
            aria-label="Search"
          >
            <Search className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
            className="p-2 text-muted hover:text-text rounded-md border border-border bg-surface-2"
            aria-label="Toggle menu"
            aria-expanded={mobileMenuOpen}
          >
            {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {/* Mobile Sheet */}
      {mobileMenuOpen && (
        <div className="md:hidden fixed inset-0 top-14 z-20 bg-background p-4 flex flex-col gap-2 border-b border-border animate-slide-up">
          <nav className="flex flex-col gap-1 flex-1">
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.path}
                to={item.path}
                onClick={() => setMobileMenuOpen(false)}
                className={({ isActive }) =>
                  cn(
                    "flex items-center gap-3 px-3.5 py-2.5 rounded-full text-sm font-medium transition-colors",
                    isActive
                      ? "bg-accent-deep text-accent border border-accent/20"
                      : "text-muted hover:text-text hover:bg-surface-2"
                  )
                }
              >
                <item.icon className="h-4 w-4" />
                {item.label}
              </NavLink>
            ))}
          </nav>
          <div className="pt-3 border-t border-border">
            <ThemeSwitcher />
          </div>
        </div>
      )}

      {/* Desktop Left Sidebar */}
      <aside
        className={cn(
          "hidden md:flex flex-col border-r border-border min-h-screen p-3 sticky top-0 h-screen select-none bg-surface transition-all duration-150 z-20",
          collapsed ? "w-[64px]" : "w-[240px]"
        )}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-2 py-2.5 mb-2">
          {!collapsed && (
            <div className="flex items-center gap-2">
              <span className="h-2 w-2 rounded-full bg-accent shrink-0" />
              <div className="font-semibold text-xs text-text truncate">{APP_NAME}</div>
            </div>
          )}
          <button
            type="button"
            onClick={toggleCollapsed}
            className={cn(
              "p-1 rounded-md text-muted hover:text-text hover:bg-surface-2 transition-colors",
              collapsed && "mx-auto"
            )}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            aria-label="Toggle sidebar"
          >
            {collapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
          </button>
        </div>

        {/* Command Palette Trigger */}
        <button
          type="button"
          onClick={() => setPaletteOpen(true)}
          className={cn(
            "flex items-center gap-2 px-2.5 py-1.5 mb-3 rounded-md border border-border bg-surface-2 text-xs text-muted hover:text-text hover:border-border-strong transition-colors",
            collapsed ? "justify-center px-1" : "justify-between"
          )}
          title="Search (Ctrl+K)"
        >
          <div className="flex items-center gap-2 min-w-0">
            <Search className="h-3.5 w-3.5 shrink-0" />
            {!collapsed && <span className="truncate">Search...</span>}
          </div>
          {!collapsed && (
            <kbd className="text-[10px] bg-surface px-1 py-0.5 rounded border border-border font-mono">
              Ctrl K
            </kbd>
          )}
        </button>

        {/* Navigation Items */}
        <nav aria-label="Main" className="flex flex-col gap-1 flex-1">
          {NAV_ITEMS.map((item) => {
            const isActive = location.pathname === item.path;
            return (
              <NavLink
                key={item.path}
                to={item.path}
                title={collapsed ? item.label : undefined}
                aria-label={collapsed ? item.label : undefined}
                className={cn(
                  "flex items-center gap-2.5 px-2.5 py-1.5 rounded-full text-xs font-medium transition-colors",
                  isActive
                    ? "bg-accent-deep text-accent border border-accent/30"
                    : "text-muted hover:text-text hover:bg-surface-2",
                  collapsed && "justify-center px-0 w-9 h-9 mx-auto"
                )}
              >
                <item.icon className="h-4 w-4 shrink-0" />
                {!collapsed && <span className="truncate">{item.label}</span>}
              </NavLink>
            );
          })}
        </nav>

        {/* Footer Theme Switcher */}
        <div className="pt-3 border-t border-border">
          <ThemeSwitcher collapsed={collapsed} />
        </div>
      </aside>

      {/* Main content column */}
      <main className="flex-1 min-w-0 p-4 md:p-8 lg:p-10 overflow-y-auto">
        <div className="w-full max-w-[880px] mx-auto animate-slide-up">
          {backendDown && (
            <Banner type="error" title="No connection" message={errorMessage(healthError)} className="mb-6" />
          )}
          <Outlet />
        </div>
      </main>
    </div>
  );
};
