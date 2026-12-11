/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        background: "var(--color-bg)",
        surface: "var(--color-surface)",
        "surface-2": "var(--color-surface-2)",
        border: "var(--color-border)",
        "border-strong": "var(--color-border-strong)",
        text: "var(--color-text)",
        muted: "var(--color-muted)",
        accent: "var(--color-accent)",
        "accent-strong": "var(--color-accent-strong)",
        "accent-deep": "var(--color-accent-deep)",
        "on-accent": "var(--color-on-accent)",
        warning: "var(--color-warning)",
        "warning-bg": "var(--color-warning-bg)",
        error: "var(--color-error)",
        "error-bg": "var(--color-error-bg)",
        success: "var(--color-success)",
        "tool-crop": "var(--tool-crop)",
        "tool-disease": "var(--tool-disease)",
        "tool-yield": "var(--tool-yield)",
        "tool-fertilizer": "var(--tool-fertilizer)",
      },
      borderRadius: {
        DEFAULT: "8px",
        sm: "6px",
        md: "8px",
        card: "10px",
        lg: "10px",
        full: "9999px",
      },
      boxShadow: {
        overlay: "var(--shadow-overlay)",
      },
      fontFamily: {
        sans: ["Inter", "-apple-system", "BlinkMacSystemFont", "Segoe UI", "sans-serif"],
      },
      transitionDuration: {
        DEFAULT: "150ms",
        fast: "100ms",
        slow: "300ms",
      },
      keyframes: {
        shimmer: {
          "0%, 100%": { opacity: "0.35" },
          "50%": { opacity: "0.75" },
        },
        slideUpFade: {
          from: { opacity: "0", transform: "translateY(4px)" },
          to: { opacity: "1", transform: "translateY(0)" },
        },
      },
      animation: {
        shimmer: "shimmer 1.2s ease-in-out infinite",
        "slide-up": "slideUpFade 150ms ease-out forwards",
      },
    },
  },
  plugins: [],
};
