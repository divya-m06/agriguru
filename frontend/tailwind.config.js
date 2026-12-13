// Theme colours are CSS variables; color-mix keeps opacity modifiers such as bg-background/80 working.
const color = (name) => `color-mix(in srgb, var(${name}) calc(<alpha-value> * 100%), transparent)`;

/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        background: color("--color-bg"),
        surface: color("--color-surface"),
        "surface-2": color("--color-surface-2"),
        border: color("--color-border"),
        "border-strong": color("--color-border-strong"),
        text: color("--color-text"),
        muted: color("--color-muted"),
        accent: color("--color-accent"),
        "accent-strong": color("--color-accent-strong"),
        "accent-deep": color("--color-accent-deep"),
        "on-accent": color("--color-on-accent"),
        warning: color("--color-warning"),
        "warning-bg": color("--color-warning-bg"),
        error: color("--color-error"),
        "error-bg": color("--color-error-bg"),
        success: color("--color-success"),
        "tool-crop": color("--tool-crop"),
        "tool-disease": color("--tool-disease"),
        "tool-yield": color("--tool-yield"),
        "tool-fertilizer": color("--tool-fertilizer"),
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
