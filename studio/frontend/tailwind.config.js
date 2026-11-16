/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        void: "#060a13",
        ink: "#0b1220",
        panel: "#0f172a",
        edge: "#1e2a44",
        ice: "#7dd3fc",
        lavender: "#c4b5fd",
        mute: "#8b9bb8",
      },
      fontFamily: {
        sans: ["Inter", "Segoe UI", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "Cascadia Code", "Consolas", "monospace"],
      },
      boxShadow: {
        glass: "0 18px 50px -24px rgba(2, 8, 23, 0.9)",
        glow: "0 0 0 1px rgba(125, 211, 252, 0.25), 0 0 28px -6px rgba(125, 211, 252, 0.25)",
      },
    },
  },
  plugins: [],
};
