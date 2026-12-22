/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Vazirmatn", "Segoe UI", "Tahoma", "sans-serif"],
        mono: ["Consolas", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        canvas: "#09090B",
        surface: "#141417",
        elevated: "#1D1D22",
        line: "#2A2A32",
        accent: {
          DEFAULT: "#FACC15",
          hover: "#EAB308",
        },
      },
    },
  },
  plugins: [],
};
