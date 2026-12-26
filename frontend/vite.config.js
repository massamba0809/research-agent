import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// en développement, les appels /api partent vers le serveur python
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
});
