import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";

// 构建产物直接放进后端包里，由后端在 /hmi/ 提供（算力盒上不需要 Node）。
// 开发时 `npm run dev`，/api 与 /static 代理到本机后端（HMI_BACKEND 可改）。
const backend = process.env.HMI_BACKEND || "http://127.0.0.1:8000";

export default defineConfig({
  base: "./",
  plugins: [vue()],
  build: {
    outDir: "../oresorter/api/web/hmi",
    emptyOutDir: true,
    target: "es2019",
    chunkSizeWarningLimit: 1200,
  },
  server: {
    host: "127.0.0.1",
    port: Number(process.env.PORT) || 5173,
    proxy: {
      "/api": { target: backend, ws: true, changeOrigin: true },
      "/static": { target: backend, changeOrigin: true },
    },
  },
});
