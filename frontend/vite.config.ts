import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  // The dev server sends API requests to the local backend (cargo run in server/).
  server: { port: 5173, proxy: { '/api': 'http://127.0.0.1:8000' } },
  worker: { format: 'es' },
});
