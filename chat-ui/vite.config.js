import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: 7860,
    proxy: {
      '/agent': 'http://localhost:7000',
      '/tools': 'http://localhost:7000',
      '/qa': 'http://localhost:7000',
    }
  }
})
