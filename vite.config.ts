import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  build: {
    target: 'es2022',
    outDir: 'dist',
    emptyOutDir: true,
    // The simulator, and the trial of splats (docs/graphics-plan.md, stage 5)
    rollupOptions: { input: ['index.html', 'splat.html'] },
  },
});
