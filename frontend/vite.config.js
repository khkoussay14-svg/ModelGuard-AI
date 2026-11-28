
import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  // Enable React support
  plugins: [react()],

  test: {
    // Simulate a browser DOM for component tests
    environment: "jsdom",

    // Make test helpers available globally
    globals: true,

    // Load custom DOM assertions
    setupFiles: ["./src/setupTests.js"],
  },
});
