const { defineConfig, devices } = require('@playwright/test');
const path = require('path');

const repoRoot = path.join(__dirname, '..', '..');

module.exports = defineConfig({
  testDir: './',
  testIgnore: 'streaming.test.js',
  timeout: 30 * 1000,
  expect: {
    timeout: 5000
  },
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  workers: 1,
  reporter: 'list',
  use: {
    baseURL: 'http://127.0.0.1:8080',
    serviceWorkers: 'block',
    trace: 'on-first-retry',
    screenshot: 'only-on-failure',
  },
  projects: [
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'] },
    },
    {
      name: 'mobile-360',
      use: {
        ...devices['Pixel 5'],
        viewport: { width: 360, height: 800 },
      },
    },
  ],
  webServer: {
    command: 'cargo run --bin gaje-cli --no-default-features --features native -- serve --chat-only --port 8080',
    url: 'http://127.0.0.1:8080',
    cwd: repoRoot,
    reuseExistingServer: !process.env.CI,
    timeout: 120 * 1000,
    env: {
      GAJE_AUTO_LOAD_MODEL: 'false',
      GAJE_TEST_MODE: 'true',
    },
  },
});
