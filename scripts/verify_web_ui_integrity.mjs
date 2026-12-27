#!/usr/bin/env node
/**
 * GAJE Semantic Compression — Web UI, Version Parity & License Integrity Checker
 *
 * Executed both locally and inside `.github/workflows/ci.yml`:
 * 1. Verifies that every static asset declared in `examples/ui/web_ui/sw.js` exists on disk.
 * 2. Verifies single-source-of-truth version alignment across Cargo.toml, pyproject.toml,
 *    package.json, Python version constants, and Web UI (`config.js`, `index.html`, `footer.html`).
 * 3. Verifies Apache-2.0 license files (`LICENSE`, `NOTICE`) and package metadata parity.
 * 4. Verifies `examples/ui/web_ui` submodule git pointer integrity.
 */

import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';

const repoRoot = process.cwd();
const webUiDir = path.join(repoRoot, 'examples', 'ui', 'web_ui');

const errors = [];
const warnings = [];

function readText(relPath) {
  const full = path.join(repoRoot, relPath);
  if (!fs.existsSync(full)) {
    errors.push(`Missing required file: ${relPath}`);
    return null;
  }
  return fs.readFileSync(full, 'utf8');
}

function assertMatch(relPath, regex, label) {
  const text = readText(relPath);
  if (text === null) return null;
  const m = text.match(regex);
  if (!m) {
    errors.push(`${relPath}: could not find ${label}`);
    return null;
  }
  return m[1] ?? m[0];
}

// 1. Canonical Version from Cargo.toml
const cargoVersion = assertMatch('Cargo.toml', /^version\s*=\s*"([^"]+)"/m, 'Cargo.toml version');
const cargoLicense = assertMatch('Cargo.toml', /^license\s*=\s*"([^"]+)"/m, 'Cargo.toml license');

if (cargoLicense && cargoLicense !== 'Apache-2.0') {
  errors.push(`Cargo.toml license must be Apache-2.0 (found: ${cargoLicense})`);
}

// 2. Check package manifests parity
const pyprojectVersion = assertMatch('pyproject.toml', /^version\s*=\s*"([^"]+)"/m, 'pyproject.toml version');
const pyprojectLicense = assertMatch('pyproject.toml', /^license\s*=\s*\{text\s*=\s*"([^"]+)"\}/m, 'pyproject.toml license');
if (pyprojectVersion && cargoVersion && !pyprojectVersion.startsWith(cargoVersion)) {
  errors.push(`Version mismatch: pyproject.toml (${pyprojectVersion}) vs Cargo.toml (${cargoVersion})`);
}
if (pyprojectLicense && pyprojectLicense !== 'Apache-2.0') {
  errors.push(`pyproject.toml license must be Apache-2.0 (found: ${pyprojectLicense})`);
}

const pkgJsonText = readText('package.json');
if (pkgJsonText) {
  const pkgJson = JSON.parse(pkgJsonText);
  if (cargoVersion && !String(pkgJson.version).startsWith(cargoVersion)) {
    errors.push(`Version mismatch: package.json (${pkgJson.version}) vs Cargo.toml (${cargoVersion})`);
  }
  if (pkgJson.license !== 'Apache-2.0') {
    errors.push(`package.json license must be Apache-2.0 (found: ${pkgJson.license})`);
  }
}

for (const pyFile of [
  { path: 'python/gaje/__init__.py', re: /__version__\s*=\s*"([^"]+)"/ },
  { path: 'python/gaje/utils/version.py', re: /return\s+"([^"]+)"/ },
  { path: 'python/gaje/nn/constants.py', re: /DEFAULT_VERSION\s*=\s*"([^"]+)"/ },
]) {
  const v = assertMatch(pyFile.path, pyFile.re, 'version');
  if (v && cargoVersion && !v.startsWith(cargoVersion)) {
    errors.push(`Version mismatch: ${pyFile.path} (${v}) vs Cargo.toml (${cargoVersion})`);
  }
}

// 3. Check LICENSE & NOTICE files in root and web_ui
for (const licPath of ['LICENSE', 'examples/ui/web_ui/LICENSE']) {
  const txt = readText(licPath);
  if (txt && !txt.includes('Apache License') && !txt.includes('Version 2.0')) {
    errors.push(`${licPath} does not appear to be Apache License 2.0`);
  }
}
for (const noticePath of ['NOTICE', 'examples/ui/web_ui/NOTICE']) {
  readText(noticePath);
}

// 4. Verify Web UI version alignment (config.js, index.html, footer.html)
const webConfigVersion = assertMatch(
  'examples/ui/web_ui/static/js/config.js',
  /var\s+VERSION\s*=\s*'([^']+)'/,
  'config.js VERSION'
);
if (webConfigVersion && cargoVersion && webConfigVersion !== cargoVersion) {
  errors.push(`Version mismatch: web_ui config.js (${webConfigVersion}) vs Cargo.toml (${cargoVersion})`);
}

const indexHtml = readText('examples/ui/web_ui/index.html');
if (indexHtml && cargoVersion) {
  const assetTags = [...indexHtml.matchAll(/\?v=([0-9]+\.[0-9]+\.[0-9]+)/g)];
  if (assetTags.length === 0) {
    errors.push('examples/ui/web_ui/index.html has no versioned ?v= asset tags');
  }
  for (const m of assetTags) {
    if (m[1] !== cargoVersion) {
      errors.push(`examples/ui/web_ui/index.html references stale asset version ?v=${m[1]} (expected ${cargoVersion})`);
      break;
    }
  }
}

const footerHtml = readText('examples/ui/web_ui/static/partials/footer.html');
if (footerHtml && cargoVersion && !footerHtml.includes(`v${cargoVersion}`)) {
  errors.push(`examples/ui/web_ui/static/partials/footer.html missing version v${cargoVersion}`);
}
if (footerHtml && !footerHtml.includes('Apache-2.0')) {
  errors.push('examples/ui/web_ui/static/partials/footer.html must display Apache-2.0 license badge');
}

// 5. Validate every STATIC_ASSETS entry in sw.js exists on disk
const swText = readText('examples/ui/web_ui/sw.js');
let checkedAssets = 0;
if (swText) {
  const blockMatch = swText.match(/const\s+STATIC_ASSETS\s*=\s*\[([\s\S]*?)\];/);
  if (!blockMatch) {
    errors.push('examples/ui/web_ui/sw.js: STATIC_ASSETS array not found');
  } else {
    const entries = [...blockMatch[1].matchAll(/['"`]([^'"`]+)['"`]/g)].map((m) => m[1]);
    for (const rawEntry of entries) {
      const cleaned = rawEntry.replace(/\$\{VERSION\}/g, cargoVersion || '1.7.4').split('?')[0];
      if (cleaned === '/') continue;
      const diskPath = path.join(webUiDir, cleaned.replace(/^\/+/, ''));
      checkedAssets += 1;
      if (!fs.existsSync(diskPath)) {
        errors.push(`sw.js references missing asset: ${cleaned} (${path.relative(repoRoot, diskPath)})`);
      }
    }
    if (checkedAssets < 30) {
      warnings.push(`Expected >= 30 static assets in sw.js, found ${checkedAssets}`);
    }
  }
}

// 6. Verify git submodule pointer exists locally
try {
  const subCommit = execSync('git -C examples/ui/web_ui rev-parse --verify HEAD', {
    cwd: repoRoot,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
  }).trim();
  if (!/^[0-9a-f]{40}$/.test(subCommit)) {
    errors.push(`Invalid submodule HEAD commit hash: ${subCommit}`);
  }
} catch (err) {
  errors.push(`Submodule examples/ui/web_ui git check failed: ${err.message}`);
}

console.log(`GAJE Integrity Audit — version=${cargoVersion}, license=${cargoLicense}, sw_assets=${checkedAssets}`);
for (const w of warnings) {
  console.warn(`WARN: ${w}`);
}

if (errors.length > 0) {
  console.error(`FAILED with ${errors.length} error(s):`);
  for (const e of errors) {
    console.error(`  - ${e}`);
  }
  process.exit(1);
}

console.log('OK: All Web UI assets, versions, submodule pointer, and Apache-2.0 metadata verified.');
