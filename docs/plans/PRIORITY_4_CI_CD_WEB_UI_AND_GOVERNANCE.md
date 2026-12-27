# Prioridad 4 — Ingeniería, CI/CD Automatizado, Ecosistema Web/WASM y Gobernanza

**Estado:** Implementado y Verificado Empíricamente (Post-Prioridad 3 `35f6d5f`, licencia `Apache-2.0` + gobernanza Linux Foundation / LF AI & Data)  
**Prioridad:** P2 — Sostenibilidad, calidad continua, distribución multiplataforma y claridad legal/documental  
**Prerrequisito:** Repositorios `gaje-semantic-compression` y `gaje-web-ui` sincronizados  
**Objetivo:** Blindar el proyecto contra regresiones mediante CI/CD completo (incluyendo compilación cruzada y generación automática de WASM), evolucionar la PWA `gaje-web-ui` manteniendo su enfoque `chat-only` mobile-first, y cerrar la deuda pendiente de higiene técnica, ramas históricas y gobernanza de licencia.

> **Resultados Verificados en Host (`aarch64-android`, `rustc 1.100.1`):**
> - **CI/CD GitHub Actions:** Creados `.github/workflows/ci.yml` (matriz `native`, default, `native,gpu,experimental`, `wasm32`, integración, integridad Web UI y Playwright E2E), `.github/workflows/wasm-build.yml` (SIMD128 + `wasm-opt` + presupuesto `< 750 KB`) y `.github/workflows/release.yml` (binarios multiplataforma + `SHA256SUMS.txt`).
> - **Calidad de Código Local (equivalente a CI):** `cargo fmt --all -- --check` (**0 diffs**), `cargo clippy --lib --bin gaje-cli --no-default-features --features native -- -D warnings` (**0 warnings**), `cargo test --lib --no-default-features --features native` (**81 passed**), `cargo test --lib --features "native,gpu,experimental"` (**104 passed**), y suite de integración (**29/29 passed** en `cli_standalone_test`, `test_bitnet_arch`, `test_island_isolation`, `test_mcp_server`, `test_memory_station_endpoints`, `test_openai_compat`, `test_perf_and_kvcache` y `test_sovereign_stack_e2e`).
> - **Integridad Web UI & Versionado Único (`1.7.4`):** `node scripts/verify_web_ui_integrity.mjs` verifica los **33 assets** de `sw.js`, paridad de versiones (`Cargo.toml`, `pyproject.toml`, `package.json`, `python/gaje/*`, `config.js`, `index.html`, `footer.html`), licencia `Apache-2.0` y puntero del submódulo (`OK`).
> - **Evolución `gaje-web-ui` (Chat-Only + `.gmem` + OPFS):** Mini-panel colapsable `.gmem` en `sidebar.html`/`sidebar.js`/`sidebar.css` (conectado a `/api/memory*` con exposición de `entries` en `src/server/api.rs` y fallback offline en `IndexedDB`/`localStorage`); validador `FlatHeaderV2` en los primeros 4 KB + streaming chunked a OPFS (`storage.js`/`toolbar.js`); suite Playwright ampliada (`tests/ui_e2e/web_ui.test.js`, `playwright.config.js`) con proyecto móvil `360×800`, invariantes Tri-Theme (`0px` en `y2k-light`, `overflow` de `.y2k-header`) y CRUD `.gmem`.
> - **Higiene Técnica y Ramas Históricas:** Docstrings experimentales estandarizados (`sintergic.rs`, `lagrangian.rs`, `prime_topology.rs`); ramas remotas históricas archivadas en `origin` como tags `archive/develop-local`, `archive/test-experimental` y `archive/windows`, y eliminadas dejando únicamente `main` y `develop`.
> - **Licencia y Gobernanza Linux Foundation / LF AI & Data:** Todo el ecosistema (`gaje-semantic-compression` + `gaje-web-ui`) migrado a **`Apache-2.0`** con `LICENSE`, `NOTICE`, [`docs/meta/LICENSING_STRATEGY.md`](../meta/LICENSING_STRATEGY.md), `CONTRIBUTING.md` (DCO `git commit -s`), `GOVERNANCE.md`, `CODE_OF_CONDUCT.md` y `SECURITY.md` (0 dependencias `GPL`/`AGPL` en `Cargo.lock`).

---

## 1. Diagnóstico Actual de Ingeniería y Operaciones

1. **Ausencia total de CI/CD (`.github/workflows/`):** Hoy no hay pipelines automatizados en GitHub Actions. En iteraciones pasadas eso permitió que se rompiera silenciosamente el build CPU-only (`47` errores) y el test `test_island_isolation` sin aviso inmediato en PRs/commits.
2. **Desfase del binario WebAssembly embebido:** En Termux Android no existe `wasm-pack` ni el target `wasm32-unknown-unknown`, por lo que [`examples/ui/web_ui/static/wasm/_impl_bg.wasm`](../../examples/ui/web_ui/static/wasm/_impl_bg.wasm) queda dependiente de compilaciones manuales en desktop y corre riesgo de desincronizarse con mejoras del core Rust (BPE, `Q4_0Block`, `Q8_0` tied, `BitNet I2_S`).
3. **Subproyecto web (`gaje-web-ui`):** Aunque ya está limpio en modo `chat-only` y unificado en `v1.7.4`, aún no ofrece un gestor minimalista de memoria `.gmem` (el backend ya expone `/api/memory*`), y requiere pruebas E2E automatizadas en CI para proteger las reglas mobile-first (320px–480px) y Tri-Theme (`y2k-dark`, `y2k-light` 0px, `y2k-zen`).
4. **Higiene y gobernanza pendientes:**
   - Docstrings con terminología pseudofísica residual en módulos `experimental` (`sintergic.rs`, `lagrangian.rs`, `prime_topology.rs`).
   - Tres ramas remotas históricas no fusionadas (`origin/develop-local`, `origin/test/experimental`, `origin/windows`) por auditar y archivar.
   - Estrategia de licencia migrada formalmente a `Apache-2.0` (alineada con Linux Foundation / LF AI & Data); pendiente completar DCO y documentos de gobernanza abierta.

---

## 2. Alcance Extendido y Líneas de Mejora

### 2.1 Pipeline CI/CD Completo en GitHub Actions (`.github/workflows/`)
Crear 3 workflows bien delimitados en `.github/workflows/`:

1. **`ci.yml` (en cada `push` y `pull_request` a `develop` y `main`):**
   - **Formato y lint:** `cargo fmt --check` y `cargo clippy --no-default-features --features native -- -D warnings`.
   - **Matriz de perfiles Cargo (obligatoria):**
     - CPU-only mínimo: `cargo test --lib --no-default-features --features native`
     - Producción por defecto: `cargo test --lib`
     - Completo con I+D: `cargo test --lib --features "native,gpu,experimental"`
     - Target WebAssembly: `cargo check --target wasm32-unknown-unknown --no-default-features --features wasm`
   - **Suite de integración y E2E:** `cli_standalone_test`, `test_mcp_server`, `test_memory_station_endpoints`, `test_island_isolation` (y `test_sovereign_stack_e2e` con modelo de prueba liviano o fixture sintético).
   - **Chequeo de integridad Web UI:** Script Node que valida que los `34+` assets en `sw.js` existen, que no hay divergencia de versión entre `Cargo.toml`, `config.js`, `index.html` y `footer.html`, y que el submódulo `examples/ui/web_ui` apunta a un commit existente en `origin`.

2. **`wasm-build.yml` (en cambios a `src/wasm.rs`, `src/compute/`, `src/io/`, `src/nn/` o `workflow_dispatch`):**
   - Compila automáticamente con `wasm-pack build --target web --release -- --no-default-features --features wasm` + `RUSTFLAGS="-C target-feature=+simd128"` y optimiza con `wasm-opt -O3 --enable-simd`.
   - Verifica tamaño del `.wasm` (presupuesto `< 750 KB`), ejecuta smoke tests en Node/Playwright contra `wasm_worker.js` y genera el artefacto listo para sincronizar en `erickaguilar/gaje-web-ui`.

3. **`release.yml` (en tags `v*.*.*`):**
   - Compilación cruzada automatizada del binario único `gaje-cli` para:
     - `x86_64-unknown-linux-gnu` (CPU-only y `native,gpu`)
     - `aarch64-unknown-linux-gnu`
     - `aarch64-linux-android` (NDK / Termux)
     - `aarch64-apple-darwin` (macOS Apple Silicon)
     - `x86_64-pc-windows-msvc`
   - Genera `SHA256SUMS.txt`, adjunta los binarios al GitHub Release y ejecuta `gaje-cli models verify-catalog`.

### 2.2 Evolución Focalizada de `gaje-web-ui` (PWA `chat-only` + Memoria `.gmem`)
Manteniendo estrictamente la arquitectura **Zero-Build** (sin bundler pesado), **Mobile-First** (320px–480px) y **Tri-Theme Y2K** (`AGENTS.md`):
1. **Mini-panel de Memoria `.gmem` en el Sidebar Drawer:**
   - Pestaña o sección colapsable dentro de [`examples/ui/web_ui/static/partials/sidebar.html`](../../examples/ui/web_ui/static/partials/sidebar.html) que consuma `/api/memory`, `/api/memory/remember`, `/api/memory/entry` (DELETE) y `/api/memory/consolidate` cuando el modo **Servidor Nativo** esté activo (y fallback a IndexedDB `GajeHelixDB v3` en modo Zero-Server).
   - Permite ver qué hechos recuerda el modelo, borrar recuerdos erróneos y guardar hechos atómicos con 1 toque desde el teléfono.
2. **Carga local inteligente de archivos `.gaje` grandes (OPFS / File System Access):**
   - Permitir arrastrar/seleccionar un `.gaje` local sin duplicarlo en memoria JS (streaming a OPFS en chunks) y validar su cabecera `FlatHeaderV2` en los primeros 4 KB antes de intentar montarlo en WASM.
3. **Suite E2E Playwright en CI (`tests/ui_e2e/`):**
   - Verificar en viewports móvil (`360×800`) y escritorio (`1280×800`) los 3 temas (`y2k-dark`, `y2k-light` con `border-radius: 0px`, `y2k-zen`):
     - Ningún botón de control (menú, selector de modelo, enviar) se recorta ni sale del viewport.
     - `overflow` de `.y2k-header` nunca es `hidden`.
     - Transición limpia entre modo Zero-Server y modo Servidor Nativo (`gaje-cli serve --chat-only`).

### 2.3 Limpieza Técnica, Terminología y Retiro de Ramas Históricas
1. **Estandarización de docstrings en módulos `experimental`:**
   - Reescribir comentarios y docstrings de [`src/compute/sintergic.rs`](../../src/compute/sintergic.rs), [`src/compute/lagrangian.rs`](../../src/compute/lagrangian.rs) y [`src/compute/prime_topology.rs`](../../src/compute/prime_topology.rs) para que describan fielmente las operaciones matemáticas reales (filtrado logarítmico de logits por temperatura, precondicionador diagonal, etc.), eliminando afirmaciones pseudofísicas no respaldadas por el código.
2. **Cierre de las 3 ramas remotas históricas no fusionadas:**
   - Auditar los pocos commits exclusivos de `origin/develop-local` (`65fc488`, 3 commits), `origin/test/experimental` (`9113925`, 1 commit de docs) y `origin/windows` (`eb36989`, 1 commit de 2026-05-20).
   - Preservar como tags ligeros `archive/develop-local`, `archive/test-experimental` y `archive/windows` si tienen valor histórico y eliminar las ramas remotas para dejar el repositorio limpio con únicamente `main` y `develop`.
3. **Sincronización continua de documentación:**
   - Mantener una sola fuente de verdad para versiones (`Cargo.toml` → `gaje-cli --version` vía `env!("CARGO_PKG_VERSION")` y check automático de coherencia en `README.md`, `README.en.md`, `README.zh.md` y `examples/ui/web_ui/static/js/config.js`).

### 2.4 Gobernanza y Estrategia de Licenciamiento *(Completado — `Apache-2.0`)*
- **Decisión formalizada en [`docs/meta/LICENSING_STRATEGY.md`](../meta/LICENSING_STRATEGY.md):**
  - Todo el ecosistema GAJE (`gaje-semantic-compression` + `gaje-web-ui`) migrado íntegramente a **Apache License, Version 2.0 (`Apache-2.0`)** con archivos `LICENSE` y `NOTICE`, preparando el camino hacia **Linux Foundation / LF AI & Data (Sandbox)**.
  - Auditoría de `Cargo.lock` verificada sin dependencias `GPL`/`AGPL`; próximos pasos de gobernanza: activar DCO (`git commit -s`), `CONTRIBUTING.md`, `GOVERNANCE.md`, `SECURITY.md` y OpenSSF Best Practices Badge.

---

## 3. Especificación BDD (Given-When-Then)

```gherkin
Feature: CI/CD Multi-Perfil, Sincronización WASM y Calidad PWA

  Scenario: Pull Request bloqueado automáticamente ante regresiones de feature flags
    Given un PR modifica un módulo GPU o experimental
    When se ejecuta ".github/workflows/ci.yml"
    Then compilan y pasan tests CPU-only, native+gpu, experimental y wasm32
    And "cargo clippy -- -D warnings" finaliza con código 0

  Scenario: Actualización automática y verificada del bundle WASM
    Given un cambio en "src/wasm.rs" o kernels del núcleo
    When se ejecuta ".github/workflows/wasm-build.yml"
    Then se genera "_impl_bg.wasm" con SIMD128 (< 750 KB)
    And el smoke test confirma carga y generación básica en Web Worker

  Scenario: Integridad visual Mobile-First y gestión .gmem en Web UI
    Given la PWA servida por "gaje-cli serve --chat-only" en un viewport de 360x800
    When ejecuto la suite Playwright en los temas y2k-dark, y2k-light y y2k-zen
    Then todos los botones principales permanecen visibles y clicables
    And el usuario puede listar, agregar y eliminar un recuerdo en .gmem desde el drawer
```

---

## 4. Criterios de Aceptación y Verificación

- `.github/workflows/ci.yml`, `wasm-build.yml` y `release.yml` operativos y en verde sobre `develop` y `main`.
- `gaje-web-ui` con `_impl_bg.wasm` compilado desde `v1.7.4+`, mini-panel `.gmem` funcional y tests Playwright en verde en 3 temas + móvil `360px`.
- `0` docstrings pseudofísicos engañosos en `src/compute/`.
- Repositorio remoto limpio (`main` y `develop` sincronizados; ramas históricas archivadas como tags o retiradas).
- Documento `docs/meta/LICENSING_STRATEGY.md` publicado y enlazado desde [`README.md`](../../README.md).

```bash
# Verificación local equivalente al CI (perfil disponible en host)
cargo fmt --check
CARGO_BUILD_JOBS=2 cargo test --lib --no-default-features --features native
CARGO_BUILD_JOBS=2 cargo test --lib
CARGO_BUILD_JOBS=2 cargo test --lib --features "native,gpu,experimental"
CARGO_BUILD_JOBS=2 cargo test --test cli_standalone_test --test test_mcp_server --test test_memory_station_endpoints --test test_island_isolation --test test_sovereign_stack_e2e
```

---

## 5. Riesgos y Mitigaciones

- **Riesgo:** Tiempos largos de compilación en runners gratuitos de GitHub Actions al compilar 4 perfiles distintos de Rust + `wgpu`.  
  **Mitigación:** Usar `Swatinem/rust-cache@v2`, separar `wasm-build.yml` con filtro `paths:` y ejecutar la compilación cruzada completa solo en `release.yml` (tags).
- **Riesgo:** Reintroducir complejidad visual en `gaje-web-ui` tras la simplificación `chat-only`.  
  **Mitigación:** Limitar la UI de `.gmem` a una sección compacta dentro del drawer lateral existente (sin nuevos modales pesados, sin nuevas páginas HTML y sin dependencias externas).
