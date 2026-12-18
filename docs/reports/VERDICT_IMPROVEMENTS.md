# Lista de Mejoras — Veredicto Técnico (v1.7.4-alpha)

> **Contexto de la revisión:** Análisis estático del código fuente y documentación en `v1.7.4-alpha`, **complementado con compilación y ejecución empírica nativa en Termux (`aarch64-linux-android`, Google Pixel 9)** sin modificar el código fuente del repositorio.

---

## Prioridad P0 — Críticas (Claridad, consistencia y foco del núcleo)

### 1. Sincronizar documentación, versiones y métricas
- **Problema observado:** Existen inconsistencias entre documentos clave del proyecto:
  - El throughput reportado para **Qwen2.5 1.5B** figura como `11.31-12.13 tok/s` en [`README.md`](../../README.md) y como `4.79 tok/s` en [`docs/meta/EMPIRICAL_TRUTH_STATE.md`](../meta/EMPIRICAL_TRUTH_STATE.md).
  - [`README.md`](../../README.md) mezcla etiquetas de versión en distintas secciones (`v1.7.4-alpha`, `v1.7.0-alpha`, `v1.7.2-alpha`).
  - El catálogo publicado incluye `gaje_ultra_7b.gaje`, mientras que la sección de limitaciones advierte explícitamente que el sistema está certificado únicamente en la franja de **0.1B a 3B** parámetros.
- **Archivos afectados:** [`README.md`](../../README.md), [`docs/meta/EMPIRICAL_TRUTH_STATE.md`](../meta/EMPIRICAL_TRUTH_STATE.md).
- **Acción recomendada:**
  - Explicar bajo qué configuración exacta (hilos, compilación, modelo de embeddings, versión) se obtuvo cada throughput o retirar las cifras desactualizadas.
  - Unificar las etiquetas de versión mediante una única fuente de verdad (p. ej. alineada con [`Cargo.toml`](../../Cargo.toml)).
  - Aclarar el estatus del modelo `7B` en el catálogo (experimental / fuera de certificación) para no contradecir el límite documentado de `0.1B–3B`.
- **Criterio de verificación:** Revisión cruzada entre `README.md`, `EMPIRICAL_TRUTH_STATE.md` y `Cargo.toml` sin cifras, versiones ni límites contradictorios.

### 2. Aislar o podar módulos experimentales del núcleo productivo
- **Problema observado:** En `src/` conviven el runtime operativo (`Q4_0`, `.gaje` v2, `.gmem`, servidor HTTP/SSE y WASM) con múltiples líneas experimentales congeladas o periféricas, lo que aumenta el acoplamiento, el tiempo de compilación y la superficie de mantenimiento (~32.8k líneas de Rust en 134 archivos).
- **Archivos afectados:**
  - [`src/compute/sintergic.rs`](../../src/compute/sintergic.rs)
  - [`src/compute/lagrangian.rs`](../../src/compute/lagrangian.rs)
  - [`src/compute/prime_topology.rs`](../../src/compute/prime_topology.rs)
  - [`src/compute/symplectic.rs`](../../src/compute/symplectic.rs)
  - [`src/compute/gaussian_beam.rs`](../../src/compute/gaussian_beam.rs)
  - [`src/compute/mcts.rs`](../../src/compute/mcts.rs)
  - [`src/nn/spiking/`](../../src/nn/spiking/)
  - [`src/core/evolution_bitwise/`](../../src/core/evolution_bitwise/)
  - [`src/core/quantum_codebook.rs`](../../src/core/quantum_codebook.rs)
  - [`src/core/quantum_tokenizer.rs`](../../src/core/quantum_tokenizer.rs)
  - [`src/nn/distiller/`](../../src/nn/distiller/)
- **Acción recomendada:** Mover los módulos experimentales detrás de un *feature flag* `experimental` en [`Cargo.toml`](../../Cargo.toml) o extraerlos a un crate separado dentro de un Cargo workspace, manteniendo el crate y binario principal centrados exclusivamente en la ruta certificada de producción (`Q4_0 + embeddings FP32`, `.gaje` v2, `.gmem`, `gaje-server`, WASM).
- **Criterio de verificación:** Compilar `gaje-cli` sin `--features experimental` sin warnings ni dependencias de código de investigación congelado, conservando 100% operativa la suite de tests de producción.

---

## Prioridad P1 — Altas (Credibilidad técnica, benchmarks y deuda en runtime)

### 3. Limpiar la terminología pseudofísica/mística en código y documentación
- **Problema observado:** Varios módulos utilizan vocabulario de física teórica o conceptos esotéricos para envolver heurísticas simples:
  - [`src/compute/sintergic.rs`](../../src/compute/sintergic.rs) invoca la *"Teoría de Transducción Sintergial de Jacobo Grinberg"* y habla de *"Aduana Dimensional"* para describir un muestreador por temperatura y filtrado con umbral sobre `ln(1 + (max - logit) / T)`.
  - [`src/compute/lagrangian.rs`](../../src/compute/lagrangian.rs) menciona ecuaciones de Euler-Lagrange y *"Símbolos de Christoffel"*, cuando `christoffel_connection` calcula `phase.sin() * curvature` y `calculate_step` aplica un paso escalado por un precondicionador diagonal.
- **Archivos afectados:** [`src/compute/sintergic.rs`](../../src/compute/sintergic.rs), [`src/compute/lagrangian.rs`](../../src/compute/lagrangian.rs), [`src/compute/prime_topology.rs`](../../src/compute/prime_topology.rs) y referencias asociadas en `docs/`.
- **Acción recomendada:** Renombrar o documentar estos componentes con descripciones matemáticas directas y estándar (p. ej., muestreo por umbral logarítmico de logits, paso precondicionado diagonalmente), separando claramente metáforas de diseño de la especificación matemática real.
- **Criterio de verificación:** Docstrings y comentarios en `src/compute/` describen con precisión las fórmulas implementadas sin afirmaciones teóricas no respaldadas por el código.

### 4. Publicar benchmarks reproducibles contra motores Q4_0 comparables
- **Problema observado:** El titular de [`README.md`](../../README.md) destaca un speedup de `14–23×` comparando **Q4_0 en Rust** contra **PyTorch FP32 en CPU** (`1.38 tok/s`), una línea base débil para cuantización de 4 bits. No se presentan mediciones directas frente a motores C++/Rust equivalentes en Q4_0 (como `llama.cpp` o `candle`).
- **Archivos afectados:** [`README.md`](../../README.md), [`docs/meta/EMPIRICAL_TRUTH_STATE.md`](../meta/EMPIRICAL_TRUTH_STATE.md), [`benchmarks/`](../../benchmarks/).
- **Acción recomendada:** Añadir un benchmark reproducible en igualdad de condiciones (mismo modelo base, misma cuantización Q4_0, mismo número de hilos y prompts) frente a `llama.cpp` y/o `candle`, reportando:
  - Prefill y decode (`tok/s`).
  - Consumo máximo de RSS.
  - Tiempo de arranque en frío (`mmap`).
  - Latencia de consulta en `.gmem`.
  - Resultados separados para `x86_64` y `aarch64` (incluyendo Android/Termux).
- **Criterio de verificación:** Script reproducible en `benchmarks/` y tabla comparativa publicada en `docs/reports/` y enlazada desde `README.md`.

### 5. Sanear deuda técnica en kernels y RAG ligero
- **Problema observado:**
  - En [`src/compute/kernels/genomic.rs`](../../src/compute/kernels/genomic.rs), la función `genomic_dot_product` fuerza la ruta escalar (`genomic_dot_product_scalar`) con el comentario de aislar inestabilidad SIMD, mezclándose con los kernels productivos Q4_0 (`genomic_dot_product_q4_0_neon`, AVX2/FMA).
  - En [`src/nn/llm/forward.rs`](../../src/nn/llm/forward.rs), `embed_text` atenúa palabras vacías mediante una lista pequeña y fija (*hardcodeada*) de *stopwords* en español e inglés.
- **Archivos afectados:** [`src/compute/kernels/genomic.rs`](../../src/compute/kernels/genomic.rs), [`src/nn/llm/forward.rs`](../../src/nn/llm/forward.rs).
- **Acción recomendada:**
  - Separar limpiamente los kernels Q4_0 certificados (NEON y AVX2/FMA) del código legado de 2 bits, con pruebas unitarias de paridad numérica entre la ruta escalar y cada ruta SIMD.
  - Sustituir o complementar la lista fija de *stopwords* en `embed_text` con ponderación configurable o basada en frecuencia/IDF por vocabulario, añadiendo pruebas en otros idiomas además de ES/EN.
- **Criterio de verificación:** Tests de equivalencia numérica escalar vs. SIMD (con tolerancia explícita) pasando en `x86_64` y `aarch64`, más tests de `embed_text` con pesos configurables.

---

## Prioridad P2 — Estrategia móvil y adopción

### 6. Corregir, documentar y validar compilación nativa sin GPU en Android/Termux (`aarch64` / NEON)
- **Problema observado:** Aunque el perfil por defecto (`native,gpu`) compila e incluso inicializa Vulkan (`Mali-G715`) en Termux sobre Pixel 9, **compilar sin GPU (`--no-default-features --features native`) está roto actualmente**: falla con **47 errores** en [`src/compute/gpu/pipeline.rs`](../../src/compute/gpu/pipeline.rs) (líneas 767–1061), porque `GpuOnlineDistiller` carece de `#[cfg(feature = "gpu")]` y referencia tipos/crates exclusivos de esa feature (`Arc`, `GpuComputePipelines`, `GLOBAL_GPU_PIPELINES`, `wgpu`, `bytemuck`). Además, los helpers `gpu_*` (líneas 683, 697, 711, 725) generan warnings de variables sin usar cuando `gpu` está desactivada.
- **Archivos afectados:** [`Cargo.toml`](../../Cargo.toml), [`src/compute/gpu/pipeline.rs`](../../src/compute/gpu/pipeline.rs), [`docs/guides/`](../../docs/guides/).
- **Acción recomendada:** Proteger `GpuOnlineDistiller` (y revisar callers) con `#[cfg(feature = "gpu")]`, silenciar/limpiar los parámetros en la rama `#[cfg(not(feature = "gpu"))]`, y validar en CI la compilación limpia tanto con `native,gpu` como con `--no-default-features --features native`, midiendo además el rendimiento de `genomic_dot_product_q4_0_neon` en `--release`.
- **Criterio de verificación:** Compilación exitosa de `gaje-cli` en Termux (`aarch64`) con `--no-default-features --features native` y ejecución de `cargo test --lib --no-default-features --features native` sin errores ni warnings.

### 7. Evaluar estrategia de licencia (`AGPL-3.0-only`)
- **Problema observado:** El proyecto utiliza licencia `AGPL-3.0-only` ([`Cargo.toml`](../../Cargo.toml), [`LICENSE`](../../LICENSE)), lo que restringe su adopción en aplicaciones móviles comerciales o servicios SaaS cerrados.
- **Archivos afectados:** [`Cargo.toml`](../../Cargo.toml), [`LICENSE`](../../LICENSE), [`README.md`](../../README.md).
- **Acción recomendada:** Confirmar explícitamente si el copyleft estricto es una decisión de proyecto inamovible o evaluar un esquema de doble licencia / separación del runtime núcleo (MIT/Apache-2.0) frente a herramientas de servidor si se busca mayor adopción externa.
- **Criterio de verificación:** Decisión documentada en `docs/meta/` o sección de gobernanza de `README.md`.

---

## Resultados Empíricos en Pixel 9 (Termux `aarch64`)

Pruebas ejecutadas directamente en Termux sobre **Google Pixel 9** (`Linux localhost 6.1.162-android14... aarch64 Android`) con `CARGO_BUILD_JOBS=2`:

- **Toolchain instalada (`pkg`):** `rustc 1.100.1`, `cargo 1.100.1`, `clang 21.1.8` (`Target: aarch64-unknown-linux-android24`), `pkg-config 0.29.2-3`, `make 4.4.1-1`, `binutils 2.47`.
- **`cargo test --lib --no-default-features --features native`:** ❌ **Falló al compilar** (código de salida `101`) con **47 errores** y **15 warnings** (1 de manifiesto + 14 de librería), todos concentrados en [`src/compute/gpu/pipeline.rs`](../../src/compute/gpu/pipeline.rs) por falta de `#[cfg(feature = "gpu")]` en `GpuOnlineDistiller` y variables sin usar en los helpers `gpu_*`.
- **`cargo test --lib` (features por defecto `native,gpu`):** ✅ **Pasó** — `78 passed; 0 failed; 7 ignored` (los 7 ignorados son pruebas lentas marcadas como `ignored`). Compiló sin warnings de Rust en el código fuente, aunque `Cargo.toml` emitió **1 warning de manifiesto** en Rust `1.100.1`: `package.homepage` redundante con `package.repository` (`cargo::redundant_homepage`, frente a la afirmación de *"0 warnings"* en [`EMPIRICAL_TRUTH_STATE.md`](../meta/EMPIRICAL_TRUTH_STATE.md)).
- **`cargo test --test cli_standalone_test` (features por defecto):** ✅ **Pasó** — `4 passed; 0 failed; 0 ignored` (`0.59s`; nota: `test_cli_models_listing` y `test_cli_benchmark_suite` omiten la carga real si no existen archivos descargados en `models/`).
- **`cargo run --bin gaje-cli -- doctor` (perfil `dev` sin optimizar):** ✅ **Ejecutado con éxito**:
  - Sistema detectado: `android-aarch64`, **8 hilos lógicos**.
  - SIMD: **ARM NEON soportado** (`🟢 Soportado`).
  - GPU (`wgpu` / Vulkan): inicializó adaptador **`Mali-G715 (Vulkan)`**.
  - Ancho de banda de memoria medido en build `dev`: `0.15 GB/s` (no comparable a `--release`).

---

## Checklist rápido

- [ ] Reconciliar cifras de `tok/s`, versiones y catálogo `7B` vs límite `0.1B–3B` en `README.md` y `EMPIRICAL_TRUTH_STATE.md`.
- [ ] Aislar módulos experimentales bajo `--features experimental` o crate independiente.
- [ ] Reescribir docstrings/nombres pseudofísicos con terminología matemática estándar.
- [ ] Añadir benchmarks reproducibles frente a `llama.cpp` / `candle` en Q4_0 (`x86_64` y `aarch64`).
- [ ] Separar kernels Q4_0 SIMD del legado 2-bit con tests de paridad escalar vs SIMD.
- [ ] Generalizar ponderación de tokens en `embed_text` (sin lista fija mínima ES/EN).
- [ ] Corregir `#[cfg(feature = "gpu")]` en `src/compute/gpu/pipeline.rs` para arreglar `--no-default-features --features native` y eliminar `package.homepage` redundante en `Cargo.toml` (compilación por defecto `native,gpu` ya verificada en Pixel 9).
- [ ] Definir y documentar postura final sobre licenciamiento (`AGPL-3.0-only` vs dual/modular).
