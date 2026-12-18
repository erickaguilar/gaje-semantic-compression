# Reporte Detallado de Mejoras y Comparativa de Ramas (`develop` vs `android`)

> **Base empírica:** Este reporte combina la inspección directa del código fuente en la rama `develop` (`43a56e8`) con pruebas reales compiladas y ejecutadas en **Termux (`aarch64-linux-android24`) sobre un Google Pixel 9** (`rustc 1.100.1`, `cargo 1.100.1`, `clang 21.1.8`, `Mali-G715 Vulkan`, 8 núcleos CPU).

---

## 1. Resumen Ejecutivo de Pruebas Empíricas (`develop`, Pixel 9)

| Prueba / Comando | Resultado | Detalle Observado |
|---|---|---|
| `cargo build --release --bin gaje-cli` | ✅ Éxito | Compiló en `14m 17s` (`CARGO_BUILD_JOBS=2`), 0 warnings en código Rust, 1 warning de manifiesto en `Cargo.toml:9`. |
| `./target/release/gaje-cli doctor` | ✅ Éxito | Detectó `android-aarch64`, 8 hilos, **ARM NEON**, GPU **`Mali-G715 (Vulkan)`** y `11.93 GB/s` de ancho de banda. |
| `cargo test --lib` (default `native,gpu`) | ✅ Pasó | `80 passed; 0 failed; 7 ignored` (`0.44s`). |
| `cargo test --test cli_standalone_test` | ✅ Pasó | `4 passed; 0 failed` (`0.70s`). |
| `cargo test --test test_mcp_server` | ✅ Pasó | `6 passed; 0 failed` (`0.33s`). |
| `cargo test --test test_memory_station_endpoints` | ✅ Pasó | `6 passed; 0 failed` (`0.07s`). |
| `cargo test --test test_gpu_integration` | ✅ Pasó | `3 passed; 0 failed` ejecutando shaders WGSL reales sobre **`Mali-G715 (Vulkan)`**. |
| `test_agentic_swarm`, `test_bf2_complex_phase`, `test_gemma_support`, `test_mla_moe_support` | ✅ Pasaron | `5/5`, `5/5`, `4/4` y `3/3` respectivamente. |
| `cargo test --lib --no-default-features --features native` | ❌ Falló | **47 errores** y 15 warnings en `src/compute/gpu/pipeline.rs` por falta de `#[cfg(feature = "gpu")]`. |
| `cargo test --test test_island_isolation` | ❌ Falló | `3 passed; 1 failed` (`test_kwta_lateral_inhibition_prunes_subdominant_memories` en línea 122). |
| `gaje-cli pull pico` | ❌ Error 404 | `gaje_pico_135m.flat` no existe en `eaguilar/gaje-models` (solo existen `max.gaje` y `max_512_pro.gaje`). |
| `gaje-cli pull max` + inferencia `max.gaje` (`Q2_0`) | ⚠️ Colapsado | Descarga a `7.05 MB/s` y carga en `11.83 ms`, pero genera texto colapsado (`"de es, es y es..."`) aunque `audit` lo aprueba y `benchmark` marca `0%` degeneración. |
| `export-flat` de `SmolLM2-135M-Instruct-Q4_0.gguf` | ❌ Falló | `Unsupported tensor type: Q4_1`. |
| `export-flat` + inferencia de `SmolLM2-135M-Instruct-Q8_0.gguf` | ⚠️ Fallo semántico y peso | Exportó en `~4.7 s`, pero generó un `.gaje` de **`389.42 MB`** (vs `138.1 MB` origen) y alucinó respuestas fuera de tema a `5.78 tok/s`. |

---

## 2. Comparativa de Ramas: `origin/develop` vs `origin/android`

- **`origin/android`:** commit `44365a7` (`2026-08-24`) — *chore(submodule): update web_ui to 6703caf*.
- **`origin/develop`:** commit `43a56e8` (`2026-10-05`) — *docs(research): transferir lecciones Q4_0 a born y fijar protocolo de crianza*.
- **Diferencia de historial (`git rev-list --left-right --count origin/android...origin/develop`):**
  - **Commits únicos en `android`:** **`0`** (todo lo que existía en `android` ya forma parte de la historia de `develop`).
  - **Commits únicos en `develop`:** **`222`** commits por delante.
  - **Cambios en código (`src/`, `Cargo.toml`, `.cargo/`):** `101` archivos modificados (`+15,012 / -2,764` líneas).

### Qué eliminó `develop` respecto a `android`
- Eliminó el antiguo esquema de carga y almacenamiento basado en base de datos heredada (`src/core/db.rs`, `src/io/db_loader/`, `src/io/smg1.rs`, `src/nn/linear/database.rs`, archivo temporal `src/compute/kernels.rs_tmp`).
- Consolidó `src/io/gguf_loader/` dentro de `src/io/gguf/loader/` y renombró `sampler.rs` a `sintergic.rs`.

### Qué agregó `develop` que NO existe en `android`
- **Servidor HTTP nativo, MCP y Memory Station:** `src/server/` completo (`mod.rs`, `api.rs`, `mcp.rs`, `streaming.rs`, `static_files.rs`) + pruebas E2E (`tests/test_mcp_server.rs`, `tests/test_memory_station_endpoints.rs`).
- **CLI unificado moderno y herramientas nativas:** `src/cli/` (`models.rs`, `tools.rs`), descargador multi-stream (`src/io/downloader.rs`), diagnóstico de hardware (`src/compute/doctor.rs`), REPL (`src/nn/repl.rs`).
- **Arquitecturas y cuantización nuevas:** soporte MoE/MLA (`src/nn/moe.rs`), mutación adaptativa (`src/io/adaptive.rs`), micro-kernel `bf2.rs`, shaders WGSL adicionales (`batched_gemv_q2.wgsl`, `batched_gemv_q4_0.wgsl`, `kl_divergence.wgsl`, `ste_q2_backward.wgsl`), `GTOK` v2, whitening `.mu.bin` y `entropy_gap_threshold` en `island.rs`.
- **Conclusión sobre ramas:** **La rama `android` está obsoleta (~6 semanas atrás de `develop` y sin código exclusivo).** Para cualquier desarrollo o prueba en Android/Termux debe usarse **`develop`**.

---

## 3. Catálogo Detallado de Mejoras

### Bloque A — P0: Fidelidad de Inferencia, Conversión GGUF y Tamaño `.gaje`

#### 1. Corregir la duplicación de *tied weights* y el formato 4-bit en `export-flat`
- **Evidencia:** [`SmolLM2-135M-Instruct-Q8_0.gguf`](../../models/source/SmolLM2-135M-Instruct-Q8_0.gguf) (`138.1 MB`) produjo un archivo `.gaje` de **`389.42 MB`** (y frente a un `Q4_0.gguf` de `88 MB`, es **4.4× más grande**).
- **Causa raíz en el código:**
  1. En [`src/io/gguf/loader/load.rs#L194-L214`](../../src/io/gguf/loader/load.rs), cuando el modelo origen usa *tied weights* (`output.weight` ausente, como en SmolLM2 y Qwen2-0.5B) y no se pasa `--lm-head-quant`, el cargador ejecuta `embd_dna.clone()`, serializando dos copias completas de `49152 × 576 × 4 bytes` (~113 MB cada una = ~226 MB solo entre `token_embd` y `lm_head`).
  2. En [`src/io/gguf/loader/tensors.rs#L114`](../../src/io/gguf/loader/tensors.rs), para `bit_depth == 4` se llama a `genomize_4bit_core` (formato heredado con tabla de centroides) en lugar de empaquetar directamente en bloques compactos [`Q4_0Block`](../../src/io/header/blocks.rs#L9-L13) (`18 bytes` por cada 32 pesos = `4.5 bits/peso`) cuando `anchors == 0.0`.
  3. Además, [`src/io/flat_writer.rs#L100-L110`](../../src/io/flat_writer.rs) alinea por separado `dna`, `centroids`, `anchors` y `bias`.
- **Acción recomendada:**
  - Añadir un flag o referencia `tied_embeddings` en la cabecera `FlatHeaderV2` para evitar duplicar físicamente `token_embd` y `lm_head` cuando comparten pesos.
  - Hacer que `export-flat` en modo `Q4_0` escriba bloques `Q4_0Block` puros (o `Q8_0` opcional solo en `lm_head`, sin `centroids` cuando `anchor_threshold == 0.0`) y verificar que un 135M en `.gaje` quede cerca de ~95–120 MB (o ~140 MB con embeddings FP32 compartidos).

#### 2. Depurar el fallo de coherencia semántica en modelos exportados desde GGUF
- **Evidencia:** Con `smollm2_135m.gaje` (`temperature = 0.2`), tanto `--prompt` como `chat --prompt` fallaron preguntas básicas (`"What is the capital of France?"` → *"The cat is a creature of the night..."* / *"I'm glad you're enjoying the food..."*) y en `benchmark` respondieron texto sin relación (*"You are a 2018-04-23T09:57:56.242Z"*, *"You are a 12-year-old boy..."*).
- **Sospechosos técnicos a auditar:**
  - Posible discrepancia de orden de dimensiones (`out_features` vs `in_features`) o signo/escala en [`dequantize_q8_0_core`](../../src/compute/math.rs) y en [`genomize_4bit_core`](../../src/compute/math.rs).
  - Permutación Q/K en [`unpermute_f32`](../../src/io/gguf/loader/tensors.rs#L144-L166) aplicada a arquitectura `SmolLM` (`n_head = 9`, `n_head_kv = 3`, `head_dim = 64`): verificar si SmolLM2 GGUF usa estilo Llama intercalado o estilo HuggingFace no intercalado (`unpermute_weights` en `src/io/config.rs`).
  - Extracción del vocabulario/merges `GTOK` desde GGUF y formato `ChatML` aplicado al prompt en `gaje-cli`.
- **Criterio de verificación:** Añadir un test automático de paridad numérica (`export-flat` desde `SmolLM2-135M-Instruct` GGUF → comparación de logits Top-1 y Cosine Similarity ≥ `0.95` contra logits de referencia en PyTorch/llama.cpp, más respuesta correcta a *"Paris"* y *"100°C"*).

#### 3. Ampliar soporte de tipos de tensores GGUF
- **Evidencia:** `export-flat` rechazó `SmolLM2-135M-Instruct-Q4_0.gguf` (de `bartowski`, estándar `llama.cpp`) con `Unsupported tensor type: Q4_1`.
- **Causa raíz:** [`src/io/gguf/loader/tensors.rs#L65-L95`](../../src/io/gguf/loader/tensors.rs) solo decodifica `F32`, `F16`, `Q8_0`, `Q4_0` y `Q6_K`.
- **Acción recomendada:** Implementar dequantización para `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K` y `Q5_K` (muy frecuentes en GGUFs reales para capas `attn_v` u `output.weight`), o emitir un mensaje claro indicando exactamente qué tensor falló y qué tipos se soportan.

---

### Bloque B — P0/P1: Compilación, Regresiones en Tests y Fiabilidad de Auditoría

#### 4. Reparar compilación sin GPU (`--no-default-features --features native`) y warnings
- **Evidencia:** Falló con **47 errores** y **15 warnings** en Pixel 9.
- **Causa raíz:**
  - [`src/compute/gpu/pipeline.rs#L767-L1061`](../../src/compute/gpu/pipeline.rs): `GpuOnlineDistiller` y su `impl` carecen de `#[cfg(feature = "gpu")]`.
  - [`src/compute/gpu/pipeline.rs#L683,697,711,725`](../../src/compute/gpu/pipeline.rs): parámetros sin prefijo `_` en los stubs `#[cfg(not(feature = "gpu"))]`.
  - [`Cargo.toml#L9`](../../Cargo.toml#L9): `homepage` idéntica a `repository` genera `cargo::redundant_homepage` en Rust `1.100.1`.
- **Acción recomendada:** Añadir `#[cfg(feature = "gpu")]` a `GpuOnlineDistiller` (y revisar callers), limpiar los stubs CPU y eliminar `homepage` redundante en `Cargo.toml`. Integrar una matriz en CI que compile al menos: `--no-default-features --features native`, default (`native,gpu`), y `--no-default-features --features wasm`.

#### 5. Corregir la regresión en `tests/test_island_isolation.rs`
- **Evidencia:** `test_kwta_lateral_inhibition_prunes_subdominant_memories` falló en [`tests/test_island_isolation.rs#L122`](../../tests/test_island_isolation.rs#L122).
- **Causa raíz exacta:** El test define dos similitudes cercanas (`0.96` y `0.90`) esperando que K-WTA retenga ambas (`0.90 >= 0.90 * 0.96`). Sin embargo, en [`src/compute/island.rs#L416-L421`](../../src/compute/island.rs#L416-L421) se añadió posteriormente el *Entropy Gap Gating* (`delta_top = 0.96 - 0.90 = 0.06 < 0.12`), que aborta la inyección antes de llegar a K-WTA y devuelve el prompt sin contexto.
- **Acción recomendada:** Decidir el comportamiento esperado (si el test debe usar un gap `>= 0.12` respecto al tercer candidato o configurar `entropy_gap_threshold` en ese test para aislar K-WTA) y ejecutar **todos** los binarios de `tests/` en CI (no solo `--lib` y `cli_standalone_test`).

#### 6. Eliminar texto hardcodeado en `audit` y arreglar detección de degeneración en `benchmark`
- **Evidencia:**
  - [`src/cli/tools.rs#L692-L699`](../../src/cli/tools.rs#L692-L699): `gaje-cli audit` imprime literalmente `"Alta homogeneidad y dispersión balanceada"`, `"Modo Puro Q4_0 Zero-Drift"` y `"🏆 Veredicto: El modelo cumple todos los estándares de producción de GAJE."` **sin calcular ninguna métrica de entropía ni comprobar si el formato es `Q2_0` o `Q4_0`**. Así aprobó a `max.gaje` (`Q2_0`), que luego generó puro galimatías.
  - `gaje-cli benchmark` reportó **`Degeneración: 0.0%`** sobre `"de es, es y es de es de es de"` (`max.gaje`) y sobre líneas idénticas repetidas en `smollm2_135m.gaje`.
- **Acción recomendada:**
  - Calcular entropía real de distribución de pesos/nibbles y mostrar el formato real (`Q2_0`, `Q4_0`, `Q8_0`) en `audit`, marcando explícitamente `Q2_0` como experimental / no apto para producción.
  - Corregir el detector de degeneración en `benchmark` midiendo repetición de n-gramas (2-gram, 3-gram, 4-gram) y colapso de tokens únicos (`distinct-1` / `distinct-2`), fallando cuando haya bucles obvios.

---

### Bloque C — P1: Distribución, Documentación y Benchmarks Honestos

#### 7. Reparar catálogo de Hugging Face (`eaguilar/gaje-models`) y `gaje-cli pull`
- **Evidencia:** `gaje-cli pull pico` (comando del Quick Start en `README.md`) devuelve HTTP 404. El repositorio `eaguilar/gaje-models` solo contiene `max.gaje` y `max_512_pro.gaje` (ambos ausentes de la tabla del README), mientras que [`src/io/downloader.rs#L67-L96`](../../src/io/downloader.rs#L67-L96) apunta a nombres `.flat` inexistentes.
- **Acción recomendada:** Publicar modelos Q4_0 funcionales y verificados en Hugging Face (`pico`, `nano`, `prime`), unificar la extensión a `.gaje` en `downloader.rs` (con alias retrocompatibles) y agregar un check automático en CI que valide las URLs `HEAD` del catálogo.

#### 8. Sincronizar versiones, métricas y añadir benchmarks frente a `llama.cpp`
- **Evidencia:**
  - [`Cargo.toml#L3`](../../Cargo.toml#L3) dice `1.7.4`, [`src/bin/gaje-cli.rs#L16`](../../src/bin/gaje-cli.rs#L16) imprime `1.7.0-alpha`, y [`README.md`](../../README.md) mezcla `v1.7.4-alpha`, `v1.7.0-alpha` y `v1.7.2-alpha`.
  - El benchmark titular del README compara Q4_0 en Rust contra **PyTorch FP32 en CPU** (`1.38 tok/s`), y los documentos difieren en cifras (p. ej. Qwen2.5 1.5B a `11.31–12.13` vs `4.79 tok/s`).
- **Acción recomendada:** Usar `env!("CARGO_PKG_VERSION")` en `gaje-cli.rs`, reconciliar las tablas de `README.md` y `EMPIRICAL_TRUTH_STATE.md`, y añadir un benchmark reproducible frente a `llama.cpp` en `Q4_0` tanto en `x86_64` como en `aarch64` (Pixel 9 / Termux).

---

### Bloque D — P1/P2: Limpieza Arquitectónica, Rendimiento ARM64/Vulkan y Gobernanza

#### 9. Aislar módulos experimentales y limpiar terminología pseudofísica
- **Evidencia:** En `src/` conviven módulos productivos con experimentación congelada o heurísticas simples envueltas en lenguaje pseudofísico (`src/compute/sintergic.rs`, `src/compute/lagrangian.rs`, `src/compute/prime_topology.rs`, `src/compute/symplectic.rs`, `src/compute/gaussian_beam.rs`, `src/compute/mcts.rs`, `src/compute/bf2.rs`, `src/nn/spiking/`, `src/core/evolution_bitwise/`, `src/core/quantum_*`, `src/nn/distiller/`).
- **Acción recomendada:** Mover todo lo experimental detrás de `--features experimental` o a un crate separado en workspace, y documentar las heurísticas con terminología matemática estándar (muestreo por umbral logarítmico, paso precondicionado, etc.).

#### 10. Optimizar rendimiento en ARM64/NEON y exponer `--gpu-layers` en `gaje-cli`
- **Evidencia:** En el Pixel 9 (`Mali-G715 Vulkan` + 8 hilos ARM64 NEON), `SmolLM2-135M` rindió **`5.78 tok/s`** en CPU y `test_gpu_integration` demostró que el offload a VRAM en la `Mali-G715` ya funciona, pero `gaje-cli` no aprovecha ni expone de forma clara `--gpu-layers` en sus comandos principales de chat/benchmark y las proyecciones grandes sufren de ancho de banda si `lm_head` está en FP32 o si el kernel no usa `dotprod`/`i8mm` en ARMv8.2+.
- **Acción recomendada:**
  - Verificar en [`src/compute/kernels/genomic.rs#L589-L670`](../../src/compute/kernels/genomic.rs#L589-L670) la paralelización por filas (`rayon`) y perfilar `lm_head` vs cuerpo en Pixel 9; evaluar intrinsics `aarch64` `sdot`/`udot` (`dotprod`) cuando estén disponibles.
  - Exponer `--gpu-layers` en `gaje-cli chat`, `serve` y `benchmark` para validar en números reales si la `Mali-G715 (Vulkan)` acelera o empeora el prefill/decode en móvil.

#### 11. Mejorar `embed_text` (RAG), limpiar ramas y revisar estrategia de licencia
- **Evidencia:** [`src/nn/llm/forward.rs#L40-L47`](../../src/nn/llm/forward.rs#L40-L47) usa una lista mínima fija de *stopwords* (solo ES/EN); el repositorio conserva ~15 ramas remotas antiguas (incluyendo `android`, `linux`, `windows`, `develop-local`, etc.); y `AGPL-3.0-only` limita la adopción en apps móviles propietarias.
- **Acción recomendada:** Hacer configurable/basada en frecuencia la ponderación de tokens en `embed_text`; archivar/limpiar ramas fusionadas o superadas (`android`, etc.); y documentar si el copyleft estricto de `AGPL-3.0-only` es definitivo o si se separa un crate núcleo permisivo.

---

## 4. Plan de Ejecución Sugerido (Por Fases)

1. **Fase 1 — Higiene inmediata (1–2 días):**
   - Corregir `#[cfg(feature = "gpu")]` en `pipeline.rs` y `homepage` en `Cargo.toml`.
   - Resolver `test_island_isolation.rs:122` y poner `env!("CARGO_PKG_VERSION")` en `gaje-cli.rs`.
   - Eliminar el veredicto hardcodeado de `audit` y arreglar el detector de loops en `benchmark`.
2. **Fase 2 — Conversión GGUF y fidelidad Q4_0 real (3–5 días):**
   - Arreglar *tied weights* y empaquetado `Q4_0Block` puro en `export-flat` (bajar `SmolLM2-135M` de `389 MB` a ~`100 MB`).
   - Depurar la causa de la incoherencia en `SmolLM2-135M` exportado (paridad de logits y ChatML) y añadir soporte `Q4_1` / `Q5_0` / `Q4_K` en `gguf/loader/tensors.rs`.
   - Publicar al menos 1–2 modelos `.gaje` Q4_0 funcionales verificados en `eaguilar/gaje-models` y arreglar `gaje-cli pull`.
3. **Fase 3 — Rendimiento ARM64 / Vulkan y Benchmark honesto (3–5 días):**
   - Medir `SmolLM2-135M` y `Qwen2.5-0.5B/1.5B` en Pixel 9 vs `llama.cpp` (`Q4_0`), optimizando `lm_head` y evaluando `--gpu-layers` en `Mali-G715`.
4. **Fase 4 — Modularización y limpieza de arquitectura:**
   - Aislar módulos experimentales bajo `--features experimental`, limpiar terminología pseudofísica y archivar ramas obsoletas (`android`, etc.).
