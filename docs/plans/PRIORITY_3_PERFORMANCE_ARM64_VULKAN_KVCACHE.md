# Prioridad 3 — Rendimiento de Próxima Generación: ARM64 (`i8mm`/Repacking), Prefill Batched, KV-Cache y GPU Vulkan

**Estado:** Implementado y Verificado Empíricamente en Pixel 9 (`aarch64-android`, post-Prioridad 2 `513432c`)  
**Prioridad:** P1 / P2 — Eficiencia de cómputo, latencia TTFT y aceleración heterogénea real  
**Prerrequisito:** Prioridad 1 (paridad numérica certificada antes de introducir nuevos layouts SIMD/GPU)  
**Objetivo:** Reducir drásticamente la brecha de throughput frente a `llama.cpp` en CPU ARM64 (`Pixel 9`) y `x86_64`, multiplicar la velocidad de prefill con procesamiento por lotes y *Prefix Caching*, bajar el consumo de memoria en contextos largos mediante KV-Cache cuantizado y lograr aceleración real cuantizada (`Q4_0`/`Q8_0`/`I2_S`) en GPU Vulkan (`wgpu`).

> **Resultados Empíricos Medidos en Google Pixel 9 (`aarch64-android`, `SmolLM2-135M Q4_0`, 4 hilos):**
> - **Decode CPU (`--profile`, 4T):** subió de **`29.4 tok/s`** (baseline `f8d16da`) a **`56.1 tok/s`** (`17.81 ms/tok` en `KV F32`) y **`52.5 tok/s`** (`19.04 ms/tok` en `KV Q8_0`, casi **2× speedup** sobre `mmap` zero-copy sin weight repacking en RAM).
> - **Peak RSS:** **`111.7–113.3 MiB`** (aún menor que el baseline de `149.8 MiB`, preservando la ventaja de memoria zero-copy).
> - **KV-Cache Cuantizado (`F32` por defecto exacto/rápido; opt-in `--kv-quant q8_0` / `f16`):** `F32` con NEON logra **`56.1 tok/s`** y preserva 100% la paridad factual (`test_logit_parity`), mientras `--kv-quant q8_0` reduce la memoria KV **3.88×** (`649.7 KiB` vs `2520.0 KiB`) a `52.5 tok/s` y `--kv-quant f16` la reduce **2×** (se detectó empíricamente vía `--profile` que `f16` software costaba `14.6 ms/tok` en ARM64 y que `q8_0` en 135M puede alterar un token límite, validando `F32` como default y `q8_0`/`f16` como opt-in para contextos largos).
> - **Prefix Caching (LCP) + Batched Prefill:** Turno 2 (`reutilizados=24, evaluados=4`) cayó de `664–677 ms` a **`90.86–98.55 ms`** (**6.9×–7.3× reducción de TTFT**).
> - **Kernels ARM64 Zero-Copy:** Micro-kernels multi-fila (4 filas simultáneas) para `Q4_0` (eliminando `vzip` mediante `qs_even`/`qs_odd`), `Q8_0` (`lm_head` bajó a `2.44 ms/tok`), y LUT NEON (`vqtbl1q_s8` + `vdotq_s32`) de 4 filas para BitNet `I2_S`.
> - **GPU Vulkan `Q4_0`:** Nuevo shader `src/compute/gpu/shaders/gemv_q4_0.wgsl` con reducción en shared memory + `gpu_gemv_q4_0` cacheado en VRAM (`cargo check --lib` con `native,gpu` pasa con 0 warnings).
> - **Diagnóstico y Gestión Térmica:** `gaje-cli doctor` reporta `dotprod`, `i8mm`, `avx512vnni` y zonas térmicas (`/sys/class/thermal`); `gaje-cli benchmark --profile --kv-quant <q8_0|f16|f32>` desglosa porcentajes por etapa; `InferenceSlot` listo en `power.rs`.
> - **Tests:** `cargo test --lib` (**81 passed**), `tests/test_perf_and_kvcache.rs` (**3/3 passed**), **0 warnings**.

---

## 1. Línea Base Empírica Actual

Según [`docs/reports/BENCHMARK_Q4_VS_LLAMACPP.md`](../reports/BENCHMARK_Q4_VS_LLAMACPP.md) y [`docs/reports/PIXEL9_ARM64_PLAN3_BENCHMARK.md`](../reports/PIXEL9_ARM64_PLAN3_BENCHMARK.md) sobre **Google Pixel 9** (`aarch64-android`, `asimddp`/`dotprod` + `i8mm`, GPU `Mali-G715 Vulkan`, modelo `SmolLM2-135M Q4_0`):

| Dimensión | Estado Actual en GAJE | Referencia `llama.cpp` (`Q4_0`) | Brecha / Cuello de Botella |
|---|---|---|---|
| **Decode CPU (1T / 4T)** | `21.7 / 29.4 tok/s` | `156.8 / 137.3 tok/s` (`209.1` en `llama-bench`) | **5×–7×** por ausencia de *weight repacking* y `i8mm` |
| **Prefill (`pp16` / prompts largos)** | Token-a-token secuencial | `604–835 tok/s` (batched GEMM) | Cada token de prefill recorre todos los pesos por separado |
| **Peak RSS** | **`~149 MiB`** | `391.9 MiB` (`llama-cli`) / `207 MiB` (`llama-bench`) | **Ventaja GAJE (`2.6×` menos RAM)** — debe preservarse |
| **Carga `mmap`** | **`~12 ms`** | — | **Ventaja GAJE** — debe preservarse |
| **GPU Vulkan (`--gpu-layers`)** | Solo descarga `GenomicF32` (más lento en `Q4_0`) | — | Sin GEMV/GEMM cuantizado residente en VRAM |

---

## 2. Alcance Extendido y Líneas de Mejora

### 2.1 Kernels ARMv8.6-A `i8mm` (`vmmlaq_s32`) y *Weight Repacking* Orientado a Caché
- **Archivos objetivo:** [`src/compute/kernels/genomic.rs`](../../src/compute/kernels/genomic.rs), [`src/nn/linear/storage.rs`](../../src/nn/linear/storage.rs), [`src/nn/linear/forward.rs`](../../src/nn/linear/forward.rs), [`src/compute/doctor.rs`](../../src/compute/doctor.rs).
- **Por qué hoy se pierde rendimiento:**
  - Leer `Q4_0Block` fila por fila en orden lineal genera desempaquetado repetitivo por bloque y desaprovecha el ancho de registros vectoriales y la localidad L1/L2 en multiplicaciones matriz-vector (`GEMV`) y matriz-matriz (`GEMM`).
  - El Pixel 9 (y los SoCs ARM modernos Cortex-X4/A720/A520, Apple Silicon M2+, Graviton3+) soporta `i8mm` (`SMMLA` / `vmmlaq_s32`), que ejecuta multiplicaciones de bloques `2×8 × 8×2` en INT8 en una sola instrucción.
- **Diseño técnico:**
  1. **Detección runtime en `doctor.rs` y despacho SIMD:** Detectar explícitamente `i8mm` y `dotprod` (`aarch64`), y `avx512vnni` / `avx2` (`x86_64`), reportándolos en `gaje-cli doctor`.
  2. **Micro-kernel multi-fila (`4` u `8` filas simultáneas por pasada sobre el vector de entrada `Q8InputBlock`):**
     - Incluso **sin duplicar el archivo en RAM** (preservando el zero-copy `mmap`!), procesar 4 filas de salida a la vez amortiza la carga del vector de entrada `Q8InputBlock` en registros NEON (`4×` menos tráfico L1 de activaciones y mayor paralelismo de instrucciones ILP).
  3. **Modo opcional de *Weight Repacking* en bloque (`--repack` / layout `Q4_0_4x8` en `.gaje` v2.1):**
     - Opción 1 (cero RAM extra, `mmap` puro): soportar un subformato empaquetado por tiles de 4×8 bloques directamente en `export-flat --layout packed-4x8`, manteniendo arranque en `~12 ms` y Peak RSS mínimo.
     - Opción 2 (on-load): repacking opcional en memoria para máquinas con RAM sobrante (`--repack-ram`).
  4. **Optimización específica para `I2_S` (BitNet b1.58):** Implementar kernel de tablas de búsqueda (*LUT-based* / `vqtbl1q_s8` en NEON y `vpshufb` en AVX2, estilo T-MAC / `bitnet.cpp`) que agrupa 4 trits por búsqueda de tabla en lugar de desempaquetar trit a trit, buscando subir `I2_S` de `8.8 tok/s` a `> 40–60 tok/s` en ARM64.

### 2.2 Prefill por Lotes (*Batched GEMM*)
- **Archivos objetivo:** [`src/nn/llm/forward.rs`](../../src/nn/llm/forward.rs), [`src/nn/block/forward.rs`](../../src/nn/block/forward.rs), [`src/nn/linear/forward.rs`](../../src/nn/linear/forward.rs), [`src/nn/attention.rs`](../../src/nn/attention.rs).
- **Mejora:**
  - Introducir `forward_batch(&mut self, xs: &[Vec<f32>], start_pos: usize)` (o slice plano `[batch_tokens * dim]`) en `GenomicLinear` y `RustGenomicBlock`.
  - Durante el prefill de un prompt de $P$ tokens (p. ej. $P = 32..512$ con contexto `.gmem`), procesar chunks de `B = 8` o `16` tokens simultáneamente reutilizando cada fila de pesos `Q4_0` una sola vez para los `B` tokens (el salto clásico de *memory-bandwidth bound* a *compute bound*, donde `vmmlaq_s32` / `i8mm` brilla).
  - Aplicar máscara causal triangular en `attention_batch` y escribir el bloque entero de claves/valores en el KV-Cache.
  - **Impacto esperado:** Reducción de **3× a 8× en TTFT** (*Time To First Token*) en prompts largos y en sesiones con memoria `.gmem` inyectada.

### 2.3 KV-Cache Cuantizado (`FP16` / `Q8_0`) y *Prefix Caching*
- **Archivos objetivo:** [`src/compute/kv_cache.rs`](../../src/compute/kv_cache.rs), [`src/nn/attention.rs`](../../src/nn/attention.rs), [`src/nn/llm/mod.rs`](../../src/nn/llm/mod.rs).
- **Mejoras concretas:**
  1. **Almacenamiento `FP16` (por defecto) y `Q8_0` (opcional `--kv-quant q8_0`):**
     - Reduce la memoria del KV-Cache **2× (`FP16`) a 3.7× (`Q8_0`)** y disminuye el ancho de banda de memoria durante el decode en secuencias largas (`1024–8192` tokens).
     - Mantener los acumuladores del producto escalar $Q \cdot K^T$ y Softmax en `f32` para evitar pérdida de precisión numérica.
  2. **Prefix Caching (Reutilización de KV entre turnos):**
     - Guardar el vector de `token_ids` ya evaluados en el KV-Cache activo.
     - Al llegar un nuevo turno (o consulta repetida con el mismo *system prompt*), calcular el **prefijo común más largo (`LCP`)**, truncar el KV-Cache a `LCP` y ejecutar prefill **únicamente sobre los tokens nuevos** (`tokens[LCP..]`).
     - En chat multi-turno y en `gaje-cli serve`, esto elimina casi por completo el tiempo de espera del historial previo.

### 2.4 Aceleración Real Cuantizada en GPU Vulkan (`wgpu`)
- **Archivos objetivo:** [`src/compute/gpu/pipeline.rs`](../../src/compute/gpu/pipeline.rs), [`src/compute/gpu/scheduler.rs`](../../src/compute/gpu/scheduler.rs), [`src/compute/gpu/shaders/`](../../src/compute/gpu/shaders/), [`src/nn/linear/storage.rs`](../../src/nn/linear/storage.rs).
- **Brechas actuales a cerrar:**
  1. **Offload de pesos cuantizados (`Q4_0`, `Q8_0`, `I2_S`):** Hoy `offload_to_gpu` solo sube capas `GenomicF32`. Extenderlo para subir directamente los buffers empaquetados `Q4_0Block` / `Q8_0Block` a VRAM (4×–8× menos VRAM y ancho de banda GPU).
  2. **Pipeline residente en VRAM por bloque (sin ping-pong CPU↔GPU):**
     - Actualmente cada proyección lineal individual que copia entrada CPU→GPU y lee salida GPU→CPU paga una latencia de sincronización que anula la ganancia en decode móvil.
     - Encadenar en un único `CommandEncoder` por capa descargada: `rms_norm.wgsl` → `qkv_gemv_q4_0.wgsl` → `rope.wgsl` → atención → `o_proj` → residual → `ffn_gate_up_swiglu_q4_0.wgsl` → `ffn_down` → residual, transfiriendo solo al entrar y salir de la cadena de capas GPU.
  3. **Shaders dedicados para prefill (`GEMM Q4_0` tiled) y decode (`GEMV Q4_0` con reducción en shared memory):**
     - Validar empíricamente en `Mali-G715` (Pixel 9) y GPU desktop (`AMD/NVIDIA/Intel Vulkan`) con una matriz de paridad numérica (`CosSim >= 0.999` vs CPU) y decidir el punto de equilibrio donde `--gpu-layers` acelera realmente (típicamente prefill largo y modelos `1.5B–3B`).

### 2.5 Gestión Térmica Móvil y Perfilado de Micro-latencias
- **Archivos objetivo:** [`src/compute/power.rs`](../../src/compute/power.rs), [`src/cli/tools.rs`](../../src/cli/tools.rs).
- **Mejoras:**
  - Añadir lectura best-effort de zonas térmicas (`/sys/class/thermal/thermal_zone*/temp` en Android/Linux) en `PowerManager` para detectar *thermal throttling* y exponerlo en `gaje-cli doctor` y en el modo `--profile`.
  - Añadir `gaje-cli benchmark --profile` que desglose el tiempo por token en porcentajes reales: `prefill`, `rmsnorm`, `qkv_proj`, `attention_kv`, `o_proj`, `ffn_gate_up`, `ffn_down`, `lm_head`, `sampling` y `gmem_retrieval`, permitiendo atacar siempre el cuello de botella dominante con datos medidos.
  - Preparar abstracción `InferenceSlot` para futura paginación / múltiples sesiones KV en `gaje-cli serve` sin romper la garantía de estabilidad térmica en single-user edge.

---

## 3. Especificación BDD (Given-When-Then)

```gherkin
Feature: Optimización ARM64, Prefill Batched, KV-Cache y GPU Cuantizada

  Scenario: Paridad exacta entre micro-kernel multi-fila / i8mm y referencia escalar
    Given matrices Q4_0, Q8_0 e I2_S con pesos aleatorios y reales
    When comparo el kernel multi-fila / i8mm / LUT contra el kernel escalar
    Then el error absoluto máximo es <= 1e-3 y CosSim >= 0.9999
    And el Peak RSS en SmolLM2-135M se mantiene <= 165 MiB

  Scenario: Prefill por lotes y Prefix Caching reducen TTFT
    Given un prompt de 128 tokens y un segundo turno que añade 16 tokens al historial
    When ejecuto generación con batched prefill y prefix caching activos
    Then el segundo turno solo ejecuta forward sobre los 16 tokens nuevos
    And el TTFT baja >= 3x respecto al baseline secuencial token-a-token

  Scenario: GPU Vulkan acelera capas Q4_0 sin corrupción de salida
    Given "smollm2_135m.gaje" (Q4_0) con "--gpu-layers 30" en Mali-G715 o GPU Vulkan desktop
    When ejecuto inferencia determinista (temp=0.0)
    Then la similitud coseno de logits GPU vs CPU es >= 0.999
    And la salida textual es idéntica a CPU sin corrupción de tokens
```

---

## 4. Metas Cuantitativas y Comandos de Verificación

| Objetivo (Pixel 9 `aarch64`, `SmolLM2-135M Q4_0`) | Baseline Actual (`f8d16da`) | Meta Prioridad 3 |
|---|---|---|
| Decode CPU (`4` hilos / `auto`) | `29.4` / `18.4 tok/s` | **`>= 60–90 tok/s`** (2×–3× con multi-fila + `i8mm`/repack) |
| Prefill (`pp64` / `pp128`) | Token-a-token (~`20 tok/s`) | **`>= 120–250 tok/s`** (batched GEMM) |
| Peak RSS (`SmolLM2-135M`, `mmap`) | `149.8 MiB` | **`<= 165 MiB`** (sin sacrificar ventaja de RAM) |
| Decode BitNet `I2_S` (kernel LUT NEON) | `8.8 tok/s` | **`>= 35–50 tok/s`** |
| Paridad GPU Vulkan `Q4_0` vs CPU | No soportado en `Q4_0` | **`CosSim >= 0.999`**, `0` corrupciones |

```bash
CARGO_BUILD_JOBS=2 cargo test --lib compute::kernels
CARGO_BUILD_JOBS=2 cargo test --test test_gpu_integration
./target/release/gaje-cli doctor
./target/release/gaje-cli benchmark --model models/production/smollm2_135m.gaje --tokens 64 --profile
python3 benchmarks/performance/bench_q4_vs_llamacpp.py --threads 1,2,4 --tokens 48 --runs 3
```

---

## 5. Riesgos y Mitigaciones

- **Riesgo:** El *weight repacking* en RAM destruiría la mayor ventaja competitiva de GAJE (`Peak RSS` ~2.6× menor y carga `mmap` en `12 ms`).  
  **Mitigación:** Priorizar primero el micro-kernel multi-fila sobre `mmap` sin copia y, para repacking `4x8`, almacenarlo directamente en el archivo `.gaje` (zero-copy `mmap`) en lugar de duplicarlo en heap.
- **Riesgo:** En GPU móvil (`Mali-G715`) el ancho de banda compartido con CPU puede hacer que el decode `batch=1` siga siendo más rápido en CPU que en Vulkan.  
  **Mitigación:** Soportar offloading selectivo o híbrido (GPU para prefill largo / CPU NEON para decode `batch=1`) respaldado por mediciones honestas en `docs/reports/`.
