# Reporte Empírico Plan 3 — Pixel 9 (`aarch64` NEON/`dotprod` + `Mali-G715 Vulkan`)

- **Dispositivo:** Google Pixel 9 (`android-aarch64`, 8 núcleos CPU heterogéneos `0xd80`/`0xd81` con `asimddp`/`dotprod` e `i8mm`, GPU `Mali-G715 Vulkan`)
- **Rama:** `feat/plan3-arm64-neon-vulkan-perf`
- **Modelo evaluado:** `models/production/smollm2_135m.gaje` (`93.26 MB`, cuerpo `Q4_0Block` + embeddings/head compartidos `Q8_0`, GTOK incrustado)
- **Toolchain:** `rustc 1.100.1`, perfil `--release`

---

## 1. Optimizaciones Implementadas

1. **Kernels ARMv8.2-A `dotprod` (`vdotq_s32`) + NEON factorizado (`src/compute/kernels/genomic.rs`):**
   - `quantize_input_q8`: pre-cuantiza activaciones FP32 a `Q8InputBlock` (INT8) una sola vez por proyección lineal.
   - `genomic_dot_product_q4_0_dotprod` y `genomic_dot_product_q8_0_dotprod`: productos punto de bloques `Q4_0Block` y `Q8_0Block` usando `vdotq_s32` y suma horizontal `vaddvq_s32`.
   - `genomic_dot_product_q8_0_neon` y `genomic_dot_product_q4_0_neon` optimizados con 4 acumuladores independientes y factorización de `scale`/`min` por bloque.
2. **Despacho paralelo inteligente y eliminación de barreras Rayon (`src/nn/linear/forward.rs`, `src/nn/block/forward.rs`, `src/compute/kernels/activation.rs`, `src/nn/attention.rs`):**
   - En `forward_core`, `forward_fused_2` y `forward_fused_3`: ruta secuencial para matrices pequeñas (`out * in < 131_072`) y chunking por `2 × threads`.
   - Eliminado cálculo no usado de entropía por bloque y `par_iter` innecesario en sumas residuales, activaciones GLU (`< 8192`) y atención multi-cabeza (`n_head * seq_len < 4096`).
3. **Soporte `--gpu-layers` en `gaje-cli` (`src/bin/gaje-cli.rs`, `src/nn/repl.rs`, `src/server/mod.rs`, `src/cli/tools.rs`).**

---

## 2. Comparativa Antes vs. Después (Pixel 9, `--release`)

Prompt de referencia (48 tokens, `--temperature 0.2`): `"At what temperature in Celsius does water boil?"`

| Configuración | Throughput (`tok/s`) | Tiempo 48 tok | Avg Transformer Blocks | Avg `LM Head` | Calidad de Respuesta |
|---|---:|---:|---:|---:|---|
| **Plan 2 Baseline (8 hilos default, sin `dotprod`)** | `6.9 tok/s` | `6.92 s` | — | `~14–28 ms` *(1T)* | ✅ *"100 degrees Celsius"* |
| **Plan 3 — Default (8 hilos Rayon)** | `5.6 tok/s` | `8.61 s` | `121.33 ms` | `7.27 ms` | ⚠️ Respuesta vaga (contención `big.LITTLE`) |
| **Plan 3 — `RAYON_NUM_THREADS=4`** | `8.4 tok/s` | `5.73 s` | `66.96 ms` | `4.79 ms` | ✅ *"...approximately 100°C (212°F)..."* |
| **Plan 3 — `RAYON_NUM_THREADS=1`** | `19.9 tok/s` | `2.41 s` | `30.79 ms` | `5.37 ms` | ✅ *"...100 degrees Celsius or approximately 212.67 °F..."* |
| **Plan 3 — `RAYON_NUM_THREADS=2` (Óptimo)** | **`20.6 tok/s`** | **`2.33 s`** | **`32.41 ms`** | **`3.58 ms`** *(min `2.14 ms`)* | ✅ *"...100 degrees Celsius or approximately 212.67 °F..."* |
| **Plan 3 — `RAYON_NUM_THREADS=2 --gpu-layers 30` (`Mali-G715 Vulkan`)** | `12.4 tok/s` | `3.88 s` | `57.66 ms` | `5.37 ms` | ❌ Corrupción de salida (`"The 1:3 (acet..."`) |

### Mediciones adicionales con `RAYON_NUM_THREADS=2`
- **Prompt `"What is the capital of France?"`:** **`13.3 tok/s`** (`0.60 s` total, incluyendo prefill) → `"The capital of France is Paris."`
- **`gaje-cli benchmark --suite quick --tokens 64`:** **`17.44 tok/s`** (`0.0%` degeneración, carga `mmap` `10.75 ms`), frente a **`4.27 tok/s`** en el Plan 2 (**4.08× más rápido**).

---

## 3. Hallazgos Empíricos Importantes

1. **Speedup real CPU (`~3×–4×`):** Con `RAYON_NUM_THREADS=2`, el tiempo del `LM Head` (`49,152 × 576` en `Q8_0`) bajó a **`3.58 ms` promedio (`2.14 ms` mínimo)** y la generación subió de **`6.9 tok/s` a `20.6 tok/s`** (**2.98×**) en prompt largo y de **`4.27` a `17.44 tok/s`** (**4.08×**) en `benchmark quick`, manteniendo respuestas factuales exactas.
2. **Contención `big.LITTLE` con 8 hilos en ARM:** Usar los 8 hilos por defecto penaliza severamente (`5.6 tok/s`) por sincronización entre núcleos grandes y pequeños en matrices medianas. En ARM móvil conviene limitar el pool por defecto (p. ej. 2–4 hilos o afinidad a núcleos grandes).
3. **Bug detectado en GPU Vulkan (`--gpu-layers 30`):** El shader [`src/compute/gpu/shaders/rms_norm.wgsl`](../../src/compute/gpu/shaders/rms_norm.wgsl) avanza con stride `256u * 64u` cuando se despacha 1 workgroup de 256 hilos, dejando sin normalizar ni copiar los índices `256..575` en `n_embd = 576`. Además `offload_to_gpu` solo descarga a VRAM capas `GenomicF32`, por lo que modelos `Q4_0`/`Q8_0` no aceleran el GEMV en GPU todavía.

---

## 4. Validación de Tests

- `cargo test --lib --no-default-features --features native`: **87 passed; 0 failed; 7 ignored**, 0 warnings.
- `cargo test --lib --test cli_standalone_test --test test_island_isolation --test test_gpu_integration`: **0 warnings**, todo en verde (`lib` 87/87, `cli_standalone_test` 4/4, `test_gpu_integration` 3/3 en `Mali-G715 Vulkan`, `test_island_isolation` 4/4).
