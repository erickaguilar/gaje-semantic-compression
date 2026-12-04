# Plan 2 — Arreglar Inferencia Q4_0, Compresión `.gaje` Real y Compatibilidad GGUF

**Rama base:** `feat/plan1-empirical-hygiene` (o `develop` tras integrar Plan 1)  
**Prioridad:** P0  
**Objetivo:** Lograr que `export-flat` convierta modelos GGUF estándar en archivos `.gaje` compactos (~100–140 MB para 135M en lugar de `389.42 MB`) con respuestas factuales coherentes en `aarch64`.

---

## Diagnóstico Empírico Previo

1. `SmolLM2-135M-Instruct-Q4_0.gguf` (`88 MB`) falló en `export-flat` con `Unsupported tensor type: Q4_1`.
2. `SmolLM2-135M-Instruct-Q8_0.gguf` (`138.1 MB`) exportó a **`389.42 MB`** debido a:
   - Duplicación física de *tied weights* (`token_embd` clonado en `lm_head` en `src/io/gguf/loader/load.rs`).
   - Uso de `genomize_4bit_core` (centroides legados `Genomic4Bit`) en `src/io/gguf/loader/tensors.rs` en vez de bloques compactos `Q4_0Block`.
3. `smollm2_135m.gaje` generó texto gramatical pero totalmente desconectado del prompt (*"What is the capital of France?"* → *"The cat is a creature of the night..."*).

---

## Tareas

1. **Emitir `Q4_0Block` compacto en `export-flat`**
   - En `src/io/gguf/loader/tensors.rs`: cuando `bit_depth == 4` y `anchor_threshold == 0.0`, cuantizar directamente a `Q4_0Block` (`WeightStorage::GenomicQ4_0`) sin tabla de centroides legados, habilitando además el kernel rápido `genomic_dot_product_q4_0_neon`.
2. **Eliminar duplicación de *tied weights* (`token_embd` / `lm_head`)**
   - Definir `FLAG_TIED_EMBEDDINGS: u32 = 1 << 0` en `FlatHeaderV2::flags` (`src/io/header/flat.rs`), manteniendo compatibilidad con cabeceras previas de 4096 bytes.
   - En `src/io/gguf/loader/load.rs`, `src/io/flat_writer.rs` y `src/io/flat_reader.rs`: almacenar una sola copia en disco cuando `output.weight` no exista y `lm_head` comparta precisión con `token_embd`, compartiendo la rebanada `mmap` en lectura.
   - Soportar `--lm-head-quant q8` de forma limpia cuando se desee reducir aún más la huella en móvil.
3. **Depurar el fallo semántico en `SmolLM2-135M` exportado desde GGUF**
   - Crear `tests/test_gguf_export_parity.rs` para aislar paso a paso:
     1. Tokenización `GTOK` extraída del GGUF y aplicación exacta de la plantilla `ChatML` en `gaje-cli` (`--prompt` y `chat --prompt`).
     2. `dequantize_q8_0_core` / `dequantize_q4_0_core`, dimensiones `[out_features, in_features]` y `unpermute_f32` para la familia `SmolLM` (`n_head=9`, `n_head_kv=3`, `unpermute_weights`).
     3. Paridad de logits Top-1 (Cosine Similarity ≥ `0.95` frente a referencia FP32/GGUF).
4. **Ampliar tipos de tensores GGUF soportados**
   - En `src/io/gguf/loader/tensors.rs` y `src/compute/math.rs`: añadir dequantización verificada con tests unitarios para `Q4_1`, `Q5_0`, `Q5_1` y `Q4_K`.

---

## Criterios de Verificación

- `gaje-cli export-flat` acepta tanto `SmolLM2-135M-Instruct-Q4_0.gguf` como `SmolLM2-135M-Instruct-Q8_0.gguf`.
- El archivo `.gaje` resultante pesa ~`100–145 MB` (con embeddings compartidos) en lugar de `389.42 MB`.
- `gaje-cli --model models/production/smollm2_135m.gaje --temperature 0.2 --prompt "What is the capital of France?"` responde correctamente **`Paris`**, y `"At what temperature in Celsius does water boil?"` responde **`100`**.
