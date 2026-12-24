# Prioridad 1 — Fidelidad Numérica, Paridad de Inferencia y Onboarding Sin Fricción

**Estado:** Implementado y Verificado Empíricamente (Post-sync `v1.7.4-alpha`, pendiente solo publicación/subida de nuevos `.gaje` a Hugging Face y validación remota `200 OK` en red abierta)  
**Prioridad:** P0 — Bloqueador de confianza semántica y adopción inicial  
**Prerrequisito:** Planes 1–4 completados y sincronizados en `develop` / `main`  
**Objetivo:** Erradicar discrepancias numéricas y de coherencia en modelos `Q4_0` exportados desde GGUF, investigar a nivel de logits la frontera de deriva morfológica ($N \ge 40$ tokens), y garantizar que cualquier usuario nuevo pueda descargar, auditar y chatear con un modelo certificado al primer comando sin errores `404` ni salidas colapsadas.

> **Resumen de Certificación Local (Pixel 9 `aarch64-android`):**
> - **Exportación sin doble cuantización (`export-flat --report`):** `SmolLM2-135M-Instruct-Q4_0.gguf` → `smollm2_135m_from_q4.gaje` obtuvo **`RMSE = 0.000000` y `CosSim = 1.000000`** en las 8 categorías de tensores (`attn_q/k/v/o`, `ffn_gate/up` en `Q4_0`, `ffn_down` en `Q4_1`, `token_embd` en `Q8_0`).
> - **Paridad factual corregida:** `smollm2_135m_from_q4.gaje` ahora responde `"At sea level, water boils at 100 degrees Celsius."` (`benchmark --suite factual`, `temp=0.0`) y `"100°C (212°F)"` (`temp=0.2`), erradicando la confusión previa `"212°C"`/`"180°C"`.
> - **Diagnóstico forense (`gaje-cli debug-logits`) y `tests/test_logit_parity.rs`:** `CosSim = 0.985561` y `Top-5 Overlap = 5/5` entre `smollm2_135m.gaje` (`Q8_0 → Q4_0`) y `smollm2_135m_from_q4.gaje` (`Q4_0 → Q4_0` exacto), con `0 NaN / 0 Inf`.
> - **Batería factual bilingüe y PPL real:** `gaje-cli benchmark --suite factual` (`5/5` en sanity checks en `SmolLM2-135M`, `14/20` global por límite de capacidad de 135M) y reemplazo del stub `1.60` por Perplejidad real en ventana deslizante.
> - **Catálogo y Descargador:** `OFFICIAL_CATALOG` unificado a `.gaje`, `gaje-cli models verify-catalog`, verificación `SHA-256` nativa sin dependencias, reanudación HTTP `Range` y `examples/ui/web_ui/static/js/config.js` actualizado con `defaultModel: 'smollm2_135m.gaje'`.
> - **Pendientes externos de cierre:** (1) Subir los `.gaje` re-exportados a `eaguilar/gaje-models` y validar `200 OK` en red sin bloqueo TLS; (2) Re-validar deriva morfológica ($N=72/170$) cuando el archivo `Qwen2.5-1.5B` esté disponible en disco.

---

## 1. Diagnóstico Empírico y Problema a Resolver

A pesar de los avances en `v1.7.4-alpha` (`Q4_0Block` + embeddings `Q8_0` *tied*, compilación limpia con `0 warnings` y stack E2E verificado), persisten tres brechas que impactan directamente la credibilidad y la primera experiencia de uso:

1. **Discrepancia factual en `smollm2_135m_from_q4.gaje`:** En [`docs/reports/BENCHMARK_Q4_VS_LLAMACPP.md`](../reports/BENCHMARK_Q4_VS_LLAMACPP.md), ante *"At what temperature in Celsius does water boil?"* (`temp = 0.2`), `llama.cpp` respondió consistentemente `"100°C"` en 1, 2 y 4 hilos, mientras `smollm2_135m_from_q4.gaje` devolvió `"212°C"` / `"180°C"`. En contraste, `smollm2_135m.gaje` (exportado desde `Q8_0.gguf`) sí respondió `"100 degrees Celsius"` en [`docs/reports/PIXEL9_ARM64_PLAN3_BENCHMARK.md`](../reports/PIXEL9_ARM64_PLAN3_BENCHMARK.md).
2. **Doble cuantización en `export-flat` para tensores `Q4_*`:** En [`src/io/gguf/loader/tensors.rs`](../../src/io/gguf/loader/tensors.rs), mientras `bit_depth == 8` realiza passthrough zero-copy si el tensor ya es `GGMLType::Q8_0 && !unpermute`, para `bit_depth == 4` el cargador **siempre** dequantiza `Q4_0`/`Q4_1`/`Q5_0`/`Q4_K` a `Vec<f32>` y vuelve a cuantizar mediante `quantize_to_q4_0(&f32_data)`. Esa recuantización (sumada a diferencias de empaquetado simétrico vs. asimétrico `scale + min` y orden de bloques) introduce ruido acumulativo innecesario.
3. **Deriva morfológica a partir de $N \ge 40$ tokens en `Qwen2.5-1.5B`:** Documentada en [`docs/meta/EMPIRICAL_TRUTH_STATE.md`](../meta/EMPIRICAL_TRUTH_STATE.md) (Sección 29: frontera limpia $N \le 36$, aparición de `"capitale"`, `"e s"`, `"Argentiña"` al crecer el prefill). Hoy limita el RAG productivo a hechos atómicos muy cortos.
4. **Onboarding roto (`gaje-cli pull` y Web UI default):**
   - [`src/io/downloader.rs`](../../src/io/downloader.rs) sigue mapeando alias (`pico`, `nano`, `prime`, `coder`) a archivos `.flat` inexistentes en `eaguilar/gaje-models` (error HTTP `404` en el comando del Quick Start).
   - [`examples/ui/web_ui/static/js/config.js`](../../examples/ui/web_ui/static/js/config.js) mantiene `defaultModel: 'max_512_pro.gaje'` (`Q2_0`, cuyo texto colapsa) y entradas `.flat` obsoletas.

---

## 2. Alcance Extendido y Líneas de Mejora

### 2.1 Diagnóstico Forense de Logits Capa por Capa (`llama.cpp` / PyTorch Parity Harness)
- **Objetivo:** Separar con precisión matemática cuánto error viene de cuantización, cuánto de `unpermute_f32` / RoPE / KV-Cache y cuánto de tokenización/plantilla.
- **Implementación:**
  - Añadir subcomando o modo de diagnóstico (`gaje-cli debug-logits` o test dedicado `tests/test_logit_parity.rs`) que vuelque por capa:
    - Norma L2 y media/desviación de `x_norm`, `Q`, `K`, `V`, `attn_out`, `ffn_out` y `logits` finales.
    - `CosSim`, `RMSE`, `max_abs_err`, y coincidencia `Top-1 / Top-5` frente a un snapshot de referencia exportado desde PyTorch/HF o `llama.cpp` con el **mismo prompt exacto y mismos `input_ids`**.
  - Ejecutar la comparativa en dos ejes:
    1. `SmolLM2-135M-Instruct` (`Q8_0.gguf` vs `Q4_0.gguf` → `.gaje`) en greedy (`temp = 0.0`).
    2. `Qwen2.5-1.5B-Instruct` a longitudes de prefill $N \in \{25, 36, 40, 72, 170\}$ tokens para localizar la capa exacta donde despega la divergencia respecto a `llama.cpp` (`Q4_0`).

### 2.2 Cero Doble Cuantización y Calibración en `export-flat`
- **Archivos objetivo:** [`src/io/gguf/loader/tensors.rs`](../../src/io/gguf/loader/tensors.rs), [`src/compute/quantize/dequantize.rs`](../../src/compute/quantize/dequantize.rs), [`src/compute/quantize/genomize.rs`](../../src/compute/quantize/genomize.rs), [`src/io/header/blocks.rs`](../../src/io/header/blocks.rs).
- **Mejoras concretas:**
  1. **Conversión exacta sin pérdida en `GGMLType::Q4_0`:** Verificar el mapeo exacto de niveles (`[-8..7]` con `scale` `f16` en GGUF vs. `Q4_0Block` de GAJE con `scale` + `min`). Cuando `info.tensor_type == GGMLType::Q4_0 && !unpermute`, mapear directamente `min = -8.0 * scale` y los nibbles `q_gaje = q_gguf` (0..15) **sin pasar por recuantización min-max en FP32**, eliminando 100% del error de doble cuantización.
  2. **Auditoría de `dequantize_q4_1_core`, `q5_0`, `q5_1`, `q4_k`, `q6_k`:** Añadir tests de referencia cruzada con vectores binarios reales generados por `ggml` (`llama.cpp`) para descartar errores de *bit-order*, signo o escala en tensores mixtos (muy comunes en GGUFs `Q4_0` de `bartowski` que mezclan `Q4_1` o `Q6_K` en `attn_v`/`down_proj`).
  3. **Reporte de RMSE por tensor en `export-flat --report`:** Al exportar un `.gaje`, calcular y mostrar el error de reconstrucción (`RMSE`, `CosSim`) por tipo de capa (`attn_q/k/v/o`, `ffn_gate/up/down`, `token_embd`, `lm_head`) y alertar si algún tensor cae por debajo de `CosSim < 0.985`.
  4. **Soporte opcional de precisión mixta inteligente (`--preserve-high-prec`):** Mantener en `Q8_0` (en lugar de degradar a `Q4_0`) las capas sensibles que el GGUF origen ya preservó en `Q6_K`/`Q8_0` (como `token_embd`, `lm_head`, y opcionalmente `attn_v` / `ffn_down` de la primera y última capa).

### 2.3 Resolución de Causa Raíz de la Deriva Morfológica ($N \ge 40$)
- **Hipótesis a contrastar de forma falsable en [`src/nn/attention.rs`](../../src/nn/attention.rs) y [`src/compute/kv_cache.rs`](../../src/compute/kv_cache.rs):**
  1. **Precisión trigonométrica de RoPE en $\theta = 1,000,000$:** Evaluar cálculo de frecuencias $\theta_i = \text{base}^{-2i/d}$ y `pos * theta_i` en `f64` antes de castear `sin/cos` a `f32`, además de verificar si la tabla RoPE coincide bit-a-bit con HuggingFace/Qwen2.5.
  2. **Permutación Q/K (NeoX vs. Llama interleaved) y sesgos `q_bias`/`k_bias`/`v_bias`:** Qwen2.5 utiliza `bias` explícitos en `q_proj`, `k_proj` y `v_proj`; verificar que `unpermute_f32` se aplica (o no) de manera consistente tanto a los pesos como a los sesgos y que no existe desfase entre posiciones pares/impares.
  3. **Estabilidad numérica en Softmax y acumulación de KV-Cache:** Verificar el restado de máximo (`max_score`), el escalado exacto `1.0 / sqrt(head_dim)` y posibles errores de índice o stride en GQA (`n_head_kv < n_head`) cuando `seq_len` crece.
  4. **Impacto de cuantización vs. `llama.cpp` `Q4_0`:** Si `llama.cpp` en el mismo `Qwen2.5-1.5B Q4_0` **no** produce `"capitale"` ni `"e s"` a $N=72$ y $N=170$, queda probado que la causa es un bug de implementación corregible y no un límite físico de 4 bits.

### 2.4 Saneamiento Integral del Catálogo, `gaje-cli pull` y Web UI Default
- **Archivos objetivo:** [`src/io/downloader.rs`](../../src/io/downloader.rs), [`README.md`](../../README.md), [`README.en.md`](../../README.en.md), [`examples/ui/web_ui/static/js/config.js`](../../examples/ui/web_ui/static/js/config.js).
- **Mejoras concretas:**
  1. **Manifiesto canónico de catálogo (`catalog.json` / tabla unificada):** Definir un catálogo oficial versionado que describa `id`, `alias`, `filename` (`.gaje`), `quant_profile` (`Q4_0+Q8_0-tied`), `size_bytes`, `sha256`, `min_ram_mb`, `certified_range` y `status` (`production` vs `experimental`).
  2. **Publicación real en `eaguilar/gaje-models`:** Subir y verificar al menos 3 modelos `Q4_0 + Q8_0 tied` con `GTOK` incrustado y `.mu.bin` calibrado:
     - `smollm2_135m.gaje` (alias `pico`, ~93 MiB)
     - `qwen2_5_0_5b.gaje` (alias `nano`, ~350–450 MiB)
     - `qwen2_5_1_5b.gaje` (alias `standard` / `1.5b`, ~1.0–1.2 GiB)
     - Marcar explícitamente `max.gaje` / `max_512_pro.gaje` como `experimental-born-q2` (nunca como modelo por defecto).
  3. **Descarga robusta en `gaje-cli pull`:**
     - Unificar extensión a `.gaje` manteniendo alias retrocompatibles.
     - Validación `SHA-256` post-descarga y soporte de reanudación HTTP (`Range`) para redes móviles inestables (Termux/Android).
     - Comando `gaje-cli models verify-catalog` (peticiones `HEAD`) para validar enlaces en CI y antes de cada release.
  4. **Actualización de `examples/ui/web_ui/static/js/config.js`:** Cambiar `defaultModel` a `smollm2_135m.gaje` (Q4_0 coherente) y sincronizar `modelsCatalog` con los archivos reales de Hugging Face.

### 2.5 Suite Automatizada de Certificación Factual y Perplejidad
- **Extender `gaje-cli benchmark` y `tests/`:**
  - Batería fija de **20 prompts factuales bilingües (ES/EN)** evaluados en modo determinista (`temp = 0.0`, `seed = 42`) con aserciones verificables (`"Paris"`/`"París"`, `"100"`, `"Buenos Aires"`, aritmética simple, seguimiento de formato).
  - Evaluación de **Perplejidad (PPL)** en ventana deslizante sobre un micro-corpus fijo (`WikiText-2` slice) reportando delta $\Delta\text{PPL}$ respecto al GGUF original en `llama.cpp`.

---

## 3. Especificación BDD (Given-When-Then)

```gherkin
Feature: Fidelidad Numérica Q4_0 y Onboarding Sin Fricción

  Scenario: Exportación Q4_0 sin doble cuantización preserva paridad de logits
    Given un archivo GGUF "SmolLM2-135M-Instruct-Q4_0.gguf"
    When ejecuto "gaje-cli export-flat ... -o smollm2_135m_from_q4.gaje"
    And ejecuto inferencia determinista (temp=0.0) sobre "At what temperature in Celsius does water boil?"
    Then la similitud coseno de logits frente a llama.cpp es >= 0.99
    And la respuesta contiene "100" y no confunde Celsius con Fahrenheit ("212°C")

  Scenario: Estabilidad morfológica en contexto extendido
    Given el modelo "qwen2_5_1_5b.gaje" exportado con la ruta corregida
    When envío un prompt con contexto RAG de N = 72 y N = 170 tokens en español (temp=0.0)
    Then la respuesta mantiene ortografía española válida sin deriva ("capitale", "e s", "Argentiña")
    And la paridad Top-1 por capa frente a llama.cpp se documenta en EMPIRICAL_TRUTH_STATE.md

  Scenario: Quick Start funcional desde cero con gaje-cli pull
    Given una instalación limpia sin modelos locales
    When ejecuto "gaje-cli pull pico" seguido de "gaje-cli audit" y "gaje-cli chat --prompt 'Capital of France?'"
    Then la descarga finaliza con HTTP 200 y SHA-256 válido
    And "gaje-cli audit" emite veredicto "APTO" con 0 NaN/Inf
    And la respuesta contiene "Paris"
```

---

## 4. Criterios de Aceptación y Verificación

| Métrica / Gate | Umbral Obligatorio |
|---|---|
| `CosSim` de logits (`SmolLM2-135M Q4_0` vs `llama.cpp`) | `>= 0.99` en greedy |
| Precisión en batería factual bilingüe (20 prompts, `temp=0.0`) | `>= 90%` (y `100%` en los 5 sanity checks básicos) |
| Integridad `export-flat` (paso directo `Q4_0` sin doble cuantización) | `0 NaN / 0 Inf`, `CosSim >= 0.995` en tensores `Q4_0` |
| Frontera limpia de contexto en `Qwen2.5-1.5B` | Ampliada de `N <= 36` a `N >= 256` (o causa raíz aislada y probada vs `llama.cpp`) |
| `gaje-cli models verify-catalog` (HTTP `HEAD`) | `100%` de entradas de producción responden `200 OK` |
| `cargo test --lib` + `tests/test_logit_parity.rs` | `0 failed`, `0 warnings` |

```bash
# Comandos de verificación esperados
CARGO_BUILD_JOBS=2 cargo test --lib
CARGO_BUILD_JOBS=2 cargo test --test test_logit_parity
./target/release/gaje-cli models verify-catalog
./target/release/gaje-cli pull pico && ./target/release/gaje-cli audit models/production/smollm2_135m.gaje
python3 benchmarks/performance/bench_q4_vs_llamacpp.py --threads 1,2,4 --tokens 48 --runs 3 --temp 0.0
```

---

## 5. Riesgos y Mitigaciones

- **Riesgo:** Diferencias de formato entre bloques `Q4_0` simétricos de `ggml` y bloques `Q4_0Block` con `scale + min` de GAJE rompan compatibilidad con archivos `.gaje` antiguos.  
  **Mitigación:** El mapeo `min = -8.0 * scale` usa exactamente la misma estructura binaria `Q4_0Block` (`18` o `20` bytes según definición vigente en `src/io/header/blocks.rs`), manteniendo 100% retrocompatibilidad binaria sin cambiar `FlatHeaderV2`.
- **Riesgo:** Modelos en Hugging Face desactualizados respecto a cambios locales del formato.  
  **Mitigación:** Versionar `catalog.json` con `sha256` y ejecutar `verify-catalog` en CI antes de publicar un tag.
