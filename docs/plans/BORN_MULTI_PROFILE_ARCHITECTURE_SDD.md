# 🧬 SDD: Arquitectura Multi-Perfil para Nacimiento de Organismos `.gaje` (*Born v2*)

> **Rama:** `feat/born-gaje-genesis`
> **Fecha:** 2026-12-29
> **Estado:** En Implementación (Arranque con Propuesta B — `asym-laser`)
> **Principios Rectores:** Verdad Empírica (`EMPIRICAL_TRUTH_STATE.md`), Protocolo de Crianza (`BORN_BREEDING_Q4_TRANSFER_AND_CRIANZA_PROTOCOL.md`), Zero Heuristics (`FlatHeaderV2` + `GTOK`).

---

## 1. Objetivo

Modernizar el subsistema de nacimiento (`src/nn/llm/birth.rs` + `gaje-cli birth`) para soportar **tres perfiles arquitectónicos modernos (2025–2026)** seleccionables desde CLI mediante `--arch-profile`, eliminando las limitaciones del generador heredado (MHA rígido, `Q2_0` homogéneo en atención e inicialización por módulo `% 4`):

| Perfil CLI (`--arch-profile`) | Propuesta | Cuerpo Atención | Cuerpo FFN | Estabilidad & Activación | Embeddings / `lm_head` |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`asym-laser`** *(default)* | **Propuesta B** | **`Q4_0`** | **`Q2_0`** | **GQA + QK-Norm + SwiGLU/GeGLU + init $1/\sqrt{2L}$** | `FP32` (opcional `--tie-embeddings`) |
| **`bitnet-born`** | **Propuesta A** | **`I2_S`** (ternario) | **`I2_S`** (ternario) | **GQA + SubLN (`attn/ffn_sub_norm`) + QK-Norm + `relu2`** | `FP32` (opcional `--tie-embeddings`) |
| **`q4-modern`** | **Propuesta C** | **`Q4_0`** | **`Q4_0`** | **GQA + QK-Norm + SwiGLU + init $1/\sqrt{2L}$** | `FP32` (opcional `--tie-embeddings`) |
| **`legacy-q2`** | Retrocompat. | `Q2_0` | `Q2_0` | MHA/GQA + `silu` | `FP32` |

---

## 2. Geometría Objetivo Inicial (`asym-laser` Escalado)

Seleccionada para maximizar capacidad semántica sin violar la frontera de presión de vocabulario ($\rho = V / D \le 16$):

* **Dimensión oculta (`--dim`):** `512`
* **Capas (`--layers`):** `12`
* **Cabezas Query (`--heads`):** `8` (`head_dim = 64`, óptimo para RoPE)
* **Cabezas KV (`--kv-heads`):** `2` (**GQA 4:1**, reduce 75% los pesos K/V y 75% la KV-Cache)
* **Dimensión FFN (`--ffn-dim`):** `1344` (~2.625× `dim`, múltiplo de 32 para bloques `Q2_0`/`Q4_0`/`I2_S`)
* **Vocabulario (`--vocab-size`):** `8192` (`data/gtok_human_8k.bin`, $\rho = 8192 / 512 = 16.0$)
* **QK-Norm (`--qk-norm`):** Habilitado (`attn_q_norm` y `attn_k_norm` de longitud `head_dim = 64` en FP32, persistidos en `.gaje` de forma retrocompatible)
* **Memoria congénita (`--with-memory`):** Hipocampo `.gmem` inicializado en `D = 512`

### Presupuesto de Parámetros y Memoria (`asym-laser`, `D=512, L=12, H=8, H_kv=2, FFN=1344, V=8192`)

| Componente | Parámetros | Formato | Tamaño en Disco |
| :--- | ---: | :---: | ---: |
| Atención (12 capas: Q, K, V, O) | 7.86 M | `Q4_0` (20B / 32w) | 4.92 MB |
| FFN (12 capas: Gate, Up, Down) | 24.77 M | `Q2_0` (12B / 32w) | 9.29 MB |
| Normas (`attn_norm`, `ffn_norm`, `q_norm`, `k_norm`, `output_norm`) | 0.01 M | `FP32` | 0.06 MB |
| `token_embd` (8192 × 512) | 4.19 M | `FP32` | 16.78 MB |
| `lm_head` (8192 × 512) | 4.19 M | `FP32` (0 MB si *tied*) | 16.78 MB |
| **Total (desacoplado / tied)** | **41.03 M / 36.84 M** | **Híbrido `.gaje` v2** | **~48 MB / ~31 MB** |

---

## 3. Invariantes Técnicos y Cambios en `gaje-core`

1. **Inicialización Estadística Reproducible (`birth.rs`):**
   * Semilla determinista (`StdRng::seed_from_u64(seed)`), distribución uniforme/normal escalada $\sigma = 1/\sqrt{d_{\text{in}}}$, con escalado residual adicional $1/\sqrt{2L}$ en proyecciones de salida (`w_o`, `w_down`).
   * Cuantización limpia a `Q4_0Block`, `Q2_0Block` o `I2SBlock` sin saturación ni ceros degenerados (`0 NaNs`, `0 Infs`).
2. **QK-Norm (`attention.rs`, `flat_writer.rs`, `flat_reader.rs`):**
   * `GenomicAttention` agrega `q_norm: Option<Vec<f32>>` y `k_norm: Option<Vec<f32>>` (`head_dim`), aplicadas por cabeza antes de RoPE en `forward_attention_core` y `forward_attention_cached`.
   * `backward_attention_core` invierte RoPE tanto en `d_q` como en `d_k` y propaga el gradiente a través de `q_norm` y `k_norm` cuando están activos.
   * Serialización retrocompatible como tensores opcionales `blk.{i}.attn_q_norm` y `blk.{i}.attn_k_norm`.
3. **Backward Completo de Bloque (`cache.rs`, `backward.rs`):**
   * `forward_core_cached` y `backward_core_cached` soportan `silu`/`swiglu`, `geglu` y `relu2`/`relu2_glu`, así como `attn_sub_norm` y `ffn_sub_norm` (SubLN).
   * Se habilita la actualización STE de `q_gen`, `k_gen` y `v_gen` (o `fused_qkv`) en `backward_core_cached` y soporte STE para `WeightDatabase::BitNetI2S` en `refine_with_grads_ste_core`.
4. **Resolución Canónica en `FlatHeaderV2`:**
   * Los organismos `born` preservan `n_head_kv`, `ffn_act`, `rope_base` y `rope_style = "split"` al hacer round-trip en disco, con plantilla ChatML resuelta canónicamente desde `FlatHeaderV2` + `GTOK`.

---

## 4. Criterios de Aceptación (TDD / DoD)

1. Tests unitarios verdes en `cargo test --lib` para:
   * Nacimiento de los 3 perfiles (`asym-laser`, `bitnet-born`, `q4-modern`) + verificación de tipos de almacenamiento por tensor (`Q4_0` en atención, `Q2_0` en FFN para `asym-laser`; `I2_S` + `SubLN` para `bitnet-born`).
   * Round-trip completo en disco (`.gaje` write → mmap read) preservando `n_head_kv`, `q_norm`, `k_norm`, `attn_sub_norm`, `ffn_sub_norm` y `tied_embeddings`.
   * Forward + backward (`train_sequence_cached_layerwise_core`) sobre todos los perfiles con `0 NaNs/Infs` y disminución estable de pérdida.
2. Generación de `data/gtok_human_8k.bin` (`V = 8192`).
3. Nacimiento y certificación (`gaje-cli audit`) de `models/born/gaje_asym_512_v8k.gaje` + prueba inicial de crianza (`train-born`) midiendo throughput real (`tok/s`) en AMD Ryzen 7 5800H.
