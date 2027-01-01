# 🧬 Born v2: Hallazgos Empíricos, Diagnósticos y Mejoras Integradas

> **Fecha:** 2026–2027 (Campaña `feat/born-gaje-genesis`)  
> **Rama de desarrollo:** `feat/born-gaje-genesis` (base limpia `develop` en `189f1db`)  
> **Estado:** ✅ Implementado, auditado empíricamente y verificado con suite completa de pruebas en `--release` (0 warnings)  
> **Documento de diseño relacionado:** [`docs/plans/BORN_MULTI_PROFILE_ARCHITECTURE_SDD.md`](../plans/BORN_MULTI_PROFILE_ARCHITECTURE_SDD.md)

---

## 1. Resumen Ejecutivo

Durante el ciclo de desarrollo de **Born v2** se diseñó, implementó, depuró y certificó empíricamente una nueva generación de organismos nativos `.gaje` nacidos desde cero en Rust puro (Zero-Python en inferencia y entrenamiento). El trabajo transformó el pipeline de nacimiento y crianza en cinco frentes verificables con mediciones físicas reales:

1. **Arquitectura Multi-Perfil e Inicialización Científica:** Se incorporaron los perfiles `asym-laser` (Atención `Q4_0` + FFN `Q2_0`), `bitnet-born` (`I2_S` + `SubLN` + `ReLU²`) y `q4-modern` (`Q4_0` uniforme), junto con `GQA`, `QK-Norm`, inicialización **Truncated Normal ±2σ** (Box-Muller), escalado **µP** (`token_embd σ=0.02`, `lm_head σ=0.01`) y escalado residual $1/\sqrt{2L}$.
2. **Aceleración 31×–47× en Entrenamiento CPU:** Se eliminaron 4 cuellos de botella críticos en el motor STE nativo, llevando el entrenamiento en CPU de **`2.4 tok/s` a `72–73 tok/s`** en cuerpo completo (`12/12`) y **`113 tok/s`** en modo *Ladder* (`4/12`).
3. **Descubrimiento y Solución del Congelamiento Discreto (QAT Real con Pesos Sombra FP32 + AdamW):** Se demostró mediante auditoría de entropía de Shannon que el STE directo sin pesos sombra producía **0 bit-flips reales** en el cuerpo `Q2_0`/`Q4_0`. El nuevo motor [`src/nn/qat.rs`](../../src/nn/qat.rs) desbloqueó **`326,538,327` mutaciones discretas reales** en 10 épocas, reduciendo la entropía 2-bit de `1.954 (97.7%)` a `1.792 (89.6%)` sin penalización de velocidad (`71–74 tok/s`) y con `0 bytes` extra en inferencia.
4. **Saneamiento de Corpus y Currículo Español Verificado:** La auditoría forense de `data/` detectó contaminación factual, fugas de identidad de terceros, truncamientos y degradación por maestros EN/ZH pequeños. Se construyó un currículo limpio en español (`932` secuencias verificadas: `886` train + `46` held-out en 9 dominios), alineado con `<|im_start|>system` y `87` ejemplos RAG `.gmem`.
5. **Tokenizador Byte-Level BPE Real (`V=5504`, 0 Tokens Reservados):** Se descubrió que el tokenizador heredado `gtok_human_8k.bin` dejaba ~90% del vocabulario inalcanzable (`1.66 chars/token`). El nuevo BPE real (`gtok_spanish_5504_v2.bin`) redujo un **38.5%** los tokens del currículo, recortó el tamaño físico del organismo de **`45.80 MB → 35.25 MB`** (`-23%`), bajó el pico de RAM de **`59.43 → 49.08 MB`** y elevó la inferencia a **`165.09 tok/s`** (pico **`182.34 tok/s`**).

### Trazabilidad de Commits (`feat/born-gaje-genesis`)

| Commit | Tipo | Resumen Técnico |
| :--- | :--- | :--- |
| `a87a853` | `docs(born)` | Rescate y saneamiento de guía de destilación Qwen3, actualización de registro e índice. |
| `4abd7b7` | `feat(born)` | Nacimiento multi-perfil (`asym-laser`, `bitnet-born`, `q4-modern`), `QK-Norm`, fix inverse RoPE en `d_k`, WSD, `--freeze-lm-head` y STE batcheado 31× más rápido. |
| `252b5c4` | `fix(cli)` | Preservación del tokenizador `GTOK` embebido y formato de cuantización al guardar en `train-born`. |
| `bb7dcdc` | `feat(train)` | Barajado determinista por época, limpieza de etiquetas ChatML en hechos `.gmem` y preservación de `quant_format` híbrido. |
| `ea92d7f` | `feat(qat)` | Motor QAT con pesos sombra FP32 + AdamW (`src/nn/qat.rs`), gradientes dispersos en `token_embd`, fix de mmap `MB` y telemetría limpia TTY/non-TTY. |
| `8d9a176` | `feat(data,train)` | Generador de currículo español verificado, entrenador BPE byte-level real (`GTOK`) y checkpoint automático `best_loss ★`. |
| `5a8aed8` | `feat(born,test)` | Inicialización Truncated Normal `±2σ` + µP, vocabulario exacto `V=5504` sin `<reserved_N>`, validación `% 32` en CLI y benchmark multi-perfil de certificación. |

---

## 2. Entorno de Hardware y Línea Base

Todas las mediciones de este informe fueron ejecutadas localmente en el mismo nodo de referencia sin aceleración CUDA ni dependencias de PyTorch/Transformers:

| Componente | Especificación Medida |
| :--- | :--- |
| **CPU** | AMD Ryzen 7 5800H (8 núcleos / 16 hilos, AVX2 + FMA + F16C) |
| **Memoria RAM** | 12 GiB totales (~8.4 GiB disponibles + 11 GiB swap) |
| **GPU Integrada** | AMD Radeon Vega (Cezanne / RADV RENOIR), Vulkan 1.4.363 |
| **Toolchain Nativo** | `rustc 1.95.0`, `cargo 1.95.0` (perfil `--release`) |
| **Scripts Auxiliares** | Python 3.15.3 stdlib (solo construcción de currículo y entrenamiento BPE offline) |

---

## 3. Arquitectura Multi-Perfil Born v2 e Inicialización Científica

### 3.1 Perfiles Soportados (`gaje-cli birth --arch-profile`)

Implementados en `src/nn/llm/birth.rs` (`BornArchProfile`, `BornSpec`, `create_born_organism_with_spec`) y expuestos en `src/bin/gaje-cli.rs`:

| Perfil | Atención (`Q/K/V/O`) | FFN (`Gate/Up/Down`) | Activación | Normalización Extra | Uso Recomendado |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`asym-laser`** *(Recomendado)* | `Q4_0` | `Q2_0` | `SiLU` (SwiGLU) | `QK-Norm` | Balance óptimo entre fidelidad de atención, compresión de cuerpo (~35 MB) y velocidad. |
| **`bitnet-born`** | `I2_S` (1.58-bit) | `I2_S` (1.58-bit) | `ReLU²` | `SubLN` + `QK-Norm` | Máxima compresión ternaria nativa estilo BitNet b1.58-2B-4T. |
| **`q4-modern`** | `Q4_0` | `Q4_0` | `SiLU` (SwiGLU) | `QK-Norm` | Techo de precisión y velocidad de referencia en 4-bit uniforme. |
| **`legacy-q2`** | `Q2_0` | `Q2_0` | `SiLU` | — | Compatibilidad histórica con experimentos de génesis 2-bit puros. |

Mejoras estructurales transversales:
* **`QK-Norm` nativo:** RMSNorm por cabeza sobre $Q$ y $K$ antes de aplicar RoPE (`src/nn/attention.rs`), con propagación hacia atrás completa y persistencia retrocompatible de tensores `blk.{i}.attn_q_norm` y `blk.{i}.attn_k_norm` en `FlatHeaderV2` (`src/io/flat_writer.rs`, `src/io/flat_reader.rs`).
* **Preservación de identidad de plantilla:** `arch_family = 6` (Qwen3 / ChatML con soporte de separación) preservado canónicamente en cabecera sin heurísticas de nombre de archivo.
* **Guardia de alineación física (`% 32 == 0`):** `handle_birth` valida estrictamente que `--dim` y `--ffn-dim` sean múltiplos de 32 (tamaño de bloque `Q4_0`/`Q2_0`/`I2_S`), evitando corrupción de longitudes de buffer durante la serialización.

### 3.2 Inicialización en Nacimiento (`src/nn/llm/birth.rs`)

La inicialización uniforme heredada producía valores extremos en bloques de 32 pesos que desperdiciaban el rango dinámico de los cuantizadores `Q2_0`/`Q4_0` y generaba logits mal calibrados al nacer. Se reemplazó por un esquema moderno basado en **Truncated Normal + µP**:

* **Pesos de bloques cuantizados:** Distribución normal truncada en **`±2σ`** vía Box-Muller (evita outliers a $3\sigma$ que inflan el factor `scale` de un bloque entero de 32 pesos).
* **Escalado residual de profundidad:** Proyecciones de salida `w_o` y `w_down` escaladas por $1/\sqrt{2L}$ para mantener constante la varianza del *residual stream* a través de las $L$ capas.
* **Embeddings y cabeza µP (FP32):** `token_embd` inicializado con $\sigma = 0.02$ y `lm_head` con $\sigma = 0.01$, calibrando la entropía cruzada inicial exactamente sobre $\ln(V)$ (verificado dentro de `±0.09` nats en la suite de certificación).
* **Vocabulario por defecto actualizado:** `vocab_size = 5504` alineado al tokenizador BPE español sin tokens muertos.

---

## 4. Aceleración 31×–47× en Entrenamiento CPU

### 4.1 Diagnóstico de Cuellos de Botella Originales

En la línea base inicial, entrenar `gaje_asym_512_v8k.gaje` (`41.04M` parámetros, `12/12` capas) sobre `261` tokens tomaba **`106.67 s` (`2.4 tok/s`)**. El perfilado identificó cuatro causas raíz:

1. **Inicialización perezosa de Vulkan/WGSL en corridas solo-CPU:** `invalidate_gpu_weights_cache` en `src/compute/gpu/pipeline.rs` disparaba la inicialización del backend GPU en cada actualización de pesos aunque no hubiera contexto GPU activo.
2. **Asignaciones masivas y actualización serial en `refine_with_grads_ste_core`:** Se creaban miles de `Vec<Vec<...>>` por token y la fase de actualización de pesos corría en un único hilo.
3. **Actualización por token (`batch = 1`):** Los pesos discretos se modificaban en cada paso individual de token en lugar de acumular gradientes por secuencia completa.
4. **Desempaquetado bit a bit sin hoisting en `backward_core`:** No se precalculaban `g * scale` y `g * min` por bloque de 32 pesos.

### 4.2 Soluciones Implementadas y Ganancia Medida

* Guardia atómica `GPU_PIPELINES_INITIALIZED: AtomicBool` en `src/compute/gpu/pipeline.rs`.
* Acumulador por secuencia `BlockGradAccum` en `src/nn/block/cache.rs` y `train_sequence_cached_layerwise_core` en `src/nn/llm/forward.rs` normalizando gradientes por $1/T$ (evitando *overshoot* de $1/\sqrt{T}$ en redes de 12 capas).
* Kernel `refine_with_grads_batch_core` en `src/nn/linear/backward.rs`: recorrido *single-pass* con cero asignaciones en heap usando `Rayon par_chunks_mut` y buffer en caché L1 `[f32; 32]`, salida temprana para bit-flips discretos y *clamp* `±0.02` sobre `scale`/`min`.
* Hoisting de `gs = g * scale` y `gm = g * min` con desempaquetado por byte en `backward_core`.

| Escenario Medido (`gaje_asym_512_v8k.gaje`, 41.04M params) | Antes (`develop`) | Después (`4abd7b7`) | Aceleración |
| :--- | :---: | :---: | :---: |
| **Full Body (`12/12` capas, 261 tokens)** | `106.67 s` (`2.4 tok/s`) | **`3.55 s` (`72–73 tok/s`)** | **~30×** |
| **Ladder (`4/12` capas, 261 tokens)** | `106.67 s` (`2.4 tok/s`) | **`2.28 s` (`113 tok/s`)** | **~47×** |
| **Tests unitarios `nn::llm::birth::tests`** | `8.46 s` | **`0.17 s`** | **~50×** |

---

## 5. Dinámica Empírica de Crianza (`gen1 → gen2 → gen3`) y Motor QAT Real

### 5.1 Hallazgo Fundamental: Por Qué el STE Directo Congela los Códigos Discretos

Se ejecutaron dos generaciones completas de entrenamiento real con el corpus `gaje_genesis_expanded.jsonl` (`196` secuencias, `13,980` tokens) usando STE directo sin pesos sombra:

| Generación | Configuración | Duración | Velocidad | Evolución de Loss | Entropía 2-bit (`audit`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Recién nacido** | `asym-laser`, `D=512`, `L=12`, `V=8192` | — | — | `9.11` | `1.954 / 2.00 bits` (`97.7%`) |
| **`gen1`** | 5 épocas, `12/12`, STE directo, `lr=0.0005` | `16m 23s` (`982.69 s`) | `69–71 tok/s` | `9.11 → 6.0149 → 4.1332 → 3.4915 → 3.1075 → 2.9478` (`-67.6%`) | **`1.954 / 2.00 bits` (`97.7%`)** |
| **`gen2`** | 10 épocas, `6/12` Ladder + shuffle, `lr=0.0008` | `22m 03s` (`1322.80 s`) | `103–108 tok/s` | `3.1600 → 2.8287 → 2.5717 → ... → 1.9929 → 1.6893` (`-46.5%`, `-81.5%` acum.) | **`1.954 / 2.00 bits` (`97.7%`)** |

**Diagnóstico causal:** A pesar de reducir la pérdida un **81.5%**, la entropía de Shannon de los pesos 2-bit permaneció **idéntica hasta el tercer decimal (`1.954`)**. La razón matemática es directa:

$$\Delta w_{\text{paso}} = \text{lr} \cdot \frac{1}{T} \cdot g_w \cdot s \approx 10^{-5} \ll 0.5 \text{ (umbral de salto cuántico)}$$

Sin acumuladores continuos de momento, cada paso redondeaba de regreso al mismo código entero (`0` *bit-flips* reales). Toda la reducción de pérdida provenía exclusivamente de mover los escalares `scale`/`min` y la cabeza FP32 `lm_head`, mientras `token_embd` permanecía congelado en ruido aleatorio.

### 5.2 Motor QAT con Pesos Sombra FP32 + AdamW (`src/nn/qat.rs`)

Para desbloquear el aprendizaje estructural real del cuerpo cuantizado y los embeddings sin inflar el archivo `.gaje`, se implementó `src/nn/qat.rs` (`QatLinearShadow`, `QatEmbeddingShadow`, `QatBlockShadow`, `QatTrainerState`, `QatStepStats`):

* **Pesos maestros FP32 efímeros + momentos AdamW `(m, v)`:** Se asignan una sola vez al iniciar `train-born` y se liberan al terminar.
  * **Sobrecosto en RAM (41M params, `12/12` + `token_embd` + `lm_head`):** **`437.6 MB`** efímeros.
  * **Sobrecosto en disco / inferencia:** **`0 bytes`**.
  * **Penalización de velocidad:** **`0%`** (`71–74 tok/s`, idéntico al STE batcheado gracias a paralelismo Rayon por fila y re-cuantización *in-place* para `Q4_0`, `Q2_0`, `Q8_0` e `I2_S`).
* **Gradientes dispersos en `token_embd`:** Actualización AdamW solo sobre las filas de tokens activos en cada secuencia (`--freeze-embeddings` opcional).
* **Conteo exacto de mutaciones:** Instrumentación en tiempo real del número de `Bit-Flips` físicos en cada época.

### 5.3 Curva Completa de `gen3` (10 Épocas QAT Real) y Umbral de *Bit-Chattering*

Ejecutado con `--qat --wsd --lr 0.0005` en `12/12` capas + `token_embd` (`31m 42s`):

| Época | LR (WSD) | Loss | PPL | Bit-Flips Reales | Velocidad | Observación Dinámica |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `0.000497` | `1.6249` | `5.08` | `29,919,947` | `72 tok/s` | Arranque rápido; cuerpo y embeddings despiertan. |
| **2** | `0.000500` | `1.7126` | `5.54` | `43,742,953` | `71 tok/s` | Reorganización agresiva de códigos `Q2_0`. |
| **3 ★** | `0.000500` | **`1.3556`** | **`3.88`** | `34,373,607` | `72 tok/s` | **Mejor punto de convergencia (`best_loss`).** |
| **4** | `0.000500` | `1.5070` | `4.51` | `48,266,229` | `72 tok/s` | Inicio de *bit-chattering* por LR alto en meseta WSD. |
| **5** | `0.000500` | `2.8618` | `17.49` | **`53,365,672`** | `72 tok/s` | Pico de oscilación cuántica (>45M flips/época). |
| **6** | `0.000500` | `2.9572` | `19.24` | `38,935,771` | `72 tok/s` | Meseta turbulenta. |
| **7** | `0.000500` | `2.9447` | `19.01` | `30,115,356` | `73 tok/s` | Estabilización parcial. |
| **8** | `0.000500` | `2.5997` | `13.46` | `23,989,809` | `73 tok/s` | Recuperación de descenso. |
| **9** | `0.000276` | `2.4532` | `11.63` | `17,824,804` | `73 tok/s` | Inicio de decaimiento WSD; cae la oscilación. |
| **10** | `0.000051` | `2.0776` | `7.99` | `6,004,179` | `74 tok/s` | Consolidación limpia con LR bajo. |
| **Total** | — | — | — | **`326,538,327`** | `~72 tok/s` | **Entropía 2-bit: `1.954 (97.7%) → 1.792 (89.6%)`** |

**Conclusiones accionables extraídas de `gen3`:**
1. **Prueba física de aprendizaje discreto:** Por primera vez en un organismo Born, la auditoría confirmó que el cuerpo `Q2_0` abandonó el ruido uniforme (`1.954 → 1.792 bits`, `-8.1 pp`), formando estructura semántica real en los pesos de 2 bits.
2. **Umbral de estabilidad en `Q2_0`:** Con AdamW en QAT, `lr = 0.0005` provoca *bit-chattering* al cruzar `>45M flips/época` en la meseta estable del WSD. El régimen estable recomendado es **`lr = 0.00015 – 0.0002`**.
3. **Checkpoint automático `best_loss ★`:** Se integró guardado automático del mejor checkpoint por época en `handle_train_born` (`8d9a176`), evitando perder mínimos como la Época 3 (`Loss 1.3556 / PPL 3.88`) ante fluctuaciones posteriores.

---

## 6. Bugs Críticos Descubiertos y Corregidos

| # | Componente | Bug Descubierto | Impacto Empírico | Corrección Aplicada |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `src/bin/gaje-cli.rs` (`handle_train_born`) | `save_genomic_flat_q(..., None, 3)` no pasaba el `GTOK` embebido y forzaba `quant_format = 3` (`Q2_0`). | Tras `gen1`, el modelo guardaba `smollm2_tokenizer.gtok` (49K inglés) y generaba texto inglés corrupto. | Se pasa `Some(&tokenizer)` y se infiere `effective_quant_format` real desde `model.blocks[0].q_gen.bit_depth()` (`252b5c4`, `bb7dcdc`). |
| 2 | `src/nn/attention.rs` | Faltaba aplicar **RoPE inverso** sobre `d_k` durante el paso backward de atención. | Gradientes rotados en fase respecto a las claves originales durante el entrenamiento. | Se agregó la rotación inversa sobre `d_k` junto con el backward de `QK-Norm` (`4abd7b7`). |
| 3 | `src/bin/gaje-cli.rs` (`train-born`) | Orden determinista fijo de secuencias y escritura de etiquetas `<|im_start|>` crudas dentro de `.gmem`. | Sesgo de recencia al final de cada época y contaminación de memoria hipocampal. | Barajado determinista `StdRng::seed_from_u64(1337 + epoch)` y sanitizado de hechos `.gmem` (`bb7dcdc`). |
| 4 | `src/bin/gaje-cli.rs` + `src/io/flat_reader.rs` | Doble apertura del archivo `.gaje` (dos hilos *warm-up* concurrentes imprimiendo `0.0 GB` en mitad de stdout) + spam de `\r` en logs no interactivos. | Logs ilegibles en archivos redirigidos y lecturas redundantes de disco. | Apertura única, visualización en `MB` cuando `< 1 GB`, detección TTY (`\x1b[2K\r`) vs non-TTY (saltos de línea cada 25%) y tabla alineada (`ea92d7f`). |
| 5 | `src/bin/gaje-cli.rs` (`handle_birth`) | `intermediate_dim` no múltiplo de 32 disparaba `panic!` en la aserción de longitud de `flat_writer.rs`. | Fallo al crear perfiles compactos con `ffn_dim` arbitrario (ej. `336`). | Validación explícita `dim % 32 == 0` y `ffn_dim % 32 == 0` antes de asignar tensores (`5a8aed8`). |

---

## 7. Auditoría de Datasets, Impacto de Maestros EN/ZH y Currículo Español v1

### 7.1 Contaminación Detectada en Corpus Heredados (`data/`)

La inspección directa de los archivos previos reveló errores graves que limitaban el techo semántico de cualquier crianza:

* `data/distill/train_clean_180.jsonl`: afirmaciones factuales invertidas (`"Francia es la capital de París..."`).
* `data/distill/train_06b_60.jsonl`: alucinaciones geográficas (`"Japón es el país más poblado del mundo."`).
* `data/distill/distilled_corpus_from_3b.jsonl` y `data/unified_distilled_corpus.jsonl`: fugas de identidad de terceros (`"¡Hola! Soy Claude... creado por Anthropic"`) y respuestas truncadas a mitad de palabra.
* `data/datasets/synthetic_logic_robust.txt`: plantillas Mad-Libs degeneradas (`"garantizar garantizar..."`).
* `data/datasets/ai-culture.jsonl.gz` y `mosaic_dataset.txt`: mezcla de hebreo, alemán, italiano, Shakespeare y blogs políticos ajenos al dominio.

### 7.2 Análisis del Impacto de Maestros Entrenados en Inglés y Chino

Evaluar maestros como Qwen2.5/Qwen3 pequeños ($\le 1.5\text{B}$) para criar un organismo compacto en español reveló tres efectos cuantificables:

1. **Explosión de presión de vocabulario ($\rho = V / D$):** Heredar el vocabulario de 151,936 tokens de Qwen sobre un organismo compacto de $D=512$ produce $\rho \approx 296.75$ (hacinamiento geométrico extremo y tabla de embeddings/cabeza que eclipsa al cuerpo).
2. **Deriva léxica y *code-switching* CJK:** Los maestros $\le 1.5\text{B}$ con fuerte sesgo EN/ZH introducen calcos sintácticos, errores factuales en español y ocasionales tokens chinos cuando se destilan sin filtro estricto.
3. **Estrategia adoptada:** Desacoplar completamente el vocabulario del estudiante (GTOK español calibrado) y utilizar destilación SFT filtrada offline (o maestros mayores / fuertes en español como `Qwen3-8B`, `Gemma 3` o `Salamandra`) combinada con un currículo nativo verificado.

### 7.3 Nuevo Currículo Español Verificado (`scripts/data_processing/build_spanish_curriculum.py`)

Se implementó un generador determinista y auditable que produce dos particiones sin fuga de datos:

* **Entrenamiento:** `data/gaje_spanish_curriculum_v1.jsonl` (**`886`** secuencias ChatML).
* **Validación (Held-out):** `data/gaje_spanish_heldout_v1.jsonl` (**`46`** secuencias ChatML).
* **Total verificado:** **`932`** secuencias en **9 dominios balanceados** (identidad soberana GAJE, ciencia y física, geografía e historia verificada, programación/Rust, lógica y aritmética paso a paso, redacción/gramática, conversación cotidiana, razonamiento breve y recuperación RAG).
* **Garantías de calidad:** `0` caracteres CJK, `0` fugas de marcas de terceros, `0` truncamientos, `75%` de ejemplos con `<|im_start|>system` estándar y **`87` ejemplos RAG fundamentados** con formato `[Recuerdos relevantes]` alineado al flujo real de `.gmem`.

---

## 8. Descubrimiento de Tokens Muertos y Tokenizador Byte-Level BPE v2 (`V=5504`)

### 8.1 Diagnóstico del Tokenizador Heredado (`gtok_human_8k.bin`)

El script previo `build_human_gtok.py` insertaba palabras completas directamente en la tabla de vocabulario sin generar los *merges* intermedios de su árbol BPE. Como `GtokTokenizer::encode` en Rust arranca desde los 256 bytes UTF-8 base y aplica fusiones iterativamente, **~90% del vocabulario de `gtok_human_8k.bin` era inalcanzable**:

* Eficiencia colapsada a **`1.66 caracteres/token`**.
* Los caracteres acentuados del español (`á, é, í, ó, ú, ñ`) se fragmentaban en bytes UTF-8 crudos, provocando artefactos de reemplazo (``) durante el muestreo.

### 8.2 Solución: BPE Byte-Level Real + Recorte Exacto Múltiplo de 32

Se creó [`scripts/training/build_spanish_bpe_gtok.py`](../../scripts/training/build_spanish_bpe_gtok.py) con entrenamiento iterativo real de pares de bytes y soporte `--vocab-size 0` (ajuste automático al mayor múltiplo exacto de 32 sin rellenar con `<reserved_N>`):

| Métrica | Born v1 (`gtok_human_8k.bin`) | Born v2 (`gtok_spanish_5504_v2.bin`) | Mejora |
| :--- | :---: | :---: | :---: |
| **Vocabulario ($V$)** | `8,192` (~90% muertos) | **`5,504`** (`5,236` merges reales) | **0 `<reserved_N>`** |
| **Presión dimensional ($\rho = V/D$, $D=512$)** | `16.00` | **`10.75`** | **`-32.8%`** |
| **Tamaño del binario GTOK** | — | **`119.8 KB`** | Compacto + round-trip 100% |
| **Eficiencia (Python greedy encoder)** | `1.66 chars/tok` | **`2.69 chars/tok`** *(aún mayor en Rust)* | **`+62%`** |
| **Tokens del currículo train (886 seqs)** | `158,571 tokens` | **`97,489 tokens`** | **`-38.5%` tiempo/época** |
| **Tamaño `.gaje` (`D=512, L=12`)** | `45.80 MB` | **`35.25 MB`** (`38.29M` params) | **`-23.0%`** |
| **Peak RSS en inferencia** | `59.43 MB` | **`49.08 MB`** | **`-17.4%`** |
| **Velocidad de inferencia CPU** | `148.18 tok/s` | **`165.09 tok/s`** *(pico `182.34 tok/s`)* | **`+11.4%`** |
| **Arranque en frío (`mmap`)** | — | **`1.31 ms`** | Sub-2 ms |

Certificación física del nuevo recién nacido `models/born/gaje_asym_512_bpe_v2.gaje`: `0 NaN/Inf`, veredicto `APTO Q4_0`, `35.25 MB` en disco, `38.29M` parámetros.

---

## 9. Suite de Certificación Multi-Perfil (`tests/test_born_profiles_certification.rs`)

Se incorporó una suite de integración dedicada que verifica calibración de activaciones RMS, calibración de entropía inicial $\text{CE}_0 \approx \ln(V)$, convergencia bajo QAT real (6 pasos), conteo de *bit-flips* y fidelidad *round-trip* de persistencia `.gaje` en los 3 perfiles modernos.

### Resultados Empíricos (`cargo test --offline --release --test test_born_profiles_certification -- --nocapture`)

Configuración controlada: `D=128`, `L=4`, `V=512` ($\ln(512) = 6.2383$), `GQA 8:2`, `QK-Norm`, `ffn_dim = 352` (`% 32 == 0`), 6 pasos QAT AdamW:

| Perfil | Tamaño `.gaje` | Throughput QAT | Loss Inicial ($\approx 6.2383$) | Loss Final (6 pasos) | Reducción | Bit-Flips Reales | Round-Trip Binario |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`asym-laser`** *(Propuesta B)* | `1.91 MB` | `1,437.3 tok/s` | `6.2631` (`+0.025`) | `3.6228` | **`-42.2%`** | `164,453` | ✅ Exacto |
| **`bitnet-born`** *(Propuesta A)* | `1.84 MB` | `539.0 tok/s` | `6.3260` (`+0.088`) | `3.2734` | **`-48.3%`** | `78,698` | ✅ Exacto |
| **`q4-modern`** *(Propuesta C)* | `2.04 MB` | `2,110.3 tok/s` | `6.2220` (`-0.016`) | `3.1785` | **`-48.9%`** | `565,116` | ✅ Exacto |

### Estado Completo de la Batería de Validación (Commit `5a8aed8`)

* `cargo test --offline --release --test test_born_profiles_certification -- --nocapture` — **2/2 OK** (`0.99 s`)
* `cargo test --offline --lib nn::llm::birth::tests` — **3/3 OK** (`0.16 s`)
* `cargo test --offline --lib nn::qat::tests` — **2/2 OK** (`0.36 s`)
* `cargo test --offline --lib nn::linear::tests` — **10/10 OK** (`0.00 s`)
* `cargo test --offline --test test_born_training_viability` — **1/1 OK**
* `cargo build --offline --release --bin gaje-cli` — **0 warnings, 0 errors**

---

## 10. Receta Reproducible para Crianza v2 (`gen1` Español Estable)

Con el recién nacido `models/born/gaje_asym_512_bpe_v2.gaje` (`V=5504`, `35.25 MB`, inicialización Truncated Normal `±2σ` + µP), el currículo limpio (`886` train + `46` held-out) y el motor QAT estabilizado con `best_loss ★`, el siguiente paso recomendado es lanzar `v2 gen1` evitando la zona de *bit-chattering* descubierta en `gen3`:

```bash
# 1. (Opcional) Reproducir tokenizador BPE exacto V=5504 sin tokens reservados
python3 scripts/training/build_spanish_bpe_gtok.py \
  --output data/gtok_spanish_5504_v2.bin \
  --vocab-size 0

# 2. (Opcional) Reproducir nacimiento v2 Asym-Laser (35.25 MB, 38.29M params)
./target/release/gaje-cli birth \
  --name gaje_asym_512_bpe_v2 \
  --output models/born/gaje_asym_512_bpe_v2.gaje \
  --arch-profile asym-laser \
  --dim 512 --layers 12 --heads 8 --kv-heads 2 --ffn-dim 1344 \
  --vocab-size 5504 --qk-norm true \
  --tokenizer data/gtok_spanish_5504_v2.bin \
  --seed 42

# 3. Crianza v2 gen1 con QAT real estable (lr=0.00018, WSD, guardado automático best_loss ★)
./target/release/gaje-cli train-born \
  --model models/born/gaje_asym_512_bpe_v2.gaje \
  --output models/born/gaje_asym_512_bpe_v2_gen1.gaje \
  --dataset data/gaje_spanish_curriculum_v1.jsonl \
  --epochs 10 \
  --lr 0.00018 \
  --qat true --wsd true \
  --weight-decay 0.01

# 4. Auditar integridad, entropía 2-bit y rendimiento tras la crianza
./target/release/gaje-cli audit models/born/gaje_asym_512_bpe_v2_gen1.gaje
./target/release/gaje-cli benchmark --model models/born/gaje_asym_512_bpe_v2_gen1.gaje
```

### Criterios de Éxito Empírico para `v2 gen1`
* **Estabilidad QAT:** `Bit-Flips` controlados por debajo de `~35M/época` sin rebote de *loss* en la meseta WSD.
* **Estructura en 2-bit:** Caída progresiva de entropía de Shannon desde `~1.95` hacia `< 1.80 bits` sin saturación (`0 NaN/Inf`).
* **Evaluación Generativa (Mandato `CE_VS_GENERATION`):** Validar coherencia real en español y recuperación RAG sobre `data/gaje_spanish_heldout_v1.jsonl`, nunca basarse únicamente en la pérdida de entrenamiento.
