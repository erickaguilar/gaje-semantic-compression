# 🧬 Guía de Cuantización y Operación de Qwen3 como Modelo Maestro (Teacher) para Nacimiento (*Born*)

Esta guía establece el protocolo técnico y operativo para preparar, cuantizar y utilizar la familia **Qwen3** como **Modelo Maestro (Teacher / Progenitor)** en los procesos de nacimiento (*Born*), destilación neuronal directa (*DNI*) y generación de corpus curado en el ecosistema **GAJE (Genomic Adaptive Joint Embedding)**.

> [!IMPORTANT]
> **Alineación con la Verdad Empírica Vigente:**
> Esta guía sigue los hallazgos certificados en [`docs/meta/EMPIRICAL_TRUTH_STATE.md`](../meta/EMPIRICAL_TRUTH_STATE.md), [`docs/research/BORN_BREEDING_Q4_TRANSFER_AND_CRIANZA_PROTOCOL.md`](../research/BORN_BREEDING_Q4_TRANSFER_AND_CRIANZA_PROTOCOL.md) y [`docs/research/CE_VS_GENERATION.md`](../research/CE_VS_GENERATION.md). En particular:
> - **Atención protegida en Q4_0:** `Q2_0`/`Q3_0` homogéneo en capas de atención colapsa la coherencia semántica. El estándar certificado para producción y transferencia es **Q4_0** con embeddings/`lm_head` preservados (**FP32** o **Q8_0**).
> - **Presión de vocabulario ($\rho = V/D \le 16$):** en organismos *Born* compactos ($D \in [256, 512]$), usar un vocabulario calibrado (`GTOK 4K`) evita el hacinamiento vectorial que ocurre al mapear 151,936 tokens en dimensiones pequeñas.
> - **Evaluación generativa obligatoria:** bajar la entropía cruzada (CE) no garantiza buena generación; toda crianza debe validarse con generación real y `gaje-cli audit`.

---

## 1. Fundamentos y Rol del Maestro en GAJE

En el flujo de nacimiento y crianza de un organismo `.gaje`:
* **El Alumno (*Student* / Organismo *Born*):** Se inicializa desde cero con `gaje-cli birth` en formato binario plano `.gaje` v2 (`FlatHeaderV2`), opcionalmente con hipocampo congénito `.gmem` (`--with-memory`).
* **El Maestro (*Teacher* / Progenitor):** Aporta distribuciones calibradas (*soft-labels*) para destilación DNI (`gaje-cli distill`) o pares pregunta-respuesta limpios para entrenamiento por secuencia (`gaje-cli train-born`). Se mantiene en precisión preservativa (**FP16/BF16**, **Q8_0** o **Q4_K_M** / **Q4_0 + Q8_0 `lm_head`**) para no degradar la señal de transferencia.

---

## 2. Variantes Recomendadas de la Familia Qwen3

| Modelo Maestro | Parámetros | Tamaño aprox. GGUF (`Q4_K_M`) | Entorno Recomendado |
| :--- | :---: | :---: | :--- |
| **Qwen3-4B** | 4.0B | ~2.5 GB | Laptops / estaciones ligeras (8–12 GB RAM) |
| **Qwen3-8B** | 8.2B | ~4.8 – 5.2 GB | Estaciones locales (12–16 GB RAM, CPU AVX2 o GPU Vulkan) |
| **Qwen3-14B** | 14.8B | ~9.0 GB | Workstation / GPU dedicada ($\ge 16$ GB VRAM) |
| **Qwen3-32B** | 32.8B | ~19 – 20 GB | Servidor / GPU ($\ge 24$ GB VRAM) o generación offline en nube |

Para desarrollo local en equipos con 12–16 GB de RAM, **`Qwen3-8B`** (o **`Qwen3-4B`** si el maestro y el alumno conviven en memoria durante `distill`) ofrece el mejor equilibrio entre calidad semántica y huella de memoria.

---

## 3. Preparación y Transmutación del Maestro

### Opción A: Descargar el GGUF del Maestro (`Q4_K_M` o `Q8_0`)
```bash
huggingface-cli download Qwen/Qwen3-8B-GGUF Qwen3-8B-Q4_K_M.gguf \
  --local-dir models/source/ --local-dir-use-symlinks False
```

### Opción B: Transmutar el Maestro a Formato Nativo `.gaje` (`Q4_0` + `Q8_0` en `lm_head`)
Usando el CLI soberano en Rust (`gaje-cli export-flat`), sin scripts externos:

```bash
cargo run --release --bin gaje-cli -- export-flat \
  models/source/Qwen3-8B-Q4_K_M.gguf \
  -o models/production/qwen3_8b_teacher.gaje \
  --quant-format 1 \
  --lm-head-quant 2 \
  --preserve-high-prec \
  --report
```

* `--quant-format 1`: cuantización `Q4_0` en bloques compactos.
* `--lm-head-quant 2`: preserva `lm_head` en `Q8_0` para evitar degradación de logits.
* `--preserve-high-prec`: mantiene en `Q8_0` las capas sensibles que el GGUF original conservaba en alta precisión.
* `--report`: imprime RMSE y similitud coseno frente al GGUF origen.

---

## 4. Arquitectura de Nacimiento (*Born*) y Crianza

```text
 ┌───────────────────────────────────────────────────────────┐
 │            MAESTRO / CONSEJO (Qwen3-8B / Multi)           │
 │       Logits calibrados (T = 1.5–2.0) o Corpus limpio     │
 └─────────────────────────────┬─────────────────────────────┘
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
     [Flujo 1: DNI Online]           [Flujo 2: Corpus Per-Secuencia]
   `gaje-cli distill` (KL+CE)       JSONL ChatML limpio por pareja
               │                               │
               └───────────────┬───────────────┘
                               ▼
 ┌───────────────────────────────────────────────────────────┐
 │          ALUMNO BORN (`models/born/<nombre>.gaje`)        │
 │  Geometría calibrada + `FlatHeaderV2` + Hipocampo `.gmem` │
 └───────────────────────────────────────────────────────────┘
```

### Función de Pérdida en Destilación Online (`gaje-cli distill`)
$$\mathcal{L}_{\text{total}} = (1 - \alpha) \cdot \mathcal{L}_{\text{CE}}(y, \hat{y}_S) + \alpha \cdot T^2 \cdot \mathcal{D}_{\text{KL}}(p_T \,||\, p_S)$$

* `--alpha 0.7`: ponderación entre divergencia KL (`1.0`) y SFT/CE (`0.0`).
* `--temperature 2.0`: suavizado softmax para transferir la distribución secundaria del maestro.
* **Consejo multi-maestro:** `gaje-cli distill` admite múltiples maestros repitiendo `-t` (p. ej. `-t maestro_a.gaje -t maestro_b.gaje`).

> [!NOTE]
> **Sobre CoT (`<think>`) en modelos pequeños ($\le 1\text{B}$):**
> Los experimentos en [`docs/research/COT_GMEM_EMPIRICAL_EVALUATION.md`](../research/COT_GMEM_EMPIRICAL_EVALUATION.md) mostraron que forzar razonamiento libre extenso en modelos muy compactos induce colapso. Usa el modo *thinking* de Qwen3 del lado del maestro para **curar respuestas concisas y verificadas** en formato ChatML por secuencia, no para entrenar cadenas largas sin estructura en organismos micro.

---

## 5. Recetario Paso a Paso para Crear un `.gaje` *Born*

### Paso 1: Compilar `gaje-cli` en modo Release
```bash
cargo build --release --bin gaje-cli
```

### Paso 2: Nacimiento del Organismo (`gaje-cli birth`)
Siguiendo la geometría de referencia del protocolo de crianza (`D=384, L=12, H=6, FFN=1024, V=4096`, $\rho = 10.6 \le 16$) con memoria congénita `.gmem`:

```bash
./target/release/gaje-cli birth \
  --name "qwen3_born_384" \
  --dim 384 \
  --layers 12 \
  --heads 6 \
  --ffn-dim 1024 \
  --vocab-size 4096 \
  --tokenizer data/gtok_human_4k.bin \
  --with-memory \
  --output models/born/qwen3_born_384.gaje
```

*(Si no existe aún `data/gtok_human_4k.bin`, se puede generar con [`scripts/training/build_human_gtok.py`](../../scripts/training/build_human_gtok.py), o bien omitir `--tokenizer` y ajustar `--vocab-size` al tokenizador deseado teniendo presente la presión $\rho = V/D$.)*

### Paso 3: Auditoría Post-Nacimiento (Obligatoria)
```bash
./target/release/gaje-cli models inspect models/born/qwen3_born_384.gaje
./target/release/gaje-cli audit models/born/qwen3_born_384.gaje
```
Criterio: `0 NaNs`, `0 Infs` y cabecera `FlatHeaderV2` íntegra.

### Paso 4: Crianza / Destilación

#### Modalidad 4A — Destilación DNI Directa con Maestro(s) (`gaje-cli distill`)
```bash
./target/release/gaje-cli distill \
  --teacher models/production/qwen3_8b_teacher.gaje \
  --student models/born/qwen3_born_384.gaje \
  --dataset data/genesis_conversational_corpus.jsonl \
  --epochs 3 \
  --lr 0.001 \
  --alpha 0.7 \
  --temperature 2.0 \
  --gpu \
  --output models/born/qwen3_born_384_distilled.gaje
```

#### Modalidad 4B — Entrenamiento SFT sobre Corpus Curado por Secuencia (`gaje-cli train-born`)
Si prefieres generar primero un corpus JSONL limpio en ChatML con el maestro (en CPU/GPU o nube) y luego entrenar al alumno con *layer-wise decay* y *ladder training*:

```bash
./target/release/gaje-cli train-born \
  --model models/born/qwen3_born_384.gaje \
  --dataset data/genesis_conversational_corpus.jsonl \
  --epochs 10 \
  --lr 0.002 \
  --lr-decay 0.95 \
  --gclip 1.0 \
  --train-layers 6 \
  --gpu \
  --output models/born/qwen3_born_384_trained.gaje
```

### Paso 5: Certificación Generativa y Auditoría Final
```bash
# 1. Integridad numérica
./target/release/gaje-cli audit models/born/qwen3_born_384_trained.gaje

# 2. Prueba generativa con sampler calibrado (evitar T=0 puro sin penalty)
./target/release/gaje-cli chat \
  --model models/born/qwen3_born_384_trained.gaje \
  --prompt "Hola, ¿quién eres y qué puedes hacer?" \
  --temperature 0.4 \
  --repetition-penalty 1.1 \
  --max-tokens 96
```

---

## 6. Buenas Prácticas y Resolución de Problemas

* **Nunca entrenar sobre `.txt` en stream concatenado:** usar siempre pares delimitados por secuencia en formato ChatML (`<|im_start|>user ... <|im_end|>`).
* **Vocabulario compartido en `distill`:** si se usa destilación KL de logits (`--alpha > 0`), el maestro y el alumno deben compartir el espacio de vocabulario o mapearse mediante un corpus offline (`train-born`) cuando el alumno usa `GTOK 4K`.
* **Estabilidad en GPU/RAM local:** si hay presión de memoria en `distill`, omitir `--gpu` o separar el flujo en generación offline con Qwen3 + `gaje-cli train-born --train-layers <N>`.
* **Estabilidad de gradientes:** conservar `lr ≤ 0.002`, `--lr-decay 0.95` y `--gclip 1.0`, validando en cada etapa que el porcentaje de respuestas degeneradas sea `0%` antes de escalar épocas.
