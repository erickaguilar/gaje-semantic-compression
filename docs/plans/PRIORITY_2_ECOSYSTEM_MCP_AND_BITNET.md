# Prioridad 2 — Ecosistema OpenAI/MCP, RAG Multilingüe y Certificación BitNet b1.58 Nativo

**Estado:** Implementado y Verificado Localmente (Post-Prioridad 1 `c3bd0e1`; pendiente solo benchmark externo con el GGUF `microsoft/BitNet-b1.58-2B-4T` cuando se descargue en red abierta)  
**Prioridad:** P1 — Diferenciación de producto e interoperabilidad con el ecosistema de agentes  
**Prerrequisito:** Prioridad 1 (al menos paridad `Q4_0` y catálogo saneado en curso)  
**Objetivo:** Convertir a `gaje-cli` en un nodo edge plug-and-play compatible con clientes OpenAI y agentes MCP de memoria completa, superar las limitaciones léxicas del extractor RAG actual y certificar el soporte **BitNet b1.58 (`I2_S`)** sobre pesos entrenados nativamente en 1.58 bits.

> **Resumen de Implementación y Pruebas Verificadas (0 warnings):**
> - **Capa OpenAI (`src/server/openai.rs`, `tests/test_openai_compat.rs`):** `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE `chat.completion.chunk` + `[DONE]` y no-streaming con `usage`, `stop`, `X-GAJE-Use-Memory` / `gaje_memory` + `X-GAJE-Memory-Status`), `POST /v1/embeddings` (batch con whitening `.mu.bin` y normalización $\ell_2$) y autenticación opcional `--api-key` (`Authorization: Bearer`, `401`/`200` verificados).
> - **Estación de Memoria MCP Completa (`src/server/mcp.rs`, `tests/test_mcp_server.rs`):** 6 herramientas (`gmem_query`, `gmem_store`, `gmem_list`, `gmem_delete`, `gmem_consolidate`, `gmem_stats`), recursos (`gmem://status`, `gmem://niches/{niche}`) y modo autónomo embebido `gaje-cli mcp --model <ruta.gaje>` con `stdout` 100% limpio para JSON-RPC 2.0 (8/8 tests pasando).
> - **RAG Multilingüe Híbrido (`src/compute/rag.rs`, `src/compute/island.rs`, `src/cli/tools.rs`):** Trait `TextEmbedder` + `InputEmbeddingMeanPool`, tabla `IdfTable` multilingüe exportada automáticamente en `calibrate-mu` (`.idf.json`), índice compacto `Bm25Index` + `rrf_fuse` y `IslandOrchestrator::retrieve_context_hybrid`.
> - **Arquitectura BitNet b1.58 Nativa (`src/compute/kernels/activation.rs`, `src/nn/block/`, `src/io/arch.rs`, `src/io/header/flat.rs`, `src/io/flat_writer.rs`, `src/io/flat_reader.rs`, `src/compute/quantize/genomize.rs`, `tests/test_bitnet_arch.rs`):** `relu2_glu`, `SubLN` (`attn_sub_norm` y `ffn_sub_norm`) con round-trip `.gaje` v2, `ModelFamily::BitNet = 8` y transcodificación ternaria exacta `transcode_ternary_f32_to_i2_s` sin distorsión de escala por ceros (2/2 tests pasando).
> - **Pendiente externo:** Descargar `microsoft/BitNet-b1.58-2B-4T` GGUF en red abierta para exportar y generar el reporte `docs/reports/BITNET_B158_2B_CERTIFICATION.md`.

---

## 1. Motivación y Oportunidad Estratégica

Hoy GAJE ya demuestra ventajas medibles sobre motores generalistas en **huella de RAM (`~2.6×` menor Peak RSS)**, **arranque `mmap` sub-15 ms** e **integración nativa de `.gmem` + MCP en un único binario Rust**. Sin embargo, su valor queda parcialmente encerrado por tres limitaciones de ecosistema:

1. **API HTTP propietaria:** [`src/server/mod.rs`](../../src/server/mod.rs) expone rutas `/api/chat`, `/api/chat/stream`, `/api/models`, `/api/memory/*`, pero carece de endpoints estándar **OpenAI (`/v1/chat/completions`, `/v1/models`, `/v1/embeddings`)**, impidiendo conectar herramientas ya existentes (Open WebUI, Continue, Cursor, LiteLLM, SDKs de Python/TS).
2. **Puente MCP parcial y RAG limitado a stopwords ES/EN:** [`src/server/mcp.rs`](../../src/server/mcp.rs) solo expone `gmem_store` y `gmem_query` (aunque el servidor ya soporta listar, borrar y consolidar memoria), y `embed_text` en [`src/nn/llm/forward.rs`](../../src/nn/llm/forward.rs) atenúa ruido mediante una lista fija pequeña de *stopwords* en español e inglés.
3. **BitNet `I2_S` aún sin modelo nativo certificado:** El formato `I2_S`, los decodificadores `TQ2_0`/`I2_S`/`BF16` y el kernel NEON sin multiplicaciones están validados matemáticamente ([`docs/reports/SOVEREIGN_STACK_AND_BITNET_E2E_CERTIFICATION.md`](../reports/SOVEREIGN_STACK_AND_BITNET_E2E_CERTIFICATION.md)), pero falta ejecutar y certificar un organismo **entrenado nativamente en 1.58 bits** (`microsoft/BitNet-b1.58-2B-4T`).

---

## 2. Alcance Extendido y Líneas de Mejora

### 2.1 Capa de Compatibilidad OpenAI en `gaje-cli serve`
- **Archivos objetivo:** [`src/server/mod.rs`](../../src/server/mod.rs), [`src/server/api.rs`](../../src/server/api.rs), [`src/server/streaming.rs`](../../src/server/streaming.rs), nuevo módulo `src/server/openai.rs`.
- **Endpoints a implementar:**
  1. `GET /v1/models`: Lista los modelos `.gaje` descubiertos en `models/production/` y el modelo activo en el esquema estándar `{ object: "list", data: [{ id, object: "model", created, owned_by: "gaje" }] }`.
  2. `POST /v1/chat/completions`:
     - Soporte completo para `messages` (`system`, `user`, `assistant`), aplicando la resolución soberana de plantilla desde `FlatHeaderV2` / `GTOK` (Cero Heurísticas, según [`docs/guides/CHAT_TEMPLATES_AND_TOKEN_DICTIONARY_GUIDE.md`](../guides/CHAT_TEMPLATES_AND_TOKEN_DICTIONARY_GUIDE.md)).
     - Parámetros: `model`, `temperature`, `top_p`, `max_tokens`, `stop`, `seed`, `stream` (`true`/`false`).
     - Streaming SSE conforme a la especificación (`data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"..."},"finish_reason":null}]}\n\n` y cierre `data: [DONE]\n\n`).
     - Respuesta no-streaming con bloque `usage` real (`prompt_tokens`, `completion_tokens`, `total_tokens`).
     - **Extensión soberana `.gmem`:** Soportar `x-gaje-use-memory: true` (header HTTP) o campo opcional `gaje_memory: { enabled, top_k, niche }` en el JSON, retornando la telemetría canónica de 6 estados en un campo opcional `gaje_telemetry` o cabecera `X-GAJE-Memory-Status` sin romper clientes estrictos.
  3. `POST /v1/embeddings`: Expone el vector normalizado $\ell_2$ (y whitened si existe `.mu.bin`) de `embed_text`, permitiendo usar GAJE como proveedor de embeddings ultrarrápidos ($< 0.5\text{ ms}$) en pipelines locales.
  4. **Autenticación opcional (`--api-key`):** Validación `Authorization: Bearer <token>` cuando el usuario levanta `gaje-cli serve --host 0.0.0.0` en red local o túnel.

### 2.2 Estación de Memoria MCP Completa y Modo Autónomo
- **Archivos objetivo:** [`src/server/mcp.rs`](../../src/server/mcp.rs), [`src/bin/gaje-cli.rs`](../../src/bin/gaje-cli.rs), [`tests/test_mcp_server.rs`](../../tests/test_mcp_server.rs).
- **Ampliación de herramientas MCP (`tools/list` y `tools/call`):**
  - Mantener: `gmem_store`, `gmem_query`.
  - Añadir:
    - `gmem_list`: Lista recuerdos por nicho (`conversational`, `episodic`, `documental`), paginados y con metadatos (ID, timestamp, preview).
    - `gmem_delete`: Elimina un recuerdo específico por `(niche, id)` con persistencia atómica.
    - `gmem_consolidate`: Ejecuta deduplicación semántica y compactación de índices `.gmem`, devolviendo conteo de eliminados y espacio recuperado.
    - `gmem_stats`: Devuelve métricas del estado actual (cantidad de recuerdos por nicho, archivo `.mu.bin` activo, latencia última consulta, modelo cargado).
- **Recursos MCP (`resources/list`, `resources/read`):**
  - `gmem://status` — estado del servidor, modelo activo y calibración de whitening.
  - `gmem://niches/{niche}` — vista de solo lectura de los hechos persistidos en un nicho.
- **Modo MCP embebido (`gaje-cli mcp --model <path>`):**
  - Permitir que un agente (Claude Desktop, Antigravity, Cursor, IDE) invoque `gaje-cli mcp --model models/production/smollm2_135m.gaje` directamente por stdio **sin exigir levantar manualmente `gaje-cli serve` en otra terminal**, cargando el modelo y `.gmem` en modo zero-copy dentro del propio proceso MCP (manteniendo `--server-url` para el modo cliente hacia un servidor ya activo).

### 2.3 Evolución del Extractor RAG (`embed_text`) y Búsqueda Híbrida
- **Archivos objetivo:** [`src/nn/llm/forward.rs`](../../src/nn/llm/forward.rs), [`src/compute/island.rs`](../../src/compute/island.rs), [`src/io/gmem.rs`](../../src/io/gmem.rs), [`src/cli/tools.rs`](../../src/cli/tools.rs).
- **Mejoras en tres capas:**
  1. **Ponderación IDF multilingüe (sin lista fija ES/EN):**
     - Extender `gaje-cli calibrate-mu` para calcular junto al vector de centrado $\boldsymbol{\mu}$ un vector ligero de pesos **IDF / frecuencia inversa por token ID** (persistido en `.idf.bin` o en una versión extendida de `.mu.bin`), eliminando el sesgo de la lista hardcodeada de *stopwords* y habilitando soporte natural para ES, EN, ZH, FR, DE, PT y código fuente.
     - Proveer fallback configurable por archivo JSON/TOML cuando no exista `.idf.bin`.
  2. **Recuperación Híbrida (Vectorial Whitened + BM25 ligero con RRF):**
     - Añadir un índice léxico invertido compacto en memoria al cargar `.gmem` y fusionar los rankings de similitud coseno ($\boldsymbol{\mu}+\ell_2$) y coincidencia exacta de entidades/números/acrósticos vía **Reciprocal Rank Fusion (RRF)**.
     - Especialmente útil para códigos, nombres propios, versiones, fechas y términos técnicos donde el *mean pooling* pierde especificidad.
  3. **Interfaz opcional de Encoder Satélite (Plug-in limpio):**
     - Definir un trait `TextEmbedder` en `src/compute/rag.rs` con dos implementaciones: `InputEmbeddingMeanPool` (por defecto, `0 MB` RAM extra, `< 0.5 ms`) y una futura implementación opcional para encoder compacto dedicado (`BitNet-embedding-270M` o `E5-small` en `.gaje`) para resolver paráfrasis pura sin solapamiento léxico cuando el usuario opte por ello.

### 2.4 Certificación End-to-End de BitNet b1.58 Nativo (`I2_S`)
- **Archivos objetivo:** [`src/io/arch.rs`](../../src/io/arch.rs), [`src/io/config.rs`](../../src/io/config.rs), [`src/io/gguf/loader/`](../../src/io/gguf/loader/), [`src/nn/block/forward.rs`](../../src/nn/block/forward.rs), [`src/compute/kernels/activation.rs`](../../src/compute/kernels/activation.rs), [`src/compute/kernels/genomic.rs`](../../src/compute/kernels/genomic.rs).
- **Brechas arquitectónicas específicas de `microsoft/BitNet-b1.58-2B-4T` a implementar:**
  1. **Sub-LayerNorm (`attn_sub_norm` y `ffn_sub_norm`):** BitNet b1.58 aplica RMSNorm adicionales antes de `o_proj` y `down_proj`. Añadir soporte en `ArchitectureDescriptor` (`FlatHeaderV2`), cargador GGUF y `RustGenomicBlock::forward_core`.
  2. **Activación `ReLU²` (Squared ReLU):** Implementar `relu2_glu` / `relu2` en `src/compute/kernels/activation.rs` y despacharlo vía `act_fn = "relu2"` en `RustGenomicBlock`.
  3. **Escala por tensor vs. por bloque en `I2_S`:** Verificar la convención exacta de empaquetado de `BitNet-b1.58-2B-4T` en GGUF (`I2_S` con escala global al final del tensor vs. `TQ2_0` por bloque de 256) y preservar las escalas exactas sin re-cuantizar.
  4. **Benchmark oficial BitNet en Pixel 9 (`aarch64`) y `x86_64`:**
     - Comparar `BitNet-b1.58-2B-4T` en GAJE (`.gaje I2_S`, tamaño esperado ~`500–650 MiB` con embeddings `Q8_0`/`FP16`) frente a `bitnet.cpp` y frente a `Qwen2.5-1.5B Q4_0` en:
       - Coherencia factual (20 prompts bilingües).
       - Perplejidad (PPL).
       - Peak RSS, tiempo de carga `mmap` y `tok/s` en CPU móvil.
     - Documentar resultados en `docs/reports/BITNET_B158_2B_CERTIFICATION.md`.

---

## 3. Especificación BDD (Given-When-Then)

```gherkin
Feature: Interoperabilidad OpenAI, MCP Completo y BitNet Nativo

  Scenario: Cliente OpenAI estándar consume gaje-cli serve con streaming SSE
    Given "gaje-cli serve --port 8080" activo con "smollm2_135m.gaje"
    When envío POST /v1/chat/completions con stream=true y formato messages estándar
    Then recibo chunks SSE válidos con delta.content y terminador "data: [DONE]"
    And la respuesta es compatible con el SDK oficial de OpenAI sin adaptadores

  Scenario: Ciclo CRUD completo de memoria vía MCP autónomo
    Given un proceso "gaje-cli mcp --model models/production/smollm2_135m.gaje" sin servidor HTTP externo
    When un cliente MCP ejecuta gmem_store, gmem_list, gmem_query, gmem_consolidate y gmem_delete
    Then todas las llamadas responden JSON-RPC 2.0 válido con persistencia verificada en disco

  Scenario: RAG multilingüe ponderado por IDF recupera entidades técnicas
    Given una isla documental con entradas en español, inglés y términos técnicos ("AVX2", "RoPE", "100°C")
    When consulto con recuperación híbrida (whitened + BM25/RRF)
    Then el recall@1 iguala o supera el baseline en ES/EN y mejora >= 15% en consultas multilingües/técnicas

  Scenario: Inferencia coherente en BitNet b1.58 2B nativo
    Given "bitnet_b158_2b.gaje" exportado desde GGUF oficial "microsoft/BitNet-b1.58-2B-4T"
    When ejecuto auditoría y batería factual (temp=0.0) en Pixel 9
    Then "gaje-cli audit" reporta 0 NaN/Inf y formato "I2_S"
    And el modelo genera respuestas coherentes sin colapso PTQ con Peak RSS < 900 MiB
```

---

## 4. Criterios de Aceptación y Verificación

- **OpenAI API:** Suite nueva `tests/test_openai_compat.rs` cubriendo `/v1/models`, `/v1/chat/completions` (streaming y no-streaming), `/v1/embeddings`, `stop` tokens y autenticación `--api-key`.
- **MCP completo:** Ampliación de [`tests/test_mcp_server.rs`](../../tests/test_mcp_server.rs) y [`tests/test_sovereign_stack_e2e.rs`](../../tests/test_sovereign_stack_e2e.rs) validando las 6 herramientas MCP, 2 recursos y modo embebido `--model`.
- **RAG IDF + Híbrido:** Tests unitarios en `src/compute/island.rs` y benchmark de recall en 3+ idiomas (ES, EN, FR/DE/código).
- **BitNet b1.58 nativo:** Reporte reproducible `docs/reports/BITNET_B158_2B_CERTIFICATION.md` con paridad de logits (`CosSim >= 0.98` vs `bitnet.cpp`), `tok/s`, Peak RSS y salidas textuales verificadas.

```bash
CARGO_BUILD_JOBS=2 cargo test --test test_openai_compat --test test_mcp_server --test test_sovereign_stack_e2e
./target/release/gaje-cli export-flat models/source/bitnet-b1.58-2B-4T.gguf --quant-format 4 -o models/production/bitnet_b158_2b.gaje
./target/release/gaje-cli audit models/production/bitnet_b158_2b.gaje
```

---

## 5. Riesgos y Mitigaciones

- **Riesgo:** `tiny_http` en streaming concurrente o clientes OpenAI que envían peticiones en paralelo mientras el modelo tiene un `RwLock` exclusivo.  
  **Mitigación:** Encolar de forma ordenada las peticiones de inferencia (o responder `429 Too Many Requests` / `Retry-After` configurable cuando el límite de cola se exceda) manteniendo estabilidad térmica en dispositivos edge.
- **Riesgo:** `BitNet-b1.58-2B-4T` requiere variantes de normalización (`SubLN`) y activación (`ReLU²`) que no deben degradar modelos `Llama`/`Qwen`/`SmolLM2`.  
  **Mitigación:** Controlar `SubLN` y `relu2` estrictamente desde flags explícitos de `ArchitectureDescriptor` (con defaults `false` / `silu` para arquitecturas existentes).
