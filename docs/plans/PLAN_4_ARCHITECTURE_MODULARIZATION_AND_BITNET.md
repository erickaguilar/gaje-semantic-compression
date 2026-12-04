# Plan 4 — Limpieza Arquitectónica, Catálogo HF y Soporte Opcional BitNet b1.58 (`I2_S`)

**Prerrequisito:** Planes 1–3 avanzados o completados  
**Prioridad:** P1 / P2  
**Objetivo:** Reducir la complejidad del núcleo, alinear distribución/documentación y ofrecer una ruta sub-2-bit genuinamente funcional mediante pesos ternarios nativos `BitNet b1.58`.

---

## Tareas

1. **Aislar módulos experimentales detrás de `--features experimental`**
   - Añadir `experimental = []` en `Cargo.toml` (fuera de `default`).
   - Mover detrás de `#[cfg(feature = "experimental")]` en `src/compute/mod.rs`, `src/nn/mod.rs` y `src/core/mod.rs` los módulos experimentales/congelados: `bf2`, `gaussian_beam`, `prime_topology`, `symplectic`, `lagrangian`, `sintergic`, `mcts`, `spiking`, `evolution_bitwise`, `quantum_codebook`, `quantum_tokenizer` y `distiller`.
   - Reescribir comentarios y docstrings en módulos del núcleo usando terminología matemática estándar.
2. **Alinear catálogo de Hugging Face (`eaguilar/gaje-models`), `downloader.rs` y docs**
   - Actualizar `src/io/downloader.rs` para apuntar a nombres reales `.gaje` publicados y verificados en Hugging Face (eliminando los `404` actuales en `pull pico` / `nano` / `prime`).
   - Sincronizar `README.md` y `docs/meta/EMPIRICAL_TRUTH_STATE.md` con métricas medidas reales y archivar ramas obsoletas (`android`, `linux`, `windows`, etc.).
3. **Mejorar `embed_text` (RAG) para soporte multilingüe real**
   - En `src/nn/llm/forward.rs`: sustituir la lista fija mínima de *stopwords* (ES/EN) por ponderación configurable / IDF calculable junto a `.mu.bin` en `gaje-cli calibrate-mu`.
4. **Extensión opcional: soporte nativo BitNet b1.58 (`I2_S` ternario $\{-1, 0, +1\}$)**
   - Añadir `QuantFormat::I2_S = 4` en `src/io/header/flat.rs` y `WeightStorage::BitNetI2S` en `src/nn/linear/storage.rs`.
   - Soportar importación desde GGUF `I2_S` (`microsoft/BitNet-b1.58-2B-4T`, `BitNet-embedding-270M`) con kernel NEON basado en sumas/restas sin multiplicaciones.
   - Integrar el formato con `gaje-server`, MCP y la memoria asociativa `.gmem`.

---

## Criterios de Verificación

- Compilación limpia tanto en perfil núcleo (`--no-default-features --features native`) como con `--features "native,gpu,experimental"`.
- `gaje-cli pull` descarga e infiere correctamente los modelos oficiales listados en `README.md`.
- (Si se implementa la extensión BitNet) `BitNet-b1.58` o `BitNet-embedding-270M` ejecuta en Pixel 9 con paridad verificada frente a `bitnet.cpp`.
