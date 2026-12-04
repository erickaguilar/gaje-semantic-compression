# Plan 3 — Rendimiento Real en Móvil (ARM64 NEON + GPU Vulkan `Mali-G715`)

**Prerrequisito:** Plan 2 completado (ruta `Q4_0Block` activa y fidelidad semántica verificada)  
**Prioridad:** P1  
**Objetivo:** Mejorar sustancialmente el throughput real en Pixel 9 desde los `5.78 tok/s` medidos en `SmolLM2-135M` y evaluar empíricamente la aceleración híbrida CPU NEON + Vulkan (`Mali-G715`).

---

## Tareas

1. **Activar la ruta rápida NEON `Q4_0Block` y perfilar por capa**
   - Verificar que `GenomicLinear::compute_single_row` (`src/nn/linear/forward.rs`) ejecute `genomic_dot_product_q4_0_neon` (`src/compute/kernels/genomic.rs`) en lugar de la ruta heredada de centroides.
   - Añadir modo `--profile` en `gaje-cli benchmark` para desglosar latencia por fase: `embeddings`, `attn_qkv`, `attention/KV`, `ffn`, `lm_head` y `sampling`.
2. **Optimizar `lm_head` y kernels `aarch64`**
   - Reducir presión de memoria en `lm_head` (soportar `Q8_0` compartido/cuantizado con kernel NEON vectorizado).
   - Implementar variante ARMv8.2-A `dotprod` (`vdotq_s32`) con detección en runtime (`std::arch::is_aarch64_feature_detected!("dotprod")`) y fallback NEON estándar.
   - Reutilizar buffers scratch en `GenomicLLM` / `RustGenomicBlock` para eliminar asignaciones dinámicas dentro del bucle por token.
   - Añadir tests de paridad numérica `scalar` vs `NEON` vs `dotprod` (`|diff| < 1e-4`).
3. **Exponer y medir `--gpu-layers` sobre Vulkan (`Mali-G715`)**
   - Añadir flag `--gpu-layers <N>` en `ChatArgs`, `BenchArgs` y `ServeArgs` (`src/bin/gaje-cli.rs`), conectándolo con `llm.gpu_layers` y `llm.use_gpu`.
   - Medir en Pixel 9: CPU NEON puro vs. `lm_head` en GPU vs. N capas en `Mali-G715 (Vulkan)` (prefill, decode `tok/s` y RSS).
4. **Publicar benchmark reproducible comparativo**
   - Generar reporte en `docs/reports/` comparando GAJE (`NEON` y `Vulkan`) contra `llama.cpp` en igualdad de cuantización (`Q4_0`) y número de hilos en `aarch64` y `x86_64`.

---

## Criterios de Verificación

- Tests de paridad numérica `scalar` vs `NEON`/`dotprod` pasando al 100%.
- Medición `before/after` documentada en `docs/reports/` en Pixel 9 (`SmolLM2-135M` > `20 tok/s` en `--release` con `Q4_0Block` + NEON).
- Datos reales de si `--gpu-layers` en `Mali-G715` mejora o penaliza prefill/decode en móvil.
