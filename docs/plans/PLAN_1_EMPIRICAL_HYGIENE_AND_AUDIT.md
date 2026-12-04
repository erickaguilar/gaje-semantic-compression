# Plan 1 — Higiene Inmediata: Compilación sin GPU, Tests en Verde y `audit`/`benchmark` Reales

**Rama base:** `develop` (`43a56e8`)  
**Prioridad:** P0  
**Objetivo:** Dejar la base limpia, sin regresiones en tests ni métricas hardcodeadas, compilando tanto con GPU (`native,gpu`) como en modo CPU-only (`--no-default-features --features native`).

---

## Tareas

1. **Reparar compilación CPU-only (`--no-default-features --features native`) y warnings**
   - **`src/compute/gpu/pipeline.rs`:**
     - Proteger `pub struct GpuOnlineDistiller`, `impl GpuOnlineDistiller` y `pub fn create_online_distiller` con `#[cfg(feature = "gpu")]`.
     - Añadir `#[cfg_attr(not(feature = "gpu"), allow(unused_variables))]` en `gpu_swiglu`, `gpu_gemv_f32`, `gpu_rms_norm` e `invalidate_gpu_weights_cache`.
   - **`src/nn/distiller/distill.rs`:** Añadir `#[cfg_attr(not(feature = "gpu"), allow(unused_variables))]` en `distill_step_online_gpu`.
   - **`src/nn/linear/forward.rs`:** Mover o acotar `let batch = inputs.len();` dentro de `#[cfg(feature = "gpu")]`.
   - **`Cargo.toml`:** Eliminar `homepage` redundante con `repository` (`cargo::redundant_homepage`).

2. **Reparar la regresión en `tests/test_island_isolation.rs`**
   - `test_kwta_lateral_inhibition_prunes_subdominant_memories` falla porque `0.96 - 0.90 = 0.06 < 0.12` dispara el *Entropy Gap Gating* en `src/compute/island.rs`.
   - Configurar `orch.entropy_gap_threshold = 0.0` en ese test para aislar el comportamiento de poda K-WTA independientemente del gating de brecha de entropía (cubierto por `test_entropy_gap_gating_protects_against_diffuse_noise`).

3. **Hacer reales `audit_cmd`, `benchmark` y la versión del CLI**
   - **`src/bin/gaje-cli.rs`:** Reemplazar `version = "1.7.0-alpha"` por `version = env!("CARGO_PKG_VERSION")`.
   - **`src/cli/tools.rs` (`calculate_lexical_diversity`):**
     - Normalizar tokens en minúsculas, detectar repeticiones de 1 palabra (4+), bigramas (3+) y frases de 3–12 palabras (2+ consecutivas), y detectar colapso léxico (`total_words >= 8 && (d1 < 0.45 || d2 < 0.55)`).
   - **`src/cli/tools.rs` (`audit_cmd`):**
     - Auditar `WeightStorage` real (`GenomicQ4_0`, `GenomicQ2_0`, `GenomicQ8_0`, `Genomic4Bit`, `Genomic2Bit`, `GenomicF32`), revisando `scale`/`min` en bloques `Q4_0Block`/`Q2_0Block`/`Q8_0Block` y `anchor_values` para `NaN`/`Inf`.
     - Calcular la **entropía de Shannon real (en bits)** sobre los códigos cuantizados y el porcentaje real de anclas activas.
     - Emitir un veredicto honesto: `❌ FALLIDO` si hay `NaN`/`Inf`, `⚠️ EXPERIMENTAL` si el formato es `Q2_0` o `Unknown`, `⚠️ ADVERTENCIA` si la entropía promedio es `< 50%` de su máximo teórico, y `✅ APTO` solo si supera todas las comprobaciones en formato productivo.
   - Añadir tests unitarios en `src/cli/tools.rs` para `calculate_lexical_diversity`.

---

## Criterios de Verificación

```bash
CARGO_BUILD_JOBS=2 cargo test --lib --no-default-features --features native
CARGO_BUILD_JOBS=2 cargo test --lib --test cli_standalone_test --test test_island_isolation --test test_mcp_server --test test_memory_station_endpoints --test test_gpu_integration
CARGO_BUILD_JOBS=2 cargo run --bin gaje-cli -- --version
CARGO_BUILD_JOBS=2 cargo run --bin gaje-cli -- audit models/production/max.gaje
CARGO_BUILD_JOBS=2 cargo run --bin gaje-cli -- benchmark --model models/production/max.gaje --suite quick --tokens 16
```

- 0 errores y 0 warnings en compilación CPU-only y por defecto.
- 100% de los tests pasando (incluyendo `test_island_isolation` 4/4).
- `gaje-cli --version` mostrando `1.7.4`.
- `audit` marcando `max.gaje` (`Q2_0`) como `EXPERIMENTAL` con entropía y formato reales, y `benchmark` detectando `LOOP` (`Degeneración > 0%`).
