# Certificación E2E: Stack Soberano (`.gaje` + `.gmem` + MCP) y Pipeline BitNet `I2_S`

- **Fecha (UTC):** 2026-12-10
- **Versión:** `v1.7.4-alpha`
- **Dispositivo de verificación:** Google Pixel 9 (`android-aarch64`, ARM NEON + `dotprod`, Rust `--release`)

---

## 1. Separación Núcleo vs. Investigación (`0 warnings`)

Los módulos experimentales restantes (`event_queue`, `phase`, `timing_wheel`) quedaron aislados detrás de `#[cfg(feature = "experimental")]` en [`src/compute/mod.rs`](../../src/compute/mod.rs) y [`src/compute/math.rs`](../../src/compute/math.rs). Todas las variantes de compilación pasan sin warnings:

| Perfil Cargo | Comando | Resultado | Warnings |
|---|---|---|---:|
| **CPU-only mínimo** | `cargo test --lib --no-default-features --features native` | **`73 passed; 0 failed; 7 ignored`** | `0` |
| **Producción por defecto (`native,gpu`)** | `cargo test --lib` | **`73 passed; 0 failed; 7 ignored`** | `0` |
| **Completo con I+D (`experimental`)** | `cargo test --lib --features "native,gpu,experimental"` | **`96 passed; 0 failed; 7 ignored`** | `0` |
| **Integración CLI / MCP / Memory / E2E** | `cargo test --test cli_standalone_test --test test_mcp_server --test test_memory_station_endpoints --test test_sovereign_stack_e2e` | **`18 passed; 0 failed`** (`4 + 6 + 6 + 2`) | `0` |

---

## 2. Certificación E2E del Stack Soberano (Sin Mocks)

Ejecutado en [`tests/test_sovereign_stack_e2e.rs`](../../tests/test_sovereign_stack_e2e.rs) (`test_sovereign_stack_serve_gaje_gmem_mcp_e2e`):

1. Arranca el binario real `gaje-cli serve --chat-only` sobre un puerto TCP efímero cargando `models/production/smollm2_135m.gaje` en un directorio temporal aislado.
2. Verifica `/api/info` hasta confirmar el modelo activo cargado en memoria (`mmap` zero-copy).
3. Lanza `gaje-cli mcp` sobre stdio y ejecuta la secuencia JSON-RPC 2.0 real:
   - `initialize` → `serverInfo.name = "gaje-mcp"`
   - `tools/list` → expone `gmem_store` y `gmem_query`
   - `tools/call` `gmem_store` (nicho `documental`) → ingesta sin error (`isError: false`)
   - `tools/call` `gmem_query` → recupera el recuerdo almacenado (`"memoria asociativa"`)
4. Verifica en disco la creación y persistencia no vacía del índice binario `documental.gmem` (> 64 bytes).

---

## 3. Pipeline E2E BitNet b1.58 (`I2_S` / `TQ2_0` / `BF16`)

### 3.1 Paridad Matemática Ternaria (Test Automatizado)

Validado en `test_bitnet_i2_s_ternary_gguf_roundtrip_and_forward_parity` ([`tests/test_sovereign_stack_e2e.rs`](../../tests/test_sovereign_stack_e2e.rs)):

- Decodificación exacta de tensores GGUF **`TQ2_0`** (`< 1e-3`) e **`I2_S`** (`< 1e-6`), además de `BF16`.
- Empaquetado a bloques nativos `I2SBlock` (10 bytes por 32 trits) y ejecución de `GenomicLinear::forward_core` (`WeightStorage::BitNetI2S` + despacho NEON multiplication-free):
  - Matriz ternaria densa `{-1, +1}`: **`CosSim > 0.9999`**, error absoluto `< 1e-2`.
  - Matriz ternaria mixta `{-1, 0, +1}`: **`CosSim > 0.999`**.

### 3.2 Ejecución Real End-to-End en Pixel 9 (`--quant-format 4`)

Prueba en vivo sobre `models/source/SmolLM2-135M-Instruct-Q8_0.gguf` (`144.8 MB` en disco) exportado a `.gaje` `I2_S` con `./target/release/gaje-cli export-flat ... --quant-format 4`:

| Etapa CLI | Resultado Medido |
|---|---|
| `gaje-cli export-flat --quant-format 4` | Archivo generado: **`61.62 MB`** (`64,613,232` bytes; vs `93.26 MB` en `Q4_0`), cuerpo **`I2_S`**, `lm_head` **`Q8_0`**, `GTOK` incrustado (`49,152` tokens), carga `1300.86 ms` + guardado `235.57 ms` |
| `gaje-cli models inspect` | Magic `"GAJE"`, `273` tensores, `Formato: I2_S`, grupo `32` |
| `gaje-cli audit` | **`0 NaN / 0 Inf (100% Limpio)`**, entropía Shannon `1.583 / 1.58 bits` (`99.9%` del máximo), Veredicto **`APTO`** |
| `gaje-cli chat --max-tokens 32` | Carga `mmap`: **`14.87 ms`**, throughput CPU: **`8.8 tok/s`** (`15` tokens en `1.71 s`) |

> **Nota de rigor empírico:** La ejecución sobre `SmolLM2-135M` cuantizado post-entrenamiento (`PTQ`) a `I2_S` certifica el formato binario `.gaje` `I2_S`, la auditoría y la inferencia NEON sin multiplicaciones, pero como es esperado al binarizar/ternarizar pesos estándar no entrenados con BitNet, la salida textual degenera (*PTQ colapsado*). La calidad semántica en 1.58 bits requiere pesos entrenados nativamente bajo BitNet b1.58 (p. ej. `microsoft/BitNet-b1.58-2B-4T`).
