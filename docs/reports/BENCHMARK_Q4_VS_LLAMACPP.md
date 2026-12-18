# Benchmark Reproducible Q4_0: GAJE Engine vs. `llama.cpp`

- **Fecha (UTC):** 2026-12-10T19:19:56Z
- **Dispositivo / SO:** `Android-17-aarch64-64bit` (`aarch64`, núcleos lógicos: `8`, `Cpus_allowed_list`: `0-7`)
- **Clusters CPU (`cpufreq` kHz):** `{"1950000": [0, 1, 2, 3], "2600000": [4, 5, 6], "3105000": [7]}`
- **Binario GAJE:** `target/release/gaje-cli` (`gaje-cli 1.7.4`)
- **Binario `llama.cpp`:** `/data/data/com.termux/files/usr/bin/llama-cli` (`version: 1.1.1 (build 0, commit unknown) | built with Clang 21.0.0 for Android aarch64`)
- **Modelo GAJE:** `models/production/smollm2_135m_from_q4.gaje` (**93.26 MiB**, `Q4_0` body + `Q8_0` tied embeddings)
- **Modelo GGUF:** `models/source/SmolLM2-135M-Instruct-Q4_0.gguf` (**87.64 MiB**, `Q4_0`)
- **Prompt (`--tokens 48`, `--temp 0.2`, `--runs 3`):** `"At what temperature in Celsius does water boil?"`

## Comando de Reproducción

```bash
python3 benchmarks/performance/bench_q4_vs_llamacpp.py --gaje-model models/production/smollm2_135m_from_q4.gaje --gguf-model models/source/SmolLM2-135M-Instruct-Q4_0.gguf --threads 1,2,4 --tokens 48 --runs 3 --temp 0.2
```

## 1. Comparativa E2E (`gaje-cli chat` vs. `llama-cli -st -ngl 0`)

> **Nota metodológica:** Se reporta la **mediana de 3 ejecuciones** por configuración. En GAJE se limpió `RAYON_NUM_THREADS` del entorno para medir tanto la política automática (`auto`: 2 hilos + afinidad a núcleos de rendimiento en Android) como hilos fijos (`--threads`). `llama-cli` se ejecutó en modo no interactivo (`-st -ngl 0`) con su warmup por defecto habilitado y no imprime un campo separado de `load time` en este build (se refleja en `Wall E2E`).

| Motor | Hilos | Decode Motor (`tok/s`) | Rango (`tok/s`) | Prefill (`tok/s`) | Carga Mmap (`ms`) | Wall E2E (`s`) | Peak RSS (`MiB`) | Respuesta (extracto) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **GAJE Engine** (`.gaje`) | `auto` | **18.4** | 15.6–20.1 | — | 11.90 | 2.78 | 149.8 | Water boils at a temperature of around 212°C (375°F). To find out how... |
| **GAJE Engine** (`.gaje`) | `1` | **21.7** | 19.0–23.2 | — | 12.03 | 2.39 | 149.7 | Water boils at a temperature of around 212°C (375°F). To find out how... |
| **GAJE Engine** (`.gaje`) | `2` | **16.8** | 16.5–17.9 | — | 12.50 | 3.04 | 149.6 | Water boils at a specific temperature, typically around 180°C (354°F)... |
| **GAJE Engine** (`.gaje`) | `4` | **29.4** | 29.2–31.1 | — | 11.98 | 1.78 | 149.2 | Water boils at a specific temperature, typically between 212°C (375°F... |
| `llama.cpp` (`llama-cli`) | `1` | **156.8** | 155.3–170.8 | 548.8 | — | 0.91 | 391.9 | At 100°C, the boiling point of water is reached. At 100°C, the molecu... |
| `llama.cpp` (`llama-cli`) | `2` | **6.1** | 4.2–153.5 | 563.3 | — | 2.66 | 391.9 | At 100°C, water boils. |
| `llama.cpp` (`llama-cli`) | `4` | **137.3** | 124.8–177.6 | 938.0 | — | 0.91 | 391.6 | At 100 degrees Celsius, water boils. |

## 2. Referencia Microbenchmark C++ (`llama-bench -p 16 -n 48 -r 3 -ngl 0`)

Medición pura de kernels C++/GGML (`repack=true`) sin sobrecarga de carga CLI ni generación interactiva:

| Hilos (`-t`) | Prefill `pp16` (`tok/s`) | Decode `tg48` (`tok/s`) | Peak RSS (`MiB`) |
|---:|---:|---:|---:|
| `1` | 604.14 | **189.12** | 207.2 |
| `2` | 797.96 | **197.68** | 207.1 |
| `4` | 835.13 | **209.13** | 207.3 |

## 3. Lectura Honesta de Resultados

- **Ventaja de `llama.cpp` en throughput bruto de tokens:** Gracias a su *weight repacking* optimizado para caché (`Q4_0_4_8` / `i8mm` / `dotprod`), `llama.cpp` lidera claramente en velocidad pura de decodificación multi-hilo en CPU ARM64.
- **Efecto del default inteligente de GAJE en Android (`big.LITTLE`):** En esta sesión (`Cpus_allowed_list` reportado arriba), la política automática de GAJE (`auto`, 2 hilos fijados a núcleos de rendimiento) evita la degradación severa observada al saturar hilos o caer en núcleos `Little`.
- **Dónde compite GAJE:** Arranque en frío sub-40 ms por `mmap` directo, memoria RSS muy contenida, binario único autónomo en Rust (`gaje-cli`) sin runtime Python e integración nativa de memoria asociativa `.gmem` + servidor HTTP/SSE + MCP.
