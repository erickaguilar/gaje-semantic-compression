# 🧬 GAJE Protocol: Semantic Adaptation & Genomic Compression (v1.7.4-alpha)

[![Version](https://img.shields.io/badge/version-1.7.4--alpha_Helix_Ecosystem-purple)](docs/meta/EMPIRICAL_TRUTH_STATE.md)
[![Engine](https://img.shields.io/badge/Engine-Pure_Rust_PyO3_WASM-orange.svg)](src/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Format](https://img.shields.io/badge/Format-Zero--Copy_GAJE_mmap-brightgreen.svg)](docs/plans/UNIFIED_GAJE_ADAPTIVE_FORMAT_PLAN.md)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models%20Hub-yellow)](https://huggingface.co/eaguilar/gaje-models)
[![Language: Spanish](https://img.shields.io/badge/Language-Espa%C3%B1ol-yellow.svg)](README.md)
[![Language: Chinese](https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-red.svg)](README.zh.md)

**GAJE (Genomic Adaptive Joint Embedding)** is an ultra-high-density research and computing protocol designed for the execution and compression of Large Language Models (LLMs). The protocol quantizes parameter spaces down to a discrete **4-bit per weight** representation (16 optimized centroids) and **2-bit per weight** (experimental neuromorphic front), integrating the sovereign **`gaje-server` (Zero-Python Runtime)** with real-time SSE token-by-token streaming and concurrent hot-swap, persistent zero-copy memory (**Island Model `.gmem`**), dynamic self-describing headers (**`ArchitectureDescriptor`**), in-place adaptive centroid mutations with lineage tracking, instant memory-mapped file loading (**unified `.gaje` v2**), and in-browser **WebAssembly inference (Zero-Server)**.

---

## 📦 Certified Model Catalog (Hugging Face Hub)

Official pre-packaged models are available at the [Official Hugging Face Hub (`eaguilar/gaje-models`)](https://huggingface.co/eaguilar/gaje-models):

| Organism / Model | Format | Size | Optimal Runtime | Capabilities |
| :--- | :---: | :---: | :---: | :--- |
| **`gaje_nano_1.5b.gaje`** | `.gaje` v2 | **1.23 GB** | WebAssembly (Mobile / Web) | Ultra-fast, minimal RAM footprint, ideal for phones. |
| **`gaje_prime_3b.gaje`** | `.gaje` v2 | **2.24 GB** | WASM Desktop / Cloud | Balanced, high general reasoning and contextual depth. |
| **`gaje_ultra_7b.gaje`** *(Experimental / >3B)* | `.gaje` v2 | **4.88 GB** | Server / Cloud Native *(Outside 0.1B–3B edge cert)* | Deep reasoning; exceeds the certified `0.1B–3B` edge envelope. |

---

## 🔬 Empirical Status & Scientific Diagnosis (v1.7.4-alpha)

Following the principle of **Empirical Truth** ([`docs/meta/EMPIRICAL_TRUTH_STATE.md`](docs/meta/EMPIRICAL_TRUTH_STATE.md)), the system presents the following certified functional state:

### 🏆 1. A/B Parity Control Experiment (GAJE Q4_0 vs. HuggingFace PyTorch FP32)

We executed an A/B parity trial comparing the original FP32 model (`Qwen/Qwen2-0.5B-Instruct`) in **PyTorch** against the native **GAJE 4-bit `.gaje`** engine on an **AMD Ryzen 7 5800H** CPU:

| Inference Engine | Format / Precision | Exact Generated Response | Real E2E Throughput | RAM Consumption |
| :--- | :---: | :--- | :---: | :--- |
| **HuggingFace PyTorch** | **FP32 Original (Alibaba)** | *"El planeta más grande del Sistema Solar es la Tierra, con una"* | **`1.38 tok/s`** | $1,980\text{ MB}$ |
| **GAJE Native Engine (`.gaje`)** | **4-bit Genomic Zero-Copy** | *"El planeta más grande del Sistema Solar es la Tierra."* | **`19.2 - 23.0 tok/s`** | **`448 MB` (RSS, ~77% vs FP32)** |

---

### ⚡ 2. Certified Multimodel Production Performance (Ryzen 7 5800H)

| Model / Architecture | Binary Format | Certified Factual Response | CPU Throughput | Cold Start Load Time | Live RAM RSS |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Qwen2.5 1.5B Instruct** | **`.gaje` (Hybrid v2)** | Spanish: *"La capital de Francia es París."* | **`11.31 - 12.13 tok/s`** | **`< 0.75 ms` (mmap)** | **`2.6 GB` (Virtual)** |
| **Qwen2 0.5B Instruct** | **`.gaje` (Hybrid v2)** | Chinese: *"木星"* (Jupiter) / Spanish: *"París"* | **`19.20 - 23.00 tok/s`** | **`< 0.75 ms` (mmap)** | **`~498 MiB` (~74% vs FP32)** |
| **SmolLM2 135M Instruct** | **`.gaje` (Zero-Copy)** | English: *"Berlin."* / *"100°C"* | **`28.28 - 32.10 tok/s`** | **`< 0.75 ms` (mmap)** | **`~472 MB` (Q4_0 body + FP32 embeddings)** |

> [!IMPORTANT]
> **Hybrid `.gaje` v2 Layout**: To preserve multilingual representation fidelity with a compact footprint, the `.gaje` format (with `.flat` retained as a backward-compatible alias) quantizes the transformer body to **`Q4_0`** and stores critical embedding/head layers in **`Q8_0` tied** (`smollm2_135m_from_q4.gaje`: **93.26 MiB**) or **`FP32`** in legacy hybrid exports.

---

### ⚡ 3. Reproducible Q4_0 Benchmark vs. `llama.cpp` (Pixel 9 `aarch64-android`)

Head-to-head comparison on the exact same quantized model (`SmolLM2-135M-Instruct`, `Q4_0`, `48` tokens, 3-run median on **Google Pixel 9**, `Cpus_allowed_list: 0-7`):

| Engine | Threads | Engine Decode (`tok/s`) | Mmap Load (`ms`) | Wall E2E (`s`) | Peak RSS (`MiB`) |
|---|---:|---:|---:|---:|---:|
| **GAJE Engine** (`smollm2_135m_from_q4.gaje`) | `auto` *(2T + perf affinity)* | **18.4** | **11.90** | 2.78 | **149.8** |
| **GAJE Engine** (`smollm2_135m_from_q4.gaje`) | `4` | **29.4** | 11.98 | 1.78 | **149.2** |
| **`llama.cpp`** (`llama-cli -st -ngl 0`) | `1 / 4` | **156.8 / 137.3** | — | 0.91 | 391.8 |
| **`llama.cpp`** (`llama-bench tg48`) | `1 / 2 / 4` | **189.1 / 197.7 / 209.1** | — | — | 207.1 |

Reproduce with `python3 benchmarks/performance/bench_q4_vs_llamacpp.py --threads 1,2,4 --tokens 48 --runs 3` — full analysis in [`docs/reports/BENCHMARK_Q4_VS_LLAMACPP.md`](docs/reports/BENCHMARK_Q4_VS_LLAMACPP.md) and [`docs/reports/PIXEL9_ARM64_PLAN3_BENCHMARK.md`](docs/reports/PIXEL9_ARM64_PLAN3_BENCHMARK.md).

---

### 🏝️ 3. Island Model (.gmem) & MCP Protocol: Sub-Millisecond Hippocampal RAG

The system integrates real-time contextual associative memory retrieval and persistence through 64-byte aligned flat binary indices (`.gmem`) and a native bridge with the **Model Context Protocol (MCP)**:

* **Vector Retrieval Latency (RAG)**: **`16 ms`** on mobile ARM CPU / **`< 0.5 ms`** on desktop via sovereign *Weighted Mean Pooling* over input token embeddings ($W_E$).
* **Native MCP Bridge (`gaje-cli mcp`)**: Sovereign stdio JSON-RPC 2.0 interface exposing `gmem_store` (atomic multi-niche memory ingestion: `conversational`, `episodic`, `documental`) and `gmem_query` ($\boldsymbol{\mu} + \ell_2$ whitened associative search).
* **Entropy Gap Gating ($\Delta_{top} \ge 0.12$)**: K-WTA competitive lateral inhibition and mathematical rejection of ambiguous or competitive trap queries.
* **Satellite Whitening Calibration**: Anisotropic centering ($\boldsymbol{\mu} \in \mathbb{R}^D$) persisted under `models/production/*.mu.bin` with graceful fallback (Option C).
* **Qwen2.5-1.5B E2E Certification**: Proven optimal factual discrimination ($+15.54\%$ over structural traps, $+55.73\%$ over lexical distractors, and $+33.58\%$ on cross-checks), fully certified in [`docs/certifications/QWEN_1_5B_PRODUCTION_RAG_CERTIFICATION.md`](docs/certifications/QWEN_1_5B_PRODUCTION_RAG_CERTIFICATION.md).
* **Canonical 6-State Telemetry**: Real-time monitoring across SSE and server metrics (`memory_injected`, `rejected_low_similarity`, `rejected_entropy_gap`, etc.).
* **Context Budget**: Protected injection strictly within the system prompt block (`ChatML` / `Llama3`) preserving turn fidelity.

---

## ⚡ Quick Start Guide — Sovereign Single-Binary (`gaje-cli`)

GAJE Helix runs as a **self-contained standalone native Rust executable** requiring zero external dependencies or Python runtime in production.

### 1. Build the Release Binary
```bash
# Default build (native + Vulkan/WGPU)
cargo build --release --bin gaje-cli

# Minimal CPU-only build (no GPU dependencies)
cargo build --release --no-default-features --features native --bin gaje-cli
```

### 2. Core `gaje-cli` Commands

```bash
# Run HTTP SSE streaming server with embedded in-memory Web UI
./target/release/gaje-cli serve --port 8080

# Interactive Chat REPL session
./target/release/gaje-cli chat --model models/production/gaje_pico_135m.gaje

# Pull models directly from Hugging Face
./target/release/gaje-cli pull pico

# Inspect and verify local models catalog
./target/release/gaje-cli models list
./target/release/gaje-cli models inspect models/production/gaje_pico_135m.gaje

# In-place genomic centroid mutation (.gaje)
./target/release/gaje-cli mutate --model models/production/gaje_pico_135m.gaje --rate 0.05

# Inspect genetic lineage and adaptive generations
./target/release/gaje-cli history --model models/production/gaje_pico_135m.gaje

# Export any model (.gguf, .gaje) to zero-copy flat v2
./target/release/gaje-cli export-flat models/source/model.gguf -o models/production/model.gaje

# Throughput (TPS), TTFT and Perplexity (PPL) benchmark suite
./target/release/gaje-cli benchmark --model models/production/gaje_pico_135m.gaje --tokens 64

# Audit tensor weights (zero NaN / zero Inf certificate)
./target/release/gaje-cli audit models/production/gaje_pico_135m.gaje

# Diagnostic hardware extensions (AVX2, AVX512, NEON, FMA)
./target/release/gaje-cli doctor
```

### 3. Native Test Suites
```bash
# Run native Rust unit & integration test suites
cargo test --lib
cargo test --test cli_standalone_test
```

---

## 🛠️ Architectural Foundations

### 1. Dynamic Self-Describing Flat Headers (`.gaje` v2)
The **`FlatHeaderV2`** binary structure implements an autodescriptive **`ArchitectureDescriptor`**. Model dimensions, RoPE parameters, and attention permutation patterns ($Q/K$) are dynamically parsed and written to the fixed 4096-byte header, including cryptographic lineage tracking and mutation counters.

### 2. Quantization-Aware Training (QAT) Stabilization
GAJE supports native local adaptation algorithms. Centroid updates in Rust (`storage.rs`) are normalized by dividing the accumulated gradients by the actual activation count (`centroid_counts`), preventing gradient explosion (`NaN` / `Inf`) and guaranteeing mathematical convergence of quantization loss.

### 3. Minimum Action Lagrangian Sampling
Token generation is modeled as a dynamic system governed by the Principle of Least Action, evaluating kinetic energy $T$ (semantic mobility) and potential energy $V$ (grammatical constraint):

$$\mathcal{L} = T - V$$

---

## 📂 Repository Organization (`v1.7.4-alpha`)

```text
gaje-semantic-compression/
├── src/                    # Rust Native Core (SIMD Kernels, LLM Engine, KV-Cache, Mmap Loader)
│   ├── bin/gaje-cli.rs     # Sovereign single binary CLI
│   ├── cli/                # Terminal presentation and subcommands (models, tools)
│   ├── compute/            # Pure numeric compute (SIMD kernels, quantize, power, island)
│   ├── core/               # Base structures (gtok, tokenizers, session ring buffer, DNI)
│   ├── io/                 # Zero-copy mmap I/O (adaptive, flat_reader, flat_writer, gguf/, gmem)
│   ├── nn/                 # Neural layers (WeightStorage, GenomicLLM; spiking/distiller behind experimental)
│   └── server/             # Embedded native HTTP server with SSE streaming (tiny_http)
├── python/gaje/            # PyO3 Bridge and Native Python Infrastructure Wrappers
├── examples/               # Core demos, Web UI, notebooks and Rust utilities
│   └── ui/web_ui/          # Chat-only PWA Web UI (embedded in gaje-cli serve or static HTTP)
├── tests/                  # Verification Suite (unit, integration, metrics, training, ui_e2e)
├── scripts/                # Maintenance scripts and transmuters
├── models/production/      # Quantized Production Models (.gaje flat v2)
└── docs/                   # Scientific papers, blueprints, and reports
    ├── reports/            # Verified empirical results (parity reports and benchmarks)
    ├── guides/             # Operational manuals (GAJE CLI, workflows)
    ├── plans/              # Roadmaps and strategic plans
    ├── meta/               # Governance and empirical truth state
    └── archive/            # Exploratory research and legacy versions
```

> **Consolidation note:** experimental content (exploratory Rust binaries, research notes and prior-stage demos) is fully preserved under `legacy/` and `docs/archive/`. The main tree only keeps operational, verified components.

---

## ⚡ Quick Start Guide & Web UI Deployment

### 1. Installation and Compilation (PyO3)
```bash
# Create virtual environment
uv venv && source .venv/bin/activate

# Build Rust native core with CPU target optimizations
maturin develop --release --features python
```

### 2. Sovereign Production HTTP Server (`gaje-server`) & CLI
```bash
# Compile optimized production binary
cargo build --release --bin gaje-cli

# Start sovereign native HTTP server (Zero-Python, real-time SSE streaming, embedded UI)
./target/release/gaje-cli serve --port 8080

# Interactive terminal Chat REPL (auto-tunes threads/affinity on Android/ARM64; override with --threads)
./target/release/gaje-cli chat --model models/production/smollm2_135m.gaje

# Or serve the static WASM PWA directly without backend:
python3 -m http.server 8000 --directory examples/ui/web_ui
```
Open `http://localhost:8080` in your browser to interact with the streaming chat and real-time HUD telemetry.

### 3. Run the Native Verification Suite
```bash
# Execute pure Rust verification suite
cargo test --lib
cargo test --test cli_standalone_test

# Execute python tests
pytest tests/
```

---

## 🎯 What GAJE Is Not

To set clear engineering expectations prior to evaluation or deployment:

* **Not an enterprise multi-tenant server:** It is a sovereign edge inference and memory engine designed for local, single-user / single-stream execution.
* **Not a high-dimensional contextual sentence-embedding runtime:** The lightweight extractor prioritizes sub-millisecond latency ($< 0.5\text{ ms}$) and zero additional memory over deep transformer-layer contextual inference.
* **Not competing with llama.cpp on raw multi-socket server throughput:** It competes on minimal live RAM footprint (`mmap` zero-copy), instant cold-start, and native associative persistent memory integrated within a single standalone binary.
* **Not a pure semantic paraphrase resolver without lexical overlap:** It relies on shared token vocabulary; resolving abstract paraphrases without common tokens requires an external dedicated encoder.
* **Not designed to run models > 3B on consumer hardware without severe degradation:** The certified catalog is strictly bounded to the 0.1B to 3B parameter regime.

---

## ⚠️ Known Limitations & System Scope

This project operates strictly under **Empirical Certified Truth**. The following boundaries are not implementation bugs, but deliberate architectural trade-offs and formally measured mathematical realities:

### 1. Compression Floor: Q4_0
Quantization below 4-bits (Q3_0, Q2_0) leads to semantic coherence collapse under autoregressive context. Empirically certified with semantic similarity $S_c < 0.40$ across intermediate and output projections (`tests/test_attention_ablation.rs`, `tests/test_ffn_bitdepth_isolation.rs`). Angular error accumulation in Softmax makes 2-bit quantization mathematically unviable for standard production transformers. **The certified production path is `Q4_0` + `Q8_0` tied / `FP32` embeddings.** (Experimental modules, including 2-bit neuromorphic and initial BitNet `I2_S`, are gated behind `--features experimental`).

### 2. Semantic Retrieval & Paraphrase Limits
The hippocampal extractor (`embed_text`) performs *Weighted Mean Pooling* over input embeddings ($W_E \in \mathbb{R}^{V \times D}$) without forward passes through transformer layers, achieving $< 0.5\text{ ms}$ latency with $0\text{ MB}$ extra RAM.
* **Trade-off / Design Decision:** It relies on partial lexical and lexical-semantic overlap. It will not retrieve pure paraphrases devoid of shared vocabulary (empirically documented in calibration pairs: $P_6$, $P_{11}$, $P_{13}$ in `tests/test_threshold_calibration.rs`).
* **Alternative:** Integrating a heavy dedicated dense encoder (e.g. MiniLM, BGE, E5-small), which lies outside the scope of this lightweight single-binary architecture.

### 3. Serialized Concurrency
The active in-memory model is protected by a single read-write lock (`active_model.write()`). Incoming chat queries and SSE streams execute sequentially.
* **Trade-off / Design Decision:** Deliberate single-tenant design tailored for edge, mobile, and consumer environments (Android/Termux, laptops) to guarantee absolute thread safety, zero pointer races, and thermal stability.
* **Alternative:** Parallel multi-tenant concurrency requires paged KV-Cache architecture (*PagedAttention* / independent KV slots), planned for future multi-user server evolutions.

### 4. Satellite Centering Vector $\boldsymbol{\mu}$ & Controlled Degradation
Higher-dimensional models (SmolLM2 576d, Qwen2.5 896d) suffer from anisotropic cone collapse. The engine employs satellite centering vectors stored in `data/calibration/<model>.mu.bin`.
* **Controlled Degradation (Option C Fallback):** If `.mu.bin` is missing or corrupted, the system automatically falls back to unwhitened threshold $\tau^* = 0.50$ and sets `whitening_missing: true` in SSE telemetry.
* **Measurable Effect:** Higher rejection rate or false-positive rate during retrieval, but the system maintains 100% operational stability without dropping requests.

### 5. Component Scope & Lifecycle Status
* ✅ **Production Certified:** Pure Q4_0 inference, `FlatHeaderV2` binary format, sovereign Rust SSE server (Zero-Python runtime), Island Model RAG with entropy gap gating ($\Delta_{top} \ge 0.12$).
* 📁 **Rigorously Closed:** Extreme Q2_0 and Q3_0 quantizations on attention/FFN weights (discarded due to certified mathematical infeasibility).
* 🔬 **Separated R&D:** Adaptive centroid fine-tuning (`fit_lm_head` operational on clean corpora; full-body optimization numerically unstable over long context).

### 6. Hardware & Model Envelope
Performance and stability are certified for 0.1B to 3B parameter models on consumer CPUs (AMD Ryzen 7 5800H, Intel Core i7-8550U, ARM Cortex on Android). Models beyond 3B are not certified for edge execution on this hardware class.

---

## ⚖️ License & Governance
Licensed under the **Apache License, Version 2.0 (`Apache-2.0`)**. See [LICENSE](LICENSE), [NOTICE](NOTICE), and our Linux Foundation alignment strategy in [docs/meta/LICENSING_STRATEGY.md](docs/meta/LICENSING_STRATEGY.md).

---
*GAJE-Flow Protocol v1.7.4-alpha (Silver Adult) — Toward Sovereign Edge Ultra-High-Density Inference.*
