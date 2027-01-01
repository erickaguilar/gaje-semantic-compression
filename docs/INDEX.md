# 🗺️ Índice Maestro: GAJE Semantic Compression (v1.7.4-alpha)

Mapa central del repositorio consolidado. Define la estructura lógica actual, la documentación estratégica y la suite de validación.

---

## 🧭 Rutas Rápidas de Lectura (Onboarding Tracks)

Si buscas información específica sin recorrer todo el archivo de documentación, sigue estas rutas recomendadas:

| Tu Perfil u Objetivo | Ruta Recomendada | Documentos Clave |
| :--- | :--- | :--- |
| 🚀 **Desarrollador / Producción** | Cómo compilar, ejecutar inferencia en servidor o terminal y gestionar modelos `.gaje`. | 1. [ARCHITECTURE.md](guides/ARCHITECTURE.md) ⭐<br>2. [GAJE_CLI_GUIDE.md](guides/GAJE_CLI_GUIDE.md)<br>3. [GAJE_SERVE_DEPLOYMENT_GUIDE.md](guides/GAJE_SERVE_DEPLOYMENT_GUIDE.md)<br>4. [CHAT_TEMPLATES_AND_TOKEN_DICTIONARY_GUIDE.md](guides/CHAT_TEMPLATES_AND_TOKEN_DICTIONARY_GUIDE.md) |
| 🔬 **Auditor Científico / Benchmarks** | Contrastar claims de rendimiento, paridad FP32, latencias sub-ms y perplejidad. | 1. [EMPIRICAL_TRUTH_STATE.md](meta/EMPIRICAL_TRUTH_STATE.md) ⭐<br>2. [BENCHMARK_OFFICIAL_v1_6.md](reports/BENCHMARK_OFFICIAL_v1_6.md)<br>3. [CE_VS_GENERATION.md](research/CE_VS_GENERATION.md) |
| 🧬 **Investigador / Bio-inspirado** | Comprensión profunda de la memoria de islas, espacios conformes y estandarización. | 1. [NOMENCLATURE_AND_STANDARDIZATION_MAPPING.md](research/NOMENCLATURE_AND_STANDARDIZATION_MAPPING.md)<br>2. [ISLAND_MEMORY_FIDELITY_AND_NOISE_ISOLATION_FINDINGS.md](research/ISLAND_MEMORY_FIDELITY_AND_NOISE_ISOLATION_FINDINGS.md)<br>3. [SPECIALIZED_SWARM_AGENTS_AND_BIOMIMETIC_ORGANISMS_FINDINGS.md](research/SPECIALIZED_SWARM_AGENTS_AND_BIOMIMETIC_ORGANISMS_FINDINGS.md) |

> 📌 **Nota de Unificación Terminológica (v1.7.4+)**: Todos los modelos binarios planos mmap usan la extensión canónica **`.gaje`** (con soporte retroactivo para `.flat`). Las memorias semánticas vectoriales del *Island Model* se conservan estrictamente bajo la extensión **`.gmem`** en carpetas `<modelo>_memory/`. Los vectores satélite de centrado anisotrópico se almacenan en `data/calibration/<modelo>.mu.bin`.

---

## 📂 1. Documentación Detallada (`docs/`)

La documentación se organiza por función. La **investigación exploratoria** y las **versiones heredadas** se conservan íntegramente en `docs/archive/`.

### ⚖️ Gobernanza y Verdad Empírica (`docs/meta/`)
* **[EMPIRICAL_TRUTH_STATE.md](meta/EMPIRICAL_TRUTH_STATE.md)**: **DOCUMENTO CRÍTICO.** Estado real que contrasta código vs. resultados empíricos.
* **[VALIDATION_PROTOCOLS.md](meta/VALIDATION_PROTOCOLS.md)**: Protocolos de validación y gates de certificación.
* **[CONSTITUTION_OF_BIRTH.md](meta/vision/CONSTITUTION_OF_BIRTH.md)**: Principios éticos y técnicos del protocolo.
* **[RESPONSIBLE_POLICY_AND_GOVERNANCE.md](meta/RESPONSIBLE_POLICY_AND_GOVERNANCE.md)**: Posicionamiento de IA Constitucional Local.
* **[LICENSING_STRATEGY.md](meta/LICENSING_STRATEGY.md)**: Decisión oficial de licenciamiento **Apache-2.0** y hoja de ruta hacia **Linux Foundation / LF AI & Data**.
* **[FINDINGS_AND_DIAGNOSTICS_2026.md](meta/FINDINGS_AND_DIAGNOSTICS_2026.md)**: Registro de éxitos y fracasos del motor.
* **[LIFECYCLE_FLOW.md](meta/LIFECYCLE_FLOW.md)**: Ciclo de vida del organismo y gates de certificación.
* **[EMBRYO_10MB_DISTILLATION_STRATEGY.md](meta/EMBRYO_10MB_DISTILLATION_STRATEGY.md)**: Hallazgo empírico (preservación de ranking) y propuesta de destilación para un embrión de ~10 MB.

### 🔬 Investigación (`docs/research/`)
* **[ASYMMETRIC_3BIT_FFN_ATTENTION_ABLATION_AND_TOKENIZATION_FINDINGS.md](research/ASYMMETRIC_3BIT_FFN_ATTENTION_ABLATION_AND_TOKENIZATION_FINDINGS.md)**: **AISLAMIENTO CAUSAL 2×2, FFN 3-BIT, TOKENIZACIÓN CHATML Y CALIBRACIÓN** — Demostración de que la atención en 2-bit es incondicionalmente letal ($S_c \approx 0.23$), viabilidad de FFN a 3-bit ($S_c = 0.9437$ en cuerpo, $0.9667$ en salida, $3.123\text{ b/w}$, 21.9% de reducción neta en cuerpo), corrección del bug de tokenización ChatML en GTOK y protocolo de calibración de prompts multilingües.
* **[K2_HORIZON_MOVA_AND_GENOMIC_DISTILLATION_ANALYSIS.md](research/K2_HORIZON_MOVA_AND_GENOMIC_DISTILLATION_ANALYSIS.md)**: **K2 HORIZON (MBZUAI-IFM) Y ARQUITECTURA MoVA** — Evaluación técnica de la familia abierta K2 Horizon (0.9B a 375B, Apache 2.0), análisis del mecanismo *Mixture-of-Values Attention*, viabilidad del progenitor 0.9B para compresión conformal sub-260MB y aprovechamiento de checkpoints intermedios de pre-entrenamiento.
* **[COT_GMEM_NEUROSYMBOLIC_VON_NEUMANN_ARCHITECTURE.md](research/COT_GMEM_NEUROSYMBOLIC_VON_NEUMANN_ARCHITECTURE.md)**: **ACOPLAMIENTO DINÁMICO CoT + .GMEM Y MÁQUINA DE VON NEUMANN SEMÁNTICA** — Arquitectura neurosimbólica para eliminación del *semantic drift* en modelos compactos, desacoplamiento ontológico (lógica/verbos en red vs. hechos/sustantivos en memoria) e inyección directa en KV-Cache con latencia sub-milisegundo.
* **[GAJE_AGENTIC_RUNTIME_AND_FRONTIER_TOOLS_FINDINGS.md](research/GAJE_AGENTIC_RUNTIME_AND_FRONTIER_TOOLS_FINDINGS.md)**: **RUNTIME AGÉNTICO Y HERRAMIENTAS DE FRONTERA** — Análisis del stack de herramientas de modelos de frontera (Responses API / Claude / Astra), equivalencia soberana en Rust, integración MCP y catálogo hipocampal instantáneo en `tools.gmem`.
* **[VIABILITY_ANALYSIS_GENOMIC_TOKENIZATION_GTOK_V2.md](research/VIABILITY_ANALYSIS_GENOMIC_TOKENIZATION_GTOK_V2.md)**: **ANÁLISIS DE VIABILIDAD GTOK v2.0** — Evaluación de los 3 pilares de tokenización y almacenamiento genómico: raíces morfológicas 4K + codones 2-bit, desambiguación hipocampal con `.gmem` y empaquetado zero-copy en `.flat`.
* **[PATH_TO_VIABLE_2BIT_LLM_FINDINGS.md](research/PATH_TO_VIABLE_2BIT_LLM_FINDINGS.md)**: **HACIA LA VIABILIDAD DEL LLM EN 2-BITS** — Diagnóstico de los límites del nacimiento sin entrenamiento y los 3 pilares para modelos viables sub-20MB (Ranking Parity, Desacoplamiento V/D e Hipocampo .gmem).
* **[NOMENCLATURE_AND_STANDARDIZATION_MAPPING.md](research/NOMENCLATURE_AND_STANDARDIZATION_MAPPING.md)**: **ESTANDARIZACIÓN DE NOMENCLATURA Y MAPEO DUAL-LAYER** — Mapeo biunívoco entre la identidad bio-cibernética y los estándares de ingeniería de sistemas/ML para maximizar adopción y compatibilidad.
* **[SPECIALIZED_SWARM_AGENTS_AND_BIOMIMETIC_ORGANISMS_FINDINGS.md](research/SPECIALIZED_SWARM_AGENTS_AND_BIOMIMETIC_ORGANISMS_FINDINGS.md)**: **ENJAMBRES ESPECIALIZADOS Y BIOMIMETISMO COLONIAL** — Castas cognitivas (45M a 3B), analogías con hormigas cortadoras, sifonóforos y sistema entérico para orquestación $<10\text{ µs}$.
* **[FUNCTIONAL_CAPABILITIES_BEYOND_COMPRESSION_FINDINGS.md](research/FUNCTIONAL_CAPABILITIES_BEYOND_COMPRESSION_FINDINGS.md)**: **CAPACIDADES FUNCIONALES DESBLOQUEADAS POR COMPRESIÓN** — Memoria continua viva (<0.12 ms), enjambres multi-agente concurrentes, soberanía zero-server y tool-calling determinista.
* **[EXPONENTIAL_AND_PHASE_CODING_MATHEMATICS_FINDINGS.md](research/EXPONENTIAL_AND_PHASE_CODING_MATHEMATICS_FINDINGS.md)**: **CODIFICACIÓN EXPONENCIAL, LNS Y DOMINIOS DE FASE COMPLEJA** — Aritmética sin multiplicadores mediante sumas logarítmicas ($x \to \log_2(x)$) e interferencia periódica en $\mathbb{C}$ ($e^{i \theta}$).
* **[BF4_MICROSCALING_AND_INSTANT_HEADER_TRANSMUTATION_FINDINGS.md](research/BF4_MICROSCALING_AND_INSTANT_HEADER_TRANSMUTATION_FINDINGS.md)**: **MICROSCALING BF4/FP4 Y TRANSMUTACIÓN INMEDIATA DE CABECERAS** — Resolución no uniforme de decimales finos cerca del cero y generación de vistas físicas zero-copy en arranque en frío.
* **[ISLAND_MEMORY_FIDELITY_AND_NOISE_ISOLATION_FINDINGS.md](research/ISLAND_MEMORY_FIDELITY_AND_NOISE_ISOLATION_FINDINGS.md)**: **FIDELIDAD DE MEMORIA Y AISLAMIENTO DE RUIDO EN .GMEM** — Gating por brecha de entropía ($\Delta_{\text{top}}$), subespacios ortogonales en $\mathbb{R}^{384}$ y poda competitiva K-WTA.
* **[COMPLEX_PHASE_GRAPH_1BIT_2BIT_FINDINGS.md](research/COMPLEX_PHASE_GRAPH_1BIT_2BIT_FINDINGS.md)**: **REDES DE FASE EN $\mathbb{C}$, 1-BIT POR EJE Y GRAFOS DE CAYLEY** — Escalado de capacidad sin aumentar bits, apareamiento de Watson-Crick, combinatoria exponencial $4^N$ y difusión de fase en sub-10 MB.
* **[CONFORMAL_HELICAL_WAVEGUIDE_FINDINGS.md](research/CONFORMAL_HELICAL_WAVEGUIDE_FINDINGS.md)**: **DINÁMICA DE MAPEO CONFORME Y TORSIÓN HELICOIDAL EN 2-BITS** — Preservación de relaciones angulares relativas ($\cos \theta$), ecuaciones de Cauchy-Riemann, física del resorte y convergencia de `max_human` a Loss 3.09.
* **[HUMAN_VOCABULARY_AND_MICRO_DIMENSION_GENESIS.md](research/HUMAN_VOCABULARY_AND_MICRO_DIMENSION_GENESIS.md)**: **VOCABULARIO HUMANO CALIBRADO (4k) Y MICRO-DIMENSIONES (D=256)** — Desacoplamiento del hacinamiento vectorial mediante la métrica de presión $\rho = V/D$, reducción de huella a ~15 MB y aceleración 12x en GPU.
* **[DIMENSIONAL_SCALING_AND_CONFORMAL_GENESIS_FINDINGS.md](research/DIMENSIONAL_SCALING_AND_CONFORMAL_GENESIS_FINDINGS.md)**: **ESCALADO DIMENSIONAL, TRANSFORMACIONES CONFORMES Y DNI EN GPU** — Demostración empírica de la transición $D=256 \to D=512$, invarianza de ángulos conformes en el plano complejo $\mathbb{C}$ y validación del pipeline GPU en Vulkan.
* **[QUANTUM_GENOMIC_TOKENIZATION_FINDINGS.md](research/QUANTUM_GENOMIC_TOKENIZATION_FINDINGS.md)**: Fundamento matemático del isomorfismo cuántico-genómico (2-qubit Hilbert space a bases de ADN de 2-bits) y matrices de densidad $\rho$.
* **[FROZEN_BODY_CAUSAL_AB_PROTOCOL.md](research/FROZEN_BODY_CAUSAL_AB_PROTOCOL.md)**: Protocolo A/B causal del cuerpo congelado — aislamiento de causas sobre por qué los cuerpos cuantizados no deben recibir QAT post-cuantización.
* **[CE_VS_GENERATION.md](research/CE_VS_GENERATION.md)**: Hallazgo central de la Fase 4b — la CE media no correlaciona con la calidad de generación; la evaluación generativa es la métrica de éxito.
* **[BODY_QAT_06B_PROTOCOL.md](research/BODY_QAT_06B_PROTOCOL.md)**: Protocolo Técnica A vs B en Qwen2-0.5B — el QAT del cuerpo Q4_0 destruye la generación (100%/95% degeneradas vs 0% base); el punto dulce de SmolLM2 no transfiere.
* **[temporal_4bit_fase1_test.py](research/temporal_4bit_fase1_test.py)**: Fase 1 del plan de emulación temporal 2-bit→4-bit — refutación numérica: el Enfoque 1 almacena 4 bits (sin ahorro, doble latencia) y el Enfoque 2 (2-bit real) no recupera la precisión perdida.
* **[Q2_0_2BIT_SPATIAL_EXPERIMENT.md](research/Q2_0_2BIT_SPATIAL_EXPERIMENT.md)**: **Veredicto del experimento Q2_0 (NEGATIVO)**.

### 📊 Resultados y Certificaciones Oficiales (`docs/reports/` y `docs/certifications/`)
* **[BORN_V2_EMPIRICAL_FINDINGS_AND_IMPROVEMENTS.md](reports/BORN_V2_EMPIRICAL_FINDINGS_AND_IMPROVEMENTS.md)**: **HALLAZGOS EMPÍRICOS Y MEJORAS BORN v2** — Arquitectura multi-perfil (`asym-laser`, `bitnet-born`, `q4-modern`), aceleración STE 31×–47×, motor QAT con pesos sombra FP32 + AdamW (`326.5M` bit-flips y caída de entropía `1.954 → 1.792`), currículo español verificado (`932` seqs), BPE real `V=5504` sin tokens muertos (`35.25 MB`, `165.09 tok/s`) e inicialización Truncated Normal `±2σ` + µP.
* **[MAX_LASER_GENESIS_REPORT.md](reports/MAX_LASER_GENESIS_REPORT.md)**: **CERTIFICACIÓN DE GÉNESIS `max_laser.gaje`** — Organismo colimado *Deep & Narrow* ($D=384, L=12, H=6, V=4096$) en 19.72 MB con 111 tensores Q2_0 limpios.
* **[GPU_ACCELERATION_CERTIFICATION.md](certifications/GPU_ACCELERATION_CERTIFICATION.md)**: **CERTIFICACIÓN OFICIAL DE ACELERACIÓN GPU (Vulkan / WGPU)** — Despacho masivo de capas tensoriales sobre AMD Radeon Vega con memoria unificada (UMA) y concordancia matemática exacta.
* **[QUANTUM_EMBEDDING_INFERENCE_CERTIFICATION.md](certifications/QUANTUM_EMBEDDING_INFERENCE_CERTIFICATION.md)**: **CERTIFICACIÓN OFICIAL DE INFERENCIA CUÁNTICA (.qemb)** — Cero regresión semántica y reducción del 91.1% en RAM.
* **[QWEN_1_5B_PRODUCTION_RAG_CERTIFICATION.md](certifications/QWEN_1_5B_PRODUCTION_RAG_CERTIFICATION.md)**: **CERTIFICACIÓN RAG Y PROTOCOLO MCP DE QWEN2.5-1.5B** — Validación empírica E2E, centrado $\boldsymbol{\mu}+\ell_2$, separación $+16\%$, frontera limpia exacta $N \le 36$, análisis RoPE 1M y reposicionamiento en Q&A factual atómico.
* **[BENCHMARK_OFFICIAL_v1_6.md](reports/BENCHMARK_OFFICIAL_v1_6.md)**: **BENCHMARK CIENTÍFICO OFICIAL v1.6.0** — 125 evaluaciones en 5 modelos certificados (velocidad, recall semántico, degradación 0%, compresión 8.0x).
* **[GTOK_CERTIFICATION_REPORT.md](reports/GTOK_CERTIFICATION_REPORT.md)**: **CERTIFICACIÓN OFICIAL GTOK v1.0** — Formato binario nativo de tokenización zero-dependency, incrustable en cabecera `.flat`.
* **[QUANTUM_CODEBOOK_BENCHMARK.md](reports/QUANTUM_CODEBOOK_BENCHMARK.md)**: **BENCHMARK OFICIAL DE CODEBOOK CUÁNTICO (.qemb)** — 94.4% de reducción en tablas de embeddings de vocabulario masivo mediante superposición dispersa.
* **[QUANTUM_GENOMIC_TOKENIZER_PROTOTYPE.md](reports/QUANTUM_GENOMIC_TOKENIZER_PROTOTYPE.md)**: **INFORME DE PROTOTIPO CUÁNTICO-GENÓMICO** — Estados de superposición, pureza $\gamma=1.0$ y colapso contextual vía regla de Born.
* **[ECOSYSTEM_INTEROPERABILITY_AND_ARENA_FINDINGS.md](reports/ECOSYSTEM_INTEROPERABILITY_AND_ARENA_FINDINGS.md)**: **HALLAZGOS DE ARENA E INTEROPERABILIDAD** — Comparativa con Ollama, llama.cpp y vLLM.
* **[GRADIENT_DYNAMICS_AND_FLOW_MODULATION.md](reports/GRADIENT_DYNAMICS_AND_FLOW_MODULATION.md)**: Dinámica de gradientes en flujos de compresión.
* **[HNSW_STEP2_SPIKE_FINDINGS.md](reports/HNSW_STEP2_SPIKE_FINDINGS.md)**: Hallazgos de indexación vectorial aproximada con HNSW.
* **[BENCHMARKS.md](reports/BENCHMARKS.md)**: Benchmark histórico de compresión, memoria, velocidad y PPL por modelo.
* **[SCIENTIFIC_BENCHMARK_v097.md](reports/SCIENTIFIC_BENCHMARK_v097.md)**: Benchmark científico de rendimiento y paridad.
* **[findings_v1.6.0_phase_0_to_3.md](reports/findings_v1.6.0_phase_0_to_3.md)**: Reporte consolidado de hallazgos de las fases 0 a 3.
* **[session_findings_v1.6.0_phase_3.1.md](reports/session_findings_v1.6.0_phase_3.1.md)**: Hallazgos de la fase 3.1 (formato `.flat`).
* **[session_findings_v1.6.0_phase_3.2.md](reports/session_findings_v1.6.0_phase_3.2.md)**: Hallazgos de la fase 3.2.
* **[factual_audit_phase_3.3.md](reports/factual_audit_phase_3.3.md)**: Auditoría factual de la fase 3.3.
* **[smollm2_fp32_parity.md](reports/smollm2_fp32_parity.md)**: Paridad SmolLM2 FP32.
* **[qwen2_distillation_report.md](reports/qwen2_distillation_report.md)**: Reporte de destilación Qwen2.
* **[SPEED_AND_ARCHITECTURE_BREAKTHROUGH_2026.md](reports/SPEED_AND_ARCHITECTURE_BREAKTHROUGH_2026.md)**: Hitos de velocidad y arquitectura 2026.
* **[STEEL_SOUL_MVP_CREATION.md](reports/STEEL_SOUL_MVP_CREATION.md)**: Registro de creación del MVP Steel Soul.

### 🛠️ Guías Operativas (`docs/guides/`)
* **[ARCHITECTURE.md](guides/ARCHITECTURE.md)**: **ARQUITECTURA SOBERANA DE TRES CAPAS.** Especificación técnica integral de GAJE Helix (Presentación/SSE, Motor LLM/RAG Hipocampal, Almacenamiento Zero-Copy mmap).
* **[CHAT_TEMPLATES_AND_TOKEN_DICTIONARY_GUIDE.md](guides/CHAT_TEMPLATES_AND_TOKEN_DICTIONARY_GUIDE.md)**: **DICCIONARIO CANÓNICO DE PLANTILLAS Y TOKENS.** Norma oficial de resolución soberana de plantillas de diálogo (`ChatML`, `Llama3`, `Llama2`, `Gemma`, `Classic`) y stop tokens sin heurísticas de nombre.
* **[GAJE_SERVE_DEPLOYMENT_GUIDE.md](guides/GAJE_SERVE_DEPLOYMENT_GUIDE.md)**: **DESPLIEGUE EN PRODUCCIÓN (7B ULTRA).** Guía oficial para Hugging Face Spaces (Docker), VPS Cloud y Túneles Cloudflare.
* **[FAST_MODEL_DOWNLOAD_AND_DNF_TECHNIQUES.md](guides/FAST_MODEL_DOWNLOAD_AND_DNF_TECHNIQUES.md)**: **TÉCNICAS DNF Y MULTI-STREAM.** Protocolo de aceleración de red estilo Fedora librepo / hf_transfer.
* **[FAST_MODEL_DOWNLOAD_GUIDE.md](guides/FAST_MODEL_DOWNLOAD_GUIDE.md)**: Guía práctica de descarga acelerada de modelos desde Hugging Face Hub.
* **[HYBRID_DEPLOYMENT_AND_MODEL_DISTRIBUTION.md](guides/HYBRID_DEPLOYMENT_AND_MODEL_DISTRIBUTION.md)**: Estrategia de despliegue híbrido dual (Edge WASM + Cloud Service) y distribución.
* **[GAJE_CLI_GUIDE.md](guides/GAJE_CLI_GUIDE.md)**: **MANUAL PRINCIPAL.** Comandos y parámetros del motor nativo Rust.
* **[GAJE_CLI_CAPABILITIES_AND_LIMITS.md](guides/GAJE_CLI_CAPABILITIES_AND_LIMITS.md)**: Capacidades operativas y límites del CLI nativo.
* **[GAJE_MODEL_CAPABILITIES_AND_LIMITS.md](guides/GAJE_MODEL_CAPABILITIES_AND_LIMITS.md)**: Matriz de capacidades por familia de modelos genómicos.
* **[AUTOMATION_SUITE_GUIDE.md](guides/AUTOMATION_SUITE_GUIDE.md)**: Manual de ejecución de la suite de pruebas automatizada de regresión e integración continua.
* **[OPERATIONAL_WORKFLOWS_V1.1.0.md](guides/OPERATIONAL_WORKFLOWS_V1.1.0.md)**: Flujos de trabajo del protocolo GAJE-Flow.
* **[UNIX_TIME_ARCHITECTURE.md](guides/UNIX_TIME_ARCHITECTURE.md)**: Estándar y arquitectura de marcas de tiempo Unix POSIX.
* **[USER_GUIDE.md](guides/USER_GUIDE.md)**: Manual de usuario del ecosistema.
* **[QWEN3_TEACHER_QUANTIZATION_AND_DISTILLATION_GUIDE.md](guides/QWEN3_TEACHER_QUANTIZATION_AND_DISTILLATION_GUIDE.md)**: **MAESTRO QWEN3** — Guía de preparación, cuantización y crianza/destilación DNI para nacimientos (*Born*) `.gaje`.
* **[BREEDING_AND_BORN_GUIDE.md](guides/BREEDING_AND_BORN_GUIDE.md)**: Guía de crianza y generación.
* **[GAJE_PUBLISHING_GUIDE.md](guides/GAJE_PUBLISHING_GUIDE.md)**: Guía de publicación.
* **[SEMANTIC_ENRICHMENT_GUIDE.md](guides/SEMANTIC_ENRICHMENT_GUIDE.md)**: Enriquecimiento semántico.

### 🗺️ Planes Activos y Roadmap Estratégico (`docs/plans/`)
* **[BORN_MULTI_PROFILE_ARCHITECTURE_SDD.md](plans/BORN_MULTI_PROFILE_ARCHITECTURE_SDD.md)**: **ARQUITECTURA MULTI-PERFIL BORN v2 (SDD)** — Especificación de diseño para perfiles `asym-laser`, `bitnet-born` y `q4-modern`, `GQA`, `QK-Norm`, `SubLN`, QAT nativo y protocolo de certificación.
* **[PRIORITY_1_FIDELITY_AND_ONBOARDING.md](plans/PRIORITY_1_FIDELITY_AND_ONBOARDING.md)**: **PRIORIDAD 1 — FIDELIDAD NUMÉRICA Y ONBOARDING SIN FRICCIÓN (P0)** — Diagnóstico forense de logits capa por capa vs. `llama.cpp`, eliminación de doble cuantización en `export-flat` (`Q4_0`), investigación de deriva morfológica ($N \ge 40$) y saneamiento del catálogo `gaje-cli pull` + Web UI.
* **[PRIORITY_2_ECOSYSTEM_MCP_AND_BITNET.md](plans/PRIORITY_2_ECOSYSTEM_MCP_AND_BITNET.md)**: **PRIORIDAD 2 — ECOSISTEMA OPENAI/MCP, RAG MULTILINGÜE Y BITNET b1.58 NATIVO (P1)** — Endpoints OpenAI (`/v1/chat/completions`, `/v1/models`, `/v1/embeddings`), MCP autónomo con CRUD completo `.gmem`, RAG híbrido con IDF + BM25/RRF y certificación E2E de `BitNet-b1.58-2B-4T` (`SubLN` + `ReLU²` + `I2_S`).
* **[PRIORITY_3_PERFORMANCE_ARM64_VULKAN_KVCACHE.md](plans/PRIORITY_3_PERFORMANCE_ARM64_VULKAN_KVCACHE.md)**: **PRIORIDAD 3 — RENDIMIENTO ARM64 (`i8mm`/REPACKING), PREFILL BATCHED, KV-CACHE Y GPU VULKAN (P1/P2)** — Micro-kernels multi-fila / `i8mm` / LUT `I2_S`, prefill por lotes, KV-Cache `FP16`/`Q8_0` + *Prefix Caching*, offload cuantizado residente en VRAM (`wgpu`) y perfilado `--profile`.
* **[PRIORITY_4_CI_CD_WEB_UI_AND_GOVERNANCE.md](plans/PRIORITY_4_CI_CD_WEB_UI_AND_GOVERNANCE.md)**: **PRIORIDAD 4 — INGENIERÍA, CI/CD, ECOSISTEMA WEB/WASM Y GOBERNANZA (P2)** — Workflows GitHub Actions (`ci.yml`, `wasm-build.yml`, `release.yml`), mini-panel `.gmem` + Playwright E2E en `gaje-web-ui`, estandarización de docstrings `experimental`, archivo de ramas históricas y decisión formal de licenciamiento.
* **[WEB_UI_UIX_4_PHASE_PLAN.md](plans/WEB_UI_UIX_4_PHASE_PLAN.md)**: **PLAN UI/UX EN 4 FASES (`gaje-web-ui`)** — 12 mejoras progresivas Zero-Build, Mobile-First y Tri-Theme: píldora viva de modelo, nuevo chat en 1 toque, confirmaciones inline, guardar en `.gmem` por turno, chip de recuerdos aplicados, drag & drop `.gaje`, micro-métricas/regenerar, 4 starter cards, pulido `y2k-light`/código, teclado móvil/safe-area, swipe drawer y atajos desktop.
* **[GAJE_SOVEREIGN_1B_Q2_GMEM_ARCHITECTURE_PLAN.md](plans/GAJE_SOVEREIGN_1B_Q2_GMEM_ARCHITECTURE_PLAN.md)**: **MODELO SOBERANO GAJE-SOVEREIGN-1B (Q2_0 + .GMEM)** — Especificación de arquitectura soberana de 1 Billón de parámetros en ~265 MB, cuerpo Q2_0 desacoplado de cabeza FP32/GTOK v2, y ampliación de conocimiento fáctico ilimitado mediante hipocampo mmap en Edge.
* **[GAJE_CODE_RUST_SPECIALIST_SWARM_PLAN.md](plans/GAJE_CODE_RUST_SPECIALIST_SWARM_PLAN.md)**: **ESPECIALISTA GAJE-CODE-RUST EN EL ENJAMBRE** — Arquitectura, micro-corteza (135M-350M), tokenizador GTOK v2 especializado en código e hipocampo congénito `rust_std.gmem` (<0.12 ms) para generación determinista de Rust sin alucinaciones.
* **[GOLDEN_RECIPE_2BIT_HIGH_POWER_DISTILLATION.md](plans/GOLDEN_RECIPE_2BIT_HIGH_POWER_DISTILLATION.md)**: **LA RECETA DORADA 2-BIT EN ALTA POTENCIA** — Protocolo de reproducción en GPU para romper la barrera de coherencia: arquitectura híbrida desacoplada ($Q2\_0$ en cuerpo + $FP32$ en `lm_head`), GTOK 4K y destilación por consenso (DeepSeek-R1 + Qwen 3B).
* **[EDGE_SUPER_MOE_500MB_ARCHITECTURE_PLAN.md](plans/EDGE_SUPER_MOE_500MB_ARCHITECTURE_PLAN.md)**: **SUPER-MOE EDGE 500 MB** — Arquitectura MoE de 8 expertos (Top-2 activos), 2.2B de capacidad paramétrica virtual con cómputo de 350M y 25 MB de memoria congénita `.gmem`.
* **[BF2_COMPLEX_PHASE_FLOAT_PLAN.md](plans/BF2_COMPLEX_PHASE_FLOAT_PLAN.md)**: **PUNTO FLOTANTE DE FASE BF2-COMPLEX** — Inferencia en $\mathbb{C}$ sin multiplicadores, rotaciones QPSK y continuidad por interferencia en 2-bits.
* **[MOUNTAIN_RECOVERY_COMPLEX_PHASE_PLAN.md](plans/MOUNTAIN_RECOVERY_COMPLEX_PHASE_PLAN.md)**: **RECUPERACIÓN DE LA MONTAÑA SEMÁNTICA** — Reconstrucción de topología suave en $\mathbb{C}$ mediante rotaciones QPSK y desplazamientos de bits en 2-bits.
* **[CONGENITAL_MEMORY_AND_EMBODIED_GENESIS_PLAN.md](plans/CONGENITAL_MEMORY_AND_EMBODIED_GENESIS_PLAN.md)**: **NACIMIENTO CON MEMORIA CONGÉNITA (`.gmem`)** — Co-evolución de corteza Q2_0 e hipocampo mmap en 3 nichos fácticos desde la génesis.
* **[LASER_SEMANTIC_WAVEGUIDE_PLAN.md](plans/LASER_SEMANTIC_WAVEGUIDE_PLAN.md)**: **EL LÁSER SEMÁNTICO (`max_laser.gaje`)** — Arquitectura colimada *Deep & Narrow* ($D=384, L=12, H=6, V=4096$) para máxima coherencia de fase en ~22 MB.
* **[MASTER_ROADMAP_2026.md](plans/MASTER_ROADMAP_2026.md)**: Visión estratégica a largo plazo y arquitectura del motor.
* **[NEXT_STEPS_2026.md](plans/NEXT_STEPS_2026.md)**: Próximos pasos operativos del ciclo de desarrollo.
* **[DISTILLATION_DEEPSEEK_GEMMA_STRATEGY.md](plans/DISTILLATION_DEEPSEEK_GEMMA_STRATEGY.md)**: Estrategia de destilación y transferencia de conocimiento desde maestros Qwen2.5 / DeepSeek / Gemma.
* **[GAJE_32MB_PLAN.md](plans/GAJE_32MB_PLAN.md)**: Plan de compresión extrema para modelos ultra-ligeros de 32 MB.
* **[STRATEGIC_OPPORTUNITIES_AND_NEXT_STEPS.md](plans/STRATEGIC_OPPORTUNITIES_AND_NEXT_STEPS.md)**: Oportunidades estratégicas de alto rendimiento (WebGPU, sub-4bit y ecosistema).
* **[OPPORTUNITIES_FROM_CACTUS_NEEDLE.md](plans/OPPORTUNITIES_FROM_CACTUS_NEEDLE.md)**: Lecciones y oportunidades arquitectónicas aprendidas de Cactus Needle.
* **[MILESTONE_ALGEBRAIC_INITIALIZATION.md](plans/MILESTONE_ALGEBRAIC_INITIALIZATION.md)**: Inicialización algebraica mediante campo ciclotómico $\mathbb{Q}(\zeta_{16})$.
* **[TRAINING_PIPELINE_PLAN.md](plans/TRAINING_PIPELINE_PLAN.md)**: Hoja de ruta global para pipeline de entrenamiento y afinamiento.
* **[MCP_NATIVE_SERVER_PLAN.md](plans/MCP_NATIVE_SERVER_PLAN.md)**: **SERVIDOR MCP NATIVO (`gaje-cli mcp`)** — Especificación SDD stdio-first para exponer `.gmem` como tools/resources MCP con telemetría honesta de 6 estados y gating `Δ_top ≥ 0.12`.
* **[MEMORY_STATION_PRODUCT_PLAN.md](plans/MEMORY_STATION_PRODUCT_PLAN.md)**: **PRODUCTO MEMORY STATION** — Agente local single-user con memoria persistente: `POST /api/memory/remember`, modos extracción/síntesis, panel de curación y empaquetado `.deb`.
* **[MODEL_CATALOG_SCALING_PLAN.md](plans/MODEL_CATALOG_SCALING_PLAN.md)**: **ESCALADO DE CATÁLOGO** — Decisión por modelo (SmolLM2-360M → Qwen3-0.6B → DeepSeek → Gemma 4 E2B), gap `qwen3→Unknown` en `arch.rs:94` y checklist de certificación sin duplicar registry/estrategia existentes.
* **[PUBLICATION_PLAN.md](plans/PUBLICATION_PLAN.md)**: **PLAN DE PUBLICACIÓN** — Tech report + post de 3 hallazgos (zero-copy 132×, paradoja codebook Q4_0/Q8_0, greedy-RAG Canberra/Sydney) con evidencia en `EMPIRICAL_TRUTH_STATE.md` y checklist de reproducibilidad.

### ✅ Planes Implementados y Certificados (`docs/plans/completed/`)
* **[UNIFIED_GAJE_ADAPTIVE_FORMAT_PLAN.md](plans/completed/UNIFIED_GAJE_ADAPTIVE_FORMAT_PLAN.md)**: **FORMATO PLANO UNIFICADO .GAJE v2** — Consolidación de `.flat` y `.gaje` en estándar binario zero-copy con cabecera `FlatHeaderV2`, descriptor `ArchitectureDescriptor` y mutación de centroides in-place.
* **[CHAT_TEMPLATE_HEADER_RESOLUTION_PLAN.md](plans/completed/CHAT_TEMPLATE_HEADER_RESOLUTION_PLAN.md)**: **RESOLUCIÓN CANÓNICA DE CABECERAS Y PLANTILLAS** — Resolución soberana de plantillas de chat y stop tokens vía introspección de `FlatHeaderV2` y `GTOK`, eliminando heurísticas por nombre de archivo.
* **[Q4_0_NANO_PICO_PRODUCTION_PLAN.md](plans/completed/Q4_0_NANO_PICO_PRODUCTION_PLAN.md)**: **PRODUCCIÓN Q4_0 NANO/PICO** — Consolidación de inferencia Q4_0 con embeddings FP32 en `gaje_nano_0_5b` y `gaje_pico_135m`.
* **[WEB_UI_OPTIMIZATION_ROADMAP.md](plans/completed/WEB_UI_OPTIMIZATION_ROADMAP.md)**: **OPTIMIZACIÓN WEB UI Y Y2K HUD** — Virtualización DOM, streaming SSE token-a-token, empaquetamiento embebido en `.rodata` y telemetría HUD en tiempo real.
* **[WEB_UI_TYPESCRIPT_JSDOC_ZERO_BUILD_PLAN.md](plans/completed/WEB_UI_TYPESCRIPT_JSDOC_ZERO_BUILD_PLAN.md)**: **TIPADO JSDOC ZERO-BUILD** — Arquitectura tipada nativa en JavaScript sin pasos de compilación ni dependencias NPM.
* **[AGENTIC_GRAPH_RUST.md](plans/completed/AGENTIC_GRAPH_RUST.md)**: **ORQUESTACIÓN AGÉNTICA SOBERANA** — Tipos `AgentState`, `AgentNode` y orquestación Tokio sin dependencias (`gaje-cli swarm`).
* **[PHASE_4_AGENTIC_GRAPH_EXECUTION_PLAN.md](plans/completed/PHASE_4_AGENTIC_GRAPH_EXECUTION_PLAN.md)**: Plan maestro ejecutado de grafos agénticos y enjambre asíncrono.
* **[GPU_STE_ACCELERATION_AND_ONLINE_DISTILLATION_PLAN.md](plans/completed/GPU_STE_ACCELERATION_AND_ONLINE_DISTILLATION_PLAN.md)**: **ACELERACIÓN GPU STE & DESTILACIÓN DNI** — Shaders WGSL (`ste_q2_backward`, `kl_divergence`, `batched_gemv`) y pipeline GPU en Rust.
* **[DISTILL_SMOLLM2_1TEACHER.md](plans/completed/DISTILL_SMOLLM2_1TEACHER.md)**: **DESTILACIÓN 1-A-1** — SFT sobre `lm_head` FP32 (`NativeGenomicTrainer.fit_lm_head`).
* **[GAJE_BENCHMARK_SUITE_PLAN.md](plans/completed/GAJE_BENCHMARK_SUITE_PLAN.md)**: Suite unificada y automatizada de benchmarks y métricas continuas (`gaje-cli benchmark`).
* **[EVAL_HARNESS_DESIGN.md](plans/completed/EVAL_HARNESS_DESIGN.md)**: Arquitectura del Eval Harness multidimensional (Factual, Anti-Loops, Hardware, PPL).
* **[QUALITY_EVAL_PROTOCOL.md](plans/completed/QUALITY_EVAL_PROTOCOL.md)**: Protocolo de evaluación de calidad semántica, diversidad léxica $d_1/d_2$ y detección de bucles.
* **[GAJE_CLI_IMPROVEMENTS_PLAN.md](plans/completed/GAJE_CLI_IMPROVEMENTS_PLAN.md)**: `clap` v4, REPL interactivo y herramienta `gaje-cli doctor`.
* **[BOTTLENECK_OPTIMIZATION_DNF_TECHNIQUES_PLAN.md](plans/completed/BOTTLENECK_OPTIMIZATION_DNF_TECHNIQUES_PLAN.md)**: Multi-Stream WASM, exportación tensorial paralela en Rust y zero-copy mmap.
* **[GAJE_CLI_SERVE_NATIVE_PLAN.md](plans/completed/GAJE_CLI_SERVE_NATIVE_PLAN.md)**: Servidor HTTP nativo en Rust con SSE y compatibilidad API OpenAI.
* **[RUST_SINGLE_BINARY_PLAN.md](plans/completed/RUST_SINGLE_BINARY_PLAN.md)**: Binario único autocontenido con Web UI incrustada vía `rust-embed`.
* **[DEEPSEEK_GEMMA_SUPPORT_PLAN.md](plans/completed/DEEPSEEK_GEMMA_SUPPORT_PLAN.md)**: Soporte nativo para DeepSeek (MLA/MoE), Gemma y Qwen2.5.
* **[GGUF_WRITER_PLAN.md](plans/completed/GGUF_WRITER_PLAN.md)**: Serializador binario GGUF v3 nativo para compatibilidad con Ollama y `llama.cpp`.
* **[MEMORY_EPOCHS_PLAN.md](plans/completed/MEMORY_EPOCHS_PLAN.md)**: Épocas `.gmem` v2, rollback determinista bit a bit (0.10 ms) y snapshots.
* **[GPU_ACCELERATION_BACKEND_PLAN.md](plans/completed/GPU_ACCELERATION_BACKEND_PLAN.md)**: Backend GPU Vulkan / WGPU, shaders WGSL, layer offloading y telemetría en UI.
* **[QUANTUM_INFERENCE_LOOP_INTEGRATION_PLAN.md](plans/completed/QUANTUM_INFERENCE_LOOP_INTEGRATION_PLAN.md)**: Loop de inferencia de embeddings cuánticos `.qemb` (>98% ahorro RAM).
* **[QUANTUM_META_TOKEN_CODEBOOK_PLAN.md](plans/completed/QUANTUM_META_TOKEN_CODEBOOK_PLAN.md)**: Codebook cuántico de 8,192 meta-tokens con amplitudes en esfera unitaria.
* **[ZERO_ORDER_NATIVE_TRAINING_PLAN.md](plans/completed/ZERO_ORDER_NATIVE_TRAINING_PLAN.md)**: Entrenamiento nativo SPSA discreto sobre centroides (speedup 2.24× y nichos 21.56×).
* **[GTOK_BINARY_TOKENIZER_SPEC_PLAN.md](plans/completed/GTOK_BINARY_TOKENIZER_SPEC_PLAN.md)**: Formato binario nativo GTOK incrustable en `.flat`.
* **[WASM_BRAINSTEM_PLAN.md](plans/completed/WASM_BRAINSTEM_PLAN.md)**: Motor WASM client-side como tronco encefálico soberano offline.
* **[WEB_UI_IMPROVEMENT_PLAN.md](plans/completed/WEB_UI_IMPROVEMENT_PLAN.md)**: Plataforma Web UI dual Y2K/Zen, telemetría HUD, streaming SSE y OPFS cache.
* **[TESTING_AND_VERIFICATION_PLAN.md](plans/completed/TESTING_AND_VERIFICATION_PLAN.md)**: Suite de pruebas de regresión, certificación de hardware y purga de memoria.
* **[DOCUMENTATION_CONSOLIDATION_PLAN.md](plans/completed/DOCUMENTATION_CONSOLIDATION_PLAN.md)**: Consolidación y sincronización documental global.
* **[Q2_0_SPATIAL_2BIT_EXPERIMENT.md](plans/completed/Q2_0_SPATIAL_2BIT_EXPERIMENT.md)**: **EXPERIMENTO Q2_0 ESPACIAL** — Concluido con veredicto empírico (rechazo de H2 por degradación acumulativa, consolidación de Q4_0).
* **[TEMPORAL_4BIT_EMULATION_DESIGN.md](plans/completed/TEMPORAL_4BIT_EMULATION_DESIGN.md)**: **EMULACIÓN TEMPORAL 4-BIT** — Concluido/Refutado numéricamente (dithering temporal no recupera precisión).
* **[IQAT_Q4_0_BODY_DESIGN.md](plans/completed/IQAT_Q4_0_BODY_DESIGN.md)**: **DISEÑO IQAT DEL CUERPO** — Concluido (aislamiento causal: QAT sobre cuerpo congelado degenera la generación).
* **[QUALITY_EXPORT_PLAN.md](plans/completed/QUALITY_EXPORT_PLAN.md)**: **EXPORT DE CALIDAD** — Concluido (Fase 4b: optimización de held-out CE desacoplada de coherencia generativa).

### 🔬 Investigaciones y Topología Matemática (`docs/research/`)
* **[HEXAGONAL_TOROIDAL_LATTICE_AND_ISLAND_ENTROPY_FOUNDATIONS.md](research/HEXAGONAL_TOROIDAL_LATTICE_AND_ISLAND_ENTROPY_FOUNDATIONS.md)**: **TOPOLOGÍA HEXAGONAL DE VORONOI, FLUJO CONFORME EN TOROIDE $\mathbb{T}^2$ E ISLAS DE MEMORIA ENTRÓPICAS.** Formalización matemática del empaquetamiento $A_2$ en el toroide de fase, transición de turbulencia a flujo laminar en el Residual Stream, óptica paraxial de haz gaussiano y calibración de entropía local por islas `.gmem`.
* **[ASYMMETRIC_3BIT_FFN_ATTENTION_ABLATION_AND_TOKENIZATION_FINDINGS.md](research/ASYMMETRIC_3BIT_FFN_ATTENTION_ABLATION_AND_TOKENIZATION_FINDINGS.md)**: **DESCOMPOSICIÓN DE ATENCIÓN VS FFN, ABLACIÓN 3-BIT Y REPORTE DE ARBITRAJE BILINGÜE.** Aislamiento causal de 2-bit, demostración de invarianza de portadora en paso único ($S_c = 0.984$), evaluación autoregresiva bilingüe de 200 tokens en 6.24 horas, y certificación final de **Q4_0 como el piso físico real**.
* **[Q3_0_BINARY_SPECIFICATION_AND_ASYMMETRIC_EXPORT_DESIGN.md](research/Q3_0_BINARY_SPECIFICATION_AND_ASYMMETRIC_EXPORT_DESIGN.md)**: **ESPECIFICACIÓN BINARIA Q3_0 (ARCHIVADA COMO REFERENCIA).** Layout de 16 bytes por bloque de 32 pesos (escala $f16$, mínimo $f16$, 12 bytes empaquetando 8 pesos de 3-bit en 3 bytes) y diseño branchless; archivada formalmente al rechazarse para producción en modelos de 0.5B.

* **[Q2_0_DISSECTION_CANCELLATION_AND_KV_CACHE_FINDINGS.md](research/Q2_0_DISSECTION_CANCELLATION_AND_KV_CACHE_FINDINGS.md)**: **DISECCIÓN DE Q2_0, CANCELACIÓN DESTRUCTORA EN CAPA 21 Y DINÁMICA DE KV-CACHE.** Análisis empírico de la onda portadora residual, invarianza de RMSNorm, overshoot de cancelación en capa 21, amplificación exponencial de Softmax en contexto continuo y arquitectura asimétrica de 2.65 bits (FFN 2-bit + Atención 4-bit).
* **[BORN_2BIT_TRAINING_AND_COHERENCE_FINDINGS.md](research/BORN_2BIT_TRAINING_AND_COHERENCE_FINDINGS.md)**: **NACIMIENTO Y ENTRENAMIENTO NATIVO EN 2-BITS.** Hallazgos de viabilidad de `max.gaje` ($99.19\%$ reducción de pérdida en CPU con STE), mapeo conforme y fases de coherencia.
* **[ELECTRODYNAMICS_AND_COMPLEX_FLOW_TOPOLOGY.md](research/ELECTRODYNAMICS_AND_COMPLEX_FLOW_TOPOLOGY.md)**: Dinámica de electrodinámica, flujo potencial $\Omega(z)$, líneas de flujo en $\mathbb{C}$ y coeficiente de reflexión $\Gamma_b$.


### 🏷️ Registro y Nomenclatura (`docs/registry/`)
* **[MODELS_NOMENCLATURE_AND_GAJE_CONVENTION.md](registry/MODELS_NOMENCLATURE_AND_GAJE_CONVENTION.md)**: Regla estricta de nomenclatura (`.gaje` solo para organismos nacidos, `.flat` para modelos transmutados).
* **[MODELS_REGISTRY_AND_REPRODUCTION_RECIPES.md](registry/MODELS_REGISTRY_AND_REPRODUCTION_RECIPES.md)**: Recetas de reproducción y registro de modelos en producción.

### 🏛️ Especificaciones Técnicas (`docs/sdd/` y `docs/bdd/`)
* **[ARCHITECTURE_CORE.md](sdd/ARCHITECTURE_CORE.md)**: Arquitectura del núcleo.
* **[QAT_IMPLEMENTATION_DETAILS.md](sdd/QAT_IMPLEMENTATION_DETAILS.md)**: Detalles de QAT.
* **[MIXED_BIT_ARCHITECTURE.md](sdd/MIXED_BIT_ARCHITECTURE.md)**: Arquitectura de bits mixtos.
* **[BORN_GENOMIC_FLOW.md](bdd/BORN_GENOMIC_FLOW.md)**: Flujo genómico.
* **[CERTIFICATION_REPORT_V1.5.md](certifications/CERTIFICATION_REPORT_V1.5.md)**: Reporte de certificación.
* **[QUANTUM_EMBEDDING_INFERENCE_CERTIFICATION.md](certifications/QUANTUM_EMBEDDING_INFERENCE_CERTIFICATION.md)**: **CERTIFICACIÓN DE INFERENCIA CUÁNTICA (.qemb)** — Validación de compresión del 98.9%, descompresión SIMD y pruebas end-to-end.

---

## 🧪 2. Suite de Validación (`tests/`)
Estructura compatible con `pytest` y `cargo test` para asegurar la integridad del motor.

* **`tests/unit/`**: Pruebas de bajo nivel (kernels Rust vs NumPy, alineación RoPE, normas, redb, swiglu drift).
* **`tests/integration/`**: Flujos completos de sistema (integración GajeIndex ADC + inferencia LLM, RAG nativo, épocas de memoria).
* **`tests/metrics/`**: Evaluación de calidad (perplexity, precisión, coherencia, DNI interference, HNSW).
* **`tests/training/`**: Convergencia de entrenamiento (IQAT, balanceo de pesos sinápticos).
* **`tests/ui_e2e/`**: Pruebas end-to-end de interfaz web con Playwright.
* **`tests/fixtures/`**: Datos de prueba compartidos (ej. `small_corpus.txt`).

---

## 🧬 3. Gestión de Modelos (`models/`)
* **`models/production/`**: Modelos soberanos y estables (Qwen2 0.5B, SmolLM2 135M).
* **`models/research/`**: Experimentos activos.
* **`models/gguf/`**: Modelos maestros de referencia.
* **`models/archive/`**: Histórico de versiones experimentales.
* *Nota:* estos artefactos son binarios grandes y no se versionan en git (ver `.gitignore`).

---

## 🛠️ 4. Ecosistema de Herramientas (`scripts/`)
* **`scripts/maintenance/`**: Respaldo, escaneo de modelos y sincronización con Hugging Face.
* **`scripts/data_processing/`**: Generación de datasets sintéticos y balanceo semántico.
* **`scripts/benchmarks/`**: Suite de evaluación de rendimiento y recuperación (Needle Test).
* **`scripts/export/`**: Transmutación y empaquetado de modelos binarios planos `.flat` y `.qemb`.
* **`scripts/debug/`**: Trazas tensoriales capa por capa y auditoría de paridad.
* **`scripts/training/`**: Destilación genómica y entrenamiento de centroides.

---

## 📊 5. Benchmarks de Rendimiento (`benchmarks/`)
* **`benchmarks/performance/bench_decode.py`**: Benchmark de decode por fase y tendencia KV-cache.
* **`benchmarks/performance/gaje_flat_benchmark.py`**: Benchmark del formato `.flat`.
* **`benchmarks/FINDINGS_WSL2_BENCHMARK_2026.md`**: Hallazgos de benchmarks WSL2.
* **`benchmarks/research/`** y **`benchmarks/logs/`**: experimentos exploratorios y resultados serializados.

---

## 🧬 6. Código Nativo (`src/` y `python/`)
* **`src/`**: Núcleo en Rust (kernels SIMD, LLM Engine, KV-Cache, Mmap Loader, Downloader multi-stream, Island Model). Solo se compila el CLI principal (`gaje-cli`) por defecto.
* **`python/gaje/`**: Puente PyO3 y wrappers de inferencia nativos.

---

## 📦 7. Contenido Archivado (`legacy/` y `docs/archive/`)
* **`legacy/archive/rust_bins/`**: Bins Rust exploratorios (trainers, breeders, MCTS) conservados como referencia.
* **`legacy/archive/scripts/`** y **`legacy/archive/scratch/`**: Scripts de prueba transitorios.
* **`docs/archive/research/`**: Notas de investigación exploratoria.
* **`docs/archive/legacy_versions/`**, **`docs/archive/plans/`** y **`docs/archive/reports/`**: Documentación de etapas previas (incluye `PLAN_2BIT_ANCHORED_QUANTIZATION.md`, frente 2-bit congelado).

---
*Documento consolidado bajo el protocolo GAJE-Flow (Agosto 2026).*
