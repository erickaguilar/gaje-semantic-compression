# Contributing to GAJE Semantic Compression

Thank you for your interest in contributing to **GAJE Semantic Compression**! We follow open governance and engineering practices aligned with **Linux Foundation / LF AI & Data**.

---

## 1. License & Developer Certificate of Origin (DCO)

- All contributions are licensed under the **Apache License, Version 2.0 (`Apache-2.0`)** (*inbound = outbound*). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Every commit **must** include a `Signed-off-by:` line certifying compliance with the [Developer Certificate of Origin (DCO) v1.1](https://developercertificate.org/):

```bash
git commit -s -m "feat(module): concise summary"
```

This appends:

```text
Signed-off-by: Your Name <your.email@example.com>
```

---

## 2. Development Workflow & Quality Gates

1. Branch from `develop` (never commit directly to `main`).
2. Follow **Conventional Commits** (`feat(...)`, `fix(...)`, `perf(...)`, `docs(...)`, `refactor(...)`, `test(...)`, `chore(...)`).
3. Keep production code zero-copy (`mmap` / `Arc<Vec<u8>>`) and isolate R&D prototypes behind `--features experimental`.
4. Before opening a Pull Request, verify locally:

```bash
cargo fmt --all -- --check
cargo clippy --lib --bin gaje-cli --no-default-features --features native -- -D warnings
cargo test --lib --no-default-features --features native
cargo test --lib
cargo test --lib --features "native,gpu,experimental"
node scripts/verify_web_ui_integrity.mjs
```

---

## 3. Empirical Truth Mandate

Compiling is necessary but not sufficient for numerical or inference changes. Any change affecting quantization (`Q4_0`, `Q8_0`, `I2_S`), KV-cache, attention, or RAG retrieval must include reproducible parity or perplexity checks (see [docs/meta/EMPIRICAL_TRUTH_STATE.md](docs/meta/EMPIRICAL_TRUTH_STATE.md)).

---

## 4. Code of Conduct & Security

- Participation is governed by our [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- To report security vulnerabilities, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.
