# GAJE Semantic Compression Governance

This document defines the open technical governance model for **GAJE Semantic Compression** (including the native Rust engine, Python/WASM bindings, and `gaje-web-ui` PWA), designed for neutrality and future alignment with **Linux Foundation / LF AI & Data**.

---

## 1. Guiding Principles

- **Openness:** Anyone may participate, submit patches, and earn maintainer status regardless of organizational affiliation.
- **Empirical Rigor:** Technical decisions are resolved by reproducible benchmarks, parity tests, and documented specifications (SDD → BDD → TDD).
- **License Neutrality:** All repositories under the GAJE ecosystem are governed under the **Apache License, Version 2.0 (`Apache-2.0`)** with DCO sign-off (`inbound = outbound`). See [docs/meta/LICENSING_STRATEGY.md](docs/meta/LICENSING_STRATEGY.md).

---

## 2. Project Roles

### Contributors
Anyone who submits issues, pull requests, benchmarks, documentation, or design reviews under the DCO and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

### Reviewers
Active contributors with demonstrated domain expertise in one or more areas (`src/compute`, `src/nn`, `src/io`, `src/server`, `examples/ui/web_ui`) who review pull requests for correctness, performance, and empirical fidelity.

### Maintainers (Technical Steering)
Maintainers hold merge rights, steward releases (`v*.*.*`), and safeguard architectural integrity and security.

- **Current Lead Maintainer:** Erick Jonathan Aguilar García (`@erickaguilar`)
- **Adding Maintainers:** Any Reviewer with sustained, high-quality contributions may be nominated by an existing Maintainer and approved by lazy consensus (no unresolved objections within 7 days).
- **Stepping Down / Emeritus:** Maintainers may step down at any time or transition to Emeritus status after 6 months of inactivity.

---

## 3. Decision-Making Process

1. **Routine changes:** Reviewed via Pull Request on `develop` with passing CI checks (`.github/workflows/ci.yml`).
2. **Architectural changes & roadmaps:** Documented as plans under `docs/plans/` and decided via open discussion and consensus among Maintainers.
3. **Releases:** Tagged semantically (`vX.Y.Z`) from verified `main` commits with reproducible checksums (`SHA256SUMS.txt`).

---

## 4. Roadmap Toward Neutral Foundation Hosting

As external adoption and multi-organization contributions grow, the project commits to migrating project assets (GitHub organization, trademarks, and domain) into a neutral governance structure consistent with **LF AI & Data** Sandbox requirements.
