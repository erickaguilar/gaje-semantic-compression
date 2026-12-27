# Security Policy

## Supported Versions

Security fixes are maintained on the latest `main` release and active `develop` branch (`v1.7.x`).

| Version | Supported |
| :--- | :---: |
| `1.7.x` (`develop` / `main`) | Yes |
| `< 1.7.0` | No |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, please report them privately using one of the following channels:
1. **GitHub Security Advisories** ("Report a vulnerability" under the repository's *Security* tab).
2. Direct private contact with the project maintainer (`@erickaguilar`) if Security Advisories are unavailable.

Please include:
- Affected component (`gaje-cli`, `gaje-server`, `mcp`, `mmap` parser `.gaje`/`.gmem`, or `gaje-web-ui`).
- Steps to reproduce or a minimal proof-of-concept input.
- Potential impact (e.g., out-of-bounds read in binary parser, path traversal, SSRF, XSS).

## Response Timeline

- **Acknowledgment:** Within 72 hours.
- **Triage & Fix Target:** Within 14 days for critical/high severity issues, with coordinated disclosure and credit (unless anonymity is requested).

## Security Design Baselines

- **Binary Parsers (`.gaje`, `.gmem`, GGUF):** All offsets, lengths, and magic headers (`FlatHeaderV2`, `GMEM`) must be bounds-checked before slice access.
- **HTTP & MCP Memory Endpoints:** Enforce payload size limits (`<= 8192 bytes` for `/api/memory/remember`), path traversal rejection (`..`), and atomic writes (`tmp + fsync + rename`).
- **Model Downloads (`gaje-cli pull`):** Support SHA-256 checksum verification against the model catalog.
