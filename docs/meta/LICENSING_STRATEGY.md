# ⚖️ Estrategia de Licenciamiento y Hoja de Ruta hacia la Linux Foundation

**Estado:** Adoptado oficialmente (`Apache-2.0`)  
**Vigencia:** Desde `v1.7.4-alpha` (Prioridad 4 — Gobernanza)  
**SPDX Identifier:** `Apache-2.0`  
**Alcance:** Todo el ecosistema GAJE (`gaje-semantic-compression`, núcleo Rust `gaje-cli`/`_impl`, bindings Python/WASM y frontend PWA `gaje-web-ui`).

---

## 1. Decisión Formal

El proyecto **GAJE Semantic Compression** adopta la licencia **Apache License, Version 2.0 (`Apache-2.0`)** en la totalidad de sus repositorios y artefactos, reemplazando la licencia previa `AGPL-3.0-only`.

### Fundamento Técnico y Estratégico
1. **Alineación directa con la Linux Foundation (LF AI & Data / CNCF):**
   - `Apache-2.0` es la licencia estándar recomendada en los *Technical Charters* de la Linux Foundation y **LF AI & Data** (hogar de proyectos como ONNX, Milvus y Ray).
   - Aprobada por la OSI, permisiva y con **concesión explícita de derechos de patente y cláusula de represalia por patentes**, requisito clave para adopción institucional y corporativa.
2. **Adopción sin fricción en Edge, Móvil y Cloud:**
   - Permite incrustar el motor `.gaje`, la memoria `.gmem` y el runtime WebAssembly en aplicaciones Android/iOS, SDKs integrados, herramientas CLI y servicios cloud sin restricciones de copyleft de red.
3. **Trazabilidad limpia de autoría:**
   - La migración desde `AGPL-3.0-only` a `Apache-2.0` se realizó con el 100% del historial de commits atribuido al autor original del proyecto, garantizando una cadena de titularidad limpia antes de la apertura a contribuciones externas.

---

## 2. Reglas de Cumplimiento (`Apache-2.0`)

- **Archivos obligatorios en la raíz de cada repositorio:**
  - [`LICENSE`](../../LICENSE): Texto íntegro y oficial de *Apache License, Version 2.0 (January 2004)*.
  - [`NOTICE`](../../NOTICE): Aviso de atribución y derechos de autor del proyecto GAJE.
- **Manifiestos de paquetes sincronizados:**
  - Rust: `license = "Apache-2.0"` en [`Cargo.toml`](../../Cargo.toml).
  - Python: `license = {text = "Apache-2.0"}` en [`pyproject.toml`](../../pyproject.toml).
  - Node/E2E: `"license": "Apache-2.0"` en [`package.json`](../../package.json).
  - Web UI: [`examples/ui/web_ui/LICENSE`](../../examples/ui/web_ui/LICENSE) y [`examples/ui/web_ui/NOTICE`](../../examples/ui/web_ui/NOTICE).
- **Higiene de dependencias (Outbound Compatibility):**
  - Todas las dependencias transitivas en `Cargo.lock` deben ser compatibles con `Apache-2.0` (ej. `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `MPL-2.0` en crates aislados, `Unicode-3.0`, `Zlib`).
  - Se prohíbe introducir dependencias bajo licencias copyleft fuertes (`GPL`, `AGPL`, `SSPL`, `BUSL`).

---

## 3. Hoja de Ruta hacia LF AI & Data (Etapa Sandbox)

Para preparar una futura postulación a **LF AI & Data (Linux Foundation)**, el proyecto sigue esta lista de preparación progresiva:

- [x] **Licencia OSI permisiva estándar (`Apache-2.0`)** en todo el repositorio y submódulo `gaje-web-ui`, acompañada de `NOTICE`.
- [x] **Auditoría inicial de dependencias Rust (`Cargo.lock`)** verificando 0 dependencias `GPL`/`AGPL`.
- [x] **DCO (*Developer Certificate of Origin*):** Requisito de firma `Signed-off-by:` (`git commit -s`) documentado en [`CONTRIBUTING.md`](../../CONTRIBUTING.md) bajo el modelo *inbound = outbound*.
- [x] **Documentación de gobernanza abierta:** Publicados [`GOVERNANCE.md`](../../GOVERNANCE.md), [`CONTRIBUTING.md`](../../CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](../../CODE_OF_CONDUCT.md) y [`SECURITY.md`](../../SECURITY.md).
- [x] **CI/CD automatizado:** Creados `.github/workflows/ci.yml`, `.github/workflows/wasm-build.yml` y `.github/workflows/release.yml` junto a `scripts/verify_web_ui_integrity.mjs`.
- [ ] **OpenSSF Best Practices Badge & Neutralidad de activos al postular:** Obtener insignia OpenSSF en verde tras los primeros runs de CI, migrar los repositorios a una organización dedicada en GitHub y coordinar patrocinio con un miembro de LF AI & Data para la propuesta *Sandbox*.
