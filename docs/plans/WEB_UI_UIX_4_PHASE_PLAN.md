# Plan UI/UX en 4 Fases — Evolución de `gaje-web-ui` (12 Mejoras)

**Estado:** En Progreso — Fases 1, 2 y 3 completadas (`#1–#8, #12`) | Fase 4 pendiente  
**Alcance:** Submódulo `examples/ui/web_ui` (`gaje-web-ui`) + suite E2E `tests/ui_e2e/web_ui.test.js`  
**Restricciones Obligatorias (`AGENTS.md`):**
- Arquitectura **Zero-Build** (HTML/CSS/JS nativo sin bundlers ni frameworks externos).
- **Mobile-First PWA (`320px–480px`)**: cero recortes de botones táctiles (`flex-shrink: 0 !important`, `touch-action: manipulation`).
- **Regla de Oro de Overflow:** `overflow: visible !important` siempre en `.y2k-header`.
- **Tri-Theme Estricto:** `y2k-dark` (HIG-Apple + Y2K), `y2k-light` (Scandinavian Design, **`border-radius: 0px`** estricto y acentos Verde Bosque `#2c5234` / Ámbar `#b45309`), `y2k-zen` (E-Ink `#141313` + hairline `#2d2c2c` + Sage `#7a8c85`).
- **Soberanía Zero-Heuristics:** Ninguna heurística por nombre de archivo para plantillas de diálogo o capacidades; usar metadatos de `/api/info`, `/api/memory` o cabecera `FlatHeaderV2`.

---

## Mapa de Fases (12 Puntos)

| Fase | Enfoque | Puntos Cubiertos | Entregable Verificable |
| :---: | :--- | :---: | :--- |
| **Fase 1** | Visibilidad del Header y Flujo Diario Sin Fricción | **#1, #2, #4** | Píldora viva de modelo/motor, botón `+` nuevo chat y cero `confirm()`/`alert()` nativos |
| **Fase 2** | Memoria `.gmem` Tangible y Carga `.gaje` Drag & Drop | **#3, #5, #6** | Guardar en `.gmem` en 1 toque, chip desplegable de recuerdos usados y drop overlay `.gaje` |
| **Fase 3** | Conversación Avanzada, Onboarding y Pulido Tri-Theme | **#7, #8, #12** | Micro-métricas + Regenerar/Editar, 4 starter cards útiles, paleta `y2k-light` y bloques de código |
| **Fase 4** | Ergonomía Móvil PWA, Gestos Swipe y Atajos Desktop | **#9, #10, #11** | Teclado táctil inteligente + `safe-area`, swipe drawer y atajos `Ctrl/Cmd+K`, `/`, `Esc` |

---

## Fase 1 — Visibilidad del Header y Flujo Diario Sin Fricción (#1, #2, #4)

### Alcance Técnico
1. **#1 Píldora viva de Modelo/Motor en `.y2k-header` (`#header-model-pill`):**
   - Ubicada en `.y2k-header-left` (junto al logo GAJE) o al inicio de `.y2k-header-actions`.
   - Muestra LED de estado (`idle` gris, `loading` ámbar pulsante, `ready` verde/acento, `error` rojo) + etiqueta corta sincronizada con `ChatState.activeModel` y `ChatState.engineMode` (ej. `smollm2 · WASM`).
   - Al hacer clic abre directamente `#chat-actions-dropdown` enfocando `#model-select`.
   - En móvil (`≤480px`), trunca con `max-width: 96px; text-overflow: ellipsis;` o muestra solo LED + modo para no desplazar ningún botón de acción.
2. **#2 Botón `+` de Nueva Conversación (`#header-new-chat-btn`):**
   - Botón táctil `32×32px` con icono `+` junto a `#y2k-open-sidebar-btn` que invoca `ChatSidebarController.newSession()` sin abrir el drawer.
3. **#4 Eliminación de `confirm()` y `alert()` nativos:**
   - Reemplazar `confirm()` en `sidebar.js` (`clearBtn`, `deleteSession`) por confirmación inline de 2 clics (`data-confirm-armed="true"` → texto `"¿Seguro?"` durante 4 segundos antes de resetearse).
   - Reemplazar `alert()` de instrucciones de instalación PWA en `ui.js` por un toast/banner estilizado en los 3 temas (`ChatUtils.showToast`).

### Archivos Involucrados
- `examples/ui/web_ui/static/partials/header.html`
- `examples/ui/web_ui/static/css/base.css`, `y2k-light.css`, `y2k-zen.css`
- `examples/ui/web_ui/static/js/chat/toolbar.js`, `sidebar.js`, `ui.js`
- `tests/ui_e2e/web_ui.test.js`

### Criterios de Aceptación (BDD)
```gherkin
Scenario: Visibilidad instantánea de modelo y nuevo chat en 1 toque
  Given la PWA abierta en viewport 360x800 y 1280x800
  When observo el header unificado ".y2k-header"
  Then "#header-model-pill" y "#header-new-chat-btn" son visibles dentro del viewport
  And pulsar "#header-model-pill" abre "#chat-actions-dropdown"
  And eliminar historial usa confirmación inline sin invocar window.confirm
```

---

## Fase 2 — Memoria `.gmem` Tangible y Carga Local `.gaje` (#3, #5, #6)

### Alcance Técnico
1. **#3 Acción de 1 toque "Recordar en `.gmem`" en cada burbuja:**
   - Agregar botón discreto `.msg-remember-btn` junto a las acciones de cada mensaje (usuario y asistente) en `composer.js`.
   - Expone `ChatSidebarController.saveFactDirect(text, niche)` que guarda vía `POST /api/memory/remember` (modo nativo) o almacenamiento local (modo WASM), actualiza el contador `#sidebar-gmem-count` y cambia temporalmente el botón a `✓ En .gmem`.
2. **#5 Chip desplegable de memoria aplicada por respuesta (`🧬 N recuerdos .gmem`):**
   - Renderizar un `<details class="gmem-sources-disclosure">` compacto dentro de la burbuja del asistente cuando la respuesta reporte recuerdos inyectados (`meta.memory_hits` / `meta.rag_facts`).
   - En `y2k-light`, estilizado como ficha *Field Notes* cuadrada (`0px`, borde izquierdo ámbar `#b45309`); en `y2k-zen`, borde hairline `#2d2c2c` + etiqueta Sage `#7a8c85`.
   - Si el evento SSE `done` en `src/server/mod.rs` aún no incluye la lista resumida de `memory_hits`, exponerla de forma retrocompatible (`Vec<{ id, niche, similarity, text }>`).
3. **#6 Drag & Drop global de archivos `.gaje`:**
   - Añadir overlay `#gaje-drop-overlay` (hidden por defecto, `z-index: 250`) en `index.html`.
   - Listeners `dragenter`/`dragover`/`dragleave`/`drop` en `toolbar.js` que aceptan archivos `.gaje`/`.flat` y reutilizan exactamente el flujo verificado `GajeDB.validateFlatHeaderV2(file)` (4 KB) → `GajeDB.streamFileToOPFS()` → montaje en WASM Worker.

### Archivos Involucrados
- `examples/ui/web_ui/index.html`
- `examples/ui/web_ui/static/js/chat/composer.js`, `engine.js`, `sidebar.js`, `toolbar.js`
- `examples/ui/web_ui/static/css/messages.css`, `chat.css`
- `src/server/mod.rs` *(opcional/retrocompatible para `memory_hits` en SSE)*
- `tests/ui_e2e/web_ui.test.js`

### Criterios de Aceptación (BDD)
```gherkin
Scenario: Guardar mensaje en .gmem con un toque y ver drop overlay .gaje
  Given un mensaje visible en "#chat-window"
  When pulso el botón "Recordar en .gmem" del mensaje
  Then el hecho aparece en "#sidebar-gmem-list" y aumenta "#sidebar-gmem-count"
  When arrastro un archivo ".gaje" sobre la ventana
  Then aparece "#gaje-drop-overlay" y al soltarlo valida los primeros 4 KB de FlatHeaderV2
```

---

## Fase 3 — Conversación Avanzada, Onboarding y Pulido Tri-Theme (#7, #8, #12)

### Alcance Técnico
1. **#7 Micro-métricas discretas + Regenerar y Editar turno:**
   - Al pie de cada respuesta del asistente, renderizar una línea monoespaciada sutil (`tok/s · TTFT ms · tokens · motor`) cuando existan métricas en el evento `done` / WASM.
   - Botón **Regenerar** en el último mensaje del asistente (re-ejecuta el último prompt del usuario reemplazando la respuesta anterior).
   - Botón **Editar** en mensajes del usuario (copia el texto al composer `#user-input` con foco listo para reenviar).
2. **#8 Empty State enriquecido y 4 Starter Cards contextuales:**
   - Actualizar `static/partials/chat_starters.html` con un encabezado breve de estado + 4 tarjetas orientadas a capacidades reales de GAJE:
     1. *Memoria `.gmem`* (guardar y consultar un hecho atómico).
     2. *Resumen técnico estructurado*.
     3. *Generación/explicación de código*.
     4. *Acción directa:* `"Cargar modelo .gaje local..."` (dispara `#local-flat-file-input`).
3. **#12 Pulido cromático `y2k-light` y bloques de código:**
   - Corregir en `messages.css` el `border-right` de `.message.user` en `[data-theme="light"]` de `#0a84ff` a `#2c5234` (Verde Bosque nórdico oficial) y auditar cualquier residuo neón o `border-radius > 0` en tema claro.
   - En `markdown.js` y `messages.css`, envolver bloques `<pre><code>` con barra superior ligera mostrando el lenguaje (`rust`, `js`, `bash`, `text`) y botón de copia con confirmación visual inmediata (`Copiado ✓` durante 2 s).

### Archivos Involucrados
- `examples/ui/web_ui/static/partials/chat_starters.html`
- `examples/ui/web_ui/static/js/chat/composer.js`, `markdown.js`
- `examples/ui/web_ui/static/css/messages.css`, `y2k-light.css`, `y2k-zen.css`
- `tests/ui_e2e/web_ui.test.js`

### Criterios de Aceptación (BDD)
```gherkin
Scenario: Pulido visual y acciones de conversación en los 3 temas
  Given la pantalla inicial sin mensajes
  Then se muestran 4 tarjetas de inicio rápido incluyendo acceso a carga local .gaje
  And en tema "light" el borde derecho de ".message.user" usa #2c5234 con border-radius 0px
  And los bloques de código muestran etiqueta de lenguaje y botón copiar con estado "Copiado"
```

---

## Fase 4 — Ergonomía Móvil PWA, Gestos y Atajos Desktop (#9, #10, #11)

### Alcance Técnico
1. **#9 Teclado móvil inteligente y `safe-area-inset-bottom`:**
   - En `composer.js`, detectar entrada táctil primaria (`window.matchMedia('(pointer: coarse)').matches`): en móvil, `Enter` agrega salto de línea y se envía tocando `#send-btn`; en desktop (`pointer: fine`), `Enter` envía y `Shift+Enter` agrega nueva línea.
   - Actualizar el hint visual `.composer-hint` acorde al dispositivo y aplicar `padding-bottom: max(0.55rem, env(safe-area-inset-bottom))` a `.input-area` en `chat.css`.
2. **#10 Gestos Swipe para el Sidebar Drawer:**
   - En `sidebar.js`, registrar `touchstart`/`touchmove`/`touchend` pasivos:
     - Swipe derecha iniciando en el borde izquierdo (`startX <= 28px`, `dx >= 55px`, `|dy| < 40px`) → `ChatSidebarController.open()`.
     - Swipe izquierda dentro del drawer abierto (`dx <= -55px`, `|dy| < 40px`) → `ChatSidebarController.close()`.
3. **#11 Atajos de teclado Desktop:**
   - `Ctrl/Cmd + K`: abre el drawer y enfoca `#sidebar-search-input`.
   - `Ctrl/Cmd + Shift + O`: inicia nueva conversación (`newSession()`).
   - `/` (cuando ningún `input`/`textarea`/`select` tiene foco): enfoca `#user-input`.
   - `Escape`: si `ChatState.isGenerating` está activo, dispara `#stop-btn` para abortar inferencia; si no, cierra dropdowns y drawer.

### Archivos Involucrados
- `examples/ui/web_ui/static/js/chat/composer.js`, `sidebar.js`, `ui.js`
- `examples/ui/web_ui/static/css/chat.css`
- `tests/ui_e2e/web_ui.test.js`

### Criterios de Aceptación (BDD)
```gherkin
Scenario: Atajos desktop y ergonomía móvil sin regresiones
  Given la PWA en escritorio 1280x800
  When presiono "Control+k"
  Then se abre el sidebar drawer y "#sidebar-search-input" recibe foco
  When presiono "Escape"
  Then el sidebar drawer se cierra limpiamente
  Given la PWA en móvil 360x800
  Then todos los botones del header y composer respetan safe-area y permanecen dentro del viewport
```

---

## Protocolo de Verificación por Fase

Al finalizar cada fase (antes de hacer commit/push en `gaje-web-ui` y `gaje-semantic-compression`):
1. `node --check` en todos los archivos JS modificados.
2. `node scripts/verify_web_ui_integrity.mjs` (`OK`, 0 errores de assets en `sw.js`, versiones y `Apache-2.0`).
3. Commit con DCO (`git commit -s`) en `gaje-web-ui` y en `gaje-semantic-compression`.
4. Verificación en verde del pipeline **GAJE CI** (`Web UI Integrity, License Audit & Playwright E2E` en **Desktop `1280×800`** + **Mobile `360×800`** en los 3 temas).
