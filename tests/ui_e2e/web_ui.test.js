const { test, expect } = require('@playwright/test');
const path = require('path');
const fs = require('fs');

test.describe('GAJE Helix Web UI — Formal E2E Test Suite', () => {
  const screenshotDir = path.join(__dirname, 'screenshots');
  if (!fs.existsSync(screenshotDir)) {
    fs.mkdirSync(screenshotDir, { recursive: true });
  }

  async function gotoApp(page) {
    // Avoid stalling on external Google Fonts in headless CI environments
    await page.route(/fonts\.(googleapis|gstatic)\.com/, (route) => route.abort());
    await page.goto('/', { waitUntil: 'domcontentloaded' });
    await expect(page.locator('#y2k-menu-btn')).toBeVisible({ timeout: 10000 });
    await expect(page.locator('#user-input')).toBeVisible({ timeout: 10000 });
  }

  test('1. Core Layout and Header Architecture', async ({ page }) => {
    await gotoApp(page);

    // 1.1 Verificar Título de la Plataforma
    await expect(page).toHaveTitle(/GAJE Helix \| Genomic Semantic Compression Platform/);

    // 1.2 Verificar Marca y Logotipo Y2K
    const brand = page.locator('header .y2k-brand');
    await expect(brand).toBeVisible();
    await expect(brand).toContainText('GAJE');

    // 1.3 Verificar header unificado (sin barra duplicada #chat-toolbar) y controles principales dentro de header.y2k-header
    await expect(page.locator('#chat-toolbar')).toHaveCount(0);
    const header = page.locator('header.y2k-header');
    await expect(header.locator('#y2k-menu-btn')).toBeVisible();
    await expect(header.locator('#y2k-open-sidebar-btn')).toBeVisible();
    await expect(header.locator('#chat-overflow-menu-btn')).toBeVisible();

    // 1.4 Verificar el área de entrada del chat
    const userInput = page.locator('#user-input');
    await expect(userInput).toBeVisible();
    await expect(userInput).toHaveAttribute('placeholder', /Escribe un mensaje/);
  });

  test('2. Three-Theme Selection System (Dark HIG, Light Scandinavian, Zen Focus)', async ({ page }) => {
    await gotoApp(page);
    const html = page.locator('html');

    // 2.1 Abrir menú hamburguesa
    const menuBtn = page.locator('#y2k-menu-btn');
    await menuBtn.click();

    const dropdown = page.locator('#y2k-menu-dropdown');
    await expect(dropdown).toBeVisible();

    // 2.2 Probar Tema Oscuro (Dark HIG)
    const darkBtn = page.locator('.y2k-theme-opt-btn[data-theme-val="dark"]');
    await expect(darkBtn).toBeVisible();
    await darkBtn.click();
    await expect(html).toHaveAttribute('data-theme', 'dark');
    await page.screenshot({ path: path.join(screenshotDir, 'theme-dark-hig.png'), animations: 'disabled' });

    // 2.3 Probar Tema Zen (E-Ink Minimalist)
    const zenBtn = page.locator('.y2k-theme-opt-btn[data-theme-val="zen"]');
    await expect(zenBtn).toBeVisible();
    await zenBtn.click();
    await expect(html).toHaveAttribute('data-theme', 'zen');
    await page.screenshot({ path: path.join(screenshotDir, 'theme-zen-focus.png'), animations: 'disabled' });

    // 2.4 Probar Tema Claro (Light Scandinavian)
    const lightBtn = page.locator('.y2k-theme-opt-btn[data-theme-val="light"]');
    await expect(lightBtn).toBeVisible();
    await lightBtn.click();
    await expect(html).toHaveAttribute('data-theme', 'light');
    await page.screenshot({ path: path.join(screenshotDir, 'theme-light-scandinavian.png'), animations: 'disabled' });
  });

  test('3. Chat Toolbar and Actions Dropdown Integration', async ({ page }) => {
    await gotoApp(page);

    // 3.1 Abrir el menú de herramientas y acciones del chat (•••)
    const actionsBtn = page.locator('#chat-overflow-menu-btn');
    await expect(actionsBtn).toBeVisible();
    await actionsBtn.click();

    const actionsDropdown = page.locator('#chat-actions-dropdown');
    await expect(actionsDropdown).toBeVisible();

    // 3.2 Verificar selector de modelo y motor
    await expect(page.locator('#model-select')).toBeVisible();
    await expect(page.locator('#engine-mode-select')).toBeVisible();

    // 3.3 Verificar botón de exportar bitácora (.md) y borrar historial
    const exportLogBtn = page.locator('#export-log-btn');
    await expect(exportLogBtn).toBeVisible();
    await expect(exportLogBtn).toContainText('Exportar Bitácora (.md)');

    const clearHistoryBtn = page.locator('#clear-history-btn');
    await expect(clearHistoryBtn).toBeVisible();
    await expect(clearHistoryBtn).toContainText('Borrar Historial');

    // 3.4 Verificar opción de carga local de modelo .gaje
    await expect(page.locator('#load-local-flat-btn')).toBeVisible();
  });

  test('4. Composer Input & Starter Cards Interaction', async ({ page }) => {
    await gotoApp(page);

    // 4.1 Verificar que escribir en #user-input habilita #send-btn
    const userInput = page.locator('#user-input');
    const sendBtn = page.locator('#send-btn');
    await userInput.fill('Hola GAJE');
    await expect(sendBtn).toBeEnabled();
    await userInput.fill('');

    // 4.2 Verificar que las tarjetas de inicio rápido carguen y existan
    const firstStarter = page.locator('.starter-card').first();
    await expect(firstStarter).toBeVisible({ timeout: 10000 });
    const promptText = await firstStarter.getAttribute('data-prompt');
    expect(promptText).toBeTruthy();

    // 4.3 Hacer clic en una tarjeta despacha el prompt hacia el chat
    await firstStarter.click();
    await expect(page.locator('#chat-window')).toContainText(promptText);
  });

  test('5. Minimalist Header Menu (PWA & Tri-Theme Only, No Redundant Nav Links)', async ({ page }) => {
    await gotoApp(page);

    const menuBtn = page.locator('#y2k-menu-btn');
    await menuBtn.click();

    const dropdown = page.locator('#y2k-menu-dropdown');
    await expect(dropdown).toBeVisible();

    // Sin enlaces redundantes (Chat Sandbox, Historial, arquitectura ni docs)
    await expect(dropdown.locator('a[href="index.html"]')).toHaveCount(0);
    await expect(dropdown.locator('#header-open-sidebar-btn')).toHaveCount(0);
    await expect(dropdown.locator('a[href="architecture.html"]')).toHaveCount(0);
    await expect(dropdown.locator('a[href="docs.html"]')).toHaveCount(0);

    // Mantiene selector Tri-Theme y acción PWA
    await expect(dropdown.locator('#pwa-install-btn')).toBeVisible();
    await expect(dropdown.locator('.y2k-theme-opt-btn')).toHaveCount(3);
  });

  test('6. Mobile-First Viewport & Tri-Theme Invariants (.y2k-header overflow & 0px light radius)', async ({ page }) => {
    await gotoApp(page);
    const vp = page.viewportSize();
    const themes = ['dark', 'light', 'zen'];

    for (const theme of themes) {
      await page.evaluate((t) => {
        document.documentElement.setAttribute('data-theme', t);
      }, theme);

      // .y2k-header overflow MUST never be hidden
      const headerOverflow = await page.locator('header.y2k-header').evaluate((el) => {
        const cs = window.getComputedStyle(el);
        return { overflow: cs.overflow, overflowX: cs.overflowX, overflowY: cs.overflowY };
      });
      expect(headerOverflow.overflow).not.toBe('hidden');
      expect(headerOverflow.overflowY).not.toBe('hidden');

      // Core control buttons must remain visible and inside viewport bounds
      for (const selector of ['#header-model-pill', '#header-new-chat-btn', '#y2k-menu-btn', '#y2k-open-sidebar-btn', '#chat-overflow-menu-btn', '#send-btn']) {
        const el = page.locator(selector);
        await expect(el).toBeVisible();
        const box = await el.boundingBox();
        expect(box).not.toBeNull();
        expect(box.x).toBeGreaterThanOrEqual(0);
        expect(box.x + box.width).toBeLessThanOrEqual(vp.width + 2);
      }

      // In y2k-light (Scandinavian Design), buttons/panels must maintain 0px border-radius
      if (theme === 'light') {
        await expect(page.locator('#send-btn')).toHaveCSS('border-radius', '0px');
        await expect(page.locator('#header-model-pill')).toHaveCSS('border-radius', '0px');
      }
    }
  });

  test('7. Sidebar .gmem Memory Mini-Panel Add & Delete Flow', async ({ page }) => {
    await gotoApp(page);

    const openSidebarBtn = page.locator('#y2k-open-sidebar-btn');
    await expect(openSidebarBtn).toBeVisible();
    await openSidebarBtn.click();

    const toggleBtn = page.locator('#sidebar-gmem-toggle');
    await expect(toggleBtn).toBeVisible({ timeout: 10000 });
    await toggleBtn.click();

    const factText = 'GAJE usa licencia Apache-2.0 para Linux Foundation.';
    await page.locator('#sidebar-gmem-input').fill(factText);
    await page.locator('#sidebar-gmem-add-btn').click();

    const factItem = page.locator('#sidebar-gmem-list .gmem-item', { hasText: factText });
    await expect(factItem).toBeVisible();

    await factItem.locator('.gmem-delete-btn').click();
    await expect(factItem).toHaveCount(0);
  });

  test('8. Zero-Server WASM <-> Native Server Mode Switching & Apache-2.0 Footer Badge', async ({ page }) => {
    await gotoApp(page);
    const vp = page.viewportSize();

    const footerBadge = page.locator('.license-badge');
    await expect(footerBadge).toHaveText('Apache-2.0', { timeout: 10000 });
    if (vp && vp.width >= 768) {
      await expect(footerBadge).toBeVisible();
    }

    const actionsBtn = page.locator('#chat-overflow-menu-btn');
    await actionsBtn.click();
    const engineSelect = page.locator('#engine-mode-select');
    await expect(engineSelect).toBeVisible();

    await engineSelect.selectOption('native');
    expect(await page.evaluate(() => window.ChatState.engineMode)).toBe('native');

    await engineSelect.selectOption('wasm');
    expect(await page.evaluate(() => window.ChatState.engineMode)).toBe('wasm');
  });

  test('9. Phase 1 UI/UX: Live Model Pill, Quick New Chat Button & Zero Native Confirm/Alert', async ({ page }) => {
    let nativeDialogFired = false;
    page.on('dialog', async (dialog) => {
      nativeDialogFired = true;
      await dialog.dismiss();
    });

    await gotoApp(page);

    // 9.1 Clicking #header-model-pill opens #chat-actions-dropdown and syncs engine mode
    const modelPill = page.locator('#header-model-pill');
    await expect(modelPill).toBeVisible();
    await modelPill.click();
    await expect(page.locator('#chat-actions-dropdown')).toBeVisible();

    await page.locator('#engine-mode-select').selectOption('wasm');
    await expect(page.locator('#header-model-pill-mode')).toHaveText('WASM');
    await page.locator('#engine-mode-select').selectOption('native');
    await expect(page.locator('#header-model-pill-mode')).toHaveText('Nativo');

    // Close dropdown by clicking pill again
    await modelPill.click();
    await expect(page.locator('#chat-actions-dropdown')).toBeHidden();

    // 9.2 Quick "+" new chat button in unified header starts a fresh session
    const prevSession = await page.evaluate(() => window.ChatSidebarController?.activeSessionId);
    await page.locator('#header-new-chat-btn').click();
    const nextSession = await page.evaluate(() => window.ChatSidebarController?.activeSessionId);
    expect(nextSession).not.toBe(prevSession);

    // 9.3 Sidebar "Limpiar" arms inline 2-step confirmation without native window.confirm()
    await page.locator('#y2k-open-sidebar-btn').click();
    const clearBtn = page.locator('#sidebar-clear-btn');
    await expect(clearBtn).toBeVisible();
    await clearBtn.click();
    await expect(clearBtn).toHaveAttribute('data-confirm-armed', 'true');
    await expect(clearBtn).toContainText('¿Seguro?');
    expect(nativeDialogFired).toBe(false);
  });

  test('10. Phase 2 UI/UX: 1-Tap Remember in .gmem, Sources Chip & Global .gaje Drop Overlay', async ({ page }) => {
    await gotoApp(page);

    // 10.1 Render a user message and click 1-tap "Recordar en .gmem"
    const sampleFact = 'GAJE utiliza memoria hipocampal mmap .gmem de sub-milisegundo.';
    await page.evaluate((txt) => {
      window.ChatComposerController?.addMessage(txt, 'user');
    }, sampleFact);

    const rememberBtn = page.locator('.message.user .msg-remember-btn').last();
    await expect(rememberBtn).toBeVisible();
    await rememberBtn.click();
    await expect(rememberBtn).toHaveAttribute('data-remembered', 'true');

    // Verify it was saved into the sidebar .gmem panel
    await page.locator('#y2k-open-sidebar-btn').click();
    const gmemToggle = page.locator('#sidebar-gmem-toggle');
    await gmemToggle.click();
    await expect(page.locator('#sidebar-gmem-list .gmem-item', { hasText: sampleFact })).toBeVisible();
    await page.locator('#sidebar-close-btn').click();

    // 10.2 Render an assistant response with memory telemetry and inspect .gmem sources chip
    await page.evaluate(() => {
      window.ChatComposerController?.addMessage(
        'La capital administrativa recordada es París.',
        'bot',
        {
          latency_ms: 420,
          memory: {
            latency_ms: 0.42,
            retrieved_facts: ['La capital de Francia es París.']
          }
        }
      );
    });

    const sourcesDisclosure = page.locator('.gmem-sources-disclosure').last();
    await expect(sourcesDisclosure).toBeVisible();
    await expect(sourcesDisclosure.locator('.gmem-sources-summary')).toContainText('1 recuerdo .gmem aplicado');
    await sourcesDisclosure.locator('.gmem-sources-summary').click();
    await expect(sourcesDisclosure.locator('.gmem-source-item')).toContainText('La capital de Francia es París.');

    // Verify 0px radius in y2k-light Field Notes style
    await page.evaluate(() => document.documentElement.setAttribute('data-theme', 'light'));
    await expect(sourcesDisclosure).toHaveCSS('border-radius', '0px');

    // 10.3 Global Drag & Drop overlay activates on file dragenter and hides on dragleave
    const dropOverlay = page.locator('#gaje-drop-overlay');
    await expect(dropOverlay).toBeHidden();
    await page.evaluate(() => {
      const dt = new DataTransfer();
      dt.items.add(new File(['GAJE'], 'demo.gaje', { type: 'application/octet-stream' }));
      window.dispatchEvent(new DragEvent('dragenter', { bubbles: true, cancelable: true, dataTransfer: dt }));
    });
    await expect(dropOverlay).toBeVisible();
    await page.evaluate(() => {
      const dt = new DataTransfer();
      dt.items.add(new File(['GAJE'], 'demo.gaje', { type: 'application/octet-stream' }));
      window.dispatchEvent(new DragEvent('dragleave', { bubbles: true, cancelable: true, dataTransfer: dt }));
    });
    await expect(dropOverlay).toBeHidden();
  });

  test('11. Phase 3 UI/UX: 4 Starter Cards, Edit/Regenerate, y2k-light #2c5234 Accent & Code Copy', async ({ page }) => {
    await gotoApp(page);

    // 11.1 Four contextual starter cards including local .gaje trigger
    const starters = page.locator('.starter-card');
    await expect(starters).toHaveCount(4, { timeout: 10000 });
    await expect(page.locator('.starter-card[data-action="load-local-gaje"]')).toBeVisible();

    // 11.2 User message edit button populates composer & light theme uses Forest Jade (#2c5234)
    await page.evaluate(() => {
      document.documentElement.setAttribute('data-theme', 'light');
      window.ChatComposerController?.addMessage('Prompt editable de prueba', 'user');
    });
    const userMsg = page.locator('.message.user').last();
    await expect(userMsg).toHaveCSS('border-right-color', 'rgb(44, 82, 52)');
    await expect(userMsg).toHaveCSS('border-radius', '0px');
    await userMsg.locator('.msg-edit-btn').click();
    await expect(page.locator('#user-input')).toHaveValue('Prompt editable de prueba');
    await expect(page.locator('#send-btn')).toBeEnabled();

    // 11.3 Assistant message renders TTFT/tokens telemetry, regenerate button & code block copy feedback
    await page.evaluate(() => {
      window.ChatComposerController?.addMessage(
        '```rust\nfn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x,y)| x*y).sum() }\n```',
        'bot',
        { latency_ms: 350, ttft_ms: 42, tokens_per_second: '56.1', completion_tokens: 18 }
      );
    });
    const botMsg = page.locator('.message.bot').last();
    await expect(botMsg.locator('.pill-ttft')).toContainText('TTFT 42ms');
    await expect(botMsg.locator('.pill-tokens')).toContainText('18 tok');
    await expect(botMsg.locator('.msg-regen-btn')).toBeVisible();
    await expect(botMsg.locator('.code-lang')).toHaveText('RUST');

    const codeCopyBtn = botMsg.locator('.code-copy-btn');
    await codeCopyBtn.click();
    await expect(codeCopyBtn).toHaveClass(/copied/);
    await expect(codeCopyBtn).toContainText('Copiado');
  });

  test('12. Phase 4 UI/UX: Desktop Keyboard Shortcuts (Ctrl+K, /, Esc, Ctrl+Shift+O) & Safe-Area Bounds', async ({ page }) => {
    await gotoApp(page);
    const vp = page.viewportSize();

    // 12.1 Ctrl+K opens sidebar drawer; Escape closes it
    await page.keyboard.press('Control+k');
    const drawer = page.locator('#chat-sidebar-drawer');
    await expect(drawer).toHaveClass(/open/);
    if (vp && vp.width > 600) {
      await expect(page.locator('#sidebar-search-input')).toBeFocused();
    }

    await page.keyboard.press('Escape');
    await expect(drawer).not.toHaveClass(/open/);

    // 12.2 Escape closes #chat-actions-dropdown
    await page.locator('#chat-overflow-menu-btn').click();
    await expect(page.locator('#chat-actions-dropdown')).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(page.locator('#chat-actions-dropdown')).toBeHidden();

    // 12.3 '/' outside editable elements focuses #user-input
    await page.evaluate(() => document.activeElement?.blur?.());
    await page.keyboard.press('/');
    await expect(page.locator('#user-input')).toBeFocused();

    // 12.4 Ctrl+Shift+O starts a new chat session
    const prevSid = await page.evaluate(() => window.ChatSidebarController?.activeSessionId);
    await page.keyboard.press('Control+Shift+O');
    const nextSid = await page.evaluate(() => window.ChatSidebarController?.activeSessionId);
    expect(nextSid).not.toBe(prevSid);

    // 12.5 Input area remains strictly within viewport bounds
    const inputBox = await page.locator('.input-area').boundingBox();
    expect(inputBox).not.toBeNull();
    expect(inputBox.x).toBeGreaterThanOrEqual(0);
    expect(inputBox.x + inputBox.width).toBeLessThanOrEqual(vp.width + 2);
    expect(inputBox.y + inputBox.height).toBeLessThanOrEqual(vp.height + 2);
  });
});
