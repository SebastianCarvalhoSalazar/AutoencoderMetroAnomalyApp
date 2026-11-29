// Capturas de la página multilínea para el README (no hace aserciones: eso lo cubre red_multilinea.js).
// Uso: node tests/e2e/readme_assets.js <url_base> <dir_salida>
const { chromium, devices } = require('playwright');
const fs = require('fs');
const path = require('path');
const [base, out] = process.argv.slice(2);
const url = base.replace(/\/$/, '') + '/Red_multilinea';

async function idle(p) {
  await p.waitForTimeout(300);
  for (let i = 0; i < 160 && await p.locator('[data-testid="stStatusWidget"]').count(); i++) await p.waitForTimeout(250);
  await p.waitForTimeout(1200);
}

async function setDate(p, ddmmyyyy) {
  const inp = p.locator('[data-testid="stDateInput"] input').first();
  await inp.click(); await inp.press('Control+A'); await inp.press('Backspace');
  for (let i = 0; i < 12; i++) await inp.press('Backspace');
  await inp.pressSequentially(ddmmyyyy, { delay: 25 }); await inp.press('Enter');
  await idle(p); await p.keyboard.press('Escape'); await idle(p);
  if ((await inp.inputValue()) !== ddmmyyyy) throw new Error('fecha no aplicada ' + ddmmyyyy);
}

async function mainShot(p, file, maxH) {
  const box = await p.locator('[data-testid="stMain"]').first().boundingBox();
  const h = Math.min(box.height, maxH);
  await p.screenshot({ path: path.join(out, file), clip: { x: box.x, y: box.y, width: box.width, height: h }, fullPage: true });
}

(async () => {
  fs.mkdirSync(path.join(out, 'frames'), { recursive: true });
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: 1440, height: 1800 }, deviceScaleFactor: 1 });
  const p = await ctx.newPage();
  await p.goto(url, { waitUntil: 'networkidle' });
  await p.waitForSelector('[data-testid="stTable"]', { timeout: 180000 });
  await idle(p);
  // 1. Red y día: incidente real del 28/08/2023 (esquema de las 11 líneas + tabla por línea)
  await setDate(p, '28/08/2023');
  await mainShot(p, 'red_dia.png', 1700);
  // 2. Fotogramas por hora (04–22 h) del esquema, para el GIF
  const slider = p.locator('.vega-bindings input[type="range"]').first();
  for (let h = 4; h <= 22; h++) {
    await slider.evaluate((el, v) => { el.value = v; el.dispatchEvent(new Event('input', { bubbles: true })); }, String(h));
    await p.waitForTimeout(450);
    const box = await p.locator('.vega-embed').first().boundingBox();
    await p.screenshot({ path: path.join(out, 'frames', `hora_${String(h).padStart(2, '0')}.png`),
                         clip: { x: box.x, y: box.y, width: box.width, height: box.height + 40 } });
  }
  // 3. Pestañas de pronóstico y de catálogo de modelos
  for (const [tab, file] of [[/Pronóstico/, 'pronostico.png'], [/Modelos y datos/, 'catalogo.png']]) {
    await p.getByRole('tab', { name: tab }).click(); await idle(p);
    await mainShot(p, file, 1700);
  }
  // 4. Móvil: esquema de la red
  const m = await b.newContext({ ...devices['iPhone 13'] });
  const pm = await m.newPage();
  await pm.goto(url, { waitUntil: 'networkidle' });
  await pm.waitForSelector('[data-testid="stTable"]', { timeout: 180000 });
  await idle(pm);
  const el = pm.locator('.vega-embed').first();
  await el.scrollIntoViewIfNeeded(); await pm.waitForTimeout(400);
  await el.screenshot({ path: path.join(out, 'movil_red.png') });
  // 5. Página de investigación de modelos (solo si existe en esta rama)
  if (process.argv[4] === '--investigacion') {
    const pi = await ctx.newPage();
    await pi.goto(base.replace(/\/$/, '') + '/Investigacion_modelos', { waitUntil: 'networkidle' });
    await pi.waitForSelector('[data-testid="stMain"] h1', { timeout: 180000 });
    await idle(pi);
    await mainShot(pi, 'investigacion.png', 1700);
  }
  await b.close();
  console.log('OK');
})().catch(e => { console.error('FALLO', e); process.exit(1); });
