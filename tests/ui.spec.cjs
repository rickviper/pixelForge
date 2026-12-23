const { test, expect } = require('playwright/test');
const { join } = require('node:path');

const url = process.env.PIXELFORGE_TEST_URL || 'http://127.0.0.1:8000';
const fixture = join(__dirname, '../frontend/icons/icon-192.png');

test.beforeEach(async ({ page }) => {
  await page.goto(url);
  await expect(page.locator('#modelList button')).toHaveCount(4);
});

for (const width of [390, 768, 1280]) {
  test(`queue remains visible and adds one card per image at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 820 });
    const queue = page.locator('#queue');
    await queue.evaluate((el) => {
      window.cards = 0;
      new MutationObserver((changes) => {
        for (const change of changes) window.cards += change.addedNodes.length;
      }).observe(el, { childList: true });
    });
    await page.locator('#fileInput').setInputFiles(Array(8).fill(fixture));
    await expect(queue).toContainText('192×192');
    await expect(queue.locator(':scope > *')).toHaveCount(8);
    expect(await queue.evaluate((el) => el.clientHeight)).toBeGreaterThan(100);
    expect(await page.evaluate(() => window.cards)).toBe(8);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.getByTitle('Clear queue').click();
    await expect(queue.locator('img')).toHaveCount(0);
  });
}

test('classical upscale, compare, download and ZIP', async ({ page }) => {
  await page.locator('#classical').check();
  await page.locator('#scale').selectOption('2');
  await page.locator('#fileInput').setInputFiles(fixture);
  await page.locator('#upscaleBtn').click();
  const compare = page.getByRole('button', { name: /compare/i });
  await expect(compare).toBeVisible();
  await compare.click();
  await expect(page.locator('#detailTable')).toContainText('384 x 384');
  await expect(page.locator('#cmpAfter')).toHaveJSProperty('naturalWidth', 384);
  const slider = page.locator('#cmp');
  await slider.press('ArrowRight');
  expect(Number(await slider.getAttribute('aria-valuenow'))).toBeGreaterThan(50);
  const file = page.waitForEvent('download');
  await page.locator('#detailDownload').click();
  expect((await file).suggestedFilename()).toMatch(/\.png$/);
  await page.keyboard.press('Escape');
  await expect(compare).toBeFocused();
  const zip = page.waitForEvent('download');
  await page.getByTitle('Download all as ZIP').click();
  expect((await zip).suggestedFilename()).toMatch(/\.zip$/);
});

test('queued removals, additions during a batch and ZIP availability', async ({ page }) => {
  await page.locator('#classical').check();
  await page.locator('#fileInput').setInputFiles([fixture, fixture]);
  let release;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  let requests = 0;
  await page.route('**/api/upscale', async (route) => {
    requests++;
    await gate;
    await route.continue();
  });
  await page.locator('#upscaleBtn').click();
  try {
    const remove = page.getByTitle('Remove from queue');
    await expect(remove.first()).toBeDisabled();
    await expect(page.getByTitle('Download all as ZIP')).toBeDisabled();
    await remove.last().click();
    await page.locator('#fileInput').setInputFiles(fixture);
  } finally {
    release();
  }
  await expect(page.locator('#upscaleBtn')).toBeEnabled();
  await expect(page.getByTitle('Download all as ZIP')).toBeEnabled();
  await expect(page.locator('#queue')).toContainText('queued');
  expect(requests).toBe(1);
  await page.locator('#upscaleBtn').click();
  await expect(page.locator('#queue a[download]:visible')).toHaveCount(2);
  expect(requests).toBe(2);
});

test('web mode keeps the guide available offline and recovers on refresh', async ({
  page,
  context,
}) => {
  test.skip(
    await page.evaluate(() => !!window.__PIXELFORGE_DESKTOP__),
    'Desktop mode has no service worker',
  );
  await page.waitForFunction(() => !!navigator.serviceWorker.controller);
  const cached = await page.evaluate(async () => {
    const cacheNames = (await caches.keys()).filter((name) => name.startsWith('pixelforge-'));
    const assets = await Promise.all(cacheNames.map(async (name) => (await caches.open(name)).keys()));
    return assets.flat().map((req) => new URL(req.url).pathname);
  });
  expect(cached).toContain('/static/app.js');
  expect(cached.some((path) => path.startsWith('/api/'))).toBe(false);
  await context.setOffline(true);
  await page.reload();
  await expect(page.locator('#gpuBadge')).toHaveText('Backend offline');
  await page.getByRole('button', { name: 'Options guide' }).click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await page.keyboard.press('Escape');
  await context.setOffline(false);
  await page.getByTitle('Refresh device info').click();
  await expect(page.locator('#modelList button')).toHaveCount(4);
});
