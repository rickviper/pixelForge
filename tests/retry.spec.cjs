const { test, expect } = require('playwright/test');
test('queue errors are retryable and completed items are skipped', async ({ page }) => {
  await page.goto(process.env.PIXELFORGE_TEST_URL || 'http://127.0.0.1:8000');
  await expect(page.locator('#modelList button')).toHaveCount(4);
  await page.locator('#classical').check();
  const f = require('node:path').join(__dirname, '../frontend/icons/icon-192.png');
  let calls = 0;
  await page.route('**/api/upscale', (route) =>
    ++calls === 1 ? route.fulfill({ status: 400, json: { detail: 'Invalid file' } }) : route.continue(),
  );
  await page.locator('#fileInput').setInputFiles([f, f]);
  await page.locator('#upscaleBtn').click();
  await expect(page.locator('#queue')).toContainText('Invalid file');
  await expect(page.locator('#queue a[download][href]:visible')).toHaveCount(1);
  await page.locator('#upscaleBtn').click();
  await expect(page.locator('#queue a[download][href]:visible')).toHaveCount(2);
  expect(calls).toBe(3);
});
