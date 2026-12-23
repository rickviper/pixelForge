# Testing PixelForge

PixelForge is a local desktop and web app. The highest risks are incorrect output pixels, memory pressure from large batches, lost queue entries and accidental disclosure of image metadata. Use generated fixtures and isolated output directories. Do not run tests against a user's saved work.

## Automated checks

With the Python dependencies installed, run these commands from the source folder.

```bash
python -m pip install ruff==0.17.8
ruff check backend desktop.py tests
python -m unittest discover -s tests
```

The API tests use temporary files. Tiling tests check odd sizes, edge pixels, failed tiles and cache eviction with a deterministic model. The standard suite requires no GPU or model downloads.

Start a separate local server with an empty output directory.

```bash
PIXELFORGE_OUTPUTS_DIR="$(mktemp -d)" python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In another terminal, run the browser tests. Node 24 LTS and Playwright are development tools only.

```bash
npm install --no-save --no-package-lock playwright
npx playwright install chromium
npx playwright test tests --workers=1 --trace retain-on-failure
```

Set `PIXELFORGE_TEST_URL` to point at another isolated instance. The desktop launcher disables the service worker, so the offline test runs in web mode only. GitHub Actions runs the CPU and Chromium checks.

## Release checks

- Run the Windows build script on a CUDA machine. Its self-test must use Real-ESRGAN on CUDA. Inspect the engine and dimensions in `dist/selftest-data/selftest.json`.
- Inspect desktop, tablet and phone layouts with a real browser. Check keyboard focus, file selection, the guide, comparison dragging, downloads, errors, retry and offline recovery. Check native WebView2 downloads separately on Windows.
- Compare a multi-tile image against the prior version after decoding both PNGs. Measure the same input, scale, tile and device, separating model startup from warm jobs. Check file size alongside encoding speed.
- When changing optional models, exercise their first download and a second offline run with cached weights.

Database, account and distributed load tests do not apply to the local single-worker design.
