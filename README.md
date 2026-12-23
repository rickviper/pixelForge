# PixelForge

![Python 3.10 to 3.12](docs/badges/python.svg)
![Real-ESRGAN](docs/badges/engine.svg)
![CUDA, MPS and CPU](docs/badges/device.svg)
![2×, 3× and 4× upscaling](docs/badges/scale.svg)

**Upscale images on your own computer.** Drop a batch into PixelForge, choose a model, then drag the comparison slider to inspect each result. Download individual images or collect the finished batch in a ZIP.

![PixelForge workspace with the pixel-art forge, upload area, queue and image settings](docs/screenshots/workspace.png)

[Windows](#windows-quick-start) · [Run from source](#run-from-source) · [Model guide](#choose-a-model) · [Build](#build-the-windows-app) · [API](#local-api) · [Testing](docs/testing.md)

## Windows quick start

1. Extract the **whole portable folder** from a [Windows release](https://github.com/rickviper/pixelForge/releases) or [build it locally](#build-the-windows-app). Keep `_internal` next to `PixelForge.exe`.
2. Double-click **PixelForge.exe**. The launcher starts a loopback server and opens WebView2 or your default browser.
3. Choose **Browse files** or drop images onto the landscape. Select **Auto** for device-based settings, then choose **Upscale queue**.
4. Open **Compare** to check dimensions, format, file size, processing time and the engine that ran. Move the divider with the mouse, touch or arrow keys. Press Escape to close.
5. Save a single image or use **Download ZIP** when the batch finishes.

The portable build includes the Photo model. Other models and optional face restoration weights download on first use. Processing stays local. You can work offline once the required weights are cached.

## See the result

The screenshot below shows the app's original 400 × 168 landscape enlarged to 1600 × 672 with the Photo model on an NVIDIA RTX 2050.

![Before and after slider comparing the original valley illustration with its 4× output, alongside image metadata](docs/screenshots/comparison.png)

<details>
<summary>Mobile layout with a completed image</summary>

<img src="docs/screenshots/mobile.png" width="340" alt="PixelForge on a phone with a completed image, Compare button and settings below the queue">

</details>

## Choose a model

| Model | Native scale | Good starting point for |
| --- | --- | --- |
| Photo | 4× | General photography and landscapes |
| Faithful | 4× | Photos where preserving original textures matters |
| Anime | 4× | Illustrations, line art and animation frames |
| Clean | 2× | Smaller enlargements with less intermediate work |
| Classical mode | Direct resize | Fast Lanczos previews without a neural network |

- **Scale** multiplies both dimensions. A 4× enlargement has 16 times the pixels. AI models run at native scale before PixelForge resizes to your requested dimensions.
- **GPU memory** depends on tile size and the model. On a 4 GB CUDA GPU, start with 256 px and FP16. Try 128 px if memory is tight. Disabling tiling processes the entire image at once.
- **Face enhance** uses GFPGAN and may change facial details. Allow extra time and disk space for the first download.
- **Output** supports lossless PNG, JPEG and WebP. PNG and WebP preserve transparency. JPEG uses a white background. Quality applies to JPEG and WebP.
- **Keep EXIF** is off by default. Enable it only when you want to retain metadata, which can include GPS coordinates. PixelForge applies image orientation before resizing.
- **Batch behavior** is sequential. Settings are captured at the start. Files added mid-batch wait for the next run. Run the queue again to retry failures without repeating completed jobs. A classical fallback is labeled in the queue and explained in Compare.

### Limits and local files

Each upload can be up to 50 MiB and 80 megapixels. Final output is limited to 200 megapixels. If the native AI result would exceed that limit but the requested output fits, PixelForge uses classical resizing. WebP dimensions cannot exceed 16,383 pixels per side.

The portable app stores results in `PixelForge-Data/outputs/`, model files in `weights/` under the same data directory and diagnostics in `logs/pixelforge.log`. If the portable folder is read-only, the launcher falls back to `%LOCALAPPDATA%\PixelForge`. Clearing the queue leaves saved files on disk. Old batch ZIPs are cleaned up when another archive is created.

## Run from source

Use Python 3.10–3.12 and [uv](https://docs.astral.sh/uv/). Run the commands from the directory containing `pyproject.toml`. The frontend is served by FastAPI and needs no Node build.

```bash
uv sync
uv run --no-sync uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open [localhost:8000](http://localhost:8000). On Linux, macOS or WSL, `bash run.sh` also handles setup. The browser can install the app as a PWA. The interface and guide are available offline after the first successful load. Upscaling still requires the local server.

For a native desktop window, run the following instead.

```bash
uv sync --extra desktop
uv run --no-sync python desktop.py
```

For NVIDIA acceleration, install matching [PyTorch and torchvision wheels](https://pytorch.org/get-started/locally/) in the same environment after syncing. Check the device indicator and the engine in Compare to confirm what actually ran.

### Docker and source packages

`docker compose up --build` starts the app on [localhost:8000](http://localhost:8000). The supplied Compose configuration requests an NVIDIA GPU and needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/). Weights and outputs persist in host directories.

`bash package.sh 1.0.0` makes a lightweight source ZIP without downloaded weights, user outputs or the Python environment.

## Build the Windows app

In PowerShell with uv installed, run the following from the source folder.

```powershell
.\build_windows.ps1
```

The script creates a Python 3.12 environment, installs CUDA PyTorch, packages the app with PyInstaller and runs a CUDA upscale. The default wheel index is `cu130`. Set `TORCH_INDEX` to use a different compatible index. If you already prepared `.venv-win`, use `.\build_windows.ps1 -SkipInstall`.

| Build artifact | Location |
| --- | --- |
| Windows portable app | `dist/PixelForge/PixelForge.exe` |
| CUDA self-test report | `dist/selftest-data/selftest.json` |
| WSL helper output after `bash build_windows.sh` | `dist/PixelForge-Windows/` |

The build is unsigned. Keep the executable and runtime together. In a portable folder, these commands are useful for checking a deployment or running without a window.

```powershell
.\PixelForge.exe --selftest
.\PixelForge.exe --selftest-upscale --data-dir .\test-data
.\PixelForge.exe --no-window --no-browser --port 8000
```

## Local API

| Request | Result |
| --- | --- |
| `GET /api/ping` | Liveness, process ID and version |
| `GET /api/system` | Device capabilities and available models |
| `POST /api/upscale` | Multipart upload, input and output details, engine, download link and any fallback note |
| `GET /api/download/{fname}` | Image or ZIP download |
| `POST /api/batch-zip` | JSON body with a `files` array of raw `download_file` values, returning `zip_url` |

```bash
curl -F "file=@photo.png" -F "scale=2" -F "output_format=WEBP" http://127.0.0.1:8000/api/upscale
```

The example targets the standalone server. Additional form fields include `model`, `tile`, `use_fp16`, `face_enhance`, `jpeg_quality`, `denoise`, `sharpen`, `keep_exif` and `force_classical`.

Desktop POST requests require the per-launch `X-PixelForge-Token`. The UI sends it automatically. Keep `instance.json` private. The standalone web server has no authentication and is intended for local use.

## Performance and verification

On one Windows RTX 2050 laptop, the previous and revised portable builds produced identical decoded pixels for a 4× classical PNG and a tiled Photo 4× CUDA sample. These local measurements describe those fixtures only.

| Measurement | Previous | Revised |
| --- | ---: | ---: |
| Queue rows inserted for 50 files | 2,550 | 50 |
| Browser resource bytes on initial load, excluding HTML | 1,112,016 | 102,111 |
| Median classical 4× PNG request, 384 × 384 RGB input, five runs | 370 ms | 204 ms |

The faster PNG encoder produced a 0.18% larger file in that comparison. Tiled AI processing now assembles the result in host memory and releases GPU tile buffers between calls.

See [testing and release checks](docs/testing.md) for Python tests, Playwright workflows and CUDA verification. PixelForge uses [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), [GFPGAN](https://github.com/TencentARC/GFPGAN) and [BasicSR](https://github.com/XPixelGroup/BasicSR).
