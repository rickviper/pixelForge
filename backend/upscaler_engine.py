"""Upscaler engine: device detection, Real-ESRGAN loading, fallback classical upscale."""
from __future__ import annotations

import logging
import os
import shutil
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

log = logging.getLogger(__name__)


def _prepare_torchvision():
    """BasicSR imports the old module name. Defer torch until AI is needed."""
    import sys

    from torchvision.transforms import functional

    sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)


WEIGHTS_DIR = Path(
    os.environ.get("PIXELFORGE_WEIGHTS_DIR")
    or (Path(__file__).resolve().parent.parent / "weights")
)


def _rrdb_params(scale: int, blocks: int = 23) -> dict[str, int]:
    return {
        "num_in_ch": 3, "num_out_ch": 3, "num_feat": 64,
        "num_block": blocks, "num_grow_ch": 32, "scale": scale,
    }


MODEL_REGISTRY = {
    "realesrgan-x4plus": {
        "label": "Real-ESRGAN x4plus (General Photo)",
        "file": "RealESRGAN_x4plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "netscale": 4,
        "params": _rrdb_params(4),
        "default_tile": 256,
        "description": "Best all-round. People, landscapes, product shots.",
    },
    "realesrnet-x4plus": {
        "label": "Real-ESRNet x4plus (Faithful, less hallucination)",
        "file": "RealESRNet_x4plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
        "netscale": 4,
        "params": _rrdb_params(4),
        "default_tile": 256,
        "description": "More faithful to original, fewer AI details.",
    },
    "realesrgan-x4plus-anime": {
        "label": "Real-ESRGAN x4 Anime (Anime / Illustration)",
        "file": "RealESRGAN_x4plus_anime_6B.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "netscale": 4,
        "params": _rrdb_params(4, blocks=6),
        "default_tile": 256,
        "description": "Optimized for anime, cartoons, line art.",
    },
    "realesrgan-x2plus": {
        "label": "Real-ESRGAN x2plus (2x, cleaner)",
        "file": "RealESRGAN_x2plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "netscale": 2,
        "params": _rrdb_params(2),
        "default_tile": 256,
        "description": "Native 2x model, sharper for small boosts.",
    },
}


def get_device_info() -> dict:
    info: dict = {"device": "cpu", "device_label": "CPU", "cuda_available": False,
                  "mps_available": False, "gpu_name": None, "vram_total_mb": None,
                  "torch_version": None, "cuda_version": None, "half_precision_ok": False}
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if hasattr(torch.backends, "mps"):
            try:
                info["mps_available"] = torch.backends.mps.is_available()
            except (AttributeError, OSError, RuntimeError):
                log.debug("MPS detection failed", exc_info=True)
        if info["cuda_available"]:
            info["device"] = "cuda"
            try:
                info["gpu_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                info["vram_total_mb"] = round(props.total_memory / 1024 / 1024)
            except (AssertionError, OSError, RuntimeError):
                log.debug("CUDA device details unavailable", exc_info=True)
            info["cuda_version"] = getattr(torch.version, "cuda", None)
            info["device_label"] = f"CUDA GPU ({info.get('gpu_name') or 'GPU'})"
            info["half_precision_ok"] = True
        elif info["mps_available"]:
            info["device"] = "mps"
            info["device_label"] = "Apple MPS GPU"
        else:
            info["device"] = "cpu"
            info["device_label"] = "CPU"
    except (ImportError, OSError, RuntimeError, AttributeError) as e:
        info["error"] = str(e)
    return info


def ensure_weights(model_key: str) -> Path:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = MODEL_REGISTRY[model_key]
    dest = WEIGHTS_DIR / cfg["file"]
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    # download with progress
    tmp = dest.with_suffix(".downloading")
    print(f"[upscaler] downloading {cfg['file']} ...")
    try:
        # urlretrieve has no timeout, so a hung connection would block the only
        # upscale worker (and every queued job) forever. A socket timeout makes
        # the request fail, the endpoint fall back to classical and a later
        # attempt retry cleanly.
        with urllib.request.urlopen(cfg["url"], timeout=60) as response, open(
            tmp, "wb"
        ) as handle:
            expected_size = response.headers.get("Content-Length")
            shutil.copyfileobj(response, handle, 1024 * 256)
            if expected_size and handle.tell() != int(expected_size):
                raise OSError(f"{cfg['file']} download incomplete")
        if tmp.stat().st_size < 1_000_000:
            raise OSError(f"{cfg['file']} download looks truncated")
        tmp.replace(dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return dest


_model_cache: dict = {}


def _redirect_runtime_downloads() -> None:
    """Make GFPGAN/facexlib write their weights into our writable data dir.

    Both libraries normally download into their installed package directory,
    which may be read-only (and is inside the PyInstaller bundle when frozen).
    """
    import facexlib.utils.misc as facexlib_misc
    import gfpgan.utils as gfpgan_utils

    root = str(WEIGHTS_DIR.parent)
    gfpgan_utils.ROOT_DIR = root
    facexlib_misc.ROOT_DIR = root


def _build_torch_model(model_key: str, device: str, fp16: bool):
    """Build RealESRGANer instance (cached per model+device+fp16)."""
    _prepare_torchvision()
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    cfg = MODEL_REGISTRY[model_key]
    weight_path = ensure_weights(model_key)

    model = RRDBNet(**cfg["params"])

    use_half = bool(fp16 and device == "cuda")
    upsampler = RealESRGANer(
        scale=cfg["netscale"],
        model_path=str(weight_path),
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=use_half,
        device=device,
    )
    return upsampler


def get_upsampler(model_key: str, device: str, fp16: bool):
    key = (model_key, device, fp16)
    if key not in _model_cache:
        # Jobs run serially. Retain only the active model and its face helper.
        _model_cache.clear()
        _model_cache[key] = _build_torch_model(model_key, device, fp16)
    return _model_cache[key]


class _TiledUpsampler:
    """Use Real-ESRGAN on padded tiles and assemble uint8 output in host memory.

    The library's own tiler keeps a full floating-point output on the GPU
    and catches inference errors inside the tile loop. A failed tile must
    instead fail the entire job so the caller can run a clean fallback.
    """

    def __init__(self, engine, tile):
        self.engine = engine
        self.scale = engine.scale
        # x2 uses pixel unshuffle, so tile origins must be even.
        self.tile = tile + tile % 2 if self.scale == 2 else tile

    def _run(self, image):
        try:
            return self.engine.enhance(image, outscale=None)[0]
        finally:
            # Cached RealESRGANer instances retain these between calls.
            self.engine.img = self.engine.output = None

    def enhance(self, image, outscale=None):
        if outscale not in (None, self.scale):
            raise ValueError("Face and background scales must match")
        h, w = image.shape[:2]
        tile, scale = self.tile, self.scale
        if not tile or max(w, h) <= tile:
            return self._run(image), "RGB"

        output = np.empty((h * scale, w * scale, 3), dtype=np.uint8)
        pad = self.engine.tile_pad
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                top, left = max(0, y - pad), max(0, x - pad)
                bottom, right = min(h, y + tile), min(w, x + tile)
                patch = image[top:bottom + pad, left:right + pad]
                result = self._run(patch)
                output[y*scale:bottom*scale, x*scale:right*scale] = result[
                    (y-top)*scale:(bottom-top)*scale, (x-left)*scale:(right-left)*scale
                ]
        return output, "RGB"


def upscale_ai(img_bgr: np.ndarray, model_key: str, tile: int, device: str, fp16: bool,
               face_enhance: bool = False):
    """Run Real-ESRGAN, propagating any failure to the classical fallback."""
    import torch
    upsampler = _TiledUpsampler(get_upsampler(model_key, device, fp16), tile)
    face_enhancer = None
    if face_enhance:
        from gfpgan import GFPGANer
        _redirect_runtime_downloads()
        key = ("gfpgan", device, upsampler.scale)
        if key not in _model_cache:
            _model_cache[key] = GFPGANer(
                model_path="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
                upscale=upsampler.scale, arch="clean", channel_multiplier=2,
                bg_upsampler=upsampler, device=device)
        face_enhancer = _model_cache[key]
        face_enhancer.bg_upsampler = upsampler
    t0 = time.perf_counter()
    with torch.inference_mode():
        if face_enhancer is not None:
            try:
                output = face_enhancer.enhance(img_bgr, has_aligned=False,
                                               only_center_face=False, paste_back=True)[2]
            finally:
                face_enhancer.face_helper.clean_all()
                face_enhancer.face_helper.input_img = None
        else:
            output, _ = upsampler.enhance(img_bgr)
    return output, time.perf_counter() - t0


def upscale_classical(pil_img: Image.Image, scale: float, denoise: float, sharpen: float) -> Image.Image:
    """High-quality non-AI fallback: denoise + Lanczos + unsharp."""
    img = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
    if denoise and denoise > 0:
        arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        h = int(np.clip(denoise * 10, 1, 10))
        arr = cv2.fastNlMeansDenoisingColored(arr, None, h, h, 7, 21)
        img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    w, h = img.size
    img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    if sharpen and sharpen > 0:
        img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=int(sharpen * 150), threshold=2))
    return img


def post_process_bgr(img_bgr: np.ndarray, target_size: tuple[int, int],
                     denoise: float, sharpen: float) -> np.ndarray:
    """Always match the oriented input dimensions times the requested scale."""
    out = img_bgr
    if out.shape[1::-1] != target_size:
        out = cv2.resize(out, target_size, interpolation=cv2.INTER_LANCZOS4)
    if denoise and denoise > 0:
        h = int(np.clip(denoise * 10, 1, 10))
        out = cv2.fastNlMeansDenoisingColored(out, None, h, h, 7, 21)
    if sharpen and sharpen > 0:
        # unsharp via PIL for stability
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil = pil.filter(ImageFilter.UnsharpMask(radius=2, percent=int(sharpen * 150), threshold=2))
        out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return out
