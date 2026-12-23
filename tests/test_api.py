"""Regression tests using the real API and temporary output files."""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend import app as api


class ApiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.outputs = Path(tmp.name)
        for target, value in (
            ("OUTPUTS", self.outputs),
            ("DESKTOP", False),
            ("get_device_info", lambda: {"device": "cpu"}),
        ):
            override = patch.object(api, target, value)
            override.start()
            self.addCleanup(override.stop)
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)

    def upload(self, data, **settings):
        return self.client.post(
            "/api/upscale",
            files={"file": ("a #1.png", data)},
            data={"force_classical": True, "scale": 2, **settings},
        )

    def test_color_key_transparency_and_jpeg_matte(self):
        buf = io.BytesIO()
        Image.new("RGB", (7, 5), "red").save(buf, "PNG", transparency=(255, 0, 0))
        for fmt in ("PNG", "WEBP", "JPEG"):
            with self.subTest(fmt=fmt):
                result = self.upload(buf.getvalue(), output_format=fmt).json()
                response = self.client.get(result["download_url"])
                with Image.open(io.BytesIO(response.content)) as output:
                    self.assertEqual(output.size, (14, 10))
                    if fmt == "JPEG":
                        self.assertEqual(output.getpixel((0, 0)), (255, 255, 255))
                    else:
                        self.assertEqual(output.convert("RGBA").getpixel((0, 0))[3], 0)

    def test_exif_orientation_and_privacy(self):
        buf = io.BytesIO()
        exif = Image.Exif()
        exif[274], exif[315] = 6, "Example"
        Image.new("RGB", (5, 7)).save(buf, "JPEG", exif=exif, dpi=(200, 200))
        for keep in (True, False):
            result = self.upload(buf.getvalue(), keep_exif=keep).json()
            with Image.open(self.outputs / result["download_file"]) as output:
                self.assertEqual(output.size, (14, 10))
                self.assertNotIn(274, output.getexif())
                self.assertEqual(output.getexif().get(315), "Example" if keep else None)
                self.assertEqual(round(output.info["dpi"][0]), 200)

    def test_malformed_dpi_is_ignored(self):
        image = Image.new("RGB", (2, 2))
        for value in [(72,), (float("nan"), 72), (72, float("inf")), ("bad", 96), (72, -1)]:
            with self.subTest(value=value):
                image.info["dpi"] = value
                self.assertIsNone(api._read_dpi(image))
                self.assertEqual(api._image_info(image, 0, "test.png")["dpi"], "—")

    def test_invalid_upload_and_auth(self):
        self.assertEqual(self.client.post("/api/upscale").status_code, 422)
        self.assertEqual(self.upload(b"invalid").status_code, 400)
        with patch.object(api, "DESKTOP", True), patch.object(api, "DESKTOP_TOKEN", "test"):
            self.assertEqual(self.upload(b"invalid").status_code, 403)
            self.assertNotIn("test", self.client.get("/api/ping").text)

    def test_zip_all_files_including_duplicate_names(self):
        names = [f"{i:012x}_photo.png" for i in range(51)]
        for i, name in enumerate(names):
            (self.outputs / name).write_bytes(bytes([i]))
        url = self.client.post("/api/batch-zip", json={"files": names}).json()["zip_url"]
        with zipfile.ZipFile(io.BytesIO(self.client.get(url).content)) as archive:
            self.assertEqual(len(set(archive.namelist())), 51)
            self.assertEqual(archive.read("photo (51).png"), bytes([50]))

    def test_missing_file_does_not_silently_create_partial_zip(self):
        (self.outputs / "example.png").touch()
        response = self.client.post("/api/batch-zip", json={"files": ["example.png", "lost.png"]})
        self.assertEqual(response.status_code, 400)

    def test_oversized_output_rejected_before_inference(self):
        buf = io.BytesIO()
        Image.new("RGB", (10, 10)).save(buf, "PNG")
        with patch.object(api, "MAX_OUTPUT_PIXELS", 399, create=True):
            self.assertEqual(self.upload(buf.getvalue()).status_code, 400)

    def test_exact_size_even_if_face_engine_changes_dimensions(self):
        buf = io.BytesIO()
        Image.new("RGB", (9, 7)).save(buf, "PNG")
        with patch.object(api, "upscale_ai", return_value=(np.zeros((28, 36, 3), np.uint8), 1)):
            result = self.upload(
                buf.getvalue(),
                force_classical=False,
                face_enhance=True,
                model="realesrgan-x2plus",
                scale=3,
            ).json()
        self.assertEqual(result["upscaled"]["resolution"], "27 x 21")

    def test_classical_skips_device_probe_and_labels_cpu(self):
        buf = io.BytesIO()
        Image.new("RGB", (8, 9)).save(buf, "PNG")
        with patch.object(api, "get_device_info", side_effect=AssertionError("unneeded torch probe")):
            result = self.upload(buf.getvalue()).json()
        self.assertEqual(result["engine"]["device"], "cpu")
        self.assertFalse(result["settings"]["fp16"])

    def test_ai_failure_reports_fallback_and_correct_output(self):
        buf = io.BytesIO()
        Image.new("RGB", (11, 13)).save(buf, "PNG")
        with (
            patch.object(api, "upscale_ai", side_effect=RuntimeError("tile failed")),
            self.assertLogs("pixelforge.jobs", level="ERROR"),
        ):
            result = self.upload(buf.getvalue(), force_classical=False, scale=3).json()
        self.assertIn("tile failed", result["fallback_note"])
        self.assertEqual(result["engine"]["method"], "classical-lanczos")
        self.assertEqual(result["upscaled"]["resolution"], "33 x 39")
