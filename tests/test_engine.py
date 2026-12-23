"""Small deterministic tile tests without model downloads or GPU dependencies."""

import unittest
from unittest.mock import patch

import numpy as np

from backend import upscaler_engine as engine


class NearestModel:
    tile_pad = 2

    def __init__(self, scale, fail_at=None):
        self.scale = scale
        self.fail_at = fail_at
        self.calls = 0

    def enhance(self, image, outscale):
        self.calls += 1
        self.img = image
        if self.calls == self.fail_at:
            raise RuntimeError("tile failed")
        self.output = np.repeat(np.repeat(image, self.scale, axis=0), self.scale, axis=1)
        return self.output, "RGB"


class TilingTests(unittest.TestCase):
    def test_stitching_overlaps_and_odd_edges(self):
        image = np.arange(19 * 23 * 3, dtype=np.uint8).reshape(19, 23, 3)
        for scale in (2, 4):
            reference = NearestModel(scale).enhance(image, None)[0]
            for tile in (0, 5, 8, 23):
                with self.subTest(scale=scale, tile=tile):
                    model = NearestModel(scale)
                    result, mode = engine._TiledUpsampler(model, tile).enhance(image)
                    self.assertEqual(mode, "RGB")
                    np.testing.assert_array_equal(result, reference)
                    self.assertIsNone(model.img)
                    self.assertIsNone(model.output)

    def test_failure_never_reuses_previous_tile(self):
        model = NearestModel(4, fail_at=2)
        worker = engine._TiledUpsampler(model, 8)
        with self.assertRaisesRegex(RuntimeError, "tile failed"):
            worker.enhance(np.zeros((9, 17, 3), dtype=np.uint8))
        self.assertIsNone(model.img)
        self.assertIsNone(model.output)

    def test_model_switch_releases_previous_model_and_face_helper(self):
        with (
            patch.object(engine, "_model_cache", {}),
            patch.object(engine, "_build_torch_model", side_effect=[object(), object()]) as build,
        ):
            first = engine.get_upsampler("photo", "cuda", True)
            self.assertIs(first, engine.get_upsampler("photo", "cuda", True))
            engine._model_cache[("gfpgan", "cuda", 4)] = object()
            second = engine.get_upsampler("photo", "cuda", False)
            self.assertEqual(build.call_count, 2)
            self.assertEqual(list(engine._model_cache.values()), [second])
