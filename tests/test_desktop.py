"""Desktop instance ownership and shutdown regression tests."""

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import desktop


class DesktopTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data_dir = Path(directory.name)

    def test_ignore_invalid_instance_records(self):
        path = self.data_dir / "instance.json"
        for content in ("{", "[]", '{"app":"PixelForge","port":65536}'):
            with self.subTest(content=content), patch.object(desktop, "http_json") as ping:
                path.write_text(content, encoding="utf-8")
                self.assertIsNone(desktop.read_instance(self.data_dir))
                ping.assert_not_called()

    def test_cleanup_preserves_replacement_instance(self):
        path = desktop.write_instance(self.data_dir, 8000, "current")
        desktop.clear_instance(self.data_dir, "previous")
        self.assertTrue(path.exists())
        desktop.clear_instance(self.data_dir, "current")
        self.assertFalse(path.exists())

    def test_quit_stops_local_window_when_server_is_gone(self):
        event = threading.Event()
        api = desktop.DesktopApi(self.data_dir, "test", 8000, event)
        with (
            patch.object(desktop._LOCAL_OPENER, "open", side_effect=ConnectionRefusedError),
            self.assertLogs("pixelforge", level="WARNING"),
        ):
            self.assertTrue(api.quit())
        self.assertTrue(event.is_set())
