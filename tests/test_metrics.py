"""Real CPU image loading, SSIM and PSNR. Stub LPIPS to avoid downloading VGG."""
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

import metrics


class MetricsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name)
        self.method = self.model / "test/ours_7000"
        self.outputs = [self.model / name for name in ("results.json", "per_view.json")]
        for path in self.outputs:
            path.write_text('{"previous": 42}')
        self.lpips = self.enterContext(patch.object(metrics, "lpips", return_value=torch.tensor(0.1)))

    def pair(self, method, target=64):
        for subdir, level in (("renders", 32), ("gt", target)):
            folder = method / subdir
            folder.mkdir(parents=True)
            Image.new("RGB", (16, 16), (level,) * 3).save(folder / "view.png")

    def check_failure(self, reason, *others):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(metrics.evaluate([self.model, *others], device="cpu"), 1)
        self.assertIn(reason, stderr.getvalue())
        for path in self.outputs:
            self.assertEqual(path.read_text(), '{"previous": 42}')

    def test_missing_and_empty_inputs(self):
        self.check_failure("FileNotFoundError")
        self.method.parent.mkdir()
        self.check_failure("No checkpoints")
        (self.method / "renders").mkdir(parents=True)
        self.check_failure("ours_7000/gt")
        (self.method / "gt").mkdir()
        self.check_failure("No paired images")
        (self.method / "gt/view.png").touch()
        self.check_failure("Unpaired images")
        self.lpips.assert_not_called()

    def test_bad_image_and_shape(self):
        self.pair(self.method)
        gt = self.method / "gt/view.png"
        gt.write_bytes(b"broken")
        self.check_failure("UnidentifiedImageError")
        Image.new("RGB", (16, 15)).save(gt)
        self.check_failure("Shape mismatch")
        self.lpips.assert_not_called()

    def test_invalid_metric_or_late_failure_preserves_both_files(self):
        self.pair(self.method)
        for metric, value in (("psnr", math.inf), ("psnr", -math.inf),
                              ("ssim", math.nan), ("lpips", math.inf)):
            with self.subTest(metric=metric, value=value):
                with patch.object(metrics, metric, return_value=torch.tensor(value)):
                    self.check_failure("Invalid " + metric.upper())
        self.pair(self.method.parent / "ours_8000")
        self.lpips.side_effect = [torch.tensor(0.1), RuntimeError("VGG unavailable")]
        self.check_failure("VGG unavailable")

    def test_later_model_succeeds_with_identical_images(self):
        other = self.model / "second"
        self.pair(other / "test/ours_7000", target=32)
        self.check_failure("FileNotFoundError", other)
        summary, views = [json.loads((other / p.name).read_text())["ours_7000"]
                          for p in self.outputs]
        self.assertEqual(summary["PSNR"], math.inf)
        self.assertEqual(views["PSNR"]["view.png"], math.inf)
        self.assertAlmostEqual(summary["SSIM"], 1.0)
        self.assertAlmostEqual(summary["LPIPS"], 0.1)
