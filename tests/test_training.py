"""CPU regressions for image preparation and SSIM dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from scene.dataset_readers import CameraInfo
from utils.camera_utils import loadCam


class CameraTests(unittest.TestCase):
    def load_image(self, image):
        args = SimpleNamespace(resolution=1, data_device="cpu")
        info = CameraInfo(
            uid=0, R=np.eye(3), T=np.zeros(3), FovX=1, FovY=1,
            image=image, image_path="", image_name="sample",
            width=image.width, height=image.height,
        )
        # Keep Camera's view and projection matrices on the CPU.
        with patch.object(torch.Tensor, "cuda", lambda tensor: tensor):
            return loadCam(args, 0, info, 1).original_image

    def test_rgba_mask_is_applied_to_each_color_channel(self):
        image = Image.new("RGBA", (5, 3), (255, 255, 255, 128))
        image.putpixel((1, 2), (255, 255, 255, 0))
        expected = torch.full((3, 3, 5), 128 / 255)
        expected[:, 2, 1] = 0
        torch.testing.assert_close(self.load_image(image), expected)

    def test_four_pixel_high_rgb_has_no_alpha(self):
        image = Image.new("RGB", (6, 4), (255, 0, 128))
        expected = torch.tensor([1., 0., 128 / 255])[:, None, None].expand(3, 4, 6)
        torch.testing.assert_close(self.load_image(image), expected)


class SSIMTests(unittest.TestCase):
    def test_both_backends_receive_the_unclamped_render(self):
        # The pinned Fused extension requires CUDA. Inspect the call boundary.
        with patch.dict("sys.modules", {"fused_ssim": None}):
            import train

        image = torch.full((3, 2, 2), 1.25)
        target = torch.zeros_like(image)
        with (patch.object(train, "torch_ssim") as original,
              patch.object(train, "fused_ssim") as fused):
            train.calculate_ssim(image, target, "torch")
            train.calculate_ssim(image, target, "fused")
        for index, expected in enumerate((image, target)):
            torch.testing.assert_close(original.call_args.args[index], expected)
            torch.testing.assert_close(fused.call_args.args[index], expected.unsqueeze(0))
        self.assertEqual(image.max().item(), 1.25)
