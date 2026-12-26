"""Unit tests for field corruptions, YAML configs, model registry, and optional PyTorch smoke test."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rice_perception.data.transforms import CORRUPTION_REGISTRY
from rice_perception.models.factory import MATCHED_PAIRS, MODEL_REGISTRY
from rice_perception.utils import load_config


class TestCorruptionsAndConfigs(unittest.TestCase):
    def test_all_field_corruptions_preserve_shape_and_modify_image(self) -> None:
        rng = np.random.default_rng(123)
        base_arr = rng.integers(40, 220, size=(128, 128, 3), dtype=np.uint8)
        base_img = Image.fromarray(base_arr, mode="RGB")

        for name, fn in CORRUPTION_REGISTRY.items():
            for severity in (1, 3, 5):
                out = fn(base_img, severity)
                self.assertEqual(out.size, base_img.size, msg=f"{name} s={severity}")
                self.assertEqual(out.mode, "RGB")
                out_arr = np.asarray(out)
                self.assertFalse(np.array_equal(base_arr, out_arr), msg=f"{name} s={severity} was no-op")

    def test_all_yaml_configs_are_valid(self) -> None:
        config_dir = ROOT / "configs"
        yaml_files = sorted(config_dir.glob("*.yaml"))
        self.assertGreaterEqual(len(yaml_files), 6)

        for cfg_path in yaml_files:
            cfg = load_config(cfg_path)
            self.assertIn("experiment_name", cfg, msg=cfg_path.name)
            self.assertIn("data", cfg, msg=cfg_path.name)
            self.assertIn("model", cfg, msg=cfg_path.name)
            self.assertIn("training", cfg, msg=cfg_path.name)
            self.assertIn(cfg["model"]["name"], MODEL_REGISTRY, msg=cfg_path.name)
            self.assertEqual(len(cfg["seeds"]), 3, msg=cfg_path.name)

    def test_matched_pairs_have_cnn_and_transformer(self) -> None:
        for pair_id, (cnn_name, vit_name) in MATCHED_PAIRS.items():
            self.assertEqual(MODEL_REGISTRY[cnn_name].family, "cnn", msg=pair_id)
            self.assertEqual(MODEL_REGISTRY[vit_name].family, "transformer", msg=pair_id)
            diff_m = abs(MODEL_REGISTRY[cnn_name].approx_params_m - MODEL_REGISTRY[vit_name].approx_params_m)
            self.assertLessEqual(diff_m, 1.0, msg=f"{pair_id} parameter mismatch too large")

    def test_optional_torch_timm_forward_smoke(self) -> None:
        try:
            import timm  # noqa: F401
            import torch
        except ImportError:
            self.skipTest("torch/timm not installed in current environment")

        from rice_perception.models.factory import count_parameters, create_model

        model = create_model("resnet34", num_classes=4, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        self.assertEqual(tuple(out.shape), (2, 4))
        self.assertGreater(count_parameters(model)["total"], 20_000_000)


if __name__ == "__main__":
    unittest.main()
