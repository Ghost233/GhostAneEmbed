import json
import tempfile
import unittest
from pathlib import Path

from wemm_reference.profile import ReferenceProfile

CONFIG = {
    "text_config": {
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "layer_types": ["linear_attention", "full_attention"],
    },
    "embedding_token_id": 248077,
    "embedding_dimension": 1024,
    "matryoshka_dimensions": [64, 128, 256, 512, 1024],
    "embedding_inference": {"pooling_normalization": "bf16_prefix"},
}


class ProfileTest(unittest.TestCase):
    def test_reads_declared_profile(self):
        profile = ReferenceProfile.from_config(CONFIG)
        self.assertEqual(profile.hidden_size, 1024)
        self.assertEqual(profile.output_dimension, 1024)
        self.assertEqual(profile.mrl_dimensions, (64, 128, 256, 512, 1024))
        self.assertEqual(profile.pooling_normalization, "bf16_prefix")
        self.assertEqual(profile.embedding_token_id, 248077)
        self.assertEqual(profile.num_layers, 24)
        self.assertEqual(profile.layer_types, ("linear_attention", "full_attention"))

    def test_defaults_to_full_then_fp32_mrl(self):
        config = json.loads(json.dumps(CONFIG))
        del config["embedding_inference"]["pooling_normalization"]
        self.assertEqual(ReferenceProfile.from_config(config).pooling_normalization,
                         "bf16_full_then_fp32_mrl")

    def test_rejects_unknown_normalization(self):
        config = json.loads(json.dumps(CONFIG))
        config["embedding_inference"]["pooling_normalization"] = "fp8"
        with self.assertRaises(ValueError):
            ReferenceProfile.from_config(config)

    def test_rejects_dimension_above_hidden(self):
        config = json.loads(json.dumps(CONFIG))
        config["embedding_dimension"] = 2048
        with self.assertRaises(ValueError):
            ReferenceProfile.from_config(config)

    def test_from_model_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(json.dumps(CONFIG))
            profile = ReferenceProfile.from_model_dir(tmp)
        self.assertEqual(profile.output_dimension, 1024)


if __name__ == "__main__":
    unittest.main()
