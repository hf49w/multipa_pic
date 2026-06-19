import tempfile
import unittest
from pathlib import Path

import torch

from model_assessment import PronunciationPredictor, load_assessment_checkpoint


class CheckpointCompatibilityTests(unittest.TestCase):
    def test_legacy_checkpoint_loads_without_losing_old_layer(self):
        model = PronunciationPredictor(None, 768, 768, clip_projection_dim=8)
        legacy_state = {
            "output_total.bias": torch.tensor([3.0]),
            "word_total.bias": torch.tensor([2.0]),
        }
        report = load_assessment_checkpoint(model, legacy_state)
        self.assertFalse(report["semantic_branch_trained"])
        self.assertFalse(model.v2_heads_trained)
        self.assertAlmostEqual(model.output_total.bias.item(), 3.0)
        self.assertAlmostEqual(model.word_total.bias.item(), 2.0)

    def test_v2_checkpoint_metadata_marks_v2_trained(self):
        model = PronunciationPredictor(None, 768, 768, clip_projection_dim=8)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "best"
            torch.save(model.state_dict(), path)
            Path(str(path) + ".meta.json").write_text(
                '{"architecture_version": 2, "task_name": "visual_semantic_open_pronunciation_diagnosis", "contrastive_scoring": "semantic_cosine"}',
                encoding="utf-8",
            )
            reloaded = PronunciationPredictor(None, 768, 768, clip_projection_dim=8)
            report = load_assessment_checkpoint(reloaded, str(path))
        self.assertTrue(report["semantic_branch_trained"])
        self.assertTrue(report["semantic_contrastive_trained"])
        self.assertTrue(reloaded.v2_heads_trained)


if __name__ == "__main__":
    unittest.main()
