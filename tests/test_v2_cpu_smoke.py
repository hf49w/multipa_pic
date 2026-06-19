import tempfile
import unittest
from pathlib import Path

import torch

from model_assessment import PronunciationPredictor, load_assessment_checkpoint


def make_inputs(clip_dim=8):
    batch = 1
    words = 2
    phones = 4
    return {
        "wav_embedding_raw": torch.randn(batch, 6, 768),
        "asr_word_embed": torch.randn(batch, words, 768),
        "gt_word_embed": torch.randn(batch, words, 768),
        "features_p": torch.randn(batch, phones, 93),
        "features_w": torch.randn(batch, words, 10),
        "phonevector": torch.randn(batch, words, 142),
        "word_phone_map": [[[0, 1], [2, 3]]],
        "timesplit": [[(0, 640), (640, 1280)]],
        "semantic_features": {
            "feature_version": torch.tensor([2]),
            "visual_available": torch.tensor([True]),
            "has_clip_embeddings": torch.tensor([True]),
            "clip_image_embedding": torch.randn(batch, clip_dim),
            "clip_text_embedding": torch.randn(batch, words, clip_dim),
            "asr_word_probabilities": torch.tensor([[0.8, 0.4]]),
            "asr_confidence_mask": torch.tensor([[True, True]]),
            "alignment_confidence_targets": torch.tensor([[0.7, 0.6]]),
            "alignment_confidence_mask": torch.tensor([[True, True]]),
            "image_id": ["img"],
        },
    }


class V2CpuSmokeTests(unittest.TestCase):
    def test_forward_backward_and_masks(self):
        torch.manual_seed(7)
        model = PronunciationPredictor(None, 768, 768, clip_projection_dim=8)
        data = make_inputs()
        out = model.forward_from_audio(**data)
        loss = (
            out.utterance_total.mean()
            + out.word_total.mean()
            + out.phone_accuracy.mean()
            + out.target_acoustic_match.mean()
        )
        loss.backward()
        self.assertEqual(out.word_total.shape, (1, 2))
        self.assertTrue(torch.all(out.gate_weights["visual"] >= 0.0))
        for values in out.modality_confidences.values():
            self.assertTrue(torch.all(values >= 0.0))
            self.assertTrue(torch.all(values <= 1.0))
        for values in out.tri_consistency_scores.values():
            self.assertTrue(torch.all(torch.isfinite(values)))

    def test_no_image_visual_weight_is_zero(self):
        model = PronunciationPredictor(None, 768, 768, clip_projection_dim=8)
        data = make_inputs()
        data["semantic_features"]["visual_available"] = torch.tensor([False])
        out = model.forward_from_audio(**data)
        self.assertTrue(torch.all(out.gate_weights["visual"] == 0.0))
        weights = torch.stack(list(out.gate_weights.values()), dim=-1)
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones(1, 2)))

    def test_save_reload_outputs_match(self):
        torch.manual_seed(9)
        model = PronunciationPredictor(None, 768, 768, clip_projection_dim=8)
        model.eval()
        data = make_inputs()
        with torch.no_grad():
            before = model.forward_from_audio(**data).word_total
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "best"
            torch.save(model.state_dict(), path)
            Path(str(path) + ".meta.json").write_text(
                '{"architecture_version": 2, "task_name": "visual_semantic_open_pronunciation_diagnosis"}',
                encoding="utf-8",
            )
            reloaded = PronunciationPredictor(None, 768, 768, clip_projection_dim=8)
            load_assessment_checkpoint(reloaded, str(path))
            reloaded.eval()
            with torch.no_grad():
                after = reloaded.forward_from_audio(**data).word_total
        self.assertTrue(torch.allclose(before, after, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
