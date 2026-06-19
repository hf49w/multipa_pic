import unittest

import torch

from multimodal_consistency import semantic_candidate_contrastive_loss, semantic_competitor_scores


class SemanticContrastiveTests(unittest.TestCase):
    def test_good_words_push_target_above_competitor(self):
        loss = semantic_candidate_contrastive_loss(
            target_match=torch.tensor([[0.2]]),
            competitor_match=torch.tensor([0.25]),
            word_accuracy=torch.tensor([[9.0]]),
            owners=torch.tensor([0]),
            target_indices=torch.tensor([0]),
            is_asr=torch.tensor([False]),
            margin=0.1,
        )
        self.assertAlmostEqual(loss.item(), 0.15, places=6)

    def test_bad_asr_words_push_competitor_above_target(self):
        loss = semantic_candidate_contrastive_loss(
            target_match=torch.tensor([[0.3]]),
            competitor_match=torch.tensor([0.25]),
            word_accuracy=torch.tensor([[5.5]]),
            owners=torch.tensor([0]),
            target_indices=torch.tensor([0]),
            is_asr=torch.tensor([True]),
            margin=0.1,
        )
        self.assertAlmostEqual(loss.item(), 0.15, places=6)

    def test_semantic_competitor_scores_use_audio_semantic_only(self):
        audio = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        competitors = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        scores = semantic_competitor_scores(
            audio,
            owners=torch.tensor([0, 0]),
            target_indices=torch.tensor([0, 1]),
            competitor_clip_text_embeddings=competitors,
        )
        self.assertGreater(scores[0].item(), scores[1].item())


if __name__ == "__main__":
    unittest.main()
