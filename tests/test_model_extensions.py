import unittest
import json
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from dataloader import MyDataset
from model_assessment import (
    build_mdd_targets,
    contrastive_margin_loss,
    load_assessment_checkpoint,
    masked_mdd_loss,
    masked_regression_loss,
    split_train_valid,
)
from contrastive_utils import (
    PhoneticNeighborIndex,
    aggregate_competitor_diagnostics,
    build_competitor_specs,
)
from visual_word_score import CLIPVisualWordScorer
from xfyun_scores import (
    align_phone_scores_by_time,
    completeness_from_alignment,
    gwpp_to_phone_accuracy,
    scale_0_5_to_0_10,
)


class ToyAssessment(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(2, 2)
        self.visual_word_projection = nn.Linear(1, 2, bias=False)
        self.word_mdd = nn.Linear(2, 1)
        self.phone_accuracy = nn.Linear(2, 1)


class ModelExtensionTests(unittest.TestCase):
    def test_build_mdd_targets(self):
        scores = torch.tensor([[10.0, 7.9, 8.0]])
        targets = build_mdd_targets(scores, threshold=8.0)
        self.assertEqual(targets.tolist(), [[0.0, 1.0, 0.0]])

    def test_masked_mdd_loss_ignores_padding(self):
        logits = torch.zeros((2, 3))
        scores = torch.tensor([[10.0, 7.0, 0.0], [6.0, 0.0, 0.0]])
        loss = masked_mdd_loss(
            logits,
            scores,
            word_counts=(2, 1),
            threshold=8.0,
        )
        self.assertAlmostEqual(loss.item(), torch.log(torch.tensor(2.0)).item(), places=6)

    def test_masked_regression_loss_ignores_unlabeled_phones(self):
        loss = masked_regression_loss(
            torch.tensor([[1.0, 100.0]]),
            torch.tensor([[2.0, 0.0]]),
            torch.tensor([[True, False]]),
        )
        self.assertEqual(loss.item(), 1.0)

    def test_xfyun_score_conversions(self):
        self.assertEqual(scale_0_5_to_0_10("4.5"), 9.0)
        self.assertEqual(gwpp_to_phone_accuracy("-5"), 1.0)
        self.assertEqual(gwpp_to_phone_accuracy("-20"), 0.0)

    def test_phone_scores_align_by_time_not_symbol(self):
        target = [(0.0, 0.1, "D"), (0.1, 0.2, "R")]
        reference = [
            {
                "text": "DR",
                "accuracy": 1.5,
                "start_sec": 0.0,
                "end_sec": 0.2,
            }
        ]
        scores, mask = align_phone_scores_by_time(target, reference)
        self.assertAlmostEqual(scores[0], 1.5)
        self.assertAlmostEqual(scores[1], 1.5)
        self.assertEqual(mask, [True, True])

    def test_completeness_uses_original_duration_rule_on_0_10_scale(self):
        aligned_words = [(0.0, 0.08, "one"), (0.1, 0.16, "two")]
        self.assertEqual(completeness_from_alignment(aligned_words), 5.0)

    def test_legacy_checkpoint_report(self):
        model = ToyAssessment()
        legacy_state = {
            key: value.clone()
            for key, value in model.state_dict().items()
            if key.startswith("base.")
        }
        report = load_assessment_checkpoint(model, legacy_state)
        self.assertFalse(report["visual_branch_trained"])
        self.assertFalse(report["mdd_head_trained"])
        self.assertFalse(report["phone_head_trained"])
        self.assertEqual(report["unexpected_keys"], [])

    def test_flickr_split_keeps_images_disjoint(self):
        rows = [
            {"key": "a_0", "image_id": "a"},
            {"key": "a_1", "image_id": "a"},
            {"key": "b_0", "image_id": "b"},
            {"key": "c_0", "image_id": "c"},
        ]
        train, valid = split_train_valid(rows, valid_ratio=0.25)
        self.assertTrue(train)
        self.assertTrue(valid)
        self.assertTrue(
            {row["image_id"] for row in train}.isdisjoint(
                {row["image_id"] for row in valid}
            )
        )

    def test_checkpoint_sidecar_reports_contrastive_training(self):
        model = ToyAssessment()
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "best"
            torch.save(model.state_dict(), checkpoint_path)
            Path(str(checkpoint_path) + ".meta.json").write_text(
                json.dumps(
                    {
                        "use_contrastive": True,
                        "transformer_batch_first": True,
                    }
                ),
                encoding="utf-8",
            )
            report = load_assessment_checkpoint(model, str(checkpoint_path))
        self.assertTrue(report["contrastive_trained"])
        self.assertTrue(report["transformer_batch_first_trained"])

    def test_clip_prompt_template(self):
        scorer = CLIPVisualWordScorer.__new__(CLIPVisualWordScorer)
        scorer.prompt_template = "a photo of {word}"
        self.assertEqual(
            scorer.build_prompts(["bear", "beer"]),
            ["a photo of bear", "a photo of beer"],
        )

    def test_contrastive_loss_applies_v1_rules(self):
        target_scores = torch.tensor([[9.0, 5.0, 5.0]])
        competitor_scores = torch.tensor([9.0, 5.0, 10.0])
        word_accuracy = torch.tensor([[9.0, 5.0, 5.0]])
        loss = contrastive_margin_loss(
            target_scores,
            competitor_scores,
            word_accuracy,
            owners=torch.tensor([0, 0, 0]),
            target_indices=torch.tensor([0, 1, 2]),
            is_asr=torch.tensor([False, True, False]),
            margin=1.0,
            t_good=8.0,
            t_bad=6.0,
        )
        self.assertAlmostEqual(loss.item(), 1.0, places=6)

    def test_competitor_priority_and_limit(self):
        index = PhoneticNeighborIndex(
            {
                "bear": ["B", "EH", "R"],
                "bare": ["B", "EH", "R"],
                "beer": ["B", "IH", "R"],
                "pear": ["P", "EH", "R"],
            }
        )
        specs = build_competitor_specs(
            ["bear"],
            [["beer"]],
            index,
            max_competitors_per_word=3,
            num_dictionary_neighbors=2,
            max_phoneme_distance=1,
        )
        self.assertEqual(len(specs), 3)
        self.assertEqual(specs[0]["competitor_word"], "beer")
        self.assertEqual(specs[0]["source"], "asr")
        self.assertTrue(specs[0]["is_asr"])
        self.assertEqual(
            {item["competitor_word"] for item in specs[1:]},
            {"bare", "pear"},
        )

    def test_diagnostics_keep_target(self):
        competitor_features = {
            "target_indices": torch.tensor([0]),
            "is_asr": torch.tensor([True]),
            "words": ["beer"],
            "sources": ["asr"],
        }
        diagnostics = aggregate_competitor_diagnostics(
            ["bear"],
            [5.2],
            competitor_features,
            [8.1],
            t_good=8.0,
            margin=1.0,
        )
        item = diagnostics["word_diagnostics"][0]
        self.assertEqual(item["target_word"], "bear")
        self.assertEqual(item["best_competitor"]["word"], "beer")
        self.assertEqual(item["diagnosis"], "bear may be pronounced like beer")

    def test_competitor_collation_tracks_owner(self):
        sample = {
            "target_indices": torch.tensor([1]),
            "word_embed": torch.zeros((1, 768)),
            "features_w": torch.zeros((1, 10)),
            "phonevector": torch.zeros((1, 142)),
            "is_asr": torch.tensor([True]),
            "visual_word_score": torch.zeros(1),
            "words": ["beer"],
            "sources": ["asr"],
        }
        batch = MyDataset._collate_competitors([None, sample])
        self.assertEqual(batch["owners"].tolist(), [1])
        self.assertEqual(batch["target_indices"].tolist(), [1])
        self.assertEqual(batch["words"], ["beer"])


if __name__ == "__main__":
    unittest.main()
