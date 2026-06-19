import unittest

import torch

from evidence_confidence import (
    EvidenceConfidenceEstimator,
    alignment_confidence_loss,
    asr_confidence_loss,
    heteroscedastic_acoustic_loss,
    visual_confidence_loss,
)


class ConfidenceMaskTests(unittest.TestCase):
    def test_confidences_are_bounded(self):
        estimator = EvidenceConfidenceEstimator(evidence_dim=5)
        out = estimator(torch.randn(2, 4, 4, 5))
        for key in ("acoustic_confidence", "visual_confidence", "asr_confidence", "alignment_confidence"):
            self.assertTrue(torch.all(out[key] >= 0.0))
            self.assertTrue(torch.all(out[key] <= 1.0))

    def test_losses_ignore_all_false_masks(self):
        pred = torch.ones(1, 2)
        mask = torch.zeros(1, 2, dtype=torch.bool)
        self.assertEqual(heteroscedastic_acoustic_loss(pred, pred, pred, mask).item(), 0.0)
        self.assertEqual(visual_confidence_loss(pred, pred, mask).item(), 0.0)
        self.assertEqual(asr_confidence_loss(pred, pred, mask).item(), 0.0)
        self.assertEqual(alignment_confidence_loss(pred, pred, mask).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
