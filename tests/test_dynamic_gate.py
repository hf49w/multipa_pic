import unittest

import torch

from dynamic_evidence_gate import UncertaintyAwareEvidenceGate


class DynamicGateTests(unittest.TestCase):
    def test_weights_sum_to_one_and_visual_mask_zero(self):
        gate = UncertaintyAwareEvidenceGate(evidence_dim=4, modality_dropout=0.0)
        evidence = torch.randn(2, 3, 4, 4)
        confidence = torch.ones(2, 3, 4)
        zeros = torch.zeros(2, 3)
        modality_mask = torch.ones(2, 3, 4, dtype=torch.bool)
        modality_mask[:, :, 1] = False
        weights = gate(evidence, confidence, zeros, zeros, zeros, zeros, zeros, zeros, modality_mask)
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones(2, 3)))
        self.assertTrue(torch.all(weights[:, :, 1] == 0.0))

    def test_confidence_prior_reduces_low_confidence_visual_weight(self):
        gate = UncertaintyAwareEvidenceGate(evidence_dim=4, modality_dropout=0.0)
        evidence = torch.zeros(1, 1, 4, 4)
        context = torch.zeros(1, 1)
        high = torch.tensor([[[1.0, 1.0, 1.0, 1.0]]])
        low = torch.tensor([[[1.0, 0.01, 1.0, 1.0]]])
        mask = torch.ones(1, 1, 4, dtype=torch.bool)
        high_weights = gate(evidence, high, context, context, context, context, context, context, mask)
        low_weights = gate(evidence, low, context, context, context, context, context, context, mask)
        self.assertLess(low_weights[0, 0, 1].item(), high_weights[0, 0, 1].item())


if __name__ == "__main__":
    unittest.main()
