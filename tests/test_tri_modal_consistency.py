import unittest

import torch

from multimodal_consistency import TriModalConsistencyEncoder, tri_modal_contrastive_loss


class TriModalConsistencyTests(unittest.TestCase):
    def test_shapes_ranges_and_projection_dim(self):
        encoder = TriModalConsistencyEncoder(audio_dim=768, clip_dim=16)
        wav = torch.randn(2, 3, 768)
        text = torch.randn(2, 3, 16)
        image = torch.randn(2, 16)
        out = encoder(wav, text, image, torch.tensor([True, False]))
        self.assertEqual(out["audio_semantic"].shape, (2, 3, 16))
        for key in ("s_image_text", "s_audio_text", "s_audio_image"):
            self.assertTrue(torch.all(out[key] <= 1.0))
            self.assertTrue(torch.all(out[key] >= -1.0))
        self.assertTrue(torch.all(out["tri_agreement"] >= 0.0))
        self.assertTrue(torch.all(out["tri_agreement"] <= 1.0))
        self.assertTrue(torch.all(out["s_image_text"][1] == 0.0))

    def test_tri_loss_masks_missing_visuals(self):
        audio = torch.randn(2, 2, 8)
        text = torch.randn(2, 2, 8)
        image = torch.randn(2, 8)
        loss = tri_modal_contrastive_loss(
            audio,
            text,
            image,
            torch.zeros((2, 2), dtype=torch.bool),
            image_ids=["a", "b"],
        )
        self.assertEqual(loss.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
