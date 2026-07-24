import json
import tempfile
import unittest
from pathlib import Path

from manifest_scores import attach_manifest_path, speechocean_like_from_manifest_row


class ManifestScoreTests(unittest.TestCase):
    def test_xfyun_ise_manifest_resolves_external_scores(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            scores_dir = root / "prepared" / "xfyun_ise"
            scores_dir.mkdir(parents=True)
            scores_path = scores_dir / "scores_speechocean_like.json"
            scores_path.write_text(
                json.dumps(
                    {
                        "sample_0": {
                            "accuracy": 9,
                            "completeness": 8,
                            "fluency": 7,
                            "prosodic": 6,
                            "total": 5,
                            "text": "A CAT",
                            "words": [
                                {
                                    "text": "A",
                                    "accuracy": 10,
                                    "stress": 10,
                                    "total": 9,
                                    "phones": ["EY"],
                                    "phones-accuracy": [2.0],
                                }
                            ],
                        }
                    }
                ),
                encoding="utf-8",
            )
            manifest = root / "prepared" / "with_xfyun_ise" / "train_manifest.jsonl"
            manifest.parent.mkdir(parents=True)
            row = {
                "key": "sample_0",
                "wav_path": str(root / "audio" / "sample_0.wav"),
                "xfyun_ise": {
                    "available": True,
                    "scores_path": "prepared/xfyun_ise/scores_speechocean_like.json",
                    "summary_0_10": {
                        "accuracy": 0,
                        "completeness": 0,
                        "fluency": 0,
                        "prosodic": 0,
                        "total": 0,
                    },
                },
            }
            parsed = speechocean_like_from_manifest_row(attach_manifest_path(row, manifest))
        self.assertEqual(parsed["utterance"]["accuracy"], 9.0)
        self.assertEqual(parsed["words"][0]["accuracy_internal"], 10.0)
        self.assertEqual(parsed["words"][0]["phones"][0]["accuracy"], 2.0)


if __name__ == "__main__":
    unittest.main()
