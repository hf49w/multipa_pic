import sys
import tempfile
import unittest
from pathlib import Path

from target_provider import A1Beam20PostRescoreTargetProvider


DUMP_SCRIPT = r"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--manifest-path")
parser.add_argument("--output-jsonl")
args, _ = parser.parse_known_args()
row = json.loads(Path(args.manifest_path).read_text(encoding="utf-8").splitlines()[0])
assert row["wav_path"] == row["audio_path"]
assert row["key"] == row["sample_id"]
Path(args.output_jsonl).write_text(
    json.dumps({"sample_id": row["sample_id"], "candidates": ["a child runs"]}) + "\n",
    encoding="utf-8",
)
"""


RESCORE_SCRIPT = r"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--input-jsonl")
parser.add_argument("--output-jsonl")
args, _ = parser.parse_known_args()
row = json.loads(Path(args.input_jsonl).read_text(encoding="utf-8").splitlines()[0])
row["A1_logprob"] = -0.1
row["A5_logprob"] = -0.2
Path(args.output_jsonl).write_text(json.dumps(row) + "\n", encoding="utf-8")
"""


RERANK_SCRIPT = r"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--input-jsonl")
parser.add_argument("--output-dir")
args, _ = parser.parse_known_args()
row = json.loads(Path(args.input_jsonl).read_text(encoding="utf-8").splitlines()[0])
out_dir = Path(args.output_dir)
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "predictions_best.jsonl").write_text(
    json.dumps({"sample_id": row["sample_id"], "prediction": "a child runs"}) + "\n",
    encoding="utf-8",
)
"""


class A1PipelineProviderTests(unittest.TestCase):
    def test_runs_three_stage_pipeline_and_reads_prediction(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            repo = root / "custom-whisper-dev"
            scripts = repo / "scripts"
            scripts.mkdir(parents=True)
            (scripts / "dump_nbest_candidates.py").write_text(DUMP_SCRIPT, encoding="utf-8")
            (scripts / "rescore_nbest_with_models.py").write_text(RESCORE_SCRIPT, encoding="utf-8")
            (scripts / "rerank_nbest_candidates.py").write_text(RERANK_SCRIPT, encoding="utf-8")
            a1_ckpt = repo / "a1.pt"
            a5_ckpt = repo / "a5.pt"
            a1_ckpt.write_text("a1", encoding="utf-8")
            a5_ckpt.write_text("a5", encoding="utf-8")
            clip_dir = root / "clip"
            clip_dir.mkdir()
            base_whisper = root / "large-v3.pt"
            base_whisper.write_text("whisper", encoding="utf-8")
            blip2_dir = root / "blip2"
            blip2_dir.mkdir()
            audio_path = root / "sample.wav"
            image_path = root / "sample.jpg"
            audio_path.write_bytes(b"")
            image_path.write_bytes(b"")

            provider = A1Beam20PostRescoreTargetProvider(
                pipeline_repo=str(repo),
                python_executable=sys.executable,
                a1_checkpoint="a1.pt",
                a5_checkpoint="a5.pt",
                clip_model_name=str(clip_dir),
                base_whisper_model=str(base_whisper),
                blip2_model_name=str(blip2_dir),
                output_dir=str(root / "out"),
                device="cpu",
            )

            result = provider.generate(str(audio_path), str(image_path))

        self.assertEqual(result["text"], "a child runs")
        metadata = result["metadata"]
        self.assertEqual(metadata["provider"], "a1_beam20_post_rescore")
        self.assertEqual([item["stage"] for item in metadata["commands"]], ["dump_nbest", "rescore", "rerank"])
        commands = "\n".join(" ".join(item["command"]) for item in metadata["commands"])
        self.assertIn("--beam-size 20", commands)
        self.assertIn("--n-best 20", commands)
        self.assertIn("--base-whisper-model", commands)
        self.assertIn("--blip2-model-name", commands)
        self.assertIn("A1=", commands)
        self.assertIn("A5=", commands)
        self.assertIn("A1_logprob=0.5,A5_logprob=0.05", commands)
        self.assertNotIn("A0=", commands)
        self.assertNotIn("A2=", commands)
        self.assertEqual(metadata["score_weights"]["length_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
