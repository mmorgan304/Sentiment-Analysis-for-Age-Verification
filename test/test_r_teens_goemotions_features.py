import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from goemotions import score_transformer_emotions
from r_teenagers.r_teens_goemotions_features import extract_features
from r_teenagers.r_teens_vader_features import extract_features as extract_baseline
from r_teenagers import r_teens_goemotions_features


class RedditGoEmotionsTests(unittest.TestCase):
    def test_module_entry_point_works_without_pythonpath(self):
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run(
            [sys.executable, "-m", "r_teenagers.r_teens_goemotions_features", "--help"],
            cwd=Path(__file__).resolve().parents[1],
            env=environment, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--device", result.stdout)

    def test_default_input_is_beside_script(self):
        with patch("sys.argv", ["reddit", "--no-visualize"]), \
             patch.object(r_teens_goemotions_features, "extract_features", side_effect=ValueError("stop")) as extract, \
             contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(r_teens_goemotions_features.main(), 1)
        self.assertEqual(
            extract.call_args.args[0],
            Path(r_teens_goemotions_features.__file__).with_name("r_teens_dump_cleaned_filtered.json"),
        )

    def test_scoring_batches_and_uses_sigmoid_on_selected_device(self):
        batches = []
        devices = []

        class Encoded(dict):
            def to(self, device):
                devices.append(device)
                return self

        class Tokenizer:
            def __call__(self, batch, **kwargs):
                batches.append((batch, kwargs))
                return Encoded(input_ids=torch.zeros((len(batch), 1)))

        class Model:
            def to(self, device):
                devices.append(device)
                return self

            def eval(self):
                return self

            def __call__(self, input_ids):
                return SimpleNamespace(logits=torch.zeros((len(input_ids), 28)))

        with patch.object(AutoTokenizer, "from_pretrained", return_value=Tokenizer()), \
             patch.object(AutoModelForSequenceClassification, "from_pretrained", return_value=Model()):
            result = score_transformer_emotions(["a", "b", "c"], batch_size=2, device="cpu")
        self.assertEqual(result.shape, (3, 28))
        np.testing.assert_array_equal(result, np.full((3, 28), 0.5))
        self.assertEqual([len(batch) for batch, _ in batches], [2, 1])
        self.assertTrue(all(kwargs["max_length"] == 256 and kwargs["truncation"] for _, kwargs in batches))
        self.assertEqual(devices, ["cpu", "cpu", "cpu"])

    def test_goemotions_aggregate_by_author_and_preserve_baseline(self):
        records = [
            {"author": "one", "content": "First post.", "flaired_18_or_older": False},
            {"author": "two", "content": "Another post.", "flaired_18_or_older": True},
            {"author": "one", "content": "Second post.", "flaired_18_or_older": False},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
            baseline = extract_baseline(path)
            scores = np.array([[0.2] * 28, [0.8] * 28, [0.4] * 28])
            with patch("r_teenagers.r_teens_goemotions_features.score_transformer_emotions", return_value=scores) as scorer, \
                 patch("torch.cuda.is_available", return_value=False), \
                 contextlib.redirect_stdout(io.StringIO()):
                rows = extract_features(path, batch_size=2)
            scorer.assert_called_once_with(
                ["First post.", "Second post.", "Another post."], batch_size=2, device="cpu"
            )
        for expected, actual in zip(baseline, rows):
            for key, value in expected.items():
                self.assertEqual(actual[key], value)
        self.assertAlmostEqual(rows[0]["goemo_0_mean"], 0.5)
        self.assertAlmostEqual(rows[0]["goemo_0_std"], 0.3)
        self.assertAlmostEqual(rows[1]["goemo_27_mean"], 0.4)
        self.assertEqual(rows[1]["goemo_27_std"], 0.0)
        self.assertEqual(len([key for key in rows[0] if key.startswith("goemo_")]), 56)

    def test_invalid_batch_device_and_score_shape_are_rejected(self):
        record = {"author": "one", "content": "text", "flaired_18_or_older": True}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "batch size"):
                extract_features(path, batch_size=0)
            with patch("torch.cuda.is_available", return_value=False), \
                 self.assertRaisesRegex(ValueError, "CUDA was requested"):
                extract_features(path, device="cuda")
            with patch("r_teenagers.r_teens_goemotions_features.score_transformer_emotions", return_value=np.zeros((1, 27))), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaisesRegex(ValueError, "expected \\(1, 28\\)"):
                extract_features(path, device="cpu")


if __name__ == "__main__":
    unittest.main()
