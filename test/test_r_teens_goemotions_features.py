import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import mock_open, patch

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from goemotions import GOEMOTIONS_LABELS, score_transformer_emotions
from r_teenagers.r_teens_goemotions_features import extract_features
from r_teenagers.r_teens_vader_features import extract_features as extract_baseline
from r_teenagers.classification_naive_bayes import visualize_classification as visualize_naive_bayes
from r_teenagers import r_teens_goemotions_features, r_teens_vader_features


class RedditGoEmotionsTests(unittest.TestCase):
    def test_naive_bayes_ranking_uses_holdout_permutation_importance(self):
        rows = []
        for index in range(60):
            adult = index < 40
            row = {"author_id": str(index), "flaired_18_or_older": adult, "num_posts": 2}
            row["signal_mean"] = float(adult) + (index % 5) / 10
            row.update({f"feature_{n}_mean": float((index * (n + 1)) % (n + 7)) for n in range(85)})
            rows.append(row)
        names = [name for name in rows[0] if name.endswith(("_mean", "_std"))]
        features = [[row[name] for name in names] for row in rows]
        labels = [not row["flaired_18_or_older"] for row in rows]
        x_train, x_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, random_state=42, stratify=labels
        )
        reference = make_pipeline(StandardScaler(), GaussianNB(priors=[0.5, 0.5]))
        reference.fit(x_train, y_train)
        importance = permutation_importance(
            reference, np.asarray(x_test), y_test, scoring="balanced_accuracy",
            n_repeats=5, random_state=42,
        )
        expected = sorted(zip(names, importance.importances_mean, importance.importances_std),
                          key=lambda item: item[1], reverse=True)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plot.png"
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                visualize_naive_bayes(rows, output)
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            with output.with_name("plot_feature_importance.csv").open(encoding="utf-8", newline="") as source:
                ranking = list(csv.DictReader(source))
        self.assertIn("using equal class priors", printed.getvalue())
        self.assertIn("Holdout: 12 authors", printed.getvalue())
        self.assertIn("Top 80", printed.getvalue())
        self.assertEqual(len(ranking), 86)
        for rank, (actual, (name, mean, std)) in enumerate(zip(ranking, expected), 1):
            self.assertEqual(int(actual["rank"]), rank)
            self.assertEqual(actual["feature"], name)
            self.assertAlmostEqual(float(actual["mean_balanced_accuracy_decrease"]), mean)
            self.assertAlmostEqual(float(actual["std_balanced_accuracy_decrease"]), std)

    def test_naive_bayes_cli_selection_for_all_feature_variants(self):
        variants = (
            (r_teens_vader_features, False),
            (r_teens_goemotions_features, False),
            (r_teens_goemotions_features, True),
        )
        for module, emotion_only in variants:
            with self.subTest(module=module.__name__, emotion_only=emotion_only), \
                 tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "input.jsonl"
                output = Path(directory) / "features.csv"
                ranking = output.with_name("features_naive_bayes_feature_importance.csv")
                plot = output.with_name("features_naive_bayes.png")
                linear_plot = output.with_suffix(".png")
                source.write_text("original", encoding="utf-8")
                linear_plot.write_bytes(b"existing linear plot")
                rows = [{"author_id": str(i), "flaired_18_or_older": i < 10,
                         "num_posts": 1, "goemo_joy_mean": float(i)} for i in range(20)]

                def run(arguments):
                    with patch("sys.argv", ["reddit", *arguments]), \
                         patch.object(module, "extract_features", return_value=rows), \
                         contextlib.redirect_stdout(io.StringIO()), \
                         contextlib.redirect_stderr(io.StringIO()):
                        if module is r_teens_goemotions_features:
                            return module.main(goemotions_only=emotion_only)
                        return module.main()

                args = [str(source), str(output), "--classifier", "naive-bayes"]
                self.assertEqual(run([*args, "--no-visualize"]), 0)
                self.assertFalse(plot.exists())
                self.assertFalse(ranking.exists())
                self.assertEqual(run(args), 0)
                self.assertEqual(plot.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                self.assertTrue(ranking.exists())
                self.assertEqual(linear_plot.read_bytes(), b"existing linear plot")
                old_ranking = ranking.read_bytes()
                self.assertEqual(run([*args, "--visualize", str(ranking)]), 1)
                self.assertEqual(ranking.read_bytes(), old_ranking)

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

    def test_emotion_only_entry_point_works_without_pythonpath(self):
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run(
            [sys.executable, "-m", "r_teenagers.r_teens_goemotions_only", "--help"],
            cwd=Path(__file__).resolve().parents[1],
            env=environment, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("only GoEmotions", result.stdout)

    def test_default_input_is_beside_script(self):
        with patch("sys.argv", ["reddit", "--no-visualize"]), \
             patch.object(r_teens_goemotions_features, "extract_features", side_effect=ValueError("stop")) as extract, \
             contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(r_teens_goemotions_features.main(), 1)
        self.assertEqual(
            extract.call_args.args[0],
            Path(r_teens_goemotions_features.__file__).with_name("r_teens_dump_cleaned_filtered.json"),
        )

    def test_emotion_only_uses_separate_default_output(self):
        rows = [{"author_id": "one", "flaired_18_or_older": False, "num_posts": 1, "goemo_admiration_mean": 0.5}]
        printed = io.StringIO()
        with patch("sys.argv", ["reddit", "--no-visualize"]), \
             patch.object(r_teens_goemotions_features, "extract_features", return_value=rows) as extract, \
             patch.object(Path, "open", mock_open()), \
             contextlib.redirect_stdout(printed):
            self.assertEqual(r_teens_goemotions_features.main(goemotions_only=True), 0)
        self.assertTrue(extract.call_args.kwargs["goemotions_only"])
        self.assertIn("r_teens_goemotions_only_features.csv", printed.getvalue())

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
            config = SimpleNamespace(id2label=dict(enumerate(GOEMOTIONS_LABELS)))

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

    def test_scoring_rejects_mismatched_model_labels(self):
        labels = dict(enumerate(GOEMOTIONS_LABELS))
        labels[0], labels[1] = labels[1], labels[0]
        model = SimpleNamespace(config=SimpleNamespace(id2label=labels))
        model.to = lambda device: model
        model.eval = lambda: model
        with patch.object(AutoTokenizer, "from_pretrained"), \
             patch.object(AutoModelForSequenceClassification, "from_pretrained", return_value=model), \
             self.assertRaisesRegex(ValueError, "label mapping"):
            score_transformer_emotions(["text"], device="cpu")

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
        self.assertAlmostEqual(rows[0]["goemo_admiration_mean"], 0.5)
        self.assertAlmostEqual(rows[0]["goemo_admiration_std"], 0.3)
        self.assertAlmostEqual(rows[1]["goemo_neutral_mean"], 0.4)
        self.assertEqual(rows[1]["goemo_neutral_std"], 0.0)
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

    def test_emotion_only_aggregates_scores_without_other_extraction(self):
        records = [
            {"author": "one", "content": "first", "flaired_18_or_older": False},
            {"author": "two", "content": "other", "flaired_18_or_older": True},
            {"author": "one", "content": "second", "flaired_18_or_older": False},
        ]
        scores = np.array([[0.2] * 28, [0.8] * 28, [0.4] * 28])
        scores[0, 17] = 0.9
        scores[1, 17] = 0.7
        scores[2, 27] = 0.6
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
            with patch.object(r_teens_goemotions_features, "score_transformer_emotions", return_value=scores), \
                 patch.dict(sys.modules, {"spacy": None, "vaderSentiment": None, "time_invariant_features": None}), \
                 contextlib.redirect_stdout(io.StringIO()):
                rows = extract_features(path, device="cpu", goemotions_only=True)
        expected = {"author_id", "flaired_18_or_older", "num_posts"} | {
            f"goemo_{label}_{suffix}" for label in GOEMOTIONS_LABELS for suffix in ("mean", "std")
        }
        self.assertEqual(set(rows[0]), expected)
        self.assertEqual(set(rows[1]), expected)
        self.assertEqual(rows[0]["num_posts"], 2)
        self.assertAlmostEqual(rows[0]["goemo_admiration_mean"], 0.5)
        self.assertAlmostEqual(rows[0]["goemo_admiration_std"], 0.3)
        self.assertAlmostEqual(rows[0]["goemo_joy_mean"], 0.8)
        self.assertAlmostEqual(rows[0]["goemo_joy_std"], 0.1)
        self.assertAlmostEqual(rows[1]["goemo_neutral_mean"], 0.6)
        self.assertEqual(rows[1]["goemo_neutral_std"], 0.0)

    def test_emotion_only_cli_writes_and_classifies_only_emotion_features(self):
        records = [
            {"author": str(index), "content": "post", "flaired_18_or_older": index < 10}
            for index in range(20)
        ]
        scores = np.array([[0.2 if index < 10 else 0.8] * 28 for index in range(20)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            output = Path(directory) / "features.csv"
            path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
            printed = io.StringIO()
            with patch("sys.argv", ["reddit", str(path), str(output), "--device", "cpu"]), \
                 patch.object(r_teens_goemotions_features, "score_transformer_emotions", return_value=scores), \
                 contextlib.redirect_stdout(printed):
                self.assertEqual(r_teens_goemotions_features.main(goemotions_only=True), 0)
            with output.open(encoding="utf-8", newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 20)
            self.assertEqual(len(rows[0]), 59)
            self.assertTrue(all(name.startswith("goemo_") for name in list(rows[0])[3:]))
            self.assertIn("goemo_admiration_mean", rows[0])
            self.assertIn("goemo_neutral_std", rows[0])
            self.assertEqual(output.with_suffix(".png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            with output.with_name("features_feature_importance.csv").open(encoding="utf-8", newline="") as source:
                ranking = list(csv.DictReader(source))
            self.assertEqual(len(ranking), 56)
            self.assertEqual({row["feature"] for row in ranking}, set(rows[0]) - {
                "author_id", "flaired_18_or_older", "num_posts"
            })
            self.assertIn("Top 56 GoEmotions features", printed.getvalue())
            self.assertIn("goemo_admiration_mean:", printed.getvalue())

    def test_cli_ranking_paths_and_collision_protection(self):
        variants = (
            (r_teens_vader_features, False),
            (r_teens_goemotions_features, False),
            (r_teens_goemotions_features, True),
        )
        for module, emotion_only in variants:
            with self.subTest(module=module.__name__, emotion_only=emotion_only), \
                 tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "input.jsonl"
                output = Path(directory) / "features.csv"
                ranking = output.with_name("features_feature_importance.csv")
                plot = Path(directory) / "custom.png"
                source.write_text("original", encoding="utf-8")
                rows = [{"author_id": str(i), "flaired_18_or_older": i < 10,
                         "num_posts": 1, "goemo_joy_mean": float(i)} for i in range(20)]

                def run(arguments):
                    with patch("sys.argv", ["reddit", *arguments]), \
                         patch.object(module, "extract_features", return_value=rows), \
                         contextlib.redirect_stdout(io.StringIO()), \
                         contextlib.redirect_stderr(io.StringIO()):
                        if module is r_teens_goemotions_features:
                            return module.main(goemotions_only=emotion_only)
                        return module.main()

                self.assertEqual(run([str(source), str(output), "--no-visualize"]), 0)
                self.assertFalse(ranking.exists())
                ranking.write_text("old ranking", encoding="utf-8")
                self.assertEqual(run([str(source), str(output), "--visualize", str(plot)]), 0)
                self.assertTrue(plot.exists())
                self.assertIn("coefficient", ranking.read_text(encoding="utf-8"))
                original_ranking = ranking.read_bytes()
                self.assertEqual(run([str(source), str(output), "--visualize", str(ranking)]), 1)
                self.assertEqual(ranking.read_bytes(), original_ranking)
                self.assertEqual(run([str(ranking), str(output)]), 1)
                self.assertEqual(ranking.read_bytes(), original_ranking)

    def test_reddit_classifiers_use_balanced_logistic_regression_and_same_author_holdout(self):
        for classifier, feature_name in (
            (r_teens_vader_features.visualize_classification, "word_count_mean"),
            (r_teens_goemotions_features.visualize_classification, "goemo_admiration_mean"),
        ):
            with self.subTest(feature=feature_name), tempfile.TemporaryDirectory() as directory:
                rows = [
                    {"author_id": str(index), "flaired_18_or_older": index % 2 == 0,
                     "num_posts": 99, feature_name: float(index)}
                    for index in range(60)
                ]
                labels = [not row["flaired_18_or_older"] for row in rows]
                expected_train, _, expected_labels, _ = train_test_split(
                    [[row[feature_name]] for row in rows], labels,
                    test_size=0.2, random_state=42, stratify=labels,
                )
                expected_scaled = StandardScaler().fit_transform(expected_train)
                fitted = []
                original_fit = LogisticRegression.fit

                def record_fit(model, features, training_labels):
                    result = original_fit(model, features, training_labels)
                    fitted.append((model, features, training_labels))
                    return result

                output = Path(directory) / "plot.png"
                printed = io.StringIO()
                with patch.object(LogisticRegression, "fit", new=record_fit), contextlib.redirect_stdout(printed):
                    classifier(rows, output)
                model, features, training_labels = fitted[0]
                self.assertEqual(model.class_weight, "balanced")
                self.assertEqual(model.max_iter, 1000)
                np.testing.assert_allclose(features, expected_scaled)
                self.assertEqual(training_labels, expected_labels)
                self.assertIn(f"{feature_name}: {model.coef_[0][0]:+.6f}", printed.getvalue())
                self.assertIn("standardized coefficients", printed.getvalue())
                self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
