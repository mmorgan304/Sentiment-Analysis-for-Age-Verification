import json
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.linear_model import LogisticRegression

from pan13_feature_extraction import CONFIG, extract_author_features
from r_teenagers.r_teens_vader_features import extract_features, main, visualize_classification


class RedditVaderTests(unittest.TestCase):
    def test_author_aggregation_and_sample(self):
        records = [
            {"author": "one", "content": "I love this!", "flaired_18_or_older": False},
            {"author": "one", "content": "I hate this so much.", "flaired_18_or_older": False},
            {"author": "two", "content": "Okay", "flaired_18_or_older": True},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
            rows = extract_features(path)
            sample = extract_features(path, limit=1)

        self.assertEqual([row["author_id"] for row in rows], ["one", "two"])
        self.assertIs(rows[0]["flaired_18_or_older"], False)
        self.assertEqual(rows[0]["num_posts"], 2)
        self.assertEqual(rows[0]["word_count_mean"], 4)
        self.assertEqual(rows[0]["word_count_std"], 1)
        self.assertEqual(rows[1]["word_count_std"], 0)
        self.assertFalse(any(key.startswith("vader_") for key in rows[0]))
        self.assertEqual(sample[0]["num_posts"], 1)
        self.assertEqual(len(sample), 1)

    def test_conflicting_flairs_are_rejected(self):
        records = [
            {"author": "same", "content": "Good", "flaired_18_or_older": True},
            {"author": "same", "content": "Bad", "flaired_18_or_older": False},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Conflicting flair labels"):
                extract_features(path)

    def test_invalid_and_empty_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            path.write_text('{"author": "a", "content": "x", "flaired_18_or_older": 1}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Line 1"):
                extract_features(path)
            path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no comments"):
                extract_features(path)
            with self.assertRaisesRegex(ValueError, "positive"):
                extract_features(path, limit=0)

    def test_features_match_pan13_on_same_posts(self):
        posts = ["Ours are REALLY great, wtf?!", "Maybe this is kinda constantly good tbh."]
        records = [
            {"author": "one", "content": post, "flaired_18_or_older": False}
            for post in posts
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
            rows = extract_features(path)
        authors = [{"author_id": "one", "age_group": "10s", "under_18": 1, "posts": posts}]
        with patch.dict(CONFIG, {"spacy_n_process": 1, "use_transformer": False}), \
             patch("pan13_feature_extraction.spacy.prefer_gpu", return_value=False):
            pan = extract_author_features(authors).iloc[0]
        self.assertEqual(
            {key for key in rows[0] if key.endswith(("_mean", "_std"))},
            {key for key in pan.index if key.endswith(("_mean", "_std"))},
        )
        for key, value in rows[0].items():
            if key.endswith(("_mean", "_std")):
                with self.subTest(feature=key):
                    self.assertAlmostEqual(value, pan[key])

    def test_classifier_visualization_and_insufficient_classes(self):
        rows = []
        for index in range(20):
            adult = index < 15
            row = {
                "author_id": f"author{index}",
                "flaired_18_or_older": adult,
                "num_posts": 1,
            }
            row["word_count_mean"] = 10.0 if adult else 1.0
            row["word_count_std"] = 0.0
            rows.append(row)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "plot.png"
            with self.assertRaisesRegex(ValueError, "at least 5 authors"):
                visualize_classification(rows[:15], output)
            self.assertFalse(output.exists())
            printed = io.StringIO()
            fits = []
            original_fit = LogisticRegression.fit

            def record_fit(model, features, labels):
                fits.append((model.class_weight, list(labels)))
                return original_fit(model, features, labels)

            with contextlib.redirect_stdout(printed), patch.object(LogisticRegression, "fit", new=record_fit):
                visualize_classification(rows, output)
            self.assertIn("Balanced accuracy: 1.000", printed.getvalue())
            self.assertIn("Top 15 time-invariant features (standardized coefficients", printed.getvalue())
            self.assertIn("word_count_mean:", printed.getvalue())
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(fits[0][0], "balanced")
            self.assertEqual(fits[0][1].count(False), 12)
            self.assertEqual(fits[0][1].count(True), 4)
            output.write_bytes(b"old output")
            with contextlib.redirect_stdout(io.StringIO()):
                visualize_classification(rows, output)
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_default_plot_path_and_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.jsonl"
            output = Path(directory) / "features.csv"
            source.write_text("original input", encoding="utf-8")
            output.write_text("old output", encoding="utf-8")
            rows = [{"author_id": "one", "flaired_18_or_older": False, "num_posts": 1}]
            with patch("sys.argv", ["reddit", str(source), str(output)]), \
                 patch("r_teens_vader_features.extract_features", return_value=rows), \
                 patch("r_teens_vader_features.visualize_classification") as plot, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(), 0)
            plot.assert_called_once_with(rows, output.with_suffix(".png"))
            self.assertIn("author_id", output.read_text(encoding="utf-8"))
            self.assertEqual(source.read_text(encoding="utf-8"), "original input")

            with patch("sys.argv", ["reddit", str(source), str(source)]), \
                 contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(), 1)
            self.assertEqual(source.read_text(encoding="utf-8"), "original input")

    def test_feature_ranking_uses_fifteen_largest_absolute_coefficients(self):
        rows = []
        for index in range(30):
            row = {
                "author_id": f"author{index}",
                "flaired_18_or_older": index < 15,
                "num_posts": 2,
            }
            row.update({f"feature_{n}_mean": (index * (n + 1)) % (n + 3) for n in range(20)})
            rows.append(row)
        fitted = []
        original_fit = LogisticRegression.fit

        def record_fit(model, features, labels):
            result = original_fit(model, features, labels)
            fitted.append(model)
            return result

        with tempfile.TemporaryDirectory() as directory:
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed), patch.object(LogisticRegression, "fit", new=record_fit):
                visualize_classification(rows, Path(directory) / "plot.png")
        feature_names = [name for name in rows[0] if name.endswith(("_mean", "_std"))]
        expected = sorted(
            zip(feature_names, fitted[0].coef_[0]), key=lambda item: abs(item[1]), reverse=True
        )[:15]
        lines = printed.getvalue().split("Top 15 time-invariant features", 1)[1].splitlines()[1:16]
        self.assertEqual(lines, [f"{name}: {coefficient:+.6f}" for name, coefficient in expected])

if __name__ == "__main__":
    unittest.main()
