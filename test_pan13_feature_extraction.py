import contextlib
import io
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from pan13_feature_extraction import CONFIG, clean_era_noise, extract_author_features, load_authors, train_and_evaluate


class FeatureExtractionTests(unittest.TestCase):
    def test_cleaning_preserves_punctuation_while_removing_noise(self):
        text = "<b>Hello!!!</b> Why?????? :) https://example.com/end. Next sentence."
        self.assertEqual(clean_era_noise(text), "Hello!!! Why?????? Next sentence.")

    def test_punctuation_and_new_lexicon_rates(self):
        text = clean_era_noise(
            "Maybe all is not absolutely certain!!! "
            "However, I doubt this because nobody knows incredibly well??????"
        )
        authors = [{"author_id": "a", "age_group": "10s", "under_18": 1, "posts": [text]}]
        with patch.dict(CONFIG, {"spacy_n_process": 1, "use_gpu": False, "use_transformer": False}):
            row = extract_author_features(authors).iloc[0]

        words = row["word_count_mean"]
        self.assertEqual(words, 15)
        for feature, count in {
            "excl_rate_mean": 3,
            "quest_rate_mean": 6,
            "multi_punct_mean": 2,
            "absolutist_rate_mean": 3,
            "hedge_rate_mean": 1,
            "intensifier_rate_mean": 1,
            "negation_rate_mean": 1,
            "uncertainty_rate_mean": 1,
            "causal_rate_mean": 1,
            "contrast_rate_mean": 1,
        }.items():
            with self.subTest(feature=feature):
                self.assertAlmostEqual(row[feature], count * 100.0 / words)
        self.assertLess(row["avg_sent_len_mean"], words)


class AuthorLoadingTests(unittest.TestCase):
    def test_class_cap_is_shared_across_corpora(self):
        with tempfile.TemporaryDirectory() as folder:
            train = Path(folder, "train")
            test = Path(folder, "test")
            train.mkdir()
            test.mkdir()
            for i in range(2):
                for age in ("10s", "20s"):
                    Path(train, f"train{i}{age}_en_{age}_female.xml").write_text(
                        "<author><conversation>Enough words</conversation></author>", encoding="utf-8"
                    )
            lines = []
            for i in range(3):
                author = f"test{i}"
                Path(test, f"{author}_en_XXX_XXX.xml").write_text(
                    "<author><conversation>Enough words</conversation></author>", encoding="utf-8"
                )
                lines.append(f"{author}:::male:::30s")
            truth = Path(folder, "truth-en.txt")
            truth.write_text("\n".join(lines), encoding="utf-8")
            authors = load_authors(
                str(train), max_per_class=3, min_posts=1,
                additional_corpora=((str(test), str(truth)),),
            )
        self.assertEqual(sum(a["under_18"] == 1 for a in authors), 2)
        self.assertEqual(sum(a["under_18"] == 0 for a in authors), 3)

    def test_rejects_duplicate_author_across_corpora(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder, "first")
            second = Path(folder, "second")
            first.mkdir()
            second.mkdir()
            Path(first, "author_en_10s_female.xml").write_text("<author/>", encoding="utf-8")
            Path(second, "author_en_20s_female.xml").write_text("<author/>", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate author ID"):
                load_authors(str(first), additional_corpora=((str(second), None),))

    def test_test_corpus_uses_truth_labels_including_extra_field(self):
        with tempfile.TemporaryDirectory() as folder:
            for author in ("minor", "adult"):
                Path(folder, f"{author}_en_XXX_XXX.xml").write_text(
                    "<author><conversation>Here are several example words</conversation></author>",
                    encoding="utf-8",
                )
            truth = Path(folder, "truth-en.txt")
            truth.write_text("minor:::female:::10s\nadult:::male:::30s:::extra\n", encoding="utf-8")
            authors = load_authors(folder, min_posts=1, truth_path=str(truth))
        self.assertEqual(
            {a["author_id"]: (a["age_group"], a["under_18"]) for a in authors},
            {"minor": ("10s", 1), "adult": ("30s", 0)},
        )

    def test_rejects_missing_or_conflicting_truth_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "author_en_XXX_XXX.xml").write_text(
                "<author><conversation>Here are several example words</conversation></author>",
                encoding="utf-8",
            )
            truth = Path(folder, "truth-en.txt")
            truth.write_text("other:::male:::20s\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No truth entry"):
                load_authors(folder, min_posts=1, truth_path=str(truth))
            truth.write_text("author:::male:::20s\nauthor:::male:::10s\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Conflicting truth"):
                load_authors(folder, min_posts=1, truth_path=str(truth))

    def test_reads_conversations_and_maps_age_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            for age in ("10s", "20s", "30s"):
                Path(folder, f"{age}_en_{age}_female.xml").write_text(
                    "<author><conversations><conversation>Hello there friend how are you</conversation>"
                    "</conversations></author>",
                    encoding="utf-8",
                )
            authors = load_authors(folder, min_posts=1)

        self.assertEqual(
            {author["age_group"]: author["under_18"] for author in authors},
            {"10s": 1, "20s": 0, "30s": 0},
        )
        self.assertTrue(all(author["posts"] == ["Hello there friend how are you"] for author in authors))

    def test_rejects_unlabeled_authors(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "author_en_XXX_XXX.xml").write_text(
                "<author><conversation>Hello!</conversation></author>", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "Unknown age group"):
                load_authors(folder)

    def test_reports_missing_or_empty_input(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "No English author XML files"):
                load_authors(folder)
            Path(folder, "author_en_10s_female.xml").write_text(
                "<author><conversations/></author>", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "No authors with enough nonempty conversations"):
                load_authors(folder)

    def test_filters_short_conversations_and_respects_class_cap(self):
        with tempfile.TemporaryDirectory() as folder:
            for age in ("10s", "20s"):
                for i in range(3):
                    Path(folder, f"{i}{age}_en_{age}_female.xml").write_text(
                        "<author><conversations>"
                        "<conversation>One two three four five</conversation>"
                        "<conversation>Short</conversation>"
                        "</conversations></author>",
                        encoding="utf-8",
                    )
            authors = load_authors(folder, max_per_class=2, min_posts=1)
            self.assertEqual([a["under_18"] for a in authors].count(1), 2)
            self.assertEqual([a["under_18"] for a in authors].count(0), 2)
            self.assertTrue(all(len(a["posts"]) == 1 for a in authors))
            with self.assertRaisesRegex(ValueError, "No authors with enough"):
                load_authors(folder, min_posts=2)


class TrainingValidationTests(unittest.TestCase):
    def test_undersamples_only_training_fold(self):
        labels = np.array([0] * 90 + [1] * 30)
        features = pd.DataFrame(
            {
                "author_id": [str(i) for i in range(len(labels))],
                "age_group": np.where(labels == 1, "10s", "20s"),
                "under_18": labels,
                "feature": np.arange(len(labels), dtype=float),
            }
        )
        folds = []

        class IdentityScaler:
            def fit_transform(self, values):
                return values

            def transform(self, values):
                return values

        class RecordingModel:
            feature_importances_ = np.zeros(1)

            def __init__(self, **kwargs):
                self.options = kwargs

            def fit(self, X, y, *, eval_X, eval_y, callbacks):
                folds.append((X.copy(), y.copy(), eval_X.copy(), eval_y.copy(), self.options))

            def predict_proba(self, X):
                positive = np.where(X[:, 0] >= 90, 0.8, 0.2)
                return np.column_stack((1 - positive, positive))

        with patch("pan13_feature_extraction.StandardScaler", IdentityScaler), \
             patch("pan13_feature_extraction.lgb.LGBMClassifier", RecordingModel), \
             contextlib.redirect_stdout(io.StringIO()):
            train_and_evaluate(features)

        self.assertEqual(len(folds), 5)
        validation_ids = []
        for X_train, y_train, X_val, y_val, options in folds:
            self.assertEqual(np.bincount(y_train).tolist(), [48, 24])
            self.assertEqual(np.bincount(y_val).tolist(), [18, 6])
            self.assertTrue(set(X_train[:, 0]).isdisjoint(X_val[:, 0]))
            self.assertNotIn("is_unbalance", options)
            validation_ids.extend(X_val[:, 0])
        self.assertEqual(sorted(validation_ids), list(range(len(labels))))

    def test_training_uses_supported_lightgbm_validation_arguments(self):
        labels = np.array([0] * 90 + [1] * 30)
        features = pd.DataFrame(
            {
                "author_id": [str(i) for i in range(len(labels))],
                "age_group": np.where(labels == 1, "10s", "20s"),
                "under_18": labels,
                "feature": labels + np.linspace(0, 0.1, len(labels)),
            }
        )
        output = io.StringIO()
        with patch.dict(CONFIG, {"lgb_n_jobs": 1}), warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*eval_set.*")
            with contextlib.redirect_stdout(output):
                train_and_evaluate(features)
        self.assertIn("ROC-AUC:", output.getvalue())
        self.assertIn("Class counts: 18+ = 90, Under-18 = 30", output.getvalue())
        self.assertIn("PR-AUC baseline (Under-18 prevalence): 0.2500", output.getvalue())
        self.assertIn("Balanced accuracy at 0.33:", output.getvalue())
        self.assertIn("Confusion matrix", output.getvalue())

    def test_rejects_incorrect_cached_labels(self):
        features = pd.DataFrame(
            {"author_id": ["a"], "age_group": ["10s"], "under_18": [0]}
        )
        with self.assertRaisesRegex(ValueError, "invalid age groups or under_18 labels"):
            train_and_evaluate(features)

    def test_requires_enough_authors_for_each_class(self):
        features = pd.DataFrame(
            {"author_id": ["a", "b"], "age_group": ["10s", "20s"], "under_18": [1, 0]}
        )
        with self.assertRaisesRegex(ValueError, "at least 5 authors"):
            train_and_evaluate(features)


if __name__ == "__main__":
    unittest.main()
