import contextlib
import io
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import spacy

from pan13_feature_extraction import CONFIG, attach_adversarial_labels, clean_era_noise, extract_author_features, load_authors, select_threshold, train_and_evaluate


class FeatureExtractionTests(unittest.TestCase):
    def test_selects_and_reports_spacy_device(self):
        authors = [{"author_id": "a", "age_group": "10s", "under_18": 1, "posts": ["Some example words here."]}]
        for available in (True, False):
            with self.subTest(gpu_available=available):
                nlp = spacy.blank("en")
                nlp.add_pipe("sentencizer")
                output = io.StringIO()
                with patch("pan13_feature_extraction.spacy.prefer_gpu", return_value=available) as prefer_gpu, \
                     patch("pan13_feature_extraction.spacy.load", return_value=nlp) as load, \
                     patch.dict(CONFIG, {"spacy_n_process": 1, "use_transformer": False}), \
                     contextlib.redirect_stdout(output):
                    extract_author_features(authors)
                prefer_gpu.assert_called_once_with()
                load.assert_called_once()
                self.assertIn("spaCy: using GPU." if available else "spaCy: using CPU", output.getvalue())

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
    def test_truth_metadata_merges_marked_duplicate_and_preserves_other_markers(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder, "training-truth.txt")
            second = Path(folder, "test-truth.txt")
            first.write_text(
                "adult:::male:::30s\n\nadult:::male:::30s:::pedophile\n"
                "adult2:::male:::20s:::pedophile\nadult2:::male:::20s\n"
                "other:::female:::20s:::sex\n",
                encoding="utf-8",
            )
            second.write_text("minor:::female:::10s\n", encoding="utf-8")
            features = pd.DataFrame(
                {"author_id": ["adult", "adult2", "other", "minor"],
                 "age_group": pd.Series(["30s", "20s", "20s", "10s"], dtype="string")}
            )
            annotated = attach_adversarial_labels(features, (str(first), str(second)))
        self.assertEqual(annotated["is_adversarial"].tolist(), [True, True, False, False])
        self.assertNotIn("is_adversarial", features)

    def test_cached_authors_require_matching_truth(self):
        with tempfile.TemporaryDirectory() as folder:
            truth = Path(folder, "truth.txt")
            truth.write_text("adult:::male:::30s\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing truth entries"):
                attach_adversarial_labels(
                    pd.DataFrame({"author_id": ["missing"], "age_group": ["30s"]}), (str(truth),)
                )
            with self.assertRaisesRegex(ValueError, "disagree"):
                attach_adversarial_labels(
                    pd.DataFrame({"author_id": ["adult"], "age_group": ["20s"]}), (str(truth),)
                )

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
    def test_selects_highest_recall_threshold_meeting_precision(self):
        labels = np.array([1, 0, 1, 0])
        scores = np.array([0.8, 0.7, 0.4, 0.1])
        threshold, precision, recall = select_threshold(labels, scores, 0.75)
        self.assertAlmostEqual(threshold, 0.8)
        self.assertAlmostEqual(precision, 1.0)
        self.assertAlmostEqual(recall, 0.5)

    def test_rejects_unachievable_precision(self):
        with self.assertRaisesRegex(ValueError, "No validation threshold"):
            select_threshold(np.array([0, 0, 0, 1]), np.array([0.9, 0.8, 0.7, 0.1]), 0.5)

    def test_does_not_score_holdout_when_precision_is_unachievable(self):
        labels = np.array([0] * 90 + [1] * 30)
        features = pd.DataFrame(
            {
                "author_id": [str(i) for i in range(len(labels))],
                "age_group": np.where(labels == 1, "10s", "20s"),
                "under_18": labels,
                "is_adversarial": False,
                "feature": np.arange(len(labels), dtype=float),
            }
        )
        predictions = []

        class IdentityScaler:
            def fit_transform(self, values):
                return values

            def transform(self, values):
                return values

        class InvertedModel:
            def __init__(self, **kwargs):
                pass

            def fit(self, X, y, *, eval_X, eval_y, callbacks):
                pass

            def predict_proba(self, X):
                predictions.append(X.copy())
                positive = np.where(X[:, 0] >= 90, 0.2, 0.8)
                return np.column_stack((1 - positive, positive))

        with patch("pan13_feature_extraction.StandardScaler", IdentityScaler), \
             patch("pan13_feature_extraction.lgb.LGBMClassifier", InvertedModel), \
             patch.dict(CONFIG, {"min_precision": 0.5}), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "No validation threshold"):
                train_and_evaluate(features)
        self.assertEqual(len(predictions), 1)

    def test_undersamples_only_training_and_keeps_holdout_separate(self):
        labels = np.array([0] * 90 + [1] * 30 + [0] * 3)
        features = pd.DataFrame(
            {
                "author_id": [str(i) for i in range(len(labels))],
                "age_group": np.where(labels == 1, "10s", "20s"),
                "under_18": labels,
                "is_adversarial": [False] * 120 + [True] * 3,
                "feature": np.arange(len(labels), dtype=float),
            }
        )
        fits = []
        predictions = []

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
                fits.append((X.copy(), y.copy(), eval_X.copy(), eval_y.copy(), self.options))

            def predict_proba(self, X):
                predictions.append(X.copy())
                positive = np.where(((X[:, 0] >= 90) & (X[:, 0] < 120)) | (X[:, 0] == 120), 0.8, 0.2)
                return np.column_stack((1 - positive, positive))

        output = io.StringIO()
        with patch("pan13_feature_extraction.StandardScaler", IdentityScaler), \
             patch("pan13_feature_extraction.lgb.LGBMClassifier", RecordingModel), \
             patch.dict(CONFIG, {"min_precision": 0.5}), \
             contextlib.redirect_stdout(output):
            train_and_evaluate(features)

        self.assertEqual(len(fits), 1)
        X_train, y_train, X_val, y_val, options = fits[0]
        self.assertEqual(X_train.shape[1], 1)
        self.assertEqual(X_val.shape[1], 1)
        self.assertEqual(np.bincount(y_train).tolist(), [38, 19])
        self.assertEqual(np.bincount(y_val).tolist(), [15, 5])
        self.assertEqual(len(predictions), 3)
        np.testing.assert_array_equal(predictions[0], X_val)
        holdout_ids = set(predictions[1][:, 0])
        adversarial_ids = set(predictions[2][:, 0])
        self.assertEqual(adversarial_ids, {120, 121, 122})
        self.assertEqual(len(holdout_ids), 24)
        self.assertTrue(holdout_ids.isdisjoint(X_train[:, 0]))
        self.assertTrue(holdout_ids.isdisjoint(X_val[:, 0]))
        self.assertTrue(adversarial_ids.isdisjoint(X_train[:, 0]))
        self.assertTrue(adversarial_ids.isdisjoint(X_val[:, 0]))
        self.assertTrue(adversarial_ids.isdisjoint(holdout_ids))
        self.assertTrue(set(X_train[:, 0]).isdisjoint(X_val[:, 0]))
        self.assertNotIn("is_unbalance", options)
        self.assertIn("Predicted under 18: 1/3", output.getvalue())

    def test_training_uses_supported_lightgbm_validation_arguments(self):
        labels = np.array([0] * 90 + [1] * 30)
        features = pd.DataFrame(
            {
                "author_id": [str(i) for i in range(len(labels))],
                "age_group": np.where(labels == 1, "10s", "20s"),
                "under_18": labels,
                "is_adversarial": False,
                "feature": labels + np.linspace(0, 0.1, len(labels)),
            }
        )
        output = io.StringIO()
        with patch.dict(CONFIG, {"lgb_n_jobs": 1}), warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*eval_set.*")
            with contextlib.redirect_stdout(output):
                train_and_evaluate(features)
        self.assertIn("ROC-AUC:", output.getvalue())
        self.assertIn("Class counts: 18+ = 18, Under-18 = 6", output.getvalue())
        self.assertIn("PR-AUC baseline (Under-18 prevalence): 0.2500", output.getvalue())
        self.assertIn("Validation-selected threshold:", output.getvalue())
        self.assertIn("Balanced accuracy:", output.getvalue())
        self.assertIn("Confusion matrix", output.getvalue())

    def test_rejects_incorrect_cached_labels(self):
        features = pd.DataFrame(
            {"author_id": ["a"], "age_group": ["10s"], "under_18": [0], "is_adversarial": [False]}
        )
        with self.assertRaisesRegex(ValueError, "invalid age groups or under_18 labels"):
            train_and_evaluate(features)

    def test_requires_enough_authors_for_each_class(self):
        features = pd.DataFrame(
            {"author_id": ["a", "b"], "age_group": ["10s", "20s"], "under_18": [1, 0], "is_adversarial": [False, False]}
        )
        with self.assertRaisesRegex(ValueError, "at least 5 authors"):
            train_and_evaluate(features)


if __name__ == "__main__":
    unittest.main()
