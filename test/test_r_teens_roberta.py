import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from sklearn.model_selection import train_test_split
from transformers import BatchEncoding, RobertaConfig, RobertaForSequenceClassification

from r_teenagers import r_teens_roberta


class TinyTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, padding, truncation, max_length, return_tensors):
        self.calls.append(list(texts))
        ids = [[0] + [3 + ord(char) % 25 for char in text][:max_length - 2] + [2] for text in texts]
        width = max(len(row) for row in ids)
        mask = [[1] * len(row) + [0] * (width - len(row)) for row in ids]
        ids = [row + [1] * (width - len(row)) for row in ids]
        return BatchEncoding({"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)})


class RedditRobertaTests(unittest.TestCase):
    def test_author_split_and_training_weights(self):
        authors = [
            {"author_id": str(index), "adult": index < 8,
             "posts": [f"{index}-{post}" for post in range(index % 3 + 1)]}
            for index in range(20)
        ]
        train, test = r_teens_roberta.split_authors(authors)
        expected_train, expected_test = train_test_split(
            authors, test_size=0.2, random_state=42,
            stratify=[not author["adult"] for author in authors],
        )
        self.assertEqual(train, expected_train)
        self.assertEqual(test, expected_test)
        self.assertFalse({a["author_id"] for a in train} & {a["author_id"] for a in test})
        train, validation = r_teens_roberta.split_training_authors(train)
        self.assertFalse({a["author_id"] for a in train} & {a["author_id"] for a in validation})
        self.assertFalse({a["author_id"] for a in validation} & {a["author_id"] for a in test})
        examples = r_teens_roberta.training_examples(train)
        sums = {}
        class_sums = [0.0, 0.0]
        for text, label, weight in examples:
            author_id = text.split("-")[0]
            sums[author_id] = sums.get(author_id, 0) + weight
            class_sums[label] += weight
        self.assertAlmostEqual(class_sums[0], class_sums[1])
        for label in (False, True):
            per_author = [sums[a["author_id"]] for a in train if (not a["adult"]) == label]
            for weight in per_author:
                self.assertAlmostEqual(weight, per_author[0])
        sampler = torch.utils.data.WeightedRandomSampler(
            [weight for _, _, weight in examples], num_samples=20000, replacement=True,
            generator=torch.Generator().manual_seed(42),
        )
        sampled_labels = [examples[index][1] for index in sampler]
        self.assertAlmostEqual(sum(sampled_labels) / len(sampled_labels), 0.5, delta=0.02)

    def test_end_to_end_tiny_roberta_and_author_score_aggregation(self):
        records = [
            {"author": str(index), "content": f"comment {index} {post}",
             "flaired_18_or_older": index < 10}
            for index in range(20) for post in range(index % 3 + 1)
        ]
        torch.manual_seed(7)
        model = RobertaForSequenceClassification(RobertaConfig(
            vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, max_position_embeddings=32, num_labels=2,
        ))
        before = model.classifier.out_proj.weight.detach().clone()
        tokenizer = TinyTokenizer()
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "comments.jsonl"
            output = Path(directory) / "predictions.csv"
            source.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            printed = io.StringIO()
            with patch("sys.argv", ["reddit", str(source), str(output), "--device", "cpu",
                                    "--epochs", "1", "--batch-size", "8", "--max-length", "16"]), \
                 patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                 patch("transformers.AutoModelForSequenceClassification.from_pretrained", return_value=model), \
                 contextlib.redirect_stdout(printed):
                self.assertEqual(r_teens_roberta.main(), 0)
            self.assertFalse(torch.equal(before, model.classifier.out_proj.weight.detach()))
            self.assertEqual(output.with_suffix(".png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            with output.open(encoding="utf-8", newline="") as source_file:
                predictions = list(csv.DictReader(source_file))
            authors = r_teens_roberta.load_authors(source)
            original_train, test_authors = r_teens_roberta.split_authors(authors)
            train_authors, validation_authors = r_teens_roberta.split_training_authors(original_train)
            train_posts = [post for author in train_authors for post in author["posts"]]
            validation_posts = [post for author in validation_authors for post in author["posts"]]
            test_posts = [post for author in test_authors for post in author["posts"]]
            train_batches = (len(train_posts) + 7) // 8
            validation_batches = (len(validation_posts) + 7) // 8
            sampled_posts = [text for batch in tokenizer.calls[:train_batches] for text in batch]
            self.assertEqual(len(sampled_posts), len(train_posts))
            self.assertTrue(set(sampled_posts) <= set(train_posts))
            self.assertCountEqual(
                [text for batch in tokenizer.calls[train_batches:train_batches + validation_batches] for text in batch],
                validation_posts,
            )
            self.assertCountEqual(
                [text for batch in tokenizer.calls[train_batches + validation_batches:] for text in batch], test_posts
            )
            self.assertEqual(len(predictions), len(test_authors))
            model.eval()
            with torch.inference_mode():
                for actual, author in zip(predictions, test_authors):
                    inputs = tokenizer(author["posts"], True, True, 16, "pt")
                    expected = model(**inputs).logits.softmax(dim=1)[:, 1].mean().item()
                    self.assertEqual(actual["author_id"], author["author_id"])
                    self.assertEqual(int(actual["num_posts"]), len(author["posts"]))
                    self.assertAlmostEqual(float(actual["under_18_score"]), expected, places=6)
                    self.assertEqual(actual["predicted_under_18"], str(expected >= 0.5))
            self.assertIn("Holdout: 4 authors", printed.getvalue())
            self.assertIn("validation balanced accuracy", printed.getvalue())
            self.assertIn("score range", printed.getvalue())

    def test_invalid_input_and_output_collisions(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "comments.jsonl"
            source.write_text(json.dumps({"author": "a", "content": "x", "flaired_18_or_older": True}) + "\n"
                              + json.dumps({"author": "a", "content": "y", "flaired_18_or_older": False}),
                              encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Conflicting flair labels"):
                r_teens_roberta.load_authors(source)
            self.assertEqual(len(r_teens_roberta.load_authors(source, limit=1)[0]["posts"]), 1)
            original = source.read_bytes()
            with patch("sys.argv", ["reddit", str(source), str(source)]), \
                 patch.object(r_teens_roberta, "train_and_score") as train, \
                 contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(r_teens_roberta.main(), 1)
            train.assert_not_called()
            self.assertEqual(source.read_bytes(), original)
        with self.assertRaisesRegex(ValueError, "at least 5 authors"):
            r_teens_roberta.split_authors([{"adult": True}])
        with self.assertRaisesRegex(ValueError, "Epochs and batch size"):
            r_teens_roberta.train_and_score([], [], [], epochs=0)

    def test_best_validation_epoch_is_restored_before_final_holdout(self):
        authors = [
            {"author_id": str(index), "adult": index < 10, "posts": [f"comment {index}"]}
            for index in range(20)
        ]
        original_train, test = r_teens_roberta.split_authors(authors)
        train, validation = r_teens_roberta.split_training_authors(original_train)
        torch.manual_seed(7)
        model = RobertaForSequenceClassification(RobertaConfig(
            vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, max_position_embeddings=32, num_labels=2,
        ))
        snapshots = []

        def fake_score(current_model, tokenizer, current_authors, device, batch_size, max_length):
            snapshots.append(current_model.classifier.out_proj.weight.detach().clone())
            if current_authors is validation:
                # The first epoch classifies validation perfectly; the second reverses it.
                return [float((not author["adult"]) if len(snapshots) == 1 else author["adult"])
                        for author in validation]
            self.assertIs(current_authors, test)
            return [0.5] * len(test)

        printed = io.StringIO()
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=TinyTokenizer()), \
             patch("transformers.AutoModelForSequenceClassification.from_pretrained", return_value=model), \
             patch.object(r_teens_roberta, "score_authors", side_effect=fake_score), \
             contextlib.redirect_stdout(printed):
            scores = r_teens_roberta.train_and_score(train, validation, test, device="cpu", epochs=2, max_length=16)
        self.assertEqual(scores, [0.5] * len(test))
        self.assertIn("Selected epoch 1", printed.getvalue())
        self.assertEqual(len(snapshots), 3)
        self.assertFalse(torch.equal(snapshots[0], snapshots[1]))
        self.assertTrue(torch.equal(snapshots[0], snapshots[2]))


if __name__ == "__main__":
    unittest.main()
