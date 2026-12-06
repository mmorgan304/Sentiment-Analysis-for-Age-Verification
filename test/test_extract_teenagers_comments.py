import json
import tempfile
import unittest
from pathlib import Path

from shadow_realm.extract_teenagers_comments import extract, flair_is_adult


class ExtractCommentsTests(unittest.TestCase):
    def test_age_flairs(self):
        for flair, expected in [
            ("17", False),
            ("18", True),
            (" 19 ", True),
            ("old", True),
            ("20", True),
            (None, None),
            ("", None),
            ("18 or 19", None),
            ("121", None),
        ]:
            with self.subTest(flair=flair):
                self.assertIs(flair_is_adult(flair), expected)

    def test_extracts_only_recognized_teenagers_comments(self):
        records = [
            {"subreddit": "Teenagers", "author": "one", "body": "Hello\nworld", "author_flair_text": "17"},
            {"subreddit": "teenagers", "author": "two", "body": "Hi", "author_flair_text": "18"},
            {"subreddit": "teenagers", "author": "three", "body": "Hi", "author_flair_text": "OLD"},
            {"subreddit": "teenagers", "author": "four", "body": "Hi", "author_flair_text": None},
            {"subreddit": "other", "author": "five", "body": "Hi", "author_flair_text": "18"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dump.jsonl"
            output = Path(directory) / "output.jsonl"
            source.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            self.assertEqual(extract(source, output), (3, 1))
            results = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(results, [
                {"author": "one", "content": "Hello\nworld", "flaired_18_or_older": False},
                {"author": "two", "content": "Hi", "flaired_18_or_older": True},
                {"author": "three", "content": "Hi", "flaired_18_or_older": True},
            ])

    def test_rejects_bad_input_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dump.jsonl"
            output = Path(directory) / "output.jsonl"
            source.write_text('[\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                extract(source, output)
            output.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                extract(source, output)
            self.assertEqual(output.read_text(encoding="utf-8"), "existing")
            with self.assertRaisesRegex(ValueError, "different files"):
                extract(source, source)


if __name__ == "__main__":
    unittest.main()
