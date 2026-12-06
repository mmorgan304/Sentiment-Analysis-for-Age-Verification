import json
import tempfile
import unittest
from pathlib import Path

from shadow_realm.clean_r_teens_dump import clean_dump, remove_links


class CleanDumpTests(unittest.TestCase):
    def test_links_preserve_labels_punctuation_and_other_text(self):
        text = "Great! [Read this](https://example.com/a_(b)) or www.example.com/path. OK?"
        cleaned, count = remove_links(text)
        self.assertEqual(cleaned, "Great! Read this or . OK?")
        self.assertEqual(count, 2)
        self.assertEqual(remove_links("(https://example.com)"), ("()", 1))

    def test_emoji_cutoff_and_preserved_metadata(self):
        emoji = "\U0001f600"
        records = [
            {"author": "one", "content": emoji * 99 + " https://example.com", "flaired_18_or_older": True},
            {"author": "two", "content": emoji * 100, "flaired_18_or_older": False},
            {"author": "one", "content": "another", "flaired_18_or_older": True},
            {"author": "two", "content": "again", "flaired_18_or_older": False},
            {"author": "over", "content": "words " + emoji * 101, "flaired_18_or_older": False},
            {"author": "three", "content": "https://example.com", "flaired_18_or_older": False},
            {"author": "four", "content": " \n\t ", "flaired_18_or_older": True},
        ]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dump.jsonl"
            output = Path(directory) / "clean.jsonl"
            source.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
            self.assertEqual(clean_dump(source, output), (7, 1, 2, 2, 0, 0, 4))
            result = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(result, [
                {"author": "one", "content": emoji * 99 + " ", "flaired_18_or_older": True},
                {"author": "two", "content": emoji * 100, "flaired_18_or_older": False},
                {"author": "one", "content": "another", "flaired_18_or_older": True},
                {"author": "two", "content": "again", "flaired_18_or_older": False},
            ])
            with self.assertRaises(FileExistsError):
                clean_dump(source, output)
            with self.assertRaisesRegex(ValueError, "different files"):
                clean_dump(source, source)

    def test_excludes_conflicting_flairs_and_singletons_after_cleaning(self):
        records = [
            {"author": "keep", "content": "first", "flaired_18_or_older": False},
            {"author": "conflict", "content": "first", "flaired_18_or_older": True},
            {"author": "singleton", "content": "only", "flaired_18_or_older": False},
            {"author": "keep", "content": "second", "flaired_18_or_older": False},
            {"author": "singleton", "content": "https://example.com", "flaired_18_or_older": False},
            {"author": "conflict", "content": "second", "flaired_18_or_older": False},
        ]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dump.jsonl"
            output = Path(directory) / "clean.jsonl"
            source.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
            self.assertEqual(clean_dump(source, output), (6, 0, 1, 1, 1, 1, 2))
            result = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(result, [records[0], records[3]])

    def test_rejects_malformed_records(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dump.jsonl"
            output = Path(directory) / "clean.jsonl"
            source.write_text('{"author": "a", "content": "x", "flaired_18_or_older": 1}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Line 1"):
                clean_dump(source, output)


if __name__ == "__main__":
    unittest.main()
