"""Extract PAN13-style time-invariant features from the r/teenagers dump.

Use the output of clean_r_teens_dump.py, which excludes conflicting flair
labels and authors with fewer than two usable comments. Scores are computed
without PAN13's era-specific cleanup. Each CSV row represents an author.
Use --limit for a quick sample; author counts and features then reflect only
that sample, so an author may have only one sampled comment.
By default, train a class-weighted logistic classifier and save a PNG
and a full feature-importance CSV beside the feature CSV. Use --visualize to
choose the PNG path or --no-visualize to skip classification and both outputs.
Use --classifier naive-bayes to select Gaussian Naive Bayes instead.
Existing outputs are overwritten. Flair labels are self-reported, not verified
ages; model scores are not necessarily calibrated probabilities.
Logistic features are ranked by absolute standardized coefficients; Naive Bayes
features are ranked by holdout permutation importance.
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from time_invariant_features import extract_post_features
from r_teenagers.classification import visualize_classification
from r_teenagers.classification_naive_bayes import visualize_classification as visualize_naive_bayes


def extract_features(input_path, limit=None):
    """Group cleaned JSON Lines by author and summarize each post feature.

    The optional limit applies to comments, not authors. The returned list has
    one row per sampled author, including means and population deviations.
    """
    if limit is not None and limit < 1:
        raise ValueError("The comment limit must be positive.")
    authors = {}
    comment_count = 0
    with input_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}.") from exc
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("author"), str)
                or not record["author"].strip()
                or not isinstance(record.get("content"), str)
                or not isinstance(record.get("flaired_18_or_older"), bool)
            ):
                raise ValueError(
                    f"Line {line_number} must have a nonempty string author, "
                    "string content, and boolean flaired_18_or_older."
                )

            # Keep all sampled comments from an author under the same flair label.
            author = record["author"]
            if author not in authors:
                authors[author] = {
                    "adult": record["flaired_18_or_older"], "posts": [], "metrics": []
                }
            entry = authors[author]
            if entry["adult"] != record["flaired_18_or_older"]:
                raise ValueError(
                    f"Conflicting flair labels for author {author!r} on line {line_number}; "
                    "clean the full dump before extracting features."
                )
            entry["posts"].append(record["content"])
            comment_count += 1
            if limit is not None and comment_count >= limit:
                break

    if not authors:
        raise ValueError("The input contains no comments.")

    analyzer = SentimentIntensityAnalyzer()
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    # Carry the author alongside each text through spaCy's batched pipeline.
    posts = (
        (text, author)
        for author, entry in authors.items()
        for text in entry["posts"]
    )
    for doc, author in nlp.pipe(posts, as_tuples=True, batch_size=256):
        authors[author]["metrics"].append(extract_post_features(doc.text, doc, analyzer))

    rows = []
    for author, entry in authors.items():
        metrics = entry["metrics"]
        row = {
            "author_id": author,
            "flaired_18_or_older": entry["adult"],
            "num_posts": len(metrics),
        }
        # Population deviation is zero for a single sampled comment.
        for feature in metrics[0]:
            values = [post[feature] for post in metrics]
            row[f"{feature}_mean"] = statistics.mean(values)
            row[f"{feature}_std"] = statistics.pstdev(values)
        rows.append(row)
    return rows


def main():
    """Parse paths and options, then write features and optionally classify."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path(__file__).with_name("r_teens_dump_cleaned_filtered.json"))
    parser.add_argument("output", nargs="?", type=Path, default=Path("r_teens_vader_features.csv"))
    parser.add_argument("--limit", type=int, help="Process only the first N comments")
    parser.add_argument("--classifier", choices=("logistic", "naive-bayes"), default="logistic",
                        help="Classifier for visualization and ranking (default: logistic)")
    visualization = parser.add_mutually_exclusive_group()
    visualization.add_argument("--visualize", type=Path, metavar="PNG",
                               help="Save the classifier plot to this PNG instead of beside the CSV")
    visualization.add_argument("--no-visualize", action="store_true",
                               help="Only extract features; do not train, plot, or export rankings")
    args = parser.parse_args()
    try:
        # Keep classifier plots and rankings separate while sharing the feature CSV.
        model_suffix = "_naive_bayes" if args.classifier == "naive-bayes" else ""
        plot_path = None if args.no_visualize else (
            args.visualize or args.output.with_name(f"{args.output.stem}{model_suffix}.png")
        )
        ranking_path = None if args.no_visualize else args.output.with_name(
            f"{args.output.stem}{model_suffix}_feature_importance.csv"
        )
        paths = [args.input, args.output]
        if plot_path is not None:
            paths.extend([plot_path, ranking_path])
        # Resolve aliases and hard links before opening any output for writing.
        for index, first in enumerate(paths):
            for second in paths[index + 1:]:
                if first.resolve() == second.resolve() or (
                    first.exists() and second.exists() and first.samefile(second)
                ):
                    raise ValueError("Input, feature CSV, visualization, and ranking paths must be different files.")
        rows = extract_features(args.input, args.limit)
        with args.output.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        if plot_path is not None:
            classifier = visualize_naive_bayes if args.classifier == "naive-bayes" else visualize_classification
            classifier(rows, plot_path, ranking_path)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print("If an output file was created, it may be incomplete.", file=sys.stderr)
        return 1
    print(f"Wrote {len(rows)} authors to {args.output.resolve()}.")
    if args.limit is not None:
        print("Results apply only to the sampled comments.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
