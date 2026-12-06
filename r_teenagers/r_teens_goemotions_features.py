"""Extract PAN13-style and GoEmotions features from the r/teenagers dump.

Use the output of clean_r_teens_dump.py, which excludes conflicting flair
labels and authors with fewer than two usable comments. Scores are computed
without PAN13's era-specific cleanup. Each CSV row represents an author.
Use --limit for a quick sample; author counts and features then reflect only
that sample, so an author may have only one sampled comment.
By default, train a class-weighted proof-of-concept classifier and save a PNG
beside the CSV. Use --visualize to choose its path or --no-visualize to skip
it. Existing outputs are overwritten. Flair labels are self-reported, not
verified ages; class-weighted model scores are not calibrated probabilities.
GoEmotions uses the same model, 256-token truncation, sigmoid scores, and
goemo_0 through goemo_27 indices as PAN13. Per-author means and population
standard deviations are included alongside the original features. PyTorch
and transformers are required; the model is downloaded on first use.
CUDA is used when available; CPU inference can be slow.
From the repository root, run: python -m r_teenagers.r_teens_goemotions_features
The top features are ranked by absolute standardized logistic-regression
coefficient, not PAN13's LightGBM split importance.
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from goemotions import score_transformer_emotions


def extract_features(input_path, limit=None, device="auto", batch_size=16, goemotions_only=False):
    """Summarize post features and GoEmotions scores for each sampled author.

    The optional limit applies to comments, not authors. Emotion scores are
    aggregated using the same means and population deviations as other features.
    When goemotions_only is true, skip spaCy, VADER, and all other post features.
    """
    if limit is not None and limit < 1:
        raise ValueError("The comment limit must be positive.")
    if batch_size < 1:
        raise ValueError("The GoEmotions batch size must be positive.")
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

    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available in PyTorch.")
    elif device != "cpu" and device != "cuda":
        raise ValueError("Device must be auto, cpu, or cuda.")

    # This shared ordering aligns each emotion-score row with its author.
    posts = [
        (text, author)
        for author, entry in authors.items()
        for text in entry["posts"]
    ]
    print(f"Scoring {len(posts)} comments with GoEmotions on {device}.")
    emotions = score_transformer_emotions(
        [text for text, _ in posts], batch_size=batch_size, device=device
    )
    if emotions.shape != (len(posts), 28):
        raise ValueError(f"GoEmotions returned shape {emotions.shape}; expected ({len(posts)}, 28).")

    if goemotions_only:
        post_metrics = ((author, {}) for _, author in posts)
    else:
        import spacy
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        from time_invariant_features import extract_post_features

        analyzer = SentimentIntensityAnalyzer()
        nlp = spacy.load("en_core_web_sm", disable=["ner"])
        post_metrics = (
            (author, extract_post_features(doc.text, doc, analyzer))
            for doc, author in nlp.pipe(posts, as_tuples=True, batch_size=256)
        )
    for (author, metrics), scores in zip(post_metrics, emotions):
        metrics.update({f"goemo_{index}": float(score) for index, score in enumerate(scores)})
        authors[author]["metrics"].append(metrics)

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


def visualize_classification(rows, output_path):
    """Fit a flair classifier, report held-out metrics, and save its plots."""
    from matplotlib.figure import Figure
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        roc_auc_score,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # The positive class is under-18 flair; labels are self-reported, not verified.
    labels = [not row["flaired_18_or_older"] for row in rows]
    if labels.count(True) < 5 or labels.count(False) < 5:
        raise ValueError("Classification requires at least 5 authors in each flair group.")
    feature_names = [name for name in rows[0] if name.endswith(("_mean", "_std"))]
    goemotions_only = all(name.startswith("goemo_") for name in feature_names)
    features = [[row[name] for name in feature_names] for row in rows]
    # Split by author and fit the scaler only on training rows to avoid leakage.
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    matrix = confusion_matrix(y_test, predicted, labels=[False, True])
    balanced = balanced_accuracy_score(y_test, predicted)
    roc_auc = roc_auc_score(y_test, probabilities)
    average_precision = average_precision_score(y_test, probabilities)

    figure = Figure(figsize=(12, 5), constrained_layout=True)
    distribution, confusion = figure.subplots(1, 2)
    for label, name, color in (
        (False, "Flair 18+", "#d07621"),
        (True, "Flair under 18", "#326db0"),
    ):
        scores = [score for score, actual in zip(probabilities, y_test) if actual == label]
        distribution.hist(scores, bins=20, range=(0, 1), density=True, alpha=0.55, label=name, color=color)
    distribution.set(
        title="Held-out classifier scores by flair",
        xlabel="Class-weighted model score for flair under 18",
        ylabel="Density within flair group",
    )
    distribution.legend()
    image = confusion.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=confusion, label="Authors")
    for i in range(2):
        for j in range(2):
            confusion.text(j, i, str(matrix[i, j]), ha="center", va="center",
                           color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    confusion.set(
        title=f"Holdout confusion matrix\nBalanced accuracy: {balanced:.3f}",
        xlabel="Predicted flair group",
        ylabel="Actual flair group",
        xticks=[0, 1], xticklabels=["18+", "Under 18"],
        yticks=[0, 1], yticklabels=["18+", "Under 18"],
    )
    feature_set = "GoEmotions" if goemotions_only else "Time-invariant + GoEmotions"
    figure.suptitle(f"{feature_set} classifier: self-reported flair, not verified age")
    with output_path.open("wb") as output:
        figure.savefig(output, format="png", dpi=150)
    print(f"Training: 18+ = {y_train.count(False)}, under 18 = {y_train.count(True)}; "
          "using balanced class weights.")
    print(f"Holdout: {len(y_test)} authors; positive class: flair under 18.")
    print(f"Balanced accuracy: {balanced:.3f}; ROC-AUC: {roc_auc:.3f}; "
          f"PR-AUC: {average_precision:.3f} (baseline: {sum(y_test) / len(y_test):.3f}).")
    print(classification_report(
        y_test, predicted, labels=[False, True], target_names=["Flair 18+", "Flair under 18"],
        zero_division=0,
    ))
    # Magnitude ranks standardized coefficients; their signs indicate direction.
    coefficients = model.named_steps["logisticregression"].coef_[0]
    top_features = sorted(zip(feature_names, coefficients), key=lambda item: abs(item[1]), reverse=True)[:80]
    feature_label = "GoEmotions" if goemotions_only else "time-invariant"
    print(f"Top {len(top_features)} {feature_label} features "
          "(standardized coefficients; positive favors under 18):")
    for name, coefficient in top_features:
        print(f"{name}: {coefficient:+.6f}")
    print(f"Saved visualization to {output_path.resolve()}.")


def main(goemotions_only=False):
    """Parse paths and options, then write features and optionally classify."""
    description = (
        "Extract only GoEmotions author features and optionally train a flair classifier."
        if goemotions_only else __doc__
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("input", nargs="?", type=Path, default=Path(__file__).with_name("r_teens_dump_cleaned_filtered.json"))
    default_output = "r_teens_goemotions_only_features.csv" if goemotions_only else "r_teens_goemotions_features.csv"
    parser.add_argument("output", nargs="?", type=Path, default=Path(default_output))
    parser.add_argument("--limit", type=int, help="Process only the first N comments")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="GoEmotions inference device (default: auto)")
    parser.add_argument("--batch-size", type=int, default=16, help="GoEmotions batch size (default: 16)")
    visualization = parser.add_mutually_exclusive_group()
    visualization.add_argument("--visualize", type=Path, metavar="PNG",
                               help="Save the classifier plot to this PNG instead of beside the CSV")
    visualization.add_argument("--no-visualize", action="store_true",
                               help="Only extract features; do not train or plot")
    args = parser.parse_args()
    try:
        plot_path = None if args.no_visualize else (args.visualize or args.output.with_suffix(".png"))
        paths = [args.input, args.output]
        if plot_path is not None:
            paths.append(plot_path)
        # Resolve aliases and hard links before opening any output for writing.
        for index, first in enumerate(paths):
            for second in paths[index + 1:]:
                if first.resolve() == second.resolve() or (
                    first.exists() and second.exists() and first.samefile(second)
                ):
                    raise ValueError("Input, CSV, and visualization paths must be different files.")
        if goemotions_only:
            rows = extract_features(args.input, args.limit, args.device, args.batch_size, goemotions_only=True)
        else:
            rows = extract_features(args.input, args.limit, args.device, args.batch_size)
        with args.output.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        if plot_path is not None:
            visualize_classification(rows, plot_path)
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
