"""Fine-tune RoBERTa on Reddit comments and evaluate at the author level.

Run from the repository root with ``python -m r_teenagers.r_teens_roberta``.
The input is the cleaned JSON Lines dataset used by the feature scripts.
Authors are split before training; a separate author-level validation set selects
the best epoch. Held-out comment scores are averaged per author. Scores are not
necessarily calibrated probabilities, and flair is self-reported rather than
verified age.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from r_teenagers.classification import report_classification


MODEL_NAME = "FacebookAI/roberta-base"


def load_authors(input_path, limit=None):
    """Group cleaned comments by author, preserving input order and flair.

    The optional limit counts comments, not authors.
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
            # Do not train on an author whose sampled comments disagree on flair.
            author = record["author"]
            adult = record["flaired_18_or_older"]
            if author not in authors:
                authors[author] = {"author_id": author, "adult": adult, "posts": []}
            entry = authors[author]
            if entry["adult"] != adult:
                raise ValueError(
                    f"Conflicting flair labels for author {author!r} on line {line_number}; "
                    "clean the full dump before training."
                )
            entry["posts"].append(record["content"])
            comment_count += 1
            if limit is not None and comment_count >= limit:
                break
    if not authors:
        raise ValueError("The input contains no comments.")
    return list(authors.values())


def split_authors(authors):
    """Use the same stratified author holdout as the feature classifiers."""
    from sklearn.model_selection import train_test_split

    labels = [not author["adult"] for author in authors]
    if labels.count(True) < 5 or labels.count(False) < 5:
        raise ValueError("Classification requires at least 5 authors in each flair group.")
    # Split authors, not comments, so an author's text cannot appear in both sets.
    train, test = train_test_split(
        authors, test_size=0.2, random_state=42, stratify=labels
    )
    return train, test


def training_examples(authors):
    """Assign sampling weights that balance flair groups and authors within each group.

    Return one text, under-18 label, and sampling weight tuple per comment.
    """
    class_counts = [sum((not author["adult"]) == label for author in authors) for label in (0, 1)]
    total_posts = sum(len(author["posts"]) for author in authors)
    examples = []
    for author in authors:
        label = int(not author["adult"])
        # All comments by an author sum to the same weight within that class.
        weight = total_posts / (2 * class_counts[label] * len(author["posts"]))
        examples.extend((text, label, weight) for text in author["posts"])
    return examples


def split_training_authors(authors):
    """Reserve validation authors without changing the original final holdout."""
    from sklearn.model_selection import train_test_split

    labels = [not author["adult"] for author in authors]
    train, validation = train_test_split(
        authors, test_size=0.2, random_state=42, stratify=labels
    )
    if len({author["adult"] for author in train}) != 2 or len({author["adult"] for author in validation}) != 2:
        raise ValueError("Both training and validation require authors from each flair group.")
    return train, validation


def score_authors(model, tokenizer, authors, device, batch_size, max_length):
    """Average comment-level under-18 scores in the supplied author order."""
    import torch
    from torch.utils.data import DataLoader

    examples = [(text, index) for index, author in enumerate(authors) for text in author["posts"]]
    loader = DataLoader(examples, batch_size=batch_size, shuffle=False)
    sums = [0.0] * len(authors)
    counts = [0] * len(authors)
    model.eval()
    with torch.inference_mode():
        for texts, author_indices in loader:
            inputs = tokenizer(
                list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            # The second logit corresponds to the under-18 label.
            scores = model(**inputs).logits.softmax(dim=1)[:, 1].cpu().tolist()
            for index, score in zip(author_indices.tolist(), scores):
                sums[index] += score
                counts[index] += 1
    return [total / count for total, count in zip(sums, counts)]


def train_and_score(train_authors, validation_authors, test_authors, device="auto", epochs=3, batch_size=8,
                    max_length=256):
    """Fine-tune on sampled comments and evaluate the best validation epoch.

    Select by validation balanced accuracy, breaking ties with validation ROC-AUC.
    Return one final-holdout score per test author.
    """
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from tqdm import tqdm
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive.")
    if not 2 <= max_length <= 512:
        raise ValueError("Maximum length must be between 2 and 512 tokens.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available in PyTorch.")
    elif device not in ("cpu", "cuda"):
        raise ValueError("Device must be auto, cpu, or cuda.")

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    train_examples = training_examples(train_authors)
    # Sample with replacement using the author- and flair-balanced weights.
    sampler = WeightedRandomSampler(
        [weight for _, _, weight in train_examples], num_samples=len(train_examples), replacement=True,
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_examples, batch_size=batch_size, sampler=sampler)
    validation_labels = [not author["adult"] for author in validation_authors]
    best_key = None
    best_state = None
    best_epoch = None
    print(f"Fine-tuning {MODEL_NAME} with {len(train_examples)} sampled comments per epoch using {device}.")
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        for texts, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", unit="batch"):
            inputs = tokenizer(
                list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(**inputs).logits
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(texts)
        validation_scores = score_authors(model, tokenizer, validation_authors, device, batch_size, max_length)
        balanced = balanced_accuracy_score(validation_labels, [score >= 0.5 for score in validation_scores])
        roc_auc = roc_auc_score(validation_labels, validation_scores)
        print(f"Epoch {epoch + 1}/{epochs}: training loss {loss_sum / len(train_examples):.4f}; "
              f"validation balanced accuracy {balanced:.3f}; ROC-AUC {roc_auc:.3f}; "
              f"score range {min(validation_scores):.6f}-{max(validation_scores):.6f}.")
        key = (balanced, roc_auc)
        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch + 1
            # Keep the best parameters on CPU rather than holding a second GPU copy.
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("Training did not select a validation epoch.")
    # Only the selected epoch is evaluated against the final holdout.
    model.load_state_dict(best_state)
    print(f"Selected epoch {best_epoch} using author-level validation.")
    return score_authors(model, tokenizer, test_authors, device, batch_size, max_length)


def main():
    """Parse options, train the model, and save held-out author results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path,
                        default=Path(__file__).with_name("r_teens_dump_cleaned_filtered.json"))
    parser.add_argument("output", nargs="?", type=Path, default=Path("r_teens_roberta_predictions.csv"))
    parser.add_argument("--visualize", type=Path, metavar="PNG", help="Save the plot to this path")
    parser.add_argument("--limit", type=int, help="Process only the first N comments")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3)")
    parser.add_argument("--batch-size", type=int, default=8, help="Training and inference batch size (default: 8)")
    parser.add_argument("--max-length", type=int, default=256, help="Maximum tokens per comment (default: 256)")
    args = parser.parse_args()
    try:
        plot_path = args.visualize or args.output.with_suffix(".png")
        # Resolve aliases and hard links before opening any output for writing.
        paths = [args.input, args.output, plot_path]
        for index, first in enumerate(paths):
            for second in paths[index + 1:]:
                if first.resolve() == second.resolve() or (
                    first.exists() and second.exists() and first.samefile(second)
                ):
                    raise ValueError("Input, predictions CSV, and visualization paths must be different files.")
        authors = load_authors(args.input, args.limit)
        original_train, test_authors = split_authors(authors)
        train_authors, validation_authors = split_training_authors(original_train)
        print(f"Validation: {len(validation_authors)} authors; final holdout: {len(test_authors)} authors.")
        scores = train_and_score(
            train_authors, validation_authors, test_authors, args.device, args.epochs, args.batch_size, args.max_length
        )
        y_train = [not author["adult"] for author in train_authors]
        y_test = [not author["adult"] for author in test_authors]
        predicted = [score >= 0.5 for score in scores]
        report_classification(
            y_train, y_test, predicted, scores, plot_path, "Raw comment text",
            "using balanced author and flair-group sampling",
            "Mean comment score for flair under 18", model_name="RoBERTa",
        )
        with args.output.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["author_id", "flaired_18_or_older", "num_posts",
                             "under_18_score", "predicted_under_18"])
            for author, score, prediction in zip(test_authors, scores, predicted):
                writer.writerow([author["author_id"], author["adult"], len(author["posts"]), score, prediction])
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print("If an output file was created, it may be incomplete.", file=sys.stderr)
        return 1
    print(f"Saved visualization to {plot_path.resolve()}.")
    print(f"Saved held-out author predictions to {args.output.resolve()}.")
    print("RoBERTa has no comparable fixed-feature ranking; the fine-tuned model is not saved.")
    if args.limit is not None:
        print("Results apply only to the sampled comments.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
