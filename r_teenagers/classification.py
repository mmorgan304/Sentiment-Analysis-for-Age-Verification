"""Shared author-level logistic-regression evaluation for Reddit feature sets."""

import csv


def visualize_classification(rows, output_path, ranking_path=None):
    """Fit a flair classifier, report held-out metrics, and save its plots and rankings."""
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

    labels = [not row["flaired_18_or_older"] for row in rows]
    if labels.count(True) < 5 or labels.count(False) < 5:
        raise ValueError("Classification requires at least 5 authors in each flair group.")
    feature_names = [name for name in rows[0] if name.endswith(("_mean", "_std"))]
    features = [[row[name] for name in feature_names] for row in rows]
    # Fit the scaler only on training authors to avoid holdout leakage.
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
    if all(name.startswith("goemo_") for name in feature_names):
        feature_set = "GoEmotions"
    elif any(name.startswith("goemo_") for name in feature_names):
        feature_set = "Time-invariant + GoEmotions"
    else:
        feature_set = "Time-invariant"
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
    # Coefficients describe direction for standardized inputs, not causation.
    coefficients = model.named_steps["logisticregression"].coef_[0]
    ranked_features = sorted(zip(feature_names, coefficients), key=lambda item: abs(item[1]), reverse=True)
    if ranking_path is None:
        ranking_path = output_path.with_name(f"{output_path.stem}_feature_importance.csv")
    with ranking_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["rank", "feature", "coefficient", "absolute_coefficient"])
        for rank, (name, coefficient) in enumerate(ranked_features, 1):
            writer.writerow([rank, name, coefficient, abs(coefficient)])
    top_features = ranked_features[:80]
    print(f"Top {len(top_features)} {feature_set} features "
          "(standardized coefficients; positive favors under 18):")
    for name, coefficient in top_features:
        print(f"{name}: {coefficient:+.6f}")
    print(f"Saved visualization to {output_path.resolve()}.")
    print(f"Saved feature ranking to {ranking_path.resolve()}.")
