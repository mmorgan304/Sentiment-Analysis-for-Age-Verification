"""Gaussian Naive Bayes evaluation for Reddit author-level features."""

import csv

from r_teenagers.classification import _visualize_classification


def visualize_classification(rows, output_path, ranking_path=None):
    """Evaluate Gaussian Naive Bayes on the same holdout as logistic regression."""
    from sklearn.naive_bayes import GaussianNB
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Equal priors avoid using the observed flair imbalance as the model's prior.
    model = make_pipeline(StandardScaler(), GaussianNB(priors=[0.5, 0.5]))
    _visualize_classification(
        rows, output_path, ranking_path, model, _write_permutation_ranking,
        "using equal class priors", "Model score for flair under 18",
        model_name="Gaussian Naive Bayes",
    )


def _write_permutation_ranking(model, x_test, y_test, feature_names, feature_set, ranking_path):
    """Rank features by the holdout balanced-accuracy loss when shuffled.

    These exploratory results do not identify which class a feature favors.
    """
    import numpy as np
    from sklearn.inspection import permutation_importance

    # Repeated shuffles estimate each feature's impact on held-out predictions.
    importance = permutation_importance(
        model, np.asarray(x_test), y_test, scoring="balanced_accuracy",
        n_repeats=5, random_state=42,
    )
    ranked_features = sorted(
        zip(feature_names, importance.importances_mean, importance.importances_std),
        key=lambda item: item[1], reverse=True,
    )
    with ranking_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["rank", "feature", "mean_balanced_accuracy_decrease", "std_balanced_accuracy_decrease"])
        for rank, (name, mean, std) in enumerate(ranked_features, 1):
            writer.writerow([rank, name, mean, std])
    top_features = ranked_features[:80]
    print(f"Top {len(top_features)} {feature_set} features "
          "(holdout permutation importance; mean balanced-accuracy decrease):")
    for name, mean, std in top_features:
        print(f"{name}: {mean:+.6f} (std {std:.6f})")
