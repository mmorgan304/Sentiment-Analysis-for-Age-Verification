# Running GoEmotions

Run these commands from the repository root, not from this directory. The
module invocation makes the shared feature and emotion imports available.
Commit and push local changes before pulling them on the server.

Create and activate a Python environment, then install a CUDA-enabled PyTorch
build using the instructions for the server at https://pytorch.org/get-started/locally/.
Install the remaining dependencies and the spaCy English model:

```text
python -m pip install numpy spacy vaderSentiment scikit-learn matplotlib tqdm transformers
python -m spacy download en_core_web_sm
python -c "import torch; print(torch.cuda.is_available())"
```

The last command should print `True`. To require the GPU and fail rather than
silently use the CPU, run:

```text
python -m r_teenagers.r_teens_goemotions_features --device cuda
```

For the same classifier using **only** GoEmotions features, run:

```text
python -m r_teenagers.r_teens_goemotions_only --device cuda
```

The emotion-only version does not run spaCy or VADER and writes separate
`r_teens_goemotions_only_features.csv` and `.png` outputs. Compare runs using
the same input and limit; both use the same author split and classifier.
Reddit GoEmotions columns use emotion names (for example,
`goemo_admiration_mean`) instead of numeric indices; existing CSVs keep their
old names until regenerated. PAN13's cached features still use numeric indices.
For the time-invariant/VADER baseline, run
`python -m r_teenagers.r_teens_vader_features` from the repository root.
All Reddit variants default to class-weighted logistic regression with
standardized features and the same 80/20 author holdout. Add
`--classifier naive-bayes` to any of the three commands to use Gaussian Naive
Bayes instead. For example:

```text
python -m r_teenagers.r_teens_vader_features --classifier naive-bayes
python -m r_teenagers.r_teens_goemotions_only --device cuda --classifier naive-bayes
```

Gaussian Naive Bayes assumes features are conditionally independent and
normally distributed within each class. It uses equal class priors and the same
training-only standardization and author split as logistic regression. Its
scores, like the logistic scores, should not be treated as calibrated
probabilities. The default Naive Bayes plot and ranking filenames include
`_naive_bayes`, so they do not overwrite the logistic outputs. The author
feature CSV is shared and is overwritten on each run; a custom `--visualize`
path is also overwritten.

Unlike the PAN13 workflow, the Reddit classifiers do not use a validation set
for threshold selection. Logistic-regression features are ranked
by the magnitude of their standardized coefficients; positive coefficients
favor under-18 flair. Each classifier run also writes the complete ranking to
`<feature CSV stem>_feature_importance.csv`, with rank, feature name, signed
coefficient, and absolute coefficient. The console still shows the top 80.
These coefficients describe the fitted model, not causation. GoEmotions inference
uses the chosen device; both classifiers train on the CPU.

For Naive Bayes, the ranking CSV reports the mean and standard deviation of the
decrease in held-out balanced accuracy when each feature is shuffled five times.
Higher means indicate greater importance; negative means can occur. These
permutation results are exploratory, can be unstable for correlated features,
and do not indicate which flair group a feature favors. Since they use the
holdout, do not use them for feature selection while treating the same holdout
score as an unbiased final evaluation.

## Fine-tuning RoBERTa on text

For a separate raw-text baseline, run from the repository root:

```text
python -m r_teenagers.r_teens_roberta --device cuda
```

This downloads `FacebookAI/roberta-base` on first use and fine-tunes it locally;
comment text is not sent to the model provider. CUDA-enabled PyTorch and
`transformers` are required. The defaults are three epochs, batch size 8, and
at most 256 tokens per comment; use `--epochs`, `--batch-size`, or
`--max-length` to change them. Use a smaller batch size if GPU memory is
insufficient. `--device cpu` is available but training may be very slow.

The script uses the same stratified 80/20 author holdout as the feature
classifiers when the input and `--limit` are the same. It reserves 20% of the
remaining training authors for validation, stratified by flair. Training samples
comments with replacement, giving each flair group equal probability and each
author within a group equal probability, regardless of comment count. Each
epoch samples as many comments as there are in the training subset.

After each epoch, the script averages comment scores per validation author and
selects the epoch with the best balanced accuracy at a 0.5 threshold, breaking
ties by validation ROC-AUC. It then evaluates that epoch once on the final
holdout, also averaging comment scores per author and using a 0.5 threshold.
Training loss, validation metrics, and the validation score range are reported
each epoch; a nearly constant range can indicate a collapsed model. The model
is kept in memory for epoch selection, but not saved to disk. The plot and held-out predictions are
written to `r_teens_roberta_predictions.png` and
`r_teens_roberta_predictions.csv` by default; existing files are overwritten.
The CSV includes author IDs.
Repeatedly using holdout results to guide experiments can bias comparisons;
use a fresh test set for a final unbiased assessment.

This model uses raw text only, not the VADER, GoEmotions, or other engineered
features. GoEmotions already uses a RoBERTa model fine-tuned for emotions; this
experiment instead fine-tunes RoBERTa for flair classification. Its results are
a text baseline, not a direct test of sentiment's contribution, and it does
not produce a comparable fixed-feature ranking. Flair is self-reported, and
model scores are not necessarily calibrated probabilities.

The default input is the cleaned JSON Lines dataset in this directory. The
default CSV and PNG are written in the current directory and overwritten if
they exist, as is the feature-importance CSV. The transformer model downloads on
first use; inference runs locally. For a small first run, add `--limit 100`;
sampled authors may have fewer comments than in the full dataset. Use `--no-visualize` to skip model
training, plotting, and ranking export, or `--batch-size` to adjust GPU memory use.
