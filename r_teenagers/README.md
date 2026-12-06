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
All Reddit variants use class-weighted logistic regression with standardized
features and the same 80/20 author holdout. Unlike the PAN13 workflow, they
do not use a validation set for threshold selection. Top features are ranked
by the magnitude of their standardized coefficients; positive coefficients
favor under-18 flair. Each classifier run also writes the complete ranking to
`<feature CSV stem>_feature_importance.csv`, with rank, feature name, signed
coefficient, and absolute coefficient. The console still shows the top 80.
These coefficients describe the fitted model, not causation. GoEmotions inference
uses the chosen device; logistic regression training runs on the CPU.

The default input is the cleaned JSON Lines dataset in this directory. The
default CSV and PNG are written in the current directory and overwritten if
they exist, as is the feature-importance CSV. The transformer model downloads on
first use; inference runs locally. For a small first run, add `--limit 100`;
sampled authors may have
fewer comments than in the full dataset. Use `--no-visualize` to skip model
training, plotting, and ranking export, or `--batch-size` to adjust GPU memory use.
