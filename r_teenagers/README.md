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

The default input is the cleaned JSON Lines dataset in this directory. The
default CSV and PNG are written in the current directory and overwritten if
they exist. The transformer model downloads on first use; inference runs
locally. For a small first run, add `--limit 100`; sampled authors may have
fewer comments than in the full dataset. Use `--no-visualize` to skip model
training and plotting, or `--batch-size` to adjust GPU memory use.
