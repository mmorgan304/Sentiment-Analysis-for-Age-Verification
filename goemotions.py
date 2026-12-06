"""Shared GoEmotions inference for PAN13 and Reddit feature extraction."""

import numpy as np
from tqdm import tqdm


# Output order from SamLowe/roberta-base-go_emotions, verified against its config.
GOEMOTIONS_LABELS = (
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude", "grief", "joy", "love",
    "nervousness", "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral",
)


def score_transformer_emotions(all_posts: list[str], batch_size: int = 128, device: str = "cuda") -> np.ndarray:
    """Return a (posts, 28) matrix of independent GoEmotions sigmoid scores."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    model_name = "SamLowe/roberta-base-go_emotions"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    labels = model.config.id2label
    if len(labels) != len(GOEMOTIONS_LABELS) or any(
        labels.get(index) != name for index, name in enumerate(GOEMOTIONS_LABELS)
    ):
        raise ValueError(f"{model_name} label mapping does not match the expected GoEmotions labels.")

    probs_list = []
    # Inference needs no gradients; truncation matches the PAN13 feature setup.
    with torch.no_grad():
        for i in tqdm(range(0, len(all_posts), batch_size), desc=f"GoEmotions ({device})"):
            batch = all_posts[i : i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            logits = model(**enc).logits
            probs = torch.sigmoid(logits).cpu().numpy()
            probs_list.append(probs)
    return np.vstack(probs_list)
