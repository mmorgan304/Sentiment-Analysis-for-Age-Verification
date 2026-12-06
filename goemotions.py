"""Shared GoEmotions inference for PAN13 and Reddit feature extraction."""

import numpy as np
from tqdm import tqdm


def score_transformer_emotions(all_posts: list[str], batch_size: int = 128, device: str = "cuda") -> np.ndarray:
    """Return a (posts, 28) matrix of independent GoEmotions sigmoid scores."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    model_name = "SamLowe/roberta-base-go_emotions"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()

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
