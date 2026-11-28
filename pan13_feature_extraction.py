import glob
import os
import random
import re
import warnings
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import spacy
from bs4 import BeautifulSoup
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, classification_report, confusion_matrix
import lightgbm as lgb

# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================
ENV_MODE = "local"  # Switch to "server" on the school GPU machine

DATA_DIR = "PAN13 Author Profiling\\pan13-author-profiling-training-corpus-2013-01-09\\pan13-author-profiling-training-corpus-2013-01-09\\en"
TEST_CORPUS = "PAN13 Author Profiling\\pan13-author-profiling-test-corpus2-2013-04-29\\pan13-author-profiling-test-corpus2-2013-04-29"
TEST_DATA_DIR = os.path.join(TEST_CORPUS, "en")
TEST_TRUTH = os.path.join(TEST_CORPUS, "truth-en.txt")
CONFIG = {
    "local": {
        "max_per_class": 1800,      # Cap each class across both corpora
        "min_posts": 2,             # Require at least two usable conversations
        "spacy_n_process": 1,
        "spacy_batch_size": 2048,
        "use_gpu": False,
        "use_transformer": False,
        "lgb_n_jobs": 16,
    },
    "server": {
        "max_per_class": None,      # Full dataset
        "min_posts": 2,
        "spacy_n_process": 1,
        "spacy_batch_size": 2048,
        "use_gpu": True,
        "use_transformer": False,
        "lgb_n_jobs": 16,
    }
}[ENV_MODE]

OUTPUT_FEATURES = (
    f"pan13_features_combined_v2_{ENV_MODE}_minposts{CONFIG['min_posts']}"
    f"_maxclass{CONFIG['max_per_class']}.parquet"
)

# ==========================================
# 2. CLOSED-CLASS LEXICONS (TIME-INVARIANT)
# ==========================================
FIRST_SG = {"i", "me", "my", "mine", "myself"}
FIRST_PL = {"we", "us", "our", "ours", "ourselves"}
SECOND_P = {"you", "your", "yours", "yourself", "yourselves"}
THIRD_SG = {"he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself"}
THIRD_PL = {"they", "them", "their", "theirs", "themselves"}
ABSOLUTIST = {"always", "never", "everyone", "nobody", "everything", "nothing", "forever", "all", "none"}
HEDGES = {"maybe", "probably", "guess", "honestly", "basically", "though", "somewhat", "apparently"}
INTENSIFIERS = {"so", "really", "literally", "super", "very", "extremely", "totally"}
NEGATION = {"not", "n't", "no", "never", "nothing", "nah", "nope"}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMOTICON_RE = re.compile(r"[:;=8][\-o\*\']?[\)\]\(\[dDpP/\:\}\{@\|\\]|<3|\bXD+\b", re.IGNORECASE)

def clean_era_noise(text: str) -> str:
    """Strip HTML, URLs, and 2013 emoticons so the model relies on structure & affect."""
    text = BeautifulSoup(text, "html.parser").get_text(" ", strip=True)
    text = URL_RE.sub(" ", text)
    text = EMOTICON_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()

# ==========================================
# 3. LOAD PAN13 JANUARY XML FILES
# ==========================================
def load_authors(folder_path: str, max_per_class=None, min_posts=3, truth_path=None, additional_corpora=()):
    if max_per_class is not None and max_per_class < 1:
        raise ValueError("max_per_class must be positive or None")
    if min_posts < 1:
        raise ValueError("min_posts must be positive")
    by_class = {1: [], 0: []}
    seen_ids = set()
    for corpus_folder, corpus_truth in ((folder_path, truth_path), *additional_corpora):
        files = sorted(glob.glob(os.path.join(corpus_folder, "*_en_*.xml")))
        if not files:
            raise FileNotFoundError(f"No English author XML files found in {corpus_folder}")
        truth = None
        if corpus_truth is not None:
            truth = {}
            with open(corpus_truth, encoding="utf-8") as f:
                for line_number, line in enumerate(f, 1):
                    parts = line.strip().split(":::")
                    if len(parts) not in (3, 4) or not parts[0] or parts[2] not in {"10s", "20s", "30s"}:
                        raise ValueError(f"Invalid truth entry at {corpus_truth}:{line_number}")
                    author_id, gender, age_group = parts[:3]
                    if author_id in truth and truth[author_id] != (gender, age_group):
                        raise ValueError(f"Conflicting truth entries for author {author_id} in {corpus_truth}")
                    truth[author_id] = (gender, age_group)

        for fp in files:
            parts = os.path.basename(fp).replace(".xml", "").split("_")
            if len(parts) >= 4 and parts[1] == "en":
                author_id = parts[0]
                if author_id in seen_ids:
                    raise ValueError(f"Duplicate author ID {author_id} in combined corpora.")
                seen_ids.add(author_id)
                if truth is not None:
                    if author_id not in truth:
                        raise ValueError(f"No truth entry for author {author_id} in {fp}")
                    age_group = truth[author_id][1]
                else:
                    age_group = parts[2]
                    if age_group not in {"10s", "20s", "30s"}:
                        raise ValueError(f"Unknown age group {age_group!r} in {fp}; use labeled training data.")
                label = 1 if age_group == "10s" else 0
                by_class[label].append((fp, author_id, age_group, label))

    rng = random.Random(42)
    for label in (0, 1):
        rng.shuffle(by_class[label])

    authors = []
    parse_errors = 0
    for label in (1, 0):
        count = 0
        for fp, author_id, age_group, lbl in tqdm(by_class[label], desc=f"Loading class {label}"):
            if max_per_class is not None and count >= max_per_class:
                break
            try:
                tree = ET.parse(fp)
                posts = [clean_era_noise(d.text) for d in tree.findall(".//conversation") if d.text]
                posts = [p for p in posts if len(p.split()) >= 2]  # Drop empty/1-word posts
                if len(posts) >= min_posts:
                    authors.append({
                        "author_id": author_id,
                        "age_group": age_group,
                        "under_18": lbl,
                        "posts": posts[:30],  # Cap at 30 recent posts per author for speed
                    })
                    count += 1
            except ET.ParseError:
                parse_errors += 1
    if parse_errors:
        warnings.warn(f"Skipped {parse_errors} author XML files that could not be parsed.", stacklevel=2)
    if not authors:
        raise ValueError(f"No authors with enough nonempty conversations found in {folder_path}")
    return authors

# ==========================================
# 4. OPTIONAL GPU TRANSFORMER EMOTION SCORER
# ==========================================
def score_transformer_emotions(all_posts: list[str], batch_size: int = 128) -> np.ndarray:
    """Runs GoEmotions on GPU and returns (N_posts, 28) probability matrix."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    model_name = "SamLowe/roberta-base-go_emotions"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).cuda().eval()

    probs_list = []
    with torch.no_grad():
        for i in tqdm(range(0, len(all_posts), batch_size), desc="GPU GoEmotions"):
            batch = all_posts[i : i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            logits = model(**enc).logits
            probs = torch.sigmoid(logits).cpu().numpy()
            probs_list.append(probs)
    return np.vstack(probs_list)

# ==========================================
# 5. TIME-INVARIANT FEATURE EXTRACTION
# ==========================================
def extract_author_features(authors: list[dict]) -> pd.DataFrame:
    if CONFIG["use_gpu"]:
        spacy.prefer_gpu()
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    vader = SentimentIntensityAnalyzer()

    # Flatten all posts for vectorized batch processing
    flat_posts = []
    author_slices = []
    idx = 0
    for a in authors:
        n = len(a["posts"])
        flat_posts.extend(a["posts"])
        author_slices.append((idx, idx + n))
        idx += n

    # Optional GPU transformer emotion probabilities
    emo_matrix = score_transformer_emotions(flat_posts) if CONFIG["use_transformer"] else None

    # Batch spaCy POS + sentence parsing
    docs = tqdm(
        nlp.pipe(flat_posts, batch_size=CONFIG["spacy_batch_size"], n_process=CONFIG["spacy_n_process"]),
        total=len(flat_posts),
        desc="spaCy Syntactic/POS"
    )

    # Extract per-post structural & affective metrics
    post_metrics = []
    for post_text, doc in zip(flat_posts, docs):
        words = [t for t in doc if t.is_alpha]
        n_words = max(1, len(words))
        lower_words = [t.text.lower() for t in words]
        sents = list(doc.sents)
        n_sents = max(1, len(sents))

        vs = vader.polarity_scores(post_text)
        pos_counts = doc.count_by(spacy.attrs.POS)

        post_metrics.append({
            "word_count": len(words),
            "avg_word_len": np.mean([len(w) for w in lower_words]) if lower_words else 0.0,
            "avg_sent_len": len(words) / n_sents,
            "ttr": len(set(lower_words)) / n_words,
            # Punctuation & paralinguistics (per 100 words)
            "excl_rate": post_text.count("!") * 100.0 / n_words,
            "quest_rate": post_text.count("?") * 100.0 / n_words,
            "comma_per_sent": post_text.count(",") / n_sents,
            "multi_punct": len(re.findall(r"[!?]{2,}", post_text)) * 100.0 / n_words,
            "caps_word_rate": sum(1 for t in words if len(t.text) > 1 and t.text.isupper()) * 100.0 / n_words,
            # Closed-class function words (per 100 words)
            "first_sg_rate": sum(1 for w in lower_words if w in FIRST_SG) * 100.0 / n_words,
            "first_pl_rate": sum(1 for w in lower_words if w in FIRST_PL) * 100.0 / n_words,
            "second_p_rate": sum(1 for w in lower_words if w in SECOND_P) * 100.0 / n_words,
            "third_sg_rate": sum(1 for w in lower_words if w in THIRD_SG) * 100.0 / n_words,
            "third_pl_rate": sum(1 for w in lower_words if w in THIRD_PL) * 100.0 / n_words,
            "absolutist_rate": sum(1 for w in lower_words if w in ABSOLUTIST) * 100.0 / n_words,
            "hedge_rate": sum(1 for w in lower_words if w in HEDGES) * 100.0 / n_words,
            "intensifier_rate": sum(1 for w in lower_words if w in INTENSIFIERS) * 100.0 / n_words,
            "negation_rate": sum(1 for w in lower_words if w in NEGATION) * 100.0 / n_words,
            # Universal POS ratios
            "pos_pron": pos_counts.get(spacy.parts_of_speech.PRON, 0) / n_words,
            "pos_noun": pos_counts.get(spacy.parts_of_speech.NOUN, 0) / n_words,
            "pos_adj": pos_counts.get(spacy.parts_of_speech.ADJ, 0) / n_words,
            "pos_adv": pos_counts.get(spacy.parts_of_speech.ADV, 0) / n_words,
            "pos_intj": pos_counts.get(spacy.parts_of_speech.INTJ, 0) / n_words,
            "pos_sconj": pos_counts.get(spacy.parts_of_speech.SCONJ, 0) / n_words,
            "pos_cconj": pos_counts.get(spacy.parts_of_speech.CCONJ, 0) / n_words,
            # VADER affect
            "vader_compound": vs["compound"],
            "vader_pos": vs["pos"],
            "vader_neg": vs["neg"],
        })

    post_df = pd.DataFrame(post_metrics)

    # Aggregate post-level metrics to author-level (Mean + Volatility Std)
    feature_cols = list(post_df.columns)
    author_rows = []
    for a, (start, end) in zip(authors, author_slices):
        sub = post_df.iloc[start:end]
        row = {
            "author_id": a["author_id"],
            "age_group": a["age_group"],
            "under_18": a["under_18"],
            "num_posts": end - start,
        }
        for col in feature_cols:
            row[f"{col}_mean"] = sub[col].mean()
            row[f"{col}_std"] = sub[col].std(ddof=0) if (end - start) > 1 else 0.0

        if emo_matrix is not None:
            emo_sub = emo_matrix[start:end]
            emo_means = emo_sub.mean(axis=0)
            emo_stds = emo_sub.std(axis=0) if (end - start) > 1 else np.zeros(emo_sub.shape[1])
            for j in range(emo_sub.shape[1]):
                row[f"goemo_{j}_mean"] = emo_means[j]
                row[f"goemo_{j}_std"] = emo_stds[j]

        author_rows.append(row)

    return pd.DataFrame(author_rows)

# ==========================================
# 6. TRAIN & EVALUATE LIGHTGBM (Z-SCORED)
# ==========================================
def train_and_evaluate(df: pd.DataFrame):
    meta_cols = ["author_id", "age_group", "under_18"]
    missing_cols = set(meta_cols) - set(df.columns)
    if df.empty or missing_cols:
        raise ValueError(f"Feature data is empty or missing required columns: {sorted(missing_cols)}")
    if not df["age_group"].isin(["10s", "20s", "30s"]).all() or not (
        df["under_18"] == (df["age_group"] == "10s").astype(int)
    ).all():
        raise ValueError("Feature data contains invalid age groups or under_18 labels.")
    class_counts = df["under_18"].value_counts()
    if len(class_counts) != 2 or class_counts.min() < 5:
        raise ValueError("Five-fold evaluation requires at least 5 authors in each age group (10s and 20s/30s).")
    feat_cols = [c for c in df.columns if c not in meta_cols]

    X = df[feat_cols].fillna(0.0).values
    y = df["under_18"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(df))
    importances = np.zeros(len(feat_cols))

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        rng = np.random.default_rng(42 + fold)
        class_indices = [tr_idx[y[tr_idx] == label] for label in (0, 1)]
        minority_count = min(len(indices) for indices in class_indices)
        sampled_indices = [
            rng.choice(indices, size=min(len(indices), 2 * minority_count), replace=False)
            for indices in class_indices
        ]
        tr_idx = np.sort(np.concatenate(sampled_indices))
        print(
            f"Fold {fold} training counts after undersampling: "
            f"18+ = {np.sum(y[tr_idx] == 0)}, Under-18 = {np.sum(y[tr_idx] == 1)}"
        )
        # Domain-specific Z-score scaling (critical for future PAN13 -> Reddit transfer)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_va = scaler.transform(X[va_idx])

        model = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.02,
            num_leaves=15,           # Shallower trees prevent overfitting on small minor counts
            min_child_samples=10,    # Allows smaller leaf groups for rare Under-18 patterns
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=CONFIG["lgb_n_jobs"],
            random_state=42 + fold,
            verbose=-1,
        )
        model.fit(
            X_tr, y[tr_idx],
            eval_X=X_va,
            eval_y=y[va_idx],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_preds[va_idx] = model.predict_proba(X_va)[:, 1]
        importances += model.feature_importances_ / skf.n_splits

    print(f"\n=== Results ({ENV_MODE.upper()} | {len(df)} authors) ===")
    print(f"Class counts: 18+ = {class_counts.get(0, 0)}, Under-18 = {class_counts.get(1, 0)}")
    print(f"ROC-AUC: {roc_auc_score(y, oof_preds):.4f}")
    print(f"PR-AUC:  {average_precision_score(y, oof_preds):.4f}")
    print(f"PR-AUC baseline (Under-18 prevalence): {np.mean(y):.4f}")
    predictions = (oof_preds >= 0.33).astype(int)
    print(f"Balanced accuracy at 0.33: {balanced_accuracy_score(y, predictions):.4f}")
    print("Confusion matrix (rows: actual, columns: predicted; order: 18+, Under-18):")
    print(confusion_matrix(y, predictions, labels=[0, 1]))
    print(classification_report(y, predictions, target_names=["18+", "Under-18"]))

    top_feats = pd.Series(importances, index=feat_cols).sort_values(ascending=False).head(15)
    print("Top 15 Time-Invariant Features:")
    print(top_feats.to_string())

if __name__ == "__main__":
    df_features = None
    if os.path.exists(OUTPUT_FEATURES):
        print(f"Loading cached features from {OUTPUT_FEATURES}...")
        print("Sampling and extraction settings apply only when the cache is rebuilt.")
        df_features = pd.read_parquet(OUTPUT_FEATURES)
        if df_features.empty:
            print("Cached features are empty; extracting features from labeled training data.")
            df_features = None
    if df_features is None:
        authors = load_authors(
            DATA_DIR, max_per_class=CONFIG["max_per_class"], min_posts=CONFIG["min_posts"],
            additional_corpora=((TEST_DATA_DIR, TEST_TRUTH),),
        )
        print(f"Loaded {len(authors)} authors from the combined corpora for cross-validation.")
        df_features = extract_author_features(authors)
        df_features.to_parquet(OUTPUT_FEATURES, index=False)

    train_and_evaluate(df_features)