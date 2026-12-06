"""Shared per-comment features for PAN13 and Reddit author profiling."""

import re

import numpy as np
import spacy


# Lowercase lexicons are counted against alphabetic spaCy tokens.
FIRST_SG = {"i", "me", "my", "mine", "myself"}
FIRST_PL = {"we", "us", "our", "ours", "ourselves"}
SECOND_P = {"you", "your", "yours", "yourself", "yourselves"}
THIRD_SG = {"he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself"}
THIRD_PL = {"they", "them", "their", "theirs", "themselves"}
ABSOLUTIST = {"always", "never", "everyone", "nobody", "everything", "nothing", "forever", "all", "none", "constantly", "ever"}
HEDGES = {"maybe", "probably", "guess", "honestly", "basically", "somewhat", "apparently", "kinda", "sorta", "kind of", "sort of", "can", "might", "tend to", "could"}
INTENSIFIERS = {"so", "really", "literally", "super", "very", "extremely", "totally", "incredibly", "utterly", "absolutely", "completely"}
NEGATION = {"not", "n't", "no", "never", "nothing", "nah", "nope", "cannot", "neither", "without"}
ACRONYMS = {"lol", "omg", "idk", "btw", "fyi", "wtf", "smh", "lmao", "rofl", "tbh", "bc", "ikr", "ig"}
SWEARS = {"damn", "shit", "fuck", "bitch", "ass", "hell", "bastard", "dick", "piss"}

def extract_post_features(post_text, doc, vader):
    """Return one post's structural, lexical, POS, and VADER features.

    The caller supplies the original text, its spaCy Doc, and a VADER analyzer.
    """
    words = [token for token in doc if token.is_alpha]
    # Keep empty or punctuation-only posts finite without changing word_count.
    n_words = max(1, len(words))
    lower_words = [token.text.lower() for token in words]
    n_sents = max(1, len(list(doc.sents)))
    scores = vader.polarity_scores(post_text)
    pos_counts = doc.count_by(spacy.attrs.POS)

    return {
        "word_count": len(words),
        "avg_word_len": np.mean([len(word) for word in lower_words]) if lower_words else 0.0,
        "avg_sent_len": len(words) / n_sents,
        # TTR is the proportion of distinct lowercase alphabetic words.
        "ttr": len(set(lower_words)) / n_words,
        # Punctuation is normalized per sentence or per 100 alphabetic words.
        "period_per_sent": post_text.count(".") / n_sents,
        "excl_rate": post_text.count("!") * 100.0 / n_words,
        "quest_rate": post_text.count("?") * 100.0 / n_words,
        "comma_per_sent": post_text.count(",") / n_sents,
        "ellipsis_rate": post_text.count("...") * 100.0 / n_words,
        "colon_per_sent": post_text.count(":") / n_sents,
        "semicolon_per_sent": post_text.count(";") / n_sents,
        "dash_per_sent": post_text.count("-") / n_sents,
        "quote_per_sent": post_text.count('"') / n_sents,
        "multi_punct": len(re.findall(r"[!?]{2,}", post_text)) * 100.0 / n_words,
        "caps_word_rate": sum(1 for token in words if len(token.text) > 1 and token.text.isupper()) * 100.0 / n_words,
        # Lexicon rates are occurrences per 100 alphabetic words.
        "first_sg_rate": sum(1 for word in lower_words if word in FIRST_SG) * 100.0 / n_words,
        "first_pl_rate": sum(1 for word in lower_words if word in FIRST_PL) * 100.0 / n_words,
        "second_p_rate": sum(1 for word in lower_words if word in SECOND_P) * 100.0 / n_words,
        "third_sg_rate": sum(1 for word in lower_words if word in THIRD_SG) * 100.0 / n_words,
        "third_pl_rate": sum(1 for word in lower_words if word in THIRD_PL) * 100.0 / n_words,
        "absolutist_rate": sum(1 for word in lower_words if word in ABSOLUTIST) * 100.0 / n_words,
        "hedge_rate": sum(1 for word in lower_words if word in HEDGES) * 100.0 / n_words,
        "intensifier_rate": sum(1 for word in lower_words if word in INTENSIFIERS) * 100.0 / n_words,
        "negation_rate": sum(1 for word in lower_words if word in NEGATION) * 100.0 / n_words,
        "acronym_rate": sum(1 for word in lower_words if word in ACRONYMS) * 100.0 / n_words,
        "swear_rate": sum(1 for word in lower_words if word in SWEARS) * 100.0 / n_words,
        # spaCy POS counts cover the full Doc; the denominator is alphabetic words.
        "pos_pron": pos_counts.get(spacy.parts_of_speech.PRON, 0) / n_words,
        "pos_noun": pos_counts.get(spacy.parts_of_speech.NOUN, 0) / n_words,
        "pos_adj": pos_counts.get(spacy.parts_of_speech.ADJ, 0) / n_words,
        "pos_adv": pos_counts.get(spacy.parts_of_speech.ADV, 0) / n_words,
        "pos_intj": pos_counts.get(spacy.parts_of_speech.INTJ, 0) / n_words,
        "pos_sconj": pos_counts.get(spacy.parts_of_speech.SCONJ, 0) / n_words,
        "pos_cconj": pos_counts.get(spacy.parts_of_speech.CCONJ, 0) / n_words,
        # VADER scores describe the entire post, rather than individual tokens.
        "vader_compound": scores["compound"],
        "vader_pos": scores["pos"],
        "vader_neg": scores["neg"],
    }
