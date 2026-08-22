#!/usr/bin/env python3
"""Canonical 28-GoEmotions-label -> 5-column emotion-band mapping.

Single source of truth for the phase-5 verification pipeline (09/09b/09c) so
the labels shown to the verifier (submitted_scores), the nn_input preview
vector, and the labels reconstructed from the verifier's output are always
the same set - previously each of those was a separately hand-copied,
inconsistent subset.

confusion/surprise are assigned to "fear" to match FOLD_MAP in
08_build_training_dataset.py (the mapping that produces the live
guest_folded_category field), rather than inventing a fourth grouping.
Every other label's column/weight/threshold is unchanged from the pipeline's
prior (pre-consolidation) values.
"""

EMOTION_COLUMNS = ["anger", "sadness", "happiness", "fear", "neutral"]
BAND_NAMES = ["mild", "moderate", "intense"]
BAND_THRESHOLDS = {"mild": 0.01, "moderate": 0.40, "intense": 0.70}

LABEL_COLUMN = {
    "anger": "anger", "annoyance": "anger", "disgust": "anger", "disapproval": "anger",
    "sadness": "sadness", "grief": "sadness", "disappointment": "sadness",
    "remorse": "sadness", "embarrassment": "sadness",
    "joy": "happiness", "amusement": "happiness", "excitement": "happiness",
    "pride": "happiness", "relief": "happiness", "gratitude": "happiness",
    "love": "happiness", "admiration": "happiness", "caring": "happiness",
    "optimism": "happiness",
    "fear": "fear", "nervousness": "fear", "surprise": "fear", "confusion": "fear",
    "neutral": "neutral", "curiosity": "neutral", "realization": "neutral",
    "approval": "neutral", "desire": "neutral",
}

# (weight, detection_threshold) per label - raw = sigmoid_score * weight;
# label only "activates" its column if raw >= threshold.
LABEL_THRESHOLDS = {
    "anger":       (1.0, 0.08),
    "annoyance":   (1.0, 0.08),
    "disgust":     (1.0, 0.08),
    "disapproval": (0.7, 0.10),
    "sadness":         (1.0, 0.05),
    "grief":           (1.0, 0.01),   # very sensitive - grief often appears at low scores
    "disappointment":  (0.7, 0.05),
    "remorse":         (0.8, 0.05),
    "embarrassment":   (0.6, 0.05),
    "joy":         (1.0, 0.05),
    "amusement":   (0.9, 0.05),
    "excitement":  (0.9, 0.05),
    "pride":       (0.8, 0.05),
    "relief":      (0.7, 0.05),
    "gratitude":   (1.0, 0.05),   # dominant in interview thanks
    "love":        (1.0, 0.05),
    "admiration":  (0.8, 0.05),
    "caring":      (0.8, 0.05),
    "optimism":    (0.6, 0.05),
    "fear":        (1.0, 0.05),
    "nervousness": (0.9, 0.05),
    "surprise":    (0.3, 0.05),
    "confusion":   (1.0, 0.05),
    "neutral":     (1.0, 0.02),
    "curiosity":   (0.7, 0.03),
    "realization": (0.6, 0.03),
    "approval":    (0.4, 0.05),
    "desire":      (0.3, 0.05),
}

LABEL_WEIGHT = {k: w for k, (w, _t) in LABEL_THRESHOLDS.items()}
LABEL_DETECT_THRESHOLD = {k: t for k, (_w, t) in LABEL_THRESHOLDS.items()}

assert set(LABEL_COLUMN) == set(LABEL_THRESHOLDS), "LABEL_COLUMN/LABEL_THRESHOLDS label sets diverged"
assert len(LABEL_COLUMN) == 28, f"expected 28 GoEmotions labels, got {len(LABEL_COLUMN)}"
