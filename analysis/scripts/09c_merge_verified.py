#!/usr/bin/env python3
"""
Phase 09c: Merge MiniMax-verified emotion scores into the training dataset.

Reads:
  - analysis/data/freshair_training_dataset.jsonl    (original dataset with 28-dim GoEmotions vectors)
  - analysis/data/verified_transcripts/*.jsonl        (MiniMax-verified per-turn records)

Writes:
  - analysis/data/freshair_training_verified.jsonl   (merged dataset with verified corrections)

What gets replaced per turn:
  - guest_emotion_vector:     replaced with vector derived from verified_scores
  - guest_folded_category:   recomputed from verified 28-dim vector
  - guest_folded_onehot:     recomputed from folded category
  - guest_valence:           recomputed from verified 28-dim vector
  - guest_polarity:          recomputed from folded category

The original 28-dim vector is preserved as guest_emotion_vector_original
and a verified_emotion_vector field is added with the MiniMax-corrected version.

All other fields (meta, Y_interviewer, Y_interviewee, prev_gross, etc.)
pass through unchanged.

Usage:
  python3 09c_merge_verified.py          # full merge
  VERIFY_LIMIT=10 python3 09c_merge_verified.py   # smoke test
"""

import importlib.util
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent.resolve()
PROJ_DIR   = SCRIPT_DIR.parent.parent
DATA_DIR   = PROJ_DIR / "analysis" / "data"

SRC_DATASET   = DATA_DIR / "freshair_training_dataset.jsonl"
VERIFIED_DIR  = DATA_DIR / "verified_transcripts"
OUT_DATASET   = DATA_DIR / "freshair_training_verified.jsonl"

# ── Load the 28-label GoEmotions ordering from 08_build_training_dataset.py ─────
sys.path.insert(0, str(SCRIPT_DIR))
_spec = importlib.util.spec_from_file_location(
    "ds08", str(SCRIPT_DIR / "08_build_training_dataset.py")
)
_ds_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ds_mod)

GOEMOTIONS_28 = _ds_mod.GOEMOTIONS_28
FOLD_MAP      = _ds_mod.FOLD_MAP
FOLD_CATS     = _ds_mod.FOLD_CATS

# ── Emotion band → 28-dim vector (inverse of compute_emotion_bands) ──────────
# Verified_scores: {column: {band: score}}  e.g. {"anger": {"mild": 0.1}}
# Reconstruct by distributing each column's band score across the labels that
# feed that column - EMO_LABEL_MAP/LABEL_WEIGHTS must be the exact same set
# 09_build_verify_transcripts.py used to build submitted_scores in the first
# place, or labels silently become unrecoverable after verification. Both
# scripts import the same table from emotion_bands.py so this can't drift.
_spec_eb = importlib.util.spec_from_file_location(
    "emotion_bands", str(SCRIPT_DIR / "emotion_bands.py")
)
_eb_mod = importlib.util.module_from_spec(_spec_eb)
_spec_eb.loader.exec_module(_eb_mod)

COL_BAND_THRESHOLDS = {col: dict(_eb_mod.BAND_THRESHOLDS) for col in _eb_mod.EMOTION_COLUMNS}

EMO_LABEL_MAP: Dict[str, List[str]] = {col: [] for col in _eb_mod.EMOTION_COLUMNS}
for label, col in _eb_mod.LABEL_COLUMN.items():
    EMO_LABEL_MAP[col].append(label)

LABEL_WEIGHTS = {
    col: {label: 1.0 for label in labels} for col, labels in EMO_LABEL_MAP.items()
}


def band_score_to_28dim(verified_scores: dict) -> List[float]:
    """
    Convert verified 5-column × 3-band scores → 28-dim GoEmotions vector.
    
    For each column (anger/sadness/happiness/fear/neutral):
      - Check which bands are active (score > 0)
      - For each active band, distribute the band score equally among all labels
        in that column (using LABEL_WEIGHTS for relative contribution)
      - This reconstructs the 28-dim vector from the MiniMax-verified band scores
    
    Returns: 28-element list of floats in GoEmotions_28 order, clipped to [0,1].
    """
    vector = [0.0] * 28
    
    for col, labels in EMO_LABEL_MAP.items():
        col_scores = verified_scores.get(col, {})
        if not isinstance(col_scores, dict):
            col_scores = {}
        
        # Count active bands for this column
        active_labels = []
        for label in labels:
            for band, threshold in [
                ("mild", 0.01), ("moderate", 0.40), ("intense", 0.70)
            ]:
                band_val = col_scores.get(band, 0.0)
                if band_val >= threshold:
                    active_labels.append(label)
                    break  # label belongs to the highest active band
        
        if not active_labels:
            continue
        
        # Distribute band scores to active labels
        for label in active_labels:
            # Find the highest active band for this label
            band_val = 0.0
            for band, threshold in [
                ("intense", 0.70), ("moderate", 0.40), ("mild", 0.01)
            ]:
                if col_scores.get(band, 0.0) >= threshold:
                    band_val = col_scores.get(band, 0.0)
                    break
            
            # Equal split among active labels in this column
            share = band_val / len(active_labels)
            if label in EMO_LABEL_MAP[col]:
                idx = GOEMOTIONS_28.index(label)
                vector[idx] = min(1.0, vector[idx] + share)
    
    return [round(max(0.0, min(1.0, v)), 4) for v in vector]


def recompute_folded_category(emo28_vec: List[float]) -> tuple[str, List[int]]:
    """Compute fold category and one-hot from 28-dim vector."""
    label_scores = dict(zip(GOEMOTIONS_28, emo28_vec))
    cat_scores = {}
    for cat, labels in FOLD_MAP.items():
        cat_scores[cat] = sum(label_scores.get(l, 0.0) for l in labels)
    best_cat = max(cat_scores, key=cat_scores.get)
    onehot = [1 if c == best_cat else 0 for c in FOLD_CATS]
    return best_cat, onehot


def recompute_valence(emo28_vec: List[float]) -> float:
    """Compute valence from 28-dim vector (positive - negative) / (positive + negative + 1)."""
    pos_labels = {"joy", "excitement", "amusement", "optimism", "approval",
                  "admiration", "gratitude", "love", "pride", "relief"}
    neg_labels = {"anger", "annoyance", "disapproval", "grief", "disappointment",
                 "sadness", "fear", "nervousness", "embarrassment"}
    
    pos = sum(emo28_vec[GOEMOTIONS_28.index(l)] for l in pos_labels if l in GOEMOTIONS_28)
    neg = sum(emo28_vec[GOEMOTIONS_28.index(l)] for l in neg_labels if l in GOEMOTIONS_28)
    return round(max(0.0, min(1.0, (pos - neg) / (pos + neg + 1))), 4)


def recompute_polarity(folded_cat: str) -> str:
    """Map fold category to polarity string."""
    POLARITY_MAP = {
        "engaged": "positive", "warmth": "positive", "joy": "positive",
        "sadness": "negative", "anger": "negative", "fear": "negative",
        "neutral": "neutral",
    }
    return POLARITY_MAP.get(folded_cat, "neutral")


# ── Build lookup: episode_id → {transcript_id: verified_record} ───────────────
def load_verified_lookup(limit: Optional[int] = None) -> Dict[str, dict]:
    """
    Load all verified_transcripts/*.jsonl into a flat lookup.
    Returns: {transcript_id: verified_record}  e.g. {"nx-s1-5876197_2": {...}}
    """
    verified_dir = Path(VERIFIED_DIR)
    if not verified_dir.exists():
        print(f"WARNING: {verified_dir} not found — no corrections will be applied")
        return {}

    lookup: Dict[str, dict] = {}
    episode_files = sorted(verified_dir.glob("*.jsonl"))
    if limit:
        episode_files = episode_files[:limit]

    for ep_file in episode_files:
        for line in ep_file.read_text().splitlines():
            rec = json.loads(line)
            tid = rec.get("transcript_id")
            if tid:
                lookup[tid] = rec

    return lookup


# ── Merge one training sample ─────────────────────────────────────────────────
def merge_sample(sample: dict, verified_lookup: Dict[str, dict]) -> dict:
    """
    Apply verified corrections to one training dataset sample.
    
    The training sample's key is: {meta.episode_id}_{meta.run_index}
    We look up the matching verified record and replace emotion fields.
    """
    meta = sample.get("meta", {})
    episode_id = meta.get("episode_id", "")
    run_index   = meta.get("run_index")
    
    if episode_id and run_index is not None:
        transcript_id = f"{episode_id}_{run_index}"
    else:
        transcript_id = None

    is_verified = False
    orig_vector = sample.get("X", {}).get("guest_emotion_vector", [])
    
    # Try to find verified record
    verified_rec = None
    if transcript_id and transcript_id in verified_lookup:
        verified_rec = verified_lookup[transcript_id]
        vs = verified_rec.get("verified_scores", {})
        if vs:
            is_verified = True

    # Build the merged sample (deep copy of original)
    merged = json.loads(json.dumps(sample))  # deep copy
    
    if not is_verified:
        merged["_verified"] = False
        return merged

    # Apply verified corrections
    verified_vec = band_score_to_28dim(vs)
    folded_cat, folded_onehot = recompute_folded_category(verified_vec)
    valence   = recompute_valence(verified_vec)
    polarity  = recompute_polarity(folded_cat)
    adjustments = verified_rec.get("adjustments", [])
    confidence   = verified_rec.get("confidence", "unknown")
    
    # Store original vector for audit
    if "X" not in merged:
        merged["X"] = {}
    merged["X"]["_guest_emotion_vector_original"] = orig_vector
    merged["X"]["_verified"] = True
    merged["X"]["_adjustments"] = adjustments
    merged["X"]["_confidence"] = confidence
    
    # Replace emotion fields with verified versions
    merged["X"]["guest_emotion_vector"]  = verified_vec
    merged["X"]["guest_folded_category"] = folded_cat
    merged["X"]["guest_folded_onehot"]   = folded_onehot
    merged["X"]["guest_valence"]         = valence
    merged["X"]["guest_polarity"]        = polarity
    merged["_verified"] = True
    
    return merged


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    limit_env = os.environ.get("VERIFY_LIMIT", "")
    limit: Optional[int] = int(limit_env) if limit_env.isdigit() else None

    print(f"Loading verified records from {VERIFIED_DIR} …")
    verified_lookup = load_verified_lookup(limit=limit)
    print(f"  → {len(verified_lookup)} verified records loaded")

    src_count = sum(1 for _ in open(SRC_DATASET))
    print(f"Merging into {SRC_DATASET} ({src_count:,} samples) …")

    total = 0
    verified_count = 0
    unchanged_count = 0

    with open(OUT_DATASET, "w") as fout:
        for line_idx, line in enumerate(open(SRC_DATASET)):
            if limit and line_idx >= limit:
                break
            sample = json.loads(line)
            merged = merge_sample(sample, verified_lookup)
            fout.write(json.dumps(merged) + "\n")
            total += 1
            if merged.get("_verified"):
                verified_count += 1
            else:
                unchanged_count += 1

            if total % 5000 == 0:
                print(f"  → {total:,} samples processed, {verified_count:,} verified …")

    print(f"\nDone. {total:,} samples — {verified_count:,} verified, {unchanged_count:,} unchanged")
    print(f"Output: {OUT_DATASET}")
    print(f"Size:   {OUT_DATASET.stat() if OUT_DATASET.exists() else 'N/A'}")


if __name__ == "__main__":
    main()
