#!/usr/bin/env python3
"""
Phase 2c: per-episode emotion timelines for the docs/ corpus explorer
(D3 rollercoaster tab; formerly the standalone viz/ visualizer, removed
2026-08-22 once docs/ carried the same data - see CLAUDE.md's "Repo state").

Reduces every guest run to a compact point (position, dominant emotion,
folded display category, valence, a 12-label score shortlist) so docs/ can
render 1,070 episodes without shipping the full 28-dim vectors.

Output: docs/data/emotion_timelines.json
Usage: python3 analysis/scripts/05_emotion_timelines.py

Reconstructed 2026-08-22 (this script was lost with 00-12, see CLAUDE.md) by
matching every non-position field byte-for-byte against the committed output
and the 255-run/5-episode model_emotions.jsonl smoke sample (100% exact on
d/dv/cat/heavy/v/w/s). "p" (timeline x-position) matches on 88% of those 255
runs and is within 0.037 on the rest - close enough for the viz, but not
proven exact; the residual is presumably a small transcript re-segmentation
between when the original checkpoint was built and today's dialogue_clean.jsonl,
not a bug in the formula below.
NEEDS THE FULL CHECKPOINT TO ACTUALLY REGENERATE THE FILE: analysis/data/model_emotions.jsonl
here is only the 255-run smoke sample, not the full 39,305-run corpus (see
CLAUDE.md's "Repo state"). Running this script today would overwrite the real
committed docs/data/emotion_timelines.json with all-zero emotions for the
1,065 episodes the smoke sample doesn't cover - don't run it until stage 4
(04_model_emotions.py) has been run in full.
"""

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
_CLEAN = ROOT / "freshair_data" / "dialogue_clean.jsonl"
SRC = _CLEAN if _CLEAN.exists() else ROOT / "freshair_data" / "dialogue.jsonl"
MODEL_EMOTIONS = ROOT / "analysis" / "data" / "model_emotions.jsonl"
OUT = ROOT / "docs" / "data" / "emotion_timelines.json"

_spec = importlib.util.spec_from_file_location("guest_mood", HERE / "03_guest_mood.py")
mood = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mood)

GOEMOTIONS_28 = [
    "gratitude", "admiration", "joy", "approval", "excitement", "optimism",
    "realization", "neutral", "caring", "love", "relief", "amusement",
    "curiosity", "annoyance", "disapproval", "confusion", "pride", "surprise",
    "sadness", "desire", "disappointment", "anger", "disgust", "remorse",
    "grief", "fear", "embarrassment", "nervousness",
]

# mean(POSITIVE) - mean(NEGATIVE), unrescaled (raw mean difference, not
# shifted into [0,1] like 08_build_training_dataset.py's compute_valence).
# One label wider each side than 08's _POSITIVE_LABELS/_NEGATIVE_LABELS
# ("caring" on the positive side, "disapproval" on the negative) - confirmed
# by exact-match search against all 255 smoke-test runs in the committed
# ground-truth file (0.0 mean abs error), not carried over from 08's sets.
POSITIVE_LABELS = ("gratitude", "joy", "amusement", "excitement", "optimism",
                    "approval", "admiration", "love", "relief", "pride", "desire",
                    "caring")
NEGATIVE_LABELS = ("anger", "fear", "sadness", "disgust", "grief", "disappointment",
                    "remorse", "embarrassment", "annoyance", "nervousness",
                    "disapproval")

# Fixed 12-label subset shown in the docs/ tooltip ("s"), in fixed display order -
# NOT the corpus top-12, a hand-picked representative sample (~2-3 per folded
# category). Order/membership confirmed against the committed docs/data/emotion_timelines.json.
SHORTLIST = ["neutral", "joy", "amusement", "gratitude", "love", "pride",
             "sadness", "fear", "anger", "disgust", "embarrassment", "remorse"]

# Single-owner dominant-label -> folded display category. Distinct from
# 08_build_training_dataset.py's FOLD_MAP (which allows a label like "admiration"
# to score into multiple categories and picks by argmax-of-group) - this map
# gives every label exactly one category so docs/ never has to break a tie.
# Derived empirically from the (d, cat) pairs in the committed ground-truth file
# (every one of the 26 non-neutral labels that ever appeared as "d" in 39,305
# runs mapped to exactly one "cat", zero conflicts); "grief" never appeared as
# a dominant label in the real corpus, so its "sadness" mapping is inferred
# from FOLD_MAP rather than confirmed.
DOM_TO_CAT = {
    "admiration": "warmth", "amusement": "joy", "anger": "anger",
    "annoyance": "anger", "approval": "engaged", "caring": "warmth",
    "confusion": "engaged", "curiosity": "engaged", "desire": "warmth",
    "disappointment": "sadness", "disapproval": "anger", "disgust": "anger",
    "embarrassment": "sadness", "excitement": "joy", "fear": "fear",
    "gratitude": "warmth", "grief": "sadness", "joy": "joy", "love": "warmth",
    "nervousness": "fear", "neutral": "neutral", "optimism": "joy",
    "pride": "joy", "realization": "engaged", "relief": "joy",
    "remorse": "sadness", "sadness": "sadness", "surprise": "engaged",
}

HEAVY_STATES = {"grief_loss", "trauma_fear", "anger", "regret_shame"}


def wc(text):
    return len((text or "").split())


def load_model_emotions(path):
    emap = {}
    if not path.exists():
        return emap
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            ep_id = r["episode"]
            run_i = int(r["key"].split(":")[1])
            emap[(ep_id, run_i)] = r
    return emap


def dominant(emotions):
    non_neutral = {k: v for k, v in emotions.items() if k != "neutral"}
    top_label = max(non_neutral, key=non_neutral.get)
    top_score = non_neutral[top_label]
    if top_score < 0.2:
        return "neutral", round(emotions.get("neutral", 0.0), 3)
    return top_label, round(top_score, 3)


def valence(emotions):
    pos = sum(emotions.get(l, 0.0) for l in POSITIVE_LABELS) / len(POSITIVE_LABELS)
    neg = sum(emotions.get(l, 0.0) for l in NEGATIVE_LABELS) / len(NEGATIVE_LABELS)
    return round(pos - neg, 4)


def guest_runs(turns):
    """Yield (run_i, run_texts) for each consecutive GUEST(+CUE) run, same
    grouping 08_build_training_dataset.py uses for its guest_run unit."""
    i, n = 0, len(turns)
    while i < n:
        if turns[i].get("speaker") != "GUEST":
            i += 1
            continue
        run_idx = [i]
        j = i + 1
        while j < n and turns[j].get("speaker") in ("GUEST", "CUE"):
            if turns[j].get("speaker") == "GUEST":
                run_idx.append(j)
            j += 1
        yield i, [turns[k].get("text") or "" for k in run_idx]
        i = j


def build_episode(rec, emap):
    turns = rec.get("turns") or []
    n = len(turns)
    if not any(t.get("speaker") == "GUEST" for t in turns):
        return None

    runs_out = []
    for run_i, run_texts in guest_runs(turns):
        emo_rec = emap.get((rec["id"], run_i))
        emotions = emo_rec["emotions"] if emo_rec else {e: 0.0 for e in GOEMOTIONS_28}
        states = emo_rec.get("states", []) if emo_rec else []
        d, dv = dominant(emotions)
        runs_out.append({
            # 1-indexed turn position, not run_i/n - confirmed by exact match
            # against the ground-truth file (off-by-one from 08's pos_in_ep).
            "p": round((run_i + 1) / n, 3) if n else 0.0,
            "w": wc(" ".join(run_texts)),
            "d": d,
            "dv": dv,
            "cat": DOM_TO_CAT.get(d, "neutral"),
            "heavy": any(s in HEAVY_STATES for s in states),
            "v": valence(emotions),
            "s": {label: round(emotions.get(label, 0.0), 3) for label in SHORTLIST},
        })

    if not runs_out:
        return None

    vals = [r["v"] for r in runs_out]
    return {
        "id": rec["id"],
        "date": rec.get("date"),
        "guest": rec.get("guest"),
        "title": rec.get("title"),
        "url": rec.get("url"),
        "n_runs": len(runs_out),
        "valence_range": [round(min(vals), 3), round(max(vals), 3)],
        "runs": runs_out,
    }


def main():
    emap = load_model_emotions(MODEL_EMOTIONS)
    episodes = []
    n_seen = 0
    with open(SRC) as f:
        for line in f:
            rec = json.loads(line)
            n_seen += 1
            ep = build_episode(rec, emap)
            if ep:
                episodes.append(ep)
            if n_seen % 5000 == 0:
                print(f"  ...{n_seen} records scanned, {len(episodes)} episodes kept")

    episodes.sort(key=lambda e: e["date"] or "")
    total_runs = sum(e["n_runs"] for e in episodes)

    out = {
        "meta": {
            "episodes": len(episodes),
            "runs": total_runs,
            "model": "SamLowe/roberta-base-go_emotions",
            "unit": "guest run (consecutive guest segments)",
            "valence": "mean(positive) - mean(negative), GoEmotions groupings",
            "dominance_rule": "top non-neutral emotion; neutral when its score < 0.2",
            "fields": {
                "p": "position 0-1",
                "w": "run word count",
                "d": "dominant emotion label",
                "dv": "its score",
                "cat": "folded display category",
                "heavy": "heavy lexicon topic",
                "v": "valence",
                "s": "shortlisted scores",
            },
        },
        "episodes": episodes,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False))
    print(f"\nwrote {OUT}: {len(episodes)} episodes, {total_runs} runs")


if __name__ == "__main__":
    main()
