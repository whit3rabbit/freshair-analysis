#!/usr/bin/env python3
"""Phase 7: fix training-readiness issues found by 11_data_quality_check.py.

Streams freshair_training_dialogue_acts.jsonl once, validating invariants
(no duplicate (episode_id, run_index), value ranges, DA fractions sum to 1)
and applying three fixes:
  - personal_vs_topical null -> explicit "unknown" category
  - X._verified / X._confidence promoted to X.guest_verified / X.guest_confidence
    so downstream training can weight/filter by label confidence
  - guest_polarity is left as-is (99.9% "neutral", near-zero variance) but
    flagged in the stats note below rather than silently wasted as a feature

Also persists two training-readiness artifacts (weights only, no resampling,
since the class imbalance reflects genuine behavior, not a data defect):
  - training_weights.json: role class weights + binary-head pos_weights
  - episode_splits.json: fixed 80/10/10 episode-level split (seed=42)

Reads:  analysis/data/freshair_training_dialogue_acts.jsonl
Writes: analysis/data/freshair_training_features.jsonl
        analysis/data/training_weights.json
        analysis/data/episode_splits.json
Usage:  python3 analysis/scripts/12_prepare_training_features.py
"""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
DATA_DIR = ROOT / "analysis" / "data"
SRC = DATA_DIR / "freshair_training_dialogue_acts.jsonl"
OUT_FEATURES = DATA_DIR / "freshair_training_features.jsonl"
OUT_WEIGHTS = DATA_DIR / "training_weights.json"
OUT_SPLITS = DATA_DIR / "episode_splits.json"

DA_CATS = ["question", "probe", "answer", "statement", "backchannel", "other"]
BINARY_HEADS = [
    ("interviewer_empathy", "t_emp"),
    ("interviewer_hedge", "t_hedge"),
    ("interviewer_pivot", "t_pivot"),
    ("interviewer_has_question", "t_q"),
]

STATS_NOTE = (
    "guest_polarity is 99.9% 'neutral' in this dataset (near-zero variance) - "
    "kept as-is but not a useful standalone feature. "
    "guest_dialogue_act_fractions / interviewer_dialogue_act_fractions sum to "
    "~1.0 per row (compositional, linearly dependent) - fine for an NN, but "
    "drop one category if ever used in a linear/GLM head."
)


def da_fraction_sum_ok(fractions):
    if not fractions:
        return True
    total = sum(fractions.get(k, 0.0) for k in DA_CATS)
    return abs(total - 1.0) <= 0.01


def main():
    assert SRC.exists(), f"{SRC} not found"

    seen_keys = set()
    role_counts = Counter()
    binary_pos = Counter()
    binary_n = Counter()
    episode_ids = []
    seen_episodes = set()

    n = 0
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(SRC) as f_in, open(OUT_FEATURES, "w") as f_out:
        for line in f_in:
            if not line.strip():
                continue
            r = json.loads(line)
            m, X = r["meta"], r["X"]
            Yi = r.get("Y_interviewer")

            key = (m["episode_id"], m.get("run_index"))
            assert key not in seen_keys, f"duplicate (episode_id, run_index): {key}"
            seen_keys.add(key)

            assert X["guest_word_count"] > 0, f"guest_word_count <= 0 at {key}"
            assert -1.0 <= X["guest_valence"] <= 1.0, f"guest_valence out of range at {key}"
            emo = X["guest_emotion_vector"]
            assert all(0.0 <= v <= 1.0 for v in emo), f"guest_emotion_vector out of range at {key}"
            assert da_fraction_sum_ok(X.get("guest_dialogue_act_fractions")), \
                f"guest_dialogue_act_fractions doesn't sum to 1 at {key}"
            if Yi:
                assert da_fraction_sum_ok(Yi.get("interviewer_dialogue_act_fractions")), \
                    f"interviewer_dialogue_act_fractions doesn't sum to 1 at {key}"

            # fix 1: explicit "unknown" instead of null
            if not X.get("personal_vs_topical"):
                X["personal_vs_topical"] = "unknown"

            # fix 2: promote confidence/verified fields to clear top-level names
            X["guest_verified"] = bool(X.get("_verified", False))
            X["guest_confidence"] = X.get("_confidence")

            if m["episode_id"] not in seen_episodes:
                seen_episodes.add(m["episode_id"])
                episode_ids.append(m["episode_id"])

            if Yi:
                role_counts[Yi["interviewer_role"]] += 1
                for src_key, _label in BINARY_HEADS:
                    binary_n[src_key] += 1
                    if Yi[src_key]:
                        binary_pos[src_key] += 1

            f_out.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
            if n % 5000 == 0:
                print(f"  {n:,} rows  ({time.time() - t0:.0f}s)")

    print(f"\nvalidated + wrote {n:,} rows, {len(episode_ids):,} episodes, "
          f"{time.time() - t0:.0f}s total -> {OUT_FEATURES}")

    # ---- training_weights.json ----
    n_yi = sum(role_counts.values())
    role_weights = {
        role: round(n_yi / (len(role_counts) * count), 2)
        for role, count in role_counts.items()
    }
    binary_stats = {}
    for src_key, label in BINARY_HEADS:
        total = binary_n[src_key]
        pos = binary_pos[src_key]
        p = pos / total if total else 0.0
        binary_stats[label] = {
            "base_rate": round(p, 4),
            "n_pos": pos,
            "n_neg": total - pos,
            "pos_weight": round((1 - p) / max(p, 1e-9), 2),
        }

    weights = {
        "role_counts": dict(role_counts),
        "role_class_weights": role_weights,
        "binary_heads": binary_stats,
        "note": STATS_NOTE,
    }
    OUT_WEIGHTS.write_text(json.dumps(weights, indent=2))
    print("wrote", OUT_WEIGHTS)
    print("role class weights:", role_weights)
    for label, s in binary_stats.items():
        print(f"  {label:13s} base={s['base_rate']:.4f}  pos_weight~{s['pos_weight']:.2f}")

    # ---- episode_splits.json ----
    rng = np.random.default_rng(42)
    eps = rng.permutation(np.asarray(episode_ids, dtype=object))
    n_ep = len(eps)
    tr = eps[: int(0.8 * n_ep)]
    va = eps[int(0.8 * n_ep): int(0.9 * n_ep)]
    te = eps[int(0.9 * n_ep):]

    ep_to_rows = Counter()
    with open(SRC) as f_in:
        for line in f_in:
            if not line.strip():
                continue
            ep_to_rows[json.loads(line)["meta"]["episode_id"]] += 1

    def row_count(ep_arr):
        return int(sum(ep_to_rows[e] for e in ep_arr))

    splits = {
        "seed": 42,
        "train": {"episodes": tr.tolist(), "n_episodes": len(tr), "n_rows": row_count(tr)},
        "val": {"episodes": va.tolist(), "n_episodes": len(va), "n_rows": row_count(va)},
        "test": {"episodes": te.tolist(), "n_episodes": len(te), "n_rows": row_count(te)},
    }
    OUT_SPLITS.write_text(json.dumps(splits, indent=2))
    print("wrote", OUT_SPLITS)
    print(f"split sizes -> episodes: train={len(tr)} val={len(va)} test={len(te)}  "
          f"rows: train={splits['train']['n_rows']} val={splits['val']['n_rows']} "
          f"test={splits['test']['n_rows']}")


if __name__ == "__main__":
    main()
