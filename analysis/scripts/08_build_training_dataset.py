#!/usr/bin/env python3
"""
Phase 3: Build a training dataset for the FreshAir dual-head interviewer/
interviewee predictor. Each sample is one guest_run and its surrounding
context, structured for a neural network that learns how to respond as
either Terry Gross (interviewer) or the guest (interviewee).

Design rationale (see analysis/08_training_dataset_design.md before editing):
  - Unit: the (guest_run → interviewer_response → next_guest_run) exchange
  - X: context features (guest text, emotion vector, lexicon states, trajectory,
        prior Gross turn, position in episode)
  - Y_interviewer: how Gross responded (role, word count, empathy, hedge, pivot, Q)
  - Y_interviewee: how the guest responded next (emotion vector, valence, word count)

Output: analysis/data/freshair_training_dataset.jsonl
  One JSON object per guest_run.  Schemas below.

Usage:
  python 08_build_training_dataset.py          # full pass
  FRESHAIR_LIMIT=50 python 08_build_training_dataset.py  # smoke test
"""

import importlib.util
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
_CLEAN = ROOT / "freshair_data" / "dialogue_clean.jsonl"
SRC = _CLEAN if _CLEAN.exists() else ROOT / "freshair_data" / "dialogue.jsonl"
DATA_DIR = ROOT / "analysis" / "data"
OUT_JSONL = DATA_DIR / "freshair_training_dataset.jsonl"
MOOD_STATS = DATA_DIR / "mood_stats.json"
MODEL_EMOTIONS = DATA_DIR / "model_emotions.jsonl"
DESIGN_DOC = HERE.parents[0] / "08_training_dataset_design.md"

# ── Load shared modules ──────────────────────────────────────────────────────
_spec = importlib.util.spec_from_file_location("turn_roles", HERE / "02_turn_roles.py")
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)

_spec2 = importlib.util.spec_from_file_location("guest_mood", HERE / "03_guest_mood.py")
mood = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(mood)

_spec3 = importlib.util.spec_from_file_location("model_emotions", HERE / "04_model_emotions.py")
emo = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(emo)

# ── Fixed ordering for 28-dim GoEmotions vector (actual model output order) ───
GOEMOTIONS_28 = [
    "gratitude", "admiration", "joy", "approval", "excitement", "optimism",
    "realization", "neutral", "caring", "love", "relief", "amusement",
    "curiosity", "annoyance", "disapproval", "confusion", "pride", "surprise",
    "sadness", "desire", "disappointment", "anger", "disgust", "remorse",
    "grief", "fear", "embarrassment", "nervousness",
]
EMO28_MAP = {e: i for i, e in enumerate(GOEMOTIONS_28)}

# ── Folded 7-category mapping (verification taxonomy → actual model labels) ──────
# Only labels present in the model output are included.
FOLD_MAP = {
    "engaged":   ["approval", "admiration", "realization", "curiosity"],
    "warmth":    ["gratitude", "love", "admiration", "caring"],
    "joy":       ["joy", "excitement", "amusement", "pride", "relief"],
    "sadness":   ["sadness", "grief", "disappointment", "remorse"],
    "anger":     ["anger", "annoyance", "disgust", "disapproval"],
    "fear":      ["fear", "nervousness", "surprise", "confusion"],
    "neutral":   ["neutral"],
}
FOLD_CATS = list(FOLD_MAP.keys())

def make_emo28_vector(emotions_dict):
    """Convert {emotion: score} dict → 28-element list in fixed order."""
    return [round(emotions_dict.get(e, 0.0), 4) for e in GOEMOTIONS_28]

def fold_category(emotions_dict, threshold=0.3):
    """Return one of 7 folded categories based on dominant emotion above threshold."""
    best_cat, best_score = "neutral", emotions_dict.get("neutral", 0.0)
    for cat, labels in FOLD_MAP.items():
        score = max(emotions_dict.get(l, 0.0) for l in labels)
        if score > best_score:
            best_score = score
            best_cat = cat
    if best_score < threshold:
        return "neutral"
    return best_cat

def one_hot_7(category):
    return [1 if c == category else 0 for c in FOLD_CATS]

def one_hot_5(role):
    cats = ["backchannel", "question", "statement", "clip_setup", "reintro"]
    return [1 if r == role else 0 for r in cats]

# ── Word count ────────────────────────────────────────────────────────────────
def wc(text):
    return len((text or "").split())

# ── Valence: computed from emotion vector ─────────────────────────────────────────
_POSITIVE_LABELS = {"gratitude", "joy", "amusement", "excitement", "optimism",
                    "approval", "admiration", "love", "relief", "pride", "desire"}
_NEGATIVE_LABELS = {"anger", "fear", "sadness", "disgust", "grief", "disappointment",
                    "remorse", "embarrassment", "annoyance", "nervousness"}

def compute_valence(emotions_dict):
    pos = sum(emotions_dict.get(l, 0.0) for l in _POSITIVE_LABELS)
    neg = sum(emotions_dict.get(l, 0.0) for l in _NEGATIVE_LABELS)
    return round(max(0.0, min(1.0, (pos - neg + 1.0) / 2.0)), 4)  # [0, 1], 0.5 = neutral

# ── Emotion trajectory bins (10 deciles) ─────────────────────────────────────
TRAJ_BINS = 10

# ── Load model_emotions.jsonl into a lookup dict ───────────────────────────────
def load_model_emotions(path):
    emap = {}
    if not path.exists():
        return emap
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            key = r["key"]           # e.g. "nx-s1-5876197:0"
            ep_id = r["episode"]
            run_i = int(key.split(":")[1])
            # Rebuild key the way iter_runs will produce it
            emap[(ep_id, run_i)] = r
    return emap

# ── Main dataset builder ──────────────────────────────────────────────────────
def iter_samples():
    """
    One sample per guest_run.  For each run we yield:
      - X features (guest text, emotion vector, states, position, trajectory, prev_gross)
      - Y_interviewer (how Terry responded)
      - Y_interviewee (how the guest responded next)
    """
    limit = int(os.environ.get("FRESHAIR_LIMIT", "0"))
    seen_eps = 0

    emap = load_model_emotions(MODEL_EMOTIONS)

    # For trajectory: accumulate running emotion sums per decile per episode
    # We'll post-compute trajectories after collecting all runs per episode.
    # But we need per-run decile, so we track (ep_id, run_pos) → emo sums.
    ep_run_emotions = {}   # ep_id → list of {e: score} dicts in order

    # First pass: collect per-episode emotion data for trajectory
    # We do this in a separate pass to avoid storing all runs in memory.
    # Actually we can compute trajectories inline: we know pos, so we bin.
    ep_traj_accum = {}     # ep_id → {decile: {emo: [scores]}}

    for line in open(SRC):
        if limit and seen_eps >= limit:
            break
        rec = json.loads(line)
        ep_id = rec["id"]
        turns = rec.get("turns") or []
        if not turns:
            continue
        seen_eps += 1

        # ── Classify GROSS roles ───────────────────────────────────────────
        seen_first_gross = False
        roles = []
        for t in turns:
            if t.get("speaker") == "GROSS":
                text = t.get("text") or ""
                role = tr.classify_role(text, wc(text), not seen_first_gross)
                seen_first_gross = True
            else:
                role = t.get("speaker")
            roles.append(role)

        # ── Collect guest runs and their responses ──────────────────────────
        i, n = 0, len(turns)
        while i < n:
            if turns[i].get("speaker") != "GUEST":
                i += 1
                continue

            # Build guest run (consecutive GUEST + CUE)
            run_idx = [i]
            j = i + 1
            while j < n and turns[j].get("speaker") in ("GUEST", "CUE"):
                if turns[j].get("speaker") == "GUEST":
                    run_idx.append(j)
                j += 1

            run_texts = [turns[k].get("text") or "" for k in run_idx]
            run_text = " ".join(run_texts)
            run_i = i   # absolute index into turns (used as key)
            pos_in_ep = round(run_i / n, 3) if n > 0 else 0.0
            decile = min(9, int(pos_in_ep * 10))

            # Lexicon states
            states = sorted(mood.run_states(run_texts))

            # Personal vs topical
            personal = emo.tag_personal(run_texts) if states else None

            # Find Gross's response to this run
            resp = None
            k = j
            while k < n:
                if turns[k].get("speaker") == "GROSS" and roles[k] in mood.RESPONSE_ROLES:
                    resp = k
                    break
                if turns[k].get("speaker") == "GUEST":
                    break
                k += 1

            # Find the NEXT guest run (for Y_interviewee)
            next_run_i = None
            next_j = j
            while next_j < n:
                if turns[next_j].get("speaker") == "GUEST":
                    # Collect that run's turns
                    nxt_run_idx = [next_j]
                    nn = next_j + 1
                    while nn < n and turns[nn].get("speaker") in ("GUEST", "CUE"):
                        if turns[nn].get("speaker") == "GUEST":
                            nxt_run_idx.append(nn)
                        nn += 1
                    next_run_i = next_j
                    break
                next_j += 1

            # Prior Gross turn (for context)
            prev_gross_i = None
            for pk in range(run_i - 1, -1, -1):
                if turns[pk].get("speaker") == "GROSS":
                    prev_gross_i = pk
                    break

            # Gross response metrics (Y_interviewer)
            y_int = None
            if resp is not None:
                resp_text = turns[resp].get("text") or ""
                resp_role = roles[resp]
                nxt = turns[resp + 1] if resp + 1 < n else None
                nxt_wc_val = wc(nxt.get("text") or "") if nxt and nxt.get("speaker") == "GUEST" else None
                rm = mood.response_metrics(resp_text, resp_role, run_text, nxt_wc_val)
                empathy_lex = list(tr.LEXICONS["empathy_and_feeling"].values())
                hedge_lex = list(tr.LEXICONS["hedges_and_disclosure"].values())
                import re as _re
                y_int = {
                    "interviewer_role_onehot": one_hot_5(resp_role),
                    "interviewer_role": resp_role,
                    "interviewer_word_count": wc(resp_text),
                    "interviewer_empathy": any(_re.search(p, resp_text, _re.I) for p in empathy_lex),
                    "interviewer_hedge": any(_re.search(p, resp_text, _re.I) for p in hedge_lex),
                    "interviewer_pivot": bool(mood.PIVOTS.match((resp_text or "").strip())),
                    "interviewer_has_question": "?" in resp_text,
                    "interviewer_overlap": rm.get("overlap", 0.0),
                    "interviewer_position": round(resp / n, 3),
                }

            # Next guest run text/emotions (Y_interviewee)
            y_guest = None
            if next_run_i is not None:
                nxt_run_texts = []
                nn = next_j
                while nn < n and turns[nn].get("speaker") in ("GUEST", "CUE"):
                    if turns[nn].get("speaker") == "GUEST":
                        nxt_run_texts.append(turns[nn].get("text") or "")
                    nn += 1
                nxt_full = " ".join(nxt_run_texts)
                nxt_key = (ep_id, next_run_i)
                nxt_emo_rec = emap.get(nxt_key)

                if nxt_emo_rec:
                    nxt_emo_vec = make_emo28_vector(nxt_emo_rec["emotions"])
                    nxt_folded = fold_category(nxt_emo_rec["emotions"])
                    nxt_valence = compute_valence(nxt_emo_rec["emotions"])
                    nxt_heavy = any(s in nxt_emo_rec.get("states", []) for s in
                                    ["grief_loss", "trauma_fear", "anger", "regret_shame"])
                    nxt_polarity = nxt_emo_rec.get("cat", "neutral")  # fallback
                else:
                    nxt_emo_vec = [0.0] * 28
                    nxt_folded = "neutral"
                    nxt_valence = 0.5
                    nxt_heavy = False
                    nxt_polarity = "neutral"

                y_guest = {
                    "next_guest_word_count": wc(nxt_full),
                    "next_guest_emotion_vector": nxt_emo_vec,
                    "next_guest_folded_category": nxt_folded,
                    "next_guest_valence": round(nxt_valence, 4),
                    "next_guest_heavy": nxt_heavy,
                    "next_guest_polarity": nxt_polarity,
                }

            # Get this run's emotion data
            emo_key = (ep_id, run_i)
            emo_rec = emap.get(emo_key)
            if emo_rec:
                emo_vec = make_emo28_vector(emo_rec["emotions"])
                folded = fold_category(emo_rec["emotions"])
                valence = compute_valence(emo_rec["emotions"])
                heavy = any(s in emo_rec.get("states", []) for s in
                            ["grief_loss", "trauma_fear", "anger", "regret_shame"])
                polarity = emo_rec.get("cat", "neutral")
            else:
                emo_vec = [0.0] * 28
                folded = "neutral"
                valence = 0.5
                heavy = False
                polarity = "neutral"

            # Prior Gross turn features
            prev_gross = None
            if prev_gross_i is not None:
                pg_text = turns[prev_gross_i].get("text") or ""
                pg_role = roles[prev_gross_i]
                import re as _re
                prev_gross = {
                    "prev_gross_role_onehot": one_hot_5(pg_role),
                    "prev_gross_word_count": wc(pg_text),
                    "prev_gross_empathy": any(_re.search(p, pg_text, _re.I)
                                             for p in tr.LEXICONS["empathy_and_feeling"].values()),
                    "prev_gross_hedge": any(_re.search(p, pg_text, _re.I)
                                            for p in tr.LEXICONS["hedges_and_disclosure"].values()),
                }

            # Episode-level trajectory context
            # Accumulate for trajectory: we post-process after collecting all runs
            ep_traj_accum.setdefault(ep_id, {})
            ep_traj_accum[ep_id].setdefault(decile, {e: [] for e in GOEMOTIONS_28})
            for e_idx, e_name in enumerate(GOEMOTIONS_28):
                ep_traj_accum[ep_id][decile][e_name].append(emo_vec[e_idx])

            sample = {
                "meta": {
                    "episode_id": ep_id,
                    "run_index": run_i,
                    "guest": rec.get("guest"),
                    "date": rec.get("date"),
                    "episode_position": pos_in_ep,
                },
                "X": {
                    "guest_word_count": wc(run_text),
                    "guest_emotion_vector": emo_vec,           # 28-dim float
                    "guest_folded_category": folded,           # "engaged".."neutral"
                    "guest_folded_onehot": one_hot_7(folded),  # 7-dim one-hot
                    "guest_valence": round(valence, 4),
                    "guest_polarity": polarity,
                    "guest_heavy_topic": heavy,
                    "lexicon_states": {s: 1 if s in states else 0 for s in mood.STATES},
                    "personal_vs_topical": personal,
                    "run_decile": decile,
                    "prev_gross": prev_gross,
                },
                "Y_interviewer": y_int,
                "Y_interviewee": y_guest,
            }
            yield sample
            i = j


def build_trajectories(ep_traj_accum):
    """
    For each episode, compute mean emotion per decile → 28×10 matrix.
    Returns {ep_id: [[28 floats] × 10 deciles]}.
    """
    result = {}
    for ep_id, deciles in ep_traj_accum.items():
        mat = []
        for d in range(TRAJ_BINS):
            d_data = deciles.get(d, {})
            vec = []
            for e in GOEMOTIONS_28:
                scores = d_data.get(e, [])
                vec.append(round(sum(scores) / len(scores), 4) if scores else 0.0)
            mat.append(vec)
        result[ep_id] = mat
    return result


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    smoke_out = None
    limit = os.environ.get("FRESHAIR_LIMIT")
    if limit:
        smoke_out = DATA_DIR / "freshair_training_smoke.jsonl"
        smoke_out.unlink(missing_ok=True)
        print(f"[SMOKE MODE] Output: {smoke_out}")

    # ── Build samples ────────────────────────────────────────────────────────
    ep_traj_accum = {}
    samples = []
    n_skipped = 0

    for sample in iter_samples():
        ep_id = sample["meta"]["episode_id"]
        decile = sample["X"]["run_decile"]
        emo_vec = sample["X"]["guest_emotion_vector"]

        # Accumulate trajectory
        ep_traj_accum.setdefault(ep_id, {})
        ep_traj_accum[ep_id].setdefault(decile, {e: [] for e in GOEMOTIONS_28})
        for e_idx, e_name in enumerate(GOEMOTIONS_28):
            ep_traj_accum[ep_id][decile][e_name].append(emo_vec[e_idx])

        # Only emit samples that have both Y parts (both interviewer and next guest)
        if sample["Y_interviewer"] is not None:
            samples.append(sample)
        else:
            n_skipped += 1

    trajectories = build_trajectories(ep_traj_accum)

    # Attach trajectory to each sample
    for s in samples:
        ep_traj = trajectories.get(s["meta"]["episode_id"], [[0.0]*28]*TRAJ_BINS)
        # Current decile's cumulative: mean of all emotion vectors up to and including current decile
        decile = s["X"]["run_decile"]
        cumulative = []
        for d in range(TRAJ_BINS):
            if d <= decile:
                cumulative.append(ep_traj[d])
            else:
                cumulative.append([0.0]*28)
        s["X"]["emotion_trajectory"] = cumulative  # 10 × 28

        # Attach prior Gross turn features (already done above)

    # ── Write output ──────────────────────────────────────────────────────────
    out_path = smoke_out if smoke_out else OUT_JSONL
    with open(out_path, "w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # ── Summary stats ─────────────────────────────────────────────────────────
    n_total = len(samples)
    role_counts = Counter(s["Y_interviewer"]["interviewer_role"] for s in samples)

    print(f"\nDataset built: {n_total} samples, {n_skipped} runs skipped (no Gross response)")
    print(f"Output: {out_path}")
    print(f"Role distribution: {dict(role_counts.most_common())}")
    print(f"Episodes covered: {len({s['meta']['episode_id'] for s in samples})}")

    # Show sample record shape
    if samples:
        s = samples[0]
        print(f"\nSample keys: {list(s.keys())}")
        print(f"  X keys: {list(s['X'].keys())}")
        print(f"  Y_interviewer keys: {list(s['Y_interviewer'].keys())}")
        print(f"  Y_interviewee keys: {list(s['Y_interviewee'].keys())}")
        print(f"  guest_emotion_vector len: {len(s['X']['guest_emotion_vector'])}")
        print(f"  emotion_trajectory shape: {len(s['X']['emotion_trajectory'])} x {len(s['X']['emotion_trajectory'][0])}")


if __name__ == "__main__":
    main()
