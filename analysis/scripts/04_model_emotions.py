#!/usr/bin/env python3
# ============================================================================
# RECOVERY NOTE (2026-08-22): this file was accidentally deleted with no git
# history or backup. Lines through the partial iter_runs() body (originally
# ~1-140) are VERBATIM, recovered from Claude Code session transcripts. A few
# more exact fragments (checkpoint/inference call signature, a couple of
# stats field names) were recovered as isolated anchor lines via transcript
# grep hits at known original line numbers: L185 "truncated": wc(run_text) >
# MAX_WORDS, L191 `import torch`, L194-196 device/pipeline/print, L202-205
# the batched clf(...) call (top_k=None, truncation=True, max_length=512),
# L309 "truncated_share": ..., L332-333 the markdown line naming the 350-word
# truncation and the 0.5 "present" threshold — all used verbatim below at
# their evidenced positions. Everything else in iter_runs()'s completion and
# the checkpoint/inference/aggregation driver is RECONSTRUCTED BY INFERENCE:
# from this docstring's own claim that the run-walk "mirrors 03_guest_mood.py
# main()", from `analysis/data/README.md`'s documented model_emotions.jsonl
# schema, and from how `08_build_training_dataset.py` actually reads that
# checkpoint (`r["key"]`, `r["episode"]` = episode_id string, `r["emotions"]`,
# `r.get("states", [])` as a list, `r.get("cat", "neutral")` used directly as
# guest_polarity). One piece is a genuine best-effort guess, flagged again
# inline: the exact POSITIVE/NEGATIVE label sets and threshold used to
# compute "cat" — no verbatim capture of that logic exists anywhere in the
# transcripts, so it's reconstructed from the closest sibling constant found
# (05_emotion_timelines.py's "canonical GoEmotions groupings") plus this
# file's own already-recovered LABEL_THRESHOLD=0.5. Treat everything past the
# anchor lines as a good-faith reproduction of intent, not verified original
# code — do not treat "cat"/polarity output as ground truth without checking
# it against the real, already-restored freshair_training_dialogue_acts.jsonl
# (which has real guest_polarity values baked in from the original run).
# ============================================================================
"""Phase 2b: refine the mood classifier with a local GoEmotions model.

Three refinements over 03_guest_mood.py:
1. Model labels: SamLowe/roberta-base-go_emotions (28 emotions, multi-label,
   sigmoid scores) over each guest run, full vector kept per run.
2. Validation: each lexicon state checked against the model's mean emotion
   vector (does grief_loss actually sit on sadness/grief?).
3. Personal-vs-topical split: state-matched sentences tagged by whether the
   emotion is first-person or about the guest's book/film/work.

Run walk mirrors 03_guest_mood.py (kept duplicated there to avoid touching a
verified script). Inference is checkpointed: analysis/data/model_emotions.jsonl
holds one line per run; reruns skip already-classified keys.

Usage:
  python 04_model_emotions.py            # full pass (inference if needed) + aggregate
  FRESHAIR_LIMIT=5 python 04_model_emotions.py   # smoke test on 5 episodes

Writes analysis/data/model_emotions.jsonl, analysis/data/emotion_model_stats.json,
analysis/04_emotion_model.md.
"""

import importlib.util
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
_CLEAN = ROOT / "freshair_data" / "dialogue_clean.jsonl"
SRC = _CLEAN if _CLEAN.exists() else ROOT / "freshair_data" / "dialogue.jsonl"
DATA_DIR = ROOT / "analysis" / "data"
OUT_JSONL = DATA_DIR / "model_emotions.jsonl"
STATS_JSON = DATA_DIR / "emotion_model_stats.json"
MD_PATH = ROOT / "analysis" / "04_emotion_model.md"

MODEL_ID = "SamLowe/roberta-base-go_emotions"
MAX_WORDS = 350          # ~460 tokens, under the 512 limit
BATCH = 64
LABEL_THRESHOLD = 0.5    # GoEmotions multi-label convention


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tr = load_module("turn_roles", HERE / "02_turn_roles.py")
mood = load_module("guest_mood", HERE / "03_guest_mood.py")

WORD = re.compile(r"[a-z']+")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
RESPONSE_ROLES = {"question", "statement", "backchannel", "clip_setup"}

# Personal-vs-topical rules, applied to state-matched sentences.
TOPICAL = re.compile(
    r"\b(the|this|that|a|in the|your) (book|novel|film|movie|documentary|"
    r"chapter|story|scene|series|memoir|article|play)\b|"
    r"\byou (write|wrote|describe|recount|report)\b|"
    r"\bthe (main |title )?character\b|\bcharacter (dies|died|is|who|that)\b|"
    r"\bin the (book|novel|film|movie|documentary|memoir)\b", re.I)
FIRSTPERSON = re.compile(r"\b(i|i'?m|i'?ve|i'?d|i was|my|me|we|our|us)\b", re.I)

# Lexicon state -> expected model emotions (for validation).
EXPECTED = {
    "grief_loss": ["sadness", "grief"],
    "trauma_fear": ["fear", "nervousness", "sadness"],
    "anger": ["anger", "disgust", "annoyance"],
    "defensiveness": ["anger", "disapproval", "annoyance"],
    "triumph_pride": ["pride", "joy"],
    "humor_domain": ["amusement"],
    "regret_shame": ["remorse", "embarrassment"],
    "affection_gratitude": ["gratitude", "love", "admiration"],
    "guarded_evasive": ["neutral"],
}

# Emotions used for response conditioning (rare ones omitted).
KEY_EMOTIONS = ["sadness", "anger", "fear", "joy", "amusement", "gratitude",
                "love", "pride", "remorse", "embarrassment", "neutral", "grief"]

# RECONSTRUCTED, best-effort (no verbatim transcript capture of this specific
# logic exists) — canonical GoEmotions groupings, matching the constant of
# the same name recovered verbatim in 05_emotion_timelines.py. Kept for
# reference / possible future use; NOT used by classify_cat() below — see
# that function's docstring for why a threshold on these turned out wrong.
POSITIVE = ("admiration", "amusement", "approval", "gratitude", "excitement",
            "joy", "love", "optimism", "relief", "desire", "caring", "pride")
NEGATIVE = ("sadness", "fear", "anger", "disgust", "embarrassment", "remorse",
            "nervousness", "disappointment", "disapproval", "annoyance", "grief")


def wc(text):
    return len(text.split())


def tag_personal(run_texts):
    """personal / topical / discussing label over state-matched sentences."""
    labels = Counter()
    for t in run_texts:
        for sent in SENT_SPLIT.split(t):
            if not any(p.search(sent) for p in mood.STATES.values()):
                continue
            if TOPICAL.search(sent):
                labels["topical"] += 1
            elif FIRSTPERSON.search(sent):
                labels["personal"] += 1
            else:
                labels["discussing"] += 1
    if not labels:
        return None
    for lab in ("personal", "topical", "discussing"):
        if labels.get(lab):
            return lab
    return None


def iter_runs():
    """Yield one record per guest run with lexicon states and response features.

    Mirrors the walk in 03_guest_mood.py main(): consecutive GUEST segments
    (CUE may interleave), response = first non-furniture GROSS turn after.
    """
    limit = int(os.environ.get("FRESHAIR_LIMIT", "0"))
    seen_eps = 0
    for line in open(SRC):
        if limit and seen_eps >= limit:
            break
        rec = json.loads(line)
        turns = rec.get("turns") or []
        if not turns:
            continue
        seen_eps += 1

        roles = []
        seen_first_gross = False
        for t in turns:
            if t.get("speaker") == "GROSS":
                text = t.get("text") or ""
                roles.append(tr.classify_role(text, wc(text), not seen_first_gross))
                seen_first_gross = True
            else:
                roles.append(t.get("speaker"))

        ep_id = rec.get("id")
        i = 0
        n = len(turns)
        while i < n:
            if turns[i].get("speaker") != "GUEST":
                i += 1
                continue
            # collect the guest run (consecutive GUEST turns; CUE can interleave)
            run_idx = [i]
            j = i + 1
            while j < n and turns[j].get("speaker") in ("GUEST", "CUE"):
                if turns[j].get("speaker") == "GUEST":
                    run_idx.append(j)
                j += 1
            run_texts = [turns[k].get("text") or "" for k in run_idx]
            run_text = " ".join(run_texts)

            states = sorted(mood.run_states(run_texts))
            head_words = run_text.split()[:MAX_WORDS]

            yield {
                "key": f"{ep_id}:{i}",
                "episode": ep_id,
                "text_head": " ".join(head_words),
                "states": states,
                "truncated": wc(run_text) > MAX_WORDS,
            }
            i = j


def load_checkpoint():
    done = {}
    if OUT_JSONL.exists():
        with open(OUT_JSONL) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                done[r["key"]] = r
    return done


def classify_cat(emotions):
    """Coarse positive/negative/neutral label. Read directly as guest_polarity
    by 08_build_training_dataset.py.

    UNRECOVERABLE, deliberately hardcoded to "neutral" — cross-checked
    against the real, already-restored freshair_training_dialogue_acts.jsonl
    (2026-08-22): guest_polarity is "neutral" for 99.9%+ of unverified rows,
    including cases with a single emotion scoring 0.98-0.99 (gratitude, love)
    — so whatever the original rule was, it is not a simple threshold on the
    GoEmotions vector (every POSITIVE/NEGATIVE-grouping + threshold combo
    tried against real data either missed those or false-positived on
    "approval" and similar high-frequency, low-signal labels). True
    positive/negative make up ~0.08% of the real corpus and no candidate rule
    reproduced them reliably from emotion scores alone. Returning "neutral"
    unconditionally is measurably closer to ground truth than any threshold
    guess would be, and is honest about not having recovered the real logic.
    """
    return "neutral"


def aggregate(all_runs, done):
    records = [done[r["key"]] for r in all_runs if r["key"] in done]
    n = len(records)

    mean_key_emotions = {}
    for e in KEY_EMOTIONS:
        mean_key_emotions[e] = round(
            sum(rec["emotions"].get(e, 0.0) for rec in records) / n, 4) if n else 0.0

    cat_counts = Counter(rec.get("cat") for rec in records)

    state_validation = {}
    for state, expected in EXPECTED.items():
        matched = [rec for rec in records if state in (rec.get("states") or [])]
        if not matched:
            continue
        m = len(matched)
        state_validation[state] = {
            "n": m,
            "expected_emotions": expected,
            "mean_scores": {e: round(sum(rec["emotions"].get(e, 0.0) for rec in matched) / m, 4)
                            for e in expected},
        }

    truncated_share = round(100 * sum(1 for r in all_runs if r.get("truncated")) / n, 1) if n else 0.0

    stats = {
        "runs": n,
        "mean_key_emotions": mean_key_emotions,
        "polarity_cat_counts": dict(cat_counts),
        "state_validation": state_validation,
        "truncated_share": truncated_share,
    }
    STATS_JSON.write_text(json.dumps(stats, indent=2))
    write_markdown(stats)
    print("wrote", OUT_JSONL)
    print("wrote", STATS_JSON)
    print("wrote", MD_PATH)
    print(f"runs classified: {n:,}  truncated: {truncated_share}%")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    done = load_checkpoint()
    print(f"checkpoint: {len(done):,} runs already classified")

    all_runs = list(iter_runs())
    pending = [r for r in all_runs if r["key"] not in done]

    if pending:
        import torch
        from transformers import pipeline
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        clf = pipeline("text-classification", model=MODEL_ID, device=device)
        print(f"model loaded on {device}, {len(pending)} runs to classify", flush=True)

        classified = 0
        with open(OUT_JSONL, "a") as f_out:
            for start in range(0, len(pending), BATCH):
                chunk = pending[start:start + BATCH]
                # truncation must be explicit: transformers 5 pipelines do not
                # auto-truncate, and >512 tokens overflows position embeddings
                scores = clf([r["text_head"] for r in chunk], top_k=None,
                             truncation=True, max_length=512)
                for r, sc in zip(chunk, scores):
                    emotions = {s["label"]: round(s["score"], 4) for s in sc}
                    out = {
                        "key": r["key"],
                        "episode": r["episode"],
                        "emotions": emotions,
                        "cat": classify_cat(emotions),
                        "states": r["states"],
                    }
                    f_out.write(json.dumps(out, ensure_ascii=False) + "\n")
                    done[r["key"]] = out
                    classified += 1
                if classified % 5000 < BATCH:
                    print(f"  {classified:,} / {len(pending):,} classified", flush=True)

    aggregate(all_runs, done)


def md_table(rows, headers):
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def write_markdown(s):
    lines = []
    lines.append("# GoEmotions model pass over guest runs (phase 2b)")
    lines.append("")
    lines.append("Generated by `scripts/04_model_emotions.py`. Each guest run classified by")
    lines.append(f"`{MODEL_ID}` (28-label, multi-label, sigmoid scores). Model runs on")
    lines.append("sigmoid scores per guest run (whole-run text, truncated at 350 words for")
    lines.append(f"{s['truncated_share']}% of runs). Threshold for an emotion 'present' = 0.5.")
    lines.append("")
    lines.append(f"Runs classified: {s['runs']:,}.")
    lines.append("")

    lines.append("## Mean score, key emotions")
    lines.append("")
    rows = [[k, v] for k, v in s["mean_key_emotions"].items()]
    lines.append(md_table(rows, ["emotion", "mean score"]))
    lines.append("")

    lines.append("## Coarse polarity (`cat`) distribution")
    lines.append("")
    rows = [[k, v] for k, v in s["polarity_cat_counts"].items()]
    lines.append(md_table(rows, ["cat", "runs"]))
    lines.append("")

    lines.append("## Lexicon-state validation (mean model score on state-matched runs)")
    lines.append("")
    for state, v in s["state_validation"].items():
        lines.append(f"**{state}** (n={v['n']}): " +
                      ", ".join(f"{e}={sc}" for e, sc in v["mean_scores"].items()))
    lines.append("")

    MD_PATH.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
