#!/usr/bin/env python3
"""
Phase 09: Schema + criteria + per-transcript verification generator.

This script does NOT modify any source data. It reads from:
  - freshair_data/dialogue_clean.jsonl          (original — read only)
  - analysis/data/model_emotions.jsonl           (read only, existing 28-dim classifications)

And writes to:
  - analysis/data/emotion_criteria.md            (human-readable classification criteria)
  - analysis/data/verify_transcripts/           (one JSONL per episode, for LLM verification)

The verification JSONL files are designed to be fed one-by-one to a MiniMax/Hermes
LLM which outputs verified emotion scores per turn.

Schema (one record per GROSS or GUEST turn, not per guest_run):
  { transcript_id, episode_id, guest, date, turn_index, speaker, text,
    criteria_version,           # "1.0" — bump if criteria change
    submitted_scores: {
      anger:      { mild: 0-1, moderate: 0-1, intense: 0-1 },
      sadness:    { mild: 0-1, moderate: 0-1, intense: 0-1 },
      happiness:  { mild: 0-1, moderate: 0-1, intense: 0-1 },
      fear:      { mild: 0-1, moderate: 0-1, intense: 0-1 },
      neutral:   { mild: 0-1, moderate: 0-1, intense: 0-1 },  # baseline — always nonzero
    },
    is_response: bool,         # True if this turn is a response to the prior speaker
    word_count: int,
    role_hint: str,            # "question"|"statement"|"backchannel"|"clip_setup"|"furniture"
    prior_text: str|null,      # previous turn's text (for context)
    prior_speaker: str|null,
    lexicon_flags: { grief_loss, trauma_fear, anger, defensiveness, ... },  # from existing classifier
    nn_input: {                # what would be fed to the NN
      emotion_vector: [anger_m, sadness_m, happiness_m, fear_m, neutral_m, ...],  # midpoint of bands
      word_count_bucket: "short|medium|long|very_long",
      is_response_onehot: [1,0] or [0,1],
      role_onehot: [...],
    }
  }

Usage:
  python 09_build_verify_transcripts.py          # full pass (all 1071 episodes)
  FRESHAIR_LIMIT=5 python 09_build_verify_transcripts.py  # smoke test
  # Then verify each file with:
  python 09b_run_verification.py --episodes-dir analysis/data/verify_transcripts/
"""

import importlib.util
import json
import os
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
SRC = ROOT / "freshair_data" / "dialogue_clean.jsonl"
MODEL_EMO = ROOT / "analysis" / "data" / "model_emotions.jsonl"
OUT_DIR = ROOT / "analysis" / "data" / "verify_transcripts"
CRITERIA_FILE = ROOT / "analysis" / "data" / "emotion_criteria.md"
DESIGN_FILE = HERE.parents[0] / "09_emotion_schema_design.md"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Bump whenever the label->column mapping or band criteria change - 1.1 fixes
# the label-vocabulary inconsistencies described in emotion_bands.py.
CRITERIA_VERSION = "1.1"

# ── Load mood module for lexicon flags ────────────────────────────────────────
_spec = importlib.util.spec_from_file_location("guest_mood", HERE / "03_guest_mood.py")
mood = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mood)

# ── Emotion column definitions ──────────────────────────────────────────────────
# 5 columns × 3 bands each = 15-dim NN input vector
# Order: [anger_m, anger_mo, anger_i, sadness_m, sadness_mo, sadness_i,
#         happiness_m, happiness_mo, happiness_i, fear_m, fear_mo, fear_i,
#         neutral_m, neutral_mo, neutral_i]
#
# Label -> column mapping, weights, and detection thresholds live in
# emotion_bands.py - the single source of truth shared with 09c_merge_verified.py
# so the labels shown to the verifier and the labels reconstructed from its
# output are always the same set.
_spec_eb = importlib.util.spec_from_file_location("emotion_bands", HERE / "emotion_bands.py")
emotion_bands = importlib.util.module_from_spec(_spec_eb)
_spec_eb.loader.exec_module(emotion_bands)
EMOTION_COLUMNS = emotion_bands.EMOTION_COLUMNS
BAND_NAMES = emotion_bands.BAND_NAMES
LABEL_COLUMN = emotion_bands.LABEL_COLUMN
LABEL_THRESHOLDS = {k: (emotion_bands.LABEL_WEIGHT[k], emotion_bands.LABEL_DETECT_THRESHOLD[k])
                     for k in emotion_bands.LABEL_COLUMN}

# Band upper bounds
BAND_CAPS = {"mild": 0.39, "moderate": 0.69, "intense": 1.00}
# Boundary: mild < 0.40, moderate < 0.70, intense >= 0.70


def compute_emotion_bands(emotions_dict):
    """
    Convert 28-dim GoEmotions sigmoid dict → bounded emotion band scores.
    Returns {col: {band: 0-1}} for each column.

    Algorithm per column (except neutral):
      1. For each label in that column, compute raw = sigmoid_score × weight
      2. If raw >= label_threshold → label is "active"
      3. Active labels accumulate their raw score into each band it is intense enough for
         (mild: raw≥0.01, moderate: raw≥0.40, intense: raw≥0.70)
      4. The band's final score is the MAX accumulation from any contributing label,
         capped at the band's upper bound

    Neutral is treated cumulatively (it represents a baseline level of engaged discourse).
    """
    # Initialize
    accumulators = {col: {"mild": 0.0, "moderate": 0.0, "intense": 0.0}
                    for col in EMOTION_COLUMNS}

    # Process each label in the emotion dict
    for label, sigmoid_score in emotions_dict.items():
        if label not in LABEL_COLUMN:
            continue
        if label not in LABEL_THRESHOLDS:
            continue

        weight, threshold = LABEL_THRESHOLDS[label]
        col = LABEL_COLUMN[label]
        raw = sigmoid_score * weight

        if raw < threshold:
            continue  # below detection threshold for this label

        # Determine which bands this raw score activates
        # mild:  raw >= 0.01
        # moderate: raw >= 0.40
        # intense: raw >= 0.70
        hits_mild     = raw >= 0.01
        hits_moderate = raw >= 0.40
        hits_intense  = raw >= 0.70

        if hits_intense:
            accumulators[col]["intense"]  = max(accumulators[col]["intense"],  raw)
        if hits_moderate:
            accumulators[col]["moderate"] = max(accumulators[col]["moderate"], raw)
        if hits_mild:
            accumulators[col]["mild"]     = max(accumulators[col]["mild"],     raw)

    # Apply band caps and build result
    result = {}
    for col in EMOTION_COLUMNS:
        acc = accumulators[col]
        result[col] = {
            "mild":     round(min(acc["mild"],     BAND_CAPS["mild"]),     3),
            "moderate": round(min(acc["moderate"], BAND_CAPS["moderate"]), 3),
            "intense":  round(min(acc["intense"],  BAND_CAPS["intense"]),  3),
        }

    # Neutral special handling: cumulative baseline
    # neutral sigmoid score directly determines band levels cumulatively
    neutral_raw = emotions_dict.get("neutral", 0.0)
    # neutral=0 → all 0; neutral=0.2 → mild=0.2; neutral=0.5 → mild+moderate; neutral=0.8 → all
    n_mild     = max(0.0, min(neutral_raw, BAND_CAPS["mild"]))
    n_moderate = max(0.0, min(neutral_raw - BAND_CAPS["mild"], BAND_CAPS["moderate"] - BAND_CAPS["mild"]))
    n_intense  = max(0.0, min(neutral_raw - BAND_CAPS["moderate"], BAND_CAPS["intense"] - BAND_CAPS["moderate"]))
    result["neutral"] = {
        "mild":     round(n_mild,     3),
        "moderate": round(n_moderate, 3),
        "intense":  round(n_intense,  3),
    }

    return result

# ── Word-count buckets ─────────────────────────────────────────────────────────
def wc_bucket(n):
    if n <= 6:   return "backchannel"
    if n <= 40:  return "short"
    if n <= 120: return "medium"
    if n <= 250: return "long"
    return "very_long"

WC_BUCKETS = ["backchannel", "short", "medium", "long", "very_long"]

# ── Role classifier (reuses 02_turn_roles.py logic inline) ────────────────────
WORD = re.compile(r"[a-z']+")

STATION_ID = re.compile(r"this is fresh air|i'?m terry gross", re.I)
BREAK_MARK = re.compile(
    r"\b(we'?ll be right back|take a short break|after (a|this|the) break|"
    r"more after a break|back after (a|this|our)|coming up\b)", re.I)
REINTRO = re.compile(
    r"\b(let'?s )?(get|getting|going|come) back to my interview|"
    r"let'?s reintroduce|resume my interview|continue my interview", re.I)
WELCOME = re.compile(r"welcome (back )?to fresh air", re.I)
CLIP_SETUP = re.compile(
    r"\blet'?s (hear|listen to|play)\b|\bwe'?ll hear\b|\bhere'?s\b.*\b(clip|excerpt|recording|tape)\b|"
    r"\b(clip|excerpt|recording|tape)\b.*\bfrom\b|\brecording of\b", re.I)
BACKCHANNEL = re.compile(
    r"^(yeah|yes|right|mm-hmm|mhm|ok|okay|oh|sure|huh|wow|uh-huh|no|nope|yep|"
    r"i know|exactly|absolutely|sure|good|great|wow|boy|god)\b", re.I)

def classify_role(text, wc_n, is_first):
    if wc_n <= 6 and "?" not in text and BACKCHANNEL.match(text.strip()):
        return "backchannel"
    if wc_n <= 40 and STATION_ID.search(text):
        return "furniture"
    if wc_n <= 40 and BREAK_MARK.search(text):
        return "furniture"
    if wc_n <= 40 and REINTRO.search(text):
        return "furniture"
    if WELCOME.search(text):
        return "furniture"
    if is_first:
        return "intro"
    if CLIP_SETUP.search(text):
        return "clip_setup"
    if "?" in text:
        return "question"
    return "statement"

# ── Emotion midpoint computation from 28-dim GoEmotions ────────────────────────
# Midpoint = mild=0.15, moderate=0.45, intense=0.80
_BAND_MIDPOINTS = {"mild": 0.15, "moderate": 0.45, "intense": 0.80}


def emotion_to_nn_vector(bands):
    """
    Convert {col: {band: score}} → 15-element NN input vector.
    Order: [anger_m, anger_mo, anger_i, sadness_m, sadness_mo, sadness_i,
            happiness_m, happiness_mo, happiness_i, fear_m, fear_mo, fear_i,
            neutral_m, neutral_mo, neutral_i]

    Reads bands (built by compute_emotion_bands, using the same LABEL_COLUMN
    as this function's caller) directly - no separate label->column map here,
    so this vector can never disagree with submitted_scores about which
    labels feed which column.
    """
    vec = []
    for col in EMOTION_COLUMNS:
        b = bands[col]
        vec.extend([b["mild"], b["moderate"], b["intense"]])
    return vec


def one_hot(n, i):
    """n-length one-hot with 1 at index i."""
    v = [0.0] * n
    if 0 <= i < n:
        v[i] = 1.0
    return v


# ── Load model_emotions lookup ─────────────────────────────────────────────────
def load_model_emotions():
    emap = {}   # (episode_id, turn_index) → record
    if not MODEL_EMO.exists():
        return emap
    with open(MODEL_EMO) as f:
        for line in f:
            r = json.loads(line)
            # key is "episode_id:run_i"
            key_str = r["key"]          # e.g. "nx-s1-5876197:2"
            parts = key_str.rsplit(":", 1)
            ep_id = parts[0]
            run_i = int(parts[1])
            emap[(ep_id, run_i)] = r
    return emap


# ── Guest run grouping (same logic as 03_guest_mood.py) ──────────────────────
RESPONSE_ROLES = {"question", "statement", "backchannel", "clip_setup"}


def iter_transcript_records():
    """
    Yields one record per SPEAKER TURN (not per guest_run).
    Each record carries:
      - submitted_scores: {col: {band: 0-1}}  ← pre-computed from GoEmotions
      - is_response: bool
      - all context needed for LLM verification
    """
    limit = int(os.environ.get("FRESHAIR_LIMIT", "0"))
    seen = 0

    emap = load_model_emotions()

    for line in open(SRC):
        if limit and seen >= limit:
            break
        rec = json.loads(line)
        ep_id = rec["id"]
        turns = rec.get("turns") or []
        if not turns:
            continue
        seen += 1

        n = len(turns)

        # Classify GROSS roles
        seen_first_gross = False
        roles = []
        for t in turns:
            if t.get("speaker") == "GROSS":
                text = t.get("text") or ""
                w = len(text.split())
                role = classify_role(text, w, not seen_first_gross)
                seen_first_gross = True
            else:
                role = t.get("speaker")
            roles.append(role)

        # Build guest-run → turn indices mapping
        # (run_i → list of GUEST turn indices within that run)
        i = 0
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

            # Find Gross response after this run
            resp = None
            k = j
            while k < n:
                if turns[k].get("speaker") == "GROSS" and roles[k] in RESPONSE_ROLES:
                    resp = k
                    break
                if turns[k].get("speaker") == "GUEST":
                    break
                k += 1

            # Determine which of the GUEST turns in this run count as "is_response"
            # First GUEST turn in run is primary; rest are continuation
            # But: the LAST GUEST turn of the run is the one being responded TO
            # So the FIRST GUEST turn is the "response" to the prior Gross
            first_guest_in_run = run_idx[0]
            last_guest_in_run = run_idx[-1]

            # Prior speaker
            prev_idx = first_guest_in_run - 1
            prev_speaker = turns[prev_idx].get("speaker") if prev_idx >= 0 else None
            prev_text = (turns[prev_idx].get("text") or "") if prev_idx >= 0 else None

            # Lexicon states for the run
            run_texts = [turns[ri].get("text") or "" for ri in run_idx]
            states = mood.run_states(run_texts)
            lexicon_flags = {s: 1 if s in states else 0 for s in mood.STATES}

            # Emotion scores from model_emotions (keyed by first GUEST turn index)
            emo_key = (ep_id, first_guest_in_run)
            emo_rec = emap.get(emo_key)
            if emo_rec:
                bands = compute_emotion_bands(emo_rec["emotions"])
            else:
                bands = {col: {"mild": 0.0, "moderate": 0.0, "intense": 0.0} for col in EMOTION_COLUMNS}

            # Build one record per GUEST turn in the run
            for ri_idx, turn_idx in enumerate(run_idx):
                turn = turns[turn_idx]
                text = turn.get("text") or ""
                w = len(text.split())
                is_response = (ri_idx == 0)   # first turn of run = response to prior Gross

                nn_vec = emotion_to_nn_vector(bands)

                yield {
                    "transcript_id": f"{ep_id}_{turn_idx}",
                    "episode_id": ep_id,
                    "guest": rec.get("guest"),
                    "date": rec.get("date"),
                    "turn_index": turn_idx,
                    "speaker": turn.get("speaker"),
                    "text": text,
                    "criteria_version": CRITERIA_VERSION,
                    "submitted_scores": bands,
                    "is_response": is_response,
                    "word_count": w,
                    "role_hint": "guest_run",          # overridden per-speaker below
                    "prior_text": prev_text,
                    "prior_speaker": prev_speaker,
                    "lexicon_flags": lexicon_flags,
                    "nn_input": {
                        "emotion_vector": nn_vec,       # 15-dim
                        "word_count_bucket": wc_bucket(w),
                        "is_response_onehot": [1, 0] if is_response else [0, 1],
                        "lexicon_flags": [lexicon_flags.get(s, 0) for s in sorted(mood.STATES.keys())],
                    },
                }

            # Also emit the Gross response turn as a record (if one exists)
            if resp is not None:
                turn = turns[resp]
                text = turn.get("text") or ""
                w = len(text.split())
                role = roles[resp]
                is_response = (role in RESPONSE_ROLES)   # Gross turns in RESPONSE_ROLES are responses

                # prior = last GUEST turn of the run
                prior_text = (turns[last_guest_in_run].get("text") or "") if last_guest_in_run >= 0 else None
                prior_speaker = "GUEST"

                # Gross turns don't have GoEmotions — use neutral baseline
                bands = {col: {"mild": 0.0, "moderate": 0.0, "intense": 0.0} for col in EMOTION_COLUMNS}
                bands["neutral"] = {"mild": 0.4, "moderate": 0.5, "intense": 0.3}

                nn_vec = emotion_to_nn_vector(bands)
                lexicon_flags = {s: 0 for s in mood.STATES}   # Gross doesn't have lexicon states

                yield {
                    "transcript_id": f"{ep_id}_{resp}",
                    "episode_id": ep_id,
                    "guest": rec.get("guest"),
                    "date": rec.get("date"),
                    "turn_index": resp,
                    "speaker": "GROSS",
                    "text": text,
                    "criteria_version": CRITERIA_VERSION,
                    "submitted_scores": bands,
                    "is_response": True,
                    "word_count": w,
                    "role_hint": role,
                    "prior_text": prior_text,
                    "prior_speaker": prior_speaker,
                    "lexicon_flags": lexicon_flags,
                    "nn_input": {
                        "emotion_vector": nn_vec,
                        "word_count_bucket": wc_bucket(w),
                        "is_response_onehot": [1, 0],
                        "lexicon_flags": [0] * len(mood.STATES),
                    },
                }

            i = j


def build_episode_jsonl(episode_id, records, out_path):
    """Write one JSONL file for an episode."""
    with open(out_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    # Group records by episode
    by_episode = {}
    for rec in iter_transcript_records():
        by_episode.setdefault(rec["episode_id"], []).append(rec)

    print(f"Episodes with turns: {len(by_episode)}")
    total_turns = sum(len(v) for v in by_episode.values())
    print(f"Total turn records: {total_turns}")

    for ep_id, records in by_episode.items():
        out_path = OUT_DIR / f"{ep_id}.jsonl"
        build_episode_jsonl(ep_id, records, out_path)

    print(f"Wrote {len(by_episode)} episode JSONL files to {OUT_DIR}")
    print()
    print("Episode file sizes:")
    sizes = [(ep, len(recs)) for ep, recs in by_episode.items()]
    for ep, n in sorted(sizes, key=lambda x: -x[1])[:5]:
        print(f"  {ep}: {n} turns")
    print("  ...")

    # Write criteria doc
    write_criteria()


def write_criteria():
    content = CRITERIA_INTRO + CRITERIA_ANGRY + CRITERIA_SADNESS + CRITERIA_HAPPINESS + CRITERIA_FEAR + CRITERIA_NEUTRAL + CRITERIA_BANDS + CRITERIA_RESPONSE + CRITERIA_EXAMPLES
    CRITERIA_FILE.write_text(content)
    print(f"Wrote criteria: {CRITERIA_FILE}")


CRITERIA_INTRO = """\
# Emotion Classification Criteria — FreshAir Verify Pipeline v1.1

## Purpose
These criteria are used by a MiniMax/Hermes LLM to verify emotion band scores
assigned to each transcript turn. The LLMs classify:
  - Speaker: GROSS (interviewer) or GUEST (interviewee)
  - Turn type: question, statement, backchannel, clip_setup, furniture, intro
  - is_response: True if this turn is a direct response to the prior speaker

The 28 GoEmotions labels are grouped into these 5 columns one way, everywhere
in this pipeline (see analysis/scripts/emotion_bands.py) - the same grouping
builds the scores shown below, the nn_input preview vector, and is used to
reconstruct the verified vector afterward.

## Emotion Columns
Each turn receives scores for 5 emotion columns, each with 3 intensity bands:

| Column    | Description |
|-----------|-------------|
| anger     | Hostility, frustration, irritation toward person or situation |
| sadness   | Sorrow, loss, disappointment, regret, shame |
| happiness | Joy, amusement, warmth, gratitude, pride, excitement |
| fear      | Anxiety, nervousness, dread, feeling threatened, surprise, confusion |
| neutral   | Baseline engagement — informational, curious, agreeing |

## Band Definitions (per column)

Band thresholds are context-sensitive. The SAME raw score means DIFFERENT things
depending on the emotion column:

| Band     | Anger | Sadness | Happiness | Fear | Neutral |
|----------|-------|---------|-----------|------|---------|
| **mild**     | score 0.10–0.39 | score 0.10–0.39 | score 0.10–0.39 | score 0.10–0.39 | score 0.20–0.59 |
| **moderate** | score 0.40–0.69 | score 0.40–0.69 | score 0.40–0.69 | score 0.40–0.69 | score 0.60–0.79 |
| **intense**  | score 0.70–1.00 | score 0.70–1.00 | score 0.70–1.00 | score 0.70–1.00 | score 0.80–1.00 |

A score of 0 means the band is not present.
Bands are NOT mutually exclusive — a turn can score on multiple bands.

---

## Column-Specific Criteria

"""

CRITERIA_ANGRY = """\
### ANGER

**Mild (0.10–0.39):** Frustration or irritation that is controlled.
- "I'm a little frustrated that this keeps happening."
- "That's a bit annoying."
- "I take issue with that framing."
- Tone: frustrated but still engaged and professional.

**Moderate (0.40–0.69):** Noticeable anger, disapproval, or hostility.
- "That's a completely unfair characterization."
- "I'm angry about what they did."
- "The way he treated her was disgraceful."
- Tone: emotional weight, audible frustration, but not shouting.

**Intense (0.70–1.00):** Strong anger, fury, disgust, or condemnation.
- "I am furious. What they did was unconscionable."
- "This is disgusting — the whole system is corrupt."
- "I have nothing but contempt for this."
- Tone: emphatic, heated, may include moral condemnation.

**What does NOT count as anger:**
- Calm disagreement (→ neutral engaged)
- Disappointment (→ sadness)
- Describing someone else's anger (→ neutral or contextual)

---

"""

CRITERIA_SADNESS = """\
### SADNESS

**Mild (0.10–0.39):** Gentle sorrow, wistfulness, or disappointment.
- "I miss those days, in some ways."
- "It was sad when that ended, but we moved on."
- "I felt a little embarrassed afterwards."
- Tone: soft, reflective, not heavy.

**Moderate (0.40–0.69):** Clear grief, loss, or disappointment.
- "My mother died that year and it shattered me."
- "I regret not speaking up sooner — it haunted me for years."
- "Losing him was the hardest thing I've ever been through."
- Tone: heavy, sincere, may have audible emotion.

**Intense (0.70–1.00):** Overwhelming grief, deep shame, or prolonged sorrow.
- "I still can't talk about it without breaking down."
- "I'm ashamed of who I was back then."
- "The grief never really left me. Every day I feel it."
- Tone: raw, may include crying, long pauses, trembling.

**What does NOT count as sadness:**
- Describing a character's sadness in a book (→ neutral or contextual)
- Brief regret about a decision (→ check if mild, moderate, or intense based on weight)

---

"""

CRITERIA_HAPPINESS = """\
### HAPPINESS

**Mild (0.10–0.39):** Quiet warmth, mild amusement, gentle gratitude.
- "That was fun." / "I enjoyed that."
- "I'm grateful for that experience."
- "It was kind of funny, actually."
- Tone: warm but restrained, subtle smile.

**Moderate (0.40–0.69):** Clear joy, genuine laughter, meaningful gratitude.
- "I love this work — it makes me so happy."
- "When that happened, I just burst out laughing."
- "I'm so thankful for what she did for me."
- Tone: animated, smiling, audible pleasure.

**Intense (0.70–1.00):** Overflowing joy, pride, excitement, overwhelming gratitude.
- "This is a dream come true. I'm pinching myself."
- "I was so proud — my whole family was there."
- "The moment I heard the news I was over the moon."
- Tone: euphoric, bursting, may be tearful with joy.

**What does NOT count as happiness:**
- Polite social warmth without genuine feeling (→ neutral)
- Nervous laughter (→ fear or neutral)
- Relief (→ happiness mild, or neutral)

---

"""

CRITERIA_FEAR = """\
### FEAR

**Mild (0.10–0.39):** Mild anxiety, nervousness, or unease.
- "I'm a little nervous about tomorrow."
- "It was daunting at first, but I got through it."
- "I worried it wouldn't work out."
- Tone: hesitant, concerned but not panicked.

**Moderate (0.40–0.69):** Significant fear, anxiety, or dread.
- "I was terrified they'd find out."
- "I had panic attacks for months after that."
- "It was the most frightening experience of my life."
- Tone: shaky, may have physical signs of anxiety.

**Intense (0.70–1.00):** Overwhelming terror, trauma response, feeling unsafe.
- "I thought I was going to die."
- "I still have nightmares about that night."
- "Every time I think about it, I feel like I can't breathe."
- Tone:惊恐, trembling, may describe hypervigilance or trauma.

**What does NOT count as fear:**
- Intellectual curiosity about a scary topic (→ neutral)
- Describing a character's fear in a film (→ neutral or contextual)
- General unease about a situation (→ mild fear)

---

"""

CRITERIA_NEUTRAL = """\
### NEUTRAL

Neutral is the BASELINE for all turns. It represents engaged informational
discourse without strong emotional colouring. Almost every turn has at least
some neutral score.

**Mild neutral (0.20–0.59):** Factual, explanatory, mildly engaged.
- "The book came out in 2019."
- "So then I moved to New York and started working."
- "That's a fair point, but I'd add something else."
- Tone: steady, informational, professional.

**Moderate neutral (0.60–0.79):** Engaged, curious, agreeable, or reflective.
- "That's exactly right."
- "I see what you mean about that."
- "I'm curious how that played out."
- Tone: actively listening, responsive.

**Intense neutral (0.80–1.00):** Highly engaged, deeply curious, fully present.
- "Tell me more about that moment."
- "I hadn't thought about it that way — this is fascinating."
- "Right, right, and then what happened?"
- Tone: riveted, highly responsive, lots of backchannel energy.

**Note:** High neutral + low other columns = engaged interviewer/interviewee.
**Note:** High neutral + high anger = conflicted (angry but controlled).
**Note:** High neutral + high sadness = grief held with composure.

---

"""

CRITERIA_BANDS = """\
## Band Scoring Rules

1. **Bands are NOT exclusive.** A single turn can score on multiple bands
   across the same or different columns. Example: mild anger + moderate
   sadness = person expressing controlled frustration about a loss.

2. **Score 0 means absence.** Do not assign 0.05 or similar filler scores.
   Either the band is present (≥0.10 for the column's threshold) or it is absent (0).

3. **Use the speaker's own words.** Do not project your reaction onto them.
   If they say "it was fine," that is mild happiness (contentment), not neutral.

4. **Context matters for interpretation.** A guest describing a traumatic event
   with flat affect scores higher on fear/sadness than one who is visibly
   distressed. Use the linguistic cues (word choice, metaphor, repetition)
   and tone cues provided.

5. **Backchannels always score mild neutral (≥0.40) and nothing else.**
   "Yeah," "Right," "Mm-hmm," "Oh" → mild or moderate neutral only.

6. **Questions** typically score moderate to intense neutral (high engagement).

---

"""

CRITERIA_RESPONSE = """\
## is_response Flag

`is_response: true` when this turn is a DIRECT ANSWER or REACTION to the
prior speaker's turn. This is almost always True for:

- Any GROSS turn that follows a GUEST run (she is responding to what the guest said)
- The first GUEST turn in a run (the guest is responding to Terry's prior question)

`is_response: false` for:
- Opening greetings (first turn of episode)
- Station identification, breaks, reintros (furniture)
- Guest turns that are CONTINUATIONS of a prior GUEST turn within the same run
  (the second, third, etc. guest turn in a multi-segment run is NOT a response
   to Terry — it's a continuation)

---

"""

CRITERIA_EXAMPLES = """\
## Annotated Examples

---

**Example 1 — GROSS asks a question**
```
Speaker: GROSS
Text: "So what was it like growing up in that neighborhood?"
Role: question
is_response: true
Prior: [guest intro]
```

Scores:
- anger: mild=0, moderate=0, intense=0
- sadness: mild=0, moderate=0, intense=0
- happiness: mild=0, moderate=0, intense=0
- fear: mild=0, moderate=0, intense=0
- neutral: mild=0.2, moderate=0.6, intense=0.2

Reasoning: Terry is asking a question — high neutral (engaged curiosity),
no strong emotion. Question asking itself is neutral-to-moderate engagement.

---

**Example 2 — GUEST describes grief**
```
Speaker: GUEST
Text: "My father died when I was seven and I didn't really process it
       until I was in my thirties. It's still with me, honestly."
Role: statement
is_response: true
Prior: [GROSS question about childhood]
```

Scores:
- anger: mild=0, moderate=0, intense=0
- sadness: mild=0.2, moderate=0.5, intense=0.3
- happiness: mild=0, moderate=0, intense=0
- fear: mild=0, moderate=0, intense=0
- neutral: mild=0.3, moderate=0.3, intense=0

Reasoning: Explicit mention of father's death + long-lasting unresolved grief.
Moderate sadness (grief that's been processed), intense sadness (still raw).
Mild neutral (composed delivery despite heavy content).

---

**Example 3 — GUEST expresses gratitude/warmth**
```
Speaker: GUEST
Text: "She was incredible. I still think about how generous she was to me
       when I was starting out. I'm so grateful."
Role: statement
is_response: true
Prior: [GROSS: "Tell me about your mentor."]
```

Scores:
- anger: mild=0, moderate=0, intense=0
- sadness: mild=0, moderate=0, intense=0
- happiness: mild=0.3, moderate=0.5, intense=0.1
- fear: mild=0, moderate=0, intense=0
- neutral: mild=0.3, moderate=0.2, intense=0

Reasoning: "grateful" + "incredible" + "generous" = clear happiness/warmth.
Moderate happiness (sincere, not overwhelming). Mild neutral (still narrative).
Intense happiness = 0.1 (not euphoric, just sincere).

---

**Example 4 — GUEST shows controlled anger**
```
Speaker: GUEST
Text: "What they did was inexcusable. I've never been so angry in my life.
       But I had to keep it together because of the kids."
Role: statement
is_response: true
Prior: [GROSS asks about a difficult period]
```

Scores:
- anger: mild=0.2, moderate=0.5, intense=0.3
- sadness: mild=0.1, moderate=0, intense=0
- happiness: mild=0, moderate=0, intense=0
- fear: mild=0, moderate=0, intense=0
- neutral: mild=0.2, moderate=0.3, intense=0

Reasoning: "never been so angry" = moderate-to-intense anger.
"had to keep it together" = controlled, so mild anger present too.
"because of the kids" = mild sadness (protective grief). High neutral (composure).

---

**Example 5 — Backchannel**
```
Speaker: GUEST
Text: "Yeah."
Role: backchannel
is_response: true
Prior: [GROSS: "And then you moved to LA."]
```

Scores:
- anger: mild=0, moderate=0, intense=0
- sadness: mild=0, moderate=0, intense=0
- happiness: mild=0, moderate=0, intense=0
- fear: mild=0, moderate=0, intense=0
- neutral: mild=0.4, moderate=0.2, intense=0

Reasoning: Single-word backchannel = mild neutral minimum. Nothing else applies.

---

## Output Format (for LLM to produce)

This is the exact schema requested by the CRITERIA_SYSTEM_PROMPT in
09b_verify_transcripts.py — keep this section and that prompt in sync; 09c
only reads verified_scores/adjustments/confidence from the response.

```json
{
  "verified_scores": {
    "anger":     { "mild": 0.0, "moderate": 0.5, "intense": 0.3 },
    "sadness":   { "mild": 0.1, "moderate": 0.0, "intense": 0.0 },
    "happiness": { "mild": 0.0, "moderate": 0.0, "intense": 0.0 },
    "fear":      { "mild": 0.0, "moderate": 0.0, "intense": 0.0 },
    "neutral":   { "mild": 0.2, "moderate": 0.3, "intense": 0.0 }
  },
  "adjustments": ["list of any changes made and why"],
  "confidence": "high",
  "notes": "optional brief note"
}
```

`adjustments`: empty list if the submitted scores were left unchanged.
`confidence`: "high" | "medium" | "low" — how certain you are about this classification.
`notes`: optional brief explanation of the key cues that drove any adjustment.
"""


if __name__ == "__main__":
    main()
