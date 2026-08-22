#!/usr/bin/env python3
"""
Phase 10: Sentence-level dialogue-act batch generator.

This script does NOT modify any source data. It reads from:
  - freshair_data/dialogue_clean.jsonl   (original — read only)

And writes to:
  - analysis/data/dialogue_act_batches/<episode_id>.jsonl  (one record per real
    speaker turn: GROSS, HOST, or GUEST — CUE/PREFACE are skipped, they carry
    no real dialogue). Each turn's text is split into sentences; this file is
    fed one-turn-at-a-time to 10b_classify_dialogue_acts.py, which asks
    MiniMax to label every sentence with a dialogue_act and is_insight flag.

Schema (one record per real turn):
  { transcript_id, episode_id, guest, date, turn_index, speaker,
    speaker_role_id,            # 1 = interviewer-side (GROSS/HOST), 2 = interviewee (GUEST)
    role_hint,                  # classify_role() output for GROSS/HOST, "guest_turn" for GUEST
    is_response,                # GROSS/HOST: role_hint in RESPONSE_ROLES.
                                 # GUEST: True iff first GUEST turn of its run.
    word_count,
    prior_text, prior_speaker,  # previous turn (any speaker), for context
    paired_interviewer_turn_index,  # set only on first-GUEST-of-run records:
                                     # the GROSS resp turn_index (or null if none)
    paired_guest_run_turn_index,    # set only on the GROSS resp record:
                                     # the first-guest-of-run turn_index
    sentences: [{sentence_index, text, word_count}, ...],
    n_sentences,
  }

The guest-run/response pairing intentionally replicates 08_build_training_dataset.py's
GROSS-only response detection exactly (bug-compatible): HOST responses are never
picked up as `resp` there either, so a guest run's `Y_interviewer` is already None
upstream for those cases. Keeping this script's pairing identical means
10c_merge_dialogue_acts.py can attach interviewer-side aggregates to
Y_interviewer without re-deriving run boundaries a third way.

Usage:
  python 10_build_dialogue_act_batches.py          # full pass (all episodes)
  FRESHAIR_LIMIT=5 python 10_build_dialogue_act_batches.py  # smoke test
"""

import importlib.util
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
_CLEAN = ROOT / "freshair_data" / "dialogue_clean.jsonl"
SRC = _CLEAN if _CLEAN.exists() else ROOT / "freshair_data" / "dialogue.jsonl"
OUT_DIR = ROOT / "analysis" / "data" / "dialogue_act_batches"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load shared modules ──────────────────────────────────────────────────────
_spec = importlib.util.spec_from_file_location("turn_roles", HERE / "02_turn_roles.py")
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)

_spec2 = importlib.util.spec_from_file_location("guest_mood", HERE / "03_guest_mood.py")
mood = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(mood)


def wc(text):
    return len((text or "").split())


# ── Sentence splitter (stdlib re only — no nltk/spacy) ────────────────────────
_ABBREV = (
    "mr|mrs|ms|dr|prof|sr|jr|st|rev|gen|col|capt|lt|sgt|gov|sen|rep|pres|"
    "messrs|vs|etc|approx|apt|dept|univ|assn|co|corp|inc|ltd|ave|blvd|ft|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
ABBREV_RE = re.compile(r"\b(?:" + _ABBREV + r")\.", re.I)
ACRONYM_RE = re.compile(r"\b(?:[A-Za-z]\.){2,}")
INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")
DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])[\"'’”]?\s+(?=[A-Z0-9\"'‘“])")


def split_sentences(text):
    """Heuristic sentence splitter. Protects common abbreviations, multi-period
    acronyms (U.S., Ph.D.), single-capital initials (George W. Bush), decimals,
    and ellipses before splitting on sentence-ending punctuation followed by a
    capitalized/quoted word. Never drops content — falls back to the whole
    turn as one sentence if splitting finds no valid boundary."""
    text = (text or "").strip()
    if not text:
        return []

    protected = ABBREV_RE.sub(lambda m: m.group(0)[:-1] + "<PD>", text)
    protected = ACRONYM_RE.sub(lambda m: m.group(0).replace(".", "<PD>"), protected)
    protected = INITIAL_RE.sub(lambda m: m.group(1) + "<PD>", protected)
    protected = DECIMAL_RE.sub("<PD>", protected)
    protected = protected.replace("...", "<ELLIPSIS>")

    parts = SENT_SPLIT_RE.split(protected)

    sentences = []
    for part in parts:
        s = part.replace("<PD>", ".").replace("<ELLIPSIS>", "...").strip()
        if not s:
            continue
        if len(s) < 2 and sentences:
            sentences[-1] = sentences[-1] + " " + s
        else:
            sentences.append(s)
    return sentences or [text]


REAL_SPEAKERS = ("GROSS", "HOST", "GUEST")


def iter_turn_records():
    limit = int(os.environ.get("FRESHAIR_LIMIT", "0"))
    seen_eps = 0

    for line in open(SRC):
        if limit and seen_eps >= limit:
            break
        rec = json.loads(line)
        ep_id = rec["id"]
        turns = rec.get("turns") or []
        if not turns:
            continue
        seen_eps += 1
        n = len(turns)

        # roles[] used ONLY for guest-run/response pairing — replicates
        # 08_build_training_dataset.py's GROSS-only classification exactly.
        seen_first_gross = False
        pairing_roles = []
        for t in turns:
            if t.get("speaker") == "GROSS":
                text = t.get("text") or ""
                role = tr.classify_role(text, wc(text), not seen_first_gross)
                seen_first_gross = True
            else:
                role = t.get("speaker")
            pairing_roles.append(role)

        # role_hint[] used for OUTPUT records: GROSS+HOST classified via
        # classify_role (generalized to HOST for display purposes only —
        # this does NOT feed the pairing loop above), GUEST -> "guest_turn".
        seen_first_interviewer = False
        role_hints = [None] * n
        for idx, t in enumerate(turns):
            sp = t.get("speaker")
            if sp in ("GROSS", "HOST"):
                text = t.get("text") or ""
                role_hints[idx] = tr.classify_role(text, wc(text), not seen_first_interviewer)
                seen_first_interviewer = True
            elif sp == "GUEST":
                role_hints[idx] = "guest_turn"

        first_guest_turns = set()
        paired_interviewer = {}   # first_guest_in_run turn_index -> resp turn_index | None
        paired_guest_run = {}     # resp turn_index -> first_guest_in_run turn_index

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
            first_guest_in_run = run_idx[0]
            first_guest_turns.add(first_guest_in_run)

            resp = None
            k = j
            while k < n:
                if turns[k].get("speaker") == "GROSS" and pairing_roles[k] in mood.RESPONSE_ROLES:
                    resp = k
                    break
                if turns[k].get("speaker") == "GUEST":
                    break
                k += 1

            paired_interviewer[first_guest_in_run] = resp
            if resp is not None:
                paired_guest_run[resp] = first_guest_in_run

            i = j

        for idx, t in enumerate(turns):
            sp = t.get("speaker")
            if sp not in REAL_SPEAKERS:
                continue
            text = t.get("text") or ""
            w = wc(text)
            if w == 0:
                continue

            sentences = [
                {"sentence_index": si, "text": s, "word_count": wc(s)}
                for si, s in enumerate(split_sentences(text))
            ]
            if not sentences:
                continue

            prior_idx = idx - 1
            prior_text = (turns[prior_idx].get("text") or None) if prior_idx >= 0 else None
            prior_speaker = turns[prior_idx].get("speaker") if prior_idx >= 0 else None

            if sp == "GUEST":
                is_response = idx in first_guest_turns
            else:
                is_response = role_hints[idx] in mood.RESPONSE_ROLES

            yield {
                "transcript_id": f"{ep_id}_{idx}",
                "episode_id": ep_id,
                "guest": rec.get("guest"),
                "date": rec.get("date"),
                "turn_index": idx,
                "speaker": sp,
                "speaker_role_id": 1 if sp in ("GROSS", "HOST") else 2,
                "role_hint": role_hints[idx],
                "is_response": is_response,
                "word_count": w,
                "prior_text": prior_text,
                "prior_speaker": prior_speaker,
                "paired_interviewer_turn_index": paired_interviewer.get(idx),
                "paired_guest_run_turn_index": paired_guest_run.get(idx),
                "sentences": sentences,
                "n_sentences": len(sentences),
            }


def main():
    by_episode = {}
    for rec in iter_turn_records():
        by_episode.setdefault(rec["episode_id"], []).append(rec)

    print(f"Episodes with turns: {len(by_episode)}")
    total_turns = sum(len(v) for v in by_episode.values())
    total_sentences = sum(r["n_sentences"] for v in by_episode.values() for r in v)
    print(f"Total turn records: {total_turns}")
    print(f"Total sentences: {total_sentences}")

    for ep_id, records in by_episode.items():
        out_path = OUT_DIR / f"{ep_id}.jsonl"
        with open(out_path, "w") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote {len(by_episode)} episode JSONL files to {OUT_DIR}")


if __name__ == "__main__":
    main()
