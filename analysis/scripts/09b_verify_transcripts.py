#!/usr/bin/env python3
"""
Phase 09b: MiniMax-powered verification runner for per-transcript emotion scores.

Reads episode JSONL files from:  analysis/data/verify_transcripts/
Writes verified results to:      analysis/data/verified_transcripts/

Each JSONL record contains one turn with:
  - submitted_scores:  {anger/sadness/happiness/fear/neutral: {mild,moderate,intense}}
  - text, speaker, word_count, role_hint, is_response, criteria_version

For each record, MiniMax is asked to:
  1. Confirm or adjust the submitted emotion band scores (0-1 per band)
  2. Apply the classification criteria from emotion_criteria.md

Usage:
  # Full run (all episodes):
  python3 09b_verify_transcripts.py

  # Smoke test (1 episode):
  VERIFY_LIMIT=1 python3 09b_verify_transcripts.py

  # Check results:
  python3 -c "
    import json
    path = 'analysis/data/verified_transcripts/nx-s1-5876197.jsonl'
    with open(path) as f:
      for i, line in enumerate(f):
        d = json.loads(line)
        adj = d.get('adjustments', {})
        if adj: print(f'turn={d[\"turn_index\"]} adj={adj}')
        if i > 10: break
  "
"""

import json
import os
import re
import time
import sys
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT   = Path(__file__).resolve().parents[0]
DATA     = SCRIPT.parents[0] / "data"
IN_DIR   = DATA / "verify_transcripts"
OUT_DIR  = DATA / "verified_transcripts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── MiniMax API config ────────────────────────────────────────────────────────
MINIMAX_BASE  = "https://api.minimax.io/v1/text/chatcompletion_v2"
MINIMAX_MODEL = "MiniMax-M2.7"
API_KEY       = os.environ.get("MINIMAX_API_KEY", "")

# ── Criteria (inline — kept in sync with emotion_criteria.md) ─────────────────
# Band boundary reference for the LLM:
#   mild:     0.01 – 0.39   (surface trace → noticeable but controlled)
#   moderate: 0.40 – 0.69   (clearly present, sustained)
#   intense:  0.70 – 1.00   (dominant, hard to miss)

CRITERIA_SYSTEM_PROMPT = """You are an emotion classifier for interview transcript turns.
You must output ONLY valid JSON — no explanation, no markdown, no text before or after.
The entire response must be a single JSON object.

Output format:
{
  "verified_scores": {
    "anger":     {"mild": 0-1, "moderate": 0-1, "intense": 0-1},
    "sadness":   {"mild": 0-1, "moderate": 0-1, "intense": 0-1},
    "happiness": {"mild": 0-1, "moderate": 0-1, "intense": 0-1},
    "fear":      {"mild": 0-1, "moderate": 0-1, "intense": 0-1},
    "neutral":   {"mild": 0-1, "moderate": 0-1, "intense": 0-1}
  },
  "adjustments": ["list of any changes made and why"],
  "confidence": "high|medium|low",
  "notes": "optional brief note"
}

Band thresholds (raw = sigmoid_score × label_weight):
  anger.mild     (0.01–0.39):   surface irritation, dismissive tone
  anger.moderate (0.40–0.69):   direct frustration, sharp criticism
  anger.intense  (0.70–1.00):   heated outburst, contempt, moral condemnation
  sadness.mild   (0.01–0.39):   fleeting wistfulness, quiet acknowledgment
  sadness.moderate(0.40–0.69):  sustained grief, significant loss named
  sadness.intense(0.70–1.00):   deep grief, tears, prolonged trauma disclosure
  happiness.mild (0.01–0.39):   brief warmth, polite smile, subtle amusement
  happiness.moderate(0.40–0.69): genuine laugh, expressed gratitude, clear affection
  happiness.intense(0.70–1.00): infectious joy, exclamation of delight
  fear.mild     (0.01–0.39):    nervous hesitation, slight uncertainty
  fear.moderate (0.40–0.69):    clear anxiety, expressed worry
  fear.intense  (0.70–1.00):    terror, dread, panic
  neutral.mild   (0.01–0.39):   backchannel, light acknowledgment ("yeah", "I see")
  neutral.moderate(0.40–0.69):  substantive but emotionally flat discussion
  neutral.intense(0.70–1.00):   deeply engaged intellectual discourse

RULES:
- Output ONLY JSON. Start with { and end with }.
- Keep submitted_scores unchanged unless you have a clear reason to adjust.
- neutral column should almost never be all-zero.
- is_response=True means this turn responds to the other speaker.
- word_count: backchannel≤6, short≤40, medium≤120, long≤250, very_long>250
- confidence: high=clearly correct, medium=some uncertainty, low=text ambiguous or confusing"""


def build_verification_prompt(record: dict) -> list[dict]:
    """Build the conversation messages for one turn verification."""
    speaker  = record["speaker"]
    text     = (record["text"] or "").strip()
    wc       = record["word_count"]
    role     = record["role_hint"]
    is_resp  = record["is_response"]
    prior_t  = (record.get("prior_text") or "").strip()
    prior_sp = record.get("prior_speaker") or "N/A"
    scores   = record["submitted_scores"]
    ver      = record.get("criteria_version", "1.0")

    # Format submitted scores as readable table
    def fmt_scores(s):
        lines = []
        for col in ["anger", "sadness", "happiness", "fear", "neutral"]:
            b = s.get(col, {})
            m  = b.get("mild", 0)
            mo = b.get("moderate", 0)
            i  = b.get("intense", 0)
            lines.append(f"  {col:10s} mild={m:.3f} moderate={mo:.3f} intense={i:.3f}")
        return "\n".join(lines)

    user_content = f"""Verify and adjust emotion scores for this transcript turn.

Episode: {record["episode_id"]} | Guest: {record["guest"]} | Date: {record["date"]}
Turn index: {record["turn_index"]} | Speaker: {speaker} | Word count: {wc}
Role hint: {role} | is_response: {is_resp}
Criteria version: {ver}

Previous turn ({prior_sp}): {prior_t[:150] if prior_t else "(none)"}

Current turn text:
{text}

Submitted emotion scores:
{fmt_scores(scores)}

Verify each column against the text and criteria. If a score is clearly wrong, adjust it.
Output JSON only."""
    return [
        {"role": "system", "content": CRITERIA_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]


def call_minimax(messages: list[dict]) -> str:
    """Call MiniMax Chat API and return the assistant's text content."""
    if not API_KEY:
        raise RuntimeError("MINIMAX_API_KEY environment variable not set")

    import urllib.request
    payload = {
        "model": "MiniMax-M2.7",
        "messages": messages,
        "max_tokens": 1200,
        "temperature": 0.1,
        "reasoning_enable": False,  # forces JSON into content field
    }
    req = urllib.request.Request(
        MINIMAX_BASE,
        data        = json.dumps(payload).encode(),
        headers     = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type":  "application/json",
        },
        method = "POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)

    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError(f"No choices returned: {data}")
    msg = choices[0].get("message", {})
    content   = msg.get("content", "") or ""
    reasoning = msg.get("reasoning_content") or ""
    # Heuristic: if content looks like the JSON we asked for, prefer it
    # (starts with '{', contains "verified_scores")
    # Otherwise fall back to reasoning (which is the full response when reasoning_enable=False
    # and the verbose analysis when reasoning_enable=True)
    if content.strip().startswith("{") and "verified_scores" in content:
        return content.strip()
    if len(reasoning) > len(content):
        return reasoning.strip()
    return content.strip()


def _parse_json(raw: str) -> dict:
    """Robust JSON parser — handles 0 vs 0.0, extra whitespace, trailing commas."""
    # Strip markdown fences
    lines = raw.strip().splitlines()
    if (len(lines) >= 2 and lines[0].startswith("```")
            and lines[-1].startswith("```")):
        raw = "\n".join(lines[1:-1])
    else:
        raw = raw.strip()

    # Attempt 1: direct parse (handles 0.0, 1.0)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Attempt 2: find JSON object boundaries
    start = raw.find("{")
    end   = raw.rfind("}") + 1
    if start >= 0 and end > start:
        fragment = raw[start:end]
        try:
            return json.loads(fragment)
        except json.JSONDecodeError:
            pass

    # Attempt 3: fix common issues and retry
    # Replace trailing commas: "0," → "0, "  (only within {} or [])
    cleaned = re.sub(r",\s*([\]}])", r"\1", fragment if 'fragment' in dir() else raw)
    # Remove control chars
    cleaned = re.sub(r"[\x00-\x1f\x7f]", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    raise ValueError(f"Could not parse JSON from: {raw[:200]}")

def verify_record(record: dict) -> dict:
    """Verify one turn record. Returns dict with verified_scores + metadata."""
    messages = build_verification_prompt(record)
    raw = call_minimax(messages)

    try:
        result = _parse_json(raw)
    except Exception as exc:
        result = {
            "verified_scores": record["submitted_scores"],
            "adjustments":    [f"PARSE FAILED — kept original: {exc}"],
            "confidence":     "low",
            "notes":          "JSON parse failed in verifier",
        }

    # Merge: keep original + add verified + add raw response
    verified = {**record}
    verified["verified_scores"] = result.get("verified_scores", record["submitted_scores"])
    verified["adjustments"]     = result.get("adjustments",     [])
    verified["confidence"]      = result.get("confidence",      "unknown")
    verified["verifier_notes"]  = result.get("notes",           "")
    verified["verifier_raw"]    = raw[:500]   # first 500 chars for audit
    return verified


def run_verification(episode_path: Path, output_path: Path):
    """Verify all records in one episode JSONL file."""
    records = [json.loads(l) for l in episode_path.read_text().splitlines()]
    total   = len(records)
    skipped = 0
    errors  = 0
    adj_count = 0

    if output_path.exists():
        existing = [json.loads(l) for l in output_path.read_text().splitlines()]
        if len(existing) == total:
            print(f"  → Already verified ({len(existing)} turns), skipping")
            return

    print(f"  Verifying {total} turns in {episode_path.name} …")
    verified_records = []
    for i, rec in enumerate(records):
        try:
            vrec = verify_record(rec)
            verified_records.append(vrec)
            if vrec.get("adjustments"):
                adj_count += 1
            # Rate limit: ~5 calls/second max
            if i < total - 1:
                time.sleep(0.22)
        except Exception as exc:
            errors += 1
            rec["verify_error"] = str(exc)[:200]
            verified_records.append(rec)
            print(f"    [!] turn {rec['turn_index']} error: {exc}")

    # Write output
    with open(output_path, "w") as f:
        for vrec in verified_records:
            f.write(json.dumps(vrec) + "\n")
        f.flush()
        os.fsync(f.fileno())

    print(f"  → {len(verified_records)} turns, {adj_count} adjusted, {errors} errors")


def main():
    limit = os.environ.get("VERIFY_LIMIT", "")

    episode_files = sorted(IN_DIR.glob("*.jsonl"))
    if limit:
        episode_files = episode_files[: int(limit)]

    print(f"\nVerification runner — {len(episode_files)} episode(s)")
    print(f"Input:  {IN_DIR}")
    print(f"Output: {OUT_DIR}\n")

    for ep_path in episode_files:
        out_path = OUT_DIR / ep_path.name
        run_verification(ep_path, out_path)

    print(f"\nDone. Results in {OUT_DIR}/")


if __name__ == "__main__":
    main()
