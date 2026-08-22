#!/usr/bin/env python3
"""
Phase 10b: MiniMax-powered dialogue-act + insight classifier.

Reads episode JSONL files from:  analysis/data/dialogue_act_batches/
Writes labeled results to:       analysis/data/dialogue_act_labels/

Each input file is one episode's speaker turns. All of an episode's sentences
are flattened into one ordered list (turn boundaries and speakers marked
inline) and classified in CHUNK_SIZE-sentence batches — a batch can span
MULTIPLE turns, not just sentences within one turn. This is what keeps call
volume down: an average episode has ~94 turns but only ~376 sentences, so
chunking across turn boundaries means ~9-10 calls per episode instead of ~94
(one per turn) — roughly a 90% reduction in total API calls for the same
corpus, plus the system prompt gets re-sent ~10x less often per episode.
MiniMax returns, per sentence:
  - dialogue_act: question | probe | answer | statement | backchannel | other
  - is_insight:   bool, independent of dialogue_act
  - confidence:   high | medium | low

Chunks within an episode are classified concurrently (DIALOGUE_ACT_THREADS
worker threads, default 8).

Usage:
  # Full run (all episodes):
  python3 10b_classify_dialogue_acts.py

  # Smoke test (3 episodes):
  DIALOGUE_ACT_LIMIT=3 python3 10b_classify_dialogue_acts.py

  # Tune concurrency (default 8):
  DIALOGUE_ACT_THREADS=12 python3 10b_classify_dialogue_acts.py
"""

import concurrent.futures
import json
import os
import re
import threading
import time
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT = Path(__file__).resolve().parents[0]
DATA = SCRIPT.parents[0] / "data"
IN_DIR = DATA / "dialogue_act_batches"
OUT_DIR = DATA / "dialogue_act_labels"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── MiniMax API config (mirrors 09b_verify_transcripts.py) ────────────────────
MINIMAX_BASE = "https://api.minimax.io/v1/text/chatcompletion_v2"
MINIMAX_MODEL = "MiniMax-M2.7"
API_KEY = os.environ.get("MINIMAX_API_KEY", "")

CHUNK_SIZE = 40   # sentences per call; a chunk can span multiple turns
THREADS = int(os.environ.get("DIALOGUE_ACT_THREADS", "8"))   # concurrent chunks per episode
DEGRADED_EPISODE_THRESHOLD = 0.2   # if more than this fraction of an episode's sentences fell
                                    # back to defaults, don't write the episode — retry it next
                                    # run instead of silently marking it "done" with junk labels
CIRCUIT_BREAKER_STREAK = 3         # this many degraded episodes in a row -> stop the whole run

DIALOGUE_ACT_CATS = ["question", "probe", "answer", "statement", "backchannel", "other"]

CRITERIA_SYSTEM_PROMPT = """You are a dialogue-act and insight classifier for Fresh Air interview transcript sentences.
For each sentence in a numbered list, assign:
  - dialogue_act: one of question | probe | answer | statement | backchannel | other
  - is_insight: true/false, independent of dialogue_act
  - confidence: high | medium | low

The sentences may span multiple consecutive turns of the same conversation — turn boundaries
and speakers are marked with "--- Turn N | SPEAKER ... ---" headers. Use the surrounding turns
for context (e.g. a question in one turn followed by an answer in the next).

Dialogue act definitions:
  question    - opens a new topic, asks for information not yet given in this exchange
  probe       - a follow-up that digs deeper into what was JUST said (clarify/challenge/"and then?")
  answer      - directly supplies what a preceding question/probe asked for
  statement   - declarative content not framed as a direct answer (scene-setting, commentary,
                reaction, transition, aside)
  backchannel - short acknowledgment/filler that adds no content (yeah, right, mm-hmm, wow, oh, exactly)
  other       - none of the above (housekeeping, inaudible fragment, pure punctuation). Use sparingly.

is_insight definition:
  true  - the sentence states a specific, non-obvious realization, causal explanation, self-revelation,
          or crystallized observation - the kind of line a listener would remember or quote
  false - routine narration, factual filler, procedural detail, or anything not meeting the bar above
  Default to false when uncertain. Any dialogue_act can carry is_insight=true.
  Example true:  "I realized that the reason I kept running from relationships was that I was
                  terrified of becoming my mother."
  Example false: "Then I moved to Chicago and got a job at a radio station."

Output ONLY valid JSON — no explanation, no markdown, no text before or after.
Do not think out loud, do not narrate your reasoning, do not write "Let me analyze...". Your
entire response must be the JSON object and nothing else — the first character must be "{" and
the last character must be "}".
{
  "sentence_labels": [
    {"sentence_index": 0, "dialogue_act": "...", "is_insight": true, "confidence": "high"}
  ]
}
Return EXACTLY one object per input sentence, using the same sentence_index values given below
(0-based position within THIS list, not the original transcript)."""


def flatten_episode_sentences(records):
    """Flatten every turn's sentences into one ordered list, each item carrying
    enough context to build a cross-turn prompt without the full turn record."""
    items = []
    for rec in records:
        for s in rec["sentences"]:
            items.append({
                "turn_index": rec["turn_index"],
                "sentence_index": s["sentence_index"],
                "speaker": rec["speaker"],
                "speaker_role_id": rec["speaker_role_id"],
                "role_hint": rec["role_hint"],
                "is_response": rec["is_response"],
                "text": s["text"],
            })
    return items


def build_episode_chunk_prompt(meta, chunk_items):
    lines = []
    last_turn = None
    for i, item in enumerate(chunk_items):
        if item["turn_index"] != last_turn:
            lines.append(
                f"--- Turn {item['turn_index']} | {item['speaker']} "
                f"(role_hint: {item['role_hint']}, speaker_role_id: {item['speaker_role_id']}, "
                f"is_response: {item['is_response']}) ---"
            )
            last_turn = item["turn_index"]
        lines.append(f"{i}: {item['text']}")
    sentence_block = "\n".join(lines)

    user_content = f"""Classify each sentence below, drawn from consecutive turns of one interview episode.
Turn boundaries and speakers are marked with "--- Turn N | SPEAKER ... ---" headers.

Episode: {meta["episode_id"]} | Guest: {meta["guest"]} | Date: {meta["date"]}

{sentence_block}

Return JSON only, with exactly {len(chunk_items)} entries in "sentence_labels", indexed 0 to
{len(chunk_items) - 1} in the same order as the sentences above. Respond with the JSON object
ONLY — no analysis, no explanation, first character "{{"."""
    return [
        {"role": "system", "content": CRITERIA_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


class MiniMaxAPIError(RuntimeError):
    """MiniMax returned 200 OK with an application-level error in base_resp
    (e.g. rate limit or quota exhaustion) instead of an HTTP error code."""


RATE_LIMIT_MAX_RETRIES = 5
RATE_LIMIT_BASE_DELAY = 3.0   # seconds; doubles each retry (3, 6, 12, 24, 48)

# Shared across all worker threads: when any thread hits a 429/5xx, it sets
# this to a future timestamp so every OTHER thread pauses too before its next
# call, instead of each thread backing off independently while the rest keep
# hammering the API (which just prolongs the rate limit).
_cooldown_lock = threading.Lock()
_cooldown_until = 0.0


def _await_global_cooldown():
    while True:
        with _cooldown_lock:
            remaining = _cooldown_until - time.time()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 1.0))


def _extend_global_cooldown(seconds):
    global _cooldown_until
    with _cooldown_lock:
        _cooldown_until = max(_cooldown_until, time.time() + seconds)


def call_minimax(messages, max_tokens):
    if not API_KEY:
        raise RuntimeError("MINIMAX_API_KEY environment variable not set")

    import urllib.error
    import urllib.request
    payload = {
        "model": MINIMAX_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.1,
        "reasoning_enable": False,  # forces JSON into content field
    }
    req = urllib.request.Request(
        MINIMAX_BASE,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    # Rate limits (429), transient server errors (5xx), and connection-level
    # failures (timeouts, dropped connections) all get the same backoff-and-
    # retry here, separate from the JSON-format retry in classify_episode_chunk.
    # A raw socket/read timeout raises TimeoutError or urllib.error.URLError,
    # NOT HTTPError — catching only HTTPError let sustained-load timeouts sail
    # straight past this protection into a fast failure. On any hit, ALL
    # worker threads pause via the shared cooldown, not just this one.
    delay = RATE_LIMIT_BASE_DELAY
    for attempt in range(RATE_LIMIT_MAX_RETRIES):
        _await_global_cooldown()
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                if attempt == RATE_LIMIT_MAX_RETRIES - 1:
                    raise
                print(f"    [rate limit] HTTP {exc.code} — pausing all workers for {delay:.0f}s")
                _extend_global_cooldown(delay)
                delay *= 2
                continue
            raise
        except (TimeoutError, ConnectionError, urllib.error.URLError) as exc:
            if attempt == RATE_LIMIT_MAX_RETRIES - 1:
                raise
            print(f"    [rate limit] {type(exc).__name__}: {exc} — pausing all workers for {delay:.0f}s")
            _extend_global_cooldown(delay)
            delay *= 2
            continue

        # MiniMax sometimes reports errors (rate limits, quota exhaustion) as
        # a 200 OK response with an embedded base_resp.status_code, instead of
        # an HTTP error code — a plain "choices": null 200 response sails
        # right past HTTPError/URLError handling entirely.
        base_resp = data.get("base_resp") or {}
        status_code = base_resp.get("status_code", 0)
        if status_code:
            status_msg = base_resp.get("status_msg", "unknown error")
            if attempt == RATE_LIMIT_MAX_RETRIES - 1:
                raise MiniMaxAPIError(f"base_resp {status_code}: {status_msg}")
            print(f"    [rate limit] MiniMax {status_code}: {status_msg} — pausing all workers for {delay:.0f}s")
            _extend_global_cooldown(delay)
            delay *= 2
            continue

        break

    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError(f"No choices returned: {data}")
    msg = choices[0].get("message", {})
    content = msg.get("content", "") or ""
    reasoning = msg.get("reasoning_content") or ""
    if content.strip().startswith("{") and "sentence_labels" in content:
        return content.strip()
    if len(reasoning) > len(content):
        return reasoning.strip()
    return content.strip()


def _parse_json(raw: str) -> dict:
    """Robust JSON parser — handles markdown fences, trailing commas, control chars."""
    lines = raw.strip().splitlines()
    if (len(lines) >= 2 and lines[0].startswith("```")
            and lines[-1].startswith("```")):
        raw = "\n".join(lines[1:-1])
    else:
        raw = raw.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start >= 0 and end > start:
        fragment = raw[start:end]
        try:
            return json.loads(fragment)
        except json.JSONDecodeError:
            pass

    cleaned = re.sub(r",\s*([\]}])", r"\1", fragment if "fragment" in dir() else raw)
    cleaned = re.sub(r"[\x00-\x1f\x7f]", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    raise ValueError(f"Could not parse JSON from: {raw[:200]}")


def _default_label():
    return {"dialogue_act": "statement", "is_insight": False, "confidence": "low"}


def classify_episode_chunk(meta, chunk_items):
    """Classify one chunk of (possibly cross-turn) sentences. Returns
    (labels, degraded_local_indices, notes, raw_snippet) — labels is a list
    aligned with chunk_items; degraded_local_indices marks which positions
    fell back to a default because MiniMax never returned a real label."""
    max_tokens = min(6000, max(800, 150 * len(chunk_items)))
    messages = build_episode_chunk_prompt(meta, chunk_items)
    result = {}
    raw = ""
    notes = []

    # Up to 2 attempts: MiniMax occasionally ignores the JSON-only instruction
    # and narrates its reasoning in prose instead — a retry with a sharper
    # nudge recovers most of these without falling back to defaults.
    for attempt in range(2):
        attempt_messages = messages if attempt == 0 else messages + [
            {"role": "user", "content": "That was not valid JSON. Respond again with ONLY "
                                         "the JSON object, starting with \"{\" — no analysis."}
        ]
        try:
            raw = call_minimax(attempt_messages, max_tokens)
        except Exception as exc:
            notes.append(f"CALL FAILED (attempt {attempt + 1}): {exc}")
            raw = ""
            continue
        try:
            result = _parse_json(raw)
            break
        except Exception as exc:
            if attempt == 1:
                notes.append(f"PARSE FAILED: {exc}")

    labels = [None] * len(chunk_items)
    for lab in result.get("sentence_labels", []):
        li = lab.get("sentence_index")
        if li is None or not (0 <= li < len(chunk_items)):
            continue
        dialogue_act = lab.get("dialogue_act")
        if dialogue_act not in DIALOGUE_ACT_CATS:
            dialogue_act = "statement"
        labels[li] = {
            "dialogue_act": dialogue_act,
            "is_insight": bool(lab.get("is_insight", False)),
            "confidence": lab.get("confidence", "low"),
        }

    degraded_local = set()
    for li in range(len(chunk_items)):
        if labels[li] is None:
            labels[li] = _default_label()
            degraded_local.add(li)
            notes.append(f"missing_label:{li}")

    return labels, degraded_local, notes, raw[:500]


def classify_episode(records):
    """Classify every sentence across an entire episode. Chunks span turn
    boundaries (see flatten_episode_sentences), and chunks are classified
    concurrently. Returns (labels_by_key, degraded_keys, notes, raw_snippet)
    where a key is (turn_index, sentence_index)."""
    flat = flatten_episode_sentences(records)
    n = len(flat)
    if n == 0:
        return {}, set(), [], ""

    chunks = [flat[i:i + CHUNK_SIZE] for i in range(0, n, CHUNK_SIZE)]
    meta = {
        "episode_id": records[0]["episode_id"],
        "guest": records[0]["guest"],
        "date": records[0]["date"],
    }

    labels_by_key = {}
    degraded_keys = set()
    all_notes = []
    first_raw = ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=THREADS) as pool:
        future_to_chunk = {pool.submit(classify_episode_chunk, meta, chunk): chunk for chunk in chunks}
        for fut in concurrent.futures.as_completed(future_to_chunk):
            chunk = future_to_chunk[fut]
            labels, degraded_local, notes, raw = fut.result()
            if not first_raw and raw:
                first_raw = raw
            all_notes.extend(notes)
            for local_i, item in enumerate(chunk):
                key = (item["turn_index"], item["sentence_index"])
                labels_by_key[key] = labels[local_i]
                if local_i in degraded_local:
                    degraded_keys.add(key)

    return labels_by_key, degraded_keys, all_notes, first_raw


def run_classification(episode_path: Path, output_path: Path):
    records = [json.loads(l) for l in episode_path.read_text().splitlines()]
    total = len(records)

    if output_path.exists():
        existing = [json.loads(l) for l in output_path.read_text().splitlines()]
        if len(existing) == total:
            print(f"  → Already classified ({len(existing)} turns), skipping")
            return "skipped_done"

    n_sentences = sum(r["n_sentences"] for r in records)
    n_chunks = -(-n_sentences // CHUNK_SIZE) if n_sentences else 0   # ceil div
    print(f"  Classifying {total} turns / {n_sentences} sentences in {episode_path.name} "
          f"({n_chunks} calls, {THREADS} workers) …")

    try:
        labels_by_key, degraded_keys, notes, raw = classify_episode(records)
    except Exception as exc:
        print(f"    [!] episode-level failure: {exc}")
        return "degraded"

    out_records = []
    for rec in records:
        enriched = [
            {**s, **labels_by_key.get((rec["turn_index"], s["sentence_index"]), _default_label())}
            for s in rec["sentences"]
        ]
        out_rec = {**rec}
        out_rec["sentences"] = enriched
        out_rec["dialogue_act_model"] = MINIMAX_MODEL
        out_rec["dialogue_act_version"] = "1.0"
        out_records.append(out_rec)

    degraded = len(degraded_keys)
    degraded_frac = degraded / n_sentences if n_sentences else 0.0
    if degraded_frac > DEGRADED_EPISODE_THRESHOLD:
        print(f"  → {degraded}/{n_sentences} sentences needed a fallback default ({degraded_frac:.0%}) — "
              f"NOT writing output, will retry this episode next run.")
        return "degraded"

    with open(output_path, "w") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())

    print(f"  → {total} turns / {n_sentences} sentences, {degraded} fell back to defaults ({degraded_frac:.0%})")
    return "written"


def main():
    limit = os.environ.get("DIALOGUE_ACT_LIMIT", "")

    episode_files = sorted(IN_DIR.glob("*.jsonl"))
    if limit:
        episode_files = episode_files[: int(limit)]

    print(f"\nDialogue-act classification runner — {len(episode_files)} episode(s)")
    print(f"Input:  {IN_DIR}")
    print(f"Output: {OUT_DIR}\n")

    # If MiniMax is genuinely out of quota (not just a transient blip), every
    # episode will come back "degraded" in a row even after call_minimax's own
    # retries are exhausted. Grinding through the remaining hundreds of
    # episodes in that state wastes time and quota for nothing — stop early
    # and let the caller resume later once quota is available again.
    consecutive_degraded = 0
    for ep_path in episode_files:
        out_path = OUT_DIR / ep_path.name
        status = run_classification(ep_path, out_path)
        if status == "degraded":
            consecutive_degraded += 1
            if consecutive_degraded >= CIRCUIT_BREAKER_STREAK:
                print(f"\n[circuit breaker] {consecutive_degraded} episodes in a row came back "
                      f"degraded — this looks like sustained quota exhaustion, not a transient "
                      f"blip. Stopping early so we don't burn more quota for nothing. Re-run this "
                      f"script later (already-good episodes are skipped automatically).")
                break
        else:
            consecutive_degraded = 0

    print(f"\nDone. Results in {OUT_DIR}/")


if __name__ == "__main__":
    main()
