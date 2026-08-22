#!/usr/bin/env python3
"""One-time migration: re-key model_emotions.jsonl after the null-id repair.

The checkpoint keys runs as "<episode>:<turn index>". 95 records had id=null,
so 4,040 runs lived under episode None. After 00_dedup_dialogue.py those
records have real ids; this script rewrites the affected checkpoint entries.

Both files stream in the same record order (clean file preserves original
order), and iter_runs yields runs grouped by record in order, so the None
entries in file order map 1:1 onto the null-id records' runs in order.
All scores and response features are unchanged; only episode/key change.
The original checkpoint is kept as model_emotions.prededup.jsonl.

Usage: python3 analysis/scripts/00b_remap_checkpoint.py
"""

import importlib.util
import json
import shutil
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
CKPT = ROOT / "analysis" / "data" / "model_emotions.jsonl"
BACKUP = ROOT / "analysis" / "data" / "model_emotions.prededup.jsonl"
RAW = ROOT / "freshair_data" / "dialogue.jsonl"
CLEAN = ROOT / "freshair_data" / "dialogue_clean.jsonl"

_spec = importlib.util.spec_from_file_location("me", HERE / "04_model_emotions.py")
me = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(me)


def main():
    assert CLEAN.exists(), "run 00_dedup_dialogue.py first"

    # entries with a null episode, in file order
    null_entries, kept_lines, total = [], [], 0
    for line in open(CKPT):
        total += 1
        rec = json.loads(line)
        if rec.get("episode") in (None, ""):
            null_entries.append(rec)
        else:
            kept_lines.append(line)

    # new runs for those records, in order, from the clean file
    null_ids_before = set()
    clean_ids = []
    for raw_line, clean_line in zip(open(RAW), open(CLEAN)):
        r = json.loads(raw_line)
        c = json.loads(clean_line)
        if not r.get("id"):
            null_ids_before.add(c["id"])
            clean_ids.append(c["id"])

    new_runs = [r for r in me.iter_runs() if r["episode"] in null_ids_before]
    assert len(new_runs) == len(null_entries), \
        f"run count mismatch: {len(new_runs)} clean vs {len(null_entries)} checkpoint"

    out = []
    for entry, run in zip(null_entries, new_runs):
        entry["episode"] = run["episode"]
        entry["key"] = run["key"]
        out.append(entry)

    shutil.copy(CKPT, BACKUP)
    with open(CKPT, "w") as f:
        for line in kept_lines:
            f.write(line)
        for entry in out:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    keys = [json.loads(l)["key"] for l in open(CKPT)]
    assert len(keys) == total == 39305, len(keys)
    assert len(set(keys)) == len(keys), "duplicate keys after remap"
    episodes = {json.loads(l)["episode"] for l in open(CKPT)}
    assert None not in episodes and "" not in episodes
    print(f"remapped {len(out)} runs from episode None to {len(set(e['episode'] for e in out))} recovered ids")
    print(f"checkpoint: {total} entries, all keys unique, no null episodes; backup at {BACKUP}")


if __name__ == "__main__":
    main()
