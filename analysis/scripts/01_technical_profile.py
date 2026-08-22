#!/usr/bin/env python3
# ============================================================================
# RECOVERY NOTE (2026-08-22): this file was accidentally deleted with no git
# history or backup. Lines 1-46 below (imports/STOP/OPENERS through the list
# literal) are VERBATIM, recovered from a Claude Code session transcript
# (`sed -n '1,60p'` output captured mid-session). Everything from the closing
# `]` of OPENERS onward is RECONSTRUCTED BY INFERENCE, not recovered text —
# based on `02_turn_roles.py`'s explicit claim to build on this script's job,
# the documented `technical_stats.json` schema in `analysis/data/README.md`,
# and this docstring's own stated outputs. Treat the reconstructed portion as
# a good-faith reproduction of intent, not verified original code.
# ============================================================================
"""Phase 1: technical profile of the Fresh Air corpus.

Streams freshair_data/dialogue.jsonl one episode at a time. Never loads the
full corpus. Stdlib only. Writes:
  analysis/data/technical_stats.json   raw counters and distributions
  analysis/01_technical_profile.md     generated tables from those numbers

Interpretation sections are added to the markdown by hand after review;
this script only emits measured numbers.
"""

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_CLEAN = ROOT / "freshair_data" / "dialogue_clean.jsonl"
SRC = _CLEAN if _CLEAN.exists() else ROOT / "freshair_data" / "dialogue.jsonl"
DATA_DIR = ROOT / "analysis" / "data"
MD_PATH = ROOT / "analysis" / "01_technical_profile.md"

BRACKET = re.compile(r"\[[^\]]*\]")
WORD = re.compile(r"[a-z']+")

STOP = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for",
    "that", "this", "these", "those", "is", "was", "are", "were", "be", "been",
    "being", "it", "its", "as", "so", "if", "then", "than", "have", "has",
    "had", "do", "does", "did", "with", "about", "from", "by", "into", "out",
    "there", "here", "what", "how", "when", "why", "who", "where", "which",
    "i", "you", "he", "she", "they", "we", "me", "him", "her", "them", "us",
    "my", "your", "his", "their", "our", "will", "would", "can", "could",
    "just", "like", "not", "no", "yes", "one", "because", "yourself",
}

# Ordered: first regex that matches the turn's first words wins.
OPENERS = [
    ("tell me", r"^tell me\b"),
    ("let me ask/start", r"^let me (ask|start|get back|come back|back up)\b"),
    ("i want to ask/talk", r"^i (want|wanted|d like) to (ask|talk|get to)\b"),
    ("i'm wondering", r"^i'?m (wondering|curious)\b"),
    ("did you", r"^did you\b"),
    ("do you", r"^do you\b"),
    ("does the/it", r"^does (the|it|your|that)\b"),
    ("were you", r"^were you\b"),
    ("was it/there/that", r"^was (it|there|that|the)\b"),
    ("is there/it/that", r"^is (there|it|that|the)\b"),
    ("are you/there", r"^are (you|there|the)\b"),
    ("can/could you", r"^(can|could) you\b"),
    ("how", r"^how\b"),
    ("what", r"^what\b"),
    ("why", r"^why\b"),
    ("when", r"^when\b"),
    ("where", r"^where\b"),
    ("who", r"^who\b"),
    ("so + question", r"^so (how|what|why|when|did|do|were|was|is|are|can|could|tell|let|i)\b"),
    ("growing up", r"^growing up\b"),
    ("statement lead-in", r"^(you|we|i)\b"),
]


def wc(text):
    return len(text.split())


def clean(text):
    """Strip bracketed stage directions (e.g. "[laughs]") before tokenizing."""
    return BRACKET.sub(" ", text)


def words(text):
    return WORD.findall(clean(text).lower())


def classify_opener(text):
    head = text.strip().lower()
    for label, pat in OPENERS:
        if re.match(pat, head):
            return label
    return "other"


def pctile(sorted_vals, p):
    if not sorted_vals:
        return 0
    k = min(len(sorted_vals) - 1, max(0, round(p / 100 * (len(sorted_vals) - 1))))
    return sorted_vals[k]


def dist_summary(values):
    s = sorted(values)
    n = len(s)
    return {"n": n, "mean": round(sum(s) / n, 1) if n else 0,
            "median": pctile(s, 50), "p10": pctile(s, 10), "p90": pctile(s, 90),
            "max": s[-1] if s else 0}


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    gross_wc, guest_wc = [], []
    opener_counts = Counter()
    first_words = Counter()
    trigrams = Counter()
    content_bigrams = Counter()
    gross_turns = guest_turns = 0

    for line in open(SRC):
        rec = json.loads(line)
        turns = rec.get("turns") or []
        for t in turns:
            speaker = t.get("speaker")
            text = t.get("text") or ""
            if speaker == "GROSS":
                gross_turns += 1
                gross_wc.append(wc(text))
                opener_counts[classify_opener(text)] += 1
                toks = words(text)
                if toks:
                    first_words[toks[0]] += 1
                trigrams.update(zip(toks, toks[1:], toks[2:]))
                cb = [t for t in toks if t not in STOP]
                content_bigrams.update(zip(cb, cb[1:]))
            elif speaker == "GUEST":
                guest_turns += 1
                guest_wc.append(wc(text))

    stats = {
        "gross": {
            "turns": gross_turns,
            "wc": dist_summary(gross_wc),
            "opener_taxonomy": dict(opener_counts.most_common()),
            "first_words_top25": first_words.most_common(25),
        },
        "guest": {
            "turns": guest_turns,
            "wc": dist_summary(guest_wc),
        },
        "ngrams": {
            "top_trigrams": [{"gram": " ".join(g), "count": c} for g, c in trigrams.most_common(40)],
            "top_content_bigrams": [{"gram": " ".join(g), "count": c} for g, c in content_bigrams.most_common(40)],
        },
    }

    (DATA_DIR / "technical_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    write_markdown(stats)
    print(f"GROSS turns: {gross_turns:,}  GUEST turns: {guest_turns:,}")
    print("wrote", DATA_DIR / "technical_stats.json")
    print("wrote", MD_PATH)


def md_table(rows, headers):
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def write_markdown(s):
    lines = []
    lines.append("# Technical profile: word counts, openers, n-grams (phase 1)")
    lines.append("")
    lines.append("Generated by `scripts/01_technical_profile.py` over every raw GROSS/GUEST turn")
    lines.append("(no furniture filtering yet — that split is added in phase 1b, `02_turn_roles.py`).")
    lines.append("")

    g = s["gross"]
    lines.append("## GROSS turns")
    lines.append("")
    d = g["wc"]
    rows = [["turns", g["turns"]], ["median words", d["median"]], ["mean words", d["mean"]],
            ["p10 words", d["p10"]], ["p90 words", d["p90"]], ["max words", d["max"]]]
    lines.append(md_table(rows, ["Metric", "Value"]))
    lines.append("")

    lines.append("### Opener taxonomy")
    lines.append("")
    n = g["turns"] or 1
    rows = [[k, v, f"{100 * v / n:.1f}%"] for k, v in g["opener_taxonomy"].items()]
    lines.append(md_table(rows, ["Opener class", "turns", "share"]))
    lines.append("")

    lines.append("### First words (top 25)")
    lines.append("")
    lines.append(md_table(g["first_words_top25"], ["first word", "count"]))
    lines.append("")

    gu = s["guest"]
    lines.append("## GUEST turns")
    lines.append("")
    d = gu["wc"]
    rows = [["turns", gu["turns"]], ["median words", d["median"]], ["mean words", d["mean"]],
            ["p10 words", d["p10"]], ["p90 words", d["p90"]], ["max words", d["max"]]]
    lines.append(md_table(rows, ["Metric", "Value"]))
    lines.append("")

    lines.append("## N-grams (GROSS turns, all roles including furniture)")
    lines.append("")
    lines.append("### Top trigrams")
    lines.append("")
    lines.append(md_table([[g["gram"], g["count"]] for g in s["ngrams"]["top_trigrams"]],
                          ["trigram", "count"]))
    lines.append("")
    lines.append("### Top content bigrams (stopwords removed)")
    lines.append("")
    lines.append(md_table([[g["gram"], g["count"]] for g in s["ngrams"]["top_content_bigrams"]],
                          ["bigram", "count"]))
    lines.append("")

    MD_PATH.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
