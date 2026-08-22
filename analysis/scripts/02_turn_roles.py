#!/usr/bin/env python3
"""Phase 1b: classify GROSS turns by role, recompute style stats on interview talk only.

Motivation: phase 1 n-grams were dominated by show boilerplate (station IDs,
break bookends, reintros). Those are production furniture, not interviewing.
This pass labels every GROSS turn with one role and rebuilds the phrasing
tables excluding furniture.

Roles (first match wins):
  backchannel      <=6 words, no '?'
  station_id       "this is fresh air" / "i'm terry gross" and <=40 words
  break_bookend    break markers and <=40 words
  reintro          "get back to my interview" / "let's reintroduce" and <=40 words
  welcome          "welcome ... to fresh air"
  intro            first GROSS turn of the episode
  clip_setup       sets up archival audio or a reading
  question         contains '?'
  statement        everything else (statement-framed prompts, reactions)

Writes analysis/data/turn_role_stats.json and analysis/02_turn_roles.md.
Stdlib only, streams one episode at a time.
"""

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_CLEAN = ROOT / "freshair_data" / "dialogue_clean.jsonl"
SRC = _CLEAN if _CLEAN.exists() else ROOT / "freshair_data" / "dialogue.jsonl"
DATA_DIR = ROOT / "analysis" / "data"
MD_PATH = ROOT / "analysis" / "02_turn_roles.md"

WORD = re.compile(r"[a-z']+")

STATION_ID = re.compile(r"this is fresh air|i'?m terry gross", re.I)
BREAK_MARK = re.compile(
    r"\b(we'?ll be right back|take a short break|after (a|this|the) break|"
    r"more after a break|back after (a|this|our)|coming up\b)", re.I)
REINTRO = re.compile(
    r"\b(let'?s )?(get|getting|going|come) back to my interview|"
    r"let'?s reintroduce|resume my interview|continue my interview", re.I)
WELCOME = re.compile(r"welcome (back )?to fresh air", re.I)
# Sentence-level furniture: removed before n-gram counting so interstitial
# sentences fused into longer turns do not dominate the phrasing tables.
FURNITURE = re.compile(
    r"this is fresh air|i'?m terry gross|fresh air|i'?m dave davies|"
    r"if you'?re just joining us|welcome (back )?to fresh air|"
    r"(we'?ll|let'?s) (be right back|take a short break|talk more after)|"
    r"more after a break|back after (a|this|our) break|coming up|"
    r"(get|getting|come) back to my interview|let'?s reintroduce|"
    r"my interview with .{0,80}(was|were) recorded|"
    r"my guest (today )?(is|has been)|after we take a|when we come back", re.I)
CLIP_SETUP = re.compile(
    r"\blet'?s (hear|listen to|play)\b|\bwe'?ll hear\b|\bhere'?s\b.*\b(clip|excerpt|recording|tape)\b|"
    r"\b(clip|excerpt|recording|tape)\b.*\bfrom\b|\brecording of\b", re.I)
QUOTE = re.compile(r'["“].{20,}["”]')

BACKCHANNEL = re.compile(
    r"^(yeah|yes|right|mm-hmm|mhm|ok|okay|oh|sure|huh|wow|uh-huh|no|nope|yep|"
    r"i know|exactly|absolutely|sure|good|great|wow|boy|god)\b", re.I)

OPENERS = [
    ("tell me", r"^tell me\b"),
    ("let me ask/start", r"^let me (ask|start|get back|come back|back up)\b"),
    ("i want to ask/talk", r"^i (want|wanted|'?d like) to (ask|talk|get to)\b"),
    ("i'm wondering", r"^i'?m (wondering|curious)\b"),
    ("did you", r"^did you\b"),
    ("do you", r"^do you\b"),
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

# Transitional and tone patterns, recount on interview talk only.
LEXICONS = {
    "transitions": {
        "so (pivot open)": r"^so\b",
        "well, (pivot open)": r"^well\b",
        "now, (pivot open)": r"^now\b",
        "but (pivot open)": r"^but\b",
        "let me ask / come back": r"\blet me (ask|come back|get back|back up|stop you|rephrase)\b",
        "i want to ask / talk about": r"\bi (want|wanted|'?d like) to (ask|talk|get to|come back)\b",
        "before we ...": r"\bbefore (we|we get|we talk|we go|i ask)\b",
        "get/come back to": r"\b(get|come|go|circle|bring it|loop) back (to|around|to that)\b",
        "earlier you said/mentioned": r"\bearlier,? you\b|\byou (mentioned|said|told me) (that|earlier|before)\b",
        "growing up / grew up": r"\b(growing up|grew up|when you were (a|growing))\b",
        "take me back / set the scene": r"\btake me back\b|\bset the scene\b|\btake me to the\b",
        "clip setup": CLIP_SETUP.pattern,
        "thank you": r"\bthank (you|you so much|you very much)\b",
    },
    "hedges_and_disclosure": {
        "you know": r"\byou know\b",
        "kind of / sort of": r"\b(kind|sort) of\b",
        "i mean": r"\bi mean\b",
        "i don't know": r"\bi don'?t know\b",
        "i'm not sure / guessing / wondering": r"\bi'?m (not sure|guessing|wondering|curious)\b",
        "i guess / i gather": r"\bi (guess|gather)\b",
        "i wonder": r"\bi wonder(ed)?\b",
        "i can't imagine": r"\b(can|could)n'?t imagine\b",
        "as somebody who / as a ... who": r"\bas (a|an|somebody|someone|the daughter|the son|a person) (who|with|of)\b",
        "sounds like": r"\bsounds like\b",
        "i should mention / ask": r"\bi should (mention|ask|note|say)\b",
        "in other words": r"\bin other words\b",
    },
    "empathy_and_feeling": {
        "i'm so sorry / i'm sorry": r"\bi'?m so sorry\b|\bi'?m sorry\b",
        "that must have been / must be": r"\bthat must (have|be|feel)\b",
        "what was it like": r"\bwhat was it like\b",
        "how did/does that feel": r"\bhow (did|does|do) (that|it|this) feel\b",
        "did you feel / were you afraid": r"\bdid you feel\b|\bwere you (afraid|scared|worried|tempted)\b",
        "did you ever think / imagine": r"\bdid you ever (think|imagine|believe|wonder)\b",
        "what did you think/feel when": r"\bwhat (did|do) you (think|feel) (when|about)\b",
    },
    "invitation_verbs": {
        "tell me about": r"\btell me (about|more)\b",
        "describe": r"\bdescribe\b",
        "talk about (directive)": r"\btalk (to me )?about\b",
        "walk me through / take me to": r"\b(walk|take|bring) me (through|to|back to)\b",
    },
}


def wc(text):
    return len(text.split())


def words(text):
    return WORD.findall(text.lower())


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def strip_furniture(text):
    """Drop station-ID / break / reintro sentences before n-gram counting."""
    kept = [s for s in SENT_SPLIT.split(text) if not FURNITURE.search(s)]
    return " ".join(kept)


def classify_role(text, wc_n, is_first):
    if wc_n <= 6 and "?" not in text and BACKCHANNEL.match(text.strip()):
        return "backchannel"
    if wc_n <= 40 and STATION_ID.search(text):
        return "station_id"
    if wc_n <= 40 and BREAK_MARK.search(text):
        return "break_bookend"
    if wc_n <= 40 and REINTRO.search(text):
        return "reintro"
    if WELCOME.search(text):
        return "welcome"
    if is_first:
        return "intro"
    if CLIP_SETUP.search(text):
        return "clip_setup"
    if "?" in text:
        return "question"
    return "statement"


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


STOP = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for",
    "that", "this", "these", "those", "is", "was", "are", "were", "be", "been",
    "it", "its", "as", "so", "if", "then", "than", "have", "has", "had",
    "do", "does", "did", "with", "about", "from", "by", "into", "out",
    "there", "here", "what", "how", "when", "why", "who", "where", "which",
    "i", "you", "he", "she", "they", "we", "me", "him", "her", "them", "us",
    "my", "your", "his", "their", "our", "will", "would", "can", "could",
    "just", "like", "not", "no", "yes", "one", "because", "yourself",
}


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    role_counts = Counter()
    role_wc = {}
    opener_counts = Counter()
    opener_guest_wc = {}
    first_words = Counter()
    interview_wc = []
    question_wc = []
    trigrams = Counter()
    content_bigrams = Counter()
    lex_totals = {k: Counter() for k in LEXICONS}
    quote_turns = 0
    interview_total = 0

    for line in open(SRC):
        rec = json.loads(line)
        turns = rec.get("turns") or []
        if not turns:
            continue
        seen_first_gross = False
        for i, t in enumerate(turns):
            if t.get("speaker") != "GROSS":
                continue
            text = t.get("text") or ""
            w = wc(text)
            is_first = not seen_first_gross
            seen_first_gross = True
            role = classify_role(text, w, is_first)
            role_counts[role] += 1
            role_wc.setdefault(role, []).append(w)

            if role in ("question", "statement", "clip_setup"):
                interview_total += 1
                interview_wc.append(w)
                if role == "question":
                    question_wc.append(w)
                opener_counts[classify_opener(text)] += 1
                toks = words(strip_furniture(text))
                if toks:
                    first_words[toks[0]] += 1
                trigrams.update(zip(toks, toks[1:], toks[2:]))
                cb = [t for t in toks if t not in STOP]
                content_bigrams.update(zip(cb, cb[1:]))
                if QUOTE.search(text):
                    quote_turns += 1
                for cat, patterns in LEXICONS.items():
                    for label, pat in patterns.items():
                        if re.search(pat, text, re.I):
                            lex_totals[cat][label] += 1
                nxt = turns[i + 1] if i + 1 < len(turns) else None
                if nxt and nxt.get("speaker") == "GUEST":
                    opener_guest_wc.setdefault(classify_opener(text), []).append(wc(nxt.get("text") or ""))

    stats = {
        "role_counts": {
            r: {"turns": c, "pct": round(100 * c / sum(role_counts.values()), 1),
                "wc": dist_summary(role_wc[r])}
            for r, c in role_counts.most_common()
        },
        "interview_talk": {
            "definition": "roles question + statement + clip_setup",
            "turns": interview_total,
            "quoted_20char_span": {"turns": quote_turns,
                                   "pct": round(100 * quote_turns / interview_total, 1)},
            "wc": dist_summary(interview_wc),
            "question_wc": dist_summary(question_wc),
            "opener_taxonomy": dict(opener_counts.most_common()),
            "first_words_top25": first_words.most_common(25),
            "opener_median_guest_answer_words": {
                k: dist_summary(v)["median"] for k, v in opener_guest_wc.items()
            },
            "opener_n": {k: len(v) for k, v in opener_guest_wc.items()},
        },
        "lexicons": {
            cat: {label: {"turns": c, "pct_of_interview_talk": round(100 * c / interview_total, 1)}
                  for label, c in counts.most_common()}
            for cat, counts in lex_totals.items()
        },
        "ngrams": {
            "top_trigrams": [{"gram": " ".join(g), "count": c} for g, c in trigrams.most_common(40)],
            "top_content_bigrams": [{"gram": " ".join(g), "count": c} for g, c in content_bigrams.most_common(40)],
        },
    }

    (DATA_DIR / "turn_role_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    write_markdown(stats)
    print("wrote", DATA_DIR / "turn_role_stats.json")
    print("wrote", MD_PATH)
    print("roles:", role_counts.most_common())


def md_table(rows, headers):
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def write_markdown(s):
    it = s["interview_talk"]
    n = it["turns"]
    lines = []
    lines.append("# GROSS turns by role (phase 1b)")
    lines.append("")
    lines.append("Generated by `scripts/02_turn_roles.py`. Phase 1 mixed show furniture with interview talk;")
    lines.append("this pass separates them. Role assignment is first-match-wins; guards are word-count")
    lines.append("thresholds so multi-sentence turns that merely mention a break are not misclassified.")
    lines.append("")

    lines.append("## Role distribution")
    lines.append("")
    rows = [[r, v["turns"], f"{v['pct']}%", v["wc"]["median"], v["wc"]["p90"]]
            for r, v in s["role_counts"].items()]
    lines.append(md_table(rows, ["Role", "turns", "share", "median words", "p90 words"]))
    lines.append("")

    lines.append("## Interview talk (question + statement + clip_setup)")
    lines.append("")
    d = it["wc"]
    q = it["question_wc"]
    rows = [
        ["turns", n],
        ["median words", d["median"]],
        ["mean words", d["mean"]],
        ["p90 words", d["p90"]],
        ["median words, question role only", q["median"]],
        ["turns with a 20+ char quoted span", f"{it['quoted_20char_span']['turns']} ({it['quoted_20char_span']['pct']}%)"],
    ]
    lines.append(md_table(rows, ["Metric", "Value"]))
    lines.append("")

    lines.append("### Opener taxonomy (interview talk only)")
    lines.append("")
    rows = [[k, v, f"{100 * v / n:.1f}%"] for k, v in it["opener_taxonomy"].items()]
    lines.append(md_table(rows, ["Opener class", "turns", "share"]))
    lines.append("")
    rows = [[k, it["opener_n"].get(k, 0), it["opener_median_guest_answer_words"].get(k)]
            for k, v in it["opener_taxonomy"].items()]
    lines.append(md_table(rows, ["Opener class", "Q->A pairs", "median answer words"]))
    lines.append("")
    lines.append("### First words (interview talk only)")
    lines.append("")
    lines.append(md_table(it["first_words_top25"], ["first word", "count"]))
    lines.append("")

    for cat, counts in s["lexicons"].items():
        lines.append(f"### Lexicon: {cat} (share of interview talk)")
        lines.append("")
        rows = [[label, v["turns"], f"{v['pct_of_interview_talk']}%"] for label, v in counts.items()]
        lines.append(md_table(rows, ["Phrase pattern", "turns", "share"]))
        lines.append("")

    lines.append("### Top trigrams, interview talk only")
    lines.append("")
    lines.append(md_table([[g["gram"], g["count"]] for g in s["ngrams"]["top_trigrams"]],
                          ["trigram", "count"]))
    lines.append("")
    lines.append("### Top content bigrams, interview talk only")
    lines.append("")
    lines.append(md_table([[g["gram"], g["count"]] for g in s["ngrams"]["top_content_bigrams"]],
                          ["bigram", "count"]))
    lines.append("")

    MD_PATH.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
