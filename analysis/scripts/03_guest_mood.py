#!/usr/bin/env python3
"""Phase 2: situational analysis. Classify guest emotional states with a
lexicon + rules classifier, then measure how Gross's next interview turn
shifts after each state.

Method:
- Reuses role classification from 02_turn_roles.py (imported by path).
- A GUEST run is one or more consecutive non-CUE guest segments ending when
  the speaker changes. States are detected anywhere in the run (union).
- The response is the first non-furniture GROSS turn after the run
  (roles: question, statement, backchannel, clip_setup).
- Baseline = same response metrics over ALL runs, not just state-matched ones.
- Validation: top content words per state are printed to stdout for
  coherence checking; no transcript excerpts are written to the report.

Writes analysis/data/mood_stats.json and analysis/03_situational_analysis.md.
Stdlib only.
"""

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
_CLEAN = ROOT / "freshair_data" / "dialogue_clean.jsonl"
SRC = _CLEAN if _CLEAN.exists() else ROOT / "freshair_data" / "dialogue.jsonl"
DATA_DIR = ROOT / "analysis" / "data"
MD_PATH = ROOT / "analysis" / "03_situational_analysis.md"

_spec = importlib.util.spec_from_file_location("turn_roles", HERE / "02_turn_roles.py")
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)

WORD = re.compile(r"[a-z']+")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Multi-label guest-state lexicons. Order irrelevant; a run can hold several.
STATES = {
    "grief_loss": re.compile(
        r"\b(died|dies|death|dead|funeral|passed away|grief|grieving|mourn\w*|"
        r"loss of (my|her|his|their|a)|miss (my|him|her) (mother|father|mom|dad|"
        r"wife|husband|son|daughter|friend|terribly|so much))\b", re.I),
    "trauma_fear": re.compile(
        r"\b(trauma\w*|afraid|scared|terrif\w+|nightmare\w*|horrif\w+|abusive?|"
        r"abused|violence|violent|assault\w*|panic\w*|anxiety|dread\w*)\b", re.I),
    "anger": re.compile(
        r"\b(angry|anger|fury|furious|rage|outrag\w+|infuriat\w+|pissed off|"
        r"resent\w*|disgust\w*)\b", re.I),
    "defensiveness": re.compile(
        r"\b(i disagree|disagree with (that|you|this)|that'?s not (true|right|"
        r"correct|fair|accurate)|i never (said|did|claimed)|that'?s false|"
        r"let me finish|i didn'?t say that|with all due respect|i would dispute)\b", re.I),
    "triumph_pride": re.compile(
        r"\b(proud|pride|triumph\w*|dream come true|best (day|moment) of my life|"
        r"finally made it|achievement|achieved|huge (win|success) for)\b", re.I),
    "humor_domain": re.compile(
        r"\b(laugh\w*|joke\w*|funny|hilarious|kidding|comedy|comedian|humor|"
        r"comedic|punchline\w*)\b", re.I),
    "regret_shame": re.compile(
        r"\b(regret\w*|ashamed|shame|embarrass\w+|guilt\w*|guilty|"
        r"i wish i (had|hadn'?t)|my (mistake|failure)|i failed)\b", re.I),
    "affection_gratitude": re.compile(
        r"\b(grateful|gratitude|i love (you|him|her|them|this|being)|adore|"
        r"beloved|thank you for (that|being|having))\b", re.I),
    "guarded_evasive": re.compile(
        r"\b(i'?d rather not|don'?t want to (talk about|discuss|go into|get into)|"
        r"that'?s (private|personal|off the record|complicated)|no comment|"
        r"pass on that|not going to (talk about|discuss|go into)|"
        r"i won'?t (talk about|discuss|answer))\b", re.I),
}

EMPATHY = [re.compile(p, re.I) for p in tr.LEXICONS["empathy_and_feeling"].values()]
HEDGES = [re.compile(p, re.I) for p in tr.LEXICONS["hedges_and_disclosure"].values()]
PIVOTS = re.compile(r"^(so|well|now|but)\b", re.I)
RESPONSE_ROLES = {"question", "statement", "backchannel", "clip_setup"}


def content_words(text):
    return {t for t in WORD.findall(text.lower()) if t not in tr.STOP and len(t) > 2}


def wc(text):
    return len(text.split())


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return round(len(a & b) / len(a | b), 3)


def run_states(run_texts):
    return {s for s, pat in STATES.items() if any(pat.search(t) for t in run_texts)}


def response_metrics(resp_text, resp_role, run_text, next_guest_wc):
    toks_c = content_words(resp_text)
    return {
        "role": resp_role,
        "wc": wc(resp_text),
        "has_q": "?" in resp_text,
        "empathy": any(p.search(resp_text) for p in EMPATHY),
        "hedge": any(p.search(resp_text) for p in HEDGES),
        "pivot": bool(PIVOTS.match(resp_text.strip())),
        "overlap": jaccard(content_words(run_text), toks_c),
        "next_answer_wc": next_guest_wc,
    }


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    runs_total = 0
    runs_per_state = Counter()
    episodes_per_state = Counter()
    state_metrics = {}   # state -> list of metric dicts
    baseline_metrics = []
    state_top_words = {}  # state -> Counter over run-final turn + matched sentences
    runs_with_no_state = 0

    for line in open(SRC):
        rec = json.loads(line)
        turns = rec.get("turns") or []
        if not turns:
            continue

        seen_first_gross = False
        roles = []
        for t in turns:
            if t.get("speaker") == "GROSS":
                text = t.get("text") or ""
                role = tr.classify_role(text, wc(text), not seen_first_gross)
                seen_first_gross = True
            else:
                role = t.get("speaker")  # GUEST / CUE / HOST / PREFACE
            roles.append(role)

        ep_states = set()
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

            # first non-furniture GROSS turn after the run
            resp = None
            k = j
            while k < n:
                if turns[k].get("speaker") == "GROSS" and roles[k] in RESPONSE_ROLES:
                    resp = k
                    break
                if turns[k].get("speaker") == "GUEST":
                    break  # new run without a gross response; skip
                k += 1

            states = run_states(run_texts)
            runs_total += 1
            if resp is not None:
                resp_text = turns[resp].get("text") or ""
                nxt = turns[resp + 1] if resp + 1 < n else None
                nxt_wc = wc(nxt.get("text") or "") if nxt and nxt.get("speaker") == "GUEST" else None
                m = response_metrics(resp_text, roles[resp], run_text, nxt_wc)
                m["pos"] = round(resp / n, 3)
                baseline_metrics.append(m)
                for s in states:
                    state_metrics.setdefault(s, []).append(m)

            if states:
                for s in states:
                    runs_per_state[s] += 1
                    if s not in ep_states:
                        ep_states.add(s)
                        episodes_per_state[s] += 1
                # top words for validation: matched sentences only
                matched = " ".join(
                    sent for t in run_texts
                    for sent in SENT_SPLIT.split(t)
                    if any(p.search(sent) for p in STATES.values())
                )
                cw = Counter(x for x in content_words(matched) if x not in
                             ("yeah", "know", "think", "said", "just", "really", "like"))
                for s in states:
                    state_top_words.setdefault(s, Counter()).update(cw)
            else:
                runs_with_no_state += 1
            i = j

    # aggregate
    def agg(metrics):
        if not metrics:
            return {}
        n = len(metrics)
        roles_c = Counter(m["role"] for m in metrics)
        wcs = sorted(m["wc"] for m in metrics)
        ovs = sorted(m["overlap"] for m in metrics)
        na = sorted(m["next_answer_wc"] for m in metrics if m["next_answer_wc"] is not None)
        return {
            "n": n,
            "pct_backchannel": round(100 * roles_c.get("backchannel", 0) / n, 1),
            "pct_question": round(100 * roles_c.get("question", 0) / n, 1),
            "pct_statement": round(100 * roles_c.get("statement", 0) / n, 1),
            "pct_clip_setup": round(100 * roles_c.get("clip_setup", 0) / n, 1),
            "median_wc": wcs[n // 2],
            "pct_has_q": round(100 * sum(1 for m in metrics if m["has_q"]) / n, 1),
            "pct_empathy": round(100 * sum(1 for m in metrics if m["empathy"]) / n, 1),
            "pct_hedge": round(100 * sum(1 for m in metrics if m["hedge"]) / n, 1),
            "pct_pivot_open": round(100 * sum(1 for m in metrics if m["pivot"]) / n, 1),
            "median_overlap": round(ovs[len(ovs) // 2], 3),
            "median_next_answer_wc": na[len(na) // 2] if na else None,
            "mean_pos": round(sum(m["pos"] for m in metrics) / n, 3),
        }

    baseline = agg(baseline_metrics)
    per_state = {s: agg(ms) for s, ms in state_metrics.items()}

    stats = {
        "method": {
            "unit": "guest run (consecutive GUEST segments)",
            "response": "first non-furniture GROSS turn after run",
            "baseline": "all runs with a response",
            "runs_total": runs_total,
            "runs_no_state": runs_with_no_state,
        },
        "state_prevalence": {
            s: {"runs": c, "pct_of_runs": round(100 * c / runs_total, 1)}
            for s, c in runs_per_state.most_common()
        },
        "baseline_response": baseline,
        "per_state_response": per_state,
        "state_top_words": {s: c.most_common(12) for s, c in state_top_words.items()},
    }

    (DATA_DIR / "mood_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    write_markdown(stats)

    print("runs:", runs_total, "no-state runs:", runs_with_no_state)
    for s, c in runs_per_state.most_common():
        print(f"{s}: {c} runs ({100 * c / runs_total:.1f}%)  top words:",
              ", ".join(w for w, _ in stats["state_top_words"][s][:10]))
    print("wrote", DATA_DIR / "mood_stats.json")
    print("wrote", MD_PATH)


def md_table(rows, headers):
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def write_markdown(s):
    lines = []
    lines.append("# Situational analysis: guest states and Gross's response (phase 2)")
    lines.append("")
    lines.append("Generated by `scripts/03_guest_mood.py`. Multi-label lexicon classifier over guest")
    lines.append("runs; response = first non-furniture GROSS turn after the run. Baseline is the same")
    lines.append("metrics across all runs, so read each cell as lift against the baseline row.")
    lines.append("Lexicon classifiers over- and under-fire; treat small deltas as noise. States are")
    lines.append("domain-flavored (e.g. humor_domain fires on comedian profession talk, not only jokes).")
    lines.append("")

    m = s["method"]
    lines.append(f"Guest runs: {m['runs_total']}, runs matching no state lexicon: {m['runs_no_state']}.")
    lines.append("")

    lines.append("## State prevalence")
    lines.append("")
    rows = [[st, v["runs"], f"{v['pct_of_runs']}%"] for st, v in s["state_prevalence"].items()]
    lines.append(md_table(rows, ["State", "runs", "share of runs"]))
    lines.append("")

    b = s["baseline_response"]
    lines.append("## Response form after each state")
    lines.append("")
    hdr = ["state", "n", "backch%", "question%", "statement%", "clip%", "med wc", "'?'%", "empathy%", "hedge%", "pivot%", "med overlap", "med next ans", "mean pos"]
    rows = [["BASELINE", b["n"], b["pct_backchannel"], b["pct_question"], b["pct_statement"],
             b["pct_clip_setup"], b["median_wc"], b["pct_has_q"], b["pct_empathy"],
             b["pct_hedge"], b["pct_pivot_open"], b["median_overlap"], b["median_next_answer_wc"], b["mean_pos"]]]
    for st, v in s["per_state_response"].items():
        rows.append([st, v["n"], v["pct_backchannel"], v["pct_question"], v["pct_statement"],
                     v["pct_clip_setup"], v["median_wc"], v["pct_has_q"], v["pct_empathy"],
                     v["pct_hedge"], v["pct_pivot_open"], v["median_overlap"], v["median_next_answer_wc"], v["mean_pos"]])
    lines.append(md_table(rows, hdr))
    lines.append("")
    lines.append("Column notes: backch/question/statement/clip = share of her response turns by role;")
    lines.append("med wc = median response words; '?'% = response contains a question mark;")
    lines.append("empathy% = response hits an empathy lexicon pattern; hedge% = hedge lexicon hit;")
    lines.append("pivot% = opens with so/well/now/but; med overlap = Jaccard overlap of content words")
    lines.append("between guest run and her response (topic stickiness); med next ans = median words of")
    lines.append("the guest turn after her response; mean pos = mean normalized position of the response")
    lines.append("in its episode (0.5 = middle), included to expose position artifacts.")
    lines.append("")

    lines.append("## Top content words in state-matched sentences (classifier validation)")
    lines.append("")
    for st, words in s["state_top_words"].items():
        lines.append(f"- **{st}**: " + ", ".join(w for w, _ in words))
    lines.append("")

    MD_PATH.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
