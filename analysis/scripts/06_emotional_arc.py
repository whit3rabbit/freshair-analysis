#!/usr/bin/env python3
"""Phase 2d: emotional-arc statistics ("the rollercoaster") for the skill.

Reads docs/data/emotion_timelines.json (clean ids, per-run cat/heavy/v/p in
time order) and measures how an interview moves:
  A. valence arc      start vs end, swing, where extremes sit
  B. state dwell      consecutive-run streaks per category
  C. transitions      category -> category matrix; regroup-via-neutral rate
  D. recovery         distance from a negative run to the next positive one
  E. heavy timing     heavy-topic deciles and stretch lengths
  F. the close        where the last warm moment sits; final-run category

Unit discipline: dwell and arc use per-episode medians (one interview = one
sample); transitions and decile counts are pooled over runs. No transcript
text is emitted, only counts and positions.

Writes analysis/data/arc_stats.json and analysis/06_emotional_arc.md.
Usage: python3 analysis/scripts/06_emotional_arc.py
"""

import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "data" / "emotion_timelines.json"
DATA_DIR = ROOT / "analysis" / "data"
MD_PATH = ROOT / "analysis" / "06_emotional_arc.md"

NEGATIVE = ("sadness", "fear", "anger")
POSITIVE = ("joy", "warmth")
CATS = ("engaged", "warmth", "joy", "sadness", "anger", "fear", "neutral")


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    return s[min(len(s) - 1, round(p / 100 * (len(s) - 1)))]


def med(vals):
    return round(st.median(vals), 3) if vals else None


def streaks(runs, key):
    """Consecutive-run streaks by key(); returns list of (key, n_runs, span)."""
    out = []
    cur_key, start, n = None, None, 0
    for r in runs:
        k = key(r)
        if k == cur_key:
            n += 1
        else:
            if cur_key is not None:
                out.append((cur_key, n, runs_i_p_end - start))
            cur_key, start, n = k, r["p"], 1
        runs_i_p_end = r["p"]
    if cur_key is not None:
        out.append((cur_key, n, runs_i_p_end - start))
    return out


def main():
    data = json.loads(SRC.read_text())
    eps = data["episodes"]

    # A. valence arc (per episode)
    start_vals, end_vals, swings, min_pos, max_pos, ends_above = [], [], [], [], [], 0
    for e in eps:
        rs = e["runs"]
        n = max(1, len(rs) // 10)
        first = st.mean(r["v"] for r in rs[:n])
        last = st.mean(r["v"] for r in rs[-n:])
        start_vals.append(first)
        end_vals.append(last)
        if last > first:
            ends_above += 1
        vals = [r["v"] for r in rs]
        swings.append(round(max(vals) - min(vals), 3))
        min_pos.append(rs[vals.index(min(vals))]["p"])
        max_pos.append(rs[vals.index(max(vals))]["p"])

    arc = {
        "episodes": len(eps),
        "median_first_decile_valence": med(start_vals),
        "median_final_decile_valence": med(end_vals),
        "episodes_ending_above_start_pct": round(100 * ends_above / len(eps), 1),
        "median_swing": med(swings),
        "swing_p90": pct(swings, 90),
        "median_min_position": med(min_pos),
        "median_max_position": med(max_pos),
    }

    # B. dwell: streak lengths per category (per-episode medians, pooled counts)
    streaks_by_cat = defaultdict(list)
    for e in eps:
        for k, n, span in streaks(e["runs"], lambda r: r["cat"]):
            streaks_by_cat[k].append((n, span))
    dwell = {}
    for k in CATS:
        runs_n = [n for n, _ in streaks_by_cat[k]]
        spans_multi = [s for n, s in streaks_by_cat[k] if n >= 2]
        dwell[k] = {
            "streaks": len(runs_n),
            "median_runs": med(runs_n),
            "p90_runs": pct(runs_n, 90),
            "median_span_multirun": med(spans_multi),
            "share_single_run_pct": round(
                100 * sum(1 for n in runs_n if n == 1) / len(runs_n), 1) if runs_n else None,
        }

    # C. transitions (pooled)
    trans = Counter()
    for e in eps:
        cats = [r["cat"] for r in e["runs"]]
        for a, b in zip(cats, cats[1:]):
            trans[(a, b)] += 1
    total_trans = sum(trans.values())
    to_neutral = sum(v for (a, b), v in trans.items() if b == "neutral")
    neg_to_pos = sum(v for (a, b), v in trans.items()
                     if a in NEGATIVE and b in POSITIVE)
    neg_total = sum(v for (a, b), v in trans.items() if a in NEGATIVE)
    transitions = {
        "total": total_trans,
        "to_neutral_pct": round(100 * to_neutral / total_trans, 1),
        "neg_to_pos_direct_pct_of_neg": round(100 * neg_to_pos / neg_total, 1) if neg_total else None,
        "top_pairs": [
            {"from": a, "to": b, "count": v,
             "pct": round(100 * v / total_trans, 1)}
            for (a, b), v in trans.most_common(12)
        ],
        "from_sadness": [
            {"to": b, "count": v,
             "pct": round(100 * v / sum(w for (a, _), w in trans.items() if a == "sadness"), 1)}
            for (a, b), v in trans.most_common()
            if a == "sadness"
        ],
    }

    # D. recovery: after a negative run, runs until next positive (joy/warmth)
    gaps, via_neutral, never = [], 0, 0
    for e in eps:
        rs = e["runs"]
        for i, r in enumerate(rs):
            if r["cat"] in NEGATIVE:
                gap = None
                for j in range(i + 1, len(rs)):
                    if rs[j]["cat"] in POSITIVE:
                        gap = j - i
                        break
                if gap is None:
                    never += 1
                    continue
                gaps.append(gap)
                if any(rs[j]["cat"] == "neutral" for j in range(i + 1, i + gap + 1)):
                    via_neutral += 1
    recovery = {
        "negative_runs": len(gaps) + never,
        "median_runs_to_positive": med(gaps),
        "p90_runs_to_positive": pct(gaps, 90),
        "never_recovers_pct": round(100 * never / (len(gaps) + never), 1),
        "passes_through_neutral_pct": round(100 * via_neutral / len(gaps), 1) if gaps else None,
    }

    # E. heavy timing
    deciles = Counter()
    heavy_streak_spans, heavy_streak_runs = [], []
    for e in eps:
        rs = e["runs"]
        for r in rs:
            if r["heavy"]:
                deciles[min(9, int(r["p"] * 10))] += 1
        for k, n, span in streaks(rs, lambda r: bool(r["heavy"])):
            if k:
                heavy_streak_runs.append(n)
                heavy_streak_spans.append(span)
    n_heavy = sum(deciles.values())
    heavy = {
        "heavy_runs": n_heavy,
        "decile_share_pct": [round(100 * deciles[d] / n_heavy, 1) for d in range(10)],
        "median_stretch_runs": med(heavy_streak_runs),
        "p90_stretch_runs": pct(heavy_streak_runs, 90),
        "share_in_stretches_ge3_pct": round(
            100 * sum(n for n in heavy_streak_runs if n >= 3) / max(1, sum(heavy_streak_runs)), 1),
        "median_stretch_span": med(heavy_streak_spans),
    }

    # F. the close
    last_warm_pos, final_cats, warm_share_by_decile = [], Counter(), [Counter() for _ in range(10)]
    for e in eps:
        rs = e["runs"]
        warm = [i for i, r in enumerate(rs) if r["cat"] in POSITIVE]
        last_warm_pos.append(rs[warm[-1]]["p"] if warm else None)
        final_cats[rs[-1]["cat"]] += 1
        for r in rs:
            warm_share_by_decile[min(9, int(r["p"] * 10))]["all"] += 1
            if r["cat"] in POSITIVE:
                warm_share_by_decile[min(9, int(r["p"] * 10))]["warm"] += 1
    with_warm = [p for p in last_warm_pos if p is not None]
    close = {
        "episodes_with_any_warm": len(with_warm),
        "median_last_warm_position": med(with_warm),
        "p10_last_warm_position": pct(with_warm, 10),
        "final_run_category_pct": {
            k: round(100 * v / len(eps), 1) for k, v in final_cats.most_common()},
        "warm_share_by_decile_pct": [
            round(100 * d["warm"] / d["all"], 1) if d["all"] else None
            for d in warm_share_by_decile],
    }

    stats = {"arc": arc, "dwell": dwell, "transitions": transitions,
             "recovery": recovery, "heavy": heavy, "close": close}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "arc_stats.json").write_text(json.dumps(stats, indent=2))
    write_markdown(stats)
    print("wrote", DATA_DIR / "arc_stats.json")
    print("wrote", MD_PATH)


def md_table(rows, headers):
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def write_markdown(s):
    L = []
    L.append("# Emotional arc: the rollercoaster in numbers (phase 2d)")
    L.append("")
    L.append("Generated by `scripts/06_emotional_arc.py` from `docs/data/emotion_timelines.json`.")
    L.append("Dwell/arc figures are per-episode medians; transitions/deciles are pooled over runs.")
    L.append("Skill-facing reading: `06_interpretation.md`. No transcript text, only counts.")
    L.append("")

    a = s["arc"]
    L.append("## A. Valence arc")
    L.append("")
    rows = [[k, v] for k, v in a.items()]
    L.append(md_table(rows, ["metric", "value"]))
    L.append("")

    L.append("## B. State dwell (how long a guest stays in one state)")
    L.append("")
    rows = [[k, v["streaks"], v["median_runs"], v["p90_runs"], v["median_span_multirun"],
             f"{v['share_single_run_pct']}%"]
            for k, v in s["dwell"].items()]
    L.append(md_table(rows, ["category", "streaks", "median runs", "p90 runs",
                             "median span (multi-run)", "single-run streaks"]))
    L.append("")

    L.append("## C. Transitions")
    L.append("")
    t = s["transitions"]
    L.append(f"Total transitions: {t['total']}. To neutral: {t['to_neutral_pct']}%. "
             f"Direct negative->positive: {t['neg_to_pos_direct_pct_of_neg']}% of negative exits.")
    L.append("")
    L.append("### Top pairs")
    L.append("")
    rows = [[p["from"], p["to"], p["count"], f"{p['pct']}%"] for p in t["top_pairs"]]
    L.append(md_table(rows, ["from", "to", "count", "share"]))
    L.append("")
    L.append("### Exits from sadness")
    L.append("")
    rows = [[p["to"], p["count"], f"{p['pct']}%"] for p in t["from_sadness"]]
    L.append(md_table(rows, ["to", "count", "share"]))
    L.append("")

    r = s["recovery"]
    L.append("## D. Recovery after a negative run")
    L.append("")
    rows = [[k, v] for k, v in r.items()]
    L.append(md_table(rows, ["metric", "value"]))
    L.append("")

    h = s["heavy"]
    L.append("## E. Heavy-topic timing")
    L.append("")
    rows = [["heavy runs", h["heavy_runs"]],
            ["decile shares", " ".join(f"{v}%" for v in h["decile_share_pct"])],
            ["median stretch (runs)", h["median_stretch_runs"]],
            ["p90 stretch (runs)", h["p90_stretch_runs"]],
            ["share of heavy runs in stretches >=3", h["share_in_stretches_ge3_pct"]],
            ["median stretch span", h["median_stretch_span"]]]
    L.append(md_table(rows, ["metric", "value"]))
    L.append("")

    c = s["close"]
    L.append("## F. The close")
    L.append("")
    rows = [["median last-warm position", c["median_last_warm_position"]],
            ["p10 last-warm position", c["p10_last_warm_position"]],
            ["final-run category", ", ".join(f"{k} {v}%" for k, v in c["final_run_category_pct"].items())],
            ["warm share by decile", " ".join(f"{v}%" for v in c["warm_share_by_decile_pct"])]]
    L.append(md_table(rows, ["metric", "value"]))
    L.append("")

    MD_PATH.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
