"""Headless, non-visual reproduction of colab/freshair_eda_visualization.ipynb.

Loads analysis/data/freshair_training_dialogue_acts.jsonl directly (no Drive
mount) and prints every stat the notebook computes, plus extra data-quality
checks (duplicates, full null rates, DA-fraction sums, dtype dump, leakage
sanity check, explicit class-imbalance numbers) the notebook itself doesn't
run, to confirm the dataset is clean before NN training.
"""
import importlib.util
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "data", "freshair_training_dialogue_acts.jsonl")
assert os.path.exists(DATA_PATH), f"{DATA_PATH} not found"

KEEP_TRAJ = False  # emotion_trajectory not needed for these checks (~330MB as float32)

# GOEMOTIONS_28 must come from 08_build_training_dataset.py, not a hand-copied list -
# it's the literal positional order guest_emotion_vector/emotion_trajectory were written
# in (make_emo28_vector), which does NOT match the alphabetical GoEmotions label order.
_spec = importlib.util.spec_from_file_location("ds08", os.path.join(HERE, "08_build_training_dataset.py"))
_ds08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ds08)
GOEMO = _ds08.GOEMOTIONS_28
DA_CATS = ["question", "probe", "answer", "statement", "backchannel", "other"]
LEX = ["grief_loss", "trauma_fear", "anger", "defensiveness", "triumph_pride",
       "humor_domain", "regret_shame", "affection_gratitude", "guarded_evasive"]

BOOL_COLS = ["g_heavy", "g_insight", "verified", "pg_emp", "pg_hedge", "has_Yi", "has_Yg",
             "t_emp", "t_hedge", "t_pivot", "t_q", "n_heavy"]


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---- 1. stream-load into flat structures ----
section("1. LOAD")

import json

rows, emo_X, emo_next, traj = [], [], [], []
dupe_keys = []
seen_keys = set()
t0 = time.time()
with open(DATA_PATH) as f:
    for i, line in enumerate(f):
        if not line.strip():
            continue
        r = json.loads(line)
        m, X = r["meta"], r["X"]
        Yi, Yg = r.get("Y_interviewer"), r.get("Y_interviewee")
        pg = X.get("prev_gross") or {}

        key = (m["episode_id"], m.get("run_index"))
        if key in seen_keys:
            dupe_keys.append(key)
        seen_keys.add(key)

        row = {
            "episode_id": m["episode_id"], "guest": m.get("guest"),
            "date": m.get("date"), "pos": m.get("episode_position"),
            "run_index": m.get("run_index"),
            "g_wc": X["guest_word_count"], "g_cat": X["guest_folded_category"],
            "g_val": X["guest_valence"], "g_pol": X["guest_polarity"],
            "g_heavy": bool(X["guest_heavy_topic"]),
            "pvt": X.get("personal_vs_topical"), "decile": X.get("run_decile"),
            "g_nsent": X.get("guest_n_sentences"),
            "g_insight": bool(X.get("guest_has_insight", False)),
            "g_insight_frac": X.get("guest_insight_fraction", 0.0),
            "verified": bool(X.get("_verified", False)),
            "pg_wc": pg.get("prev_gross_word_count"),
            "pg_emp": bool(pg.get("prev_gross_empathy", False)),
            "pg_hedge": bool(pg.get("prev_gross_hedge", False)),
        }
        for k in LEX:
            row[f"lex_{k}"] = X["lexicon_states"].get(k, 0)
        daf = X.get("guest_dialogue_act_fractions") or {}
        for k in DA_CATS:
            row[f"gda_{k}"] = daf.get(k, np.nan)

        row["has_Yi"] = Yi is not None
        if Yi:
            row.update({
                "t_role": Yi["interviewer_role"], "t_wc": Yi["interviewer_word_count"],
                "t_emp": bool(Yi["interviewer_empathy"]), "t_hedge": bool(Yi["interviewer_hedge"]),
                "t_pivot": bool(Yi["interviewer_pivot"]), "t_q": bool(Yi["interviewer_has_question"]),
                "t_overlap": Yi.get("interviewer_overlap"), "t_nsent": Yi.get("interviewer_n_sentences"),
                "t_insight_frac": Yi.get("interviewer_insight_fraction", 0.0),
            })
            tdaf = Yi.get("interviewer_dialogue_act_fractions") or {}
            for k in DA_CATS:
                row[f"tda_{k}"] = tdaf.get(k, np.nan)

        row["has_Yg"] = Yg is not None
        if Yg:
            row.update({
                "n_wc": Yg["next_guest_word_count"], "n_cat": Yg["next_guest_folded_category"],
                "n_val": Yg["next_guest_valence"], "n_heavy": bool(Yg["next_guest_heavy"]),
                "n_pol": Yg["next_guest_polarity"],
            })

        rows.append(row)
        emo_X.append(X["guest_emotion_vector"])
        emo_next.append(Yg["next_guest_emotion_vector"] if Yg else [np.nan] * 28)
        if KEEP_TRAJ:
            traj.append(np.asarray(X["emotion_trajectory"], dtype=np.float32))
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1:,} rows  ({time.time() - t0:.0f}s)")

df = pd.DataFrame(rows)
E = np.asarray(emo_X, dtype=np.float32)
EN = np.asarray(emo_next, dtype=np.float32)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["year"] = df["date"].dt.year
for c in BOOL_COLS:
    if c in df:
        df[c] = df[c].astype("boolean")
print(f"\nloaded {len(df):,} samples, {df.episode_id.nunique():,} episodes, "
      f"E={E.shape}, {time.time() - t0:.0f}s total")

# ---- 2. overview / coverage ----
section("2. OVERVIEW")
n = len(df)
print(f"samples                : {n:,}")
print(f"episodes               : {df.episode_id.nunique():,}")
print(f"unique guests          : {df.guest.nunique():,}")
print(f"date range             : {df.date.min().date()} .. {df.date.max().date()}")
print(f"Y_interviewer present  : {df.has_Yi.sum():,} ({df.has_Yi.mean():.1%})")
print(f"Y_interviewee present  : {df.has_Yg.sum():,} ({df.has_Yg.mean():.1%})")
print(f"phase-5 verified       : {df.verified.sum():,} rows "
      f"({df[df.verified].episode_id.nunique()} episodes)  <- expect ~3 episodes")
print(f"heavy-topic runs       : {df.g_heavy.mean():.1%}")
print(f"personal_vs_topical    : {dict(df.pvt.value_counts(dropna=False))}")

# ---- 3. guest signal stats ----
section("3. GUEST SIGNALS (X)")
print("polarity:", dict(df.g_pol.value_counts(normalize=True).round(3)))
mean_act = E.mean(axis=0)
neutral_idx = GOEMO.index("neutral")
keep_idx = [i for i in range(28) if i != neutral_idx]
top1_local = E[:, keep_idx].argmax(axis=1)
top1 = np.asarray(keep_idx)[top1_local]          # map back to true global index
top1_share = np.bincount(top1, minlength=28) / len(top1)
order = np.argsort(mean_act)[::-1]
print("mean GoEmotions activation (top 8):",
      {GOEMO[i]: round(float(mean_act[i]), 4) for i in order[:8]})
order2 = np.argsort(top1_share)[::-1]
print("share of runs where emotion is argmax, neutral excluded (top 8):",
      {GOEMO[i]: round(float(top1_share[i]), 4) for i in order2[:8]})
lex_rates = df[[f"lex_{k}" for k in LEX]].mean().rename(lambda s: s[4:])
print("lexicon flag rates:", dict(lex_rates.round(4)))
gda = df[[f"gda_{k}" for k in DA_CATS]].mean().rename(lambda s: s[4:])
print("guest DA mean fractions:", dict(gda.round(4)))
print(f"guest insight fraction (when >0): median "
      f"{df.loc[df.g_insight_frac > 0, 'g_insight_frac'].median():.3f}")

# ---- 4. Terry (Y_interviewer) stats ----
section("4. TERRY (Y_interviewer)")
yi = df[df.has_Yi].copy()
print(f"n = {len(yi):,}")
print("response role counts:", dict(yi.t_role.value_counts()))
rates = yi[["t_emp", "t_hedge", "t_pivot", "t_q"]].mean()
rates.index = ["empathy", "hedge", "pivot", "has_question"]
print("binary behavior rates:", dict(rates.round(4)))
bands = pd.cut(yi.t_wc, [0, 10, 25, 60, 120, 10_000],
               labels=["<=10", "11-25", "26-60", "61-120", "120+"])
print("length bands:", dict(bands.value_counts(normalize=True).round(3)))
tda = yi[[f"tda_{k}" for k in DA_CATS]].mean().rename(lambda s: s[4:])
print("Terry DA mean fractions:", dict(tda.round(3)))

# ---- 5. X -> Y conditionals ----
section("5. X -> Y CONDITIONALS")
emp_by_cat = yi.groupby("g_cat").t_emp.mean().sort_values(ascending=False)
print("empathy rate by guest emotion:", dict(emp_by_cat.round(4)))
groups = {
    "heavy": yi[yi.g_heavy].t_pivot.mean(), "not heavy": yi[~yi.g_heavy].t_pivot.mean(),
    "grief flag": yi[yi.lex_grief_loss == 1].t_pivot.mean(),
    "no grief": yi[yi.lex_grief_loss == 0].t_pivot.mean(),
}
print("pivot rate by topic weight:", {k: round(float(v), 4) for k, v in groups.items()})
yi["g_wc_dec"] = pd.qcut(yi.g_wc, 10, labels=False, duplicates="drop")
print("median Terry words by guest-length decile:",
      dict(yi.groupby("g_wc_dec").t_wc.median()))
role_mix = (yi.groupby("g_cat").t_role.value_counts(normalize=True)
            .unstack(fill_value=0))
role_mix = role_mix[role_mix.sum().sort_values(ascending=False).index]
print("Terry role mix by guest emotion category:")
print(role_mix.round(3).to_string())
base = yi.t_emp.mean()
MIN_N = 50
lift = {k: float(yi[yi[f"lex_{k}"] == 1].t_emp.mean() - base) for k in LEX
        if (yi[f"lex_{k}"] == 1).sum() >= MIN_N}
print(f"empathy lift over base rate, by lexicon flag (n>={MIN_N}):",
      {k: round(v, 4) for k, v in lift.items()})

# ---- 6. tempo ----
section("6. TEMPO")
dec = yi.groupby("decile")
print("empathy by decile:", dict(dec.t_emp.mean().round(4)))
print("pivot by decile:", dict(dec.t_pivot.mean().round(4)))
print("question by decile:", dict(dec.t_q.mean().round(4)))
print("mean guest valence by decile:", dict(df.groupby("decile").g_val.mean().round(4)))
print("heavy-topic rate by decile:", dict(df.groupby("decile").g_heavy.mean().round(4)))

# ---- 7. outcomes ----
section("7. OUTCOMES (Y_interviewee)")
both = df[df.has_Yi & df.has_Yg].copy()
both["dval"] = both.n_val - both.g_val
both["expand"] = both.n_wc / both.g_wc.clip(lower=1)
comp = pd.DataFrame({
    "after empathy": [both[both.t_emp].dval.mean(), both[both.t_emp].n_heavy.mean(), both[both.t_emp].n_wc.median()],
    "after no empathy": [both[~both.t_emp].dval.mean(), both[~both.t_emp].n_heavy.mean(), both[~both.t_emp].n_wc.median()],
    "after pivot": [both[both.t_pivot].dval.mean(), both[both.t_pivot].n_heavy.mean(), both[both.t_pivot].n_wc.median()],
    "after no pivot": [both[~both.t_pivot].dval.mean(), both[~both.t_pivot].n_heavy.mean(), both[~both.t_pivot].n_wc.median()],
}, index=["delta valence", "next heavy rate", "median next words"])
print(comp.round(3).to_string())
print("NOTE: correlational, not causal.")

# ---- 8. training readiness ----
section("8. TRAINING READINESS")
rng = np.random.default_rng(42)
eps = np.asarray(df.episode_id.unique(), dtype=object)
eps = rng.permutation(eps)
n_ep = len(eps)
tr, va = eps[:int(.8 * n_ep)], eps[int(.8 * n_ep):int(.9 * n_ep)]
te = eps[int(.9 * n_ep):]
sizes = {name: int(df.episode_id.isin(s).sum()) for name, s in
         [("train", tr), ("val", va), ("test", te)]}
print(f"episode split 80/10/10 (n_episodes train/val/test = "
      f"{len(tr)}/{len(va)}/{len(te)}) -> rows: {sizes}")

counts = yi.t_role.value_counts()
w = (len(yi) / (len(counts) * counts)).round(2)
print("\nrole counts (raw):")
print(counts.to_string())
print("role class weights (inverse freq):")
print(w.to_string())

print("\nbinary head base rates and pos_weight:")
for c, lbl in [("t_emp", "empathy"), ("t_hedge", "hedge"), ("t_pivot", "pivot"), ("t_q", "has_question")]:
    p = yi[c].mean()
    print(f"{lbl:13s} base={p:.4f}  n_pos={int(yi[c].sum())}  n_neg={int((~yi[c].fillna(False)).sum())}  "
          f"pos_weight~{(1 - p) / max(p, 1e-9):.2f}")

num = df[df.has_Yi].copy()
feats = ["g_wc", "g_val", "g_heavy", "g_insight_frac", "pos", "pg_wc",
         "gda_answer", "gda_statement", "gda_backchannel", "lex_grief_loss", "lex_humor_domain"]
targs = ["t_emp", "t_pivot", "t_wc", "t_q"]
leak = set(feats) & set(["t_role", "t_wc", "t_emp", "t_hedge", "t_pivot", "t_q", "t_overlap",
                          "t_nsent", "t_insight_frac"] + [f"tda_{k}" for k in DA_CATS])
print(f"\nfeature/target leakage check: {'LEAK: ' + str(leak) if leak else 'no Y_interviewer-derived column in feats — OK'}")
corr = num[feats + targs].astype(float).corr().loc[feats, targs]
print("\nfeature x target correlations:")
print(corr.round(3).to_string())

# ---- 9. extra data-quality checks (not in the notebook) ----
section("9. EXTRA DATA-QUALITY CHECKS")

print(f"duplicate (episode_id, run_index) keys: {len(dupe_keys)}")
if dupe_keys:
    print("  first 10:", dupe_keys[:10])

print("\nfull dtype dump:")
print(df.dtypes.to_string())

print("\nnull rate per column (sorted desc, columns with any nulls):")
null_rate = df.isnull().mean().sort_values(ascending=False)
print(null_rate[null_rate > 0].round(4).to_string())

print("\ngda_* fraction row-sums (should be ~1.0 where present):")
gda_sum = df[[f"gda_{k}" for k in DA_CATS]].sum(axis=1)
gda_present = gda_sum[gda_sum > 0]
print(f"  n rows with any gda_* mass: {len(gda_present):,}")
print(f"  min={gda_present.min():.4f} max={gda_present.max():.4f} mean={gda_present.mean():.4f}")
off = gda_present[(gda_present < 0.99) | (gda_present > 1.01)]
print(f"  rows off from 1.0 by >0.01: {len(off):,}")

print("\ntda_* fraction row-sums (should be ~1.0 where present):")
tda_cols = [f"tda_{k}" for k in DA_CATS if f"tda_{k}" in df.columns]
tda_sum = df[tda_cols].sum(axis=1)
tda_present = tda_sum[tda_sum > 0]
print(f"  n rows with any tda_* mass: {len(tda_present):,}")
print(f"  min={tda_present.min():.4f} max={tda_present.max():.4f} mean={tda_present.mean():.4f}")
off_t = tda_present[(tda_present < 0.99) | (tda_present > 1.01)]
print(f"  rows off from 1.0 by >0.01: {len(off_t):,}")

print(f"\nrows where guest_word_count <= 0: {int((df.g_wc <= 0).sum())}")
print(f"rows where g_val outside [-1, 1]: {int(((df.g_val < -1) | (df.g_val > 1)).sum())}")
print(f"E (guest_emotion_vector) outside [0,1]: {int(((E < 0) | (E > 1)).sum())}")

print("\ndone.")
