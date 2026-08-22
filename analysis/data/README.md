# analysis/data — file reference

Every artifact produced by `analysis/scripts/*.py`, in pipeline order. For narrative findings
see `analysis/00_SUMMARY.md` and the numbered `analysis/0N_*.md` reports; for the training
dataset's design rationale see `analysis/08_training_dataset_design.md`. This file documents
what's actually on disk in this directory: what each file is, how it's produced, and its schema.

**If you just want the training data:** `freshair_training_dialogue_acts.jsonl` is the current
final output — one JSON object per guest-run exchange, with verified emotion scores and
dialogue-act/insight annotations merged in. Schema is in [Final dataset schema](#final-dataset-schema-freshair_training_dialogue_actsjsonl)
below.

Source transcripts live in `freshair_data/` (repo root, not here): `dialogue_clean.jsonl` is
1,916 episode records, 1,071 with parsed turns (118,048 turns total: 54,181 GUEST, 43,072
GROSS, 17,704 CUE, 3,085 HOST, 6 PREFACE). Everything below derives from that file.

## Pipeline status at a glance

**Note (2026-08-22):** this table describes the pipeline's designed/historical completeness, not
necessarily what's present on disk in this checkout right now — `analysis/scripts/00`–`12` were
accidentally deleted and partially recovered/reconstructed, and only some of `analysis/data/` has
been restored since (the final training dataset, phase 7, phase 13, and phase 1). See
`CLAUDE.md`'s "Repo state" for the current accurate picture of what actually exists on disk.

| Phase | Script(s) | Output | Status |
|---|---|---|---|
| 1 | `01_technical_profile.py` | `technical_stats.json` | complete |
| 1b | `02_turn_roles.py` | `turn_role_stats.json` | complete |
| 2 | `03_guest_mood.py` | `mood_stats.json` | complete |
| 2b | `04_model_emotions.py` | `model_emotions.jsonl` | complete |
| 3 | `06_emotional_arc.py` | `arc_stats.json` | complete |
| — | `07a`/`07b` (Claude-Haiku guest-state verification) | `verify_batches/`, `verify_results/` | **partial** — only batch 0 of 107 aggregated |
| 4 | `08_build_training_dataset.py` | `freshair_training_dataset.jsonl` | complete |
| 5 | `09`/`09b`/`09c` (MiniMax emotion verification) | `verify_transcripts/`, `verified_transcripts/`, `freshair_training_verified.jsonl` | **smoke test only** — 3 of 1,071 episodes verified |
| 6 | `10`/`10b`/`10c` (MiniMax dialogue-act + insight labeling) | `dialogue_act_batches/`, `dialogue_act_labels/`, `freshair_training_dialogue_acts.jsonl` | **complete** — all 1,071 episodes |
| 7 | `12_prepare_training_features.py` | `freshair_training_features.jsonl`, `training_weights.json`, `episode_splits.json` | complete |

Two independent LLM-verification passes exist over the same corpus (phase 07 via Claude Haiku
harness agents, phase 5 via MiniMax on emotion bands) and only the phase 5 one was carried
through to a merge step; both are effectively superseded by the dialogue-act pass (phase 6),
which is the only one run to full completion. Don't delete the partial ones — they're cheap
reference points if the verification approach is revisited.

---

## Files by phase

### Phase 1 — technical profile
**`technical_stats.json`** — corpus-wide n-grams, question openers, word-count distributions
from raw GROSS/GUEST turns. Produced by `01_technical_profile.py`, stdlib only.

### Phase 1b — turn roles
**`turn_role_stats.json`** — every GROSS turn classified into one role (backchannel,
station_id, break_bookend, reintro, welcome, intro, clip_setup, question, statement) plus
phrasing-lexicon hit rates on interview talk only. Produced by `02_turn_roles.py`.

### Phase 2 — guest mood (lexicon classifier)
**`mood_stats.json`** — 9-state multi-label lexicon classifier over guest runs (grief_loss,
trauma_fear, anger, defensiveness, triumph_pride, humor_domain, regret_shame,
affection_gratitude, guarded_evasive), plus Terry's response-form stats per state vs baseline.
Produced by `03_guest_mood.py`.

### Phase 2b — GoEmotions model
**`model_emotions.jsonl`** — one record per guest run: `{key: "<episode_id>:<run_index>",
episode, emotions: {28 GoEmotions labels → sigmoid score}, cat, states}`. 33 MB, ~37k records.
Produced by `04_model_emotions.py` (`SamLowe/roberta-base-go_emotions`, repo `.venv`),
checkpointed/resumable — rerun this first if `dialogue_clean.jsonl` changes.
- `model_emotions.prededup.jsonl` — pre-dedup checkpoint from before `00b_remap_checkpoint.py`
  re-keyed records after `dialogue_clean.jsonl`'s null-ID repair. Historical, not consumed by
  anything downstream.
- `model_emotions_smoke.jsonl` — small smoke-test checkpoint (`FRESHAIR_LIMIT` env var run).

**`emotion_model_stats.json`** — corpus-wide summary stats over the GoEmotions vectors (label
prevalence, lexicon-state cross-validation). Produced by `04_model_emotions.py`.

### Phase 3 — emotional arc
**`arc_stats.json`** — episode-level emotional-arc statistics: valence arc, state dwell time,
transitions, recovery, heavy-topic timing. Produced by `06_emotional_arc.py` from the emotion
timelines (which itself reads the phase 2b checkpoint, no re-inference).

### Guest-state verification (Claude Haiku harness pass — partial)
**`verify_batches/`** — 107 files (`batch_NNN.json`), 10 episodes each, built by
`07a_build_verify_batches.py` for a harness-agent (Claude Haiku, low effort) verification pass
over the phase-2 lexicon classifier's guest-state labels.
**`verify_results/`** — only `batch_000.json` exists: this verification pass was only smoke
tested, never run to completion. `07b_aggregate_verification.py` would score agreement/confusion
matrices from `verify_results/` if it were finished.

### Phase 4 — training dataset (base)
**`freshair_training_dataset.jsonl`** — 127 MB, 37,271 samples, 1,066 episodes. One JSON object
per guest-run exchange: `{meta, X, Y_interviewer, Y_interviewee}`. Built by
`08_build_training_dataset.py` from `dialogue_clean.jsonl` + `model_emotions.jsonl` +
`mood_stats.json`. Full schema (before the phase 5/6 additions below) is documented in
`analysis/08_training_dataset_design.md`.
**`freshair_training_smoke.jsonl`** — small `FRESHAIR_LIMIT` smoke-test output from the same
script, not part of the real pipeline.

### Phase 5 — MiniMax emotion-score verification (smoke test only)
**`verify_transcripts/`** — 3 episode files, one record per speaker turn (GROSS + GUEST), each
with a submitted 5-column × 3-band emotion-score guess (`anger/sadness/happiness/fear/neutral`
× `mild/moderate/intense`), built by `09_build_verify_transcripts.py`. Criteria doc:
`emotion_criteria.md` (also written by this script).
**`verified_transcripts/`** — the same 3 episodes with MiniMax-verified/corrected band scores,
from `09b_verify_transcripts.py`.
**`freshair_training_verified.jsonl`** — 128 MB, 37,271 samples (same count as the base
dataset — unmatched samples pass through unchanged). `09c_merge_verified.py` reconstructs a
28-dim emotion vector from the verified 5×3 bands for any sample whose guest run matches one of
the 3 verified episodes (140 samples corrected in the last full run of this merge; the rest
carry `X._verified: false` and keep the original GoEmotions vector).

### Phase 6 — dialogue-act + insight labeling (complete, all 1,071 episodes)
**`dialogue_act_batches/`** — 1,071 episode files (111 MB total), one record per real speaker
turn (GROSS/HOST/GUEST — CUE/PREFACE excluded, they're not real dialogue), each turn's text
split into sentences. Built by `10_build_dialogue_act_batches.py`. Record schema:

| Field | Type | Description |
|---|---|---|
| `transcript_id` | str | `"<episode_id>_<turn_index>"` |
| `speaker` | str | GROSS \| HOST \| GUEST |
| `speaker_role_id` | int | 1 = interviewer-side (GROSS/HOST), 2 = interviewee (GUEST) |
| `role_hint` | str | `classify_role()` output for GROSS/HOST turns; `"guest_turn"` for GUEST |
| `is_response` | bool | GROSS/HOST: role in the response-role set. GUEST: first turn of its run |
| `paired_interviewer_turn_index` | int\|null | Set on the first-GUEST-of-run record: the matching GROSS response's turn_index |
| `paired_guest_run_turn_index` | int\|null | Set on the GROSS response record: the guest run's first turn_index |
| `sentences` | list | `[{sentence_index, text, word_count}, ...]` |

**`dialogue_act_labels/`** — the same 1,071 files (151 MB total) with each `sentences[]` entry
enriched with `dialogue_act`, `is_insight`, `confidence`. Built by
`10b_classify_dialogue_acts.py` (MiniMax, one call per ~40-sentence chunk spanning multiple
turns — 100,338 turns / 402,247 sentences classified in roughly 10,000 calls, not one call per
turn). Corpus-wide label distribution:

| `dialogue_act` | Share | Definition |
|---|---|---|
| `statement` | 71.6% | Declarative content not framed as a direct answer |
| `answer` | 8.6% | Directly supplies what a preceding question/probe asked for |
| `question` | 6.5% | Opens a new topic |
| `backchannel` | 6.1% | Short acknowledgment/filler ("yeah", "mm-hmm") |
| `other` | 5.6% | Show furniture, song lyrics, splitter artifacts — not real dialogue content |
| `probe` | 1.5% | Follow-up that digs into what was just said |

`is_insight` is true for 12.0% of sentences (independent of `dialogue_act` — any category can
carry it).

**`freshair_training_dialogue_acts.jsonl`** — 146 MB, 37,271 samples, the final output. Reads
`freshair_training_verified.jsonl` + `dialogue_act_labels/*.jsonl`, adds aggregated per-sample
dialogue-act/insight fields. Built by `10c_merge_dialogue_acts.py`. Full schema below.

### Phase 7 — training-readiness fixes
`11_data_quality_check.py` (headless, non-visual reproduction of
`colab/freshair_eda_visualization.ipynb`) confirmed `freshair_training_dialogue_acts.jsonl` is
structurally clean (0 duplicate `(episode_id, run_index)` keys, no out-of-range values,
dialogue-act fractions sum to 1.0) but surfaced training-readiness gaps, fixed here:

**`freshair_training_features.jsonl`** — 37,271 samples, same shape/grain as
`freshair_training_dialogue_acts.jsonl`, built by `12_prepare_training_features.py`, with three
changes:
- `X.personal_vs_topical` nulls (83.85% of rows) replaced with the explicit string `"unknown"` —
  it was a bare `NaN` before, which silently breaks `groupby`/`.mean()` and gives no explicit
  "missing" signal.
- `X.guest_verified` / `X.guest_confidence` added — promoted from `X._verified` / `X._confidence`
  under clearer names so a training script can filter/downweight samples by label confidence
  instead of treating the ~99.7%-unverified `guest_emotion_vector` as equally trustworthy
  ground truth as the 140 MiniMax-verified samples. No label values changed.
- `X.guest_polarity` is left as-is: 99.9% `"neutral"` in this corpus (near-zero variance) — not
  fixed (that's a modeling choice, not a data defect), just flagged here and in
  `training_weights.json`'s `note` field so it isn't burned as a feature slot unknowingly.
  Likewise `guest_dialogue_act_fractions`/`interviewer_dialogue_act_fractions` are compositional
  (sum to ~1.0 per row, linearly dependent) — fine for an NN, drop one category if ever used in a
  linear/GLM head.

**`training_weights.json`** — `t_role` inverse-frequency class weights and, per binary head
(`interviewer_empathy`/`hedge`/`pivot`/`has_question`), base rate, positive/negative counts, and
`pos_weight` for `BCEWithLogitsLoss`. The imbalance (empathy base rate 1.42%, pos_weight≈69;
`clip_setup` role 11.4x rarer than `statement`) reflects genuine Terry behavior, not a data
defect — the fix is to weight the loss at training time, not resample or duplicate rows.

**`episode_splits.json`** — the episode-level 80/10/10 split (`np.random.default_rng(42)`,
852/107/107 episodes, 30034/3626/3611 rows), frozen to fixed episode-ID lists so every future
training run uses the identical split instead of silently drifting if split logic is re-run.

**Not fixed here, scoped as a follow-up**: expanding phase-5 LLM emotion-label verification
beyond the current 3/1,071 episodes. `verify_batches/` already has ~107 ten-episode batches
ready; only 1 has been scored. Full coverage needs ~106 more Claude Haiku verification passes
plus re-running `09b`→`09c`→`10c` to fold results back in — a sizable separate effort.

---

## Final dataset schema (`freshair_training_dialogue_acts.jsonl`)

One JSON object per line, one line per guest-run exchange (37,271 total, 1,066 episodes).

### `meta`
| Field | Type |
|---|---|
| `episode_id` | str |
| `run_index` | int — turn index of this guest run's first turn |
| `guest` | str |
| `date` | str |
| `episode_position` | float — normalized position in episode, 0-1 |

### `X` — context before Terry's response
Original fields (from phase 4, see `08_training_dataset_design.md` for detail):
`guest_word_count`, `guest_emotion_vector` (float[28]), `guest_folded_category`,
`guest_folded_onehot` (float[7]), `guest_valence`, `guest_polarity`, `guest_heavy_topic`,
`lexicon_states` (9 binary flags), `personal_vs_topical`, `run_decile`, `prev_gross`,
`emotion_trajectory` (float[10][28]).

Added by phase 5 (`09c`): `_guest_emotion_vector_original` (pre-verification vector, kept for
audit), `_verified` (bool), `_adjustments`, `_confidence` — only meaningful when `_verified` is
true; `guest_emotion_vector`/`guest_folded_category`/`guest_folded_onehot`/`guest_valence`/
`guest_polarity` are replaced in place when verified.

Added by phase 6 (`10c`):
| Field | Type | Description |
|---|---|---|
| `guest_dialogue_act_fractions` | dict[str→float] | Share of the guest run's sentences in each of the 6 dialogue-act categories, sums to 1.0 |
| `guest_has_insight` | bool | Any sentence in the guest run tagged `is_insight` |
| `guest_insight_fraction` | float | Share of sentences tagged `is_insight` |
| `guest_n_sentences` | int | Denominator used above |
| `_dialogue_acts_verified` | bool | Whether a match was found in `dialogue_act_labels/` — if false, none of the four fields above are present |

### `Y_interviewer` — how Terry responded (null if no Gross response was found)
Original fields: `interviewer_role`, `interviewer_role_onehot` (float[5]),
`interviewer_word_count`, `interviewer_empathy`, `interviewer_hedge`, `interviewer_pivot`,
`interviewer_has_question`, `interviewer_overlap`, `interviewer_position`.

Added by phase 6 (`10c`), same shape as the `X`-side fields with an `interviewer_` prefix:
`interviewer_dialogue_act_fractions`, `interviewer_has_insight`, `interviewer_insight_fraction`,
`interviewer_n_sentences`, `_dialogue_acts_verified`.

### `Y_interviewee` — how the guest responded next (null for an episode's final guest run)
`next_guest_word_count`, `next_guest_emotion_vector` (float[28]), `next_guest_folded_category`,
`next_guest_valence`, `next_guest_heavy`, `next_guest_polarity`. Not touched by phase 5 or 6 —
still the original phase-4 values.

### Top level
`_verified` — bool, phase 5 (emotion) verification match flag. (`_dialogue_acts_verified` lives
one level down, inside `X`/`Y_interviewer`, since phase 6 verification is per-side.)

---

## Known limitations

- **Phase 5 (emotion verification) only covers 3 of 1,071 episodes.** Nearly every sample's
  `guest_emotion_vector` is still the raw GoEmotions output, not MiniMax-verified. Phase 6
  (dialogue acts) is the only LLM-verification pass that ran to full completion.
- **HOST-paired guest runs never get a `Y_interviewer`.** Phase 4's response detection only
  recognizes `GROSS` turns as valid responses (a pre-existing simplification from
  `08_build_training_dataset.py`, replicated deliberately in `10_build_dialogue_act_batches.py`
  for consistency) — guest runs answered by a substitute host are dropped before this dataset
  even exists.
- **Multi-segment guest runs are represented by their first segment only.** When a guest run
  has multiple GUEST turns separated by a CUE turn, both the emotion vector (phase 4/5) and the
  dialogue-act aggregates (phase 6) are keyed off the first turn only. Later segments' sentences
  exist in `dialogue_act_labels/` but aren't folded into `X`.
- **`other` dialogue_act includes non-dialogue content**, not just ambiguous sentences — show
  furniture ("This is FRESH AIR", break bookends), song lyrics, and sentence-splitter artifacts
  from the stdlib regex splitter (no nltk/spacy dependency) all land here.
