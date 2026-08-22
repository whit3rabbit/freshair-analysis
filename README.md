# Fresh Air corpus analysis + interviewer-policy model

Analysis of NPR's *Fresh Air* (Terry Gross), 2017-2026. It culminates in a training dataset and
a small neural net that predicts Terry's interview behavior (role, empathy, hedge, pivot,
response length, outcome forecast) from the guest's current state. Not an app: the product is
measured data and a Claude Code skill, `freshair-coach`, built on the trained model.

**Live corpus explorer:** [whit3rabbit.github.io/freshair-analysis](https://whit3rabbit.github.io/freshair-analysis/).
Live once GitHub Pages is enabled (Settings, Pages, Source: Deploy from a branch, `main` /
`/docs`). Shows per-episode emotion timelines, corpus-wide trends, and Terry's interviewer
behavior by year. See `docs/README.md` for what each tab covers.

**Interview coach skill:** [`.claude/skills/freshair-coach/`](.claude/skills/freshair-coach/)
helps you, the interviewer, prep questions or rehearse a conversation. Paste a guest's latest
answer and it predicts what Terry Gross would likely do next (question or statement,
empathy/hedge/pivot, how long she'd talk) plus how the guest would react, so your next line is
grounded in her measured behavior, not a guess. Runs via Bash by default, or an optional local
MCP server for repeat calls in a long session. See "The `freshair-coach` skill" below.

**Pipeline driver skill:** [`.claude/skills/freshair-pipeline/`](.claude/skills/freshair-pipeline/)
runs, reproduces, or smoke-tests the analysis pipeline itself: stages 0-7 end to end
(dedup, technical/turn-role/mood stats, the GoEmotions model pass, emotion timelines, the
emotional-arc report), plus the `policy_engine/` eval suite. See "Quickstart" below for the
smoke-test command.

## Quickstart

Needs the pinned `.venv` (Python 3.14, exact versions in `pyproject.toml`) and the corpus
downloaded into `freshair_data/` (see "Dataset locations" below, it's too large for this repo).

```bash
# activate the pinned venv
source .venv/bin/activate

# end-to-end pipeline smoke test (stages 1-3 full, stage 4 on a 5-episode slice)
bash .claude/skills/freshair-pipeline/smoke.sh

# ask the trained interview-coach model a question, no further setup needed
.venv/bin/python .claude/skills/freshair-coach/scripts/predict.py split \
  --guest-text "GUEST'S LATEST TURN, VERBATIM"
```

That covers pipeline stages 0-4 and the deployed coach model. For the full pipeline (stages
5-13, dataset assembly, EDA, and training), see "Reproducing" further down.

## Layout

| Path | What it is |
|---|---|
| `freshair_data/` | Raw source corpus. Not in this git repo (too large, NPR-sourced), download from [huggingface.co/datasets/cowWhySo/freshair-corpus](https://huggingface.co/datasets/cowWhySo/freshair-corpus). `dialogue_clean.jsonl` is the working copy (1,916 episode records, 1,071 with parsed turns). |
| `analysis/scripts/` | The pipeline, numbered `00`-`13`, run in order. Each stage's output is documented per-file in `analysis/data/README.md`. `00_*.py`-`12_*.py` were accidentally deleted in a repo reorg and have been recovered from local Claude Code session transcripts (22 August 2026), see `CLAUDE.md`'s "Repo state". `01_technical_profile.py` and `04_model_emotions.py` were only partially recovered verbatim and have since been completed by inference and verified working (real run for `01`, smoke-tested and cross-checked byte-for-byte against real data for `04`), see `CLAUDE.md`. |
| `analysis/data/` | Every artifact the pipeline produces, plus narrative reports (`00_SUMMARY.md`, `0N_*.md`). Partially restored (22 August 2026): the final training dataset was supplied directly by the user, phases 7/13 were regenerated for real from it, and phase 1 (`technical_stats.json`) was regenerated for real too. Several intermediate artifacts are still missing, see `CLAUDE.md`'s "Repo state" for the exact list. |
| `colab/` | Two Colab notebooks: `freshair_eda_visualization.ipynb` (EDA) and `freshair_training_nn.ipynb` (GBM baseline, multi-task NN, and skill export). Colab/Drive-only, can't run headlessly. |
| `policy_engine/` | A separate, earlier rule-based interview engine (measured-policy template rendering, not the NN, see "Related but separate" below). |
| `docs/` | GitHub Pages corpus explorer (emotion timelines, trends, interviewer tabs), static, no build step. Successor to the old `viz/` visualizer, which has been removed. See `docs/README.md`. |
| `.claude/skills/freshair-pipeline/SKILL.md` | Driver/reference for running pipeline stages 0-4 (predates stages 5-13 below). |

## Dataset locations

- **Raw**: `freshair_data/dialogue_clean.jsonl`, 1,071 episodes with parsed turns (118,048
  turns: 54,181 GUEST, 43,072 GROSS, 17,704 CUE, 3,085 HOST, 6 PREFACE), spanning 2017-2026.
  The scrape also holds 74 older episode records (2006-2015), but none of them parsed into
  turns, so nothing analyzed anywhere in this repo comes from before 2017.
- **Final training dataset**: `analysis/data/freshair_training_dialogue_acts.jsonl` (~146 MB),
  37,271 samples (one per guest-run exchange), 1,066 episodes. This is what both Colab
  notebooks read.
- **Training-ready artifacts** (phase 7, local-only, not yet uploaded to Drive):
  - `analysis/data/freshair_training_features.jsonl`: same 37,271 rows with `X.personal_vs_topical`
    nulls resolved to `"unknown"` and `X.guest_verified`/`X.guest_confidence` exposed.
  - `analysis/data/training_weights.json`: role class weights, per-binary-head base
    rates, and `pos_weight`s.
  - `analysis/data/episode_splits.json`: the canonical 80/10/10 episode-level train/val/test
    split (seed 42, 852/107/107 episodes, 30,034/3,626/3,611 rows). Any script or notebook
    computing its own split must load this file, not re-derive one, see the gotchas in
    `CLAUDE.md`.

Full per-file schema (every field, type, and how it's produced) is in
**`analysis/data/README.md`**. That file is the authoritative reference, this README only
summarizes.

## How the dataset was derived

Phases 0-7 below (scripts `00_*.py`-`12_*.py`) were accidentally deleted during a repo
reorganization and have been recovered from local Claude Code session transcripts, with
`01_technical_profile.py`/`04_model_emotions.py` completed by inference where verbatim recovery
was incomplete (see `CLAUDE.md`'s "Repo state" for the verification detail). The user then
supplied the final training dataset directly (`freshair_training_dialogue_acts.jsonl` and
`freshair_training_verified.jsonl`, matching the documented schema exactly).

That unblocked phases 7 and 13, both now regenerated for real, reproducing the documented
episode split exactly. Phase 1 (`technical_stats.json`) was also regenerated for real. Still
missing: phases 1b/2/2b(full)/3/07 intermediate artifacts and the base
`freshair_training_dataset.jsonl`. Those need either a full pipeline rerun (real MiniMax cost
for phases 5/6) or aren't derivable from what's on disk.

Numbered phases, each a script in `analysis/scripts/`:

| Phase | Script(s) | Does |
|---|---|---|
| 0 | `00_dedup_dialogue.py`, `00b_remap_checkpoint.py` | Repair null episode IDs in the raw corpus |
| 1-2b | `01_technical_profile.py`, `02_turn_roles.py`, `03_guest_mood.py`, `04_model_emotions.py` | Turn-role classification, lexicon-based mood states, GoEmotions model pass (`SamLowe/roberta-base-go_emotions`) over every guest run |
| 3 | `06_emotional_arc.py` | Episode-level emotional-arc stats |
| 4 | `08_build_training_dataset.py` | Assembles the base training dataset: one row per guest-run exchange, `{meta, X, Y_interviewer, Y_interviewee}`. This script defines `GOEMOTIONS_28`, the canonical 28-label positional order baked into every `guest_emotion_vector`/`emotion_trajectory` on disk. |
| 5 | `09_build_verify_transcripts.py` → `09b_verify_transcripts.py` (MiniMax) → `09c_merge_verified.py` | LLM-verifies GoEmotions scores against a 5-column x 3-band rubric (`analysis/data/emotion_criteria.md`), corrects `guest_emotion_vector` for matched rows. Only 3/1,066 episodes (140/37,271 rows) verified so far, everything else is a raw GoEmotions pseudo-label. |
| 6 | `10_build_dialogue_act_batches.py` → `10b_classify_dialogue_acts.py` (MiniMax) → `10c_merge_dialogue_acts.py` | Sentence-level dialogue-act (question/probe/answer/statement/backchannel/other) and insight labeling, aggregated per guest-run and per interviewer-response. Complete for all 1,071 episodes. Writes the final `freshair_training_dialogue_acts.jsonl`. |
| 7 | `11_data_quality_check.py`, `12_prepare_training_features.py` | Headless, non-visual reproduction of the EDA notebook's stats plus explicit data-quality checks (duplicates, null rates, range validation). Prepares the training-ready artifacts above. |
| 13 | `13_interviewer_trends.py` | Reduces `analysis/data/freshair_training_dialogue_acts.jsonl` (phase 6 output) to small per-year interviewer aggregates for `docs/`'s Interviewer tab, writing `docs/data/interviewer_trends.json`. Run for real (22 August 2026): the stub is gone, the Interviewer tab shows real data, no more dashed warning banner. See `docs/README.md`. |

Design rationale for the base schema: `analysis/08_training_dataset_design.md`. Narrative
findings per phase: `analysis/00_SUMMARY.md` (stale, predates phase 3+) and `analysis/0N_*.md`.

## How the dataset was analyzed and the model trained (`colab/`)

The two `colab/` notebooks pick up where `analysis/scripts/` leaves off. Both mount Google
Drive and locate `freshair_training_dialogue_acts.jsonl` there (a handful of candidate paths,
falling back to a recursive glob). They consume the final dataset, never the raw transcripts,
and neither one mutates it.

### 1. EDA (`freshair_eda_visualization.ipynb`)

Streams the JSONL into a flat pandas `DataFrame` plus a `(N, 28)` GoEmotions matrix, then walks
eight independent sections: overview (coverage, nulls, phase-5 verification rate), guest
signals (word counts, emotion distribution, lexicon flags, dialogue-act mix), Terry's behavior,
the prediction targets (role mix, empathy/hedge/pivot rates, length), and X → Y conditionals:
does Terry's behavior actually shift with the guest's state. This is the model's learning
signal, and the notebook's own comment is blunt about it: "if these plots are flat... they
won't be flat."

The remaining sections cover tempo (behavior over episode position, including a single-episode
"temperature strip" plot), outcomes (what happens to the guest after empathy/pivots, explicitly
flagged correlational, not causal), and training readiness (episode-level split preview, class
weights, feature/target correlations). `analysis/scripts/11_data_quality_check.py` is a
headless, non-visual port of the same checks for use outside Colab (see "Reproducing" below).

### 2. Training + export (`freshair_training_nn.ipynb`)

Predicts Terry's behavioral policy, not his words, across seven jointly-trained heads (see
"Schema for the NN" below for the full table). Process, in order:

1. **Featurize**: `featurize_X(X)` builds the 77-dim tabular vector. This is the exact function
   `.claude/skills/freshair-coach/scripts/featurize.py` must reproduce verbatim at inference
   time (see the `GOEMOTIONS_28`/`FOLDED` gotchas in `CLAUDE.md`, a mismatch here silently
   breaks predictions, already happened once). The raw `emotion_trajectory` sequence is kept
   separate, for the GRU.

2. **Split**: loads the canonical `analysis/data/episode_splits.json`. If it's not found on
   Drive, the notebook re-derives a split locally with a printed warning, because that
   fallback silently produces a different split than the canonical one (`CLAUDE.md` gotcha #3).

3. **LightGBM baselines, one booster per head** (trajectory enters as mean / last-step /
   last-minus-first summaries, GBMs can't consume a sequence natively). This isn't a
   placeholder: "if the NN doesn't beat these numbers, don't ship the NN" is the notebook's own
   stated bar, and the GBM feature importances double as a cheat sheet for what actually drives
   Terry's behavior when writing the skill's prompt.

4. **`PolicyNet`**: a `GRU(28 → 16)` over the 10x28 emotion trajectory, concatenated with the
   tabular vector, through a shared MLP trunk, into the seven linear heads. Under 1M params.
   Loss is a weighted sum across heads. The two outcome heads (`next_valence`, `next_heavy`) are
   masked out for the ~1.3% of rows where `Y_interviewee` is null.

5. **Hyperparameter search**: an optional Bayesian W&B sweep (25 runs) over
   `h1`/`h2`/`dropout`/`lr`/`weight_decay`, selecting on a fixed-weight validation loss
   (`val_fixed`) so the metric doesn't shift under whatever weights a given sweep run tries.
   Last recorded winner: `h1=384, h2=64, dropout=0.35, lr≈4.6e-4, weight_decay≈7.5e-5`. Not a
   fixed default, just the best result so far. Re-running the sweep can and has moved it.

6. **Evaluation** (episode-level test split, last full run), reported honestly, including where
   the GBM baseline wins:

   | Head | NN | GBM |
   |---|---|---|
   | `role` (macro-F1) | 0.275 | **0.295** |
   | `empathy` (AUC) | **0.565** | 0.562 |
   | `hedge` (AUC) | 0.569 | **0.575** |
   | `pivot` (AUC) | 0.634 | **0.638** |
   | `has_question` (AUC) | 0.612 | **0.626** |
   | `length_band` (macro-F1) | 0.279 | 0.278 |
   | `next_valence` (MAE) | 0.174 | n/a, GBM has no outcome heads |
   | `next_heavy` (AUC) | 0.639 | n/a |

   The NN's case isn't raw accuracy, GBM is competitive-to-better on most heads. It's a single
   unified artifact that also forecasts the two outcome heads no per-head booster produces,
   plus the deployment story below.

7. **Export**: writes `weights.npz` (every parameter as a plain numpy array), `meta.json`
   (feature order, normalization stats, label maps, band edges, per-flag decision thresholds,
   tuned by max-F1 on the validation split and evaluated once on test, never a hardcoded 0.5),
   and a from-scratch `numpy_model.py` forward pass with zero torch dependency. The export
   cell verifies numpy/torch parity (<1e-3 max diff) and benchmarks inference at ~0.1-0.5 ms/turn
   on CPU. That's why `freshair-coach` (see below) can call the model on every guest turn for
   free.

## Schema for the NN (`colab/freshair_training_nn.ipynb`)

One row is one guest-run exchange. `featurize_X(X)` builds a 77-dim tabular feature vector:

| Block | Dims | Source |
|---|---|---|
| Scalars (word count, insight, valence, heavy flag, decile, prev-turn context) | 10 | `X.*`, `X.prev_gross.*` |
| `guest_verified` | 1 | `X._verified` (phase-5 flag) |
| `guest_confidence` one-hot | 4 | `X._confidence` → `[high, medium, low, unverified]` |
| `guest_folded_category` one-hot | 7 | `[engaged, warmth, joy, sadness, anger, fear, neutral]` |
| `guest_polarity` one-hot | 3 | `[positive, neutral, negative]` |
| `personal_vs_topical` one-hot | 4 | `[personal, topical, discussing, __none__]` |
| Lexicon flags | 9 | `X.lexicon_states` |
| Guest dialogue-act fractions | 6 | `X.guest_dialogue_act_fractions` |
| Prev-interviewer role one-hot | 5 | `X.prev_gross.prev_gross_role_onehot` |
| GoEmotions vector | 28 | `X.guest_emotion_vector`, order = `GOEMOTIONS_28` |

Plus a 10x28 `emotion_trajectory` sequence (also `GOEMOTIONS_28`-ordered) fed through a small
GRU. `GOEMOTIONS_28` order is not alphabetical, it must exactly match
`08_build_training_dataset.py`'s `GOEMOTIONS_28`, or every position is silently mislabeled. See
`CLAUDE.md` for why this matters and what already went wrong once.

Seven prediction heads, all defined and trained in the notebook:

| Head | Type | Target |
|---|---|---|
| `role` | softmax (4 classes) | `Y_interviewer.interviewer_role` |
| `flags` | 4x sigmoid | empathy, hedge, pivot, has_question |
| `length_band` | softmax (5) | Terry's response word count, banded |
| `da_fracs` | soft cross-entropy (6) | `Y_interviewer.interviewer_dialogue_act_fractions` |
| `next_valence` | regression | `Y_interviewee.next_guest_valence` |
| `next_heavy` | sigmoid | `Y_interviewee.next_guest_heavy` |
| `next_band` | softmax (5) | next guest word count, banded |

`role`/`flags`/`band`/`da` train on all rows (100% have `Y_interviewer`). The outcome heads are
masked where `Y_interviewee` is null (~1.3% of rows, an episode's final guest run).
Episode-level split (never row-level, rows in an episode share trajectory and topic), class
weights, and calibrated flag thresholds are all computed train-only and shipped in the
exported `meta.json` for the future skill runtime to reuse verbatim.

## Known limitations (read before training further or expanding verification)

- **Label quality**: only 140/37,271 rows (3/1,066 episodes) have LLM-verified emotion labels,
  the rest are raw GoEmotions pseudo-labels. `X.guest_verified`/`X.guest_confidence` let you
  filter or weight by this.
- **Class imbalance is real, not a bug**: `t_emp` (empathy) base rate 1.4% (`pos_weight`≈69),
  `clip_setup` role is 11.4x rarer than `statement`. Handle with weighted loss
  (`analysis/data/training_weights.json`), not resampling.
- **HOST-paired guest runs never get a `Y_interviewer`** (dropped upstream, by design), and
  **multi-segment guest runs are represented by their first segment only**. Both documented in
  `analysis/data/README.md`'s "Known limitations".
- GBM/NN baseline scores (from the last full run) are weak but real (AUCs 0.55-0.64, role
  macro-F1 ~0.27-0.29). 28 emotion and lexicon features carry modest, genuine signal about
  Terry's behavior, closer to an intrinsic-difficulty ceiling than a data defect.

## Reproducing

The Quickstart above covers stages 0-4 end to end. For the rest of the pipeline:

- **Stages 5-7** (verification, dialogue acts, training-readiness): run the numbered scripts in
  `analysis/scripts/` directly, for example:

  ```bash
  python3 analysis/scripts/12_prepare_training_features.py
  ```

  `pip install -r requirements.txt` covers the needed deps (`pandas`, `numpy`, `torch`,
  `transformers`). `MINIMAX_API_KEY` is required only for `09b`/`10b` (phase-5/6 verification,
  real API cost).

- **Stage 13** (`13_interviewer_trends.py`, stdlib only): regenerates
  `docs/data/interviewer_trends.json` from phase 6's output. `docs/`'s static site (the
  explorer that consumes this file) is self-contained and works today, now showing real
  interviewer data, see `docs/README.md`.

- **EDA / training**: open the two `colab/` notebooks in Google Colab (they mount Drive and
  locate the dataset by filename). `analysis/scripts/11_data_quality_check.py` is a local,
  non-visual equivalent of the EDA notebook for quick sanity checks without Colab.

Current status (22 August 2026): phases 7 and 13 have been run for real against a
user-supplied `freshair_training_dialogue_acts.jsonl` and reproduce the documented numbers
exactly. Phase 1 (`01_technical_profile.py`) has also been run for real. Phases
1b/2/2b(full)/3/07 and the base `freshair_training_dataset.jsonl` still need a fresh pipeline
run from `freshair_data/` (still intact). `04_model_emotions.py` has only been smoke-tested
(`FRESHAIR_LIMIT=5`), not run over the full corpus.

## The `freshair-coach` skill

`.claude/skills/freshair-coach/` is the deployed consumer of the trained model: a Claude Code
skill that coaches you, the interviewer, turn by turn, while you prep questions, draft a
follow-up, or rehearse a conversation. Feed it a guest's latest answer and it predicts Terry's
likely role/empathy/hedge/pivot/length plus a forecast of the guest's next state. It's a coach,
not a scriptwriter: it never writes your actual words, you draft those yourself using its
prediction as a directional guide.

It also grounds the wording it does suggest in corpus-measured style data (opener words,
transition/pivot words, hedge and empathy phrase pools, banned signposting), vendored from
`policy_engine/` below into the skill's own `scripts/wording_policy.py`. Not invented, and not
a live cross-repo import, so the skill folder is self-contained (see "Related but separate"
below for why). See `.claude/skills/freshair-coach/SKILL.md` for the full per-turn workflow
and coach-card contract.

**Publishing**: `freshair-coach` is set up as an installable Claude Code plugin
(`.claude-plugin/plugin.json` + `.claude-plugin/marketplace.json` at repo root). Once this repo
has a GitHub remote, anyone can run `claude plugin marketplace add <owner>/<repo>` then
`claude plugin install freshair-coach@freshair` to install it. A standalone `.skill` file (no
marketplace needed, just a download) is also available, see the plugin files for details.

Two ways to run it, both giving identical results (same `scripts/featurize.py` logic either
way, this is a latency choice, not a correctness one):

- **Default, `scripts/predict.py` via Bash.** No setup. Each call is a fresh process, so it
  pays ~2.5s of torch/transformers import plus GoEmotions model-load every time (inference
  itself is fast, ~20-80ms, the notebook's original "featurization ~0.2-1s, everything else
  microseconds" estimate was right, just measured against a warm process). Fine for a short
  coaching session, the 2.5s repeats every guest turn in a long one.
- **Optional, `scripts/mcp_server.py`, a local MCP server.** Loads torch/transformers/the
  GoEmotions model once at startup and stays warm for the rest of the session. A full
  round-trip tool call (connect plus real inference) measured at ~0.6s total, most of that
  being client startup rather than server latency. Runs over HTTP on `localhost` only, no cloud
  hosting, no auth needed, direct access to the same `model/` files already on disk, and it
  reuses the repo's existing `.venv` (no new runtime, just the `mcp` package). Nothing
  auto-starts it or registers it with Claude Code. You opt in per SKILL.md's "Optional: faster
  repeat calls" section when a session has enough guest turns that the repeated 2.5s tax is
  worth trading for a one-time setup step. (We looked at Cloudflare for this too. Workers'
  Python runtime doesn't support torch/transformers' native extensions, and Workers AI's model
  catalog doesn't include this fine-tuned checkpoint, so local is both the simplest option and
  the only one that runs the actual exported model without re-hosting it somewhere else first.)

## Related but separate: `policy_engine/`

`policy_engine/` (named `interview/` before this repo's cleanup pass, renamed because it holds
no interview transcripts, those live in `freshair_data/`) is an earlier, rule-based interview
engine (`policy.py` + `engine.py`): measured response-policy tables (length bands, form mix,
wording bans) rendered as templates, validated against corpus-measured limits, no model
involved. It's not downstream of the NN work above. `freshair-coach` vendors a copy of its
measured wording tables (see above) rather than importing it live, so the two projects share
data, not a runtime dependency. If `policy_engine/policy.py`'s tables change, update
`freshair-coach/scripts/wording_policy.py` to match (each file cross-references the other).

## Downloading the corpus and running the analysis

The corpus lives on [huggingface.co/datasets/cowWhySo/freshair-corpus](https://huggingface.co/datasets/cowWhySo/freshair-corpus),
not in this git repo (too large for GitHub, and NPR-sourced rather than 0BSD like the code).
It ships as two top-level folders: `freshair_data/` (the raw corpus) and `analysis_data/` (the
three pre-built training `.jsonl` files). `huggingface_hub` is already a pinned dependency
(`pyproject.toml`), so its CLI downloads the repo without any extra install:

```bash
# download the full dataset repo into a staging folder
huggingface-cli download cowWhySo/freshair-corpus --repo-type dataset \
  --local-dir freshair-corpus-download

# raw corpus goes into freshair_data/, at this repo's root
cp freshair-corpus-download/freshair_data/*.json* freshair_data/

# the three pre-built training files go into analysis/data/ (note the path differs:
# analysis_data/ on Hugging Face, analysis/data/ here)
cp freshair-corpus-download/analysis_data/*.jsonl analysis/data/
```

Once both are in place, run the Quickstart commands at the top of this file for a fast smoke
test, or see "Reproducing" above for the full stage-by-stage pipeline, including which phases
need a `MINIMAX_API_KEY` and which are stdlib-only.

## License

Code in this repo is released under the [BSD Zero Clause License](LICENSE) (0BSD): do
whatever you want with it. This does not relicense the underlying Fresh Air transcript data
(`freshair_data/`, or `docs/data/*.json` derived from it), that remains NPR's content.
