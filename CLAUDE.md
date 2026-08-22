# CLAUDE.md

Working notes for Claude Code sessions in this repo. See `README.md` for the project overview
and `analysis/data/README.md` for the authoritative per-file dataset schema.

## Quick start

```bash
# activate the pinned venv (Python 3.14, see pyproject.toml for exact versions)
source .venv/bin/activate

# end-to-end pipeline smoke test (stages 1-3 full, stage 4 on a 5-episode slice)
bash .claude/skills/freshair-pipeline/smoke.sh

# ask the trained interview-coach model a question (no setup required)
.venv/bin/python .claude/skills/freshair-coach/scripts/predict.py split --guest-text "GUEST'S LATEST TURN, VERBATIM"
```

## Repo state

- Pushed to `github.com/whit3rabbit/freshair-analysis` (`main`, tracked by `origin`).
  `freshair_data/` and three large `analysis/data/*.jsonl` files (dialogue_acts, verified,
  features: each over GitHub's 100MB limit, and NPR-sourced rather than 0BSD like the code) are
  gitignored and hosted instead on
  [huggingface.co/datasets/cowWhySo/freshair-corpus](https://huggingface.co/datasets/cowWhySo/freshair-corpus).
  A fresh clone needs that dataset downloaded into `freshair_data/` (and the three files copied
  into `analysis/data/`) before any pipeline stage will run.
- `analysis/scripts/00_*.py`-`13_*.py` (plus `emotion_bands.py`) were lost in a repo reorg with no
  git history and no backup, then recovered from local Claude Code session transcripts. Recovery
  quality varies by file; see git log / commit messages for which scripts were recovered verbatim
  vs. reconstructed by inference. Two things worth knowing without digging through history:
  - `04_model_emotions.py`'s `cat`/`guest_polarity` classifier is deliberately hardcoded to
    `"neutral"` (undocumented from source, and true positive/negative are ~0.08% of the real
    corpus, so this is the closest honest approximation). Documented inline in that file.
  - `05_emotion_timelines.py` (the `docs/` JSON builder): don't run it against the current
    `analysis/data/model_emotions.jsonl` (still a 255-run smoke sample, not the full ~39k-run
    checkpoint) or it will overwrite the real committed `docs/data/emotion_timelines.json` with
    zeroed emotions for the episodes the smoke sample doesn't cover. See the script's module
    docstring for the full caveat.
- `analysis/data/` has real content: `technical_stats.json`, `arc_stats.json`,
  `episode_splits.json`, `freshair_training_dialogue_acts.jsonl`, `freshair_training_verified.jsonl`,
  `freshair_training_features.jsonl`, `training_weights.json`, and `model_emotions.jsonl`
  (**255-run smoke test only, not the full ~37k-record corpus**) all exist and were validated
  against `analysis/data/README.md`'s documented schema/row counts. Still missing:
  `turn_role_stats.json`, `mood_stats.json`, the base `freshair_training_dataset.jsonl`,
  `verify_transcripts/`/`verified_transcripts/`, `dialogue_act_batches/`/`dialogue_act_labels/`,
  `verify_batches/`/`verify_results/`: those need either a full pipeline rerun (real MiniMax cost
  for `09b`/`10b`) or aren't derivable from what's on disk. Don't assume any `analysis/data/*`
  file exists just because the script that builds it does; check first.
- Licensed under [0BSD](LICENSE) (code only, not the NPR-sourced transcript data).
- `requirements.txt`/`pyproject.toml` pin exact versions matching `.venv`: `numpy`, `pandas`,
  `torch`, `transformers`, `huggingface_hub`. `mcp` is an optional extra
  (`pip install ".[skill]"`), only needed for the freshair-coach skill's optional MCP server
  entry point, not the main pipeline. No `sklearn`/`xgboost`/`lightgbm` as of this writing: the
  Colab training notebook installs `lightgbm` itself in its `setup` cell. Still check
  `.venv/bin/pip list` before assuming a package beyond these.

## `docs/` (the corpus explorer, GitHub Pages)

Static site, no build step, successor to the `viz/` directory (removed 2026-08-22, see "Repo
state" above; `docs/data/emotion_timelines.json` is the same file that used to live at
`viz/data/emotion_timelines.json`, and `docs/screenshot_light.png`/`docs/screenshot_dark.png`
are the migrated, freshly re-verified equivalents of `viz/`'s old render-check screenshots).
Three tabs (Episode, Trends, Interviewer) reading JSON from `docs/data/`. Full breakdown in
`docs/README.md`, don't duplicate it here, but note the one gotcha relevant to script work:
`docs/data/interviewer_trends.json` is committed as a synthetic stub (`"_stub": true`) so the
Interviewer tab is reviewable before phase 13 runs; `docs/index.html`'s `renderInterviewer()`
checks that flag and shows a dashed warning banner. `13_interviewer_trends.py` has now been run
for real (2026-08-22): the stub is gone, `docs/data/interviewer_trends.json` holds real
per-year aggregates, and the banner no longer triggers. Once Pages is enabled, this is live at
https://whit3rabbit.github.io/freshair-analysis/.

## Colab notebooks (`colab/`), EDA + training, downstream of `analysis/scripts/`

Both mount Drive and locate `freshair_training_dialogue_acts.jsonl` there (candidate paths, then
a recursive glob fallback); they consume the final dataset, not the raw transcripts, and don't
mutate it. Full narrative in `README.md`'s "How the dataset was analyzed and the model trained",
don't duplicate it here, just the facts relevant to editing these notebooks:

- **`freshair_eda_visualization.ipynb`**: 8 independent pandas/matplotlib sections (coverage,
  guest signals, Terry's behavior, X→Y conditionals, tempo, outcomes, training readiness).
  `analysis/scripts/11_data_quality_check.py` is a deliberate headless port of the same checks;
  if you edit the EDA notebook's logic, consider porting the change there too (and vice versa).
- **`freshair_training_nn.ipynb`**: GBM baseline (LightGBM, per-head boosters, installs itself
  in the `setup` cell) computed first as an honesty check, then `PolicyNet` (`GRU(28→16)` +
  tabular → shared MLP trunk → 7 heads, <1M params), optional 25-run Bayesian W&B sweep, then
  export to `weights.npz`/`meta.json`/`numpy_model.py` (numpy-only, parity-verified against torch
  to <1e-3, benchmarked at ~0.1-0.5 ms/turn). The `featurize_X` function here is the literal
  contract `.claude/skills/freshair-coach/scripts/featurize.py` must reproduce, see gotcha #1
  below. `CONFIG`'s current defaults (`h1=384, h2=64, dropout=0.35`) are the *last recorded sweep
  winner*, not a fixed target: expect them to drift if the sweep is re-run.
- Last full run's NN-vs-GBM test scores are in `README.md`'s table. GBM edges out the NN on
  most heads (role, hedge, pivot, has_question); the NN's value is the two outcome-forecast heads
  (`next_valence`, `next_heavy`) no per-head booster produces, plus the single deployable
  numpy-only artifact. Don't reflexively "fix" the NN to beat GBM: that gap is measured and
  reported honestly in both docs, not a bug.
- Both notebooks are Colab/Drive-only (`google.colab.drive` import), can't be executed in this
  environment. Edit cells with `NotebookEdit`, verify logic by porting to a throwaway local
  script or reasoning from `analysis/scripts/11_data_quality_check.py`, then ask the user to
  re-run in Colab.

## Pipeline conventions (`analysis/scripts/00_*.py` through `12_*.py`)

- Numbered filenames in phase order, run top-to-bottom. Filenames start with digits, so
  cross-script imports use `importlib.util.spec_from_file_location(...)`, not `import`. See
  any of `09c_merge_verified.py`, `emotion_bands.py`'s importers, or the pattern in
  `.claude/skills/freshair-pipeline/SKILL.md`'s "Direct invocation" section.
- No `argparse`. Config is env vars checked at the top of `main()`: `FRESHAIR_LIMIT`,
  `DIALOGUE_ACT_LIMIT`, `VERIFY_LIMIT` for smoke-test slicing.
- No `logging`. Plain `print()`, progress counters every ~5,000 records, a final summary print.
- Path convention: `HERE = Path(__file__).parent`, `ROOT`/`PROJ_DIR` derived from `.parents[N]`,
  then explicit `DATA_DIR = ROOT / "analysis" / "data"` etc.
- Dataset-building scripts (08, 10c, 12) write only the `.jsonl` artifact; schema is documented
  in `analysis/data/README.md`, not inline comments duplicated per-script.
- Stats-producing scripts (01-07b) write a `*_stats.json` alongside a companion `.md` report.

## Critical gotchas (bugs already found and fixed once, don't reintroduce)

1. **`GOEMOTIONS_28` order is the only correct positional order** for `guest_emotion_vector`
   and `emotion_trajectory` on disk, defined once in `08_build_training_dataset.py`
   (`make_emo28_vector`), gratitude-first, **not alphabetical**. A different, alphabetically-ish
   `GOEMO` list (admiration-first) was hand-copied into the EDA notebook, `colab/freshair_training_nn.ipynb`,
   and an earlier draft of `11_data_quality_check.py`: every position disagreed with the real
   data (confirmed: all 28 positions differ). This silently mislabels every human-readable
   emotion stat and would have caused real train/serve skew if a runtime featurizer ever built
   its live vector in the wrong order. **Import `GOEMOTIONS_28` from `08_build_training_dataset.py`
   (or copy it verbatim with the "must match" comment), never write out an alphabetical
   GoEmotions label list by hand.**
2. **Phase-5 verification's label-to-column mapping lives in `analysis/scripts/emotion_bands.py`**,
   the single source of truth for `09_build_verify_transcripts.py` and `09c_merge_verified.py`.
   Previously each script had its own hand-copied, inconsistent 28-label-to-5-column mapping;
   `"confusion"` was dropped entirely and `curiosity`/`realization`/`desire`/`surprise` were
   unrecoverable after verification. Import from `emotion_bands.py`, don't redefine.
3. **The canonical episode-level train/val/test split is `analysis/data/episode_splits.json`**
   (seed 42, permuting *unsorted, first-appearance-order* unique episode IDs). Permuting
   `sorted(set(episode_ids))` with the same seed produces a **different** split, confirmed by
   direct comparison (29,778/3,991/3,502 rows vs. the canonical 30,034/3,626/3,611, with
   different episodes in each train set). Any script/notebook that needs a split should load
   this file, not re-derive one.
4. **`emotion_criteria.md` is regenerated** by `09_build_verify_transcripts.py`'s
   `write_criteria()` from constants in that file; don't hand-edit the `.md` directly, it'll be
   overwritten on next run. If you change `CRITERIA_SYSTEM_PROMPT` in `09b_verify_transcripts.py`,
   update the matching `CRITERIA_EXAMPLES` output-format constant in `09` too, or the doc drifts
   from what's actually sent to the verifier again.
5. **`guest_folded_category`'s real vocabulary is `["engaged", "warmth", "joy", "sadness",
   "anger", "fear", "neutral"]`**, i.e. `FOLD_CATS` (`= list(FOLD_MAP)`) in
   `08_build_training_dataset.py`, **not** `[neutral, joy, sadness, anger, fear, surprise,
   disgust]`. That wrong list was hardcoded in `colab/freshair_training_nn.ipynb`'s
   `featurize_X` for a while: "surprise"/"disgust" never actually occur as a folded category,
   and "engaged"/"warmth" (31.9% of rows; "engaged" alone is the single largest non-neutral
   category) were missing, so `onehot()` silently zeroed the folded-category block for a third
   of rows. Fixed in the training notebook (see its `featurize_X` cell comment) and in
   `README.md`'s "Schema for the NN" table (2026-08-22, was still stale there). If you see the
   old 7-item list anywhere else, it's wrong, replace it.

## Cost/risk-aware operations

- `09b_verify_transcripts.py` calls the real MiniMax API (`MINIMAX_API_KEY`): real cost, ~0.22s
  rate limit per turn. Currently only 3/1,066 episodes are verified. Scope any re-run
  explicitly (patch `IN_DIR`/`OUT_DIR` to a staging subset) rather than running the full corpus.
  See how the phase-5 pilot re-verification was scoped in this session's history for the
  pattern (stage the 3 target episode files, monkeypatch `IN_DIR`/`OUT_DIR`, call `main()`).
- Modifying `00` through `10c` is higher-risk than it looks: they're validated and internally
  consistent today (0 duplicate keys, no range violations, see
  `analysis/scripts/11_data_quality_check.py`'s output). Prefer adding a new numbered stage
  (like `11`/`12`/`emotion_bands.py` did) over editing an earlier one, unless fixing a
  confirmed bug in that stage specifically.
- The two `colab/*.ipynb` notebooks: see "Colab notebooks" above for what they do and how to
  edit them safely.

## Where to look first

- `analysis/data/README.md`: authoritative schema for every file in `analysis/data/`. Recovered
  from transcripts (see "Repo state" above). Its "Pipeline status at a glance" table predates the
  2026-08-22 partial restoration; some files it lists as missing now exist (see "Repo state"
  above for the current accurate picture); the per-file schema descriptions themselves are
  unaffected and still accurate.
- `analysis/00_SUMMARY.md`: narrative summary, but **stale** (predates phase 3 onward) and not
  recovered, this file doesn't exist in the current checkout. Don't trust it for current
  pipeline status even if it turns up; use the "Pipeline status at a glance" table in
  `analysis/data/README.md` instead.
- `.claude/skills/freshair-pipeline/SKILL.md`: driver/reference for stages 0-4 only (predates 5-12).
- `docs/README.md`: the corpus explorer's own reference doc (tabs, data files, regeneration).
- `README.md`'s "How the dataset was analyzed and the model trained": the full EDA/training
  narrative for `colab/`; this file's "Colab notebooks" section above has the working-notes
  version.
- `.claude/skills/freshair-coach/SKILL.md`: the deployed skill that consumes the trained
  model (`freshair_skill_bundle/` → `.claude/skills/freshair-coach/model/`). Two entry points,
  same underlying `scripts/featurize.py` logic: `scripts/predict.py` via Bash (default, no
  setup, ~2.5s/call cold-start) and `scripts/mcp_server.py` (optional, opt-in, local-only HTTP
  MCP server for warm repeat calls, not auto-registered, see SKILL.md to set it up). If you
  change `featurize_X`/`GOEMOTIONS_28`/`FOLDED` in the training notebook, update
  `scripts/featurize.py` to match, they must stay identical copies.
