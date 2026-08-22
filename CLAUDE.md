# CLAUDE.md

Working notes for Claude Code sessions in this repo. See `README.md` for the project overview
and `analysis/data/README.md` for the authoritative per-file dataset schema.

## Repo state

- **First commit pushed 2026-08-22** to `github.com/whit3rabbit/freshair-analysis` (`main`, tracked
  by `origin`). `freshair_data/` and three large `analysis/data/*.jsonl` files (dialogue_acts,
  verified, features — each over GitHub's 100MB limit, and NPR-sourced rather than 0BSD like the
  code) are gitignored and hosted instead on
  [huggingface.co/datasets/cowWhySo/freshair-corpus](https://huggingface.co/datasets/cowWhySo/freshair-corpus).
  A fresh clone needs that dataset downloaded into `freshair_data/` (and the three files copied
  into `analysis/data/`) before any pipeline stage will run.
- **`analysis/scripts/00_*.py`–`12_*.py` were accidentally deleted** during a repo reorg (the old
  `viz/` visualizer was replaced by `docs/`, see below), with no git history and no backup —
  `st`'s search index doesn't retain content for deleted files, only live-file matches. **They
  were recovered on 2026-08-22 from local Claude Code session transcripts**
  (`~/.claude/projects/-Users-whit3rabbit-Documents-GitHub-freshair/*.jsonl`, which capture full
  `Write`/`Edit`/`Read` tool payloads) — extracted with a scripted JSON parser matched by file
  path + timestamp, not retyped by hand, and cross-checked against the `GOEMOTIONS_28`/
  `emotion_bands.py` gotchas below (both matched exactly, a strong correctness signal). Two
  scripts (`01_technical_profile.py`, `04_model_emotions.py`) were only partially recovered
  verbatim (60 and ~140 lines) and were then **completed by inference** (2026-08-22) — reasoned
  from sibling-script patterns, the documented `analysis/data/README.md` schema, and a few exact
  anchor-line fragments found via transcript search. Both are verified working, not just
  syntactically valid: `01` run against the real corpus reproduced the documented GROSS/GUEST
  turn totals exactly (43,072/54,181); `04`'s GoEmotions output was smoke-tested
  (`FRESHAIR_LIMIT=5`) and matched the real `guest_emotion_vector` values already in the restored
  `freshair_training_dialogue_acts.jsonl` **byte-for-byte to 4 decimal places** on all 253
  sampled runs. One field couldn't be reverse-engineered — `04`'s `cat`/`guest_polarity`
  classifier (even a 0.98+ single-emotion score maps to `"neutral"` in real data, ruling out any
  simple threshold) — and is deliberately hardcoded to `"neutral"`, documented inline; true
  positive/negative are ~0.08% of the real corpus so this is the closest honest approximation.
- **`analysis/scripts/05_emotion_timelines.py` (viz JSON builder) was a separate loss from the
  00-12 batch above** — unlike those, it was never captured verbatim in any local transcript (a
  2026-08-22 session searched all 4 project transcript files for it and confirmed zero
  `Write`/`Edit` hits). It was **reconstructed by inference on 2026-08-22** from the schema of
  the committed `viz/data/emotion_timelines.json` plus sibling-script conventions (`06_emotional_arc.py`,
  `08_build_training_dataset.py`). Verified against the 255-run/5-episode `model_emotions.jsonl`
  smoke sample: dominant emotion, folded category, heavy flag, word count, valence, and the
  12-label shortlist all matched **100% exactly**; the timeline x-position field matched on 88%
  of those runs and is within 0.037 on the rest (cosmetic only). **Do not run it yet** — this
  repo's `analysis/data/model_emotions.jsonl` is still only the 255-run smoke sample (see below),
  not the full 39,305-run checkpoint, so running the script today would overwrite the real
  committed `viz/data/emotion_timelines.json` with zeroed emotions for the 1,065 episodes the
  smoke sample doesn't cover. Full details and caveats are in the script's own module docstring.
- **`analysis/data/` now has real content**, not empty: the user supplied
  `freshair_training_dialogue_acts.jsonl` and `freshair_training_verified.jsonl` directly
  (verified against `analysis/data/README.md`'s documented schema/row-counts exactly), copied in
  from `freshair_data/`. `11_data_quality_check.py`/`12_prepare_training_features.py`/
  `13_interviewer_trends.py` were then run for real, reproducing the documented 852/107/107
  episode split exactly. `technical_stats.json` (phase 1, full run) and `model_emotions.jsonl`
  (phase 2b, **255-run smoke test only, not the full ~37k-record corpus**) also now exist. Still
  missing: `turn_role_stats.json`, `mood_stats.json`, `arc_stats.json`, the base
  `freshair_training_dataset.jsonl`, `verify_transcripts/`/`verified_transcripts/`,
  `dialogue_act_batches/`/`dialogue_act_labels/`, `verify_batches/`/`verify_results/` — those need
  either a full pipeline rerun (real MiniMax cost for `09b`/`10b`) or aren't derivable from what's
  on disk. Don't assume any `analysis/data/*` file exists just because the script that builds it
  does; check first.
- Licensed under [0BSD](LICENSE) (code only, not the NPR-sourced transcript data).
- `requirements.txt`/`pyproject.toml` (2026-08-22) pin exact versions matching `.venv` (Python
  3.14.7): `numpy`, `pandas`, `torch`, `transformers`, `huggingface_hub`. `mcp` is an optional
  extra (`pip install ".[skill]"`) — only needed for the freshair-coach skill's optional MCP
  server entry point, not the main pipeline. No `sklearn`/`xgboost`/`lightgbm` as of this writing
  — the Colab training notebook installs `lightgbm` itself in its `setup` cell. Still check
  `.venv/bin/pip list` before assuming a package beyond these.

## `docs/` — the corpus explorer (GitHub Pages)

Static site, no build step, successor to the removed `viz/` directory. Three tabs (Episode,
Trends, Interviewer) reading JSON from `docs/data/`. Full breakdown in `docs/README.md` — don't
duplicate it here, but note the one gotcha relevant to script work: `docs/data/interviewer_trends.json`
is committed as a synthetic stub (`"_stub": true`) so the Interviewer tab is reviewable before
phase 13 runs; `docs/index.html`'s `renderInterviewer()` checks that flag and shows a dashed
warning banner. `13_interviewer_trends.py` has now been run for real (2026-08-22) — the stub is
gone, `docs/data/interviewer_trends.json` holds real per-year aggregates, and the banner no
longer triggers. Once Pages is enabled, this is live at
https://whit3rabbit.github.io/freshair-analysis/.

## Colab notebooks (`colab/`) — EDA + training, downstream of `analysis/scripts/`

Both mount Drive and locate `freshair_training_dialogue_acts.jsonl` there (candidate paths, then
a recursive glob fallback) — they consume the final dataset, not the raw transcripts, and don't
mutate it. Full narrative in `README.md`'s "How the dataset was analyzed and the model trained"
— don't duplicate it here, just the facts relevant to editing these notebooks:

- **`freshair_eda_visualization.ipynb`** — 8 independent pandas/matplotlib sections (coverage,
  guest signals, Terry's behavior, X→Y conditionals, tempo, outcomes, training readiness).
  `analysis/scripts/11_data_quality_check.py` is a deliberate headless port of the same checks —
  if you edit the EDA notebook's logic, consider porting the change there too (and vice versa).
- **`freshair_training_nn.ipynb`** — GBM baseline (LightGBM, per-head boosters, installs itself
  in the `setup` cell) computed first as an honesty check, then `PolicyNet` (`GRU(28→16)` +
  tabular → shared MLP trunk → 7 heads, <1M params), optional 25-run Bayesian W&B sweep, then
  export to `weights.npz`/`meta.json`/`numpy_model.py` (numpy-only, parity-verified against torch
  to <1e-3, benchmarked at ~0.1–0.5 ms/turn). The `featurize_X` function here is the literal
  contract `.claude/skills/freshair-coach/scripts/featurize.py` must reproduce — see gotcha #1
  below. `CONFIG`'s current defaults (`h1=384, h2=64, dropout=0.35`) are the *last recorded sweep
  winner*, not a fixed target — expect them to drift if the sweep is re-run.
- Last full run's NN-vs-GBM test scores are in `README.md`'s table — GBM edges out the NN on
  most heads (role, hedge, pivot, has_question); the NN's value is the two outcome-forecast heads
  (`next_valence`, `next_heavy`) no per-head booster produces, plus the single deployable
  numpy-only artifact. Don't reflexively "fix" the NN to beat GBM — that gap is measured and
  reported honestly in both docs, not a bug.
- Both notebooks are Colab/Drive-only (`google.colab.drive` import) — can't be executed in this
  environment. Edit cells with `NotebookEdit`, verify logic by porting to a throwaway local
  script or reasoning from `analysis/scripts/11_data_quality_check.py`, then ask the user to
  re-run in Colab.

## Pipeline conventions (`analysis/scripts/00_*.py`–`12_*.py`)

- Numbered filenames in phase order, run top-to-bottom. Filenames start with digits, so
  cross-script imports use `importlib.util.spec_from_file_location(...)`, not `import` — see
  any of `09c_merge_verified.py`, `emotion_bands.py`'s importers, or the pattern in
  `.claude/skills/freshair-pipeline/SKILL.md`'s "Direct invocation" section.
- No `argparse`. Config is env vars checked at the top of `main()`: `FRESHAIR_LIMIT`,
  `DIALOGUE_ACT_LIMIT`, `VERIFY_LIMIT` for smoke-test slicing.
- No `logging`. Plain `print()`, progress counters every ~5,000 records, a final summary print.
- Path convention: `HERE = Path(__file__).parent`, `ROOT`/`PROJ_DIR` derived from `.parents[N]`,
  then explicit `DATA_DIR = ROOT / "analysis" / "data"` etc.
- Dataset-building scripts (08, 10c, 12) write only the `.jsonl` artifact; schema is documented
  in `analysis/data/README.md`, not inline comments duplicated per-script.
- Stats-producing scripts (01–07b) write a `*_stats.json` alongside a companion `.md` report.

## Critical gotchas (bugs already found and fixed once — don't reintroduce)

1. **`GOEMOTIONS_28` order is the only correct positional order** for `guest_emotion_vector`
   and `emotion_trajectory` on disk — defined once in `08_build_training_dataset.py`
   (`make_emo28_vector`), gratitude-first, **not alphabetical**. A different, alphabetically-ish
   `GOEMO` list (admiration-first) was hand-copied into the EDA notebook, `colab/freshair_training_nn.ipynb`,
   and an earlier draft of `11_data_quality_check.py` — every position disagreed with the real
   data (confirmed: all 28 positions differ). This silently mislabels every human-readable
   emotion stat and would have caused real train/serve skew if a runtime featurizer ever built
   its live vector in the wrong order. **Import `GOEMOTIONS_28` from `08_build_training_dataset.py`
   (or copy it verbatim with the "must match" comment) — never write out an alphabetical
   GoEmotions label list by hand.**
2. **Phase-5 verification's label→column mapping lives in `analysis/scripts/emotion_bands.py`**
   — single source of truth for `09_build_verify_transcripts.py` and `09c_merge_verified.py`.
   Previously each script had its own hand-copied, inconsistent 28-label→5-column mapping;
   `"confusion"` was dropped entirely and `curiosity`/`realization`/`desire`/`surprise` were
   unrecoverable after verification. Import from `emotion_bands.py`, don't redefine.
3. **The canonical episode-level train/val/test split is `analysis/data/episode_splits.json`**
   (seed 42, permuting *unsorted, first-appearance-order* unique episode IDs). Permuting
   `sorted(set(episode_ids))` with the same seed produces a **different** split — confirmed by
   direct comparison (29,778/3,991/3,502 rows vs. the canonical 30,034/3,626/3,611, with
   different episodes in each train set). Any script/notebook that needs a split should load
   this file, not re-derive one.
4. **`emotion_criteria.md` is regenerated** by `09_build_verify_transcripts.py`'s
   `write_criteria()` from constants in that file — don't hand-edit the `.md` directly, it'll be
   overwritten on next run. If you change `CRITERIA_SYSTEM_PROMPT` in `09b_verify_transcripts.py`,
   update the matching `CRITERIA_EXAMPLES` output-format constant in `09` too, or the doc drifts
   from what's actually sent to the verifier again.
5. **`guest_folded_category`'s real vocabulary is `["engaged", "warmth", "joy", "sadness",
   "anger", "fear", "neutral"]`** — `FOLD_CATS` (`= list(FOLD_MAP)`) in
   `08_build_training_dataset.py`, **not** `[neutral, joy, sadness, anger, fear, surprise,
   disgust]`. That wrong list was hardcoded in `colab/freshair_training_nn.ipynb`'s
   `featurize_X` for a while — "surprise"/"disgust" never actually occur as a folded category,
   and "engaged"/"warmth" (31.9% of rows; "engaged" alone is the single largest non-neutral
   category) were missing, so `onehot()` silently zeroed the folded-category block for a third
   of rows. Fixed in the training notebook (see its `featurize_X` cell comment) and in
   `README.md`'s "Schema for the NN" table (2026-08-22, was still stale there). If you see the
   old 7-item list anywhere else, it's wrong — replace it.

## Cost/risk-aware operations

- `09b_verify_transcripts.py` calls the real MiniMax API (`MINIMAX_API_KEY`) — real cost, ~0.22s
  rate limit per turn. Currently only 3/1,066 episodes are verified. Scope any re-run
  explicitly (patch `IN_DIR`/`OUT_DIR` to a staging subset) rather than running the full corpus
  — see how the phase-5 pilot re-verification was scoped in this session's history for the
  pattern (stage the 3 target episode files, monkeypatch `IN_DIR`/`OUT_DIR`, call `main()`).
- Modifying `00`–`10c` is higher-risk than it looks: they're validated and internally
  consistent today (0 duplicate keys, no range violations — see
  `analysis/scripts/11_data_quality_check.py`'s output). Prefer adding a new numbered stage
  (like `11`/`12`/`emotion_bands.py` did) over editing an earlier one, unless fixing a
  confirmed bug in that stage specifically.
- The two `colab/*.ipynb` notebooks — see "Colab notebooks" above for what they do and how to
  edit them safely.

## Where to look first

- `analysis/data/README.md` — authoritative schema for every file in `analysis/data/`. Recovered
  from transcripts (see "Repo state" above). Its "Pipeline status at a glance" table predates the
  2026-08-22 partial restoration — some files it lists as missing now exist (see "Repo state"
  above for the current accurate picture); the per-file schema descriptions themselves are
  unaffected and still accurate.
- `analysis/00_SUMMARY.md` — narrative summary, but **stale** (predates phase 3 onward) and not
  recovered — this file doesn't exist in the current checkout. Don't trust it for current
  pipeline status even if it turns up; use the "Pipeline status at a glance" table in
  `analysis/data/README.md` instead.
- `.claude/skills/freshair-pipeline/SKILL.md` — driver/reference for stages 0–4 only (predates 5–12).
- `docs/README.md` — the corpus explorer's own reference doc (tabs, data files, regeneration).
- `README.md`'s "How the dataset was analyzed and the model trained" — the full EDA/training
  narrative for `colab/`; this file's "Colab notebooks" section above has the working-notes
  version.
- `.claude/skills/freshair-coach/SKILL.md` — the deployed skill that consumes the trained
  model (`freshair_skill_bundle/` → `.claude/skills/freshair-coach/model/`). Two entry points,
  same underlying `scripts/featurize.py` logic: `scripts/predict.py` via Bash (default, no
  setup, ~2.5s/call cold-start) and `scripts/mcp_server.py` (optional, opt-in, local-only HTTP
  MCP server for warm repeat calls — not auto-registered, see SKILL.md to set it up). If you
  change `featurize_X`/`GOEMOTIONS_28`/`FOLDED` in the training notebook, update
  `scripts/featurize.py` to match — they must stay identical copies.
