---
name: freshair-pipeline
description: Run, reproduce, verify, or extend the freshair analysis pipeline and its downstream policy/interview engine (Fresh Air interview corpus, 2017-2026). Streams freshair_data/*.jsonl through stages 0-7 - dedup, technical/turn-role/mood stats, a GoEmotions model pass (04, repo .venv), the policy_engine/ interview-engine eval suite, emotion timelines, and the emotional arc report. Use when asked to run, rerun, smoke-test, rebuild the stats, reproduce any number in analysis/, run or screenshot the D3 rollercoaster visualizer in docs/, run the policy/interview engine's test suite, or regenerate emotion timelines/arc data.
---

# freshair-pipeline

Data-analysis pipeline, not an app: no GUI, no server, nothing interactive. The product
is the measured numbers in `analysis/` (start at `analysis/00_SUMMARY.md`). The driver
below is the primary path: it runs every stage end-to-end and asserts outputs.

All paths are relative to the repo root (`freshair/`).

## Prerequisites

- macOS with system `python3` (verified on Python 3.14.7). Scripts 01-03 are stdlib-only.
- Stage 4 needs the repo venv (verified: torch 2.13.0 + transformers 5.15.0, ~2 min to
  install, ~2.5 GB; runs on Apple Silicon MPS, falls back to CPU):

```bash
python3 -m venv .venv && .venv/bin/pip install --quiet torch transformers
```

- The corpus under `freshair_data/` (22-35 MB per file, plus two ~130-150 MB derived training
  files) is not in this git repo — too large for GitHub's 100MB limit and NPR-sourced, not
  0BSD-covered like the code. Download it from
  [huggingface.co/datasets/cowWhySo/freshair-corpus](https://huggingface.co/datasets/cowWhySo/freshair-corpus)
  into `freshair_data/` before running anything; `article_urls.json` is only a URL index. Never
  read these files whole; every script streams line-by-line, keep it that way.

## Run (agent path): the smoke driver

From the repo root, or any subdirectory:

```bash
bash .claude/skills/freshair-pipeline/smoke.sh
```

What it does (verified runtimes): stage 0 asserts corpus line counts; stages 1-3 run the
full corpus in ~8s / ~5s / ~14s; stage 4 runs a 5-episode model smoke in ~17s; then it
asserts all JSON/MD outputs and that hand-written docs survived. Ends with
`ALL STAGES PASS`. It is idempotent: rerunning regenerates reports without touching the
model checkpoint or hand-written interpretation files.

## Pipeline stages

| Stage | Command | Output | Runtime |
| --- | --- | --- | --- |
| 0 | `python3 analysis/scripts/00_dedup_dialogue.py` | `freshair_data/dialogue_clean.jsonl` (id repair; idempotent) | ~20s |
| 0b | `python3 analysis/scripts/00b_remap_checkpoint.py` | re-keys `data/model_emotions.jsonl` off null ids (one-time; already applied) | ~30s |
| 1 | `python3 analysis/scripts/01_technical_profile.py` | `analysis/01_technical_profile.md`, `data/technical_stats.json` | 8s |
| 2 | `python3 analysis/scripts/02_turn_roles.py` | `analysis/02_turn_roles.md`, `data/turn_role_stats.json` | 5s |
| 3 | `python3 analysis/scripts/03_guest_mood.py` | `analysis/03_situational_analysis.md`, `data/mood_stats.json` | 14s |
| 4 | `.venv/bin/python analysis/scripts/04_model_emotions.py` | `analysis/04_emotion_model.md`, `data/model_emotions.jsonl` + `emotion_model_stats.json` | ~7 min full (MPS, ~100 runs/s); 5-episode smoke ~17s |
| 5 | `python3 policy_engine/test_engine.py` | engine eval suite (fixtures from corpus + checkpoint) | <1s |
| 6 | `python3 analysis/scripts/05_emotion_timelines.py` | `docs/data/emotion_timelines.json` (1,070 episodes) | ~20s |
| 7 | `python3 analysis/scripts/06_emotional_arc.py` | `analysis/06_emotional_arc.md`, `data/arc_stats.json` | ~5s |

## Visualizer (D3 rollercoaster, now part of docs/)

The standalone `viz/` page was removed 2026-08-22 once `docs/` carried the same
emotion-timeline data plus two more tabs (Trends, Interviewer) - see `docs/README.md` for
the full tab breakdown, don't duplicate it here. The rollercoaster itself (per-episode
valence line with diverging wash, dominant-emotion points and ribbon, crosshair + tooltip,
keyboard arrows, data table, searchable small-multiples picker) is docs/'s **Episode** tab,
same vendored D3, no network needed once cloned.

```bash
python3 analysis/scripts/05_emotion_timelines.py      # build the JSON (~20s)
python3 -m http.server 8123 --directory docs &        # serve
open "http://localhost:8123/index.html"               # or ?theme=light|dark, #trends, #corpus
```

**Do not run the first command in this repo right now.** `05_emotion_timelines.py` was lost in
the same reorg as scripts 00-12, was never captured in any transcript (unlike those), and was
reconstructed by inference on 2026-08-22 — see its module docstring and `CLAUDE.md`'s "Repo
state" for what's verified. It needs the full `analysis/data/model_emotions.jsonl` checkpoint
(39,305 runs); this repo currently only has the 255-run smoke sample, so running it would
overwrite the real committed `docs/data/emotion_timelines.json` with zeroed emotions for the
1,065 uncovered episodes. Only run it after stage 4 has produced the full checkpoint.

Headless render check (Chrome for Testing from the Playwright cache; verified
screenshots are committed at `docs/screenshot_light.png` / `docs/screenshot_dark.png`,
regenerated 2026-08-22 against the current `docs/index.html`):

```bash
CHROME=~/"Library/Caches/ms-playwright/chromium-1228/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
"$CHROME" --headless=new --disable-gpu --screenshot=/tmp/docs.png --window-size=1440,1000 --virtual-time-budget=25000 --hide-scrollbars "http://localhost:8123/index.html?theme=light"
```

Data gotcha (audited 2026-08-16, corrected earlier story): the corpus has NO true
duplicate episodes. The real defect was 95 records with `id: null` (distinct real
episodes, 73 dates) that the pipeline silently grouped under one None episode.
`00_dedup_dialogue.py` recovers their ids from the NPR URL path (`g-s1-…`) into
`dialogue_clean.jsonl` — the original file is never modified — and `00b_remap_checkpoint.py`
re-keyed the 4,040 affected model-checkpoint runs (original kept at
`data/model_emotions.prededup.jsonl`). Scripts 01-05 prefer the clean file automatically.
Timeline gotchas: 1,070 episodes not 1,071 (one has no GUEST-labeled runs); runs sort
by NUMERIC turn index (string sort corrupts time order); episodes
with no Gross response fall back to turn-index positions. Dominance rule: top
NON-neutral emotion with a 0.2 floor (argmax including neutral paints 47.7% of runs
gray; the floor leaves 25.7%). Two viz-era rendering bugs to keep fixed if you touch
`docs/index.html`: CSS custom properties need the `--` prefix in
`getPropertyValue("--name")` (confirmed still correct in `docs/index.html` at time of
writing), or every SVG fill silently resolves to black; and CSS grid tracks with
`nowrap` labels need `minmax(0,1fr)` (also confirmed present throughout `docs/index.html`'s
grid rules), or the tracks widen past the sidebar (min-width:auto trap). Verify renders by
pixel (a stdlib PNG parser or PIL works), not by eyeballing: monochrome-vs-colored is
exactly what a broken palette looks like, and a pixel scan for content past the wrap edge
catches the grid trap.

## Interview engine (phase 3)

`policy_engine/` is the Terry Gross interview engine built from the analysis:
`policy.py` (measured response policies: length bands, form mix, opener pools,
wording bans), `engine.py` (two-axis classify -> spec -> render -> validate ->
repair), `build_fixtures.py` (samples real guest runs joined with their
checkpointed emotion vectors), `test_engine.py` (the eval suite).

The eval suite is a fine-tuning loop: classification ground truth, per-output
constraints, closed-loop repair (a violating output must change the next one),
and aggregate distribution bands vs corpus stats. When a test fails, fix the
policy or renderer until it passes; the criteria are the corpus measurements.

```bash
python3 policy_engine/test_engine.py                    # full suite
python3 policy_engine/build_fixtures.py                 # rebuild corpus fixtures (~1 min)
```

Engine use (precomputed register vector, no model load):

```bash
python3 -c "
import sys; sys.path.insert(0, 'policy_engine')
import engine
out = engine.generate('My mother died last spring and I still can\'t talk about it.',
                      {'sadness': 0.85}, None, seed=0)
print(out['situation'], '|', out['text'])
"
```

Live register classification (downloads nothing new, needs `.venv`):
`engine.live_register(text)` returns the 28-dim vector; pass it as `emotions`.

Stage 4 notes:
- Smoke mode: `FRESHAIR_LIMIT=5 .venv/bin/python analysis/scripts/04_model_emotions.py`
  writes only `analysis/data/model_emotions_smoke.jsonl` and skips aggregation.
- Full pass is checkpointed per run key (`<episode_id>:<turn_index>`) in
  `analysis/data/model_emotions.jsonl` (39,305 lines when complete). Kill it anywhere;
  rerun resumes and only classifies the remainder.
- First run downloads the ~500 MB model into the HF cache; subsequent runs are offline.

## Direct invocation (scripting against the pipeline)

Scripts load each other by path with `importlib` (filenames start with digits, so plain
`import` is impossible). To reuse a stage's pieces:

```bash
python3 -c "
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location('tr', 'analysis/scripts/02_turn_roles.py')
tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
print(tr.classify_role('So how did that feel?', 6, False))
"
```

Useful entry points: `02.classify_role(text, wc, is_first)` (turn role),
`03.STATES` (lexicon regexes), `03.response_metrics(...)` (her-response features),
`04.iter_runs()` (guest runs with response features), `FRESHAIR_LIMIT` env var (slice
episode count).

## Run (human path)

Same commands; there is no interactive surface. The human-facing output is
`analysis/00_SUMMARY.md` plus the `NN_interpretation.md` companions.

## Tests

There is no test suite. `smoke.sh` is it: exit 0 with `ALL STAGES PASS` means every
stage ran and every assertion held.

## Gotchas

- **Scripts 01-04 rewrite their `.md` reports wholesale.** Hand-written interpretation
  lives in `analysis/01_interpretation.md`, `03_interpretation.md`,
  `04_interpretation.md` precisely so reruns cannot wipe it. Never append prose to a
  generated report.
- **Smoke mode and the real checkpoint are separate files.** `FRESHAIR_LIMIT` used to
  unlink `model_emotions.jsonl` (destroying ~7 min of inference); it now writes
  `model_emotions_smoke.jsonl`. The driver asserts the checkpoint still has 39,305 lines.
- **HOST-labeled turns are substitute hosts** (3,085 turns; 441 of 1,071 episodes mix
  them in). Every analysis excludes them; keep excluding.
- **Corpus text uses typographic apostrophes** in places, so exact-match Edits on text
  containing `it's`/`i'm` fragments can fail silently. Match on structure, not quoted
  corpus words.
- **`grep` is aliased to ugrep in this user's shell** and dies on piped use
  (`ugrep: bad option`), SIGPIPE-ing whatever it was consuming. Use `python3 -c` for
  text assertions, as the driver does.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `torch.AcceleratorError: gather: index 514 is out of bounds` | A pipeline call passed >512 tokens; transformers 5 does not auto-truncate. Every `clf(...)` call needs `truncation=True, max_length=512` (already in `04_model_emotions.py`; re-add if you add a new pipeline call). |
| Stage 4 exits 1 but no traceback visible | You redirected stderr (`2>/dev/null`). Rerun without it; the checkpoint makes resume free. |
| `ugrep: bad option ...` mid-pipe | Drop `grep` from the pipeline; use `python3 -c` assertions. |
| Stage 0 assertion on corpus line counts | `freshair_data/` is missing or changed. Download it from [huggingface.co/datasets/cowWhySo/freshair-corpus](https://huggingface.co/datasets/cowWhySo/freshair-corpus); there is no in-repo fetch step. |
| `Analysis/util` import errors or MPS complaints | Rebuild the venv with the install line above; on non-Apple-Silicon it falls back to CPU automatically (slower, ~4-5x). |
