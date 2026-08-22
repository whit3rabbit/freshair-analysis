# docs/ — the Fresh Air corpus explorer (GitHub Pages)

Static, no build step. Enable Pages with **Settings → Pages → Source: Deploy from a branch →
`main` / `/docs`**. Nothing else to configure.

```
docs/
  index.html                     everything: markup, CSS, JS inlined in one file
  vendor/d3.v7.min.js            local d3 (no CDN)
  data/emotion_timelines.json    12.7 MB — 1,070 episodes, 39,305 guest runs
  data/interviewer_trends.json   small per-year aggregate (real data as of 2026-08-22)
  screenshot_light.png           headless render check, light theme (regenerated 2026-08-22)
  screenshot_dark.png            headless render check, dark theme (regenerated 2026-08-22)
```

`screenshot_{light,dark}.png` are the migrated equivalent of the old `viz/`'s render-check
screenshots — see `.claude/skills/freshair-pipeline/SKILL.md`'s "Visualizer" section for the
headless Chrome recipe used to regenerate them.

## Regenerating the data

| File | Produced by |
|---|---|
| `data/emotion_timelines.json` | `05_emotion_timelines.py` — was lost along with `00`–`12` in a repo reorg and, unlike those, was never recovered from transcripts (never captured verbatim in any session). **Reconstructed by inference on 2026-08-22** (see the script's module docstring and `CLAUDE.md`'s "Repo state"); verified against the 255-run smoke sample with 100% exact matches on every field except a cosmetic x-position residual. **Don't run it yet** — this repo's `analysis/data/model_emotions.jsonl` is still only that 255-run smoke sample, not the full 39,305-run checkpoint, so running the script now would overwrite this real committed file with mostly-zeroed data. Regenerate only after stage 4 has produced the full checkpoint. |
| `data/interviewer_trends.json` | `python3 analysis/scripts/13_interviewer_trends.py` — writes straight to `docs/data/`. **Run for real on 2026-08-22** against a user-supplied `analysis/data/freshair_training_dialogue_acts.jsonl`. |

`data/interviewer_trends.json` no longer carries `"_stub": true` — it holds real measured
per-year aggregates over all 37,271 samples, and the Interviewer tab's dashed warning banner no
longer triggers. Re-running `13_interviewer_trends.py` will overwrite it again if the underlying
training dataset changes.

## The three tabs

**Episode** — the per-episode valence line (blue/red diverging wash above and below zero),
dominant-emotion points, and two ribbons: folded emotion category per run, and heavy-lexicon
runs. Crosshair follows the pointer; ← / → step run by run when the chart has focus. Sidebar
filters by search, year, modal emotion, heavy-topic presence, and sorts by date, swing, run
count, mean valence, or heavy count. The selected episode is deep-linkable: `?ep=<episode_id>`.
`?theme=light|dark` overrides the OS preference, and `#trends` / `#corpus` open a tab directly.

**Trends** — emotion mix by year (bar width ∝ runs that year), the pooled emotional arc
(median valence per decile of interview time with an interquartile band), per-episode swing over
time with a yearly median line, heavy-topic position against an all-runs reference line, and
three leaderboards. Every episode name and scatter dot jumps to that episode.

**Interviewer** — Terry's side, from the dialogue-act dataset: role mix by year, response
markers as small multiples (empathy gets its own scale — a 1.4% base rate is invisible next to
a 60% question rate), sentence-level act mix, and median response length against insight
density.

## Conventions carried over from the pipeline

- Folded emotion categories match `DOM_TO_CAT` in `analysis/scripts/05_emotion_timelines.py`.
  Change one, change both.
- A run counts as emotional when its top non-neutral GoEmotions label scores ≥ 0.20; otherwise
  it is drawn as neutral. That floor is inlined in phase 2c's `dominant()` function.
- Valence is mean(positive) − mean(negative) over the canonical GoEmotions sentiment groupings,
  so the range is narrow (roughly −0.3 … +0.3) by construction. Axis ticks are not padded out
  to ±1.
- Emotion labels are raw GoEmotions pseudo-labels for 99.7% of runs — see "Known limitations"
  in `analysis/data/README.md` before reading year-over-year shifts as real.
