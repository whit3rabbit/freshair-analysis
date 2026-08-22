---
name: freshair-coach
description: Coaches an interviewer through a live conversation by predicting what Terry Gross would do next - question vs statement, empathy/hedge/pivot, response length, and a forecast of how the guest is likely to respond - using a model trained on 1,066 real Fresh Air episodes. Use this whenever the user is drafting interview questions, prepping follow-ups for a guest's last answer, role-playing or rehearsing an interview, asking "what would Terry Gross ask here" or "how should I respond to this," or wants feedback on interview technique (empathy, pivoting, hedging, pacing) grounded in measured behavior rather than a guess - even if they don't say "coach," "Fresh Air," or name this skill explicitly, e.g. when they paste a guest's answer and ask what to ask next, or describe an interview they're about to do.
---

# Fresh Air interviewer coach

Wraps a small multi-task model (`model/`, exported from `colab/freshair_training_nn.ipynb`)
that predicts Terry Gross's next-turn behavior from a guest's current state: what *kind* of
response she'd give (question/statement/backchannel/clip_setup), whether she'd lead with
empathy, hedge, or pivot, roughly how long her response would run, and a forecast of how the
guest is likely to respond next (valence, whether they'll go "heavier," how much they'll say).

This is a **coach**, not a scriptwriter. It never generates the interviewer's actual words -
you (Claude) draft those, using the coach card as a directional guide. Treat its predictions as
"here's what the data says Terry tends to do in situations like this," not certainty: see
Calibration below before promising the user more confidence than the model actually has.

## When to use this

Trigger on: drafting or reviewing interview questions/follow-ups, "what would Terry Gross do
here," rehearsing or role-playing an interview, asking for feedback on an interview technique
(empathy, hedging, pivoting, pacing), or being handed a guest's answer and asked what comes
next. The user doesn't need to name Fresh Air or this skill explicitly - "here's what my guest
just said, what should I ask next" is enough.

## Per-turn workflow

Everything below runs via the two scripts in `scripts/`, called with Bash. State (rolling
10-turn emotion trajectory, run counter, Terry's last actual response) persists in
`state.json` next to `model/` between calls - you don't need to replay prior turns yourself.

**1. See what needs tagging.**
```bash
.venv/bin/python .claude/skills/freshair-coach/scripts/predict.py split --guest-text "GUEST'S LATEST TURN, VERBATIM"
```
Prints the guest's turn split into sentences with indices. (Run this from the repo root, or
adjust the path; `.venv` is the repo's own venv with torch/transformers already installed.)

**2. Tag each sentence yourself.** For every sentence `split` printed, decide:
- `dialogue_act` - one of `question` (opens a new topic), `probe` (follow-up digging into
  what was just said), `answer` (directly supplies what a preceding question asked for),
  `statement` (declarative content not framed as a direct answer - the common case),
  `backchannel` (short filler: "yeah," "right," "mm-hmm"), `other` (not real dialogue content -
  rare for a guest turn you're coaching on).
- `is_insight` - `true` if the sentence surfaces something reflective, self-aware, or
  revelatory (not just factual/descriptive), `false` otherwise.

This is the one judgment call in the whole pipeline the model can't make for you - everything
else (emotion detection, lexicon flags, topic framing) is computed deterministically from the
text so it can't drift from what the model was trained on. Don't skip or rush this step; a bad
tag set produces a coach card grounded in the wrong read of the guest's turn.

**3. Get the coach card.**
```bash
.venv/bin/python .claude/skills/freshair-coach/scripts/predict.py coach \
  --guest-text "GUEST'S LATEST TURN, VERBATIM" \
  --sentence-tags '[{"dialogue_act":"statement","is_insight":false}, {"dialogue_act":"statement","is_insight":true}]'
```
Returns:
```json
{
  "role": {"question": 0.71, "statement": 0.18, "backchannel": 0.11},
  "flags": {"empathy": {"p": 0.83, "fire": true}, "hedge": {"p": 0.3, "fire": false},
            "pivot": {"p": 0.11, "fire": false}, "has_question": {"p": 0.9, "fire": true}},
  "length_band": "11-25",
  "length_band_p": {"<=10": 0.1, "11-25": 0.4, "26-60": 0.3, "61-120": 0.15, "120+": 0.05},
  "da_fractions": {"question": 0.5, "probe": 0.1, "answer": 0.0, "statement": 0.3, "backchannel": 0.1, "other": 0.0},
  "forecast": {"next_valence": 0.19, "next_heavy_p": 0.76, "next_band": "120+"},
  "tempo": {"valence_slope": -0.08, "heavy_streak": 3},
  "style": {
    "situation": "express_sadness",
    "word_count_range": [12, 30],
    "openers": ["what", "how", "did you", "so", "when"],
    "pivot_words": [],
    "hedge_phrases": [],
    "empathy_phrases": ["that must have been", "that must be", "i can't imagine"],
    "avoid_signposts": ["let me ask you about", "my next question is", "let me pivot to"],
    "quote_device": {"suggested": true, "max_words": 12}
  }
}
```
`role` is sorted by probability (top entry = most likely). `fire` in `flags` means the
probability cleared that flag's *calibrated* decision threshold (tuned on held-out data, shipped
in `model/meta.json`) - never compare to a flat 0.5, thresholds vary a lot per flag (empathy's is
much higher than has_question's, because empathy is rare). `tempo` is computed from `state.json`
history, not the model - `heavy_streak` counts consecutive recent turns flagged heavy-topic.

**`style` is what makes the draft *sound* like Fresh Air, not just hit the right behavioral
targets** - it's corpus-measured wording data (`scripts/wording_policy.py`, vendored from the
earlier `policy_engine/` rule-based engine, not invented style advice), classified into one of ten situations
(`express_sadness`, `guarded`, `heavy_topic`, `gratitude_or_close`, ...) from the same emotion
vector and lexicon states the model itself uses:
- `word_count_range` - a tighter, situation-specific band than `length_band`'s 5 coarse
  buckets (e.g. `express_fear` runs 6-15 words, `heavy_topic` runs 18-32) - use this for the
  actual sentence-length target, not just the bucket.
- `openers` - the measured pool of question/statement opener words for this situation
  (`tell me`, `what`, `how`, `so`, `did you`, ...) - pull from here rather than defaulting to
  generic phrasing.
- `pivot_words`/`hedge_phrases`/`empathy_phrases` - only populated when the matching flag
  actually fired *and* the situation's corpus policy allows it (empathy phrasing is rare even
  under `express_sadness` - ~3.3% of turns - so use it sparingly, once, not as a reflex).
  `avoid_signposts` are phrases Terry essentially never uses (0.2-0.8% of turns) - explicit
  "let me ask you about X" framing reads as un-Terry regardless of what the flags say.
- `quote_device` - when `suggested`, consider quoting a short (`max_words`) fragment of the
  guest's own words back before your question - a real, measured device in her interviewing,
  not just "be a good listener" advice.
- `style.notes`, when present, flags a genuine tension between what the model predicted and
  what the corpus wording policy says for this situation (e.g. the model predicts empathy but
  this situation's measured phrasing never uses condolence language) - read these, they're the
  most interesting signal in the card when they appear.

**4. Draft the actual response**, using the card as a guide: lean toward the top `role`, honor
flags that fired (lead with empathy if `empathy.fire`, avoid an opening "So .../Well .../Now
.../But ..." pivot if `pivot.fire` is false and the guest is mid-disclosure), keep it roughly
inside `style.word_count_range` (tighter and more useful than `length_band`), pull an opener
and any phrase pools from `style` rather than defaulting to your own phrasing, and read
`forecast` as "here's what tends to happen to the guest next if you behave like this" - useful
context for the user, not an instruction to follow blindly.

**5. Log what was actually said**, so the next turn's coaching has the right context:
```bash
.venv/bin/python .claude/skills/freshair-coach/scripts/predict.py record --response-text "THE RESPONSE YOU JUST DRAFTED, VERBATIM"
```
This doesn't predict anything - it just classifies the response's role/empathy/hedge and
word count (same deterministic rules the training data was built with) and stores it as
`prev_gross` context for the next `coach` call.

**6. Repeat from step 1** for the guest's next turn.

**New session:** run `predict.py reset` before turn 1 of a new interview (or point `--state` at
a fresh path per session) - otherwise you're coaching against a stale trajectory from whatever
interview ran last.

## Counterfactuals

You can ask "what if the guest's state were different" - but not "what if Terry chose
differently," because `role`/`flags`/`length_band` are model *outputs*, not inputs the forecast
is conditioned on. What's genuinely supported: overriding an input feature (a lexicon flag, the
heavy-topic flag, valence, ...) and re-predicting, to show how a different guest state would
shift the prediction:
```bash
.venv/bin/python .claude/skills/freshair-coach/scripts/predict.py counterfactual \
  --guest-text "..." --sentence-tags '[...]' --set lex_grief_loss=1 --set heavy=1
```
Prints `baseline` and `counterfactual` cards side by side. Feature names come from
`model/meta.json`'s `feature_names`; the full list is also in `scripts/featurize.py`'s
`FEATURE_NAMES`.

## Calibration - be honest with the user about this

This model is directionally useful, not highly accurate - be upfront about that if the user
asks how much to trust it. From the last evaluated export (`model/meta.json`'s `test_scores`
vs `gbm_baseline`): `role` macro-F1 ~0.27, flag AUCs mostly 0.58-0.63 (only modestly better
than a coin flip), `next_valence` MAE ~0.17. That's genuine, non-random signal - a GBM baseline
trained on the same features lands in the same range, and role/flag predictions are well above
chance - but it's nowhere near "the model knows what Terry will do." Present coach-card numbers
as informed nudges ("the data leans toward empathy here, worth considering"), not verdicts.

Two feature caveats worth knowing if the user pushes on why a prediction seems off:
`guest_polarity` is almost always "neutral" (an upstream pipeline quirk, not a live bug -
reproduced faithfully here for train/serve consistency, see `scripts/featurize.py`'s docstring)
and `personal_vs_topical` is null for the majority of turns (no lexicon-state sentences
matched) - neither carries much signal, don't lean on them for interpretation.

## Optional: faster repeat calls (MCP server)

Everything above uses `predict.py` via Bash, which works with no setup - but every `coach`
call is a fresh Python process, and importing torch/transformers plus loading the GoEmotions
model costs ~2.5s every single time (measured directly), on top of ~20-80ms of actual
inference. For a short coaching session that's fine. For a long session (many guest turns),
that 2.5s tax repeats on every turn.

`scripts/mcp_server.py` fixes this by loading everything once and staying warm - a real
round-trip (connect + `coach` with inference) measured at ~0.6s total, most of that being the
test client's own startup, not the server. **This is opt-in, not the default** - nothing
auto-starts it, nothing in Claude Code is pre-configured to use it.

To use it:
1. Start the server (it'll stay running until you stop it):
   ```bash
   .venv/bin/python .claude/skills/freshair-coach/scripts/mcp_server.py --port 8765
   ```
2. Register it with Claude Code once: `claude mcp add --transport http freshair-coach http://127.0.0.1:8765/mcp`
   (run `claude mcp add --help` first to confirm the current flag syntax for your version).
3. Reload/restart the Claude Code session so it picks up the new server.
4. The same five operations (`split`/`coach`/`record`/`reset`/`counterfactual`) now appear as
   `mcp__freshair-coach__*` tools with identical inputs/outputs to the CLI - use those instead
   of the `predict.py` Bash calls above for the rest of the session.

If the server isn't running or registered, just keep using the Bash-CLI workflow documented
above - nothing else about this skill changes either way, since both entry points call the
same `scripts/featurize.py` functions.

**One server, one session at a time.** Both entry points default `state_path` to the same
fixed `state.json` next to `model/`. That's fine for a single coaching session, but if you
keep the MCP server running and use it for two overlapping interviews (e.g. two Claude Code
sessions on the same machine), they'll read/write the same rolling-trajectory file with no
locking - pass a distinct `state_path` per concurrent session to each tool call.

## If the model needs retraining or re-exporting

The full pipeline (data → training notebook → export) lives outside this skill - see
`CLAUDE.md` and `README.md` at the repo root, and `colab/freshair_training_nn.ipynb`'s Export
cell. To update this skill after a new export, replace the three files in `model/`
(`weights.npz`, `meta.json`, `numpy_model.py`) - `scripts/featurize.py`'s constants
(`GOEMOTIONS_28`, `FOLDED`, feature order) must match whatever `featurize_X` the notebook used
to build that export, or predictions will silently be wrong. If the notebook's feature
contract ever changes, update `scripts/featurize.py`'s `featurize_X`/`FEATURE_NAMES` to match
it exactly - they're meant to be identical copies, not independent implementations.

The `style` field's wording data lives in `scripts/wording_policy.py`, a **vendored copy** of
`policy_engine/policy.py` and `policy_engine/engine.py`'s `classify()` (repo root, two levels
up) - deliberately not a live cross-repo import, so this skill folder is self-contained and
publishable on its own (see the repo root `.claude-plugin/` files). If `policy_engine/`'s
measured tables or `classify()` change, update `scripts/wording_policy.py` to match by hand -
each file has a comment pointing at the other.
