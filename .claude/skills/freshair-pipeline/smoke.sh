#!/bin/bash
# freshair-pipeline smoke driver: end-to-end verification of the analysis pipeline.
# Runs stages 1-3 in full (stdlib python3, seconds each) and stage 4 on a
# 5-episode slice (FRESHAIR_LIMIT=5, needs .venv with torch+transformers).
# Asserts every output. Safe to rerun: checkpoints and hand-written
# interpretation files are preserved.
#
# Usage (from anywhere):
#   bash .claude/skills/freshair-pipeline/smoke.sh
set -eu
cd "$(dirname "$0")/../../.."

say() { printf '\n== %s\n' "$1"; }
die() { printf 'FAIL: %s\n' "$1" >&2; exit 1; }

say "stage 0: corpus files present with expected line counts"
for f in dialogue.jsonl full_transcripts.jsonl gross_questions.jsonl; do
  [ -s "freshair_data/$f" ] || die "missing freshair_data/$f (corpus is pre-provisioned, not re-downloadable)"
done
python3 - << 'EOF'
exp = {"dialogue.jsonl": 1916, "full_transcripts.jsonl": 1071, "gross_questions.jsonl": 43072}
for f, n in exp.items():
    got = sum(1 for _ in open(f"freshair_data/{f}"))
    assert got == n, f"{f}: expected {n} lines, got {got}"
print("corpus line counts ok:", exp)
EOF

say "stage 1: technical profile (full corpus, stdlib)"
time python3 analysis/scripts/01_technical_profile.py
python3 -c "
import json
s = json.load(open('analysis/data/technical_stats.json'))
assert s['corpus']['episode_records'] == 1916
assert s['questions']['gross_turns_total'] == 43072
print('stage 1 ok: 1916 episodes, 43072 GROSS turns')
"

say "stage 2: turn role classifier (full corpus, stdlib)"
time python3 analysis/scripts/02_turn_roles.py
python3 -c "
import json
s = json.load(open('analysis/data/turn_role_stats.json'))
assert set(s['role_counts']) >= {'question', 'statement', 'backchannel', 'station_id'}
assert s['interview_talk']['turns'] > 30000
print('stage 2 ok:', {k: v['turns'] for k, v in list(s['role_counts'].items())[:4]})
"

say "stage 3: lexicon mood classifier (full corpus, stdlib)"
time python3 analysis/scripts/03_guest_mood.py
python3 -c "
import json
s = json.load(open('analysis/data/mood_stats.json'))
assert s['method']['runs_total'] == 39305
assert s['baseline_response']['n'] == 37271
assert s['state_prevalence']['grief_loss']['runs'] == 1510
print('stage 3 ok: 39305 runs, baseline n', s['baseline_response']['n'])
"

say "stage 4: GoEmotions model pass (5-episode smoke, needs .venv)"
if [ ! -x .venv/bin/python ]; then
  die ".venv missing. Create it first:
  python3 -m venv .venv && .venv/bin/pip install torch transformers"
fi
time FRESHAIR_LIMIT=5 .venv/bin/python analysis/scripts/04_model_emotions.py
python3 - << 'EOF'
import json
from pathlib import Path
smoke = Path("analysis/data/model_emotions_smoke.jsonl")
lines = smoke.read_text().splitlines()
assert len(lines) >= 100, f"smoke output too small: {len(lines)} lines"
rec = json.loads(lines[0])
assert len(rec["emotions"]) == 28, f"expected 28 emotion scores, got {len(rec['emotions'])}"
real = Path("analysis/data/model_emotions.jsonl")
checkpoint_status = "absent"
if real.exists():
    n = sum(1 for _ in real.open())
    # <= not ==: the checkpoint is resumable/partial by design (see CLAUDE.md's
    # "Repo state") until the full ~7min run completes. Only flag it if it has
    # MORE lines than the corpus could ever produce - that's actual corruption
    # (e.g. duplicate/unmerged keys), not just an incomplete run.
    assert n <= 39305, f"checkpoint has more lines than possible: {n} (max 39305) - likely corrupted"
    checkpoint_status = "complete (39305/39305)" if n == 39305 else f"partial ({n}/39305 runs)"
print(f"stage 4 ok: {len(lines)} smoke runs, 28-dim vectors, checkpoint {checkpoint_status}")
EOF

say "stage 5: interview engine eval suite (fine-tuning loop)"
[ -s policy_engine/fixtures_corpus.json ] || python3 policy_engine/build_fixtures.py > /dev/null
python3 policy_engine/test_engine.py 2>&1 | tail -3

say "stage 6: emotion timeline JSON + visualizer assets"
if [ ! -s docs/data/emotion_timelines.json ]; then
  # Regenerating from a partial checkpoint zeroes out every uncovered episode
  # (see CLAUDE.md's "Repo state" / this SKILL.md's "Do not run it yet") - only
  # auto-run 05 if the checkpoint is actually complete, don't silently corrupt
  # the timeline just because the committed output file happened to go missing.
  python3 -c "
import sys
from pathlib import Path
p = Path('analysis/data/model_emotions.jsonl')
n = sum(1 for _ in p.open()) if p.exists() else 0
sys.exit(0 if n == 39305 else 1)
" || die "docs/data/emotion_timelines.json is missing and analysis/data/model_emotions.jsonl is not the full 39305-run checkpoint - regenerating now would overwrite it with zeroed emotions for uncovered episodes. Run stage 4 to completion first."
  python3 analysis/scripts/05_emotion_timelines.py > /dev/null
fi
python3 -c "
import json
d = json.load(open('docs/data/emotion_timelines.json'))
assert d['meta']['runs'] == 39305
cats = set()
for e in d['episodes']:
    ps = [r['p'] for r in e['runs']]
    assert ps and all(ps[i] <= ps[i+1] + 1e-9 for i in range(len(ps)-1)), e['id']
    for r in e['runs']:
        assert r['cat'] in ('engaged','warmth','joy','sadness','anger','fear','neutral'), r
        assert isinstance(r['heavy'], bool) and 'dv' in r
        cats.add(r['cat'])
assert cats == {'engaged','warmth','joy','sadness','anger','fear','neutral'}
print('timelines ok:', d['meta']['episodes'], 'episodes, monotonic, all 7 categories present')
"
for f in docs/index.html docs/vendor/d3.v7.min.js; do
  [ -s "$f" ] || die "missing $f (visualizer asset)"
done
echo "ok: visualizer assets present (serve: python3 -m http.server 8123 --directory docs)"

say "stage 7: emotional arc statistics"
python3 analysis/scripts/06_emotional_arc.py > /dev/null
python3 -c "
import json
s = json.load(open('analysis/data/arc_stats.json'))
assert s['arc']['episodes'] == 1070
assert s['transitions']['total'] == 38235
assert s['recovery']['negative_runs'] == 5022
assert s['close']['median_last_warm_position'] == 0.982
print('arc ok: 1070 episodes, 38235 transitions, recovery median',
      s['recovery']['median_runs_to_positive'])
"

say "postconditions: hand-written files survived the reruns"
for f in analysis/00_SUMMARY.md analysis/01_interpretation.md \
         analysis/03_interpretation.md analysis/04_interpretation.md \
         analysis/06_interpretation.md; do
  [ -s "$f" ] || die "$f missing or empty (reruns must not consume hand-written docs)"
done
echo "ok: summary + 3 interpretation companions intact"

printf '\nALL STAGES PASS\n'
