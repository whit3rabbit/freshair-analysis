#!/usr/bin/env python3
"""CLI for the Fresh Air interviewer-coach skill.

Wraps featurize.py + ../model/numpy_model.py. Called by Claude (via Bash) as
part of using this skill - see SKILL.md for the full per-turn flow. State
(rolling emotion trajectory, run counter, prev_gross) persists in a JSON file
between calls so multi-turn interviews don't need to replay history each time.

Subcommands:
  split          Show the guest turn split into sentences, so you know exactly
                 what to tag before calling `coach`.
  coach          Featurize the guest's turn + your sentence tags, run the
                 model, print the coach card. Advances state.
  record         Log Terry's actual (drafted) response text, so the next
                 `coach` call has the right prev_gross context. Does not
                 predict anything.
  reset          Start a fresh interview session (clears state.json).
  counterfactual Re-run `coach` with specific input features overridden, to
                 show how the guest's *state* (not Terry's choice - see note
                 below) would need to differ to change the prediction.

Usage:
  predict.py split --guest-text "TEXT"
  predict.py coach --guest-text "TEXT" --sentence-tags '[{"dialogue_act":"statement","is_insight":false}]'
  predict.py record --response-text "TEXT"
  predict.py reset
  predict.py counterfactual --guest-text "TEXT" --sentence-tags '[...]' --set lex_grief_loss=1

Note on counterfactuals: role/flags/length_band are model OUTPUTS, not inputs
- there is no supported way to ask "what if Terry pivots here," because the
  forecast heads are not conditioned on Terry's chosen action, only on the
  guest's current state. What IS supported: flipping INPUT features (lexicon
  flags, heavy-topic, valence, ...) to see how a different guest state would
  change the prediction. `--set <feature_name>=<value>` takes any name from
  ../model/meta.json's feature_names.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR_DEFAULT = str(HERE.parent / "model")
STATE_PATH_DEFAULT = str(HERE.parent / "state.json")

sys.path.insert(0, str(HERE))
import featurize  # noqa: E402


def _load_predictor(model_dir):
    sys.path.insert(0, model_dir)
    from numpy_model import PolicyPredictor
    return PolicyPredictor(model_dir)


def cmd_split(args):
    sentences = featurize.sentence_split(args.guest_text)
    print(json.dumps({
        "n_sentences": len(sentences),
        "sentences": [{"i": i, "text": s} for i, s in enumerate(sentences)],
        "note": "tag each of these with {dialogue_act, is_insight} in order, "
                "then pass the array as --sentence-tags to `coach`",
    }, indent=1))


def _card_with_tempo(pred, tab, traj, new_state):
    card = pred.predict(tab, traj)
    card["tempo"] = featurize.tempo(new_state)
    return card


def cmd_coach(args):
    state = featurize.load_state(args.state)
    tags = json.loads(args.sentence_tags)
    tab, traj, new_state, _X, style = featurize.build_turn(args.guest_text, tags, state)
    pred = _load_predictor(args.model_dir)
    card = _card_with_tempo(pred, tab, traj, new_state)
    featurize.apply_style(card, style)
    featurize.save_state(args.state, new_state)
    print(json.dumps(card, indent=1))


def cmd_record(args):
    state = featurize.load_state(args.state)
    new_state = featurize.record_response(args.response_text, state)
    featurize.save_state(args.state, new_state)
    print(json.dumps({"prev_gross": new_state["prev_gross"]}, indent=1))


def cmd_reset(args):
    featurize.save_state(args.state, featurize.default_state())
    print(f"state reset: {args.state}")


def cmd_counterfactual(args):
    state = featurize.load_state(args.state)
    tags = json.loads(args.sentence_tags)
    tab, traj, new_state, _X, style = featurize.build_turn(args.guest_text, tags, state)
    pred = _load_predictor(args.model_dir)
    baseline = _card_with_tempo(pred, tab, traj, new_state)
    featurize.apply_style(baseline, style)

    cf_tab = tab.copy()
    overrides = {}
    for item in (args.set or []):
        name, _, raw = item.partition("=")
        if name not in featurize.FEATURE_NAMES:
            raise SystemExit(f"unknown feature name: {name!r} (see model/meta.json feature_names)")
        idx = featurize.FEATURE_NAMES.index(name)
        cf_tab[idx] = float(raw)
        overrides[name] = float(raw)
    cf_card = _card_with_tempo(pred, cf_tab, traj, new_state)
    featurize.apply_style(cf_card, style)

    # counterfactual is a what-if, not a real turn - don't persist state from it
    print(json.dumps({"overrides": overrides, "baseline": baseline, "counterfactual": cf_card}, indent=1))


def _add_common(sp):
    # Defined per-subcommand (not on the top-level parser) so --state/--model-dir
    # can appear anywhere after the subcommand name, e.g.
    # `predict.py coach --state foo.json --guest-text ...`.
    sp.add_argument("--state", default=STATE_PATH_DEFAULT, help="path to state.json")
    sp.add_argument("--model-dir", default=MODEL_DIR_DEFAULT, help="dir with weights.npz/meta.json/numpy_model.py")
    return sp


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    sp = _add_common(sub.add_parser("split"))
    sp.add_argument("--guest-text", required=True)
    sp.set_defaults(func=cmd_split)

    cp = _add_common(sub.add_parser("coach"))
    cp.add_argument("--guest-text", required=True)
    cp.add_argument("--sentence-tags", required=True, help="JSON array, one {dialogue_act, is_insight} per sentence")
    cp.set_defaults(func=cmd_coach)

    rp = _add_common(sub.add_parser("record"))
    rp.add_argument("--response-text", required=True)
    rp.set_defaults(func=cmd_record)

    xp = _add_common(sub.add_parser("reset"))
    xp.set_defaults(func=cmd_reset)

    fp = _add_common(sub.add_parser("counterfactual"))
    fp.add_argument("--guest-text", required=True)
    fp.add_argument("--sentence-tags", required=True)
    fp.add_argument("--set", action="append", help="feature_name=value, repeatable")
    fp.set_defaults(func=cmd_counterfactual)

    args = p.parse_args()
    try:
        args.func(args)
    except ValueError as e:
        # e.g. featurize.build_turn()'s sentence-tag count mismatch - fail with
        # a short message like cmd_counterfactual's --set validation already
        # does, not a raw traceback exposing internal file paths.
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
