#!/usr/bin/env python3
"""Optional MCP server for the Fresh Air interviewer-coach skill.

This is NOT the default way to use this skill - see SKILL.md's main workflow,
which uses predict.py via Bash and works with no setup. This server exists
only to remove the ~2.5s torch+transformers import / GoEmotions model-load
tax that predict.py pays fresh on every `coach` call: it loads everything
once at startup and keeps it warm, so repeat `coach` calls in one interview
session drop to roughly the actual inference cost (~20-80ms).

Start it yourself when you want it (not auto-launched by Claude Code - there
is no .mcp.json registering this):
    .venv/bin/python .claude/skills/freshair-coach/scripts/mcp_server.py [--port 8765]

Then register it with Claude Code once (see SKILL.md's "Optional: faster
repeat calls" section for the current `claude mcp add` syntax) and reload
your session. Tools mirror predict.py's subcommands exactly, calling the
same featurize.py functions in-process instead of via a fresh CLI process -
same logic, same state.json, just warm.
"""
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

HERE = Path(__file__).resolve().parent
MODEL_DIR_DEFAULT = str(HERE.parent / "model")
STATE_PATH_DEFAULT = str(HERE.parent / "state.json")

sys.path.insert(0, str(HERE))
import featurize  # noqa: E402

from mcp.server.mcpserver import Context, MCPServer  # noqa: E402


@dataclass
class AppContext:
    predictor: object  # numpy_model.PolicyPredictor, warmed once


@asynccontextmanager
async def app_lifespan(server: MCPServer):
    print("freshair-coach: warming GoEmotions model + policy predictor...", file=sys.stderr)
    featurize.run_goemotions("warm-up")  # pays the ~2.5s load cost once, now, not on first tool call
    sys.path.insert(0, MODEL_DIR_DEFAULT)
    from numpy_model import PolicyPredictor
    predictor = PolicyPredictor(MODEL_DIR_DEFAULT)
    print("freshair-coach: ready", file=sys.stderr)
    yield AppContext(predictor=predictor)


mcp = MCPServer("freshair-coach", lifespan=app_lifespan)


@mcp.tool()
def split(guest_text: str) -> dict:
    """Split the guest's latest turn into sentences. Tag each with
    {dialogue_act, is_insight} (see SKILL.md's criteria) before calling coach."""
    sentences = featurize.sentence_split(guest_text)
    return {
        "n_sentences": len(sentences),
        "sentences": [{"i": i, "text": s} for i, s in enumerate(sentences)],
    }


@mcp.tool()
def coach(guest_text: str, sentence_tags: list[dict], ctx: Context[AppContext],
          state_path: str = STATE_PATH_DEFAULT) -> dict:
    """Featurize the guest's turn + your sentence tags, run the model, return
    the coach card (role/flags/length_band/da_fractions/forecast/tempo/style).
    Advances session state (rolling trajectory, run counter)."""
    predictor = ctx.request_context.lifespan_context.predictor
    state = featurize.load_state(state_path)
    tab, traj, new_state, _X, style = featurize.build_turn(guest_text, sentence_tags, state)
    card = predictor.predict(tab, traj)
    card["tempo"] = featurize.tempo(new_state)
    featurize.apply_style(card, style)
    featurize.save_state(state_path, new_state)
    return card


@mcp.tool()
def record(response_text: str, state_path: str = STATE_PATH_DEFAULT) -> dict:
    """Log Terry's actual (drafted) response text, so the next coach call has
    the right prev_gross context. Does not predict anything."""
    state = featurize.load_state(state_path)
    new_state = featurize.record_response(response_text, state)
    featurize.save_state(state_path, new_state)
    return {"prev_gross": new_state["prev_gross"]}


@mcp.tool()
def reset(state_path: str = STATE_PATH_DEFAULT) -> dict:
    """Start a fresh interview session (clears rolling state)."""
    featurize.save_state(state_path, featurize.default_state())
    return {"status": "reset", "state_path": state_path}


@mcp.tool()
def counterfactual(guest_text: str, sentence_tags: list[dict], ctx: Context[AppContext],
                    overrides: dict[str, float] | None = None,
                    state_path: str = STATE_PATH_DEFAULT) -> dict:
    """Re-run coach with specific INPUT features overridden (see model/meta.json
    feature_names) to see how a different guest state would change the
    prediction. role/flags/length_band are model outputs, not inputs - there
    is no supported way to ask "what if Terry pivots here." Does not persist
    state (this is a what-if, not a real turn)."""
    predictor = ctx.request_context.lifespan_context.predictor
    state = featurize.load_state(state_path)
    tab, traj, new_state, _X, style = featurize.build_turn(guest_text, sentence_tags, state)

    baseline = predictor.predict(tab, traj)
    baseline["tempo"] = featurize.tempo(new_state)
    featurize.apply_style(baseline, style)

    cf_tab = tab.copy()
    applied = {}
    for name, value in (overrides or {}).items():
        if name not in featurize.FEATURE_NAMES:
            raise ValueError(f"unknown feature name: {name!r} (see model/meta.json feature_names)")
        idx = featurize.FEATURE_NAMES.index(name)
        cf_tab[idx] = float(value)
        applied[name] = float(value)
    cf_card = predictor.predict(cf_tab, traj)
    cf_card["tempo"] = featurize.tempo(new_state)
    featurize.apply_style(cf_card, style)

    return {"overrides": applied, "baseline": baseline, "counterfactual": cf_card}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()
    print(f"freshair-coach: serving http://{args.host}:{args.port}/mcp", file=sys.stderr)
    mcp.run(transport="streamable-http", host=args.host, port=args.port)
