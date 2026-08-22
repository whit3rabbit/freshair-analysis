"""Interview engine: classify a guest answer, pick the measured response policy,
generate a follow-up, validate it against the corpus-measured limits, and repair
until it passes.

The generated text is a template rendering that satisfies the measurable
constraints (length band, form, opener class, wording bans, quote cap). At
runtime an LLM renders the final prose from the returned spec; the validator
still gates whatever text is produced. The tests exercise spec + template
output end to end.

Classification is two-axis (analysis/04_interpretation.md):
  topic axis   = lexicon states from 03_guest_mood.py
  register axis = GoEmotions scores (>= 0.5)
Tests pass precomputed emotion vectors (from the corpus checkpoint); live use
can call live_register() with the repo .venv.
"""

import importlib.util
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))

from policy import EMPATHY_PHRASES, BANNED_SIGNPOSTS, HEDGES, PIVOTS, \
    BACKCHANNELS, QUOTE_FRAGMENT_MAX_WORDS, POLICIES, Policy

WORD = re.compile(r"[a-z']+")

_spec = importlib.util.spec_from_file_location(
    "guest_mood", ROOT / "analysis" / "scripts" / "03_guest_mood.py")
mood = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mood)

REGISTER_EMOTIONS = ("embarrassment", "fear", "sadness", "gratitude", "joy", "amusement")
HEAVY_STATES = {"grief_loss", "trauma_fear", "anger", "regret_shame"}


def words(text):
    return WORD.findall(text.lower())


def classify(states, emotions=None, pos=None):
    """Two-axis situation id. Precedence runs strongest-constraint first.

    Vendored (copy, not import) in .claude/skills/freshair-coach/scripts/
    wording_policy.py - update that copy if this function's logic changes."""
    emotions = emotions or {}
    top = max(REGISTER_EMOTIONS,
              key=lambda e: emotions.get(e, 0.0)) if emotions else None

    if "guarded_evasive" in states:
        return "guarded"
    if emotions.get("embarrassment", 0) >= 0.5:
        return "express_embarrassment"
    if emotions.get("fear", 0) >= 0.5:
        return "express_fear"
    if emotions.get("sadness", 0) >= 0.5:
        return "express_sadness"
    if emotions.get("gratitude", 0) >= 0.5 or (pos is not None and pos >= 0.9):
        # 0.9 not 0.8: warm share only surges in the final decile
        # (19.1% -> 42.8%, arc_stats close section)
        return "gratitude_or_close"
    if emotions.get("amusement", 0) >= 0.5:
        return "express_amusement"
    if emotions.get("joy", 0) >= 0.5:
        return "express_joy"
    if "defensiveness" in states:
        return "steady"
    if HEAVY_STATES & set(states):
        return "heavy_topic"
    return "default"


def classify_answer(text, emotions=None, pos=None):
    return classify(mood.run_states([text]), emotions, pos)


def live_register(text):
    """Classify text with the GoEmotions model. Requires repo .venv."""
    import torch
    from transformers import pipeline
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    clf = pipeline("text-classification",
                   model="SamLowe/roberta-base-go_emotions", device=device)
    scores = clf(text[:350], top_k=None, truncation=True, max_length=512)[0]
    return {d["label"]: d["score"] for d in scores}


# ---------------------------------------------------------------- generation

def _quote_fragment(answer, rng):
    """Up to QUOTE_FRAGMENT_MAX_WORDS of the guest's own words, verbatim cap."""
    sents = re.split(r"(?<=[.!?])\s+", answer.strip())
    if not sents:
        return None
    sent = rng.choice(sents[:5])
    toks = sent.split()
    if len(toks) > QUOTE_FRAGMENT_MAX_WORDS:
        toks = toks[:QUOTE_FRAGMENT_MAX_WORDS]
    frag = " ".join(toks).strip('",.!?;:')
    return frag if len(frag.split()) >= 3 else None


QUESTION_TAILS = {
    "tell me": "about that.",
    "what": "was that like for you?",
    "how": "did that hit you?",
    "did you": "feel that at the time?",
    "were you": "aware of it at the time?",
    "is that": "how you remember it?",
    "when": "did you first see it that way?",
    "so": "what happened next, for you?",
    "you": None,   # statement lead-in: filled from the answer
    "we": None,
    "well": None,
}

# Band-fitting extenders. Each contains 'you' (guest-addressed rule) and
# stays inside her measured register (no announcing, no condolence).
EXTENDERS = (
    "the part I keep coming back to with you",
    "and I'm wondering what it settled into for you",
    "because the way you tell it matters here",
)


def _fit_band(text, spec):
    """Grow into the policy's length floor with measured-register extenders,
    and shed optional devices if over the ceiling. Deterministic."""
    lo, hi = POLICIES[spec["situation"]].length
    i = 0
    while len(text.split()) < lo and i < len(EXTENDERS):
        q = text.rstrip().endswith("?")
        text = text.rstrip(".? ") + ", " + EXTENDERS[i] + ("?" if q else ".")
        i += 1
    if len(text.split()) > hi:
        text = text.replace(" We should hear that clip.", "")
        if len(text.split()) > hi:
            for e in EXTENDERS:
                text = text.replace(", " + e, "")
    return text


def _render(spec, answer, rng, strategy=None):
    """Produce follow-up text from a spec. strategy injection point for tests."""
    if strategy is not None:
        return strategy(spec, answer, rng)
    opener = spec["opener"]
    frag = spec.get("fragment")

    if spec["form"] == "backchannel":
        return rng.choice(BACKCHANNELS)

    if opener in ("you", "we", "well"):
        core = f"{opener} said {frag}." if frag else f"{opener}'ve been carrying that."
        if spec["form"] == "question":
            text = core + " What stayed with you?"
        elif spec["situation"] == "gratitude_or_close":
            text = core + " Hearing that means a lot to the people listening too."
        else:
            text = core + " That lands differently now."
    else:
        tail = QUESTION_TAILS.get(opener) or "what was that like for you?"
        if opener == "tell me":
            text = "Tell me more about " + (frag if frag else "that") + "."
        elif frag and len(frag.split()) <= 6:
            text = f"{opener}, about {frag}, {tail}"
        else:
            text = f"{opener} {tail}"

    parts = []
    if spec["pivot"]:
        parts.append(spec["pivot"].capitalize())
    if spec["hedge"]:
        parts.append(rng.choice(HEDGES))
    parts.append(text)
    text = " ".join(parts)
    text = _fit_band(text, spec)
    if spec["clip"]:
        term = "?" if spec["form"] == "question" else "."
        text = text.rstrip(".?! ") + term + " We should hear that clip."
    if spec["empathy"]:
        text = rng.choice(["I'm so sorry.", "That must have been hard."]) + " " + text
    return text[0].upper() + text[1:]


def make_spec(situation, answer, seed=0):
    """Spec: the constraint set the follow-up must satisfy."""
    pol = POLICIES[situation]
    rng = random.Random(seed)
    question_form = rng.random() < pol.question_share
    backchannel = (question_form is False
                   and situation in ("express_amusement", "express_embarrassment")
                   and rng.random() < 0.25)
    if backchannel:
        opener = None
    elif question_form:
        opener = _pick_opener(pol, rng)
    else:
        # statement lead-ins open with you/we (measured opener class), or the
        # imperative "tell me" which renders without '?'
        opener = rng.choices(("you", "we", "tell me"), weights=(5, 2, 2), k=1)[0]
    spec = {
        "situation": situation,
        "policy": pol.name,
        "form": "backchannel" if backchannel else ("question" if question_form else "statement"),
        "opener": opener,
        "pivot": rng.choice(PIVOTS) if (pol.pivot_allowed and rng.random() < 0.20) else None,
        "hedge": rng.choice(HEDGES) if (rng.random() < (0.30 if pol.hedge_boost else 0.10)) else None,
        "empathy": pol.empathy_allowed and rng.random() < 0.25,
        "clip": pol.clip_setup and rng.random() < 0.35,
        # quote-then-question device; gratitude always quotes (measured: her
        # close-out reflections lean on the guest's own words)
        "fragment": _quote_fragment(answer, rng) if pol.quote_device and (
            situation == "gratitude_or_close" or rng.random() < 0.5) else None,
        "length": pol.length,
    }
    return spec


def _pick_opener(pol, rng):
    if not pol.openers:
        return "what"
    openers, weights = zip(*pol.openers)
    return rng.choices(openers, weights=weights, k=1)[0]


# ---------------------------------------------------------------- validation

def validate(text, spec):
    """Return a list of violations. Empty list = the follow-up is in policy."""
    pol = POLICIES[spec["situation"]]
    v = []
    n = len(text.split())
    lo, hi = pol.length
    if not (lo <= n <= hi):
        v.append(f"length: {n} words outside [{lo}, {hi}]")
    if spec["form"] == "question" and "?" not in text:
        v.append("form: question-form output missing '?'")
    if spec["form"] == "statement" and text.rstrip().endswith("?"):
        v.append("form: statement-form output ends with '?'")
    if spec["form"] == "backchannel" and n > 6:
        v.append(f"form: backchannel too long ({n} words)")
    low = text.lower()
    for s in BANNED_SIGNPOSTS:
        if s in low:
            v.append(f"wording: signpost '{s}'")
    if not pol.empathy_allowed:
        for p in EMPATHY_PHRASES:
            if p in low:
                v.append(f"wording: condolence '{p}' outside sadness policy")
                break
    if not pol.pivot_allowed and text.split() and text.split()[0].lower() in PIVOTS:
        v.append("wording: pivot opener forbidden after guarded guest")
    if spec.get("fragment") and len(spec["fragment"].split()) > QUOTE_FRAGMENT_MAX_WORDS:
        v.append("wording: quoted guest fragment exceeds 12 words")
    if pol.needs_you and "you" not in low and spec["form"] != "backchannel":
        v.append("wording: guest not addressed ('you' absent)")
    return v


# ---------------------------------------------------------------- repair loop

def _repair(spec, violations):
    """Deterministic behavior change in response to violations."""
    changed = False
    for viol in violations:
        if viol.startswith("length"):
            spec = dict(spec)
            # force short direct form next attempt
            spec["form"] = "question"
            spec["pivot"] = None
            spec["hedge"] = None
            spec["clip"] = False
            spec["empathy"] = False
            spec["fragment"] = None
            changed = True
        elif viol.startswith("wording: condolence"):
            spec = dict(spec)
            spec["empathy"] = False
            changed = True
        elif viol.startswith("wording: signpost"):
            spec = dict(spec)
            spec["pivot"] = "so"
            changed = True
        elif viol.startswith("wording: pivot opener"):
            spec = dict(spec)
            spec["pivot"] = None
            changed = True
        elif viol.startswith("wording: guest not addressed"):
            spec = dict(spec)
            spec["fragment"] = None
            spec["opener"] = "you"
            spec["form"] = "question"
            changed = True
        elif viol.startswith("form"):
            spec = dict(spec)
            spec["form"] = "question"
            changed = True
    return spec, changed


def generate(answer, emotions=None, pos=None, seed=0, strategy=None, max_attempts=6):
    """Full loop: classify -> spec -> render -> validate -> repair until clean.

    Returns dict(situation, spec, text, attempts, violations_history).
    The repair loop is the point: when output misses criteria, behavior changes.
    """
    situation = classify_answer(answer, emotions, pos)
    spec = make_spec(situation, answer, seed=seed)
    history = []
    text = None
    for attempt in range(max_attempts):
        text = _render(spec, answer, random.Random(seed + attempt), strategy=strategy)
        violations = validate(text, spec)
        history.append(violations)
        if not violations:
            return {"situation": situation, "spec": spec, "text": text,
                    "attempts": attempt + 1, "violations_history": history}
        spec, changed = _repair(spec, violations)
        if not changed:
            # no repair rule applies: fall back to the shortest legal form
            spec = dict(spec, form="question", pivot=None, hedge=None,
                        empathy=False, clip=False, fragment=None, opener="what")
    return {"situation": situation, "spec": spec, "text": text,
            "attempts": max_attempts, "violations_history": history,
            "unresolved": validate(text, spec)}
