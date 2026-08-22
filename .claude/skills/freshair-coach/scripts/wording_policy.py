"""Corpus-measured wording-policy data, vendored from ../../../policy_engine/
(policy.py + engine.py's classify()) so this skill is self-contained - no
cross-repo import, so it can move to its own repo without a rewrite.

This is a COPY, not a live reference. If policy_engine/policy.py's tables or
policy_engine/engine.py's classify() change, update this file to match -
each file has a comment pointing at the other so a future edit doesn't
silently drift.

Every number here is measured from the Fresh Air corpus (see policy_engine/
policy.py's own docstring for provenance). Do not hand-tune aesthetics;
change these only when the corpus measurement changes.
"""

from dataclasses import dataclass


@dataclass
class Policy:
    name: str
    length: tuple  # word-count band for her next turn
    form: str  # 'question' | 'statement' | 'any'
    question_share: float
    empathy_allowed: bool = False
    pivot_allowed: bool = True
    hedge_boost: bool = False
    openers: tuple = ()
    quote_device: bool = False
    clip_setup: bool = False
    needs_you: bool = True
    source: str = ""


OPEN_INVITATION = (("tell me", 1), ("what", 4), ("how", 3), ("so", 3), ("when", 2))
PIN_DOWN = (("did you", 3), ("were you", 2), ("is that", 1))
MIXED = (("what", 3), ("how", 3), ("did you", 2), ("so", 2), ("when", 1))

POLICIES = {
    "express_fear": Policy(
        name="express_fear",
        length=(6, 15),
        form="question",
        question_share=0.90,
        openers=(("what", 3), ("did you", 2), ("how", 2)),
        source="04: fear>=0.5 -> med wc 13, questions 54.2%",
    ),
    "express_sadness": Policy(
        name="express_sadness",
        length=(12, 30),
        form="any",
        question_share=0.53,
        empathy_allowed=True,
        openers=MIXED,
        source="04: sadness>=0.5 -> questions 53.3%, empathy 3.3%, med wc 19",
    ),
    "express_embarrassment": Policy(
        name="express_embarrassment",
        length=(1, 12),
        form="any",
        question_share=0.20,
        needs_you=False,
        source="04: embarrassment>=0.5 -> med wc 10, backchannel 11.5%",
    ),
    "gratitude_or_close": Policy(
        name="gratitude_or_close",
        length=(15, 55),
        form="any",
        question_share=0.28,
        openers=(("so", 2), ("you", 2), ("well", 1)),
        quote_device=True,
        source="04: gratitude>=0.5 -> statements 64.8%, med wc 41; also pos>=0.8",
    ),
    "express_joy": Policy(
        name="express_joy",
        length=(10, 25),
        form="any",
        question_share=0.45,
        clip_setup=True,
        openers=MIXED,
        source="04: joy>=0.5 -> clip setups 5.9%, next answers 39",
    ),
    "express_amusement": Policy(
        name="express_amusement",
        length=(1, 15),
        form="any",
        question_share=0.37,
        needs_you=False,
        source="04: amusement>=0.5 -> statements 53.4%, backch 7.5%",
    ),
    "guarded": Policy(
        name="guarded",
        length=(8, 22),
        form="any",
        question_share=0.35,
        pivot_allowed=False,
        hedge_boost=True,
        openers=(("you", 2), ("we", 1), ("is that", 1)),
        source="03: guarded -> pivot 4.3% vs 20% baseline, hedges 26.1%",
    ),
    "steady": Policy(
        name="steady",
        length=(12, 24),
        form="any",
        question_share=0.45,
        hedge_boost=True,
        openers=MIXED,
        source="03: defensiveness -> near-baseline mix, hedges 20.6%",
    ),
    "heavy_topic": Policy(
        name="heavy_topic",
        length=(18, 32),
        form="any",
        question_share=0.55,
        quote_device=True,
        openers=OPEN_INVITATION,
        source="03: trauma topic -> med wc 26, questions 54.9%; empathy flat",
    ),
    "default": Policy(
        name="default",
        length=(12, 40),
        form="any",
        question_share=0.45,
        hedge_boost=True,
        openers=MIXED,
        quote_device=True,
        source="01/03: med wc 16-18, questions 44.9%, hedges 16.1%, pivots 20%",
    ),
}

BANNED_SIGNPOSTS = (
    "let me ask you about",
    "i want to ask you about",
    "my next question is",
    "let me pivot to",
)
EMPATHY_PHRASES = (
    "i'm so sorry",
    "im so sorry",
    "that must have been",
    "that must be",
    "my condolences",
    "i can't imagine",
)
HEDGES = ("you know", "kind of", "sort of", "i mean", "i guess", "i don't know")
PIVOTS = ("so", "well", "now", "but")
BACKCHANNELS = ("yeah", "right", "mm-hmm", "ok", "okay", "oh", "sure", "huh")
QUOTE_FRAGMENT_MAX_WORDS = 12

# Two-axis situation classifier, ported verbatim from policy_engine/engine.py's
# classify() - topic axis = lexicon states (03_guest_mood.py's STATES, already
# computed by this skill's own featurize.lexicon_states()), register axis =
# GoEmotions scores >= 0.5.
REGISTER_EMOTIONS = ("embarrassment", "fear", "sadness", "gratitude", "joy", "amusement")
HEAVY_STATES = {"grief_loss", "trauma_fear", "anger", "regret_shame"}


def classify(states, emotions=None, pos=None):
    """Two-axis situation id. Precedence runs strongest-constraint first."""
    emotions = emotions or {}

    if "guarded_evasive" in states:
        return "guarded"
    if emotions.get("embarrassment", 0) >= 0.5:
        return "express_embarrassment"
    if emotions.get("fear", 0) >= 0.5:
        return "express_fear"
    if emotions.get("sadness", 0) >= 0.5:
        return "express_sadness"
    if emotions.get("gratitude", 0) >= 0.5 or (pos is not None and pos >= 0.9):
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
