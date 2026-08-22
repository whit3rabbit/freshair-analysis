"""Response policy tables for the interview engine.

Every number here is measured from the Fresh Air corpus (analysis/00_SUMMARY.md,
phases 1, 2, 2b). Do not hand-tune aesthetics; change these only when the corpus
measurement changes. The test suite enforces that generated follow-ups stay
inside these bands, and the aggregate tests hold the engine's output mix near
her measured mix.

Situation ids are derived two-axis: topic (lexicon states) x register (emotion
model scores >= 0.5). See engine.classify for precedence.

NOTE: .claude/skills/freshair-coach/scripts/wording_policy.py vendors a copy of
these tables (and engine.py's classify()) so that skill is self-contained and
publishable without a cross-repo dependency. If you change POLICIES or the
phrase pools below, update that copy to match.
"""

from dataclasses import dataclass, field


@dataclass
class Policy:
    name: str
    # word-count band for her next turn (hard validator bounds)
    length: tuple
    # 'question' (must contain '?'), 'statement' (must not), 'any'
    form: str
    # share of outputs that should be question-form (distribution target)
    question_share: float
    # condolence-adjacent wording allowed? (only true for expressed sadness)
    empathy_allowed: bool = False
    # so/well/now/but openers allowed? (forbidden after guarded guests)
    pivot_allowed: bool = True
    # elevated hedge density target (guarded, remorse-adjacent situations)
    hedge_boost: bool = False
    # opener pool with weights; open invitations pull longer answers
    openers: tuple = ()
    # device: quote a short fragment of the guest's own words back (<= 12 words)
    quote_device: bool = False
    # clip/tape pivot elevated (joy)
    clip_setup: bool = False
    # require addressing the guest ('you') unless output is a backchannel
    needs_you: bool = True
    # corpus source lines for provenance
    source: str = ""


# Opener pools, measured: tell me 133 / can-could you 108 / what 98 / how 91 /
# so+q 89 / when 84 / why 72 vs closed did you 45 / were you 52 / who 46.
OPEN_INVITATION = (("tell me", 1), ("what", 4), ("how", 3), ("so", 3), ("when", 2))
PIN_DOWN = (("did you", 3), ("were you", 2), ("is that", 1))
MIXED = (("what", 3), ("how", 3), ("did you", 2), ("so", 2), ("when", 1))

POLICIES = {
    # expressed fear: compress to a short direct question (measured median 13)
    "express_fear": Policy(
        name="express_fear",
        length=(6, 15),
        form="question",
        question_share=0.90,
        openers=(("what", 3), ("did you", 2), ("how", 2)),
        source="04: fear>=0.5 -> med wc 13, questions 54.2%",
    ),
    # expressed sadness: the one place condolence wording appears (3.3%)
    "express_sadness": Policy(
        name="express_sadness",
        length=(12, 30),
        form="any",
        question_share=0.53,
        empathy_allowed=True,
        openers=MIXED,
        source="04: sadness>=0.5 -> questions 53.3%, empathy 3.3%, med wc 19",
    ),
    # embarrassment: minimal response, let it pass (med wc 10, backch 11.5%)
    "express_embarrassment": Policy(
        name="express_embarrassment",
        length=(1, 12),
        form="any",
        question_share=0.20,
        needs_you=False,
        source="04: embarrassment>=0.5 -> med wc 10, backchannel 11.5%",
    ),
    # gratitude or final segment: long statement reflection (med wc 41, p10 ~15)
    "gratitude_or_close": Policy(
        name="gratitude_or_close",
        length=(15, 55),
        form="any",
        question_share=0.28,
        openers=(("so", 2), ("you", 2), ("well", 1)),
        quote_device=True,
        source="04: gratitude>=0.5 -> statements 64.8%, med wc 41; also pos>=0.8",
    ),
    # joy expressed: lighter, tape pivot elevated (clip 5.9%)
    "express_joy": Policy(
        name="express_joy",
        length=(10, 25),
        form="any",
        question_share=0.45,
        clip_setup=True,
        openers=MIXED,
        source="04: joy>=0.5 -> clip setups 5.9%, next answers 39",
    ),
    # amusement: statement or backchannel, hand the floor back (next ans 31)
    "express_amusement": Policy(
        name="express_amusement",
        length=(1, 15),
        form="any",
        question_share=0.37,
        needs_you=False,
        source="04: amusement>=0.5 -> statements 53.4%, backch 7.5%",
    ),
    # guarded/declining: drop pivot particles, hedge more, do not press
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
    # defensiveness: stay steady, neither escalate nor retreat
    "steady": Policy(
        name="steady",
        length=(12, 24),
        form="any",
        question_share=0.45,
        hedge_boost=True,
        openers=MIXED,
        source="03: defensiveness -> near-baseline mix, hedges 20.6%",
    ),
    # heavy topic, neutral register: expanded probe, no condolence language
    "heavy_topic": Policy(
        name="heavy_topic",
        length=(18, 32),
        form="any",
        question_share=0.55,
        quote_device=True,
        openers=OPEN_INVITATION,
        source="03: trauma topic -> med wc 26, questions 54.9%; empathy flat",
    ),
    # default: keep moving, short turns, low topic overlap.
    # Floor 12: engine default outputs are substantive turns (backchannels are
    # separate policies); her measured interview-talk median is 16-18 words.
    "default": Policy(
        name="default",
        length=(12, 40),
        form="any",
        question_share=0.45,
        hedge_boost=True,  # baseline hedge rate 16.1%: engine targets 15-25%
        openers=MIXED,
        quote_device=True,
        source="01/03: med wc 16-18, questions 44.9%, hedges 16.1%, pivots 20%",
    ),
}

# Wording rules across all outputs, measured from corpus frequencies.
BANNED_SIGNPOSTS = (
    "let me ask you about",
    "i want to ask you about",
    "my next question is",
    "let me pivot to",
)
# Explicit signposting is 0.2-0.8% of her turns; the engine uses none.
EMPATHY_PHRASES = (
    "i'm so sorry",
    "im so sorry",
    "that must have been",
    "that must be",
    "my condolences",
    "i can't imagine",
)
# Allowed only under express_sadness; corpus rate there is 3.3%.
HEDGES = ("you know", "kind of", "sort of", "i mean", "i guess", "i don't know")
PIVOTS = ("so", "well", "now", "but")
BACKCHANNELS = ("yeah", "right", "mm-hmm", "ok", "okay", "oh", "sure", "huh")
QUOTE_FRAGMENT_MAX_WORDS = 12  # quote-then-question device, capped excerpt
