"""Featurization for the Fresh Air interviewer-coach skill.

Reproduces analysis/scripts/08_build_training_dataset.py's X-field derivations
and colab/freshair_training_nn.ipynb's featurize_X, for live per-turn inference
against the exported model in ../model/.

Deterministic pieces (lexicon states, personal_vs_topical, folded category,
valence, heavy-topic, prior-turn empathy/hedge/role) are PORTED VERBATIM from
the training pipeline's own regex modules (02_turn_roles.py, 03_guest_mood.py,
04_model_emotions.py, 08_build_training_dataset.py) rather than reimplemented
from memory - that's what guarantees live features can't drift from what the
model was actually trained on. The one piece with no deterministic equivalent
in the training pipeline is dialogue-act + insight classification (phase 6
used MiniMax for this, sentence by sentence) - predict.py's `coach` command
takes those as input instead of guessing them here.

guest_polarity is deliberately hardcoded to "neutral" below, not "improved":
in the real training data it's ~99.9% "neutral" because the upstream field it
was meant to read (a "cat" key in model_emotions.jsonl) was never populated -
see CLAUDE.md's known-limitations note. Reproducing that constant, not a
"smarter" live computation, is what keeps this feature block consistent with
what the model actually learned.
"""

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))
# wording_policy.py is a vendored copy of policy_engine/policy.py + engine.py's
# classify() (repo root, two levels up from this skill) - not a live cross-repo
# import, so this skill folder is self-contained/publishable on its own. See
# wording_policy.py's docstring and policy_engine/policy.py's NOTE for the
# keep-in-sync contract between the two copies.
import wording_policy  # noqa: E402

POLICIES = wording_policy.POLICIES
PIVOTS = wording_policy.PIVOTS
HEDGE_PHRASES_MEASURED = wording_policy.HEDGES
EMPATHY_PHRASES_MEASURED = wording_policy.EMPATHY_PHRASES
BACKCHANNELS = wording_policy.BACKCHANNELS
BANNED_SIGNPOSTS = wording_policy.BANNED_SIGNPOSTS
QUOTE_FRAGMENT_MAX_WORDS = wording_policy.QUOTE_FRAGMENT_MAX_WORDS
classify_situation = wording_policy.classify

# ── GoEmotions model --------------------------------------------------------
# Same model, same call pattern (truncation, top_k=None) as
# analysis/scripts/04_model_emotions.py - do not change without checking that
# script stays in sync, since this is the live half of a train/serve pair.
GOEMOTIONS_MODEL_ID = "SamLowe/roberta-base-go_emotions"

_clf = None


def _get_classifier():
    global _clf
    if _clf is None:
        import torch
        from transformers import pipeline
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        _clf = pipeline("text-classification", model=GOEMOTIONS_MODEL_ID, device=device)
    return _clf


def run_goemotions(text):
    """Return {label: sigmoid score} for all 28 GoEmotions labels."""
    clf = _get_classifier()
    scores = clf([text], top_k=None, truncation=True, max_length=512)[0]
    return {s["label"]: s["score"] for s in scores}


# ── Feature contract constants -----------------------------------------------
# CRITICAL: must exactly match colab/freshair_training_nn.ipynb's featurize
# cell and analysis/scripts/08_build_training_dataset.py's GOEMOTIONS_28 - see
# CLAUDE.md gotchas #1/#2. GOEMOTIONS_28 order is NOT alphabetical.
GOEMOTIONS_28 = ["gratitude", "admiration", "joy", "approval", "excitement", "optimism",
                 "realization", "neutral", "caring", "love", "relief", "amusement",
                 "curiosity", "annoyance", "disapproval", "confusion", "pride", "surprise",
                 "sadness", "desire", "disappointment", "anger", "disgust", "remorse",
                 "grief", "fear", "embarrassment", "nervousness"]
DA_CATS = ["question", "probe", "answer", "statement", "backchannel", "other"]
LEX = ["grief_loss", "trauma_fear", "anger", "defensiveness", "triumph_pride",
       "humor_domain", "regret_shame", "affection_gratitude", "guarded_evasive"]
FOLDED = ["engaged", "warmth", "joy", "sadness", "anger", "fear", "neutral"]
POL = ["positive", "neutral", "negative"]
PVT = ["personal", "topical", "discussing", "__none__"]
CONF_LEVELS = ["high", "medium", "low", "unverified"]
BAND_EDGES = [0, 10, 25, 60, 120, float("inf")]
BAND_LABELS = ["<=10", "11-25", "26-60", "61-120", "120+"]


def band_of(wc):
    for b in range(5):
        if wc <= BAND_EDGES[b + 1]:
            return b
    return 4


def onehot(val, vocab):
    v = [0.0] * len(vocab)
    if val in vocab:
        v[vocab.index(val)] = 1.0
    return v


def featurize_X(X):
    """Copied verbatim from colab/freshair_training_nn.ipynb's featurize_X -
    the runtime contract. Do not hand-tweak without updating the notebook too."""
    pg = X.get("prev_gross") or {}
    daf = X.get("guest_dialogue_act_fractions") or {}
    feats = [
        np.log1p(X["guest_word_count"]),
        float(X.get("guest_n_sentences") or 0),
        float(X.get("guest_insight_fraction") or 0.0),
        float(bool(X.get("guest_has_insight"))),
        float(X["guest_valence"]),
        float(bool(X["guest_heavy_topic"])),
        float(X.get("run_decile") or 0) / 9.0,
        np.log1p(pg.get("prev_gross_word_count", 0)),
        float(bool(pg.get("prev_gross_empathy"))),
        float(bool(pg.get("prev_gross_hedge"))),
        float(bool(X.get("_verified", False))),
    ]
    feats += onehot(X.get("_confidence") or "unverified", CONF_LEVELS)
    feats += onehot(X["guest_folded_category"], FOLDED)
    feats += onehot(X["guest_polarity"], POL)
    feats += onehot(X.get("personal_vs_topical") or "__none__", PVT)
    feats += [float(X["lexicon_states"].get(k, 0)) for k in LEX]
    feats += [float(daf.get(k, 0.0)) for k in DA_CATS]
    feats += list(pg.get("prev_gross_role_onehot") or [0.0] * 5)
    feats += [float(v) for v in X["guest_emotion_vector"]]
    return np.asarray(feats, dtype=np.float32)


FEATURE_NAMES = (
    ["log1p_wc", "n_sent", "insight_frac", "has_insight", "valence", "heavy", "decile_norm",
     "pg_log1p_wc", "pg_empathy", "pg_hedge", "guest_verified"]
    + [f"conf_{c}" for c in CONF_LEVELS]
    + [f"folded_{c}" for c in FOLDED] + [f"pol_{c}" for c in POL] + [f"pvt_{c}" for c in PVT]
    + [f"lex_{k}" for k in LEX] + [f"gda_{k}" for k in DA_CATS]
    + [f"pg_role_{i}" for i in range(5)] + [f"emo_{e}" for e in GOEMOTIONS_28])


# ── Deterministic X-field derivation, ported from the training pipeline -----

# From analysis/scripts/08_build_training_dataset.py - "only labels present in
# the model output are included" (its own comment; not every GoEmotions label
# is covered, that's intentional and matches training).
FOLD_MAP = {
    "engaged": ["approval", "admiration", "realization", "curiosity"],
    "warmth": ["gratitude", "love", "admiration", "caring"],
    "joy": ["joy", "excitement", "amusement", "pride", "relief"],
    "sadness": ["sadness", "grief", "disappointment", "remorse"],
    "anger": ["anger", "annoyance", "disgust", "disapproval"],
    "fear": ["fear", "nervousness", "surprise", "confusion"],
    "neutral": ["neutral"],
}


def fold_category(emotions_dict, threshold=0.3):
    """Ported verbatim from 08_build_training_dataset.py's fold_category()."""
    best_cat, best_score = "neutral", emotions_dict.get("neutral", 0.0)
    for cat, labels in FOLD_MAP.items():
        score = max(emotions_dict.get(l, 0.0) for l in labels)
        if score > best_score:
            best_score = score
            best_cat = cat
    if best_score < threshold:
        return "neutral"
    return best_cat


_POSITIVE_LABELS = {"gratitude", "joy", "amusement", "excitement", "optimism",
                     "approval", "admiration", "love", "relief", "pride", "desire"}
_NEGATIVE_LABELS = {"anger", "fear", "sadness", "disgust", "grief", "disappointment",
                     "remorse", "embarrassment", "annoyance", "nervousness"}


def compute_valence(emotions_dict):
    """Ported verbatim from 08_build_training_dataset.py's compute_valence()."""
    pos = sum(emotions_dict.get(l, 0.0) for l in _POSITIVE_LABELS)
    neg = sum(emotions_dict.get(l, 0.0) for l in _NEGATIVE_LABELS)
    return round(max(0.0, min(1.0, (pos - neg + 1.0) / 2.0)), 4)


HEAVY_STATES = {"grief_loss", "trauma_fear", "anger", "regret_shame"}

# From analysis/scripts/03_guest_mood.py's STATES - 9-state guest lexicon.
STATES = {
    "grief_loss": re.compile(
        r"\b(died|dies|death|dead|funeral|passed away|grief|grieving|mourn\w*|"
        r"loss of (my|her|his|their|a)|miss (my|him|her) (mother|father|mom|dad|"
        r"wife|husband|son|daughter|friend|terribly|so much))\b", re.I),
    "trauma_fear": re.compile(
        r"\b(trauma\w*|afraid|scared|terrif\w+|nightmare\w*|horrif\w+|abusive?|"
        r"abused|violence|violent|assault\w*|panic\w*|anxiety|dread\w*)\b", re.I),
    "anger": re.compile(
        r"\b(angry|anger|fury|furious|rage|outrag\w+|infuriat\w+|pissed off|"
        r"resent\w*|disgust\w*)\b", re.I),
    "defensiveness": re.compile(
        r"\b(i disagree|disagree with (that|you|this)|that'?s not (true|right|"
        r"correct|fair|accurate)|i never (said|did|claimed)|that'?s false|"
        r"let me finish|i didn'?t say that|with all due respect|i would dispute)\b", re.I),
    "triumph_pride": re.compile(
        r"\b(proud|pride|triumph\w*|dream come true|best (day|moment) of my life|"
        r"finally made it|achievement|achieved|huge (win|success) for)\b", re.I),
    "humor_domain": re.compile(
        r"\b(laugh\w*|joke\w*|funny|hilarious|kidding|comedy|comedian|humor|"
        r"comedic|punchline\w*)\b", re.I),
    "regret_shame": re.compile(
        r"\b(regret\w*|ashamed|shame|embarrass\w+|guilt\w*|guilty|"
        r"i wish i (had|hadn'?t)|my (mistake|failure)|i failed)\b", re.I),
    "affection_gratitude": re.compile(
        r"\b(grateful|gratitude|i love (you|him|her|them|this|being)|adore|"
        r"beloved|thank you for (that|being|having))\b", re.I),
    "guarded_evasive": re.compile(
        r"\b(i'?d rather not|don'?t want to (talk about|discuss|go into|get into)|"
        r"that'?s (private|personal|off the record|complicated)|no comment|"
        r"pass on that|not going to (talk about|discuss|go into)|"
        r"i won'?t (talk about|discuss|answer))\b", re.I),
}

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

# From analysis/scripts/04_model_emotions.py's TOPICAL/FIRSTPERSON.
TOPICAL = re.compile(
    r"\b(the|this|that|a|in the|your) (book|novel|film|movie|documentary|"
    r"chapter|story|scene|series|memoir|article|play)\b|"
    r"\byou (write|wrote|describe|recount|report)\b|"
    r"\bthe (main |title )?character\b|\bcharacter (dies|died|is|who|that)\b|"
    r"\bin the (book|novel|film|movie|documentary|memoir)\b", re.I)
FIRSTPERSON = re.compile(r"\b(i|i'?m|i'?ve|i'?d|i was|my|me|we|our|us)\b", re.I)


def lexicon_states(text):
    return {s for s, pat in STATES.items() if pat.search(text)}


def personal_vs_topical(text):
    """Single-turn port of 04_model_emotions.py's tag_personal()."""
    matched = lexicon_states(text)
    if not matched:
        return None
    labels = Counter()
    for sent in SENT_SPLIT.split(text):
        if not any(STATES[s].search(sent) for s in matched):
            continue
        if TOPICAL.search(sent):
            labels["topical"] += 1
        elif FIRSTPERSON.search(sent):
            labels["personal"] += 1
        else:
            labels["discussing"] += 1
    for lab in ("personal", "topical", "discussing"):
        if labels.get(lab):
            return lab
    return None


# From analysis/scripts/02_turn_roles.py - used for classifying Terry's own
# actual response text (prev_gross), after it's been drafted.
STATION_ID = re.compile(r"this is fresh air|i'?m terry gross", re.I)
BREAK_MARK = re.compile(
    r"\b(we'?ll be right back|take a short break|after (a|this|the) break|"
    r"more after a break|back after (a|this|our)|coming up\b)", re.I)
REINTRO = re.compile(
    r"\b(let'?s )?(get|getting|going|come) back to my interview|"
    r"let'?s reintroduce|resume my interview|continue my interview", re.I)
WELCOME = re.compile(r"welcome (back )?to fresh air", re.I)
CLIP_SETUP = re.compile(
    r"\blet'?s (hear|listen to|play)\b|\bwe'?ll hear\b|\bhere'?s\b.*\b(clip|excerpt|recording|tape)\b|"
    r"\b(clip|excerpt|recording|tape)\b.*\bfrom\b|\brecording of\b", re.I)
BACKCHANNEL = re.compile(
    r"^(yeah|yes|right|mm-hmm|mhm|ok|okay|oh|sure|huh|wow|uh-huh|no|nope|yep|"
    r"i know|exactly|absolutely|sure|good|great|wow|boy|god)\b", re.I)

EMPATHY_PATTERNS = [re.compile(p, re.I) for p in {
    "i'm so sorry / i'm sorry": r"\bi'?m so sorry\b|\bi'?m sorry\b",
    "that must have been / must be": r"\bthat must (have|be|feel)\b",
    "what was it like": r"\bwhat was it like\b",
    "how did/does that feel": r"\bhow (did|does|do) (that|it|this) feel\b",
    "did you feel / were you afraid": r"\bdid you feel\b|\bwere you (afraid|scared|worried|tempted)\b",
    "did you ever think / imagine": r"\bdid you ever (think|imagine|believe|wonder)\b",
    "what did you think/feel when": r"\bwhat (did|do) you (think|feel) (when|about)\b",
}.values()]
HEDGE_PATTERNS = [re.compile(p, re.I) for p in {
    "you know": r"\byou know\b",
    "kind of / sort of": r"\b(kind|sort) of\b",
    "i mean": r"\bi mean\b",
    "i don't know": r"\bi don'?t know\b",
    "i'm not sure / guessing / wondering": r"\bi'?m (not sure|guessing|wondering|curious)\b",
    "i guess / i gather": r"\bi (guess|gather)\b",
    "i wonder": r"\bi wonder(ed)?\b",
    "i can't imagine": r"\b(can|could)n'?t imagine\b",
    "as somebody who / as a ... who": r"\bas (a|an|somebody|someone|the daughter|the son|a person) (who|with|of)\b",
    "sounds like": r"\bsounds like\b",
    "i should mention / ask": r"\bi should (mention|ask|note|say)\b",
    "in other words": r"\bin other words\b",
}.values()]

ROLE_CATS_5 = ["backchannel", "question", "statement", "clip_setup", "reintro"]


def classify_role(text, wc_n, is_first):
    """Ported verbatim from 02_turn_roles.py's classify_role()."""
    if wc_n <= 6 and "?" not in text and BACKCHANNEL.match(text.strip()):
        return "backchannel"
    if wc_n <= 40 and STATION_ID.search(text):
        return "station_id"
    if wc_n <= 40 and BREAK_MARK.search(text):
        return "break_bookend"
    if wc_n <= 40 and REINTRO.search(text):
        return "reintro"
    if WELCOME.search(text):
        return "welcome"
    if is_first:
        return "intro"
    if CLIP_SETUP.search(text):
        return "clip_setup"
    if "?" in text:
        return "question"
    return "statement"


def one_hot_5(role):
    return [1.0 if r == role else 0.0 for r in ROLE_CATS_5]


def sentence_split(text):
    return [s for s in SENT_SPLIT.split(text.strip()) if s.strip()]


def aggregate_dialogue_acts(sentence_tags):
    """Same algorithm as analysis/scripts/10c_merge_dialogue_acts.py's aggregate()."""
    n = len(sentence_tags)
    if n == 0:
        return {c: 0.0 for c in DA_CATS}, False, 0.0, 0
    counts = Counter(t.get("dialogue_act", "statement") for t in sentence_tags)
    fractions = {c: round(counts.get(c, 0) / n, 4) for c in DA_CATS}
    has_insight = any(t.get("is_insight") for t in sentence_tags)
    insight_fraction = round(sum(1 for t in sentence_tags if t.get("is_insight")) / n, 4)
    return fractions, has_insight, insight_fraction, n


# ── State ---------------------------------------------------------------
def default_state():
    return {
        "run_index": 0,
        "trajectory": [],       # up to 10 most-recent 28-dim guest emotion vectors, oldest first
        "valence_history": [],  # up to 10 most-recent guest_valence values, for tempo.valence_slope
        "heavy_history": [],    # up to 10 most-recent guest_heavy_topic flags, for tempo.heavy_streak
        "prev_gross": None,     # Terry's last actual response, set by record_response()
        "est_total_runs": 35,   # for run_decile - corpus average guest runs/episode; adjust if
                                 # you know roughly how long this interview will run
    }


def tempo(state):
    """valence_slope/heavy_streak - computed from state history, not the model.
    Matches the coach-card contract's tempo fields (see SKILL.md)."""
    vhist = state.get("valence_history") or []
    window = vhist[-5:]
    if len(window) >= 2:
        slope = round((window[-1] - window[0]) / (len(window) - 1), 4)
    else:
        slope = 0.0
    hhist = state.get("heavy_history") or []
    streak = 0
    for flag in reversed(hhist):
        if not flag:
            break
        streak += 1
    return {"valence_slope": slope, "heavy_streak": streak}


def load_state(path):
    if not os.path.exists(path):
        return default_state()
    with open(path) as f:
        return json.load(f)


def save_state(path, state):
    # Write to a temp file then rename, so a mid-write interruption (e.g. the
    # user Ctrl-C'ing a `coach` call, which does model inference before this
    # runs) can never leave state.json truncated/corrupt for the next load.
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


# ── Per-turn feature building --------------------------------------------
def style_guidance(states, emotions, decile):
    """Corpus-measured wording guidance for this turn's situation, from
    wording_policy.py (vendored from policy_engine/). This is what
    makes a drafted response *sound* like Fresh Air, not just hit the right
    behavioral targets - word-count band, opener class, and phrase pools are
    all measured frequencies from the corpus, not invented style advice.

    Phrase pools (pivot_words/hedge_phrases/empathy_phrases) are situational,
    not universal - empathy_phrases in particular is corpus-rare (~3.3% of
    turns even under express_sadness) and only offered when the matched
    policy allows it; using it more than the model/flags suggest would sound
    less like Terry, not more.
    """
    pos = decile / 9.0 if decile is not None else None
    situation = classify_situation(states, emotions, pos)
    pol = POLICIES[situation]
    openers = [o for o, _weight in pol.openers] if pol.openers else None
    return {
        "situation": situation,
        "situation_source": pol.source,
        "word_count_range": list(pol.length),
        "openers": openers,
        "pivot_words": list(PIVOTS) if pol.pivot_allowed else [],
        "hedge_phrases": list(HEDGE_PHRASES_MEASURED),
        "empathy_phrases": list(EMPATHY_PHRASES_MEASURED) if pol.empathy_allowed else [],
        "empathy_corpus_rate": "~3.3% even when allowed - use sparingly, and only if it reads as sincere here",
        "avoid_signposts": list(BANNED_SIGNPOSTS),
        "quote_device": {
            "suggested": bool(pol.quote_device),
            "max_words": QUOTE_FRAGMENT_MAX_WORDS,
            "note": "a short verbatim fragment of the guest's own words, quoted back, then a question",
        },
        "backchannels": list(BACKCHANNELS),
    }


def apply_style(card, style):
    """Attach corpus-measured wording guidance to a coach card, gating phrase
    pools by whether the model's own flags actually fired this turn -
    offering an empathy phrase the model didn't predict (or a pivot word
    when it predicted pivot.fire=false) would fight the behavioral
    prediction, not complement it. Shared by predict.py (CLI) and
    mcp_server.py (MCP) so the two entry points can't drift."""
    flags = card.get("flags", {})
    pivot_fired = flags.get("pivot", {}).get("fire", False)
    hedge_fired = flags.get("hedge", {}).get("fire", False)
    empathy_fired = flags.get("empathy", {}).get("fire", False)

    gated = dict(style)
    gated["pivot_words"] = style["pivot_words"] if pivot_fired else []
    gated["hedge_phrases"] = style["hedge_phrases"] if hedge_fired else []
    gated["empathy_phrases"] = style["empathy_phrases"] if empathy_fired else []

    notes = []
    if empathy_fired and not style["empathy_phrases"]:
        notes.append(
            "the model predicts empathy here, but corpus wording policy for this situation "
            f"({style['situation']}) doesn't include condolence-style phrasing - if you lean "
            "empathetic, keep it understated (tone, not a canned phrase) rather than reaching "
            "for one of the measured empathy_phrases")
    if pivot_fired and not style["pivot_words"]:
        notes.append(
            f"the model predicts a pivot here, but this situation ({style['situation']}) is "
            "one where pivoting away reads as cutting the guest off (corpus pivot rate drops "
            "to ~4.3% here vs a ~20% baseline) - if a transition feels necessary, favor "
            "staying with the guest's own words over a 'so/well/now/but' opener")
    if notes:
        gated["notes"] = notes
    card["style"] = gated
    return card


def build_turn(guest_text, sentence_tags, state):
    """Build (tab, traj) for one guest turn and return the updated state.

    guest_text: the guest's latest turn, full text.
    sentence_tags: list of {"dialogue_act": str, "is_insight": bool}, one per
      sentence_split(guest_text) entry, in the same order.
    state: dict from load_state() - not mutated; caller must save_state() the
      returned new_state.
    """
    sentences = sentence_split(guest_text)
    if len(sentence_tags) != len(sentences):
        raise ValueError(
            f"expected {len(sentences)} sentence tags (run `predict.py split` to see them), "
            f"got {len(sentence_tags)}")

    emotions = run_goemotions(guest_text)
    emo_vec = [round(emotions.get(e, 0.0), 4) for e in GOEMOTIONS_28]
    folded = fold_category(emotions)
    valence = compute_valence(emotions)
    states = lexicon_states(guest_text)
    heavy = bool(states & HEAVY_STATES)
    pvt = personal_vs_topical(guest_text)
    daf, has_insight, insight_frac, n_sent = aggregate_dialogue_acts(sentence_tags)

    run_index = state.get("run_index", 0)
    est_total = max(state.get("est_total_runs", 35), 1)
    decile = min(9, int(run_index / est_total * 10))

    X = {
        "guest_word_count": len(guest_text.split()),
        "guest_emotion_vector": emo_vec,
        "guest_folded_category": folded,
        "guest_valence": valence,
        "guest_polarity": "neutral",  # see module docstring
        "guest_heavy_topic": heavy,
        "lexicon_states": {s: (1 if s in states else 0) for s in STATES},
        "personal_vs_topical": pvt,
        "run_decile": decile,
        "guest_n_sentences": n_sent,
        "guest_has_insight": has_insight,
        "guest_insight_fraction": insight_frac,
        "guest_dialogue_act_fractions": daf,
        "prev_gross": state.get("prev_gross"),
        "_verified": False,
        "_confidence": None,
    }
    tab = featurize_X(X)
    style = style_guidance(states, emotions, decile)

    traj_hist = (state.get("trajectory") or []) + [emo_vec]
    traj_hist = traj_hist[-10:]
    traj = np.zeros((10, 28), dtype=np.float32)
    traj[-len(traj_hist):] = np.asarray(traj_hist, dtype=np.float32)

    new_state = dict(state)
    new_state["trajectory"] = traj_hist
    new_state["valence_history"] = ((state.get("valence_history") or []) + [valence])[-10:]
    new_state["heavy_history"] = ((state.get("heavy_history") or []) + [heavy])[-10:]
    new_state["run_index"] = run_index + 1
    return tab, traj, new_state, X, style


def record_response(response_text, state):
    """Update state's prev_gross from Terry's actual (drafted) response text -
    ported from 08_build_training_dataset.py's prev_gross assembly."""
    wc_n = len(response_text.split())
    role = classify_role(response_text, wc_n, is_first=False)
    empathy = any(p.search(response_text) for p in EMPATHY_PATTERNS)
    hedge = any(p.search(response_text) for p in HEDGE_PATTERNS)
    new_state = dict(state)
    new_state["prev_gross"] = {
        "prev_gross_word_count": wc_n,
        "prev_gross_empathy": empathy,
        "prev_gross_hedge": hedge,
        "prev_gross_role_onehot": one_hot_5(role),
    }
    return new_state
