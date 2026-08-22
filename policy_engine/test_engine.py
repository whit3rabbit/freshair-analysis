"""Engine eval suite: the fine-tuning loop for the interview skill.

Run from repo root:  python3 policy_engine/test_engine.py

Four layers, all against corpus-measured criteria:
1. classification ground truth (synthetic precedence + corpus fixtures)
2. per-output constraints (length band, form, wording bans, quote cap)
3. closed-loop behavior: a violating output must change the next output
4. aggregate distribution: output mix stays inside corpus bands

If a test fails, fix the policy or renderer until it passes; that iteration
is the tuning. Criteria come from analysis/00_SUMMARY.md.
"""

import json
import random
import statistics
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import engine
from policy import POLICIES, EMPATHY_PHRASES, PIVOTS

FIXTURES = json.loads((HERE / "fixtures_corpus.json").read_text())["cases"]


def gen(case, seed):
    return engine.generate(case["text"], case["emotions"], case["pos"], seed=seed)


class Classification(unittest.TestCase):
    def test_synthetic_precedence(self):
        for case in FIXTURES:
            if not case["key"].startswith("synthetic"):
                continue
            got = engine.classify_answer(case["text"], case["emotions"], case["pos"])
            self.assertEqual(got, case["expected_situation"], case["key"])

    def test_corpus_fixtures_reproduce(self):
        for case in FIXTURES:
            if case["key"].startswith("synthetic"):
                continue
            got = engine.classify_answer(case["text"], case["emotions"], case["pos"])
            self.assertEqual(got, case["expected_situation"], case["key"])

    def test_precedence_order(self):
        # guarded lexicon outranks any register
        self.assertEqual(engine.classify(["guarded_evasive"], {"fear": 0.9}), "guarded")
        # embarrassment before fear before sadness
        self.assertEqual(engine.classify([], {"embarrassment": 0.6, "fear": 0.9}), "express_embarrassment")
        self.assertEqual(engine.classify([], {"fear": 0.6, "sadness": 0.9}), "express_fear")
        # register outranks heavy topic (compression beats expansion)
        self.assertEqual(engine.classify(["trauma_fear"], {"fear": 0.8}), "express_fear")
        self.assertEqual(engine.classify(["trauma_fear"], {}), "heavy_topic")
        # late position triggers the close-out register
        self.assertEqual(engine.classify([], {}, 0.9), "gratitude_or_close")
        # sub-threshold register is no register
        self.assertEqual(engine.classify([], {"sadness": 0.49}), "default")


class PerOutputConstraints(unittest.TestCase):
    def test_every_fixture_generates_clean(self):
        for i, case in enumerate(FIXTURES):
            out = gen(case, seed=i)
            self.assertEqual(out["situation"], case["expected_situation"], case["key"])
            self.assertNotIn("unresolved", out,
                             f"{case['key']}: {out['violations_history']}")

    def test_policy_shape_holds(self):
        for i, case in enumerate(FIXTURES):
            out = gen(case, seed=i)
            pol = POLICIES[case["expected_situation"]]
            n = len(out["text"].split())
            self.assertTrue(pol.length[0] <= n <= pol.length[1],
                            f"{case['key']}: {n} outside {pol.length}")
            if not pol.pivot_allowed:
                self.assertNotIn(out["text"].split()[0].lower(), PIVOTS, case["key"])
            if not pol.empathy_allowed:
                low = out["text"].lower()
                for p in EMPATHY_PHRASES:
                    self.assertNotIn(p, low, f"{case['key']}: {p}")

    def test_quote_cap_enforced(self):
        long_frag = " ".join(f"word{i}" for i in range(15))
        spec = engine.make_spec("heavy_topic", "short answer", seed=0)
        spec["fragment"] = long_frag
        v = engine.validate("What was that like for you?", spec)
        self.assertTrue(any("quoted guest fragment" in x for x in v))


class ClosedLoop(unittest.TestCase):
    ANSWER = "We rebuilt the whole engine in a weekend and shipped it Monday morning."

    def test_validator_catches_and_repair_changes_behavior(self):
        spec = engine.make_spec("default", self.ANSWER, seed=3)
        bad = ("Let me ask you about that. I'm so sorry, that must have been "
               "devastating. " + "word " * 30)
        violations = engine.validate(bad, spec)
        self.assertTrue(any(v.startswith("length") for v in violations))
        self.assertTrue(any("condolence" in v for v in violations))
        self.assertTrue(any("signpost" in v for v in violations))
        repaired, changed = engine._repair(spec, violations)
        self.assertTrue(changed)
        text = engine._render(repaired, self.ANSWER, random.Random(1))
        self.assertEqual(engine.validate(text, repaired), [])

    def test_repair_loop_engages_on_real_fixtures(self):
        multi_attempt = 0
        for i, case in enumerate(FIXTURES):
            out = gen(case, seed=i)
            if out["attempts"] > 1:
                self.assertTrue(any(out["violations_history"]), case["key"])
                self.assertNotIn("unresolved", out, case["key"])
                multi_attempt += 1
        self.assertGreater(multi_attempt, 0,
                           "repair loop never engaged; the test is vacuous")

    def test_sabotage_strategy_recovered_by_fallback(self):
        # a renderer that ignores policy: every repair attempt fails, the
        # engine must fall back to the shortest legal form and still flag it
        def sabotage(spec, answer, rng):
            return "Let me ask you about your childhood. " + "filler " * 20

        out = engine.generate(self.ANSWER, None, None, seed=0, strategy=sabotage)
        self.assertEqual(out["attempts"], 6)
        self.assertIn("unresolved", out)  # honest failure, not a silent pass


class AggregateDistribution(unittest.TestCase):
    def test_default_mix_inside_corpus_bands(self):
        cases = [c for c in FIXTURES if c["expected_situation"] == "default"]
        texts, specs = [], []
        for i, case in enumerate(cases):
            for s in range(5):
                out = gen(case, seed=1000 + 10 * i + s)
                texts.append(out["text"])
                specs.append(out["spec"])
        n = len(texts)
        self.assertGreaterEqual(n, 40)

        med = statistics.median(len(t.split()) for t in texts)
        self.assertTrue(8 <= med <= 30, f"median length {med}")

        q = sum(1 for s in specs if s["form"] == "question") / n
        self.assertTrue(0.30 <= q <= 0.60, f"question rate {q:.2f}")

        piv = sum(1 for s in specs if s["pivot"]) / n
        self.assertTrue(0.08 <= piv <= 0.35, f"pivot rate {piv:.2f}")

        hed = sum(1 for s in specs if s["hedge"]) / n
        self.assertTrue(0.12 <= hed <= 0.50, f"hedge rate {hed:.2f}")

        empathy = sum(1 for t in texts for p in EMPATHY_PHRASES if p in t.lower())
        self.assertEqual(empathy, 0, "condolence wording outside sadness policy")

        signposts = sum(1 for t in texts for s in engine.BANNED_SIGNPOSTS if s in t.lower())
        self.assertEqual(signposts, 0)

    def test_fear_compresses_vs_heavy_expands(self):
        fear = [c for c in FIXTURES if c["expected_situation"] == "express_fear"]
        heavy = [c for c in FIXTURES if c["expected_situation"] == "heavy_topic"]
        fear_lens = [len(gen(c, seed=i)["text"].split()) for i, c in enumerate(fear)]
        heavy_lens = [len(gen(c, seed=i)["text"].split()) for i, c in enumerate(heavy)]
        self.assertLess(statistics.median(fear_lens),
                        statistics.median(heavy_lens),
                        "fear must compress, heavy topic must expand")


if __name__ == "__main__":
    unittest.main(verbosity=2)
