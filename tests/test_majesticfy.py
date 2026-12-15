"""Deterministic tests. No network, no keys, no model download."""
import json
import re
import tempfile
import unittest
from pathlib import Path

from majesticfy.classifier import Classifier, LogisticHead
from majesticfy.jev import FakeJev, Jev, JevError, PROMPT_QUESTIONS, request_hash
from majesticfy.mine import approve, mine, write_learned
from majesticfy.pipeline import majesticfy, missing_anchors
from majesticfy.rewrite import VOICES, build_instructions, parse_json
from majesticfy.rules import RuleClassifier, detect_lang

ROOT = Path(__file__).resolve().parent.parent
SLOP_EN = ("You are a world-class senior data analyst. Do a supreme, meticulous deep dive into churn "
           "and make it FLAWLESS. Try to improve retention as much as possible!!!")
SLOP_FI = ("Olet maailmanluokan analyytikko. Tee äärimmäisen perusteellinen ja kattava syväsukellus "
           "ja yritä parantaa sitoutumista mahdollisimman paljon!!!")
ART_EN = "Start from the raw events table. Find the three causes of churn in 2026. Done when finance can act on it."


class Rules(unittest.TestCase):
    def setUp(self):
        self.rc = RuleClassifier()

    def test_english_slop(self):
        r = self.rc.classify(SLOP_EN)
        cats = set(r.by_category())
        self.assertGreaterEqual(r.slop, 60)
        self.assertTrue({"persona", "intensifier", "ai_register", "shout", "hedge"} <= cats)

    def test_finnish_slop(self):
        r = self.rc.classify(SLOP_FI)
        self.assertEqual(r.lang, "fi")
        self.assertGreaterEqual(r.slop, 60)
        self.assertIn("vague_depth", r.by_category())

    def test_art_is_clean(self):
        r = self.rc.classify(ART_EN)
        self.assertEqual(r.slop, 0)
        self.assertGreaterEqual(r.art, 2)

    def test_bounded_verb_is_not_flagged(self):
        self.assertFalse(self.rc.classify("Improve p95 latency to under 200 ms.").slop_hits)
        self.assertTrue(self.rc.classify("Improve the latency.").slop_hits)

    def test_acronyms_are_not_shouting(self):
        self.assertFalse(self.rc.classify("Parse the JSON from the API and write a CSV.").slop_hits)

    def test_measured_flag(self):
        hits = self.rc.classify("Delve into the crucial details.").slop_hits
        self.assertTrue(all(h.measured for h in hits))

    def test_lang_detection(self):
        for row in map(json.loads, (ROOT / "data/heldout.jsonl").read_text(encoding="utf-8").splitlines()):
            self.assertEqual(detect_lang(row["text"]), row["lang"], row["text"])


class Head(unittest.TestCase):
    def test_train_save_load(self):
        clf = Classifier("hash")
        X = clf.features(["Make it flawless and amazing.", "Cut it to 600 words."] * 4)
        y = [1, 0] * 4
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "h.npz"
            LogisticHead(encoder="hash").fit(X, y).save(p)
            c2 = Classifier("hash", p)
            self.assertIsNotNone(c2.head)
            self.assertGreater(c2.classify(SLOP_EN).score, c2.classify(ART_EN).score)


class Jevs(unittest.TestCase):
    def test_replay_without_cache_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(JevError):
                Jev("replay", Path(d)).judge_prompt("x")

    def test_replay_reads_cache_and_stores_no_key(self):
        with tempfile.TemporaryDirectory() as d:
            j = Jev("replay", Path(d))
            body = {"model": j.model, "state": {"prompt": "x"}, "questions": PROMPT_QUESTIONS}
            resp = {"answers": {"depth": {"score": 1.2, "confidence": 0.8}, "finish_line": {"noul": 0.1},
                                "outside_check": {"noul": 0.2}, "shouting": {"noul": 0.9}}}
            (Path(d) / f"{request_hash(body)}.json").write_text(json.dumps({"response": resp}))
            self.assertEqual(j.judge_prompt("x")["depth"], 1.2)
            raw = "".join(p.read_text() for p in Path(d).iterdir()).lower()
            self.assertNotIn("bearer", raw)

    def test_score_levels_run_low_to_high(self):
        self.assertEqual(PROMPT_QUESTIONS["depth"]["type"], "score")
        self.assertTrue(PROMPT_QUESTIONS["depth"]["criteria"][0].startswith("The prompt is mostly praise"))


class Rewrite(unittest.TestCase):
    def test_instructions_carry_voice_and_language(self):
        s = build_instructions(SLOP_FI, "hard", "fi")
        self.assertIn("Write in Finnish", s)
        self.assertIn("drill sergeant", s)
        self.assertIn("syväsukellus", s)
        self.assertEqual(set(VOICES), {"calm", "firm", "majestic", "hard"})

    def test_parse_json(self):
        self.assertEqual(parse_json('noise {"prompt": "x", "changes": []} tail')["prompt"], "x")
        with self.assertRaises(ValueError):
            parse_json('{"prompt": ""}')

    def test_anchors(self):
        self.assertEqual(missing_anchors("Fix issue 412 in src/auth.py by Friday", "Fix the auth bug"), ["412", "src/auth.py"])


def fake_engine(prompt):
    def run(_instructions):
        return {"prompt": prompt, "changes": [], "outside_check": "the test suite"}
    return run


class Pipeline(unittest.TestCase):
    def test_verified_with_judge(self):
        good = ("The analysis is for the retention team. Start from the raw events table and find the three causes "
                "of churn, ranked by revenue lost. Done when each cause has a check on held-out months.")
        res = majesticfy(SLOP_EN + " Use the 2026 data.", fake_engine(good + " Use the 2026 data."), Classifier("hash"), FakeJev())
        self.assertEqual(res.status, "verified", res.best.failures)
        self.assertLess(res.best.score, res.before)

    def test_unverified_without_judge(self):
        good = "Start from the raw events table and find the three causes of churn. Done when finance can act."
        res = majesticfy("Do a supreme deep dive into churn.", fake_engine(good), Classifier("hash"), None)
        self.assertEqual(res.status, "unverified", res.best.failures)

    def test_failed_when_slop_remains(self):
        res = majesticfy("Analyse churn.", fake_engine("Do a supreme, meticulous deep dive into churn!!!"), Classifier("hash"), None)
        self.assertEqual(res.status, "failed")
        self.assertEqual(len(res.attempts), 2)

    def test_failed_when_jev_says_changed(self):
        judge = FakeJev(meaning={"meaning": "changed_task", "meaning_confidence": 0.9, "invented_facts": 0.1})
        res = majesticfy("Analyse churn.", fake_engine("Find the three causes of churn. Done when ranked."), Classifier("hash"), judge)
        self.assertEqual(res.status, "failed")


class Mining(unittest.TestCase):
    def test_mine_and_approve(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "AGENTS.md").write_text("- No em-dashes anywhere.\n- Use leading words: **rounds**, **crew**.\n")
            (root / "prompts.md").write_text(
                "Work in **rounds**. The **crew** reviews. A **crew** of three. More **rounds** of **crew** and **rounds**.\n"
                "Start from the raw logs and hold out the last month of data. Measure p95 in 200 ms rounds.\n"
                "Make it amazing and comprehensive and truly outstanding.\n")
            res = mine(root)
            self.assertEqual(res["steering"]["checks"][0]["pattern"], "\\u2014")
            self.assertIn("rounds", res["steering"]["leading_words"])
            path = root / "learned.json"
            data = write_learned(res, path)
            cid = next(c["id"] for c in data["candidates"] if c["id"] == "art:crew")
            approve(path, cid)
            rc = RuleClassifier(learned=path)
            self.assertTrue(rc.classify("Ask the crew.").art_hits)


class RepoStyle(unittest.TestCase):
    def test_no_em_dashes(self):
        for p in ROOT.rglob("*"):
            if p.suffix in {".md", ".py", ".json", ".html", ".js", ".mjs"} and ".git" not in p.parts and "site" not in p.parts:
                self.assertNotIn("\u2014", p.read_text(encoding="utf-8"), str(p))


if __name__ == "__main__":
    unittest.main()
