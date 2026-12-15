"""The browser classifier (web/classifier.js) must agree with the Python one.

Runs only where `node` is on PATH; CI has it. Every case in the seed and
held-out files plus edge cases must give the same hits, scores and language.
"""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from majesticfy.pipeline import missing_anchors
from majesticfy.rules import RuleClassifier

ROOT = Path(__file__).resolve().parent.parent

EDGE = [
    ".Delve first.",
    "Improve p95 latency to under 200 ms. Improve the docs.",
    "Älä KOSKAAN tee virheitä!!! Tämä on EHDOTTOMASTI tärkeää.",
    "Parse the JSON from the API and write a CSV.",
    "Kattavasti ja perusteellisesti, äärimmäisen huolellisesti.",
    "You are the senior Go engineer. Fix issue 412 in src/auth.py and see https://example.com/a?b=1.",
    "Tee syväsukellus ⟨kolmeen⟩ syyhyn.",
    "",
]
PAIRS = [
    ("Fix issue 412 in src/auth.py by Friday", "Fix the auth bug"),
    ('Use the "blue-green" deploy from `deploy.sh` at https://x.io/d for v2.3.1', "Deploy v2.3.1 with deploy.sh"),
]


@unittest.skipUnless(shutil.which("node"), "node not installed")
class Parity(unittest.TestCase):
    def test_js_matches_python(self):
        texts = [json.loads(l)["text"] for f in ("seed", "heldout") for l in (ROOT / f"data/{f}.jsonl").read_text(encoding="utf-8").splitlines()]
        cases = [{"text": t} for t in texts + EDGE] + [{"text": a, "rewrite": b} for a, b in PAIRS]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(cases, f, ensure_ascii=False)
        out = subprocess.run(["node", str(ROOT / "tests/js/parity.mjs"), str(ROOT), f.name], capture_output=True, text=True, check=True)
        js = json.loads(out.stdout)
        rc = RuleClassifier()
        for case, j in zip(cases, js):
            r = rc.classify(case["text"])
            py = {"lang": r.lang, "slop": r.slop, "art": r.art, "words": r.words,
                  "hits": [[h.start, h.end, h.category, h.lang] for h in r.hits],
                  "anchors": None if "rewrite" not in case else missing_anchors(case["text"], case["rewrite"])}
            self.assertEqual(j, py, case["text"])


if __name__ == "__main__":
    unittest.main()
