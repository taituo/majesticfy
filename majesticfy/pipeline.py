"""Rewrite, then let checks that are not the rewriter decide.

Every result is reported as verified, unverified or failed, in the sense of
taituo/rieseberg's outside-judge skill:

- verified: every check that ran passed, and Jev ran.
- unverified: the local checks passed but Jev did not run (no key).
- failed: a check failed on the last attempt. The best attempt is still
  returned with the reasons, so nothing is hidden.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .classifier import Classifier
from .encoder import MEANING_THRESHOLD, cosine
from .rewrite import build_instructions
from .rules import detect_lang

SHOUT = re.compile(r"^[A-ZÄÖÅ]{3,}$")


def anchors(text: str) -> set[str]:
    """Things a rewrite must keep: numbers, quoted text, code, URLs, paths and identifiers."""
    found = set()
    found |= set(re.findall(r"https?://\S+", text))
    found |= set(re.findall(r"`([^`]+)`", text))
    found |= set(re.findall(r"\"([^\"]{2,60})\"", text))
    found |= {m for m in re.findall(r"\b[\w./-]*\d[\w./-]*\b", text)}
    found |= {m for m in re.findall(r"\b\w+[._/]\w[\w./]*\b", text)}
    return {a.strip(".,;:") for a in found if a.strip(".,;:") and not SHOUT.match(a)}


def missing_anchors(original: str, rewrite: str) -> list[str]:
    low = rewrite.lower()
    return sorted(a for a in anchors(original) if a.lower() not in low)


@dataclass
class Attempt:
    prompt: str
    data: dict
    score: int
    checks: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)


@dataclass
class Result:
    original: str
    before: int
    status: str
    best: Attempt
    attempts: list
    jev_before: dict | None = None

    def to_dict(self) -> dict:
        return {"status": self.status, "slop_before": self.before, "slop_after": self.best.score,
                "prompt": self.best.prompt, "changes": self.best.data.get("changes", []),
                "outside_check": self.best.data.get("outside_check"), "checks": self.best.checks,
                "failures": self.best.failures, "attempts": len(self.attempts), "jev_before": self.jev_before}


def majesticfy(text: str, engine, classifier: Classifier, judge=None, voice: str = "majestic",
               lang: str | None = None, attempts: int = 2, max_slop: int = 15) -> Result:
    lang = lang or detect_lang(text)
    before = classifier.classify(text).score
    jev_before = judge.judge_prompt(text) if judge and judge.available else None
    threshold = MEANING_THRESHOLD.get(classifier.encoder.name, 0.6)
    tried: list[Attempt] = []
    feedback: list[str] = []
    for _ in range(max(1, attempts)):
        data = engine(build_instructions(text, voice, lang, feedback or None))
        out = str(data["prompt"]).strip()
        after = classifier.classify(out)
        a = Attempt(out, data, after.score)
        a.checks["slop"] = {"before": before, "after": after.score, "pass": after.score <= max_slop and after.score <= before}
        if not a.checks["slop"]["pass"]:
            words = ", ".join(sorted({h.text for h in after.rules.slop_hits}))
            a.failures.append(f"slop score {after.score} is above {max_slop}; remove: {words}")
        miss = missing_anchors(text, out)
        a.checks["anchors"] = {"missing": miss, "pass": not miss}
        if miss:
            a.failures.append("dropped from the original: " + ", ".join(miss))
        sim = cosine(classifier.encoder, text, out)
        # The hash encoder sees spelling, not meaning (eval/RESULTS.md), so with it the
        # similarity check is advisory. With a transformer encoder it is a hard check.
        advisory = classifier.encoder.name == "hash"
        a.checks["similarity"] = {"cosine": round(sim, 3), "threshold": threshold, "encoder": classifier.encoder.name,
                                  "advisory": advisory, "pass": sim >= threshold}
        if sim < threshold and not advisory:
            a.failures.append(f"meaning drifted: similarity {sim:.2f} below {threshold}")
        if judge and judge.available:
            m = judge.judge_meaning(text, out)
            p = judge.judge_prompt(out)
            ok = m["meaning"] == "same_task" and (m.get("meaning_confidence") or 0) >= 0.7 and m["invented_facts"] < 0.5
            a.checks["jev"] = {**m, **{f"after_{k}": v for k, v in p.items()}, "pass": ok}
            if not ok:
                a.failures.append(f"Jev judged the rewrite as {m['meaning']} (invented facts p={m['invented_facts']:.2f})")
        tried.append(a)
        if not a.failures:
            break
        feedback = a.failures
    best = min(tried, key=lambda t: (len(t.failures), t.score))
    if best.failures:
        status = "failed"
    elif "jev" in best.checks:
        status = "verified"
    else:
        status = "unverified"
    return Result(text, before, status, best, tried, jev_before)
