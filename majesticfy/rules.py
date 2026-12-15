"""Rule classifier: lexicon patterns for English and Finnish.

Fast, offline and explainable. Every hit names its category and the reason,
so a person can see why a prompt scored the way it did.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

LEXICON_DIR = Path(__file__).parent / "lexicon"
LANGS = ("en", "fi")

FI_WORDS = {"ja", "on", "ei", "että", "se", "tämä", "kun", "jos", "mitä", "olet", "tee", "ole", "kaikki", "myös", "vain", "sekä"}
FI_ENDING = re.compile(r"\w{2,}(ssa|ssä|sta|stä|lla|llä|lta|ltä|lle|ksi|nen|isen|uksen|ineen|ta|tä)$")
EN_ENDING = re.compile(r"\w{2,}(ing|tion|ed|ly|ness|ment)$")
EN_WORDS = {"the", "and", "is", "to", "of", "a", "you", "this", "that", "for", "with", "make", "be", "it", "are"}


def detect_lang(text: str) -> str:
    """Return 'fi' or 'en' from function words and Finnish letters."""
    words = re.findall(r"\w+", text.lower())
    fi = (sum(w in FI_WORDS for w in words) + 2 * len(re.findall(r"[äöå]", text.lower()))
          + sum(bool(FI_ENDING.search(w)) for w in words) + len(re.findall(r"(aa|ii|uu|yy)", text.lower())))
    en = sum(w in EN_WORDS for w in words) + sum(bool(EN_ENDING.search(w)) for w in words)
    return "fi" if fi > en else "en"


@dataclass
class Category:
    id: str
    weight: int
    name: str
    why: str
    regexes: list
    bounded_ok: bool = False
    lang: str = "en"


@dataclass
class Lexicon:
    lang: str
    categories: list
    bound: list
    art: list
    measured: set

    @classmethod
    def load(cls, lang: str, extra: Path | None = None) -> "Lexicon":
        data = json.loads((LEXICON_DIR / f"{lang}.json").read_text(encoding="utf-8"))
        if extra and extra.exists():
            data = merge_learned(data, json.loads(extra.read_text(encoding="utf-8")))
        cats = []
        for c in data["categories"]:
            flags = 0 if c.get("case_sensitive") else re.IGNORECASE
            cats.append(Category(c["id"], c["weight"], c["name"], c["why"],
                                 [re.compile(p, flags) for p in c["patterns"]],
                                 c.get("bounded_ok", False), lang))
        return cls(lang, cats,
                   [re.compile(p, re.IGNORECASE) for p in data["bound"]],
                   [re.compile(p, re.IGNORECASE) for p in data["art"]],
                   set(data.get("measured", [])))


def merge_learned(base: dict, learned: dict) -> dict:
    """Add approved learned patterns (see majesticfy.mine) to a lexicon dict."""
    out = json.loads(json.dumps(base))
    by_id = {c["id"]: c for c in out["categories"]}
    for item in learned.get("approved", []):
        if item.get("lang") != base["lang"]:
            continue
        pat = item["pattern"]
        if item["kind"] == "art":
            out["art"].append(pat)
        elif item["kind"] in by_id:
            by_id[item["kind"]]["patterns"].append(pat)
    checks = learned.get("steering", {}).get("checks", [])
    if checks and base["lang"] == "en":
        out["categories"].append({"id": "style", "weight": 2, "name": "Repo style rule",
                                  "why": " ".join(sorted({c["why"] for c in checks})),
                                  "case_sensitive": True, "patterns": [c["pattern"] for c in checks]})
    return out


@dataclass
class Hit:
    start: int
    end: int
    text: str
    category: str  # category id, or "art"
    name: str
    why: str
    weight: int
    lang: str
    measured: bool = False


@dataclass
class Report:
    text: str
    lang: str
    words: int
    slop: int
    art: int
    hits: list = field(default_factory=list)

    @property
    def slop_hits(self):
        return [h for h in self.hits if h.category != "art"]

    @property
    def art_hits(self):
        return [h for h in self.hits if h.category == "art"]

    def by_category(self) -> dict:
        out: dict = {}
        for h in self.slop_hits:
            out.setdefault(h.category, []).append(h)
        return out

    def verdict(self) -> str:
        if self.slop >= 60:
            return "slop"
        if self.slop >= 30:
            return "mixed"
        return "clean" if self.slop == 0 else "nearly clean"

    def to_dict(self) -> dict:
        return {
            "lang": self.lang, "words": self.words, "slop": self.slop, "art": self.art,
            "verdict": self.verdict(),
            "hits": [{"text": h.text, "category": h.category, "lang": h.lang,
                      "start": h.start, "measured": h.measured} for h in self.hits],
        }


def _sentence_at(text: str, i: int) -> str:
    a = max(text.rfind(".", 0, i), text.rfind("\n", 0, i)) + 1
    m = re.search(r"[.\n]", text[i:])
    b = len(text) if not m else i + m.start()
    return text[a:b]


class RuleClassifier:
    """Runs both lexicons, so mixed Finnish and English text is covered."""

    def __init__(self, langs=LANGS, learned: Path | None = None):
        self.lexicons = [Lexicon.load(lg, learned) for lg in langs]

    def classify(self, text: str) -> Report:
        found: list[Hit] = []
        for lex in self.lexicons:
            for cat in lex.categories:
                for rx in cat.regexes:
                    for m in rx.finditer(text):
                        if cat.bounded_ok:
                            sent = _sentence_at(text, m.start())
                            if any(b.search(sent) for b in lex.bound):
                                continue
                        found.append(Hit(m.start(), m.end(), m.group(0), cat.id, cat.name, cat.why,
                                         cat.weight, lex.lang, m.group(0).lower() in lex.measured))
            for rx in lex.art:
                for m in rx.finditer(text):
                    found.append(Hit(m.start(), m.end(), m.group(0), "art", "Art signal",
                                     "Names a source, a method, a number or a finish line.", 0, lex.lang))
        found.sort(key=lambda h: (h.start, -(h.end - h.start)))
        kept, end = [], -1
        for h in found:
            if h.start >= end:
                kept.append(h)
                end = h.end
        words = len(text.split())
        pts = sum(h.weight for h in kept if h.category != "art")
        slop = min(100, round(pts / max(words, 12) * 260)) if words else 0
        art = sum(1 for h in kept if h.category == "art")
        return Report(text, detect_lang(text), words, slop, art, kept)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 2]
