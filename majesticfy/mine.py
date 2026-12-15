"""Learn steering and vocabulary from a codebase.

Point it at a repo whose prompts and docs you trust (for example
taituo/rieseberg). It returns three things, and changes nothing by itself:

1. Steering: the written rules in AGENTS.md, CLAUDE.md and similar files,
   plus the repo's leading words (bold terms it repeats on purpose).
2. Weakly labelled sentences for training the head: a sentence is "art" when
   the rules find art signals and no slop, and "slop" the other way round.
3. Lexicon candidates: words that separate art sentences from slop sentences,
   ranked by the log-odds ratio with an informative Dirichlet prior
   (Monroe, Colaresi and Quinn 2008, "Fightin' Words").

Candidates go to learned.json under "candidates". A person moves the good ones
to "approved" (``majesticfy learn approve``); only approved patterns change
the classifier. This keeps a human between the miner and the lexicon.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from .rules import RuleClassifier, detect_lang, split_sentences

TEXT_SUFFIXES = {".md", ".txt", ".mdx", ".rst", ".prompt"}
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "dist", "build", "__pycache__", ".majesticfy"}
STEERING_FILES = {"agents.md", "claude.md", "contributing.md", "style.md", ".cursorrules", "gemini.md"}
STOP = set("""the a an and or of to in on for with is are be it this that as by at from your you we i not no but if then
than so do does done can will would should must into out up its their there here what when which who how all any each
ja on ei että se tämä kun jos mitä niin tai kuin myös sekä vain olla oli ovat siis jo""".split())


def iter_texts(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and (p.suffix.lower() in TEXT_SUFFIXES or p.name.lower() in STEERING_FILES):
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            try:
                yield p, p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue


def steering(root: Path) -> dict:
    rules, leading = [], Counter()
    for p, text in iter_texts(root):
        for w in re.findall(r"\*\*([^*\n]{2,40})\*\*", text):
            w = w.strip().strip(".:,;").lower()
            if w and not re.match(r"(the|a|an)\b", w) and not re.search(r"[#\d]", w):
                leading[w] += 1
        if p.name.lower() not in STEERING_FILES:
            continue
        for line in text.splitlines():
            s = line.strip().lstrip("-*0123456789. ").strip()
            if 12 < len(s) < 240 and re.match(r"(No|Never|Always|Use|Prompt|Every|Keep|Prefer|Avoid|Write|Name|State|Älä|Käytä|Kirjoita|Pidä|Nimeä)\b", s):
                rules.append({"source": str(p.relative_to(root)), "rule": s})
    checks = []
    for r in rules:
        if re.search(r"em[- ]dash", r["rule"], re.I):
            checks.append({"kind": "style", "pattern": "\\u2014", "why": r["rule"], "source": r["source"]})
    lead = [w for w, n in leading.most_common() if n >= 3 and len(w.split()) <= 4]
    return {"rules": rules, "checks": checks, "leading_words": lead}


def tokens(s: str) -> list[str]:
    return [w for w in re.findall(r"[^\W\d_][\w-]{2,}", s.lower()) if w not in STOP]


def log_odds(a: Counter, b: Counter, prior: Counter, alpha0: float = 50.0) -> dict:
    """z-scored log-odds of each word in corpus a against corpus b, with a Dirichlet prior."""
    na, nb, n0 = sum(a.values()), sum(b.values()), sum(prior.values()) or 1
    out = {}
    for w in set(a) | set(b):
        aw = alpha0 * (prior[w] + 1) / (n0 + len(prior))
        la = math.log((a[w] + aw) / (na + alpha0 - a[w] - aw))
        lb = math.log((b[w] + aw) / (nb + alpha0 - b[w] - aw))
        var = 1 / (a[w] + aw) + 1 / (b[w] + aw)
        out[w] = (la - lb) / math.sqrt(var)
    return out


def mine(root: Path, seed: list[dict] | None = None, z_min: float = 1.96) -> dict:
    rc = RuleClassifier()
    labelled, art_c, slop_c = [], Counter(), Counter()
    for p, text in iter_texts(root):
        for s in split_sentences(text):
            if len(s.split()) < 4:
                continue
            rep = rc.classify(s)
            label = None
            if rep.art and not rep.slop_hits:
                label = "art"
            elif rep.slop_hits and not rep.art:
                label = "slop"
            if label:
                labelled.append({"text": s, "label": label, "lang": detect_lang(s), "source": str(p.relative_to(root)), "weak": True})
                (art_c if label == "art" else slop_c).update(tokens(s))
    for row in seed or []:
        (art_c if row["label"] == "art" else slop_c).update(tokens(row["text"]))
    scores = log_odds(art_c, slop_c, art_c + slop_c)
    known = RuleClassifier()
    cands = []
    for w, z in sorted(scores.items(), key=lambda kv: -abs(kv[1])):
        if abs(z) < z_min or known.classify(w).hits:
            continue
        kind = "art" if z > 0 else "slop"
        count = art_c[w] if kind == "art" else slop_c[w]
        if count < 2:
            continue
        ex = [r["text"] for r in labelled if w in tokens(r["text"])][:2]
        cands.append({"id": f"{kind}:{w}", "lang": detect_lang(w + " " + " ".join(ex)), "kind": kind,
                      "pattern": rf"\b{re.escape(w)}\b", "evidence": {"z": round(z, 2), "count": count, "examples": ex}})
    st = steering(root)
    for w in st["leading_words"]:
        pat = rf"\b{re.escape(w)}\b"
        if not known.classify(w).hits and all(c["pattern"] != pat for c in cands):
            cands.append({"id": f"art:{w}", "lang": detect_lang(w), "kind": "art", "pattern": pat,
                          "evidence": {"leading_word": True}})
    return {"root": str(root), "steering": st, "candidates": cands, "labelled": labelled}


def write_learned(result: dict, path: Path) -> dict:
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    approved = old.get("approved", [])
    done = {a["id"] for a in approved}
    data = {"generated_from": result["root"], "steering": result["steering"],
            "candidates": [c for c in result["candidates"] if c["id"] not in done], "approved": approved}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def approve(path: Path, cand_id: str, as_kind: str | None = None) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    for c in data["candidates"]:
        if c["id"] == cand_id:
            item = dict(c)
            if item["kind"] == "slop":
                item["kind"] = as_kind or "ai_register"
            elif as_kind:
                item["kind"] = as_kind
            data["approved"].append(item)
            data["candidates"].remove(c)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return item
    raise SystemExit(f"no candidate {cand_id}")
