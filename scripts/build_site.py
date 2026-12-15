#!/usr/bin/env python3
"""Build the GitHub Pages site into site/.

The page reads the same lexicons, seed data, rewrite instructions and Jev
questions as the Python package, so there is one source for each.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from majesticfy.jev import MEANING_QUESTIONS, MODEL, PROMPT_QUESTIONS  # noqa: E402
from majesticfy.rewrite import VOICES, build_instructions  # noqa: E402

SITE = ROOT / "site"


def main():
    if SITE.exists():
        shutil.rmtree(SITE)
    shutil.copytree(ROOT / "web", SITE)
    (SITE / "lexicon").mkdir()
    for lang in ("en", "fi"):
        shutil.copy(ROOT / f"majesticfy/lexicon/{lang}.json", SITE / f"lexicon/{lang}.json")
    (SITE / "data").mkdir()
    shutil.copy(ROOT / "data/seed.jsonl", SITE / "data/seed.jsonl")
    templates = {f"{v}:{lang}": build_instructions("@@TEXT@@", v, lang) for v in VOICES for lang in ("en", "fi")}
    (SITE / "instructions.json").write_text(json.dumps({"voices": VOICES, "templates": templates}, ensure_ascii=False, indent=1), encoding="utf-8")
    (SITE / "jev.json").write_text(json.dumps({"model": MODEL, "prompt": PROMPT_QUESTIONS, "meaning": MEANING_QUESTIONS},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    (SITE / ".nojekyll").write_text("")
    print(f"built {SITE} ({sum(1 for _ in SITE.rglob('*'))} files)")


if __name__ == "__main__":
    main()
