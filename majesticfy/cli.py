"""majesticfy: turn slop prompts into deep ones, in English and Finnish.

  majesticfy score prompt.txt          classify (rules + learned head)
  majesticfy rewrite prompt.txt        rewrite with Claude, judged by checks and Jev
  majesticfy learn mine ../rieseberg   learn steering and vocabulary from a codebase
  majesticfy learn list | approve ID   review what the miner proposed
  majesticfy train                     retrain the head on seed + mined data
  python3 eval/run_eval.py             held-out numbers, written to eval/RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import mine as M
from .classifier import Classifier
from .jev import FakeJev, Jev, JevError
from .train import ROOT, train

ORANGE, BLUE, DIM, RESET = "\033[38;5;208m", "\033[38;5;39m", "\033[2m", "\033[0m"


def read_input(path: str) -> str:
    return sys.stdin.read() if path in ("-", None) else Path(path).read_text(encoding="utf-8")


def colour(on: bool):
    return (lambda c, s: f"{c}{s}{RESET}") if on else (lambda c, s: s)


def make_classifier(a) -> Classifier:
    head = Path(a.head) if a.head else ROOT / f"models/head-{a.encoder}.npz"
    learned = Path(a.learned) if a.learned else None
    return Classifier(a.encoder, head, learned)


def make_judge(mode: str):
    if mode == "off":
        return None
    if mode == "fake":
        return FakeJev()
    return Jev(mode)


def cmd_score(a):
    text = read_input(a.file)
    clf = make_classifier(a)
    c = clf.classify(text)
    judge = make_judge(a.jev)
    jev = None
    if judge and judge.available:
        try:
            jev = judge.judge_prompt(text)
        except JevError as e:
            jev = {"error": str(e)}
    if a.json:
        d = c.to_dict()
        d["jev"] = jev
        print(json.dumps(d, ensure_ascii=False, indent=2))
        return
    col = colour(sys.stdout.isatty())
    marked, p = "", 0
    for h in c.rules.hits:
        marked += text[p:h.start] + col(BLUE if h.category == "art" else ORANGE, text[h.start:h.end])
        p = h.end
    print(marked + text[p:])
    print(f"\nslop {c.score}/100 ({c.rules.verdict()}) · rules {c.rules.slop} · art signals {c.rules.art} · lang {c.rules.lang}"
          + ("" if clf.head is None else " · learned head on"))
    for cat, hits in c.rules.by_category().items():
        print(f"  {col(ORANGE, hits[0].name)}: {', '.join(h.text for h in hits)}\n    {col(DIM, hits[0].why)}")
    if jev:
        print(f"\nJev: {jev}")
    elif a.jev != "off":
        print(col(DIM, "\nJev did not run: set TYPESAFE_API_KEY for an outside judgment."))


def cmd_rewrite(a):
    from .pipeline import majesticfy
    from .rewrite import get_engine
    text = read_input(a.file)
    try:
        res = majesticfy(text, get_engine(a.engine, a.model), make_classifier(a), make_judge(a.jev),
                         voice=a.voice, lang=a.lang, attempts=a.attempts)
    except (RuntimeError, ValueError, JevError) as e:
        raise SystemExit(f"majesticfy: {e}")
    if a.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
        return
    col = colour(sys.stdout.isatty())
    print(res.best.prompt)
    print(f"\n{res.status.upper()} · slop {res.before} → {res.best.score} · attempts {len(res.attempts)}")
    for name, chk in res.best.checks.items():
        print(f"  {'ok ' if chk.get('pass') else 'NO '} {name}: " + ", ".join(f"{k}={v}" for k, v in chk.items() if k != "pass"))
    for f in res.best.failures:
        print(col(ORANGE, f"  failed: {f}"))
    if res.best.data.get("outside_check"):
        print(col(DIM, f"\nOutside check: {res.best.data['outside_check']}"))


def cmd_learn(a):
    path = Path(a.learned or "learned.json")
    if a.action == "mine":
        from .train import load_jsonl
        res = M.mine(Path(a.target).resolve(), load_jsonl(ROOT / "data/seed.jsonl"))
        data = M.write_learned(res, path)
        out = Path(a.data or f"data/mined-{Path(a.target).resolve().name}.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res["labelled"]), encoding="utf-8")
        st = res["steering"]
        print(f"steering rules: {len(st['rules'])} · style checks: {len(st['checks'])} · leading words: {len(st['leading_words'])}")
        print(f"labelled sentences: {len(res['labelled'])} → {out}")
        print(f"lexicon candidates: {len(data['candidates'])} → {path} (review with: majesticfy learn list)")
    elif a.action == "list":
        data = json.loads(path.read_text(encoding="utf-8"))
        for c in data["candidates"]:
            ev = c["evidence"]
            print(f"{c['id']:<32} {c['lang']}  " + (f"z={ev['z']} n={ev['count']}" if "z" in ev else "leading word"))
        print(f"\n{len(data['approved'])} approved. Approve with: majesticfy learn approve ID [--as CATEGORY]")
    elif a.action == "approve":
        item = M.approve(path, a.target, a.as_kind)
        print(f"approved {item['id']} as {item['kind']}")


def cmd_train(a):
    print(json.dumps(train(a.encoder, mined=[Path(m) for m in a.mined]), indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="majesticfy", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--encoder", default="hash", help="hash (offline), e5-small, e5-base, labse, minilm or a HF id")
        sp.add_argument("--head", help="path to a trained head (.npz)")
        sp.add_argument("--learned", help="learned.json with approved patterns")
        sp.add_argument("--jev", default="auto", choices=["auto", "live", "replay", "off", "fake"])
        sp.add_argument("--json", action="store_true")

    s = sub.add_parser("score", help="classify a prompt")
    s.add_argument("file", nargs="?", default="-")
    common(s)
    s.set_defaults(fn=cmd_score)

    r = sub.add_parser("rewrite", help="rewrite a prompt and verify it")
    r.add_argument("file", nargs="?", default="-")
    r.add_argument("--voice", default="majestic", choices=["calm", "firm", "majestic", "hard"])
    r.add_argument("--engine", default="claude-cli", choices=["claude-cli", "api"])
    r.add_argument("--model")
    r.add_argument("--lang", choices=["en", "fi"])
    r.add_argument("--attempts", type=int, default=2)
    common(r)
    r.set_defaults(fn=cmd_rewrite)

    lr = sub.add_parser("learn", help="learn from a codebase and review candidates")
    lr.add_argument("action", choices=["mine", "list", "approve"])
    lr.add_argument("target", nargs="?", help="repo path for mine, candidate id for approve")
    lr.add_argument("--learned")
    lr.add_argument("--data", help="where to write mined sentences")
    lr.add_argument("--as", dest="as_kind", help="category for an approved candidate")
    lr.set_defaults(fn=cmd_learn)

    t = sub.add_parser("train", help="retrain the learned head")
    t.add_argument("--encoder", default="hash")
    t.add_argument("--mined", nargs="*", default=[])
    t.set_defaults(fn=cmd_train)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
