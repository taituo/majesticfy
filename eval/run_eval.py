#!/usr/bin/env python3
"""Held-out evaluation. Writes eval/RESULTS.md.

  python3 eval/run_eval.py [--encoder hash|e5-small|...] [--mined data/mined-*.jsonl]

The held-out file is never trained on and was not used to pick settings:
head settings come from 5-fold cross-validation on the seed file.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from majesticfy.classifier import Classifier  # noqa: E402
from majesticfy.encoder import cosine  # noqa: E402
from majesticfy.train import load_jsonl, metrics, train  # noqa: E402


def row(name, m):
    return f"| {name} | {m['n']} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['tp']}/{m['fp']}/{m['fn']}/{m['tn']} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="hash")
    ap.add_argument("--mined", nargs="*", default=[])
    a = ap.parse_args()

    rep = train(a.encoder, mined=[Path(m) for m in a.mined])
    clf = Classifier(a.encoder, Path(rep["model"]))
    ho = load_jsonl(ROOT / "data/heldout.jsonl")
    lines = [f"# Evaluation results ({date.today().isoformat()})", "",
             f"Encoder: `{a.encoder}`. Trained on {rep['trained_on']} sentences "
             f"(seed{' + ' + ', '.join(a.mined) if a.mined else ''}). Held-out: {len(ho)} sentences whose slop and art "
             "words are deliberately absent from the lexicon, so these numbers measure generalisation, not recall of the word list.",
             "", "## Slop detection on held-out sentences", "",
             "| Classifier | n | accuracy | precision | recall | tp/fp/fn/tn |", "| --- | --- | --- | --- | --- | --- |"]
    for lang in ("all", "en", "fi"):
        sub = [r for r in ho if lang == "all" or r["lang"] == lang]
        y = [1 if r["label"] == "slop" else 0 for r in sub]
        rules = [1 if clf.rules.classify(r["text"]).slop_hits else 0 for r in sub]
        head = (clf.head.proba(clf.features([r["text"] for r in sub])) >= 0.5).astype(int)
        lines.append(row(f"rules ({lang})", metrics(y, rules)))
        lines.append(row(f"rules + head ({lang})", metrics(y, head)))

    pairs = load_jsonl(ROOT / "data/pairs.jsonl")
    sims = [(p["label"], cosine(clf.encoder, p["original"], p["rewrite"])) for p in pairs]
    same = [s for lab, s in sims if lab == "same"]
    diff = [s for lab, s in sims if lab == "diff"]
    best_t, best_acc = 0.0, -1.0
    for t in np.arange(0.0, 1.0, 0.01):
        acc = (sum(s >= t for s in same) + sum(s < t for s in diff)) / len(sims)
        if acc > best_acc:
            best_t, best_acc = float(t), acc
    lines += ["", "## Meaning check (cosine between original and rewrite)", "",
              f"{len(pairs)} pairs: {len(same)} faithful rewrites, {len(diff)} unrelated texts.", "",
              f"- faithful rewrites: min {min(same):.3f}, mean {np.mean(same):.3f}",
              f"- unrelated texts: max {max(diff):.3f}, mean {np.mean(diff):.3f}",
              f"- best threshold on these pairs: {best_t:.2f} (accuracy {best_acc:.3f})",
              "", "Twelve pairs is far too few to trust a threshold; treat it as a smoke test.",
              "", "## How the settings were chosen", "",
              "- The first held-out run used the initial head settings (lr 0.5, 400 epochs, l2 1e-3): rules and head "
              "both reached recall 0.167 (3 of 18 slop sentences).",
              "- The settings were then changed to lr 2.0, 800 epochs, l2 1e-4, chosen by 5-fold cross-validation "
              "on the seed file only. The held-out file was not used for that choice.",
              "- Seed cross-validation scores 1.0 with rule features, because seed slop uses lexicon words. "
              "It cannot show the generalisation gap; only the held-out set can.",
              "", "## Reading the numbers", "",
              "The rules are precise but only know the words they list. The `hash` encoder sees character "
              "n-grams, not meaning, so it cannot tell that *stunning* or *henkeäsalpaava* is slop without "
              "having seen it. Closing this gap is the job of a multilingual transformer encoder "
              "(`--encoder e5-small`), which needs a model download this environment could not make. "
              "Run `python3 eval/run_eval.py --encoder e5-small` on your machine to get its numbers."]
    (ROOT / "eval/RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
