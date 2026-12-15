"""Train and evaluate the learned head.

Seed data is hand-labelled; mined data is weakly labelled by the rules and
counts half. The held-out file is never trained on, so its numbers are the
honest ones.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .classifier import Classifier, LogisticHead

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"n": len(y_true), "accuracy": round((tp + tn) / len(y_true), 3) if len(y_true) else 0.0,
            "precision": round(prec, 3), "recall": round(rec, 3), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def train(encoder: str = "hash", seed: Path = ROOT / "data/seed.jsonl", mined: list[Path] = (),
          heldout: Path = ROOT / "data/heldout.jsonl", out: Path | None = None) -> dict:
    clf = Classifier(encoder)
    rows = load_jsonl(seed)
    weights = [1.0] * len(rows)
    for m in mined:
        extra = load_jsonl(Path(m))
        rows += extra
        weights += [0.5] * len(extra)
    X = clf.features([r["text"] for r in rows])
    y = np.array([1 if r["label"] == "slop" else 0 for r in rows])
    head = LogisticHead(encoder=encoder).fit(X, y, weights)
    out = out or ROOT / f"models/head-{encoder}.npz"
    head.save(out)
    report = {"encoder": encoder, "trained_on": len(rows), "model": str(out)}
    ho = load_jsonl(heldout)
    if ho:
        Xh = clf.features([r["text"] for r in ho])
        yh = [1 if r["label"] == "slop" else 0 for r in ho]
        report["heldout_head"] = metrics(yh, (head.proba(Xh) >= 0.5).astype(int))
        report["heldout_rules"] = metrics(yh, [1 if clf.rules.classify(r["text"]).slop_hits else 0 for r in ho])
    return report
