"""The combined classifier: rules plus a learned head on sentence embeddings.

The rules explain; the head generalises to slop the lexicon has not listed.
The prompt-level score is the mean of the two when a trained head exists,
and the rule score alone when it does not.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .encoder import get_encoder
from .rules import RuleClassifier, Report, split_sentences

CATS = ["intensifier", "ai_register", "shout", "absence", "atelic", "hedge", "persona", "vague_depth"]


def rule_features(rep: Report) -> np.ndarray:
    counts = rep.by_category()
    f = [len(counts.get(c, [])) for c in CATS] + [rep.art]
    return np.log1p(np.asarray(f, dtype=np.float32))


class LogisticHead:
    """Plain logistic regression, numpy only, so training runs anywhere."""

    def __init__(self, w=None, b=0.0, encoder="hash"):
        self.w, self.b, self.encoder = w, b, encoder

    def fit(self, X, y, weights=None, l2=1e-4, lr=2.0, epochs=800):
        n, d = X.shape
        sw = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
        self.w, self.b = np.zeros(d), 0.0
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-(X @ self.w + self.b)))
            g = (p - y) * sw
            self.w -= lr * (X.T @ g / sw.sum() + l2 * self.w)
            self.b -= lr * g.sum() / sw.sum()
        return self

    def proba(self, X) -> np.ndarray:
        return 1 / (1 + np.exp(-(X @ self.w + self.b)))

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, w=self.w, b=np.array([self.b]))
        path.with_suffix(".json").write_text(json.dumps({"encoder": self.encoder, "features": "embedding + rule counts"}) + "\n")

    @classmethod
    def load(cls, path: Path) -> "LogisticHead":
        z = np.load(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        return cls(z["w"], float(z["b"][0]), meta["encoder"])


@dataclass
class Classification:
    rules: Report
    sentences: list
    sentence_slop: list
    score: int

    def to_dict(self):
        d = self.rules.to_dict()
        d.update({"score": self.score,
                  "sentences": [{"text": s, "p_slop": round(float(p), 3)} for s, p in zip(self.sentences, self.sentence_slop)]})
        return d


class Classifier:
    def __init__(self, encoder: str = "hash", head_path: Path | None = None, learned: Path | None = None):
        self.rules = RuleClassifier(learned=learned)
        self.encoder = get_encoder(encoder)
        self.head = LogisticHead.load(head_path) if head_path and Path(head_path).exists() else None

    def features(self, sentences: list[str]) -> np.ndarray:
        emb = self.encoder.encode(sentences)
        rf = np.stack([rule_features(self.rules.classify(s)) for s in sentences])
        return np.hstack([emb, rf])

    def classify(self, text: str) -> Classification:
        rep = self.rules.classify(text)
        sents = split_sentences(text)
        if self.head is None or not sents:
            return Classification(rep, sents, [], rep.slop)
        p = self.head.proba(self.features(sents))
        score = round(0.5 * rep.slop + 50 * float(np.mean(p)))
        return Classification(rep, sents, list(p), score)
