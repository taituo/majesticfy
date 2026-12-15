"""Sentence encoders for Finnish and English.

- ``hash``: character n-gram hashing. Offline, deterministic, no download.
  Character n-grams suit Finnish, where one stem appears in many inflected
  forms. Weak on meaning: use it for tests and as a fallback.
- ``e5-small`` / ``e5-base`` / ``labse`` / any Hugging Face id: a multilingual
  transformer through sentence-transformers (``pip install majesticfy[embed]``).
  These place a Finnish sentence and its English translation close together,
  so slop exemplars learned in one language transfer to the other.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

ALIASES = {
    "e5-small": ("intfloat/multilingual-e5-small", "query: "),
    "e5-base": ("intfloat/multilingual-e5-base", "query: "),
    "labse": ("sentence-transformers/LaBSE", ""),
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ""),
}

# Cosine similarity at or above which a rewrite counts as keeping the
# original's meaning. Calibrated per encoder by eval/run_eval.py; the hash
# value is measured on data/pairs.jsonl, the transformer values are starting
# points to re-check on your machine.
MEANING_THRESHOLD = {"hash": 0.14, "e5-small": 0.82, "e5-base": 0.82, "labse": 0.60, "minilm": 0.60}


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


class HashEncoder:
    name = "hash"

    def __init__(self, dim: int = 4096, ngrams=(3, 4, 5)):
        self.dim, self.ngrams = dim, ngrams

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in re.findall(r"\w+", text.lower()):
            w = f"<{w}>"
            for n in self.ngrams:
                for i in range(max(1, len(w) - n + 1)):
                    h = int.from_bytes(hashlib.blake2b(w[i:i + n].encode(), digest_size=8).digest(), "little")
                    v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.stack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim), np.float32)


class TransformerEncoder:
    def __init__(self, name: str):
        model_id, self.prefix = ALIASES.get(name, (name, ""))
        self.name = name
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise SystemExit("Install the embed extra: pip install 'majesticfy[embed]'") from e
        self.model = SentenceTransformer(model_id)

    def encode(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - needs a model download
        emb = self.model.encode([self.prefix + t for t in texts], normalize_embeddings=True)
        return np.asarray(emb, dtype=np.float32)


def get_encoder(name: str = "hash"):
    return HashEncoder() if name == "hash" else TransformerEncoder(name)


def cosine(enc, a: str, b: str) -> float:
    m = enc.encode([a, b])
    return float(m[0] @ m[1])
