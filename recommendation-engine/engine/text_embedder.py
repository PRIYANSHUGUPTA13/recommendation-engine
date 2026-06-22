"""
Text Embedder — Pure NumPy TF-IDF
===================================
No PyTorch, no ONNX. Just fast, reliable numpy.
Works on Python 3.14+ with zero DLL issues.
"""

import numpy as np
import re
import json
import math
from collections import Counter
from pathlib import Path
from typing import List, Dict


def _tokenize(text: str) -> List[str]:
    """Lowercase, split on word boundaries, keep meaningful tokens."""
    text = text.lower()
    tokens = re.findall(r'\b[a-z][a-z0-9]{1,}\b', text)
    # Add bigrams for better semantic capture
    bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


class TFIDFEmbedder:
    """
    TF-IDF vectorizer built on pure numpy.
    Produces L2-normalized vectors suitable for cosine similarity.
    """

    def __init__(self):
        self.vocab:    Dict[str, int] = {}
        self.idf:      np.ndarray | None = None
        self._fitted   = False

    # ── Fit ──────────────────────────────────────────────────────────────────
    def fit(self, documents: List[str]):
        """Build vocabulary and IDF weights from a corpus of documents."""
        all_tokens = [_tokenize(doc) for doc in documents]
        N = len(documents)

        # Build vocabulary
        vocab_set: set[str] = set()
        for toks in all_tokens:
            vocab_set.update(toks)
        self.vocab = {t: i for i, t in enumerate(sorted(vocab_set))}

        # Compute IDF: log((N+1) / (df+1)) + 1  (sklearn-style smooth)
        df = np.zeros(len(self.vocab), dtype=np.float32)
        for toks in all_tokens:
            unique = set(toks)
            for t in unique:
                if t in self.vocab:
                    df[self.vocab[t]] += 1

        self.idf = np.log((N + 1) / (df + 1)) + 1
        self._fitted = True

    # ── Transform ─────────────────────────────────────────────────────────────
    def transform(self, text: str) -> np.ndarray:
        """Embed a single string → L2-normalized TF-IDF vector."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")

        tokens = _tokenize(text)
        tf_counts = Counter(tokens)
        total     = max(sum(tf_counts.values()), 1)

        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for tok, cnt in tf_counts.items():
            if tok in self.vocab:
                tf  = cnt / total
                vec[self.vocab[tok]] = tf * self.idf[self.vocab[tok]]

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def transform_batch(self, texts: List[str]) -> np.ndarray:
        return np.stack([self.transform(t) for t in texts])

    # ── Persist ───────────────────────────────────────────────────────────────
    def save(self, path: str):
        data = {"vocab": self.vocab, "idf": self.idf.tolist()}
        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path: str):
        with open(path) as f:
            data = json.load(f)
        self.vocab   = data["vocab"]
        self.idf     = np.array(data["idf"], dtype=np.float32)
        self._fitted = True
