"""
Recommender
============
Combines TF-IDF text search + PIL image search.
Optionally uses Groq LLM to intelligently re-rank results.
All search runs in-memory on numpy arrays (fast for 80 products).
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional

from .text_embedder  import TFIDFEmbedder
from .image_embedder import ImageEmbedder

DATA_DIR  = Path(__file__).parent.parent / "data"
INDEX_DIR = Path(__file__).parent.parent / "index"


def _cosine_sim(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Batch cosine similarity: query (d,) vs matrix (N, d) → (N,)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-8, norms)
    normed = matrix / norms
    return normed @ query


class Recommender:
    """
    In-memory recommendation engine for 80 products.

    Index layout:
        index/tfidf_vocab.json     ← TF-IDF vocabulary + IDF weights
        index/text_matrix.npy      ← (80, vocab) float32 text embeddings
        index/image_matrix.npy     ← (80, 288)   float32 image embeddings
        index/products.json        ← product metadata list
    """

    def __init__(self):
        self.text_emb  = TFIDFEmbedder()
        self.img_emb   = ImageEmbedder()
        self.products:  List[Dict]     = []
        self.text_mat:  Optional[np.ndarray] = None
        self.image_mat: Optional[np.ndarray] = None
        self._load_index()

    # ── Index management ──────────────────────────────────────────────────────
    def _load_index(self):
        idx = INDEX_DIR
        if not idx.exists():
            return
        try:
            self.text_emb.load(str(idx / "tfidf_vocab.json"))
            self.text_mat  = np.load(str(idx / "text_matrix.npy"))
            self.image_mat = np.load(str(idx / "image_matrix.npy"))
            with open(idx / "products.json") as f:
                self.products = json.load(f)
            print(f"[Recommender] Loaded index: {len(self.products)} products")
        except Exception as e:
            print(f"[Recommender] Index not found or incomplete: {e}")

    def build_index(self, on_progress=None):
        """Build the full index. Saves to index/."""
        INDEX_DIR.mkdir(exist_ok=True)

        with open(DATA_DIR / "products.json") as f:
            products = json.load(f)

        # ── Text embeddings ───────────────────────────────────────────────────
        if on_progress: on_progress("Building TF-IDF vocabulary...", 5)
        docs = [
            f"{p['name']} {p['category']} {p['description']} "
            f"price {p['price']} rating {p['rating']}"
            for p in products
        ]
        self.text_emb.fit(docs)
        if on_progress: on_progress("Encoding text embeddings...", 20)
        text_mat = self.text_emb.transform_batch(docs)

        # ── Image embeddings ──────────────────────────────────────────────────
        if on_progress: on_progress("Downloading & encoding product images...", 30)
        image_rows = []
        for i, p in enumerate(products):
            if on_progress:
                pct = 30 + int(60 * i / len(products))
                on_progress(f"Image {i+1}/{len(products)}: {p['name'][:30]}...", pct)
            feat = self.img_emb.embed_url(p["image_url"])
            if feat is None:
                feat = np.zeros(288, dtype=np.float32)
            image_rows.append(feat)
        image_mat = np.stack(image_rows)

        # ── Save ──────────────────────────────────────────────────────────────
        if on_progress: on_progress("Saving index...", 95)
        self.text_emb.save(str(INDEX_DIR / "tfidf_vocab.json"))
        np.save(str(INDEX_DIR / "text_matrix.npy"), text_mat)
        np.save(str(INDEX_DIR / "image_matrix.npy"), image_mat)
        with open(INDEX_DIR / "products.json", "w") as f:
            json.dump(products, f)

        self.products  = products
        self.text_mat  = text_mat
        self.image_mat = image_mat
        if on_progress: on_progress("Index complete!", 100)

    # ── Search ────────────────────────────────────────────────────────────────
    def search(
        self,
        text:        Optional[str]   = None,
        image_bytes: Optional[bytes] = None,
        text_weight: float           = 0.7,
        n_results:   int             = 12,
        category:    Optional[str]   = None,
        min_price:   float           = 0,
        max_price:   float           = 10_000,
        min_rating:  float           = 0,
    ) -> List[Dict]:
        if not self.is_indexed() or (not text and image_bytes is None):
            return []

        scores = np.zeros(len(self.products), dtype=np.float32)

        # Text score
        if text and text.strip() and self.text_mat is not None:
            q_text = self.text_emb.transform(text)
            text_scores = _cosine_sim(q_text, self.text_mat)
            scores += text_weight * text_scores

        # Image score
        if image_bytes is not None and self.image_mat is not None:
            q_img = self.img_emb.embed_bytes(image_bytes)
            img_scores = _cosine_sim(q_img, self.image_mat)
            img_w = 1.0 - text_weight if text else 1.0
            scores += img_w * img_scores

        # Rank
        order = np.argsort(scores)[::-1]

        results = []
        for idx in order:
            p = dict(self.products[idx])
            p["similarity"] = round(float(scores[idx]), 4)

            # Filters
            if category and category != "All" and p["category"] != category:
                continue
            if not (min_price <= p["price"] <= max_price):
                continue
            if p["rating"] < min_rating:
                continue

            results.append(p)
            if len(results) >= n_results:
                break

        return results

    # ── Helpers ───────────────────────────────────────────────────────────────
    def is_indexed(self) -> bool:
        return self.text_mat is not None and len(self.products) > 0

    def total_products(self) -> int:
        return len(self.products)
