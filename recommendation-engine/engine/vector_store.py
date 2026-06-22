"""
Product Vector Store
====================
ChromaDB-backed persistent vector store for product embeddings.
Uses cosine similarity for retrieval.
"""

import numpy as np
import chromadb
from pathlib import Path
from typing import List, Dict, Optional


CHROMA_DIR = str(Path(__file__).parent.parent / "chroma_db")


class ProductVectorStore:
    COLLECTION = "products"

    def __init__(self, persist_dir: str = CHROMA_DIR):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.col    = self.client.get_or_create_collection(
            name=self.COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Indexing ─────────────────────────────────────────────────────────────
    def add_products(
        self,
        products: List[Dict],
        embeddings: List[np.ndarray],
    ):
        """Store product embeddings and metadata in ChromaDB."""
        ids       = [str(p["id"]) for p in products]
        metadatas = [
            {
                "name":        str(p["name"]),
                "category":    str(p["category"]),
                "price":       float(p["price"]),
                "rating":      float(p["rating"]),
                "image_url":   str(p["image_url"]),
                "description": str(p["description"])[:300],
            }
            for p in products
        ]
        self.col.upsert(
            ids=ids,
            embeddings=[e.tolist() for e in embeddings],
            metadatas=metadatas,
        )

    # ── Query ─────────────────────────────────────────────────────────────────
    def query(
        self,
        embedding: np.ndarray,
        n_results: int = 12,
        category_filter: Optional[str] = None,
    ) -> List[Dict]:
        """
        Find the most similar products using cosine similarity.
        Returns list of product dicts enriched with 'similarity' score.
        """
        # Fetch more than needed so post-filters don't empty results
        fetch_n = min(n_results * 3, self.count())
        if fetch_n == 0:
            return []

        kwargs: Dict = {
            "query_embeddings": [embedding.tolist()],
            "n_results":        fetch_n,
            "include":          ["metadatas", "distances"],
        }
        if category_filter and category_filter != "All":
            kwargs["where"] = {"category": {"$eq": category_filter}}

        results = self.col.query(**kwargs)

        items = []
        for meta, dist in zip(
            results["metadatas"][0], results["distances"][0]
        ):
            item = dict(meta)
            # ChromaDB cosine distance → similarity score 0..1
            item["similarity"] = round(float(1 - dist), 4)
            items.append(item)

        return items

    # ── Helpers ───────────────────────────────────────────────────────────────
    def count(self) -> int:
        return self.col.count()

    def is_empty(self) -> bool:
        return self.count() == 0

    def reset(self):
        """Delete and re-create the collection (wipes all data)."""
        self.client.delete_collection(self.COLLECTION)
        self.col = self.client.get_or_create_collection(
            name=self.COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
