"""
CLIP Embedder
=============
Uses openai/clip-vit-base-patch32 to embed both text and images
into the same 512-dimensional vector space.

This is the core of multimodal search:
  - "red running shoes" → [0.23, -0.81, ...]
  - 📷 photo of shoes  → [0.21, -0.79, ...]  ← nearly identical!
"""

import numpy as np
import torch
from PIL import Image
import requests
from io import BytesIO
from transformers import CLIPProcessor, CLIPModel


class CLIPEmbedder:
    MODEL_NAME = "openai/clip-vit-base-patch32"

    def __init__(self):
        print(f"[CLIP] Loading {self.MODEL_NAME}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model  = CLIPModel.from_pretrained(self.MODEL_NAME).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.MODEL_NAME)
        self.model.eval()
        print(f"[CLIP] Model loaded on {self.device}")

    # ── Text embedding ───────────────────────────────────────────────────────
    def embed_text(self, text: str) -> np.ndarray:
        """Encode a text string → normalized 512-dim vector."""
        inputs = self.processor(
            text=[text], return_tensors="pt", padding=True, truncation=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            features = self.model.get_text_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze().cpu().numpy().astype(np.float32)

    # ── Image embedding ──────────────────────────────────────────────────────
    def embed_image_pil(self, image: Image.Image) -> np.ndarray:
        """Encode a PIL image → normalized 512-dim vector."""
        image = image.convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            features = self.model.get_image_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze().cpu().numpy().astype(np.float32)

    def embed_image_url(self, url: str, timeout: int = 10) -> np.ndarray | None:
        """Download image from URL and embed it. Returns None on failure."""
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            resp  = requests.get(url, timeout=timeout, headers=headers)
            resp.raise_for_status()
            image = Image.open(BytesIO(resp.content))
            return self.embed_image_pil(image)
        except Exception as e:
            print(f"[CLIP] Warning: Could not load image from {url}: {e}")
            return None

    def embed_image_bytes(self, data: bytes) -> np.ndarray:
        """Embed image from raw bytes (e.g., Streamlit file upload)."""
        image = Image.open(BytesIO(data))
        return self.embed_image_pil(image)

    # ── Multimodal fusion ────────────────────────────────────────────────────
    def embed_multimodal(
        self,
        text: str | None = None,
        image=None,       # PIL Image, bytes, or URL string
        text_weight: float = 0.5,
    ) -> np.ndarray:
        """
        Fuse text and image embeddings with configurable weights.
        text_weight=1.0 → text only
        text_weight=0.0 → image only
        text_weight=0.5 → equal blend (true multimodal)
        """
        embeddings = []
        weights    = []

        if text and text.strip():
            embeddings.append(self.embed_text(text.strip()))
            weights.append(text_weight)

        if image is not None:
            if isinstance(image, bytes):
                img_emb = self.embed_image_bytes(image)
            elif isinstance(image, str):
                img_emb = self.embed_image_url(image)
            elif isinstance(image, Image.Image):
                img_emb = self.embed_image_pil(image)
            else:
                img_emb = None

            if img_emb is not None:
                img_weight = 1.0 - text_weight if embeddings else 1.0
                embeddings.append(img_emb)
                weights.append(img_weight)

        if not embeddings:
            raise ValueError("Provide at least text or image for embedding.")

        # Weighted sum then re-normalize
        total  = sum(w for w in weights)
        fused  = sum(w / total * e for w, e in zip(weights, embeddings))
        fused  = fused / (np.linalg.norm(fused) + 1e-8)
        return fused.astype(np.float32)
