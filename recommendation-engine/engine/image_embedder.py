"""
Image Embedder — PIL-based Color + Texture Features
======================================================
No PyTorch, no ONNX. Uses Pillow only.
Extracts a compact 288-dim feature vector per image:
  - 3 × 32-bin color histograms (R, G, B) = 96 dims
  - 4 × 48-dim histogram from image quadrants  (spatial layout) = 192 dims
All L2-normalized for cosine similarity.
"""

import numpy as np
from PIL import Image
from io import BytesIO
import requests
from typing import Optional


THUMB_SIZE = (64, 64)   # resize before feature extraction


def _extract_features(image: Image.Image) -> np.ndarray:
    """Core feature extraction from a PIL image."""
    img = image.convert("RGB").resize(THUMB_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)          # (64,64,3)

    # Global color histograms (32 bins each channel)
    hists = []
    for c in range(3):
        h, _ = np.histogram(arr[:, :, c], bins=32, range=(0, 256))
        hists.append(h.astype(np.float32))
    global_feat = np.concatenate(hists)             # 96 dims

    # Spatial: split image into 4 quadrants, compute 12-bin hists per channel
    h2, w2 = THUMB_SIZE[1] // 2, THUMB_SIZE[0] // 2
    quads = [
        arr[:h2, :w2, :],   # top-left
        arr[:h2, w2:, :],   # top-right
        arr[h2:, :w2, :],   # bottom-left
        arr[h2:, w2:, :],   # bottom-right
    ]
    spatial_feat = []
    for q in quads:
        for c in range(3):
            h, _ = np.histogram(q[:, :, c], bins=16, range=(0, 256))
            spatial_feat.append(h.astype(np.float32))
    spatial_feat = np.concatenate(spatial_feat)      # 192 dims

    feat = np.concatenate([global_feat, spatial_feat])  # 288 dims

    # L2 normalize
    norm = np.linalg.norm(feat)
    if norm > 0:
        feat /= norm
    return feat


class ImageEmbedder:
    """Extract visual similarity features from PIL images or URLs."""

    def embed_pil(self, image: Image.Image) -> np.ndarray:
        return _extract_features(image)

    def embed_bytes(self, data: bytes) -> np.ndarray:
        return _extract_features(Image.open(BytesIO(data)))

    def embed_url(self, url: str, timeout: int = 8) -> Optional[np.ndarray]:
        try:
            resp = requests.get(url, timeout=timeout,
                                headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            return _extract_features(Image.open(BytesIO(resp.content)))
        except Exception as e:
            print(f"[ImageEmbedder] Warning: could not load {url}: {e}")
            return None
