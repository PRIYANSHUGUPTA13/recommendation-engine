# 🛍️ Multimodal Product Recommendation Engine

> Search products using **text**, **images**, or **both combined**  
> Powered by **CLIP** · **ChromaDB** · **PyTorch** · **HuggingFace** · **Streamlit**

---

## How It Works

**CLIP** (OpenAI) maps both text and images into the *same* 512-dimensional vector space:

```
"noise cancelling headphones"  ──CLIP──>  [0.23, -0.81, 0.44, ...]
 📷 photo of headphones        ──CLIP──>  [0.21, -0.79, 0.47, ...]
                                            ↑ nearly identical!
```

**ChromaDB** stores all 80 product embeddings and retrieves the most similar ones using cosine similarity in milliseconds.

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Index all 80 products (one-time, ~3 minutes)
python scripts/index_products.py

# 3. Launch the app
streamlit run app.py
```

Open **http://localhost:8501** 🎉

---

## Features

| Feature | Description |
|---------|-------------|
| 📝 **Text Search** | Type any description → CLIP finds matching products |
| 🖼️ **Image Search** | Upload any photo → find visually similar products |
| 🔀 **Multimodal** | Text + image with adjustable weight slider |
| 🏷️ **Category Filter** | Electronics / Fashion / Home |
| 💰 **Price Filter** | Slider from $0 – $2000 |
| ⭐ **Rating Filter** | Minimum star rating |
| 💾 **Persistent Index** | ChromaDB saves to disk — no re-indexing needed |

---

## Project Structure

```
recommendation-engine/
├── app.py                     ← Streamlit UI
├── engine/
│   ├── clip_embedder.py       ← CLIP text + image embeddings
│   ├── vector_store.py        ← ChromaDB operations
│   └── recommender.py         ← Search logic & fusion
├── data/
│   └── products.json          ← 80 products (Electronics/Fashion/Home)
├── scripts/
│   └── index_products.py      ← One-time indexer
├── chroma_db/                 ← Auto-created vector storage
└── requirements.txt
```

---

## Resume Description

```
Multimodal Product Recommendation Engine | PyTorch, HuggingFace, ChromaDB, Streamlit
• Built a multimodal search engine using OpenAI's CLIP model to embed 80 products
  into a shared 512-dim text-image vector space for cross-modal similarity retrieval.
• Implemented 3 search modes: text-only, image-only, and weighted multimodal fusion,
  achieving sub-second query time via ChromaDB cosine similarity indexing.
• Developed a dark-mode Streamlit UI with product cards, similarity scores, category
  badges, and real-time filters for price, rating, and category.
```
