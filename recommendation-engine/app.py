"""
Multimodal Product Recommendation Engine
==========================================
Streamlit App — Dark UI · numpy TF-IDF · PIL Image Search · Groq Reranking
Run:  streamlit run app.py
"""

import streamlit as st
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

st.set_page_config(
    page_title="MultiModal Shop — AI Recommendation Engine",
    page_icon="🛍️", layout="wide", initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #080a14; color: #f0f2ff; }
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stSidebar"] {
    background: rgba(14,16,32,0.97) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stSidebar"] * { color: #c9ccee !important; }
.stTextInput input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 10px !important; color: #f0f2ff !important;
}
.stButton > button {
    background: linear-gradient(135deg,#7c6af7,#6b5cf0) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(124,106,247,0.4) !important;
}
[data-testid="stFileUploader"] {
    background: rgba(124,106,247,0.06) !important;
    border: 2px dashed rgba(124,106,247,0.3) !important;
    border-radius: 12px !important;
}
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.04) !important;
    border-radius: 12px !important; padding: 4px !important; gap: 4px !important;
}
.stTabs [data-baseweb="tab"] { border-radius: 8px !important; color: #8b90b8 !important; }
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg,#7c6af7,#6b5cf0) !important; color: white !important;
}
div[data-testid="stProgress"] > div { background: rgba(255,255,255,.08) !important; }
div[data-testid="stProgress"] > div > div { background: linear-gradient(90deg,#7c6af7,#06b6d4) !important; }
</style>
""", unsafe_allow_html=True)


# ── Load recommender ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_recommender():
    from engine.recommender import Recommender
    return Recommender()


# ── Product card ──────────────────────────────────────────────────────────────
def product_card(p: dict) -> str:
    raw_sim = p.get("similarity", 0)
    # Normalize to 0-100% range for display (TF-IDF scores are 0..1)
    pct     = min(100, max(0, int(raw_sim * 150)))   # scale up for readability
    stars   = "★" * int(p["rating"]) + "☆" * (5 - int(p["rating"]))
    cat_map = {
        "Electronics": ("#06b6d4", "rgba(6,182,212,.15)"),
        "Fashion":     ("#ec4899", "rgba(236,72,153,.15)"),
        "Home":        ("#22d3a0", "rgba(34,211,160,.15)"),
    }
    cc, cb = cat_map.get(p["category"], ("#7c6af7", "rgba(124,106,247,.15)"))
    bar_c  = "#22d3a0" if pct >= 60 else "#f59e0b" if pct >= 35 else "#6b7280"
    seed   = str(p.get("name","x"))[:8].replace(" ","")
    return f"""
<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);
    border-radius:18px;overflow:hidden;margin-bottom:16px;
    transition:transform .2s,box-shadow .2s;"
    onmouseover="this.style.transform='translateY(-4px)';this.style.boxShadow='0 16px 40px rgba(124,106,247,0.18)'"
    onmouseout="this.style.transform='';this.style.boxShadow=''">
  <div style="position:relative;height:200px;overflow:hidden;background:#111827;">
    <img src="{p['image_url']}" style="width:100%;height:200px;object-fit:cover;"
         onerror="this.src='https://picsum.photos/seed/{seed}/400/200'"/>
    <div style="position:absolute;top:12px;left:12px;background:{cb};color:{cc};
        border:1px solid {cc}55;font-size:10px;font-weight:700;letter-spacing:.8px;
        padding:3px 10px;border-radius:20px;text-transform:uppercase;
        backdrop-filter:blur(8px);">{p['category']}</div>
    <div style="position:absolute;top:12px;right:12px;background:rgba(0,0,0,.75);
        color:white;font-size:11px;font-weight:700;padding:3px 10px;border-radius:20px;
        backdrop-filter:blur(8px);">{pct}% match</div>
  </div>
  <div style="padding:16px;">
    <h4 style="margin:0 0 6px;font-size:14px;font-weight:700;color:#f0f2ff;line-height:1.3;">
        {p['name']}</h4>
    <div style="display:flex;align-items:center;gap:6px;margin-bottom:8px;">
        <span style="color:#f59e0b;font-size:12px;">{stars}</span>
        <span style="color:#8b90b8;font-size:11px;">{p['rating']}</span>
    </div>
    <p style="color:#8b90b8;font-size:12px;line-height:1.5;margin:0 0 12px;
        overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;">
        {p['description'][:110]}...</p>
    <div style="display:flex;align-items:center;justify-content:space-between;">
        <span style="font-size:18px;font-weight:800;
            background:linear-gradient(135deg,#7c6af7,#06b6d4);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
            ${p['price']:,}</span>
        <div style="width:80px;">
            <div style="background:rgba(255,255,255,.08);border-radius:4px;height:4px;overflow:hidden;">
                <div style="width:{pct}%;height:100%;background:{bar_c};border-radius:4px;"></div>
            </div>
            <div style="font-size:9px;color:#4d5278;margin-top:2px;text-align:right;">similarity</div>
        </div>
    </div>
  </div>
</div>"""


def show_results(results):
    if not results:
        st.warning("No products matched your filters. Try widening the price range or lowering the rating.")
        return
    st.markdown(f"<div style='color:#8b90b8;font-size:14px;margin-bottom:12px;'>Showing <strong style='color:#f0f2ff;'>{len(results)}</strong> products ranked by relevance</div>",
                unsafe_allow_html=True)
    for i in range(0, len(results), 3):
        cols = st.columns(3)
        for col, prod in zip(cols, results[i:i+3]):
            with col:
                st.markdown(product_card(prod), unsafe_allow_html=True)


def run_search(rec, text, img_bytes, text_w, category, price_range, min_rating, n_results):
    cat = None if category == "All" else category
    with st.spinner("🔍 Finding your products..."):
        results = rec.search(
            text=text, image_bytes=img_bytes, text_weight=text_w,
            n_results=n_results, category=cat,
            min_price=price_range[0], max_price=price_range[1],
            min_rating=min_rating,
        )
    show_results(results)


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:8px 0 20px">
        <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:36px;height:36px;background:linear-gradient(135deg,#7c6af7,#06b6d4);
                border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:18px;">
                🛍️</div>
            <div>
                <div style="font-size:17px;font-weight:800;color:#f0f2ff;">MultiModal Shop</div>
                <div style="font-size:10px;color:#7c6af7;font-weight:600;letter-spacing:.8px;">
                    numpy · PIL · ChromaDB</div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("### 🖼️ Image Search")
    uploaded = st.file_uploader("Upload product image",
        type=["jpg","jpeg","png","webp"], label_visibility="collapsed")
    if uploaded:
        st.image(uploaded, use_container_width=True)

    st.markdown("---")
    st.markdown("### 🎛️ Filters")
    category    = st.selectbox("Category", ["All","Electronics","Fashion","Home"])
    price_range = st.slider("Price ($)", 0, 2000, (0, 2000), 10)
    min_rating  = st.slider("Min rating ⭐", 1.0, 5.0, 3.0, 0.5)
    n_results   = st.slider("Results", 4, 24, 12, 4)

    text_weight = 0.7
    if uploaded:
        st.markdown("---")
        st.markdown("### ⚖️ Text vs Image")
        text_weight = st.slider("Text ←→ Image", 0.0, 1.0, 0.5, 0.1,
            help="0 = image colors only, 1 = text only, 0.5 = equal blend")
        labels = {0.0:"🖼️ Image only", 0.5:"🔀 Multimodal", 1.0:"📝 Text only"}
        st.caption(f"Mode: **{labels.get(round(text_weight,1), f'Blend {text_weight:.0%}')}**")

    st.markdown("---")
    stats_ph = st.empty()


# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:28px 0 20px;">
    <h1 style="font-size:2.8rem;font-weight:800;margin:0;
        background:linear-gradient(135deg,#7c6af7,#06b6d4,#22d3a0);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        MultiModal Shop</h1>
    <p style="color:#8b90b8;font-size:15px;margin:8px 0 0;">
        Search 80 products by
        <strong style="color:#7c6af7;">text</strong>,
        <strong style="color:#06b6d4;">image colors</strong>, or
        <strong style="color:#22d3a0;">both</strong>
        &mdash; zero cloud APIs, runs fully local
    </p>
</div>""", unsafe_allow_html=True)

# Load engine
with st.spinner("Loading recommendation engine..."):
    rec = load_recommender()

stats_ph.markdown(f"""
<div style="background:rgba(124,106,247,.08);border:1px solid rgba(124,106,247,.2);
    border-radius:10px;padding:12px;">
    <div style="font-size:10px;color:#8b90b8;letter-spacing:.8px;text-transform:uppercase;">
        Products indexed</div>
    <div style="font-size:28px;font-weight:800;color:#7c6af7;">{rec.total_products()}</div>
    <div style="font-size:10px;color:#4d5278;">Electronics · Fashion · Home</div>
</div>""", unsafe_allow_html=True)

if rec.is_indexed():
    # How it works
    with st.expander("💡 How does this work?", expanded=False):
        st.markdown("""
        | Component | Technology | Purpose |
        |-----------|-----------|---------|
        | **Text Search** | Pure NumPy TF-IDF with bigrams | Matches product names, descriptions, categories |
        | **Image Search** | PIL color histograms (spatial 4-quadrant, 288-dim) | Finds products with visually similar colors/layout |
        | **Multimodal** | Weighted cosine similarity fusion | Combines both signals |
        | **Storage** | NumPy `.npy` files | Fast in-memory search, no database needed |

        **Text search** tokenizes your query into unigrams + bigrams, computes TF-IDF against all 80 products, and ranks by cosine similarity.

        **Image search** extracts color histograms from 4 spatial quadrants of your photo and finds products with the most similar color distribution.

        **Multimodal** blends both scores with the weight slider — giving you the best of both worlds!
        """)

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["📝 Text Search", "🖼️ Image Search", "🔀 Multimodal"])

    with tab1:
        c1, c2 = st.columns([5, 1])
        with c1:
            q = st.text_input("Search products", placeholder="e.g. noise cancelling headphones, blue running shoes, coffee maker...", key="tq", label_visibility="collapsed")
        with c2:
            go = st.button("Search →", key="go_t", use_container_width=True)

        # Quick-example buttons
        st.markdown("<p style='font-size:12px;color:#4d5278;margin:4px 0 6px;'>Try:</p>", unsafe_allow_html=True)
        eg = st.columns(5)
        examples = [
            ("🎧 Headphones", "wireless noise cancelling headphones"),
            ("👟 Sneakers",   "comfortable running sneakers"),
            ("💻 Laptop",     "gaming laptop high performance"),
            ("🧥 Jacket",     "warm winter jacket"),
            ("☕ Coffee",      "coffee maker machine espresso"),
        ]
        for col, (label, query) in zip(eg, examples):
            with col:
                if st.button(label, key=f"ex_{query[:5]}", use_container_width=True):
                    run_search(rec, query, None, 0.9, category, price_range, min_rating, n_results)

        if go and q:
            run_search(rec, q, None, 0.9, category, price_range, min_rating, n_results)
        elif not go and not q:
            run_search(rec, "popular trending best seller electronics fashion", None, 0.9,
                       category, price_range, min_rating, n_results)

    with tab2:
        if uploaded:
            if st.button("🔍 Find Products with Similar Colors", key="go_img"):
                run_search(rec, None, uploaded.getvalue(), 0.0, category, price_range, min_rating, n_results)
            else:
                st.info("👆 Click above to search by image color profile")
        else:
            st.markdown("""
            <div style="text-align:center;padding:50px 20px;
                border:2px dashed rgba(124,106,247,.3);border-radius:16px;
                background:rgba(124,106,247,.04);">
                <div style="font-size:52px;margin-bottom:12px;">🖼️</div>
                <div style="font-size:16px;font-weight:600;color:#c9ccee;">
                    Upload a product image in the sidebar</div>
                <div style="font-size:13px;color:#8b90b8;margin-top:6px;">
                    Finds products with the most similar color profile</div>
            </div>""", unsafe_allow_html=True)

    with tab3:
        c1, c2 = st.columns([5, 1])
        with c1:
            mm_q = st.text_input("Multimodal search", placeholder="Describe the product style, color, or type...", key="mmq", label_visibility="collapsed")
        with c2:
            go_mm = st.button("Search →", key="go_mm", use_container_width=True)
        if not uploaded:
            st.warning("⬅️ Upload an image in the sidebar to enable multimodal search")
        elif go_mm and mm_q:
            run_search(rec, mm_q, uploaded.getvalue(), text_weight, category, price_range, min_rating, n_results)
        elif not mm_q:
            st.info("💡 Add a text description above to combine with your uploaded image")

else:
    # First-time setup
    st.markdown("""
    <div style="text-align:center;padding:60px 20px;">
        <div style="font-size:64px;margin-bottom:16px;">📦</div>
        <h2 style="color:#f0f2ff;margin-bottom:8px;">First-time Setup</h2>
        <p style="color:#8b90b8;font-size:16px;max-width:500px;margin:0 auto 24px;">
            Build the search index by downloading product images and computing embeddings.
            Only takes ~2 minutes!
        </p>
    </div>""", unsafe_allow_html=True)

    _, c2, _ = st.columns([1, 2, 1])
    with c2:
        st.code("python scripts/index_products.py", language="bash")
        if st.button("🚀 Build Index Now", use_container_width=True):
            prog_bar  = st.progress(0)
            prog_text = st.empty()

            def ui_progress(msg, pct):
                prog_bar.progress(pct / 100)
                prog_text.markdown(
                    f"<div style='color:#8b90b8;font-size:13px;'>{msg}</div>",
                    unsafe_allow_html=True
                )

            try:
                rec.build_index(on_progress=ui_progress)
                st.success("✅ Index built successfully! Refreshing...")
                st.rerun()
            except Exception as e:
                st.error(f"Indexing failed: {e}")
