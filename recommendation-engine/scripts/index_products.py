"""
Index Products — Build the search index
=========================================
Run once before launching the app:
    python scripts/index_products.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.recommender import Recommender

def progress(msg, pct):
    filled = "#" * (pct // 5)
    empty  = "-" * (20 - pct // 5)
    print(f"\r  [{filled}{empty}] {pct:3d}%  {msg[:50]:<50}", end="", flush=True)

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  Multimodal Product Recommendation Engine")
    print("  Building search index for 80 products")
    print("="*60 + "\n")

    rec = Recommender()

    if rec.is_indexed():
        ans = input(f"  Index already has {rec.total_products()} products. Rebuild? (y/N): ").strip().lower()
        if ans != "y":
            print("  Using existing index. Run: streamlit run app.py\n")
            sys.exit(0)

    print("  Building index...\n")
    rec.build_index(on_progress=progress)

    print(f"\n\n{'='*60}")
    print(f"  Done! {rec.total_products()} products indexed.")
    print(f"  Run: streamlit run app.py")
    print(f"{'='*60}\n")
