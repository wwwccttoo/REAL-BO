"""
query_paper_index_cavity_140.py — Query the 140-paper V1 HNSW index.
"""
import os, sys, sqlite3, json
import numpy as np

_INDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_index_cavity_140")

def query_papers(query: str, n_return: int = 8):
    """Query the 140-paper HNSW index."""
    from sentence_transformers import SentenceTransformer
    import hnswlib

    config = json.loads(open(os.path.join(_INDEX_DIR, "config.json")).read())
    model = SentenceTransformer(config["model"])

    q_vec = model.encode([query], normalize_embeddings=True).astype("float32")

    index = hnswlib.Index(space="cosine", dim=config["dim"])
    index.load_index(os.path.join(_INDEX_DIR, "index.hnsw"))
    index.set_ef(50)
    labels, distances = index.knn_query(q_vec, k=min(100, config["next_id"]))

    conn = sqlite3.connect(os.path.join(_INDEX_DIR, "metadata.db"))
    results = []
    for idx, dist in zip(labels[0], distances[0]):
        row = conn.execute("SELECT paper, chunk_text FROM chunks WHERE id=?", (int(idx),)).fetchone()
        if row:
            results.append({
                "paper": row[0],
                "chunk_text": row[1],
                "score": float(1.0 - dist),
            })
    conn.close()
    return results[:n_return]


def format_results(results):
    """Format results for display."""
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r['paper']}  (score={r['score']:.4f})")
        lines.append(r['chunk_text'][:500])
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "wall shape optimization cavity dissipation"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    results = query_papers(q, n_return=n)
    print(format_results(results))
