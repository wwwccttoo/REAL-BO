"""
Query the control paper HNSW index (V1 — vector only).
295 documents, 68,014 child chunks, all-mpnet-base-v2 (768-d).
"""
import os, sys, sqlite3, json
import numpy as np

_INDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "control_paper_index_v3")

def _load_resources():
    if not hasattr(_load_resources, "_cache"):
        from sentence_transformers import SentenceTransformer
        import hnswlib

        cfg = json.loads(open(os.path.join(_INDEX_DIR, "config.json")).read())
        model = SentenceTransformer(cfg["model"])
        index = hnswlib.Index(space="cosine", dim=cfg["dim"])
        index.load_index(os.path.join(_INDEX_DIR, "index.hnsw"))
        index.set_ef(50)
        conn = sqlite3.connect(os.path.join(_INDEX_DIR, "metadata.db"), check_same_thread=False)
        _load_resources._cache = {
            "model": model, "index": index, "conn": conn,
            "cfg": cfg, "n_child": cfg["n_children"],
        }
    return _load_resources._cache


def query_papers(query: str, n_return: int = 8):
    res = _load_resources()
    model, index, conn = res["model"], res["index"], res["conn"]
    n_child = res["n_child"]

    q_vec = model.encode([query], normalize_embeddings=True).astype("float32")
    labels, distances = index.knn_query(q_vec, k=min(n_return * 2, n_child))

    results = []
    for l, d in zip(labels[0], distances[0]):
        row = conn.execute(
            "SELECT paper, chunk_text, is_parent, parent_id FROM chunks WHERE id=?",
            (int(l),)
        ).fetchone()
        if row and row[2] == 0:
            parent_text = ""
            if row[3] is not None:
                pr = conn.execute("SELECT chunk_text FROM chunks WHERE id=?", (row[3],)).fetchone()
                if pr: parent_text = pr[0]
            results.append({
                "paper": row[0], "chunk_text": row[1], "parent_text": parent_text,
                "score": float(1.0 - d),
            })
        if len(results) >= n_return:
            break
    return results


def format_results(results, show_parent=False):
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r['paper']}  (score={r['score']:.4f})")
        lines.append(r['chunk_text'][:500])
        if show_parent and r.get('parent_text'):
            lines.append(f"  [Parent context]: {r['parent_text'][:300]}")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "PID controller tuning proportional integral derivative gain"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    show_parent = "--show-parent" in sys.argv
    results = query_papers(q, n_return=n)
    print(format_results(results, show_parent=show_parent))
