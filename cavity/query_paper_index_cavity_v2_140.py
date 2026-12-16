"""
query_paper_index_cavity_v2_140.py — Query the 140-paper V2 HR-RRF index.
"""
import os, sys, sqlite3, json, pickle
import numpy as np

_INDEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_index_cavity_v2_140")

def _load_resources():
    """Load model, index, db, bm25 once."""
    if not hasattr(_load_resources, "_cache"):
        from sentence_transformers import SentenceTransformer
        import hnswlib

        cfg = json.loads(open(os.path.join(_INDEX_DIR, "config.json")).read())
        model = SentenceTransformer(cfg["model"])

        index = hnswlib.Index(space="cosine", dim=cfg["dim"])
        index.load_index(os.path.join(_INDEX_DIR, "index.hnsw"))
        index.set_ef(50)

        conn = sqlite3.connect(os.path.join(_INDEX_DIR, "metadata.db"), check_same_thread=False)

        bm25_data = pickle.loads(open(os.path.join(_INDEX_DIR, "bm25_corpus.pkl"), "rb").read())
        bm25 = bm25_data["bm25"]

        _load_resources._cache = {
            "model": model, "index": index, "conn": conn,
            "bm25": bm25, "cfg": cfg, "n_child": cfg["n_children"],
        }
    return _load_resources._cache


def query_papers(query: str, n_return: int = 8):
    """Query the 140-paper V2 HR-RRF index."""
    res = _load_resources()
    model, index, conn, bm25 = res["model"], res["index"], res["conn"], res["bm25"]
    n_child = res["n_child"]

    q_vec = model.encode([query], normalize_embeddings=True).astype("float32")
    labels, distances = index.knn_query(q_vec, k=min(100, n_child))
    vec_results = {int(l): float(1.0 - d) for l, d in zip(labels[0], distances[0])}

    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_top = np.argsort(bm25_scores)[::-1][:100]
    bm25_results = {int(idx): float(bm25_scores[idx]) for idx in bm25_top if bm25_scores[idx] > 0}

    all_ids = set(vec_results.keys()) | set(bm25_results.keys())
    vec_rank = {idx: r for r, idx in enumerate(sorted(vec_results, key=vec_results.get, reverse=True))}
    bm25_rank = {idx: r for r, idx in enumerate(sorted(bm25_results, key=bm25_results.get, reverse=True))}

    k_rrf = 60
    rrf_scores = {}
    for idx in all_ids:
        score = 0.0
        if idx in vec_rank:
            score += 1.0 / (k_rrf + vec_rank[idx])
        if idx in bm25_rank:
            score += 1.0 / (k_rrf + bm25_rank[idx])
        rrf_scores[idx] = score

    top_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:n_return * 2]

    results = []
    for idx in top_ids:
        row = conn.execute(
            "SELECT paper, chunk_text, is_parent, parent_id FROM chunks WHERE id=?",
            (idx,)
        ).fetchone()
        if row and row[2] == 0:
            parent_text = ""
            if row[3] is not None:
                parent_row = conn.execute("SELECT chunk_text FROM chunks WHERE id=?", (row[3],)).fetchone()
                if parent_row:
                    parent_text = parent_row[0]
            results.append({
                "paper": row[0],
                "chunk_text": row[1],
                "parent_text": parent_text,
                "rrf_score": rrf_scores[idx],
                "vec_rank": vec_rank.get(idx),
                "bm25_rank": bm25_rank.get(idx),
            })
        if len(results) >= n_return:
            break

    return results


def format_results(results, show_parent=False):
    """Format results for display."""
    lines = []
    for i, r in enumerate(results, 1):
        vr = f"vec_rank={r['vec_rank']}" if r.get('vec_rank') is not None else ""
        br = f"bm25_rank={r['bm25_rank']}" if r.get('bm25_rank') is not None else ""
        meta = f"(rrf={r['rrf_score']:.4f}, {vr}, {br})"
        lines.append(f"[{i}] {r['paper']}  {meta}")
        lines.append(r['chunk_text'][:500])
        if show_parent and r.get('parent_text'):
            lines.append(f"  [Parent context]: {r['parent_text'][:300]}")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "wall shape optimization cavity dissipation"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    show_parent = "--show-parent" in sys.argv
    results = query_papers(q, n_return=n)
    print(format_results(results, show_parent=show_parent))
