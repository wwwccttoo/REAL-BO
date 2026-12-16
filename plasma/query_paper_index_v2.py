"""
query_paper_index_v2.py — HR-RRF retrieval over paper_index_v2 (plasma reactor).

Pipeline:
  1. three ranked lists: HNSW vector search, BM25 keyword search, discharge-type weights
  2. reciprocal rank fusion
  3. cross-encoder re-ranking of the top fused results
  4. parent-chunk context returned with each matched child chunk

Usage (from Python):
    from query_paper_index_v2 import query_papers_v2, format_results_v2
    results = query_papers_v2("electrode gap energy efficiency", n_return=8)
    print(format_results_v2(results, show_parent=True))
"""

import os, json, re, math, sqlite3, pickle, argparse
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import hnswlib
from sentence_transformers import SentenceTransformer

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_DIR   = os.path.join(PROJECT_DIR, "paper_index_v2")
INDEX_FILE  = os.path.join(INDEX_DIR, "index.hnsw")
DB_FILE     = os.path.join(INDEX_DIR, "metadata.db")
CFG_FILE    = os.path.join(INDEX_DIR, "config.json")
BM25_FILE   = os.path.join(INDEX_DIR, "bm25_corpus.pkl")

# ── Module-level cache ───────────────────────────────────────────────────────
_CACHE: dict = {}


# ── Reactor type boost weights ───────────────────────────────────────────────
# All papers kept — just soft-boost more relevant reactor types
REACTOR_BOOST = {
    "glow":   1.0,    # direct match to pin-to-pin DC glow
    "DC":     1.0,
    "review": 0.8,    # reviews often have cross-reactor insights
    "corona": 0.5,
    "spark":  0.5,
    "DBD":    0.4,
    "arc":    0.4,
    "jet":    0.3,
    "MW":     0.3,
    "RF":     0.3,
    "other":  0.5,
}


# ── Loading ──────────────────────────────────────────────────────────────────

def _load():
    if _CACHE:
        return
    cfg = json.load(open(CFG_FILE))
    _CACHE["cfg"] = cfg
    _CACHE["model"] = SentenceTransformer(cfg["model"])
    idx = hnswlib.Index(space="cosine", dim=cfg["dim"])
    idx.load_index(INDEX_FILE, max_elements=200_000)
    idx.set_ef(200)
    _CACHE["index"] = idx
    _CACHE["conn"] = sqlite3.connect(DB_FILE, check_same_thread=False)

    # Load BM25
    with open(BM25_FILE, "rb") as f:
        bm25_data = pickle.load(f)
    _CACHE["bm25"] = bm25_data["bm25"]
    _CACHE["bm25_ids"] = bm25_data["ids"]


def _load_reranker():
    if "reranker" not in _CACHE:
        from sentence_transformers import CrossEncoder
        _CACHE["reranker"] = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _CACHE["reranker"]


# ── BM25 tokenizer ──────────────────────────────────────────────────────────

_STOPWORDS = {
    "the","a","an","of","in","to","and","or","is","are","was","were",
    "for","with","that","this","it","as","at","by","on","be","has",
    "from","not","we","our","their","they","which","can","may","also",
    "been","have","had","but","so","than","more","these","those","into",
    "its","about","such","when","all","both","would","could","should",
    "effect","effects","using","used","shows","show","found","results",
}

def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


# ── Reciprocal Rank Fusion ──────────────────────────────────────────────────

def _rrf_fuse(ranked_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    """
    Fuse multiple ranked lists using RRF.
    Each list is ordered by relevance (best first).
    Returns {chunk_id: rrf_score}.
    """
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


# ── Core retrieval ───────────────────────────────────────────────────────────

def _retrieve_vector(q_vec: np.ndarray, n: int) -> list[int]:
    """HNSW vector retrieval. Returns ranked list of child chunk IDs."""
    index = _CACHE["index"]
    k = min(n, index.get_current_count())
    ids, distances = index.knn_query(q_vec, k=k)
    return ids[0].tolist()


def _retrieve_bm25(query: str, n: int) -> list[int]:
    """BM25 keyword retrieval. Returns ranked list of child chunk IDs."""
    bm25 = _CACHE["bm25"]
    bm25_ids = _CACHE["bm25_ids"]
    tokens = _tokenize(query)
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    top_idx = np.argsort(scores)[::-1][:n]
    return [bm25_ids[i] for i in top_idx if scores[i] > 0]


def _retrieve_metadata_ranked(all_ids: set[int], conn: sqlite3.Connection) -> list[int]:
    """Rank chunk IDs by reactor_type boost. Returns ranked list."""
    if not all_ids:
        return []
    placeholders = ",".join("?" * len(all_ids))
    rows = conn.execute(
        f"SELECT id, reactor_type FROM chunks WHERE id IN ({placeholders}) AND is_parent = 0",
        list(all_ids)
    ).fetchall()
    scored = [(cid, REACTOR_BOOST.get(rtype, 0.5)) for cid, rtype in rows]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [cid for cid, _ in scored]


# ── Main query function ─────────────────────────────────────────────────────

def query_papers_v2(
    query: str,
    n_retrieve: int = 100,
    n_rerank: int = 50,
    n_return: int = 10,
    use_reranker: bool = True,
    include_parent: bool = True,
) -> list[dict]:
    """
    Hybrid retrieval pipeline.

    Parameters
    ----------
    query          : natural-language query string
    n_retrieve     : candidates per retriever (vector & BM25)
    n_rerank       : top-N fused results to rerank with cross-encoder
    n_return       : final results returned
    use_reranker   : whether to use cross-encoder reranking
    include_parent : whether to include parent chunk context

    Returns
    -------
    List of dicts sorted by descending score:
      { 'paper': str, 'text': str, 'parent_text': str|None,
        'reactor_type': str, 'score': float, 'vec_rank': int|None,
        'bm25_rank': int|None, 'rerank_score': float|None }
    """
    _load()
    model = _CACHE["model"]
    conn = _CACHE["conn"]

    # ── Embed ────────────────────────────────────────────────────────────
    q_vec = model.encode([query], normalize_embeddings=True)[0]

    # ── Multi-retriever ──────────────────────────────────────────────────
    vec_ranked = _retrieve_vector(q_vec, n_retrieve)
    bm25_ranked = _retrieve_bm25(query, n_retrieve)

    # Build rank lookup for diagnostics
    vec_rank_map = {cid: rank for rank, cid in enumerate(vec_ranked)}
    bm25_rank_map = {cid: rank for rank, cid in enumerate(bm25_ranked)}

    # Metadata-boosted ranking as third signal
    all_candidate_ids = set(vec_ranked) | set(bm25_ranked)
    meta_ranked = _retrieve_metadata_ranked(all_candidate_ids, conn)

    # ── RRF fusion ───────────────────────────────────────────────────────
    rrf_scores = _rrf_fuse([vec_ranked, bm25_ranked, meta_ranked])

    # Sort by RRF score, take top-N for reranking
    fused_ranked = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    candidates_for_rerank = fused_ranked[:n_rerank]

    # ── Fetch chunk texts ────────────────────────────────────────────────
    placeholders = ",".join("?" * len(candidates_for_rerank))
    rows = conn.execute(
        f"""SELECT id, paper, chunk_text, parent_id, reactor_type
            FROM chunks WHERE id IN ({placeholders}) AND is_parent = 0""",
        candidates_for_rerank
    ).fetchall()
    id_to_row = {r[0]: r for r in rows}

    # ── Cross-encoder reranking ──────────────────────────────────────────
    if use_reranker and len(id_to_row) > 0:
        reranker = _load_reranker()
        rerank_pairs = []
        rerank_ids = []
        for cid in candidates_for_rerank:
            if cid in id_to_row:
                rerank_pairs.append((query, id_to_row[cid][2]))  # (query, chunk_text)
                rerank_ids.append(cid)

        if rerank_pairs:
            rerank_scores = reranker.predict(rerank_pairs)
            # Sort by rerank score
            scored = list(zip(rerank_ids, rerank_scores))
            scored.sort(key=lambda x: x[1], reverse=True)
            final_ids = [cid for cid, _ in scored[:n_return]]
            rerank_score_map = dict(scored)
        else:
            final_ids = candidates_for_rerank[:n_return]
            rerank_score_map = {}
    else:
        final_ids = candidates_for_rerank[:n_return]
        rerank_score_map = {}

    # ── Fetch parent chunks if requested ─────────────────────────────────
    parent_texts = {}
    if include_parent:
        parent_ids_needed = set()
        for cid in final_ids:
            if cid in id_to_row:
                pid = id_to_row[cid][3]
                if pid is not None:
                    parent_ids_needed.add(pid)
        if parent_ids_needed:
            pp = ",".join("?" * len(parent_ids_needed))
            prows = conn.execute(
                f"SELECT id, chunk_text FROM chunks WHERE id IN ({pp})",
                list(parent_ids_needed)
            ).fetchall()
            parent_texts = {r[0]: r[1] for r in prows}

    # ── Build results ────────────────────────────────────────────────────
    results = []
    for cid in final_ids:
        if cid not in id_to_row:
            continue
        _, paper, text, parent_id, rtype = id_to_row[cid]
        parent_text = parent_texts.get(parent_id) if include_parent else None

        results.append({
            "paper":        paper,
            "text":         text,
            "parent_text":  parent_text,
            "reactor_type": rtype,
            "score":        round(rrf_scores.get(cid, 0.0), 6),
            "vec_rank":     vec_rank_map.get(cid),
            "bm25_rank":    bm25_rank_map.get(cid),
            "rerank_score": round(float(rerank_score_map[cid]), 4) if cid in rerank_score_map else None,
        })

    return results


# ── Formatting ───────────────────────────────────────────────────────────────

def format_results_v2(
    results: list[dict],
    show_scores: bool = True,
    show_parent: bool = False,
    show_reactor: bool = True,
) -> str:
    """Pretty-print results for Claude to read."""
    lines = []
    for i, r in enumerate(results, 1):
        header = f"[{i}] {r['paper']}"
        if show_reactor:
            header += f"  [{r['reactor_type']}]"
        if show_scores:
            parts = [f"rrf={r['score']:.4f}"]
            if r.get("rerank_score") is not None:
                parts.append(f"rerank={r['rerank_score']:.3f}")
            if r.get("vec_rank") is not None:
                parts.append(f"vec_rank={r['vec_rank']}")
            if r.get("bm25_rank") is not None:
                parts.append(f"bm25_rank={r['bm25_rank']}")
            header += f"  ({', '.join(parts)})"
        lines.append(header)
        lines.append(r["text"])
        if show_parent and r.get("parent_text"):
            lines.append(f"  [Parent context]: {r['parent_text']}")
        lines.append("")
    return "\n".join(lines)


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="Search query string")
    parser.add_argument("--n",          type=int,   default=10)
    parser.add_argument("--retrieve",   type=int,   default=100)
    parser.add_argument("--rerank-n",   type=int,   default=50)
    parser.add_argument("--no-rerank",  action="store_true")
    parser.add_argument("--no-parent",  action="store_true")
    parser.add_argument("--show-parent", action="store_true")
    parser.add_argument("--no-scores",  action="store_true")
    args = parser.parse_args()

    results = query_papers_v2(
        args.query,
        n_retrieve=args.retrieve,
        n_rerank=args.rerank_n,
        n_return=args.n,
        use_reranker=not args.no_rerank,
        include_parent=not args.no_parent,
    )
    print(format_results_v2(
        results,
        show_scores=not args.no_scores,
        show_parent=args.show_parent,
    ))
