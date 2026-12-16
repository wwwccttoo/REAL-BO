"""
query_paper_index.py — Semantic + keyword hybrid search over the HNSW paper index.

Data flow:
  query string
      → SentenceTransformer embed (all-MiniLM-L6-v2, 384-dim)
      → hnswlib knn_query on paper_index/index.hnsw  (13,927 chunks, 127 documents)
      → fetch chunk texts from paper_index/metadata.db (SQLite)
      → BM25-lite keyword re-rank (numbers/units get 2× weight)
      → return top-K results  (~1,200 tokens)

Usage (from Python inside conda run -n GPT_AL_grep):
    from query_paper_index import query_papers, format_results
    results = query_papers("NOx energy efficiency plasma discharge", n_return=10)
    print(format_results(results))

Usage (CLI):
    python query_paper_index.py "electrode gap energy efficiency" --n 10
"""

import os, json, re, math, sqlite3, argparse
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"   # prevents hnswlib/PyTorch OpenMP clash

import numpy as np
import hnswlib
from sentence_transformers import SentenceTransformer

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_DIR   = os.path.join(PROJECT_DIR, "paper_index")
INDEX_FILE  = os.path.join(INDEX_DIR, "index.hnsw")
DB_FILE     = os.path.join(INDEX_DIR, "metadata.db")
CFG_FILE    = os.path.join(INDEX_DIR, "config.json")

# ── Module-level cache (avoid reloading per call) ─────────────────────────────
_CACHE: dict = {}

STOPWORDS = {
    "the","a","an","of","in","to","and","or","is","are","was","were",
    "for","with","that","this","it","as","at","by","on","be","has",
    "from","not","we","our","their","they","which","can","may","also",
    "been","have","had","but","so","than","more","these","those","into",
    "its","about","such","when","all","both","would","could","should",
    "effect","effects","using","used","shows","show","found","results",
}


def _load():
    """Load model, index, db connection into module cache (once)."""
    if _CACHE:
        return
    cfg = json.load(open(CFG_FILE))
    _CACHE["cfg"]   = cfg
    _CACHE["model"] = SentenceTransformer(cfg["model"])
    idx = hnswlib.Index(space="cosine", dim=cfg["dim"])
    idx.load_index(INDEX_FILE, max_elements=200_000)
    idx.set_ef(200)   # generous ef for high recall
    _CACHE["index"] = idx
    _CACHE["conn"]  = sqlite3.connect(DB_FILE, check_same_thread=False)


# ── Keyword scorer (BM25-lite) ────────────────────────────────────────────────

# Units and numbers get a 2× weight boost in keyword matching
_UNIT_RE = re.compile(
    r"\b(\d+\.?\d*)\s*(mA|mj|MJ|tN|mm|slm|SLM|%|kW|W|kJ|eV|L/min|mol|ppm|mg)\b",
    re.IGNORECASE,
)


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def _keyword_score(query_tokens: list[str], chunk_text: str) -> float:
    """
    BM25-lite: normalised TF with extra weight for numeric/unit tokens.
    Returns a score in [0, 1].
    """
    chunk_lower  = chunk_text.lower()
    chunk_tokens = _tokenize(chunk_text)
    if not chunk_tokens:
        return 0.0

    # Build weighted TF
    score = 0.0
    for qt in query_tokens:
        tf = chunk_lower.count(qt) / len(chunk_tokens)
        # Boost numeric tokens (digits, units)
        weight = 2.0 if re.fullmatch(r"\d+\.?\d*", qt) else 1.0
        score += weight * tf

    # Extra boost if any "value unit" pair from query appears verbatim in chunk
    for m in _UNIT_RE.finditer(chunk_text):
        combined = m.group(0).lower()
        if any(qt in combined for qt in query_tokens):
            score += 0.5

    # Normalise to ~[0, 1]
    return math.tanh(score * 5)


# ── Main query function ───────────────────────────────────────────────────────

def query_papers(
    query: str,
    n_retrieve: int = 100,
    n_return:   int = 10,
    alpha:      float = 0.6,   # weight on vector score vs keyword score
) -> list[dict]:
    """
    Hybrid semantic + keyword search.

    Parameters
    ----------
    query      : natural-language query string
    n_retrieve : candidates pulled from HNSW (vector stage)
    n_return   : final results returned after re-ranking
    alpha      : blend weight; 1.0 = pure vector, 0.0 = pure keyword

    Returns
    -------
    List of dicts sorted by descending hybrid score:
      { 'paper': str, 'text': str, 'vec_score': float,
        'kw_score': float, 'score': float }
    """
    _load()
    model: SentenceTransformer = _CACHE["model"]
    index: hnswlib.Index        = _CACHE["index"]
    conn:  sqlite3.Connection   = _CACHE["conn"]

    # --- Vector stage ---
    q_vec = model.encode([query], normalize_embeddings=True)[0]
    k     = min(n_retrieve, index.get_current_count())
    ids, distances = index.knn_query(q_vec, k=k)
    ids, distances = ids[0], distances[0]
    # hnswlib cosine distance = 1 - cosine_similarity → convert to similarity
    vec_scores = 1.0 - distances

    # --- Fetch chunk texts from SQLite ---
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT id, paper, chunk_text FROM chunks WHERE id IN ({placeholders})",
        ids.tolist()
    ).fetchall()
    id_to_row = {r[0]: r for r in rows}

    # --- Keyword stage + hybrid blend ---
    query_tokens = _tokenize(query)
    results = []
    for cid, vec_sc in zip(ids, vec_scores):
        if cid not in id_to_row:
            continue
        _, paper, text = id_to_row[cid]
        kw_sc    = _keyword_score(query_tokens, text)
        hybrid   = alpha * float(vec_sc) + (1 - alpha) * kw_sc
        results.append({
            "paper":     paper,
            "text":      text,
            "vec_score": round(float(vec_sc), 4),
            "kw_score":  round(kw_sc, 4),
            "score":     round(hybrid, 4),
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:n_return]


def format_results(results: list[dict], show_scores: bool = True) -> str:
    """Pretty-print results for Claude to read."""
    lines = []
    for i, r in enumerate(results, 1):
        header = f"[{i}] {r['paper']}"
        if show_scores:
            header += f"  (score={r['score']:.3f}  vec={r['vec_score']:.3f}  kw={r['kw_score']:.3f})"
        lines.append(header)
        lines.append(r["text"])
        lines.append("")
    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="Search query string")
    parser.add_argument("--n",          type=int,   default=10,  help="Results to return")
    parser.add_argument("--retrieve",   type=int,   default=100, help="HNSW candidates")
    parser.add_argument("--alpha",      type=float, default=0.6, help="Vector weight")
    parser.add_argument("--no-scores",  action="store_true")
    args = parser.parse_args()

    results = query_papers(args.query, n_retrieve=args.retrieve,
                           n_return=args.n, alpha=args.alpha)
    print(format_results(results, show_scores=not args.no_scores))
