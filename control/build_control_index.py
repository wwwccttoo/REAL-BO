"""
Build HNSW + BM25 paper index for PID/control papers.
Mirrors structure of build_paper_index_v2.py (parent-child chunks, RRF query).

Usage:
  python build_control_index.py build
  python build_control_index.py stats
"""

import os, json, sqlite3, argparse, re, pickle, hashlib
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import nltk
from sentence_transformers import SentenceTransformer

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR   = os.path.join(PROJECT_DIR, "paper_collection", "texts")
INDEX_DIR   = os.path.join(PROJECT_DIR, os.environ.get("CTRL_INDEX_DIR", "control_paper_index"))
INDEX_FILE  = os.path.join(INDEX_DIR, "index.hnsw")
DB_FILE     = os.path.join(INDEX_DIR, "metadata.db")
CFG_FILE    = os.path.join(INDEX_DIR, "config.json")
BM25_FILE   = os.path.join(INDEX_DIR, "bm25_corpus.pkl")

MODEL_NAME  = "sentence-transformers/all-mpnet-base-v2"
DIM         = 768

CHILD_WINDOW  = 3
CHILD_STRIDE  = 2
PARENT_WINDOW = 8
PARENT_STRIDE = 6

MAX_ELEM    = 500_000
M           = 32
EF_CONSTR   = 200

def _ensure_nltk():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)

def split_sentences(text):
    _ensure_nltk()
    text = re.sub(r"\s+", " ", text).strip()
    sents = nltk.sent_tokenize(text)
    return [s.strip() for s in sents if len(s.split()) >= 5]

def make_chunks(sentences, window, stride):
    chunks = []
    for i in range(0, max(1, len(sentences) - window + 1), stride):
        chunk = " ".join(sentences[i : i + window])
        chunks.append((chunk, i))
    return chunks

def content_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def _init_db(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id            INTEGER PRIMARY KEY,
            paper         TEXT NOT NULL,
            chunk_text    TEXT NOT NULL,
            sent_offset   INTEGER NOT NULL,
            parent_id     INTEGER,
            is_parent     INTEGER DEFAULT 0,
            content_hash  TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_paper ON chunks(paper)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_parent ON chunks(parent_id)")
    conn.commit()

_STOPWORDS = {
    "the","a","an","of","in","to","and","or","is","are","was","were",
    "for","with","that","this","it","as","at","by","on","be","has",
    "from","not","we","our","their","they","which","can","may","also",
    "been","have","had","but","so","than","more","these","those","into",
    "its","about","such","when","all","both","would","could","should",
    "effect","effects","using","used","shows","show","found","results",
}

def _tokenize_bm25(text):
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]

def rebuild_bm25_corpus(conn):
    from rank_bm25 import BM25Okapi
    rows = conn.execute(
        "SELECT id, chunk_text FROM chunks WHERE is_parent = 0 ORDER BY id"
    ).fetchall()
    ids = [r[0] for r in rows]
    corpus = [_tokenize_bm25(r[1]) for r in rows]
    bm25 = BM25Okapi(corpus)
    with open(BM25_FILE, "wb") as f:
        pickle.dump({"ids": ids, "bm25": bm25}, f)
    print(f"  BM25 corpus built: {len(ids)} documents")

def build():
    os.makedirs(INDEX_DIR, exist_ok=True)

    print(f"[Phase 1] Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    conn = sqlite3.connect(DB_FILE)
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.commit()
    _init_db(conn)

    txt_files = sorted(f for f in os.listdir(PAPER_DIR) if f.endswith(".txt"))
    print(f"[Phase 1] Found {len(txt_files)} papers")

    all_child_vecs = []
    all_child_meta = []
    all_parent_rows = []
    next_id = 0

    for fname in txt_files:
        path = os.path.join(PAPER_DIR, fname)
        text = open(path, encoding="utf-8", errors="replace").read()
        sents = split_sentences(text)
        if len(sents) < 3:
            print(f"  SKIP (too short): {fname}")
            continue

        chash = content_hash(text)

        parents = make_chunks(sents, PARENT_WINDOW, PARENT_STRIDE)
        parent_ids = list(range(next_id, next_id + len(parents)))
        for pid, (ptxt, poff) in zip(parent_ids, parents):
            all_parent_rows.append((pid, fname, ptxt, poff, chash))
        next_id += len(parents)

        children = make_chunks(sents, CHILD_WINDOW, CHILD_STRIDE)
        child_texts = [c[0] for c in children]
        child_vecs = model.encode(child_texts, batch_size=32,
                                  show_progress_bar=False,
                                  normalize_embeddings=True)
        all_child_vecs.append(child_vecs)

        for ctxt, coff in children:
            best_parent = parent_ids[0]
            for pid, (_, poff) in zip(parent_ids, parents):
                if poff <= coff < poff + PARENT_WINDOW:
                    best_parent = pid
                    break
            all_child_meta.append((next_id, fname, ctxt, coff, best_parent, chash))
            next_id += 1

        print(f"  {fname[:55]:<55}  {len(children):>4} child  {len(parents):>3} parent")

    # Insert parents
    for pid, fname, ptxt, poff, chash in all_parent_rows:
        conn.execute(
            "INSERT INTO chunks (id, paper, chunk_text, sent_offset, is_parent, content_hash) VALUES (?,?,?,?,1,?)",
            (pid, fname, ptxt, poff, chash))

    # Insert children
    for cid, fname, ctxt, coff, parent_id, chash in all_child_meta:
        conn.execute(
            "INSERT INTO chunks (id, paper, chunk_text, sent_offset, parent_id, is_parent, content_hash) VALUES (?,?,?,?,?,0,?)",
            (cid, fname, ctxt, coff, parent_id, chash))
    conn.commit()

    n_children = len(all_child_meta)
    n_parents = len(all_parent_rows)
    print(f"[Phase 1] Done — {n_children} child + {n_parents} parent chunks from {len(txt_files)} papers")

    # Phase 2: HNSW
    vecs_np = np.vstack(all_child_vecs).astype("float32")
    child_ids = np.array([m[0] for m in all_child_meta])

    del model, all_child_vecs
    import gc; gc.collect()
    import hnswlib

    print(f"[Phase 2] Building HNSW index ({n_children} vectors, {DIM}d)")
    index = hnswlib.Index(space="cosine", dim=DIM)
    index.init_index(max_elements=max(MAX_ELEM, n_children + 1000), M=M, ef_construction=EF_CONSTR)
    index.add_items(vecs_np, child_ids)
    index.save_index(INDEX_FILE)
    print(f"  HNSW saved: {INDEX_FILE}")

    # Phase 3: BM25
    print("[Phase 3] Building BM25 corpus")
    rebuild_bm25_corpus(conn)

    # Save config
    cfg = {
        "model": MODEL_NAME, "dim": DIM,
        "child_window": CHILD_WINDOW, "child_stride": CHILD_STRIDE,
        "parent_window": PARENT_WINDOW, "parent_stride": PARENT_STRIDE,
        "n_children": n_children, "n_parents": n_parents,
        "n_papers": len(txt_files),
    }
    with open(CFG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)

    conn.close()
    print(f"\nDone! Index at {INDEX_DIR}")
    print(f"  {n_children} child chunks + {n_parents} parent chunks from {len(txt_files)} papers")

def stats():
    if not os.path.exists(CFG_FILE):
        print("No index found.")
        return
    cfg = json.loads(open(CFG_FILE).read())
    print(f"Papers: {cfg['n_papers']}")
    print(f"Child chunks: {cfg['n_children']}")
    print(f"Parent chunks: {cfg['n_parents']}")
    print(f"Model: {cfg['model']}")
    print(f"Dim: {cfg['dim']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["build", "stats"])
    args = parser.parse_args()
    if args.cmd == "build":
        build()
    elif args.cmd == "stats":
        stats()
