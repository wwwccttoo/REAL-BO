"""
build_paper_index.py — Build (or incrementally update) the HNSW paper index.

Usage:
  # Build from scratch (all .txt files in PAPER_DIR):
  python build_paper_index.py build

  # Add a single new paper:
  python build_paper_index.py add --paper "path/to/new_paper.txt"

  # Print index stats:
  python build_paper_index.py stats

Index layout:
  paper_index/
  ├── index.hnsw       ← hnswlib binary graph
  ├── metadata.db      ← SQLite: chunk_id → (paper, text, sent_offset)
  └── config.json      ← model name, W, S, dim, next_id
"""

import os, json, sqlite3, argparse, re
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"   # prevents hnswlib/PyTorch OpenMP clash on macOS

import numpy as np
import nltk
from sentence_transformers import SentenceTransformer
# NOTE: hnswlib is imported lazily inside build/add_paper Phase 2
# to avoid OpenMP conflict with PyTorch on macOS.

# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR   = os.path.join(PROJECT_DIR, "corpus_txt")   # folder with one .txt file per document
INDEX_DIR   = os.path.join(PROJECT_DIR, "paper_index")
INDEX_FILE  = os.path.join(INDEX_DIR, "index.hnsw")
DB_FILE     = os.path.join(INDEX_DIR, "metadata.db")
CFG_FILE    = os.path.join(INDEX_DIR, "config.json")

MODEL_NAME  = "sentence-transformers/all-MiniLM-L6-v2"
DIM         = 384
WINDOW      = 3      # sentences per chunk
STRIDE      = 2      # step between windows
MAX_ELEM    = 200_000  # pre-allocated HNSW capacity (for future growth)
M           = 32     # HNSW edges per node
EF_CONSTR   = 200    # build quality


# ── Sentence splitting ────────────────────────────────────────────────────────

def _ensure_nltk():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)


def split_sentences(text: str) -> list[str]:
    """Clean text and split into sentences."""
    _ensure_nltk()
    # Collapse whitespace / page-break artifacts common in PDF-extracted text
    text = re.sub(r"\s+", " ", text).strip()
    sents = nltk.sent_tokenize(text)
    # Drop very short fragments (headers, page numbers, lone numbers)
    return [s.strip() for s in sents if len(s.split()) >= 5]


def make_chunks(sentences: list[str], window: int, stride: int) -> list[tuple[str, int]]:
    """
    Sliding window over sentences.
    Returns list of (chunk_text, start_sent_index).
    """
    chunks = []
    for i in range(0, max(1, len(sentences) - window + 1), stride):
        chunk = " ".join(sentences[i : i + window])
        chunks.append((chunk, i))
    return chunks


# ── DB helpers ────────────────────────────────────────────────────────────────

def _init_db(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id           INTEGER PRIMARY KEY,
            paper        TEXT NOT NULL,
            chunk_text   TEXT NOT NULL,
            sent_offset  INTEGER NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_paper ON chunks(paper)")
    conn.commit()


def _papers_in_db(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT DISTINCT paper FROM chunks").fetchall()
    return {r[0] for r in rows}


def _insert_chunks(conn: sqlite3.Connection, paper: str,
                   chunks: list[tuple[str, int]], ids: list[int]):
    conn.executemany(
        "INSERT INTO chunks (id, paper, chunk_text, sent_offset) VALUES (?,?,?,?)",
        [(cid, paper, text, offset) for cid, (text, offset) in zip(ids, chunks)]
    )
    conn.commit()


# ── Config helpers ────────────────────────────────────────────────────────────

def _load_cfg() -> dict:
    with open(CFG_FILE) as f:
        return json.load(f)


def _save_cfg(cfg: dict):
    with open(CFG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)


# ── Core build ────────────────────────────────────────────────────────────────

def build():
    """
    Two-phase build to avoid hnswlib/PyTorch OpenMP conflict on macOS:
      Phase 1 — encode all chunks with SentenceTransformer, save to .npy
      Phase 2 — load vectors, build HNSW index (no torch in scope)
    """
    os.makedirs(INDEX_DIR, exist_ok=True)
    VECS_FILE = os.path.join(INDEX_DIR, "_build_vecs.npy")
    META_FILE = os.path.join(INDEX_DIR, "_build_meta.json")

    # ── Phase 1: encode ───────────────────────────────────────────────────
    print(f"[Phase 1] Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    conn = sqlite3.connect(DB_FILE)
    _init_db(conn)

    txt_files = sorted(f for f in os.listdir(PAPER_DIR) if f.endswith(".txt"))
    print(f"[Phase 1] Found {len(txt_files)} papers — chunking & encoding …")

    all_vecs  = []
    all_meta  = []   # list of (fname, chunk_text, sent_offset)
    total_chunks = 0

    for fname in txt_files:
        path  = os.path.join(PAPER_DIR, fname)
        text  = open(path, encoding="utf-8", errors="replace").read()
        sents  = split_sentences(text)
        chunks = make_chunks(sents, WINDOW, STRIDE)
        if not chunks:
            continue

        texts = [c[0] for c in chunks]
        vecs  = model.encode(texts, batch_size=32, show_progress_bar=False,
                             normalize_embeddings=True)
        all_vecs.append(vecs)
        all_meta.extend([(fname, t, off) for (t, off) in chunks])
        total_chunks += len(chunks)
        print(f"  {fname[:60]:<60}  {len(chunks):>4} chunks")

    vecs_np = np.vstack(all_vecs).astype("float32")
    np.save(VECS_FILE, vecs_np)
    with open(META_FILE, "w") as f:
        json.dump(all_meta, f)

    print(f"[Phase 1] Done — {total_chunks} chunks encoded, saved to {VECS_FILE}")

    # ── Phase 2: build HNSW (model deleted, torch no longer active) ───────
    del model, all_vecs
    import gc; gc.collect()
    import hnswlib  # lazy import — must come AFTER torch/ST are gone

    print(f"[Phase 2] Building HNSW index …")
    vecs_np = np.load(VECS_FILE)
    meta    = json.load(open(META_FILE))
    dim     = vecs_np.shape[1]
    n       = len(vecs_np)

    index = hnswlib.Index(space="cosine", dim=dim)
    index.init_index(max_elements=MAX_ELEM, ef_construction=EF_CONSTR, M=M)
    index.set_ef(100)
    index.add_items(vecs_np, list(range(n)))
    index.save_index(INDEX_FILE)

    ids = list(range(n))
    conn.executemany(
        "INSERT INTO chunks (id, paper, chunk_text, sent_offset) VALUES (?,?,?,?)",
        [(i, m[0], m[1], m[2]) for i, m in zip(ids, meta)]
    )
    conn.commit()
    conn.close()

    _save_cfg({"model": MODEL_NAME, "dim": dim, "window": WINDOW,
               "stride": STRIDE, "next_id": n})

    # Clean up temp files
    os.remove(VECS_FILE)
    os.remove(META_FILE)

    print(f"[Phase 2] Done — index built with {n} vectors")
    print(f"  Saved → {INDEX_DIR}")


# ── Incremental add ───────────────────────────────────────────────────────────

def add_paper(paper_path: str):
    """Add a single new .txt file to an existing index (two-phase, same as build)."""
    if not os.path.exists(CFG_FILE):
        raise RuntimeError("Index not built yet. Run: python build_paper_index.py build")

    cfg   = _load_cfg()
    fname = os.path.basename(paper_path)

    conn = sqlite3.connect(DB_FILE)
    _init_db(conn)
    if fname in _papers_in_db(conn):
        print(f"[Index] '{fname}' already indexed — skipping.")
        conn.close()
        return

    text   = open(paper_path, encoding="utf-8", errors="replace").read()
    sents  = split_sentences(text)
    chunks = make_chunks(sents, cfg["window"], cfg["stride"])
    if not chunks:
        print(f"[Index] No usable sentences found in '{fname}'.")
        conn.close()
        return

    # Phase 1: encode (torch active)
    print(f"[Phase 1] Encoding '{fname}' …")
    model  = SentenceTransformer(cfg["model"])
    texts  = [c[0] for c in chunks]
    vecs   = model.encode(texts, batch_size=32, show_progress_bar=False,
                          normalize_embeddings=True).astype("float32")
    del model
    import gc; gc.collect()

    # Phase 2: add to HNSW (torch gone)
    import hnswlib  # lazy import — must come AFTER torch/ST are gone
    next_id = cfg["next_id"]
    ids     = list(range(next_id, next_id + len(chunks)))

    index = hnswlib.Index(space="cosine", dim=cfg["dim"])
    index.load_index(INDEX_FILE, max_elements=MAX_ELEM)
    index.set_ef(100)
    index.add_items(vecs, ids)
    index.save_index(INDEX_FILE)

    _insert_chunks(conn, fname, chunks, ids)
    cfg["next_id"] += len(chunks)
    _save_cfg(cfg)
    conn.close()

    print(f"[Index] Added '{fname}' — {len(chunks)} new chunks "
          f"(index total: {cfg['next_id']})")


# ── Stats ─────────────────────────────────────────────────────────────────────

def stats():
    cfg  = _load_cfg()
    conn = sqlite3.connect(DB_FILE)
    n_papers = conn.execute("SELECT COUNT(DISTINCT paper) FROM chunks").fetchone()[0]
    n_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    conn.close()
    print(f"Model   : {cfg['model']}")
    print(f"Window  : {cfg['window']} sentences, stride {cfg['stride']}")
    print(f"Papers  : {n_papers}")
    print(f"Chunks  : {n_chunks}")
    print(f"Next ID : {cfg['next_id']}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["build", "add", "stats"])
    parser.add_argument("--paper", default=None, help="Path to .txt file (for 'add')")
    args = parser.parse_args()

    if args.cmd == "build":
        build()
    elif args.cmd == "add":
        if not args.paper:
            parser.error("'add' requires --paper PATH")
        add_paper(args.paper)
    elif args.cmd == "stats":
        stats()
