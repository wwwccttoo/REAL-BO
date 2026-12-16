"""
build_paper_index_v2.py — Build the V2 paper index with upgraded features.

Differences from V1:
  - Embedding: all-mpnet-base-v2 (768-dim) instead of all-MiniLM-L6-v2 (384-dim)
  - Multi-granularity: child chunks (W=3) + parent chunks (W=8) stored together
  - Metadata: reactor_type column for soft-boosting at query time
  - Proper BM25 corpus stored in a pickle for fast keyword search
  - Full-text search via rank_bm25 (replaces hand-rolled BM25-lite)

Index layout:
  paper_index_v2/
  ├── index.hnsw           ← hnswlib binary graph (768-dim, child chunks only)
  ├── metadata.db          ← SQLite: chunk_id → (paper, text, sent_offset,
  │                           parent_id, is_parent, reactor_type)
  ├── bm25_corpus.pkl      ← tokenised corpus for rank_bm25
  └── config.json          ← model name, dims, window sizes, next_id

Usage:
  # Full build:
  python build_paper_index_v2.py build

  # Add one paper:
  python build_paper_index_v2.py add --paper "path/to/new_paper.txt"

  # Auto-tag reactor_type using filename heuristics:
  python build_paper_index_v2.py tag

  # Print stats:
  python build_paper_index_v2.py stats
"""

import os, json, sqlite3, argparse, re, pickle, hashlib
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import nltk
from sentence_transformers import SentenceTransformer

# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR   = os.path.join(PROJECT_DIR, "corpus_txt")   # folder with one .txt file per document
INDEX_DIR   = os.path.join(PROJECT_DIR, "paper_index_v2")
INDEX_FILE  = os.path.join(INDEX_DIR, "index.hnsw")
DB_FILE     = os.path.join(INDEX_DIR, "metadata.db")
CFG_FILE    = os.path.join(INDEX_DIR, "config.json")
BM25_FILE   = os.path.join(INDEX_DIR, "bm25_corpus.pkl")

MODEL_NAME  = "sentence-transformers/all-mpnet-base-v2"
DIM         = 768

# Child chunks (indexed in HNSW — used for precise retrieval)
CHILD_WINDOW  = 3
CHILD_STRIDE  = 2

# Parent chunks (stored in DB — returned for context after child match)
PARENT_WINDOW = 8
PARENT_STRIDE = 6

MAX_ELEM    = 200_000
M           = 32
EF_CONSTR   = 200

# ── Reactor type heuristics ──────────────────────────────────────────────────

REACTOR_PATTERNS = {
    "glow":    re.compile(r"glow|pin.to.pin|DC.discharge|DC.plasma|direct.current", re.I),
    "DBD":     re.compile(r"DBD|dielectric.barrier|barrier.discharge|silent.discharge", re.I),
    "arc":     re.compile(r"gliding.arc|arc.discharge|rotating.arc|thermal.arc|non.thermal.arc", re.I),
    "corona":  re.compile(r"corona|streamer|point.to.plane", re.I),
    "spark":   re.compile(r"spark|pulsed.discharge|nanosecond.pulse", re.I),
    "jet":     re.compile(r"plasma.jet|APPJ|atmospheric.pressure.jet", re.I),
    "MW":      re.compile(r"microwave|MW.discharge|microwave.plasma", re.I),
    "RF":      re.compile(r"radio.frequency|RF.discharge|ICP|capacitively.coupled", re.I),
    "review":  re.compile(r"review|survey|overview|historical|progress|perspective|comparison", re.I),
}


def guess_reactor_type(filename: str, text_head: str = "") -> str:
    """Guess reactor type from filename + first 500 chars of text."""
    combined = filename + " " + text_head[:500]
    scores = {}
    for rtype, pat in REACTOR_PATTERNS.items():
        hits = len(pat.findall(combined))
        if hits > 0:
            scores[rtype] = hits
    if not scores:
        return "other"
    return max(scores, key=scores.get)


# ── Sentence splitting (same as V1) ─────────────────────────────────────────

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
    _ensure_nltk()
    text = re.sub(r"\s+", " ", text).strip()
    sents = nltk.sent_tokenize(text)
    return [s.strip() for s in sents if len(s.split()) >= 5]


def make_chunks(sentences: list[str], window: int, stride: int) -> list[tuple[str, int]]:
    chunks = []
    for i in range(0, max(1, len(sentences) - window + 1), stride):
        chunk = " ".join(sentences[i : i + window])
        chunks.append((chunk, i))
    return chunks


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ── DB helpers ───────────────────────────────────────────────────────────────

def _init_db(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id            INTEGER PRIMARY KEY,
            paper         TEXT NOT NULL,
            chunk_text    TEXT NOT NULL,
            sent_offset   INTEGER NOT NULL,
            parent_id     INTEGER,
            is_parent     INTEGER DEFAULT 0,
            reactor_type  TEXT DEFAULT 'other',
            content_hash  TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_paper ON chunks(paper)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_parent ON chunks(parent_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_reactor ON chunks(reactor_type)")
    conn.commit()


def _papers_in_db(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT DISTINCT paper FROM chunks").fetchall()
    return {r[0] for r in rows}


# ── BM25 corpus builder ─────────────────────────────────────────────────────

_STOPWORDS = {
    "the","a","an","of","in","to","and","or","is","are","was","were",
    "for","with","that","this","it","as","at","by","on","be","has",
    "from","not","we","our","their","they","which","can","may","also",
    "been","have","had","but","so","than","more","these","those","into",
    "its","about","such","when","all","both","would","could","should",
    "effect","effects","using","used","shows","show","found","results",
}


def _tokenize_bm25(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def rebuild_bm25_corpus(conn: sqlite3.Connection):
    """Build BM25 corpus from all child chunks and save to pickle."""
    from rank_bm25 import BM25Okapi

    rows = conn.execute(
        "SELECT id, chunk_text FROM chunks WHERE is_parent = 0 ORDER BY id"
    ).fetchall()

    ids = [r[0] for r in rows]
    corpus = [_tokenize_bm25(r[1]) for r in rows]

    bm25 = BM25Okapi(corpus)

    with open(BM25_FILE, "wb") as f:
        pickle.dump({"ids": ids, "bm25": bm25}, f)

    print(f"  BM25 corpus built: {len(ids)} documents → {BM25_FILE}")


# ── Core build ───────────────────────────────────────────────────────────────

def build():
    os.makedirs(INDEX_DIR, exist_ok=True)
    VECS_FILE = os.path.join(INDEX_DIR, "_build_vecs.npy")
    META_FILE = os.path.join(INDEX_DIR, "_build_meta.json")

    # ── Phase 1: encode ──────────────────────────────────────────────────
    print(f"[Phase 1] Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    conn = sqlite3.connect(DB_FILE)
    # Fresh build — drop old data if any
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.commit()
    _init_db(conn)

    txt_files = sorted(f for f in os.listdir(PAPER_DIR) if f.endswith(".txt"))
    print(f"[Phase 1] Found {len(txt_files)} papers — chunking & encoding …")

    all_child_vecs = []
    all_child_meta = []     # (fname, text, offset, parent_db_id, reactor_type)
    all_parent_rows = []    # (db_id, fname, text, offset, reactor_type)

    next_id = 0  # global ID counter for both parents and children

    for fname in txt_files:
        path = os.path.join(PAPER_DIR, fname)
        text = open(path, encoding="utf-8", errors="replace").read()
        sents = split_sentences(text)
        if not sents:
            continue

        rtype = guess_reactor_type(fname, text)
        chash = content_hash(text)

        # Parent chunks (not embedded, stored for context retrieval)
        parents = make_chunks(sents, PARENT_WINDOW, PARENT_STRIDE)
        parent_ids = list(range(next_id, next_id + len(parents)))
        for pid, (ptxt, poff) in zip(parent_ids, parents):
            all_parent_rows.append((pid, fname, ptxt, poff, rtype, chash))
        next_id += len(parents)

        # Child chunks (embedded + indexed)
        children = make_chunks(sents, CHILD_WINDOW, CHILD_STRIDE)
        child_texts = [c[0] for c in children]
        child_vecs = model.encode(child_texts, batch_size=32,
                                  show_progress_bar=False,
                                  normalize_embeddings=True)
        all_child_vecs.append(child_vecs)

        # Map each child to its best-matching parent
        for ctxt, coff in children:
            # Find parent whose sentence range best covers this child
            best_parent = parent_ids[0]
            for pid, (_, poff) in zip(parent_ids, parents):
                if poff <= coff < poff + PARENT_WINDOW:
                    best_parent = pid
                    break
            all_child_meta.append((next_id, fname, ctxt, coff,
                                   best_parent, rtype, chash))
            next_id += 1

        n_c = len(children)
        n_p = len(parents)
        print(f"  {fname[:55]:<55}  {n_c:>4} child  {n_p:>3} parent  [{rtype}]")

    # Save vectors for Phase 2
    vecs_np = np.vstack(all_child_vecs).astype("float32")
    np.save(VECS_FILE, vecs_np)
    with open(META_FILE, "w") as f:
        json.dump({"children": all_child_meta, "parents": all_parent_rows}, f)

    n_children = len(all_child_meta)
    n_parents = len(all_parent_rows)
    print(f"[Phase 1] Done — {n_children} child + {n_parents} parent chunks")

    # ── Phase 2: build HNSW ──────────────────────────────────────────────
    del model, all_child_vecs
    import gc; gc.collect()
    import hnswlib

    print(f"[Phase 2] Building HNSW index …")
    vecs_np = np.load(VECS_FILE)
    meta = json.load(open(META_FILE))

    children = meta["children"]
    parents = meta["parents"]
    dim = vecs_np.shape[1]

    # Only child chunks go into HNSW
    child_ids = [c[0] for c in children]

    index = hnswlib.Index(space="cosine", dim=dim)
    index.init_index(max_elements=MAX_ELEM, ef_construction=EF_CONSTR, M=M)
    index.set_ef(100)
    index.add_items(vecs_np, child_ids)
    index.save_index(INDEX_FILE)

    # Insert parents into DB
    conn.executemany(
        """INSERT INTO chunks (id, paper, chunk_text, sent_offset,
           parent_id, is_parent, reactor_type, content_hash)
           VALUES (?,?,?,?,NULL,1,?,?)""",
        [(pid, fname, ptxt, poff, rtype, chash)
         for pid, fname, ptxt, poff, rtype, chash in parents]
    )

    # Insert children into DB
    conn.executemany(
        """INSERT INTO chunks (id, paper, chunk_text, sent_offset,
           parent_id, is_parent, reactor_type, content_hash)
           VALUES (?,?,?,?,?,0,?,?)""",
        [(cid, fname, ctxt, coff, parent_id, rtype, chash)
         for cid, fname, ctxt, coff, parent_id, rtype, chash in children]
    )
    conn.commit()

    _save_cfg({"model": MODEL_NAME, "dim": dim,
               "child_window": CHILD_WINDOW, "child_stride": CHILD_STRIDE,
               "parent_window": PARENT_WINDOW, "parent_stride": PARENT_STRIDE,
               "next_id": next_id, "n_children": n_children,
               "n_parents": n_parents})

    # Build BM25 corpus
    rebuild_bm25_corpus(conn)

    conn.close()

    # Clean up temp files
    os.remove(VECS_FILE)
    os.remove(META_FILE)

    print(f"[Phase 2] Done — HNSW with {n_children} child vectors (dim={dim})")
    print(f"  Parents: {n_parents}, Children: {n_children}")
    print(f"  Saved → {INDEX_DIR}")


# ── Incremental add ─────────────────────────────────────────────────────────

def add_paper(paper_path: str):
    if not os.path.exists(CFG_FILE):
        raise RuntimeError("Index not built yet. Run: python build_paper_index_v2.py build")

    cfg = _load_cfg()
    fname = os.path.basename(paper_path)
    text = open(paper_path, encoding="utf-8", errors="replace").read()
    chash = content_hash(text)

    conn = sqlite3.connect(DB_FILE)
    _init_db(conn)

    # Check if same content already indexed
    existing = conn.execute(
        "SELECT content_hash FROM chunks WHERE paper = ? LIMIT 1", (fname,)
    ).fetchone()
    if existing:
        if existing[0] == chash:
            print(f"[Index] '{fname}' unchanged — skipping.")
            conn.close()
            return
        else:
            # Content changed — remove old chunks and re-index
            print(f"[Index] '{fname}' content changed — removing old chunks …")
            conn.execute("DELETE FROM chunks WHERE paper = ?", (fname,))
            conn.commit()

    sents = split_sentences(text)
    if not sents:
        print(f"[Index] No usable sentences in '{fname}'.")
        conn.close()
        return

    rtype = guess_reactor_type(fname, text)
    next_id = cfg["next_id"]

    # Phase 1: encode children
    print(f"[Phase 1] Encoding '{fname}' …")
    model = SentenceTransformer(cfg["model"])

    parents = make_chunks(sents, cfg["parent_window"], cfg["parent_stride"])
    parent_ids = list(range(next_id, next_id + len(parents)))
    next_id += len(parents)

    children = make_chunks(sents, cfg["child_window"], cfg["child_stride"])
    child_texts = [c[0] for c in children]
    child_vecs = model.encode(child_texts, batch_size=32,
                              show_progress_bar=False,
                              normalize_embeddings=True).astype("float32")
    del model
    import gc; gc.collect()

    # Map children to parents
    child_rows = []
    child_ids_list = []
    for ctxt, coff in children:
        best_parent = parent_ids[0]
        for pid, (_, poff) in zip(parent_ids, parents):
            if poff <= coff < poff + cfg["parent_window"]:
                best_parent = pid
                break
        child_rows.append((next_id, fname, ctxt, coff, best_parent, rtype, chash))
        child_ids_list.append(next_id)
        next_id += 1

    # Phase 2: add to HNSW
    import hnswlib
    index = hnswlib.Index(space="cosine", dim=cfg["dim"])
    index.load_index(INDEX_FILE, max_elements=MAX_ELEM)
    index.set_ef(100)
    index.add_items(child_vecs, child_ids_list)
    index.save_index(INDEX_FILE)

    # Insert into DB
    for pid, (ptxt, poff) in zip(parent_ids, parents):
        conn.execute(
            """INSERT INTO chunks (id, paper, chunk_text, sent_offset,
               parent_id, is_parent, reactor_type, content_hash)
               VALUES (?,?,?,?,NULL,1,?,?)""",
            (pid, fname, ptxt, poff, rtype, chash)
        )
    conn.executemany(
        """INSERT INTO chunks (id, paper, chunk_text, sent_offset,
           parent_id, is_parent, reactor_type, content_hash)
           VALUES (?,?,?,?,?,0,?,?)""",
        child_rows
    )
    conn.commit()

    cfg["next_id"] = next_id
    cfg["n_children"] = cfg.get("n_children", 0) + len(children)
    cfg["n_parents"] = cfg.get("n_parents", 0) + len(parents)
    _save_cfg(cfg)

    # Rebuild BM25 corpus
    rebuild_bm25_corpus(conn)
    conn.close()

    print(f"[Index] Added '{fname}' — {len(children)} child + {len(parents)} parent chunks [{rtype}]")


# ── Tag reactor types ────────────────────────────────────────────────────────

def tag_reactor_types():
    conn = sqlite3.connect(DB_FILE)
    papers = conn.execute("SELECT DISTINCT paper FROM chunks").fetchall()

    for (fname,) in papers:
        path = os.path.join(PAPER_DIR, fname)
        if os.path.exists(path):
            text = open(path, encoding="utf-8", errors="replace").read()
        else:
            text = ""
        rtype = guess_reactor_type(fname, text)
        conn.execute("UPDATE chunks SET reactor_type = ? WHERE paper = ?",
                     (rtype, fname))
        print(f"  {fname[:60]:<60}  → {rtype}")

    conn.commit()
    conn.close()
    print("Done tagging.")


# ── Config helpers ───────────────────────────────────────────────────────────

def _load_cfg() -> dict:
    with open(CFG_FILE) as f:
        return json.load(f)

def _save_cfg(cfg: dict):
    with open(CFG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)


# ── Stats ────────────────────────────────────────────────────────────────────

def stats():
    cfg = _load_cfg()
    conn = sqlite3.connect(DB_FILE)

    n_papers   = conn.execute("SELECT COUNT(DISTINCT paper) FROM chunks").fetchone()[0]
    n_children = conn.execute("SELECT COUNT(*) FROM chunks WHERE is_parent = 0").fetchone()[0]
    n_parents  = conn.execute("SELECT COUNT(*) FROM chunks WHERE is_parent = 1").fetchone()[0]

    print(f"Model         : {cfg['model']}")
    print(f"Dimensions    : {cfg['dim']}")
    print(f"Child window  : {cfg['child_window']} sentences, stride {cfg['child_stride']}")
    print(f"Parent window : {cfg['parent_window']} sentences, stride {cfg['parent_stride']}")
    print(f"Papers        : {n_papers}")
    print(f"Child chunks  : {n_children}  (indexed in HNSW)")
    print(f"Parent chunks : {n_parents}  (stored for context)")
    print(f"Next ID       : {cfg['next_id']}")

    # Reactor type breakdown
    print(f"\nReactor type breakdown:")
    rows = conn.execute(
        "SELECT reactor_type, COUNT(DISTINCT paper) FROM chunks GROUP BY reactor_type ORDER BY COUNT(DISTINCT paper) DESC"
    ).fetchall()
    for rtype, count in rows:
        print(f"  {rtype:<12} {count:>3} papers")

    conn.close()


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["build", "add", "tag", "stats"])
    parser.add_argument("--paper", default=None)
    args = parser.parse_args()

    if args.cmd == "build":
        build()
    elif args.cmd == "add":
        if not args.paper:
            parser.error("'add' requires --paper PATH")
        add_paper(args.paper)
    elif args.cmd == "tag":
        tag_reactor_types()
    elif args.cmd == "stats":
        stats()
