"""
build_cavity_index_v2.py -- Build the V2 HR-RRF paper index for the cavity case study.

Forked from build_paper_index_v2.py (plasma V2). Inputs:
  - one .txt file per document in the corpus folder

V2 upgrades over V1 (paper_index_cavity):
  - Embedding: all-mpnet-base-v2 (768-dim) instead of all-MiniLM-L6-v2 (384-dim)
  - Multi-granularity: child chunks (W=3, S=2) + parent chunks (W=8, S=6)
  - BM25 corpus via rank_bm25 (replaces hand-rolled BM25-lite at query time)
  - Parent-chunk expansion (small-to-big retrieval)
  - Paper topic tagging for soft-boost at query time
  - content_hash for incremental update dedup

Index layout:
  paper_index_cavity_v2/
  +-- index.hnsw           <- hnswlib binary graph (768-dim, child chunks only)
  +-- metadata.db          <- SQLite: chunk_id -> (paper, text, sent_offset,
  |                           parent_id, is_parent, paper_topic)
  +-- bm25_corpus.pkl      <- tokenised corpus for rank_bm25
  +-- config.json          <- model name, dims, window sizes, next_id

Usage:
  python build_cavity_index_v2.py build
  python build_cavity_index_v2.py add --paper "path/to/new_paper.txt"
  python build_cavity_index_v2.py tag
  python build_cavity_index_v2.py stats
"""

import os, json, sys, sqlite3, argparse, re, pickle, hashlib
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

def _print(msg: str):
    """Print with immediate flush for visibility in piped/redirected output."""
    print(msg)
    sys.stdout.flush()

import numpy as np
import nltk
from sentence_transformers import SentenceTransformer

# -- Config -------------------------------------------------------------------
HERE        = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)  # GPT_AL_Plasma root
PAPER_DIR   = os.path.join(PROJECT_DIR, "CodeBase", "REALBO_release",
                           "Cavity_Papers_txt")
INDEX_DIR   = os.path.join(HERE, "paper_index_cavity_v2")
INDEX_FILE  = os.path.join(INDEX_DIR, "index.hnsw")
DB_FILE     = os.path.join(INDEX_DIR, "metadata.db")
CFG_FILE    = os.path.join(INDEX_DIR, "config.json")
BM25_FILE   = os.path.join(INDEX_DIR, "bm25_corpus.pkl")

MODEL_NAME  = "sentence-transformers/all-mpnet-base-v2"
DIM         = 768

# Child chunks (indexed in HNSW -- precise retrieval)
CHILD_WINDOW  = 3
CHILD_STRIDE  = 2

# Parent chunks (stored in DB -- returned for context after child match)
PARENT_WINDOW = 8
PARENT_STRIDE = 6

MAX_ELEM    = 200_000
M           = 32
EF_CONSTR   = 200

# -- Paper topic heuristics (cavity-domain) -----------------------------------
# Soft-boost at query time -- all papers kept, just re-ranked.

TOPIC_PATTERNS = {
    "newtonian":      re.compile(
        r"newtonian\s+fluid|incompressible\s+flow|navier.stokes|benchmark",
        re.I),
    "non_newtonian":  re.compile(
        r"non.newtonian|power.law|bingham|viscoelastic|viscoplastic|"
        r"yield.stress|shear.thin|shear.thick|carreau|herschel.bulkley|"
        r"cross\s+model|casson", re.I),
    "heat_transfer":  re.compile(
        r"heat\s+transfer|natural\s+convection|mixed\s+convection|"
        r"nusselt|rayleigh|buoyancy|thermal|richardson", re.I),
    "multiphase":     re.compile(
        r"multiphase|two.phase|bubble|droplet|VOF|level.set|"
        r"immiscible|emulsion", re.I),
    "turbulence":     re.compile(
        r"turbul|LES|DNS|large.eddy|direct.numerical|RANS|"
        r"reynolds.stress|k.epsilon|k.omega", re.I),
    "geometry":       re.compile(
        r"trapezoidal|triangular|elliptic|curved|irregular|obstacle|"
        r"inclined|skew|3D|three.dimensional|cubic", re.I),
    "numerical":      re.compile(
        r"lattice.boltzmann|LBM|finite.element|FEM|finite.volume|FVM|"
        r"spectral|meshless|SPH|compact.scheme|radial.basis", re.I),
    "review":         re.compile(
        r"review|survey|overview|benchmark|comparison|comprehensive", re.I),
}


def guess_paper_topic(filename: str, text_head: str = "") -> str:
    """Guess paper topic from filename + first 800 chars of text."""
    combined = filename + " " + text_head[:800]
    scores = {}
    for topic, pat in TOPIC_PATTERNS.items():
        hits = len(pat.findall(combined))
        if hits > 0:
            scores[topic] = hits
    if not scores:
        return "other"
    return max(scores, key=scores.get)


# -- Sentence splitting (same as V1/plasma V2) --------------------------------

def _ensure_nltk():
    for pkg in ("punkt_tab", "punkt"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


def split_sentences(text: str) -> list[str]:
    _ensure_nltk()
    text = re.sub(r"\s+", " ", text).strip()
    sents = nltk.sent_tokenize(text)
    return [s.strip() for s in sents if len(s.split()) >= 5]


def make_chunks(sentences: list[str], window: int, stride: int
                ) -> list[tuple[str, int]]:
    chunks = []
    for i in range(0, max(1, len(sentences) - window + 1), stride):
        chunk = " ".join(sentences[i : i + window])
        chunks.append((chunk, i))
    return chunks


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# -- DB helpers ----------------------------------------------------------------

def _init_db(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id            INTEGER PRIMARY KEY,
            paper         TEXT NOT NULL,
            chunk_text    TEXT NOT NULL,
            sent_offset   INTEGER NOT NULL,
            parent_id     INTEGER,
            is_parent     INTEGER DEFAULT 0,
            paper_topic   TEXT DEFAULT 'other',
            content_hash  TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_paper  ON chunks(paper)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_parent ON chunks(parent_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_topic  ON chunks(paper_topic)")
    conn.commit()


def _papers_in_db(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT DISTINCT paper FROM chunks").fetchall()
    return {r[0] for r in rows}


# -- BM25 corpus builder ------------------------------------------------------

_STOPWORDS = {
    "the","a","an","of","in","to","and","or","is","are","was","were",
    "for","with","that","this","it","as","at","by","on","be","has",
    "from","not","we","our","their","they","which","can","may","also",
    "been","have","had","but","so","than","more","these","those","into",
    "its","about","such","when","all","both","would","could","should",
    "effect","effects","using","used","shows","show","found","results",
    "figure","fig","paper","study","work","here","thus","hence",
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

    ids    = [r[0] for r in rows]
    corpus = [_tokenize_bm25(r[1]) for r in rows]

    bm25 = BM25Okapi(corpus)

    with open(BM25_FILE, "wb") as f:
        pickle.dump({"ids": ids, "bm25": bm25}, f)

    _print(f"  BM25 corpus built: {len(ids)} documents -> {BM25_FILE}")


# -- Core build ----------------------------------------------------------------

def build():
    os.makedirs(INDEX_DIR, exist_ok=True)
    VECS_FILE = os.path.join(INDEX_DIR, "_build_vecs.npy")
    META_FILE = os.path.join(INDEX_DIR, "_build_meta.json")

    # -- Phase 1: encode -----------------------------------------------------
    _print(f"[Phase 1] Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    conn = sqlite3.connect(DB_FILE)
    # Fresh build
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.commit()
    _init_db(conn)

    txt_files = sorted(f for f in os.listdir(PAPER_DIR) if f.endswith(".txt"))
    _print(f"[Phase 1] Found {len(txt_files)} papers -- chunking & encoding ...")

    all_child_vecs  = []
    all_child_meta  = []   # (cid, fname, text, offset, parent_id, topic, chash)
    all_parent_rows = []   # (pid, fname, text, offset, topic, chash)

    next_id = 0

    for fname in txt_files:
        path  = os.path.join(PAPER_DIR, fname)
        text  = open(path, encoding="utf-8", errors="replace").read()
        sents = split_sentences(text)
        if not sents:
            _print(f"  {fname[:55]:<55}  SKIP (no sentences)")
            continue

        topic = guess_paper_topic(fname, text)
        chash = content_hash(text)

        # Parent chunks (not embedded, stored for context)
        parents    = make_chunks(sents, PARENT_WINDOW, PARENT_STRIDE)
        parent_ids = list(range(next_id, next_id + len(parents)))
        for pid, (ptxt, poff) in zip(parent_ids, parents):
            all_parent_rows.append((pid, fname, ptxt, poff, topic, chash))
        next_id += len(parents)

        # Child chunks (embedded + indexed)
        children    = make_chunks(sents, CHILD_WINDOW, CHILD_STRIDE)
        child_texts = [c[0] for c in children]
        child_vecs  = model.encode(child_texts, batch_size=16,
                                   show_progress_bar=False,
                                   normalize_embeddings=True)
        all_child_vecs.append(child_vecs)

        # Map each child to its best-matching parent
        for ctxt, coff in children:
            best_parent = parent_ids[0]
            for pid, (_, poff) in zip(parent_ids, parents):
                if poff <= coff < poff + PARENT_WINDOW:
                    best_parent = pid
                    break
            all_child_meta.append((next_id, fname, ctxt, coff,
                                   best_parent, topic, chash))
            next_id += 1

        n_c = len(children)
        n_p = len(parents)
        _print(f"  {fname[:55]:<55}  {n_c:>4} child  {n_p:>3} parent  [{topic}]")

    # Save vectors for Phase 2
    vecs_np = np.vstack(all_child_vecs).astype("float32")
    np.save(VECS_FILE, vecs_np)
    with open(META_FILE, "w") as f:
        json.dump({"children": all_child_meta, "parents": all_parent_rows}, f)

    n_children = len(all_child_meta)
    n_parents  = len(all_parent_rows)
    _print(f"[Phase 1] Done -- {n_children} child + {n_parents} parent chunks")

    # -- Phase 2: build HNSW -------------------------------------------------
    del model, all_child_vecs
    import gc; gc.collect()
    import hnswlib

    _print("[Phase 2] Building HNSW index ...")
    vecs_np = np.load(VECS_FILE)
    meta    = json.load(open(META_FILE))

    children = meta["children"]
    parents  = meta["parents"]
    dim      = vecs_np.shape[1]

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
           parent_id, is_parent, paper_topic, content_hash)
           VALUES (?,?,?,?,NULL,1,?,?)""",
        [(pid, fname, ptxt, poff, topic, chash)
         for pid, fname, ptxt, poff, topic, chash in parents]
    )

    # Insert children into DB
    conn.executemany(
        """INSERT INTO chunks (id, paper, chunk_text, sent_offset,
           parent_id, is_parent, paper_topic, content_hash)
           VALUES (?,?,?,?,?,0,?,?)""",
        [(cid, fname, ctxt, coff, parent_id, topic, chash)
         for cid, fname, ctxt, coff, parent_id, topic, chash in children]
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

    _print(f"[Phase 2] Done -- HNSW with {n_children} child vectors (dim={dim})")
    _print(f"  Parents: {n_parents}, Children: {n_children}")
    _print(f"  Saved -> {INDEX_DIR}")


# -- Incremental add ----------------------------------------------------------

def add_paper(paper_path: str):
    if not os.path.exists(CFG_FILE):
        raise RuntimeError("Index not built yet. Run: python build_cavity_index_v2.py build")

    cfg   = _load_cfg()
    fname = os.path.basename(paper_path)
    text  = open(paper_path, encoding="utf-8", errors="replace").read()
    chash = content_hash(text)

    conn = sqlite3.connect(DB_FILE)
    _init_db(conn)

    # Check if same content already indexed
    existing = conn.execute(
        "SELECT content_hash FROM chunks WHERE paper = ? LIMIT 1", (fname,)
    ).fetchone()
    if existing:
        if existing[0] == chash:
            _print(f"[Index] '{fname}' unchanged -- skipping.")
            conn.close()
            return
        else:
            _print(f"[Index] '{fname}' content changed -- removing old chunks ...")
            conn.execute("DELETE FROM chunks WHERE paper = ?", (fname,))
            conn.commit()

    sents = split_sentences(text)
    if not sents:
        _print(f"[Index] No usable sentences in '{fname}'.")
        conn.close()
        return

    topic   = guess_paper_topic(fname, text)
    next_id = cfg["next_id"]

    # Phase 1: encode children
    _print(f"[Phase 1] Encoding '{fname}' ...")
    model = SentenceTransformer(cfg["model"])

    parents    = make_chunks(sents, cfg["parent_window"], cfg["parent_stride"])
    parent_ids = list(range(next_id, next_id + len(parents)))
    next_id   += len(parents)

    children    = make_chunks(sents, cfg["child_window"], cfg["child_stride"])
    child_texts = [c[0] for c in children]
    child_vecs  = model.encode(child_texts, batch_size=32,
                               show_progress_bar=False,
                               normalize_embeddings=True).astype("float32")
    del model
    import gc; gc.collect()

    # Map children to parents
    child_rows     = []
    child_ids_list = []
    for ctxt, coff in children:
        best_parent = parent_ids[0]
        for pid, (_, poff) in zip(parent_ids, parents):
            if poff <= coff < poff + cfg["parent_window"]:
                best_parent = pid
                break
        child_rows.append((next_id, fname, ctxt, coff, best_parent, topic, chash))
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
               parent_id, is_parent, paper_topic, content_hash)
               VALUES (?,?,?,?,NULL,1,?,?)""",
            (pid, fname, ptxt, poff, topic, chash)
        )
    conn.executemany(
        """INSERT INTO chunks (id, paper, chunk_text, sent_offset,
           parent_id, is_parent, paper_topic, content_hash)
           VALUES (?,?,?,?,?,0,?,?)""",
        child_rows
    )
    conn.commit()

    cfg["next_id"]     = next_id
    cfg["n_children"]  = cfg.get("n_children", 0) + len(children)
    cfg["n_parents"]   = cfg.get("n_parents", 0) + len(parents)
    _save_cfg(cfg)

    # Rebuild BM25 corpus
    rebuild_bm25_corpus(conn)
    conn.close()

    _print(f"[Index] Added '{fname}' -- {len(children)} child + "
          f"{len(parents)} parent chunks [{topic}]")


# -- Tag paper topics ----------------------------------------------------------

def tag_paper_topics():
    conn   = sqlite3.connect(DB_FILE)
    papers = conn.execute("SELECT DISTINCT paper FROM chunks").fetchall()

    for (fname,) in papers:
        path = os.path.join(PAPER_DIR, fname)
        if os.path.exists(path):
            text = open(path, encoding="utf-8", errors="replace").read()
        else:
            text = ""
        topic = guess_paper_topic(fname, text)
        conn.execute("UPDATE chunks SET paper_topic = ? WHERE paper = ?",
                     (topic, fname))
        _print(f"  {fname[:60]:<60}  -> {topic}")

    conn.commit()
    conn.close()
    _print("Done tagging.")


# -- Config helpers ------------------------------------------------------------

def _load_cfg() -> dict:
    with open(CFG_FILE) as f:
        return json.load(f)

def _save_cfg(cfg: dict):
    with open(CFG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)


# -- Stats ---------------------------------------------------------------------

def stats():
    cfg  = _load_cfg()
    conn = sqlite3.connect(DB_FILE)

    n_papers   = conn.execute("SELECT COUNT(DISTINCT paper) FROM chunks").fetchone()[0]
    n_children = conn.execute("SELECT COUNT(*) FROM chunks WHERE is_parent = 0").fetchone()[0]
    n_parents  = conn.execute("SELECT COUNT(*) FROM chunks WHERE is_parent = 1").fetchone()[0]

    _print(f"Model         : {cfg['model']}")
    _print(f"Dimensions    : {cfg['dim']}")
    _print(f"Child window  : {cfg['child_window']} sentences, stride {cfg['child_stride']}")
    _print(f"Parent window : {cfg['parent_window']} sentences, stride {cfg['parent_stride']}")
    _print(f"Papers        : {n_papers}")
    _print(f"Child chunks  : {n_children}  (indexed in HNSW)")
    _print(f"Parent chunks : {n_parents}  (stored for context)")
    _print(f"Next ID       : {cfg['next_id']}")

    # Topic breakdown
    _print(f"\nPaper topic breakdown:")
    rows = conn.execute(
        "SELECT paper_topic, COUNT(DISTINCT paper) FROM chunks "
        "GROUP BY paper_topic ORDER BY COUNT(DISTINCT paper) DESC"
    ).fetchall()
    for topic, count in rows:
        _print(f"  {topic:<16} {count:>3} papers")

    conn.close()


# -- CLI -----------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build V2 HR-RRF paper index for the cavity case study")
    parser.add_argument("cmd", choices=["build", "add", "tag", "stats"])
    parser.add_argument("--paper", default=None,
                        help="Path to .txt file (for 'add')")
    args = parser.parse_args()

    if args.cmd == "build":
        build()
    elif args.cmd == "add":
        if not args.paper:
            parser.error("'add' requires --paper PATH")
        add_paper(args.paper)
    elif args.cmd == "tag":
        tag_paper_topics()
    elif args.cmd == "stats":
        stats()
