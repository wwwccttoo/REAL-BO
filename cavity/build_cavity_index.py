"""
build_cavity_index.py — Build the HNSW paper index for the cavity problem.

Forked from ../build_paper_index.py. Inputs:
  • Cavity_Papers_txt/<stem>.txt                  — full paper text
  • Cavity_Figures/figures_manifest.json          — captions + page PNG paths
  • Cavity_Figures/<stem>/descriptions.json       — haiku figure descriptions

Each paper contributes two kinds of chunks:
  1. Text chunks — sliding window over sentences (same as plasma index).
  2. Figure chunks — one chunk per figure, assembled from caption + description.
     A figure chunk looks like:
         [FIGURE] <paper>, Figure N (page P)
         Caption: <original caption>
         Description: <haiku description>

Usage:
  python build_cavity_index.py build
  python build_cavity_index.py stats
"""

import os, json, re, sqlite3, argparse
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pathlib import Path
import numpy as np
import nltk
from sentence_transformers import SentenceTransformer
# hnswlib imported lazily in phase 2

HERE        = Path(__file__).resolve().parent
RELEASE_DIR = HERE.parent
PAPER_DIR   = RELEASE_DIR / "Cavity_Papers_txt"
FIG_DIR     = RELEASE_DIR / "Cavity_Figures"
INDEX_DIR   = RELEASE_DIR / "paper_index_cavity"

INDEX_FILE  = INDEX_DIR / "index.hnsw"
DB_FILE     = INDEX_DIR / "metadata.db"
CFG_FILE    = INDEX_DIR / "config.json"

MODEL_NAME  = "sentence-transformers/all-MiniLM-L6-v2"
WINDOW      = 3
STRIDE      = 2
MAX_ELEM    = 200_000
M           = 32
EF_CONSTR   = 200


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


def make_text_chunks(sentences: list[str], window: int, stride: int) -> list[tuple[str, int]]:
    chunks = []
    for i in range(0, max(1, len(sentences) - window + 1), stride):
        chunks.append((" ".join(sentences[i:i + window]), i))
    return chunks


def figure_chunk(paper: str, fig_id: int, page: int, caption: str, description: str) -> str:
    return (f"[FIGURE] {paper}, Figure {fig_id} (page {page})\n"
            f"Caption: {caption}\n"
            f"Description: {description}")


def _init_db(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id           INTEGER PRIMARY KEY,
            paper        TEXT NOT NULL,
            kind         TEXT NOT NULL,   -- 'text' or 'figure'
            chunk_text   TEXT NOT NULL,
            sent_offset  INTEGER,         -- text chunks only
            fig_id       INTEGER,         -- figure chunks only
            page         INTEGER,         -- figure chunks only
            image_path   TEXT             -- figure chunks only
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_paper ON chunks(paper)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_kind  ON chunks(kind)")
    conn.commit()


def build():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    VECS_FILE = INDEX_DIR / "_build_vecs.npy"
    META_FILE = INDEX_DIR / "_build_meta.json"

    if DB_FILE.exists():
        DB_FILE.unlink()   # fresh build

    # ── Phase 1: chunk + encode ──────────────────────────────────────────
    print(f"[Phase 1] Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    # Load figure manifest + descriptions once
    manifest = json.loads((FIG_DIR / "figures_manifest.json").read_text())
    # Group manifest by paper for fast lookup
    by_paper: dict[str, list[dict]] = {}
    for row in manifest:
        by_paper.setdefault(row["paper"], []).append(row)

    txt_files = sorted(p for p in PAPER_DIR.glob("*.txt"))
    print(f"[Phase 1] {len(txt_files)} papers")

    all_vecs, all_meta = [], []   # meta = list of dicts mirroring the DB row
    n_text = n_fig = 0

    for txt in txt_files:
        stem = txt.stem
        # -- Text chunks --
        sents = split_sentences(txt.read_text(encoding="utf-8", errors="replace"))
        text_chunks = make_text_chunks(sents, WINDOW, STRIDE)
        if text_chunks:
            texts = [c[0] for c in text_chunks]
            vecs  = model.encode(texts, batch_size=32, show_progress_bar=False,
                                 normalize_embeddings=True)
            all_vecs.append(vecs)
            for (t, off) in text_chunks:
                all_meta.append({"paper": stem, "kind": "text", "chunk_text": t,
                                 "sent_offset": off, "fig_id": None, "page": None,
                                 "image_path": None})
            n_text += len(text_chunks)

        # -- Figure chunks --
        fig_rows = by_paper.get(stem, [])
        desc_path = FIG_DIR / stem / "descriptions.json"
        if fig_rows and desc_path.exists():
            desc_map = {d["fig_id"]: d["description"]
                        for d in json.loads(desc_path.read_text())["figures"]}
            fig_texts, fig_meta = [], []
            for row in fig_rows:
                desc = desc_map.get(row["fig_id"], "")
                if not desc:
                    continue
                ctext = figure_chunk(stem, row["fig_id"], row["page"],
                                     row["caption"], desc)
                fig_texts.append(ctext)
                fig_meta.append({"paper": stem, "kind": "figure", "chunk_text": ctext,
                                 "sent_offset": None, "fig_id": row["fig_id"],
                                 "page": row["page"], "image_path": row["image_path"]})
            if fig_texts:
                vecs = model.encode(fig_texts, batch_size=32, show_progress_bar=False,
                                    normalize_embeddings=True)
                all_vecs.append(vecs)
                all_meta.extend(fig_meta)
                n_fig += len(fig_texts)

        print(f"  {stem[:55]:<55}  {len(text_chunks):>4} text  {len(fig_rows):>3} figs")

    vecs_np = np.vstack(all_vecs).astype("float32")
    np.save(VECS_FILE, vecs_np)
    META_FILE.write_text(json.dumps(all_meta))
    print(f"[Phase 1] Encoded {n_text} text chunks + {n_fig} figure chunks = {len(all_meta)} total")

    # ── Phase 2: HNSW (torch out of scope) ───────────────────────────────
    del model, all_vecs
    import gc; gc.collect()
    import hnswlib

    print("[Phase 2] Building HNSW index …")
    vecs_np = np.load(VECS_FILE)
    meta    = json.loads(META_FILE.read_text())
    dim, n  = vecs_np.shape[1], len(vecs_np)

    index = hnswlib.Index(space="cosine", dim=dim)
    index.init_index(max_elements=MAX_ELEM, ef_construction=EF_CONSTR, M=M)
    index.set_ef(100)
    index.add_items(vecs_np, list(range(n)))
    index.save_index(str(INDEX_FILE))

    conn = sqlite3.connect(str(DB_FILE))
    _init_db(conn)
    conn.executemany(
        "INSERT INTO chunks (id, paper, kind, chunk_text, sent_offset, fig_id, page, image_path) "
        "VALUES (?,?,?,?,?,?,?,?)",
        [(i, m["paper"], m["kind"], m["chunk_text"], m["sent_offset"],
          m["fig_id"], m["page"], m["image_path"]) for i, m in enumerate(meta)],
    )
    conn.commit(); conn.close()

    CFG_FILE.write_text(json.dumps({
        "model": MODEL_NAME, "dim": dim, "window": WINDOW, "stride": STRIDE,
        "next_id": n, "n_text": n_text, "n_fig": n_fig,
    }, indent=2))

    VECS_FILE.unlink(); META_FILE.unlink()
    print(f"[Phase 2] Done — {n} vectors in {INDEX_DIR}")


def stats():
    cfg  = json.loads(CFG_FILE.read_text())
    conn = sqlite3.connect(str(DB_FILE))
    n_papers = conn.execute("SELECT COUNT(DISTINCT paper) FROM chunks").fetchone()[0]
    n_text   = conn.execute("SELECT COUNT(*) FROM chunks WHERE kind='text'").fetchone()[0]
    n_fig    = conn.execute("SELECT COUNT(*) FROM chunks WHERE kind='figure'").fetchone()[0]
    conn.close()
    print(f"Model   : {cfg['model']}")
    print(f"Window  : {cfg['window']} sentences, stride {cfg['stride']}")
    print(f"Papers  : {n_papers}")
    print(f"Chunks  : {n_text + n_fig}  ({n_text} text + {n_fig} figure)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["build", "stats"])
    if parser.parse_args().cmd == "build":
        build()
    else:
        stats()
