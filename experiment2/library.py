"""Persistent, incremental, page-aware local index."""
from __future__ import annotations

import os
import re
import sqlite3
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from tokenizers import Tokenizer

from lab import encoders as enc

EXTENSIONS = {
    "paper": {".pdf"},
    "image": {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif", ".gif"},
}

# Increment when the feature extraction pipeline or model changes.
VERSION = {"image": "siglip2-b16-224-v1", "paper": "multilingual-e5-small-v1"}


def connect(path):
    dbfile = Path(path).expanduser()
    dbfile.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(dbfile, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS files(
            id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
            size INTEGER NOT NULL, modified INTEGER NOT NULL, version TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS chunks(
            file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
            page INTEGER NOT NULL, content TEXT NOT NULL, vector BLOB NOT NULL);
        CREATE INDEX IF NOT EXISTS by_file ON chunks(file_id);
    """)
    return db


def scan(root, kind):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"目录不存在：{root}")
    for folder, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in {".git", ".lab", "__MACOSX"}
                         and not (Path(folder) / d).is_symlink())
        for name in sorted(names):
            path = Path(folder) / name
            if (path.suffix.lower() in EXTENSIONS[kind] and not name.startswith("._")
                    and not path.is_symlink() and path.is_file()):
                yield path


def pdf_pages(path):
    """Yield one-based PDF page number and normalized text, keeping page boundaries."""
    with pdfium.PdfDocument(str(path)) as document:
        for number in range(len(document)):
            page = document[number]
            try:
                textpage = page.get_textpage()
                try:
                    text = textpage.get_text_bounded()
                finally:
                    textpage.close()
            finally:
                page.close()
            text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\u00ad]", "",
                          unicodedata.normalize("NFKC", text))
            text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)
            clean = re.sub(r"\s+", " ", text).strip()
            if clean:
                yield number + 1, clean


@lru_cache(maxsize=1)
def chunk_tokenizer():
    # Dedicated tokenizer. Never alter the truncation settings of the E5 encoder.
    tok = Tokenizer.from_file(str(enc.weight("text/tokenizer.json")))
    tok.enable_truncation(max_length=288, stride=32)
    return tok


def split_page(text):
    """Use token offsets to preserve original spelling, math and punctuation."""
    encoded = chunk_tokenizer().encode(text, add_special_tokens=False)
    for part in [encoded, *encoded.overflowing]:
        offsets = [(a, b) for a, b in part.offsets if b > a]
        if offsets:
            yield text[offsets[0][0]:offsets[-1][1]]


def fingerprint(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def current(db, path, kind):
    return db.execute("SELECT id FROM files WHERE path=? AND size=? AND modified=? "
                      "AND kind=? AND version=?",
                      (str(path), *fingerprint(path), kind, VERSION[kind])).fetchone()


def store(db, path, kind, stamp, rows):
    if fingerprint(path) != stamp:
        raise OSError(f"索引时文件发生变化，请重试：{path}")
    # Caller holds the transaction. A failed replacement preserves the previous file.
    db.execute("DELETE FROM files WHERE path=?", (str(path),))
    cursor = db.execute("INSERT INTO files(path,kind,size,modified,version) VALUES(?,?,?,?,?)",
                        (str(path), kind, *stamp, VERSION[kind]))
    db.executemany("INSERT INTO chunks VALUES(?,?,?,?)",
                   ((cursor.lastrowid, page, text, vector.astype("<f4").tobytes())
                    for page, text, vector in rows))


def paper_rows(path):
    parts = [(page, part) for page, text in pdf_pages(path) for part in split_page(text)]
    if not parts:
        raise ValueError("没有可提取的文本，请先做 OCR")
    # Similar-length chunks share a batch so that less time is spent encoding padding.
    ordered = sorted(parts, key=lambda p: len(p[1]))
    embeddings = enc.sentences([s for _, s in ordered])
    return [(p, s, v) for (p, s), v in zip(ordered, embeddings)]


def index(db, root, kind):
    root = Path(root).expanduser().resolve()
    stats = dict(indexed=0, unchanged=0, failed=0, removed=0)
    batch = []

    def flush():
        vectors = enc.image_vectors([b[2] for b in batch])
        for (path, stamp, _), vector in zip(batch, vectors):
            try:
                with db:
                    store(db, path, kind, stamp, [(0, "", vector)])
                stats["indexed"] += 1
            except OSError as exc:
                report_error(path, exc)
        batch.clear()

    def report_error(path, exc):
        stats["failed"] += 1
        print(f"跳过 {path.name} · {exc}", file=sys.stderr)

    for path in scan(root, kind):
        try:
            if current(db, path, kind):
                stats["unchanged"] += 1
                continue
            stamp = fingerprint(path)
            if kind == "paper":
                print(f"读取 {path.name}", file=sys.stderr)
                rows = paper_rows(path)
                with db:
                    store(db, path, kind, stamp, rows)
                stats["indexed"] += 1
            else:
                with Image.open(path) as image:
                    batch.append((path, stamp, enc.pixels(image)))
        except (OSError, ValueError, pdfium.PdfiumError, Image.DecompressionBombError) as exc:
            report_error(path, exc)
        if len(batch) == 6:
            flush()
    if batch:
        flush()
    with db:
        for row in db.execute("SELECT path FROM files WHERE kind=?", (kind,)).fetchall():
            path = Path(row["path"])
            if path.is_relative_to(root) and not path.exists():
                db.execute("DELETE FROM files WHERE path=?", (str(path),))
                stats["removed"] += 1
    return stats


def snippet(content, query, limit=240):
    """Find a readable excerpt around a relevant term when one is present."""
    words = re.findall(r"[A-Za-z0-9-]{3,}|[\u4e00-\u9fff]{2,}", query)
    anchor = next((match.start() for term in sorted(words, key=len, reverse=True)
                   if (match := re.search(re.escape(term), content, re.I))), 0)
    start = max(0, min(anchor - 55, len(content) - limit))
    return ("…" if start else "") + content[start:start + limit] + (
        "…" if len(content) > start + limit else "")


def relevance(content, terms, cosine):
    """Down-weight fragments and bibliography entries, retain dense recall."""
    body = content.casefold()
    matches = sum(word in body for word in terms)
    score = float(cosine) + 0.022 * matches / max(1, len(terms))
    if len(body) < 140:
        score -= 0.035
    citations = re.findall(r"arxiv:|arxiv preprint|(?:19|20)\d\d[.,)]|\[\d+\]", body)
    if len(citations) >= 5:
        score -= 0.024
    return score


def search(db, kind, query, top_k=5):
    query = query.strip()
    if not query or top_k < 1:
        raise ValueError("查询不能为空，--top-k 必须为正数")
    if not db.execute("SELECT 1 FROM files WHERE kind=? AND version=? LIMIT 1",
                      (kind, VERSION[kind])).fetchone():
        return []
    query_vector = (enc.sentences([query], query=True) if kind == "paper"
                    else enc.captions([query]))[0]
    terms = set(re.findall(r"[a-z0-9-]{3,}", query.casefold())) - {
        "what", "are", "the", "and", "for", "how", "with", "does", "from", "that"}
    best = {}
    cursor = db.execute("""
        SELECT f.path, f.size, f.modified, c.page, c.content, c.vector
        FROM files f JOIN chunks c ON c.file_id=f.id
        WHERE f.kind=? AND f.version=? ORDER BY f.id
    """, (kind, VERSION[kind]))
    # Bounded memory exact search, keeping only the best passage for each file.
    last_path, valid = None, False
    while rows := cursor.fetchmany(512):
        matrix = np.vstack([np.frombuffer(r["vector"], dtype="<f4") for r in rows])
        for r, score in zip(rows, matrix @ query_vector):
            path = r["path"]
            if path != last_path:
                last_path = path
                try:
                    valid = fingerprint(Path(path)) == (r["size"], r["modified"])
                except OSError:
                    valid = False
            if kind == "paper":
                score = relevance(r["content"], terms, score)
            if not valid or (path in best and best[path]["score"] >= score):
                continue
            hit = dict(path=path, score=float(score))
            if kind == "paper":
                hit.update(page=r["page"], snippet=snippet(r["content"], query))
            best[path] = hit
    return sorted(best.values(), key=lambda h: (-h["score"], h["path"]))[:top_k]
