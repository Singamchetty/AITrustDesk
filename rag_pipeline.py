"""AITrustDesk ingestion and retrieval pipeline.

Turns a folder of company documents into a searchable, access-controlled index:

    load (MD / TXT / DOCX / PDF)  ->  structure-aware chunks with access metadata
    ->  Cohere embeddings  ->  ChromaDB (semantic)  +  BM25 (keyword)
    ->  hybrid retrieval with reciprocal rank fusion and optional Cohere rerank

Access control is enforced *inside* retrieval: the vector query carries a
metadata filter for the caller's role, and the BM25 index is built only from
chunks the role may read. Restricted text never becomes a retrieval candidate.

CLI:
    python rag_pipeline.py ingest [--strategy structure|fixed] [--index-dir DIR]
    python rag_pipeline.py search "question" --role intern [--mode hybrid|semantic|keyword]
    python rag_pipeline.py stats
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# Roles and metadata
# --------------------------------------------------------------------------- #

ROLES: tuple[str, ...] = ("intern", "employee", "engineer", "hr", "legal", "finance", "exec")
ROLE_GROUPS: dict[str, tuple[str, ...]] = {"all": ROLES}
SENSITIVITIES = ("public", "internal", "confidential", "restricted")
MOST_RESTRICTIVE = "restricted"
SUPPORTED_EXTS = {".md", ".markdown", ".txt", ".docx", ".pdf"}
_DOC_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]*$")


def acl_field(role: str) -> str:
    """Metadata key that marks a chunk as readable by `role`."""
    return f"acl_{role}"


def normalize_role(role: object) -> str | None:
    """Return the canonical role name, or None if the role is unknown."""
    if not isinstance(role, str):
        return None
    r = role.strip().lower()
    return r if r in ROLES else None


@dataclass
class DocMeta:
    doc_id: str
    title: str
    department: str
    sensitivity: str
    allowed_roles: list[str]
    last_updated: str
    source_path: str
    acl_declared: bool = True
    warnings: list[str] = field(default_factory=list)


def normalize_meta(raw: dict, path: Path, fallback_title: str) -> DocMeta:
    """Validate raw metadata. Anything missing or invalid falls back to the most
    restrictive setting: sensitivity 'restricted' and no allowed roles."""
    warnings: list[str] = []

    doc_id = str(raw.get("doc_id") or path.name.split(".")[0]).strip().lower()
    if not _DOC_ID_RE.match(doc_id):
        raise ValueError(f"{path}: invalid doc_id {doc_id!r}")

    roles_raw = raw.get("allowed_roles")
    acl_declared = roles_raw not in (None, "", [])
    roles: list[str] = []
    if acl_declared:
        if isinstance(roles_raw, str):
            roles_raw = [r for r in roles_raw.split(",")]
        for r in roles_raw:
            key = str(r).strip().lower()
            if key in ROLE_GROUPS:
                roles.extend(ROLE_GROUPS[key])
            elif key in ROLES:
                roles.append(key)
            else:
                warnings.append(f"unknown role {key!r} ignored")
    roles = sorted(set(roles), key=ROLES.index)

    sensitivity = str(raw.get("sensitivity") or "").strip().lower()
    if not acl_declared or sensitivity not in SENSITIVITIES:
        if acl_declared:
            warnings.append(f"invalid sensitivity {sensitivity!r}; using {MOST_RESTRICTIVE!r}")
        sensitivity = MOST_RESTRICTIVE
    if not acl_declared:
        warnings.append("no access rules declared; document is readable by no role")

    return DocMeta(
        doc_id=doc_id,
        title=str(raw.get("title") or fallback_title).strip(),
        department=str(raw.get("department") or "Unknown").strip(),
        sensitivity=sensitivity,
        allowed_roles=roles,
        last_updated=str(raw.get("last_updated") or "unknown").strip(),
        source_path=str(path),
        acl_declared=acl_declared,
        warnings=warnings,
    )


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

_FRONT_MATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n", re.S)


def parse_front_matter(text: str) -> tuple[dict, str]:
    """Parse a minimal YAML front matter block: `key: value` and `key: [a, b]`."""
    m = _FRONT_MATTER.match(text)
    if not m:
        return {}, text
    meta: dict = {}
    for line in m.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            meta[key.strip()] = [v.strip().strip("'\"") for v in value[1:-1].split(",") if v.strip()]
        else:
            meta[key.strip()] = value.strip("'\"")
    return meta, text[m.end():]


@dataclass
class Document:
    meta: DocMeta
    text: str  # Markdown-style text: '#' headings, '|' tables, blank-line paragraphs


def _first_heading(text: str) -> str | None:
    m = re.search(r"^#\s+(.+)$", text, re.M)
    return m.group(1).strip() if m else None


def load_text_file(path: Path) -> tuple[dict, str]:
    return parse_front_matter(path.read_text(encoding="utf-8"))


def load_docx(path: Path) -> str:
    """Convert a DOCX to Markdown-style text, keeping headings and tables in order."""
    import docx  # python-docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    parts: list[str] = []
    for el in document.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(el, document)
            text = para.text.strip()
            if not text:
                continue
            style_id = getattr(el, "style", None) or ""
            if not style_id:
                try:
                    style_id = para.style.name or ""
                except Exception:  # noqa: BLE001 - styles part may be missing
                    style_id = ""
            m = re.match(r"(?i)heading\s*(\d)", style_id)
            if m:
                parts.append("#" * int(m.group(1)) + " " + text)
            elif style_id.lower() == "title":
                parts.append("# " + text)
            else:
                parts.append(text)
        elif tag == "tbl":
            table = Table(el, document)
            rows = [[c.text.strip().replace("|", "/") for c in row.cells] for row in table.rows]
            if rows:
                lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join("---" for _ in rows[0]) + " |"]
                lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
                parts.append("\n".join(lines))
    return "\n\n".join(parts)


_PDF_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][^.]{0,80})$")


def load_pdf(path: Path) -> str:
    """Extract PDF text; numbered lines like '2 Holiday dates' become headings."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        for line in (page.extract_text() or "").splitlines():
            line = line.strip()
            if not line:
                continue
            m = _PDF_HEADING.match(line)
            if m:
                level = min(m.group(1).count(".") + 2, 6)
                parts.append("#" * level + " " + m.group(2).strip())
            else:
                parts.append(line)
    return "\n".join(parts)


def _read_sidecar(path: Path) -> dict:
    sidecar = path.with_name(path.name + ".meta.json")
    if sidecar.exists():
        return json.loads(sidecar.read_text(encoding="utf-8"))
    return {}


def load_document(path: Path) -> Document:
    ext = path.suffix.lower()
    if ext in (".md", ".markdown", ".txt"):
        raw, text = load_text_file(path)
        raw = raw or _read_sidecar(path)
    elif ext == ".docx":
        raw, text = _read_sidecar(path), load_docx(path)
    elif ext == ".pdf":
        raw, text = _read_sidecar(path), load_pdf(path)
    else:
        raise ValueError(f"unsupported file type: {path}")
    fallback_title = _first_heading(text) or path.stem.replace("_", " ").title()
    return Document(meta=normalize_meta(raw, path, fallback_title), text=text)


def iter_document_paths(docs_dir: Path) -> list[Path]:
    return sorted(
        p for p in Path(docs_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS and not p.name.startswith(".")
    )


def load_documents(docs_dir: Path) -> list[Document]:
    docs: list[Document] = []
    seen: dict[str, str] = {}
    for path in iter_document_paths(docs_dir):
        doc = load_document(path)
        if doc.meta.doc_id in seen:
            raise ValueError(f"duplicate doc_id {doc.meta.doc_id!r}: {seen[doc.meta.doc_id]} and {path}")
        seen[doc.meta.doc_id] = str(path)
        docs.append(doc)
    return docs


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    department: str
    sensitivity: str
    allowed_roles: list[str]
    last_updated: str
    heading_path: str
    text: str
    position: int

    def embed_text(self) -> str:
        """Text sent to the embedder, reranker and BM25: heading path gives context."""
        return f"{self.heading_path}\n\n{self.text}"

    def readable_by(self, role: str) -> bool:
        return role in self.allowed_roles


_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _split_blocks(body: str) -> list[tuple[str, object]]:
    """Split Markdown into ('heading', (level, text)), ('table', str) and ('para', str) blocks."""
    blocks: list[tuple[str, object]] = []
    buf: list[str] = []
    buf_kind: str | None = None

    def flush() -> None:
        nonlocal buf, buf_kind
        if buf:
            blocks.append((buf_kind or "para", "\n".join(buf).strip()))
        buf, buf_kind = [], None

    for line in body.splitlines():
        stripped = line.strip()
        m = _HEADING.match(stripped)
        if m:
            flush()
            blocks.append(("heading", (len(m.group(1)), m.group(2).strip())))
            continue
        if not stripped:
            flush()
            continue
        kind = "table" if stripped.startswith("|") else "para"
        if buf and kind != buf_kind:
            flush()
        buf_kind = kind
        buf.append(stripped)
    flush()
    return blocks


def _split_long_paragraph(text: str, max_chars: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out, cur = [], ""
    for s in sentences:
        if cur and len(cur) + 1 + len(s) > max_chars:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def _chunk_from(meta: DocMeta, position: int, heading_path: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{meta.doc_id}:{position}",
        doc_id=meta.doc_id,
        title=meta.title,
        department=meta.department,
        sensitivity=meta.sensitivity,
        allowed_roles=list(meta.allowed_roles),
        last_updated=meta.last_updated,
        heading_path=heading_path,
        text=text,
        position=position,
    )


def chunk_structured(doc: Document, max_chars: int = 1500) -> list[Chunk]:
    """One chunk per section, split only at paragraph boundaries when a section is
    too long. Tables are never split. Every chunk carries its heading path, for
    example 'Travel and Expense Policy > Meals'."""
    meta = doc.meta
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[tuple[str, str]]]] = []
    current: list[tuple[str, str]] = []

    def path() -> str:
        names = [t for _, t in stack]
        if not names or names[0] != meta.title:
            names = [meta.title] + names
        return " > ".join(names)

    current_path = path()
    for kind, value in _split_blocks(doc.text):
        if kind == "heading":
            if current:
                sections.append((current_path, current))
                current = []
            level, text = value  # type: ignore[misc]
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, text))
            current_path = path()
        else:
            current.append((kind, value))  # type: ignore[arg-type]
    if current:
        sections.append((current_path, current))

    chunks: list[Chunk] = []
    for heading_path, blocks in sections:
        pieces: list[str] = []
        for kind, text in blocks:
            if kind == "para" and len(text) > max_chars:
                pieces.extend(_split_long_paragraph(text, max_chars))
            else:
                pieces.append(text)  # tables stay whole even if long
        buf = ""
        for piece in pieces:
            if buf and len(buf) + 2 + len(piece) > max_chars:
                chunks.append(_chunk_from(meta, len(chunks), heading_path, buf))
                buf = piece
            else:
                buf = f"{buf}\n\n{piece}" if buf else piece
        if buf:
            chunks.append(_chunk_from(meta, len(chunks), heading_path, buf))
    return chunks


def chunk_fixed(doc: Document, size: int = 500, overlap: int = 50) -> list[Chunk]:
    """Baseline: fixed-size character windows that ignore document structure."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = re.sub(r"\s+", " ", doc.text).strip()
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            end = space if space > start else end
        piece = text[start:end].strip()
        if piece:
            chunks.append(_chunk_from(doc.meta, len(chunks), doc.meta.title, piece))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(doc: Document, chunk_cfg: dict, strategy: str | None = None) -> list[Chunk]:
    strategy = strategy or chunk_cfg.get("strategy", "structure")
    if strategy == "structure":
        return chunk_structured(doc, chunk_cfg.get("max_chars", 1500))
    if strategy == "fixed":
        return chunk_fixed(doc, chunk_cfg.get("fixed_size", 500), chunk_cfg.get("fixed_overlap", 50))
    raise ValueError(f"unknown chunking strategy {strategy!r}")


# --------------------------------------------------------------------------- #
# Keyword search (BM25) and fusion
# --------------------------------------------------------------------------- #

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it its may of on or our "
    "the their there this to was what when where which who why will with you your".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25:
    """Okapi BM25 over a fixed list of token lists."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(doc) for doc in corpus]
        self.lengths = [len(doc) for doc in corpus]
        self.n = len(corpus)
        self.avgdl = (sum(self.lengths) / self.n) if self.n else 0.0
        df: Counter = Counter()
        for doc in corpus:
            df.update(set(doc))
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tf, self.lengths):
            s = 0.0
            for t in query:
                f = tf.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                s += self.idf[t] * f * (self.k1 + 1) / denom
            out.append(s)
        return out


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked id lists: score(id) = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


# --------------------------------------------------------------------------- #
# Cohere client, embeddings, vector store
# --------------------------------------------------------------------------- #

def load_env(path: Path = ROOT / ".env") -> None:
    """Load KEY=VALUE pairs from .env without overriding the real environment."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path or os.environ.get("AITD_CONFIG") or ROOT / "config.json")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for key in ("docs_dir", "index_dir", "cache_dir", "traces_dir"):
        p = Path(cfg[key])
        cfg[key] = str(p if p.is_absolute() else ROOT / p)
    return cfg


def cohere_client():
    import cohere

    load_env()
    key = os.environ.get("COHERE_API_KEY") or os.environ.get("CO_API_KEY")
    if not key:
        raise RuntimeError("COHERE_API_KEY is not set. Copy .env.example to .env and add your key.")
    return cohere.ClientV2(api_key=key)


RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def with_retry(fn, *args, attempts: int = 6, **kwargs):
    """Call fn, retrying rate limits and transient server errors with backoff."""
    for attempt in range(attempts):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - SDK raises typed errors with status_code
            status = getattr(exc, "status_code", None)
            if status in RETRYABLE_STATUS and attempt < attempts - 1:
                time.sleep(min(2 ** attempt * 2, 30))
                continue
            raise


class CohereEmbedder:
    """Cohere embeddings with an on-disk cache keyed by model, input type and text hash."""

    BATCH = 96

    def __init__(self, model: str, cache_dir: str | Path, client=None):
        self.model = model
        self.client = client
        self.cache_path = Path(cache_dir) / f"embeddings-{model}.json"
        self._cache: dict[str, list[float]] | None = None

    def _load(self) -> dict[str, list[float]]:
        if self._cache is None:
            self._cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        return self._cache

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._load()))

    @staticmethod
    def _key(input_type: str, text: str) -> str:
        return input_type + ":" + hashlib.sha256(text.encode("utf-8")).hexdigest()

    def embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        cache = self._load()
        missing = [t for t in dict.fromkeys(texts) if self._key(input_type, t) not in cache]
        if missing:
            self.client = self.client or cohere_client()
            for i in range(0, len(missing), self.BATCH):
                batch = missing[i:i + self.BATCH]
                resp = with_retry(
                    self.client.embed,
                    model=self.model,
                    texts=batch,
                    input_type=input_type,
                    embedding_types=["float"],
                )
                vectors = getattr(resp.embeddings, "float_", None) or getattr(resp.embeddings, "float")
                for text, vec in zip(batch, vectors):
                    cache[self._key(input_type, text)] = list(vec)
            if input_type == "search_document":
                self._save()  # query embeddings stay in memory only
        return [cache[self._key(input_type, t)] for t in texts]


class VectorStore:
    """ChromaDB collection holding chunks, embeddings and per-role ACL flags."""

    def __init__(self, path: str | Path, name: str = "aitrustdesk"):
        import chromadb
        from chromadb.config import Settings

        self.client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        self.name = name

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.name)
        except Exception:  # noqa: BLE001 - collection may not exist yet
            pass

    @property
    def collection(self):
        return self.client.get_or_create_collection(self.name, metadata={"hnsw:space": "cosine"})

    @staticmethod
    def _metadata(c: Chunk) -> dict:
        meta = {
            "doc_id": c.doc_id,
            "title": c.title,
            "department": c.department,
            "sensitivity": c.sensitivity,
            "allowed_roles": ",".join(c.allowed_roles),
            "last_updated": c.last_updated,
            "heading_path": c.heading_path,
            "position": c.position,
        }
        meta.update({acl_field(r): r in c.allowed_roles for r in ROLES})
        return meta

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        col = self.collection
        for i in range(0, len(chunks), 500):
            part = chunks[i:i + 500]
            col.add(
                ids=[c.chunk_id for c in part],
                embeddings=vectors[i:i + 500],
                documents=[c.text for c in part],
                metadatas=[self._metadata(c) for c in part],
            )

    def query(self, vector: list[float], where: dict, n: int, permitted_count: int) -> list[tuple[str, float]]:
        n = min(n, permitted_count)
        if n <= 0:
            return []
        # Score every permitted chunk and rank them here, breaking ties by chunk id.
        # Letting the index pick the top n would let unreadable chunks decide ties
        # (and, with approximate search, which neighbours are found), so a role's
        # results could shift when documents it cannot read are added or removed.
        res = self.collection.query(query_embeddings=[vector], n_results=permitted_count,
                                    where=where, include=["distances"])
        scored = [(cid, 1.0 - dist) for cid, dist in zip(res["ids"][0], res["distances"][0])]
        return sorted(scored, key=lambda kv: (-kv[1], kv[0]))[:n]


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #

def build_index(cfg: dict, strategy: str | None = None, index_dir: str | Path | None = None,
                client=None, verbose: bool = True) -> dict:
    """Load, chunk, embed and store every document. Returns the index manifest."""
    index_dir = Path(index_dir or cfg["index_dir"])
    strategy = strategy or cfg["chunking"]["strategy"]
    docs = load_documents(Path(cfg["docs_dir"]))
    chunks: list[Chunk] = []
    for doc in docs:
        for w in doc.meta.warnings:
            if verbose:
                print(f"  warning [{doc.meta.doc_id}]: {w}")
        chunks.extend(chunk_document(doc, cfg["chunking"], strategy))

    embedder = CohereEmbedder(cfg["models"]["embed"], cfg["cache_dir"], client)
    vectors = embedder.embed([c.embed_text() for c in chunks], "search_document")

    index_dir.mkdir(parents=True, exist_ok=True)
    store = VectorStore(index_dir / "chroma")
    store.reset()
    store.add(chunks, vectors)
    (index_dir / "chunks.json").write_text(json.dumps([asdict(c) for c in chunks], indent=1))

    manifest = {
        "strategy": strategy,
        "embed_model": cfg["models"]["embed"],
        "documents": len(docs),
        "chunks": len(chunks),
        "departments": sorted({d.meta.department for d in docs}),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if verbose:
        print(f"Indexed {manifest['documents']} documents as {manifest['chunks']} chunks "
              f"({strategy} chunking) into {index_dir}")
    return manifest


# --------------------------------------------------------------------------- #
# Hybrid retrieval
# --------------------------------------------------------------------------- #

@dataclass
class RetrievedChunk:
    chunk: Chunk
    semantic_score: float | None = None
    semantic_rank: int | None = None
    keyword_score: float | None = None
    keyword_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    def summary(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "heading_path": self.chunk.heading_path,
            "semantic_score": _r(self.semantic_score),
            "semantic_rank": self.semantic_rank,
            "keyword_score": _r(self.keyword_score),
            "keyword_rank": self.keyword_rank,
            "rrf_score": _r(self.rrf_score),
            "rerank_score": _r(self.rerank_score),
        }


def _r(x: float | None) -> float | None:
    return None if x is None else round(float(x), 5)


@dataclass
class RetrievalResult:
    role: str
    mode: str
    access_filter: dict
    results: list[RetrievedChunk]
    timings_ms: dict
    blocked_by_acl_check: int = 0


class HybridRetriever:
    """Permission-aware hybrid search over an index built by `build_index`."""

    def __init__(self, cfg: dict, index_dir: str | Path | None = None, client=None,
                 store: VectorStore | None = None, embedder: CohereEmbedder | None = None):
        self.cfg = cfg
        self.rcfg = cfg["retrieval"]
        self.index_dir = Path(index_dir or cfg["index_dir"])
        chunks_path = self.index_dir / "chunks.json"
        if not chunks_path.exists():
            raise FileNotFoundError(f"No index at {self.index_dir}. Run: python rag_pipeline.py ingest")
        self.chunks: dict[str, Chunk] = {
            d["chunk_id"]: Chunk(**d) for d in json.loads(chunks_path.read_text())
        }
        self.client = client
        self.store = store or VectorStore(self.index_dir / "chroma")
        self.embedder = embedder or CohereEmbedder(cfg["models"]["embed"], cfg["cache_dir"], client)
        self._bm25: dict[str, tuple[BM25, list[str]]] = {}

    # -- access control ----------------------------------------------------- #

    @staticmethod
    def access_filter(role: str) -> dict:
        """The metadata filter applied inside the vector query."""
        return {acl_field(role): True}

    def permitted_ids(self, role: str) -> list[str]:
        return [cid for cid, c in self.chunks.items() if c.readable_by(role)]

    def _keyword_index(self, role: str) -> tuple[BM25, list[str]]:
        """BM25 built only from chunks the role may read."""
        if role not in self._bm25:
            ids = self.permitted_ids(role)
            self._bm25[role] = (BM25([tokenize(self.chunks[i].embed_text()) for i in ids]), ids)
        return self._bm25[role]

    # -- search stages --------------------------------------------------------- #

    def semantic_search(self, question: str, role: str, n: int) -> list[tuple[str, float]]:
        vector = self.embedder.embed([question], "search_query")[0]
        return self.store.query(vector, self.access_filter(role), n, len(self.permitted_ids(role)))

    def keyword_search(self, question: str, role: str, n: int) -> list[tuple[str, float]]:
        bm25, ids = self._keyword_index(role)
        if not ids:
            return []
        scores = bm25.scores(tokenize(question))
        ranked = sorted(zip(ids, scores), key=lambda kv: (-kv[1], kv[0]))
        return [(cid, s) for cid, s in ranked[:n] if s > 0]

    def rerank(self, question: str, items: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        if not items:
            return []
        self.client = self.client or cohere_client()
        resp = with_retry(
            self.client.rerank,
            model=self.cfg["models"]["rerank"],
            query=question,
            documents=[it.chunk.embed_text() for it in items],
            top_n=min(top_n, len(items)),
        )
        out = []
        for r in resp.results:
            item = items[r.index]
            item.rerank_score = float(r.relevance_score)
            out.append(item)
        return out

    def retrieve(self, question: str, role: str, mode: str = "hybrid",
                 top_k: int | None = None, use_rerank: bool | None = None) -> RetrievalResult:
        canonical = normalize_role(role)
        if canonical is None:
            raise PermissionError("unknown role")  # fail closed: no retrieval at all
        role = canonical
        top_k = top_k or self.rcfg["top_k"]
        n = self.rcfg["candidates"]
        use_rerank = self.rcfg["use_rerank"] if use_rerank is None else use_rerank
        timings: dict[str, float] = {}

        semantic: list[tuple[str, float]] = []
        keyword: list[tuple[str, float]] = []
        if mode in ("hybrid", "semantic"):
            t = time.perf_counter()
            semantic = self.semantic_search(question, role, n)
            timings["semantic_ms"] = (time.perf_counter() - t) * 1000
        if mode in ("hybrid", "keyword"):
            t = time.perf_counter()
            keyword = self.keyword_search(question, role, n)
            timings["keyword_ms"] = (time.perf_counter() - t) * 1000
        if mode not in ("hybrid", "semantic", "keyword"):
            raise ValueError(f"unknown mode {mode!r}")

        t = time.perf_counter()
        items: dict[str, RetrievedChunk] = {}
        for rank, (cid, score) in enumerate(semantic, start=1):
            items.setdefault(cid, RetrievedChunk(self.chunks[cid]))
            items[cid].semantic_score, items[cid].semantic_rank = score, rank
        for rank, (cid, score) in enumerate(keyword, start=1):
            items.setdefault(cid, RetrievedChunk(self.chunks[cid]))
            items[cid].keyword_score, items[cid].keyword_rank = score, rank
        fused = reciprocal_rank_fusion(
            [[c for c, _ in semantic], [c for c, _ in keyword]], self.rcfg["rrf_k"]
        )
        ranked: list[RetrievedChunk] = []
        for cid, score in fused:
            items[cid].rrf_score = score
            ranked.append(items[cid])

        # Defence in depth: re-check every candidate against its ACL. The filters
        # above should make this a no-op; anything caught here is counted.
        allowed = [it for it in ranked if it.chunk.readable_by(role)]
        blocked = len(ranked) - len(allowed)
        timings["fusion_ms"] = (time.perf_counter() - t) * 1000

        if use_rerank and allowed:
            t = time.perf_counter()
            allowed = self.rerank(question, allowed[:n], top_k)
            floor = self.rcfg.get("min_rerank_score", 0.0) or 0.0
            allowed = [it for it in allowed if (it.rerank_score or 0.0) >= floor]
            timings["rerank_ms"] = (time.perf_counter() - t) * 1000

        return RetrievalResult(
            role=role,
            mode=mode,
            access_filter={"vector_where": self.access_filter(role), "keyword_corpus": f"chunks readable by {role}"},
            results=allowed[:top_k],
            timings_ms={k: round(v, 2) for k, v in timings.items()},
            blocked_by_acl_check=blocked,
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _cmd_ingest(args, cfg) -> None:
    build_index(cfg, strategy=args.strategy, index_dir=args.index_dir)


def _cmd_search(args, cfg) -> None:
    retriever = HybridRetriever(cfg, index_dir=args.index_dir)
    res = retriever.retrieve(args.question, args.role, mode=args.mode, use_rerank=not args.no_rerank)
    print(json.dumps({
        "role": res.role,
        "access_filter": res.access_filter,
        "timings_ms": res.timings_ms,
        "results": [dict(r.summary(), excerpt=r.chunk.text[:160]) for r in res.results],
    }, indent=2))


def _cmd_stats(args, cfg) -> None:
    docs = load_documents(Path(cfg["docs_dir"]))
    by_dept = Counter(d.meta.department for d in docs)
    by_sens = Counter(d.meta.sensitivity for d in docs)
    print(f"{len(docs)} documents")
    print("by department:", dict(sorted(by_dept.items())))
    print("by sensitivity:", dict(sorted(by_sens.items())))
    for role in ROLES:
        readable = sum(role in d.meta.allowed_roles for d in docs)
        print(f"  {role:<9} can read {readable:>2} documents")
    for d in docs:
        for w in d.meta.warnings:
            print(f"warning [{d.meta.doc_id}]: {w}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AITrustDesk ingestion and retrieval")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="build the index from data/docs")
    p.add_argument("--strategy", choices=["structure", "fixed"], default=None)
    p.add_argument("--index-dir", default=None)

    p = sub.add_parser("search", help="run permission-aware retrieval only")
    p.add_argument("question")
    p.add_argument("--role", required=True)
    p.add_argument("--mode", choices=["hybrid", "semantic", "keyword"], default="hybrid")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--index-dir", default=None)

    sub.add_parser("stats", help="summarise the dataset and its access rules")

    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    {"ingest": _cmd_ingest, "search": _cmd_search, "stats": _cmd_stats}[args.cmd](args, cfg)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, FileNotFoundError, PermissionError) as exc:
        sys.exit(f"error: {exc}")
