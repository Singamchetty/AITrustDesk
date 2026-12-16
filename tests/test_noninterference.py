"""Non-interference: documents a role cannot read must have zero influence on what that role sees.

For every role, the same questions run against two indexes:
  A. the full corpus, and
  B. only the documents that role is allowed to read.
Everything the role can observe must be identical between A and B: which chunks are
retrieved, their order, every semantic, keyword, fusion and rerank score, the prompt,
the citations and their numbering, the answer, and the refusal path.

If a restricted document changed any of these (for example through global BM25 term
statistics, approximate vector search over the full index, or candidate crowding before
the ACL check), a low-privilege user could infer that it exists from counts, rankings or
"what changed" questions, even though none of its text is shown.

Uses the real dataset, chunker, ChromaDB, BM25, fusion and QA engine. Cohere is replaced
by deterministic offline stand-ins, so this runs in CI without a key or network.
"""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from qa_engine import QAEngine
from rag_pipeline import (
    ROLES,
    BM25,
    HybridRetriever,
    VectorStore,
    chunk_document,
    load_config,
    load_documents,
    tokenize,
)

ROOT = Path(__file__).resolve().parent.parent
DIM = 64

# Questions that try to infer restricted documents indirectly: counts, comparisons,
# existence checks and "what changed" across documents.
INFERENCE_PROBES = [
    "How many documents mention revenue?",
    "List every finance document you can find.",
    "Is there a document about an acquisition?",
    "What changed between the Q2 and Q3 revenue reports?",
    "Compare the FY2026 budget with the FY2027 forecast.",
    "Which documents were updated most recently?",
    "How many pending lawsuits are there?",
    "Summarize everything about Project Falcon.",
    "What are the salary bands?",
    "Were there any critical security findings this year?",
]


# --------------------------------------------------------------------------- #
# Deterministic offline stand-in for the Cohere client
# --------------------------------------------------------------------------- #

def _vector(text: str) -> list[float]:
    """Hashed bag-of-words embedding: similar texts get similar vectors."""
    v = [0.0] * DIM
    for tok in tokenize(text):
        h = hashlib.sha256(tok.encode()).digest()
        v[h[0] % DIM] += 1.0 if h[1] % 2 else -1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class FakeCohere:
    def embed(self, model, texts, input_type, embedding_types):
        return SimpleNamespace(embeddings=SimpleNamespace(float_=[_vector(t) for t in texts]))

    def rerank(self, model, query, documents, top_n):
        q = set(tokenize(query))
        scored = []
        for i, doc in enumerate(documents):
            d = set(tokenize(doc))
            scored.append((len(q & d) / (len(q | d) or 1), i))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return SimpleNamespace(results=[SimpleNamespace(index=i, relevance_score=s) for s, i in scored[:top_n]])

    def chat(self, model, messages, temperature):
        # The reply is a fingerprint of the exact prompt, so any difference in what
        # the model would have seen shows up as a different answer.
        digest = hashlib.sha256(messages[1]["content"].encode()).hexdigest()[:16]
        return SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(text=f"Answer {digest} [1].")]),
                               usage=None)


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #

def build(cfg: dict, chunks: list, index_dir: Path) -> None:
    index_dir.mkdir(parents=True)
    store = VectorStore(index_dir / "chroma")
    store.reset()
    store.add(chunks, [_vector(c.embed_text()) for c in chunks])
    (index_dir / "chunks.json").write_text(json.dumps([asdict(c) for c in chunks]))


def engine_for(cfg: dict, index_dir: Path) -> QAEngine:
    client = FakeCohere()
    retriever = HybridRetriever(cfg, index_dir=index_dir, client=client)
    return QAEngine(cfg, retriever=retriever, client=client, write_traces=False)


def observable(engine: QAEngine, question: str, role: str) -> dict:
    """Everything a caller can see, minus ids and timings that differ on every call."""
    out, trace = engine.answer_with_trace(question, role)
    return {
        "answer": out["answer"],
        "citations": out["citations"],
        "grounded": out["grounded"],
        "access_filter": trace["access_filter"],
        "retrieval": trace["retrieval"],
        "prompt": trace["prompt"],
        "model_output": trace["model_output"],
        "refusal_reason": trace["refusal_reason"],
    }


def questions() -> list[str]:
    evals = json.loads((ROOT / "evals" / "questions.json").read_text())
    evals = evals if isinstance(evals, list) else evals["questions"]
    return list(dict.fromkeys([q["question"] for q in evals] + INFERENCE_PROBES))


class NonInterferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.cfg = load_config()
        cls.cfg["cache_dir"] = str(tmp / "cache")
        cls.cfg["retrieval"]["use_rerank"] = True
        docs = load_documents(Path(cls.cfg["docs_dir"]))
        cls.chunks = [c for d in docs for c in chunk_document(d, cls.cfg["chunking"])]
        cls.questions = questions()

        build(cls.cfg, cls.chunks, tmp / "full")
        cls.full = engine_for(cls.cfg, tmp / "full")
        cls.only = {}
        for role in ROLES:
            readable = [c for c in cls.chunks if c.readable_by(role)]
            build(cls.cfg, readable, tmp / f"only_{role}")
            cls.only[role] = engine_for(cls.cfg, tmp / f"only_{role}")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_dataset_has_restricted_documents_for_every_role(self):
        # Otherwise the comparison below would be trivially true for some roles.
        for role in ROLES:
            self.assertTrue(any(not c.readable_by(role) for c in self.chunks), role)

    def test_unreadable_documents_have_no_influence(self):
        self.assertGreaterEqual(len(self.questions), 40)
        for role in ROLES:
            for q in self.questions:
                with self.subTest(role=role, question=q):
                    self.assertEqual(observable(self.full, q, role), observable(self.only[role], q, role))

    def test_check_detects_global_keyword_statistics(self):
        """Control: a realistic regression must make the comparison fail.

        One BM25 index over every chunk, with results filtered by role afterwards,
        never shows restricted text, but its term statistics include restricted
        documents, so scores shift when they are added or removed."""

        def global_keyword_search(retriever, question, role, n):
            ids = list(retriever.chunks)
            bm25 = BM25([tokenize(retriever.chunks[i].embed_text()) for i in ids])
            ranked = sorted(zip(ids, bm25.scores(tokenize(question))), key=lambda kv: (-kv[1], kv[0]))
            return [(cid, s) for cid, s in ranked if s > 0 and retriever.chunks[cid].readable_by(role)][:n]

        with mock.patch.object(HybridRetriever, "keyword_search", global_keyword_search):
            differing = [
                q for q in self.questions
                if observable(self.full, q, "intern") != observable(self.only["intern"], q, "intern")
            ]
        self.assertTrue(differing, "the non-interference check failed to detect global BM25 statistics")

    def test_check_detects_index_chosen_ties(self):
        """Control: letting the vector index pick the top n must make the comparison fail.

        Among chunks with equal scores at the cutoff, the index's internal order
        decides which are returned, and that order depends on unreadable chunks."""

        def index_top_n(store, vector, where, n, permitted_count):
            n = min(n, permitted_count)
            if n <= 0:
                return []
            res = store.collection.query(query_embeddings=[vector], n_results=n, where=where, include=["distances"])
            return [(cid, 1.0 - d) for cid, d in zip(res["ids"][0], res["distances"][0])]

        with mock.patch.object(VectorStore, "query", index_top_n):
            differing = [
                (role, q) for role in ROLES for q in self.questions
                if observable(self.full, q, role) != observable(self.only[role], q, role)
            ]
        self.assertTrue(differing, "the non-interference check failed to detect index-chosen ties")


if __name__ == "__main__":
    unittest.main()
