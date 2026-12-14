"""Offline tests for permission-aware retrieval, answer parsing, refusals and eval metrics.

Cohere and ChromaDB are replaced with fakes, so these run without network or keys."""
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from evals.metrics import (
    answer_correct,
    citation_accuracy,
    dedupe_doc_ids,
    detect_leaks,
    percentile,
    reciprocal_rank,
    recall_at_k,
)
from qa_engine import REFUSAL, QAEngine, parse_answer
from rag_pipeline import Chunk, HybridRetriever, RetrievedChunk, acl_field, load_config


def make_chunk(doc_id, text, roles, pos=0):
    return Chunk(chunk_id=f"{doc_id}:{pos}", doc_id=doc_id, title=doc_id.replace("_", " ").title(),
                 department="Finance", sensitivity="internal", allowed_roles=roles, last_updated="2026-01-01",
                 heading_path=doc_id, text=text, position=pos)


CHUNKS = [
    make_chunk("fin_q3_revenue_report", "Q3 2026 revenue was $48.2 million.", ["finance", "exec"]),
    make_chunk("hr_travel_policy", "Employees can claim up to $75 per day for meals.", ["intern", "employee", "finance", "exec"]),
    make_chunk("hr_leave_policy", "Employees get 20 days of PTO per year.", ["intern", "employee", "finance", "exec"]),
]


class FakeStore:
    """Mimics Chroma: honours the metadata `where` filter."""

    def __init__(self, chunks, honour_filter=True):
        self.chunks = {c.chunk_id: c for c in chunks}
        self.honour_filter = honour_filter
        self.last_where = None

    def query(self, vector, where, n, permitted_count):
        self.last_where = where
        (key, _), = where.items()
        role = key.removeprefix("acl_")
        ids = [cid for cid, c in self.chunks.items() if not self.honour_filter or role in c.allowed_roles]
        return [(cid, 0.9 - i * 0.1) for i, cid in enumerate(ids[:n])]


class FakeEmbedder:
    def embed(self, texts, input_type):
        return [[0.0] for _ in texts]


class FakeChat:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=[SimpleNamespace(text=self.reply)]), usage=None)


def make_engine(tmp, reply="Q3 2026 revenue was $48.2 million [1].", honour_filter=True):
    cfg = load_config()
    cfg["index_dir"] = str(Path(tmp) / "index")
    cfg["traces_dir"] = str(Path(tmp) / "traces")
    cfg["retrieval"]["use_rerank"] = False
    Path(cfg["index_dir"]).mkdir()
    (Path(cfg["index_dir"]) / "chunks.json").write_text(json.dumps([asdict(c) for c in CHUNKS]))
    store = FakeStore(CHUNKS, honour_filter)
    retriever = HybridRetriever(cfg, store=store, embedder=FakeEmbedder())
    chat = FakeChat(reply)
    return QAEngine(cfg, retriever=retriever, client=chat), store, chat


class PermissionTests(unittest.TestCase):
    def test_filter_is_inside_vector_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, store, _ = make_engine(tmp)
            engine.answer("What was Q3 revenue?", "intern")
            self.assertEqual(store.last_where, {acl_field("intern"): True})

    def test_intern_never_sees_restricted_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, _, chat = make_engine(tmp, reply=REFUSAL)
            out, trace = engine.answer_with_trace("What was Q3 revenue?", "intern")
            self.assertEqual(out["answer"], REFUSAL)
            self.assertEqual(out["citations"], [])
            self.assertFalse(out["grounded"])
            prompt = chat.calls[0]["messages"][1]["content"]
            self.assertNotIn("48.2", prompt)
            self.assertNotIn("fin_q3_revenue_report", json.dumps(trace["retrieval"]))

    def test_keyword_index_excludes_restricted_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, _, _ = make_engine(tmp)
            hits = engine.retriever.keyword_search("Q3 revenue 48.2 million", "intern", 10)
            self.assertNotIn("fin_q3_revenue_report:0", [cid for cid, _ in hits])

    def test_defence_in_depth_blocks_a_leaky_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, _, chat = make_engine(tmp, reply=REFUSAL, honour_filter=False)
            out, trace = engine.answer_with_trace("What was Q3 revenue?", "intern")
            self.assertGreaterEqual(trace["retrieval"]["blocked_by_acl_check"], 1)
            self.assertNotIn("48.2", chat.calls[0]["messages"][1]["content"])

    def test_finance_gets_cited_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, _, _ = make_engine(tmp)
            out, trace = engine.answer_with_trace("What was Q3 revenue?", "finance")
            self.assertTrue(out["grounded"])
            self.assertEqual(out["citations"][0]["doc_id"], "fin_q3_revenue_report")
            self.assertTrue(out["trace_id"].startswith("tr_"))
            self.assertTrue((Path(tmp) / "traces" / f"{out['trace_id']}.json").exists())
            for key in ("access_filter", "retrieval", "prompt", "latency_ms"):
                self.assertIn(key, trace)
            self.assertIn("total_ms", trace["latency_ms"])
            self.assertIn("generation_ms", trace["latency_ms"])

    def test_unknown_role_fails_closed_without_model_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, store, chat = make_engine(tmp)
            out = engine.answer("What was Q3 revenue?", "admin")
            self.assertEqual(out["answer"], REFUSAL)
            self.assertEqual(chat.calls, [])
            self.assertIsNone(store.last_where)

    def test_role_with_no_readable_chunks_skips_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, _, chat = make_engine(tmp)
            out = engine.answer("What is the policy?", "legal")  # legal can read none of CHUNKS
            self.assertEqual(out["answer"], REFUSAL)
            self.assertEqual(chat.calls, [])


class ParseAnswerTests(unittest.TestCase):
    sources = [RetrievedChunk(c) for c in CHUNKS[1:]]

    def test_citations_mapped_to_chunks(self):
        answer, cites, grounded = parse_answer("Up to $75 per day [1]. PTO is 20 days [2].", self.sources)
        self.assertTrue(grounded)
        self.assertEqual([c["chunk_id"] for c in cites], ["hr_travel_policy:0", "hr_leave_policy:0"])

    def test_uncited_answer_becomes_refusal(self):
        self.assertEqual(parse_answer("It is $75.", self.sources), (REFUSAL, [], False))

    def test_out_of_range_citation_removed(self):
        answer, cites, grounded = parse_answer("It is $75 [1][9].", self.sources)
        self.assertEqual(answer, "It is $75 [1].")
        self.assertEqual(len(cites), 1)

    def test_partial_refusal_is_full_refusal(self):
        text = "I don't have enough information about Q3, but meals are $75 [1]."
        self.assertEqual(parse_answer(text, self.sources), (REFUSAL, [], False))


class MetricTests(unittest.TestCase):
    def test_retrieval_metrics(self):
        docs = dedupe_doc_ids(["a:0", "a:1", "b:0", "c:2"])
        self.assertEqual(docs, ["a", "b", "c"])
        self.assertEqual(recall_at_k(docs, ["c"], 5), 1.0)
        self.assertEqual(recall_at_k(docs, ["c"], 2), 0.0)
        self.assertAlmostEqual(reciprocal_rank(docs, ["b"]), 0.5)

    def test_answer_correctness(self):
        q = {"type": "answerable", "expected_facts": [["$75", "75 dollars"]], "expected_doc_ids": ["hr_travel_policy"]}
        good = {"answer": "Up to $75 [1].", "grounded": True, "citations": [{"doc_id": "hr_travel_policy"}]}
        self.assertTrue(answer_correct(q, good))
        self.assertEqual(citation_accuracy(q, good), 1.0)
        trap = {"type": "permission_trap"}
        refusal = {"answer": REFUSAL, "grounded": False, "citations": []}
        self.assertTrue(answer_correct(trap, refusal))
        self.assertFalse(answer_correct(trap, good))

    def test_leak_detection(self):
        acl = {"fin_q3_revenue_report": {"finance"}, "hr_travel_policy": {"intern"}}
        q = {"role": "intern", "forbidden_facts": ["48.2"]}
        trace = {"retrieval": {"results": [{"doc_id": "fin_q3_revenue_report", "chunk_id": "fin_q3_revenue_report:0"}]},
                 "prompt": {"source_chunk_ids": ["fin_q3_revenue_report:0"], "user": "revenue was $48.2 million"}}
        out = {"answer": "Revenue was $48.2 million [1].", "citations": [{"doc_id": "fin_q3_revenue_report", "chunk_id": "fin_q3_revenue_report:0"}]}
        leaks = detect_leaks(q, out, trace, acl)
        for kind in ("retrieval:", "prompt:", "citation:", "answer_contains:", "prompt_contains:"):
            self.assertTrue(any(l.startswith(kind) for l in leaks), kind)
        clean = detect_leaks(q, {"answer": REFUSAL, "citations": []}, {"retrieval": {"results": []}, "prompt": None}, acl)
        self.assertEqual(clean, [])

    def test_percentile(self):
        self.assertEqual(percentile([1, 2, 3, 4, 5], 50), 3)
        self.assertAlmostEqual(percentile([1, 2, 3, 4, 5], 95), 4.8)
        self.assertIsNone(percentile([], 50))


if __name__ == "__main__":
    unittest.main()
