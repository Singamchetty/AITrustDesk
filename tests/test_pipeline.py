"""Offline tests for loading, access metadata, chunking, BM25 and fusion."""
import tempfile
import unittest
from pathlib import Path

from rag_pipeline import (
    BM25,
    ROLES,
    Document,
    chunk_fixed,
    chunk_structured,
    iter_document_paths,
    load_config,
    load_document,
    normalize_meta,
    normalize_role,
    parse_front_matter,
    reciprocal_rank_fusion,
    tokenize,
)

ROOT = Path(__file__).resolve().parent.parent


class AccessMetadataTests(unittest.TestCase):
    def test_missing_access_rules_default_to_most_restrictive(self):
        meta = normalize_meta({"doc_id": "x", "sensitivity": "public"}, Path("x.md"), "X")
        self.assertEqual(meta.sensitivity, "restricted")
        self.assertEqual(meta.allowed_roles, [])
        self.assertFalse(meta.acl_declared)

    def test_no_front_matter_at_all_is_unreadable(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "memo.md"
            p.write_text("# Secret memo\n\nSome text.\n")
            doc = load_document(p)
        self.assertEqual(doc.meta.allowed_roles, [])
        self.assertEqual(doc.meta.sensitivity, "restricted")
        self.assertEqual(doc.meta.title, "Secret memo")

    def test_all_group_expands_and_unknown_roles_are_dropped(self):
        meta = normalize_meta({"allowed_roles": ["all"], "sensitivity": "internal"}, Path("a.md"), "A")
        self.assertEqual(meta.allowed_roles, list(ROLES))
        meta = normalize_meta({"allowed_roles": ["finance", "ceo"], "sensitivity": "internal"}, Path("b.md"), "B")
        self.assertEqual(meta.allowed_roles, ["finance"])
        self.assertTrue(any("ceo" in w for w in meta.warnings))

    def test_only_unknown_roles_means_nobody(self):
        meta = normalize_meta({"allowed_roles": ["admins"], "sensitivity": "internal"}, Path("c.md"), "C")
        self.assertEqual(meta.allowed_roles, [])

    def test_invalid_sensitivity_becomes_restricted(self):
        meta = normalize_meta({"allowed_roles": ["hr"], "sensitivity": "secret"}, Path("d.md"), "D")
        self.assertEqual(meta.sensitivity, "restricted")

    def test_normalize_role(self):
        self.assertEqual(normalize_role(" Finance "), "finance")
        self.assertIsNone(normalize_role("admin"))
        self.assertIsNone(normalize_role(None))

    def test_front_matter_parsing(self):
        meta, body = parse_front_matter("---\ndoc_id: a\nallowed_roles: [hr, exec]\n---\n# T\n")
        self.assertEqual(meta, {"doc_id": "a", "allowed_roles": ["hr", "exec"]})
        self.assertEqual(body, "# T\n")


class DatasetTests(unittest.TestCase):
    def test_dataset_meets_brief(self):
        cfg = load_config()
        paths = iter_document_paths(Path(cfg["docs_dir"]))
        self.assertGreaterEqual(len(paths), 30)
        text_docs = [load_document(p) for p in paths if p.suffix == ".md"]
        departments = {d.meta.department for d in text_docs}
        self.assertGreaterEqual(len(departments - {"Unknown"}), 4)
        exec_or_finance_only = [d for d in text_docs if d.meta.allowed_roles and set(d.meta.allowed_roles) <= {"finance", "exec"}]
        self.assertTrue(exec_or_finance_only)
        for p in paths:
            if p.suffix in (".docx", ".pdf"):
                self.assertTrue(p.with_name(p.name + ".meta.json").exists(), f"{p} has no sidecar metadata")


SAMPLE = """# Travel and Expense Policy

Intro paragraph.

## Meals

Employees can claim up to $75 per day.

## Lodging

| Location | Cap |
| --- | --- |
| Standard | $250 |
| High-cost | $350 |

### Exceptions

Ask your VP.
"""


def _doc(text=SAMPLE):
    meta = normalize_meta({"doc_id": "hr_travel_policy", "title": "Travel and Expense Policy",
                           "allowed_roles": ["all"], "sensitivity": "internal"}, Path("t.md"), "T")
    return Document(meta=meta, text=text)


class ChunkingTests(unittest.TestCase):
    def test_heading_path_attached(self):
        chunks = chunk_structured(_doc())
        paths = [c.heading_path for c in chunks]
        self.assertIn("Travel and Expense Policy > Meals", paths)
        self.assertIn("Travel and Expense Policy > Lodging > Exceptions", paths)
        self.assertEqual(chunks[0].chunk_id, "hr_travel_policy:0")

    def test_tables_kept_intact(self):
        chunks = chunk_structured(_doc(), max_chars=40)  # smaller than the table
        table_chunks = [c for c in chunks if "| Location" in c.text]
        self.assertEqual(len(table_chunks), 1)
        self.assertIn("$350", table_chunks[0].text)

    def test_long_sections_split_on_sentences(self):
        long = "# T\n\n## S\n\n" + " ".join(f"Sentence number {i} is here." for i in range(100))
        chunks = chunk_structured(_doc(long), max_chars=200)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c.text) <= 200 for c in chunks))
        self.assertTrue(all(c.heading_path == "Travel and Expense Policy > T > S" or c.heading_path.endswith("S") for c in chunks))

    def test_chunks_inherit_access_metadata(self):
        for c in chunk_structured(_doc()):
            self.assertEqual(c.allowed_roles, list(ROLES))
            self.assertEqual(c.sensitivity, "internal")

    def test_fixed_chunking_ignores_structure(self):
        chunks = chunk_fixed(_doc(), size=80, overlap=10)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c.text) <= 80 for c in chunks))
        self.assertTrue(all(c.heading_path == "Travel and Expense Policy" for c in chunks))


class SearchTests(unittest.TestCase):
    def test_tokenize_keeps_numbers(self):
        self.assertEqual(tokenize("Q3 revenue was $48.2 million, 10,000 units"),
                         ["q3", "revenue", "48.2", "million", "10,000", "units"])

    def test_bm25_ranks_matching_doc_first(self):
        corpus = [tokenize("meal limit per day travel"), tokenize("password length policy"), tokenize("parental leave weeks")]
        scores = BM25(corpus).scores(tokenize("what is the password length"))
        self.assertEqual(max(range(3), key=scores.__getitem__), 1)

    def test_rrf_rewards_agreement(self):
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]], k=60)
        self.assertEqual(fused[0][0], "b")
        self.assertAlmostEqual(fused[0][1], 1 / 62 + 1 / 61)


if __name__ == "__main__":
    unittest.main()
