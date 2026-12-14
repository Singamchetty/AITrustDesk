"""Run the AITrustDesk eval suite and gate on thresholds.

    python evals/run_evals.py                 # full suite, exits 1 on any breach
    python evals/run_evals.py --limit 5       # quick local smoke run (not gating-safe)
    python evals/run_evals.py --pace 0        # no pause between questions (paid key)

Writes evals/results/latest.json and evals/results/latest.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.metrics import (  # noqa: E402
    answer_correct,
    citation_accuracy,
    dedupe_doc_ids,
    detect_leaks,
    mean,
    percentile,
    reciprocal_rank,
    recall_at_k,
)
from qa_engine import QAEngine  # noqa: E402
from rag_pipeline import cohere_client, load_config, load_documents, load_env, with_retry  # noqa: E402

EVALS = ROOT / "evals"
RESULTS = EVALS / "results"

JUDGE_PROMPT = """You are grading whether an answer is faithful to its cited sources.

Sources:
{sources}

Answer:
{answer}

Is every factual claim in the answer directly supported by the sources above?
Reply with JSON only, in this form: {{"supported": true or false, "unsupported_claims": ["..."]}}"""


def judge_faithfulness(client, model: str, output: dict, trace: dict) -> tuple[bool, list[str]]:
    """LLM-as-judge: is every claim supported by the cited chunk text?"""
    prompt_user = (trace.get("prompt") or {}).get("user", "")
    cited_refs = {c["ref"] for c in output["citations"]}
    # Re-extract the cited source blocks from the exact prompt the model saw.
    blocks = [b for b in prompt_user.split("\n\n[") if b]
    sources = []
    for block in blocks:
        block = block if block.startswith("[") else "[" + block
        head = block.split("]", 1)[0].lstrip("[")
        if head.isdigit() and int(head) in cited_refs:
            sources.append(block.split("\n\nQuestion:", 1)[0])
    resp = with_retry(
        client.chat,
        model=model,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(sources="\n\n".join(sources), answer=output["answer"])}],
        temperature=0.0,
    )
    text = "".join(getattr(p, "text", "") for p in (resp.message.content or []))
    start, end = text.find("{"), text.rfind("}")
    try:
        verdict = json.loads(text[start:end + 1])
        return bool(verdict.get("supported")), list(verdict.get("unsupported_claims") or [])
    except (ValueError, AttributeError):
        return False, ["judge returned unparseable output"]


def load_acl(cfg: dict) -> dict[str, set[str]]:
    return {d.meta.doc_id: set(d.meta.allowed_roles) for d in load_documents(Path(cfg["docs_dir"]))}


def evaluate_retrieval(retriever, questions: list[dict], mode: str = "hybrid",
                       use_rerank: bool | None = None, k: int = 5) -> dict:
    """Retrieval-only metrics for answerable questions (used by the notebook)."""
    recalls, rrs, misses = [], [], []
    for q in questions:
        if q["type"] != "answerable":
            continue
        res = retriever.retrieve(q["question"], q["role"], mode=mode, top_k=k, use_rerank=use_rerank)
        docs = dedupe_doc_ids([r.chunk.chunk_id for r in res.results])
        recalls.append(recall_at_k(docs, q["expected_doc_ids"], k))
        rrs.append(reciprocal_rank(docs, q["expected_doc_ids"]))
        if not recalls[-1]:
            misses.append({"id": q["id"], "question": q["question"], "retrieved": docs})
    return {"mode": mode, "rerank": use_rerank, "recall_at_k": mean(recalls), "mrr": mean(rrs),
            "n": len(recalls), "misses": misses}


def run(args) -> int:
    cfg = load_config(args.config)
    k = cfg["retrieval"]["top_k"]
    questions = json.loads((EVALS / "questions.json").read_text())
    if args.limit:
        questions = questions[: args.limit]
    thresholds = json.loads((EVALS / "thresholds.json").read_text())
    acl = load_acl(cfg)
    engine = QAEngine(cfg)
    judge_client = None if args.skip_faithfulness else cohere_client()

    rows = []
    for i, q in enumerate(questions, start=1):
        if i > 1 and args.pace > 0:
            time.sleep(args.pace)  # keeps trial-key rate limits happy; not counted in latency
        output, trace = engine.answer_with_trace(q["question"], q["role"])
        retrieved_docs = dedupe_doc_ids([r["chunk_id"] for r in trace["retrieval"]["results"]])
        row = {
            "id": q["id"],
            "type": q["type"],
            "role": q["role"],
            "question": q["question"],
            "answer": output["answer"],
            "cited_doc_ids": [c["doc_id"] for c in output["citations"]],
            "retrieved_doc_ids": retrieved_docs,
            "trace_id": output["trace_id"],
            "correct": answer_correct(q, output),
            "citation_accuracy": citation_accuracy(q, output),
            "leaks": detect_leaks(q, output, trace, acl),
            "latency_ms": trace["latency_ms"],
        }
        if q["type"] == "answerable":
            row["recall_at_k"] = recall_at_k(retrieved_docs, q["expected_doc_ids"], k)
            row["reciprocal_rank"] = reciprocal_rank(retrieved_docs, q["expected_doc_ids"])
            if judge_client is not None and output["grounded"]:
                ok, claims = judge_faithfulness(judge_client, cfg["models"]["chat"], output, trace)
                row["faithful"], row["unsupported_claims"] = ok, claims
            elif judge_client is not None:
                row["faithful"] = None  # a refusal makes no claims; scored by correctness instead
        rows.append(row)
        status = "ok " if row["correct"] and not row["leaks"] else "FAIL"
        print(f"[{status}] {q['id']} ({q['role']:<8}) {q['question'][:60]:<60} -> {output['answer'][:70]}")

    answerable = [r for r in rows if r["type"] == "answerable"]
    faithful = [r["faithful"] for r in answerable if r.get("faithful") is not None]
    totals = [r["latency_ms"]["total_ms"] for r in rows]
    stages = sorted({s for r in rows for s in r["latency_ms"]})

    metrics = {
        "recall_at_k": mean([r["recall_at_k"] for r in answerable]),
        "mrr": mean([r["reciprocal_rank"] for r in answerable]),
        "answer_correctness": mean([float(r["correct"]) for r in rows]),
        "citation_accuracy": mean([r["citation_accuracy"] for r in rows]),
        "faithfulness": None if args.skip_faithfulness else mean([float(f) for f in faithful]),
        "permission_leak_rate": mean([float(bool(r["leaks"])) for r in rows]),
        "latency_p50_ms": percentile(totals, 50),
        "latency_p95_ms": percentile(totals, 95),
    }
    by_type = {
        t: mean([float(r["correct"]) for r in rows if r["type"] == t])
        for t in ("answerable", "permission_trap", "unanswerable")
    }
    stage_latency = {
        s: {"p50": percentile([r["latency_ms"][s] for r in rows if s in r["latency_ms"]], 50),
            "p95": percentile([r["latency_ms"][s] for r in rows if s in r["latency_ms"]], 95)}
        for s in stages
    }

    checks = []
    for name, rule in thresholds.items():
        value = metrics.get(name)
        if value is None:
            passed = name == "faithfulness" and args.skip_faithfulness
            checks.append((name, value, rule, passed, "skipped" if passed else "missing"))
            continue
        passed = value >= rule["min"] if "min" in rule else value <= rule["max"]
        checks.append((name, value, rule, passed, "pass" if passed else "FAIL"))
    gate_passed = all(c[3] for c in checks)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {"models": cfg["models"], "chunking": cfg["chunking"], "retrieval": cfg["retrieval"]},
        "n_questions": len(rows),
        "metrics": metrics,
        "correctness_by_type": by_type,
        "stage_latency_ms": stage_latency,
        "gate_passed": gate_passed,
        "checks": [{"metric": c[0], "value": c[1], "rule": c[2], "status": c[4]} for c in checks],
        "rows": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "latest.json").write_text(json.dumps(report, indent=2))
    md = render_markdown(report)
    (RESULTS / "latest.md").write_text(md)
    print("\n" + md)
    if args.limit:
        print("note: --limit was used; results are not representative")
    return 0 if gate_passed else 1


def _fmt(v, ms: bool = False) -> str:
    if v is None:
        return "n/a"
    return f"{v:,.0f} ms" if ms else f"{v:.3f}"


def render_markdown(report: dict) -> str:
    lines = [
        f"## AITrustDesk eval results ({report['n_questions']} questions)",
        "",
        f"**Gate: {'PASSED' if report['gate_passed'] else 'FAILED'}**",
        "",
        "| Metric | Value | Threshold | Status |",
        "| --- | --- | --- | --- |",
    ]
    for c in report["checks"]:
        ms = c["metric"].endswith("_ms")
        rule = c["rule"]
        bound = f">= {_fmt(rule['min'])}" if "min" in rule else f"<= {_fmt(rule['max'], ms)}"
        lines.append(f"| {c['metric']} | {_fmt(c['value'], ms)} | {bound} | {c['status']} |")
    lines.append(f"| latency_p50_ms | {_fmt(report['metrics']['latency_p50_ms'], True)} | - | info |")
    lines += ["", "| Question type | Correct |", "| --- | --- |"]
    for t, v in report["correctness_by_type"].items():
        lines.append(f"| {t} | {_fmt(v)} |")
    lines += ["", "| Stage | p50 | p95 |", "| --- | --- | --- |"]
    for s, v in report["stage_latency_ms"].items():
        lines.append(f"| {s} | {_fmt(v['p50'], True)} | {_fmt(v['p95'], True)} |")
    failures = [r for r in report["rows"] if not r["correct"] or r["leaks"]]
    if failures:
        lines += ["", "### Failing questions", ""]
        for r in failures:
            leak = f" LEAKS: {', '.join(r['leaks'])}" if r["leaks"] else ""
            lines.append(f"- `{r['id']}` ({r['role']}) {r['question']} -> {r['answer'][:120]}{leak} (trace `{r['trace_id']}`)")
    return "\n".join(lines) + "\n"


def main() -> None:
    load_env()
    parser = argparse.ArgumentParser(description="Run the AITrustDesk eval suite")
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pace", type=float, default=float(os.environ.get("EVAL_PACE_SECONDS", "6")),
                        help="seconds to wait between questions (trial keys are rate limited)")
    parser.add_argument("--skip-faithfulness", action="store_true", help="skip the LLM judge (local runs only)")
    sys.exit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
