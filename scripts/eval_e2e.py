import argparse
import json
from pathlib import Path
from context_surgeon.dataset import load_corpus, load_queries
from context_surgeon.evaluator import AnswerJudge
from context_surgeon.generator import GroundedGenerator
from context_surgeon.reranker import CrossEncoderReranker
from context_surgeon.retrievers.bm25 import BM25Retriever
from context_surgeon.retrievers.dense import DenseRetriever
from context_surgeon.retrievers.hybrid import HybridRetriever
from context_surgeon.surgeon import ContextSurgeon


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end LLM benchmark for RAG Context Surgeon")
    parser.add_argument("--offset", type=int, default=0, help="Start index in queries.jsonl (default: 0)")
    parser.add_argument("--sample-size", type=int, default=30, help="Number of queries to evaluate (default: 30)")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/benchmark/e2e_results.json"),
        help="Path to save detailed JSON results",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpus = load_corpus()
    doc_lookup = {d.doc_id: d for d in corpus}

    all_queries = load_queries()
    queries = all_queries[args.offset : args.offset + args.sample_size]
    total = len(queries)

    dense = DenseRetriever(corpus)
    bm25 = BM25Retriever(corpus)
    hybrid = HybridRetriever(dense=dense, bm25=bm25, rrf_k=60, candidate_k=30)
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    surgeon = ContextSurgeon(reranker=reranker.model, embedder=dense.model)

    generator = GroundedGenerator(model="gpt-4o-mini")
    judge = AnswerJudge(model="gpt-4o-mini")

    summary = {
        "Hybrid_Top10": {"scores": [], "correct": [], "prompt_tokens": [], "cost": [], "latency": []},
        "Context_Surgeon": {"scores": [], "correct": [], "prompt_tokens": [], "cost": [], "latency": []},
    }
    detailed_records = []

    for idx, q in enumerate(queries, start=1):
        print(f"[{idx}/{total} | Q#{args.offset + idx}] {q.text[:65]}...", flush=True)
        gold_docs = [doc_lookup[did] for did in q.relevant_doc_ids if did in doc_lookup]

        # Pipeline C: Raw Hybrid RRF (top-10)
        hybrid_docs = hybrid.retrieve(q.text, top_k=10)
        hybrid_ctx = "\n\n".join(f"[{d.document.title}] {d.document.text}" for d in hybrid_docs)
        gen_c = generator.generate(q.text, hybrid_ctx)
        verdict_c = judge.grade(q.text, gold_docs, gen_c.answer)

        # Pipeline E: Hybrid -> Rerank -> Context Surgeon
        reranked_docs = reranker.rerank(q.text, hybrid_docs, top_k=6)
        surg_out = surgeon.operate(q.query_id, q.text, reranked_docs)
        gen_e = generator.generate(q.text, surg_out.compressed_context)
        verdict_e = judge.grade(q.text, gold_docs, gen_e.answer)

        for key, gen, verd in [
            ("Hybrid_Top10", gen_c, verdict_c),
            ("Context_Surgeon", gen_e, verdict_e),
        ]:
            summary[key]["scores"].append(verd.score)
            summary[key]["correct"].append(1.0 if verd.is_correct else 0.0)
            summary[key]["prompt_tokens"].append(gen.prompt_tokens)
            summary[key]["cost"].append(gen.cost_usd)
            summary[key]["latency"].append(gen.latency_ms)

        detailed_records.append({
            "query_id": q.query_id,
            "question": q.text,
            "hybrid_answer": gen_c.answer,
            "hybrid_score": verdict_c.score,
            "hybrid_prompt_tokens": gen_c.prompt_tokens,
            "hybrid_latency_ms": gen_c.latency_ms,
            "surgeon_answer": gen_e.answer,
            "surgeon_score": verdict_e.score,
            "surgeon_prompt_tokens": gen_e.prompt_tokens,
            "surgeon_latency_ms": gen_e.latency_ms,
            "surgeon_compressed_context": surg_out.compressed_context,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(detailed_records, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"END-TO-END LLM BENCHMARK (Queries {args.offset + 1}..{args.offset + total} | gpt-4o-mini)")
    print("=" * 96)
    for key, s in summary.items():
        print(
            f"{key:<18} | "
            f"Accuracy: {sum(s['correct'])/total*100:5.1f}% | "
            f"Avg Score: {sum(s['scores'])/total:.2f}/5 | "
            f"Prompt Tokens: {sum(s['prompt_tokens'])/total:6.1f} | "
            f"Total Cost: ${sum(s['cost']):.4f} | "
            f"LLM Lat: {sum(s['latency'])/total:6.1f} ms"
        )
    print("=" * 96)
    print(f"Detailed per-query logs saved to {args.output}")


if __name__ == "__main__":
    main()
