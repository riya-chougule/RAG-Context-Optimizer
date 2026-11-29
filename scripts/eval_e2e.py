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

SAMPLE_SIZE = 30
RESULTS_PATH = Path("data/benchmark/e2e_results.json")


def main() -> None:
    corpus = load_corpus()
    doc_lookup = {d.doc_id: d for d in corpus}
    queries = load_queries()[:SAMPLE_SIZE]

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
        print(f"[{idx}/{SAMPLE_SIZE}] {q.text[:65]}...", flush=True)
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
            "surgeon_answer": gen_e.answer,
            "surgeon_score": verdict_e.score,
            "surgeon_prompt_tokens": gen_e.prompt_tokens,
            "surgeon_compressed_context": surg_out.compressed_context,
        })

    RESULTS_PATH.write_text(json.dumps(detailed_records, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"END-TO-END LLM BENCHMARK ({SAMPLE_SIZE} Multi-Hop Queries | gpt-4o-mini)")
    print("=" * 96)
    for key, s in summary.items():
        n = len(queries)
        print(
            f"{key:<18} | "
            f"Accuracy: {sum(s['correct'])/n*100:5.1f}% | "
            f"Avg Score: {sum(s['scores'])/n:.2f}/5 | "
            f"Prompt Tokens: {sum(s['prompt_tokens'])/n:6.1f} | "
            f"Total Cost: ${sum(s['cost']):.4f} | "
            f"LLM Lat: {sum(s['latency'])/n:6.1f} ms"
        )
    print("=" * 96)
    print(f"Detailed per-query logs saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
