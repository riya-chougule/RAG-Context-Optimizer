import time
import tiktoken
from context_surgeon.dataset import load_corpus, load_queries
from context_surgeon.reranker import CrossEncoderReranker
from context_surgeon.retrievers.bm25 import BM25Retriever
from context_surgeon.retrievers.dense import DenseRetriever
from context_surgeon.retrievers.hybrid import HybridRetriever
from context_surgeon.surgeon import ContextSurgeon

ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(ENCODING.encode(text))


def main() -> None:
    print("Loading corpus and queries...", flush=True)
    corpus = load_corpus()
    queries = load_queries()

    print("Initializing retrievers, reranker, and surgeon...", flush=True)
    dense = DenseRetriever(corpus)
    bm25 = BM25Retriever(corpus)
    hybrid = HybridRetriever(dense=dense, bm25=bm25, rrf_k=60, candidate_k=30)
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    surgeon = ContextSurgeon(reranker=reranker.model, embedder=dense.model)

    stats = {
        name: {"recall": [], "all_hops": [], "prec": [], "tokens": [], "latency": []}
        for name in [
            "A. Dense (top-10)",
            "B. BM25 (top-10)",
            "C. Hybrid RRF (top-10)",
            "D. Hybrid + Rerank (top-5)",
            "E. Context Surgeon",
        ]
    }

    for idx, q in enumerate(queries, start=1):
        if idx % 30 == 0 or idx == 1:
            print(f"Processing query {idx}/{len(queries)}...", flush=True)
        gold = set(q.relevant_doc_ids)

        t0 = time.perf_counter()
        res_a = dense.retrieve(q.text, top_k=10)
        lat_a = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        res_b = bm25.retrieve(q.text, top_k=10)
        lat_b = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        res_c = hybrid.retrieve(q.text, top_k=10)
        lat_c = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        res_d = reranker.rerank(q.text, res_c, top_k=5)
        lat_d = lat_c + (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        surg_out = surgeon.operate(q.query_id, q.text, res_d)
        lat_e = lat_d + (time.perf_counter() - t0) * 1000

        runs = [
            ("A. Dense (top-10)", res_a, count_tokens("\n\n".join(r.document.formatted_text for r in res_a)), lat_a),
            ("B. BM25 (top-10)", res_b, count_tokens("\n\n".join(r.document.formatted_text for r in res_b)), lat_b),
            ("C. Hybrid RRF (top-10)", res_c, count_tokens("\n\n".join(r.document.formatted_text for r in res_c)), lat_c),
            ("D. Hybrid + Rerank (top-5)", res_d, count_tokens("\n\n".join(r.document.formatted_text for r in res_d)), lat_d),
            ("E. Context Surgeon", surg_out.selected_documents, surg_out.compressed_tokens, lat_e),
        ]

        for name, docs, tok, lat in runs:
            ret_ids = {d.document.doc_id for d in docs}
            hits = len(ret_ids & gold)
            stats[name]["recall"].append(hits / len(gold))
            stats[name]["all_hops"].append(1.0 if hits == len(gold) else 0.0)
            stats[name]["prec"].append(hits / len(docs) if docs else 0.0)
            stats[name]["tokens"].append(tok)
            stats[name]["latency"].append(lat)

    n = len(queries)
    baseline_tokens = sum(stats["C. Hybrid RRF (top-10)"]["tokens"]) / n

    print("\n" + "=" * 108)
    print("FULL RETRIEVAL & CONTEXT SURGEON BENCHMARK (150 Multi-Hop Queries)")
    print("=" * 108)
    for name, s in stats.items():
        avg_tok = sum(s["tokens"]) / n
        tok_delta = ((avg_tok - baseline_tokens) / baseline_tokens) * 100
        print(
            f"{name:<26} | "
            f"Recall: {sum(s['recall'])/n:.3f} | "
            f"All-Hops: {sum(s['all_hops'])/n:.3f} | "
            f"Prec: {sum(s['prec'])/n:.3f} | "
            f"Tokens: {avg_tok:5.1f} ({tok_delta:+5.1f}%) | "
            f"Lat: {sum(s['latency'])/n:5.1f} ms"
        )
    print("=" * 108)


if __name__ == "__main__":
    main()
