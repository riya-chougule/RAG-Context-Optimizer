import time
import tiktoken
from context_surgeon.dataset import load_corpus, load_queries
from context_surgeon.retrievers.bm25 import BM25Retriever
from context_surgeon.retrievers.dense import DenseRetriever
from context_surgeon.retrievers.hybrid import HybridRetriever

ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(texts: list[str]) -> int:
    return sum(len(ENCODING.encode(t)) for t in texts)


def evaluate(name: str, retriever, queries, top_k: int = 10) -> None:
    recalls, full_hops, precisions, tokens, latencies = [], [], [], [], []

    for q in queries:
        t0 = time.perf_counter()
        results = retriever.retrieve(q.text, top_k=top_k)
        latencies.append((time.perf_counter() - t0) * 1000)

        retrieved_ids = {r.document.doc_id for r in results}
        gold_ids = set(q.relevant_doc_ids)
        hits = len(retrieved_ids & gold_ids)

        recalls.append(hits / len(gold_ids))
        full_hops.append(1.0 if hits == len(gold_ids) else 0.0)
        precisions.append(hits / len(results) if results else 0.0)
        tokens.append(count_tokens([r.document.formatted_text for r in results]))

    n = len(queries)
    print(
        f"{name:<16} | "
        f"Recall@{top_k}: {sum(recalls)/n:.3f} | "
        f"All-Hops@{top_k}: {sum(full_hops)/n:.3f} | "
        f"Prec@{top_k}: {sum(precisions)/n:.3f} | "
        f"Avg Tokens: {sum(tokens)/n:6.1f} | "
        f"Latency: {sum(latencies)/n:5.1f} ms"
    )


def main() -> None:
    print("Loading benchmark corpus and queries...")
    corpus = load_corpus()
    queries = load_queries()

    print("Building Dense (FAISS) and BM25 indexes...")
    dense = DenseRetriever(corpus)
    bm25 = BM25Retriever(corpus)
    hybrid = HybridRetriever(dense=dense, bm25=bm25, rrf_k=60, candidate_k=30)

    print("\n" + "=" * 92)
    print("BASELINE RETRIEVAL BENCHMARK (150 Multi-Hop Queries, 15,002 Documents)")
    print("=" * 92)
    evaluate("A. Dense (FAISS)", dense, queries, top_k=10)
    evaluate("B. BM25 (Sparse)", bm25, queries, top_k=10)
    evaluate("C. Hybrid (RRF)", hybrid, queries, top_k=10)
    print("=" * 92)


if __name__ == "__main__":
    main()
