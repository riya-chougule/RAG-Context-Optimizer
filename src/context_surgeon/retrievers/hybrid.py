from collections import defaultdict
from context_surgeon.retrievers.bm25 import BM25Retriever
from context_surgeon.retrievers.dense import DenseRetriever
from context_surgeon.schemas import Document, ScoredDocument


class HybridRetriever:
    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        rrf_k: int = 60,
        candidate_k: int = 30,
    ) -> None:
        self.dense = dense
        self.bm25 = bm25
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def retrieve(self, query: str, top_k: int = 10) -> list[ScoredDocument]:
        dense_hits = self.dense.retrieve(query, top_k=self.candidate_k)
        bm25_hits = self.bm25.retrieve(query, top_k=self.candidate_k)

        rrf_scores: dict[str, float] = defaultdict(float)
        doc_map: dict[str, Document] = {}

        for hit in dense_hits:
            did = hit.document.doc_id
            doc_map[did] = hit.document
            rrf_scores[did] += 1.0 / (self.rrf_k + hit.rank)

        for hit in bm25_hits:
            did = hit.document.doc_id
            doc_map[did] = hit.document
            rrf_scores[did] += 1.0 / (self.rrf_k + hit.rank)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            ScoredDocument(
                document=doc_map[did],
                score=score,
                rank=rank,
                stage="hybrid_rrf",
            )
            for rank, (did, score) in enumerate(ranked, start=1)
        ]
