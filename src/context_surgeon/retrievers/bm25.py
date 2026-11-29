import re
from rank_bm25 import BM25Okapi
from context_surgeon.schemas import Document, ScoredDocument


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        tokenized_corpus = [_tokenize(doc.formatted_text) for doc in documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 10) -> list[ScoredDocument]:
        q_tokens = _tokenize(query)
        scores = self.bm25.get_scores(q_tokens)
        top_indices = scores.argsort()[::-1][:top_k]

        return [
            ScoredDocument(
                document=self.documents[int(idx)],
                score=float(scores[int(idx)]),
                rank=rank,
                stage="bm25",
            )
            for rank, idx in enumerate(top_indices, start=1)
        ]
