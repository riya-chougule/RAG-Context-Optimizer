from sentence_transformers import CrossEncoder
from context_surgeon.schemas import ScoredDocument


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[ScoredDocument],
        top_k: int = 6,
    ) -> list[ScoredDocument]:
        if not candidates:
            return []

        # Multi-hop bridge detection: check if a candidate's title is mentioned in the top-3 passages
        seed_text = " ".join(c.document.text.lower() for c in candidates[:3])

        pairs = [(query, c.document.formatted_text) for c in candidates]
        raw_scores = self.model.predict(pairs)

        boosted: list[tuple[ScoredDocument, float]] = []
        for idx, (cand, sc) in enumerate(zip(candidates, raw_scores)):
            score = float(sc)
            title = cand.document.title.strip().lower()
            if idx >= 1 and len(title) >= 4 and title in seed_text:
                score += 4.5  # Boost linked 2nd-hop bridge article
            boosted.append((cand, score))

        rescored = sorted(boosted, key=lambda x: x[1], reverse=True)[:top_k]

        return [
            ScoredDocument(
                document=cand.document,
                score=score,
                rank=rank,
                stage="reranked",
            )
            for rank, (cand, score) in enumerate(rescored, start=1)
        ]
