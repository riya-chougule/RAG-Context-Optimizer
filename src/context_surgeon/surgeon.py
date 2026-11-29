import re
import numpy as np
import tiktoken
from sentence_transformers import CrossEncoder, SentenceTransformer
from context_surgeon.schemas import ScoredDocument, SurgeonOutput

ENCODING = tiktoken.get_encoding("cl100k_base")


def _split_sentences(text: str) -> list[str]:
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in raw if len(s.strip()) > 15]


def _count_tokens(text: str) -> int:
    return len(ENCODING.encode(text))


class ContextSurgeon:
    def __init__(
        self,
        reranker: CrossEncoder,
        embedder: SentenceTransformer,
        doc_score_threshold: float = -4.5,
        dedup_sim_threshold: float = 0.85,
        sent_score_threshold: float = -5.5,
        max_docs: int = 5,
        min_sents_per_doc: int = 2,
    ) -> None:
        self.reranker = reranker
        self.embedder = embedder
        self.doc_score_threshold = doc_score_threshold
        self.dedup_sim_threshold = dedup_sim_threshold
        self.sent_score_threshold = sent_score_threshold
        self.max_docs = max_docs
        self.min_sents_per_doc = min_sents_per_doc

    def operate(
        self,
        query_id: str,
        query_text: str,
        reranked_docs: list[ScoredDocument],
    ) -> SurgeonOutput:
        original_text = "\n\n".join(d.document.formatted_text for d in reranked_docs)
        original_tokens = _count_tokens(original_text)

        if not reranked_docs:
            return SurgeonOutput(
                query_id=query_id,
                selected_documents=[],
                compressed_context="",
                original_tokens=0,
                compressed_tokens=0,
                removed_duplicates=0,
                pruned_sentences=0,
            )

        # 1. Adaptive relevance gate (keep top 3 unconditionally for multi-hop safety)
        gated: list[ScoredDocument] = []
        for idx, doc in enumerate(reranked_docs[: self.max_docs]):
            if idx < 3 or doc.score >= self.doc_score_threshold:
                gated.append(doc)

        # 2. Semantic deduplication across surviving passages
        doc_texts = [d.document.formatted_text for d in gated]
        embs = self.embedder.encode(doc_texts, normalize_embeddings=True)

        deduped: list[ScoredDocument] = []
        kept_embs: list[np.ndarray] = []
        removed_duplicates = 0

        for doc, emb in zip(gated, embs):
            if any(float(np.dot(emb, k_emb)) >= self.dedup_sim_threshold for k_emb in kept_embs):
                removed_duplicates += 1
                continue
            deduped.append(doc)
            kept_embs.append(emb)

        # 3. Multi-hop safe sentence compression (always keep lead sentence + top-scoring sentences)
        compressed_blocks: list[str] = []
        final_docs: list[ScoredDocument] = []
        pruned_sentences = 0

        for rank, sdoc in enumerate(deduped, start=1):
            sentences = _split_sentences(sdoc.document.text)
            if len(sentences) <= self.min_sents_per_doc:
                kept_sents = sentences or [sdoc.document.text]
            else:
                pairs = [(query_text, f"{sdoc.document.title}: {s}") for s in sentences]
                sent_scores = self.reranker.predict(pairs)

                must_keep = {0} | set(np.argsort(sent_scores)[-self.min_sents_per_doc :].tolist())
                kept_sents = []
                for i, (sent, sc) in enumerate(zip(sentences, sent_scores)):
                    if i in must_keep or float(sc) >= self.sent_score_threshold:
                        kept_sents.append(sent)
                    else:
                        pruned_sentences += 1

            compressed_body = " ".join(kept_sents)
            title_prefix = f"[{sdoc.document.title}] " if sdoc.document.title else ""
            compressed_blocks.append(f"{title_prefix}{compressed_body}")

            final_docs.append(
                ScoredDocument(
                    document=sdoc.document.model_copy(update={"text": compressed_body}),
                    score=sdoc.score,
                    rank=rank,
                    stage="surgeon",
                )
            )

        compressed_context = "\n\n".join(compressed_blocks)
        compressed_tokens = _count_tokens(compressed_context)

        return SurgeonOutput(
            query_id=query_id,
            selected_documents=final_docs,
            compressed_context=compressed_context,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            removed_duplicates=removed_duplicates,
            pruned_sentences=pruned_sentences,
        )
