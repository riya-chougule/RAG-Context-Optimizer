from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from context_surgeon.schemas import Document, ScoredDocument


class DenseRetriever:
    def __init__(
        self,
        documents: list[Document],
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str | Path = "data/cache",
    ) -> None:
        self.documents = documents
        self.model = SentenceTransformer(model_name)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        emb_path = self.cache_dir / f"dense_{len(documents)}.npy"
        if emb_path.exists():
            embeddings = np.load(emb_path)
        else:
            texts = [doc.formatted_text for doc in documents]
            embeddings = self.model.encode(
                texts,
                batch_size=128,
                show_progress_bar=True,
                normalize_embeddings=True,
            ).astype("float32")
            np.save(emb_path, embeddings)

        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def retrieve(self, query: str, top_k: int = 10) -> list[ScoredDocument]:
        q_emb = self.model.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(q_emb, top_k)

        results: list[ScoredDocument] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if idx == -1:
                continue
            results.append(
                ScoredDocument(
                    document=self.documents[int(idx)],
                    score=float(score),
                    rank=rank,
                    stage="dense",
                )
            )
        return results
