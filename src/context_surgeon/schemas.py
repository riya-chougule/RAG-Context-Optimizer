from pydantic import BaseModel, Field


class Document(BaseModel):
    doc_id: str
    title: str
    text: str

    @property
    def formatted_text(self) -> str:
        return f"{self.title}: {self.text}" if self.title else self.text


class BenchmarkQuery(BaseModel):
    query_id: str
    text: str
    relevant_doc_ids: list[str] = Field(min_length=1)
    reference_answer: str | None = None


class ScoredDocument(BaseModel):
    document: Document
    score: float
    rank: int
    stage: str  # e.g., "dense", "bm25", "hybrid_rrf", "reranked", "surgeon"


class SurgeonOutput(BaseModel):
    query_id: str
    selected_documents: list[ScoredDocument]
    compressed_context: str
    original_tokens: int
    compressed_tokens: int
    removed_duplicates: int
    pruned_sentences: int
