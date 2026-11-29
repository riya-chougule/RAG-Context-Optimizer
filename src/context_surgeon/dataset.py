from pathlib import Path
from context_surgeon.schemas import BenchmarkQuery, Document


def load_corpus(path: str | Path = "data/benchmark/corpus.jsonl") -> list[Document]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [Document.model_validate_json(line) for line in f if line.strip()]


def load_queries(path: str | Path = "data/benchmark/queries.jsonl") -> list[BenchmarkQuery]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [BenchmarkQuery.model_validate_json(line) for line in f if line.strip()]
