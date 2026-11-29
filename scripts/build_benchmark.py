import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from context_surgeon.schemas import BenchmarkQuery, Document

SEED = 42
NUM_QUERIES = 150
TARGET_CORPUS_SIZE = 15_000

QRELS_PATH = Path("hotpotqa-qrels/test.tsv")
QUERIES_PATH = Path("hotpotqa/queries/queries-00000-of-00001.parquet")
CORPUS_PATH = Path("hotpotqa/corpus/corpus-00000-of-00001.parquet")
OUT_DIR = Path("data/benchmark")


def load_qrels(path: Path) -> dict[str, list[str]]:
    qrels: dict[str, list[str]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if int(row["score"]) > 0:
                qrels[row["query-id"]].append(str(row["corpus-id"]))
    return dict(qrels)


def main() -> None:
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load qrels and sample deterministic multi-hop queries
    qrels = load_qrels(QRELS_PATH)
    eligible_qids = sorted([qid for qid, docs in qrels.items() if len(docs) >= 2])
    sampled_qids = set(rng.sample(eligible_qids, k=min(NUM_QUERIES, len(eligible_qids))))
    print(f"Selected {len(sampled_qids)} multi-hop test queries.")

    # 2. Extract query texts from queries parquet
    queries_table = pq.read_table(QUERIES_PATH)
    benchmark_queries: list[BenchmarkQuery] = []
    for row in queries_table.to_pylist():
        qid = str(row["_id"])
        if qid in sampled_qids:
            benchmark_queries.append(
                BenchmarkQuery(
                    query_id=qid,
                    text=row["text"],
                    relevant_doc_ids=qrels[qid],
                )
            )

    gold_doc_ids = {
        doc_id for q in benchmark_queries for doc_id in q.relevant_doc_ids
    }
    print(f"Total unique gold supporting documents required: {len(gold_doc_ids)}")

    # 3. Stream corpus parquet to collect gold docs + random distractors
    corpus_pf = pq.ParquetFile(CORPUS_PATH)
    total_rows = corpus_pf.metadata.num_rows
    num_distractors_needed = max(0, TARGET_CORPUS_SIZE - len(gold_doc_ids))
    distractor_prob = num_distractors_needed / total_rows

    collected_docs: dict[str, Document] = {}
    for batch in corpus_pf.iter_batches(batch_size=50_000):
        for row in batch.to_pylist():
            doc_id = str(row["_id"])
            if doc_id in gold_doc_ids:
                collected_docs[doc_id] = Document(
                    doc_id=doc_id,
                    title=row.get("title") or "",
                    text=row["text"],
                )
            elif len(collected_docs) < TARGET_CORPUS_SIZE and rng.random() < distractor_prob:
                collected_docs[doc_id] = Document(
                    doc_id=doc_id,
                    title=row.get("title") or "",
                    text=row["text"],
                )

    missing_gold = gold_doc_ids - set(collected_docs.keys())
    assert not missing_gold, f"Missing gold docs: {missing_gold}"

    # 4. Write deterministic JSONL files
    corpus_list = sorted(collected_docs.values(), key=lambda d: d.doc_id)
    benchmark_queries.sort(key=lambda q: q.query_id)

    with (OUT_DIR / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for doc in corpus_list:
            f.write(doc.model_dump_json() + "\n")

    with (OUT_DIR / "queries.jsonl").open("w", encoding="utf-8") as f:
        for q in benchmark_queries:
            f.write(q.model_dump_json() + "\n")

    print(f"Saved {len(corpus_list)} documents to {OUT_DIR / 'corpus.jsonl'}")
    print(f"Saved {len(benchmark_queries)} queries to {OUT_DIR / 'queries.jsonl'}")

    sample_q = benchmark_queries[0]
    print("\nSample Benchmark Query:")
    print(json.dumps(sample_q.model_dump(), indent=2))
    for did in sample_q.relevant_doc_ids:
        print(f"  -> Gold Doc [{did}]: {collected_docs[did].title}")


if __name__ == "__main__":
    main()
