import pyarrow.parquet as pq

files = {
    "CORPUS": "hotpotqa/corpus/corpus-00000-of-00001.parquet",
    "QUERIES": "hotpotqa/queries/queries-00000-of-00001.parquet",
}

for name, path in files.items():
    print(f"\n{'=' * 60}")
    print(f"{name} DATASET")
    print(f"{'=' * 60}")

    parquet_file = pq.ParquetFile(path)
    print("\nSchema:")
    print(parquet_file.schema)
    print("\nNumber of rows:")
    print(parquet_file.metadata.num_rows)
    print("\nSample records:")

    for batch in parquet_file.iter_batches(batch_size=2):
        for record in batch.to_pylist():
            print(record)
            print("-" * 40)
        break
