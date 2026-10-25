import sqlite3

from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


RAW_DIR = Path("../../data/raw")
SNAPSHOT_DATE = datetime.now().strftime("%Y-%m-%d")
CHUNK_SIZE = 400_000  # строк за один запрос к БД

TABLES = {
    "anime": "SELECT id, name, kind, score, episodes, aired_on, rating, genres, studios FROM anime",
    "users": "SELECT id FROM users",
    "users_rates": "SELECT user_id, rate_id, anime_id, created_at, score, status FROM users_rates",
}

DTYPES = {
    "users": {
        "id": "Int64",
    },
    "anime": {
        "id": "Int64",
        "name": "string",
        "kind": "string",
        "score": "Float64",
        "episodes": "Int64",
        "aired_on": "string",
        "rating": "string",
        "genres": "string",
        "studios": "string",

    },
    "users_rates": {
        "user_id": "Int64",
        "rate_id": "Int64",
        "anime_id": "Int64",
        "created_at": "string",
        "score": "Float64",
        "status": "string",
    },
}


def extract_table(conn, table: str, query: str) -> tuple[int, Path]:
    """Выгружает таблицу по чанкам (в памяти один чанк, не вся таблица)."""
    out_path = RAW_DIR / f"{table}_{SNAPSHOT_DATE}.parquet"
    writer = None
    total_rows = 0

    for chunk in pd.read_sql(query, conn, chunksize=CHUNK_SIZE):
        arrow_table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_path, arrow_table.schema)
        writer.write_table(arrow_table)
        total_rows += len(chunk)
        print(f"  выгружено {total_rows:,} строк...", end="\r")

    if writer is None:
        raise RuntimeError(f"Таблица {table} пустая или недоступна")
    writer.close()
    return total_rows, out_path


def main():
    conn = sqlite3.connect("C:/Projects/Anime/database/shiki.db")
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Снапшот {SNAPSHOT_DATE} → {RAW_DIR}/\n")
    summary = []
    for table, query in TABLES.items():
        print(f"[{table}]")
        rows, path = extract_table(conn, table, query)
        size_mb = path.stat().st_size / 1024**2
        summary.append((path.name, rows, size_mb))
        print(f"  готово: {rows:,} строк, {size_mb:.1f} МБ → {path.name}\n")

    print("Итог:\n")
    for name, rows, size_mb in summary:
        print(f"{name:35} {rows:>12,} строк   {size_mb:8.1f} МБ")

    conn.close()
if __name__ == "__main__":
    main()