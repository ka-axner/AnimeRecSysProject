from pyarrow.lib import timestamp

import src.models as models
import pandas as pd
import numpy as np
from tqdm import tqdm


DATA_FOLDER = f"../data/processed/2026-10-09 -- 15"
rates_df = pd.read_parquet(f"{DATA_FOLDER}/val.parquet")
anime_df = pd.read_parquet(f"{DATA_FOLDER}/anime.parquet")
TOP_K_OPTIONS = [10, 20, 100]

def calculate_metrics(preds: list[list], labels: list, ks: list[int]):
    metrics = {k: {"hit_rate": 0, "ndcg": 0, "recall": 0, "mrr": 0} for k in ks}

    for pred, label in zip(preds, labels):
        for k in ks:
            top_k = pred[:k]
            metrics[k]["hit_rate"] += int(label in top_k)
            if label in top_k:
                rank = top_k.index(label) + 1
                metrics[k]["ndcg"] += 1 / __import__("math").log2(rank + 1)
                metrics[k]["mrr"] += 1 / rank
            # recall, ndcg по-хорошему требуют всех релевантных товаров
            metrics[k]["recall"] += int(label in top_k)

    n = len(preds)
    for k in ks:
        for m in metrics[k]:
            metrics[k][m] /= n
    return metrics


def run_evaluation(model, rates_df: pd.DataFrame, ks: list[int]) -> dict:
    # Важно: сортировка по пользователю и времени — инкрементальная история работает
    rates_sorted = rates_df.sort_values(["user_id", "created_at"]).reset_index(drop=True)

    max_k = max(ks)
    predictions = model.predict_batch(rates_sorted, max_k)
    labels = rates_sorted["anime_id"].tolist()

    return calculate_metrics(predictions, labels, ks)


if __name__ == "__main__":
    model = models.BaselinePopularityModel(rates_df, anime_df)
    metrics = run_evaluation(model, rates_df, TOP_K_OPTIONS)

    for k in TOP_K_OPTIONS:
        print(f"k={k}:", metrics[k])