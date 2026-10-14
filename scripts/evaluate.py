import os

from pyarrow.lib import timestamp

import src.models as models
import pandas as pd

CHECKPOINTS_PATH = "../models/"
DATA_FOLDER = f"../data/processed/2026-10-09 -- 15"
val_df = pd.read_parquet(f"{DATA_FOLDER}/val.parquet")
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


def run_evaluation(model, val_df: pd.DataFrame, ks: list[int]) -> dict:
    # Важно: сортировка по пользователю и времени — инкрементальная история работает
    rates_sorted = val_df.sort_values(["user_id", "created_at"]).reset_index(drop=True)

    # Sampling to reduce evaluation time
    rates_sorted = rates_sorted.sample(n=200_000, random_state=111)

    max_k = max(ks)
    predictions = model.predict_batch(rates_sorted, max_k)
    labels = rates_sorted["anime_id"].tolist()

    return calculate_metrics(predictions, labels, ks)


if __name__ == "__main__":
    # 1) Popularity-based recommendation
    #model = models.BaselinePopularityModel(val_df, anime_df)
    #metrics = run_evaluation(model, val_df, TOP_K_OPTIONS)

    #print("Popularity-based: \n")
    #for k in TOP_K_OPTIONS:
    #    print(f"k={k}:", metrics[k])

    # 2) ALS
    checkpoint_path = os.path.join(CHECKPOINTS_PATH, "ALS/2026-10-14_08-02-57")
    model = models.ALS()
    model.load(path=checkpoint_path)
    metrics = run_evaluation(model, val_df, TOP_K_OPTIONS)

    print("ALS: \n")
    for k in TOP_K_OPTIONS:
        print(f"k={k}:", metrics[k])