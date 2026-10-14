import os
import numpy as np
import math
import src.models as models
import pandas as pd
from collections import defaultdict

CHECKPOINTS_PATH = "../models/"
DATA_FOLDER = f"../data/processed/2026-10-09 -- 15"
val_df = pd.read_parquet(f"{DATA_FOLDER}/val.parquet")
anime_df = pd.read_parquet(f"{DATA_FOLDER}/anime.parquet")

TOP_K_OPTIONS = [10, 20, 100]

def calculate_metrics(
    preds: dict[int, list],      # user_id -> список рекомендаций (один на пользователя)
    labels: dict[int, list[int]], # user_id -> все аниме из val этого пользователя
    ks: list[int],
) -> dict:
    metrics = {k: {"hit_rate": 0.0, "ndcg": 0.0, "recall": 0.0, "mrr": 0.0} for k in ks}

    users = [u for u in labels if u in preds]
    for uid in users:
        rel = set(labels[uid])
        pred = preds[uid]
        for k in ks:
            top_k = pred[:k]
            hits = [item for item in top_k if item in rel]

            metrics[k]["hit_rate"] += len(hits) > 0
            metrics[k]["recall"] += len(hits) / len(rel)

            if hits:
                first = top_k.index(hits[0]) + 1
                metrics[k]["mrr"] += 1 / first
                # для одного релевантного это NDCG; для нескольких — приближение
                metrics[k]["ndcg"] += 1 / math.log2(first + 1)

    n = len(users)
    for k in ks:
        for m in metrics[k]:
            metrics[k][m] /= n
    return metrics


def run_evaluation(model, val_df: pd.DataFrame, ks: list[int]) -> dict:
    # Sampling users to reduce evaluation time.
    users = val_df["user_id"].unique()
    rng = np.random.default_rng(111)
    sampled_users = rng.choice(users, size=min(10_000, len(users)), replace=False)

    rates_sorted = (
        val_df[val_df["user_id"].isin(sampled_users)]
        .sort_values(["user_id", "created_at"])
        .reset_index(drop=True)
    )

    max_k = max(ks)
    predictions = model.predict_batch(rates_sorted, max_k)
    labels = rates_sorted["anime_id"].tolist()

    return calculate_metrics(predictions, labels, ks)


if __name__ == "__main__":
    # 1) Popularity-based recommendation
    model = models.BaselinePopularityModel(val_df, anime_df)
    metrics = run_evaluation(model, val_df, TOP_K_OPTIONS)

    print("Popularity-based: \n")
    for k in TOP_K_OPTIONS:
        print(f"k={k}:", metrics[k])

    # 2) ALS
    checkpoint_path = os.path.join(CHECKPOINTS_PATH, "ALS/2026-10-14_08-28-40")
    model = models.ALS()
    model.load(path=checkpoint_path)
    metrics = run_evaluation(model, val_df, TOP_K_OPTIONS)

    print("ALS: \n")
    for k in TOP_K_OPTIONS:
        print(f"k={k}:", metrics[k])