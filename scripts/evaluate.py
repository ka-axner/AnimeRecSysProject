import os
import numpy as np
import math
import src.models as models
import pandas as pd
from collections import defaultdict

CHECKPOINTS_PATH = "../models/"
DATA_FOLDER = f"../data/processed/2026-10-21_1"
val_df = pd.read_parquet(f"{DATA_FOLDER}/val.parquet", columns=["user_id", "ts_week", "anime_id", "is_positive"])
anime_df = pd.read_parquet(f"{DATA_FOLDER}/anime.parquet")

# Отсеиваем negatives
val_df = val_df[val_df["is_positive"]]

TOP_K_OPTIONS = [100, 200]


def hit_rate_at_k(model, train_matrix, val_matrix, k):
    hits, total = 0, 0
    for u in range(val_matrix.shape[0]):
        liked = val_matrix[u].indices          # релевантные в val
        if liked.size == 0:
            continue
        ids, _ = model.recommend(u, train_matrix[u], N=k,
                                 filter_already_liked_items=True)
        hits += int(len(np.intersect1d(ids, liked)) > 0)
        total += 1
    return hits / total


def recall_at_k(model, train_matrix, val_matrix, k):
    recalls, total = 0.0, 0
    for u in range(val_matrix.shape[0]):
        liked = val_matrix[u].indices          # релевантные в val
        if liked.size == 0:
            continue
        ids, _ = model.recommend(u, train_matrix[u], N=k,
                                 filter_already_liked_items=True)
        recalls += len(np.intersect1d(ids, liked)) / liked.size
        total += 1
    return recalls / total


def calculate_metrics(
    preds: dict[int, list],      # user_id -> список рекомендаций (один на пользователя)
    labels: dict[int, list[int]], # user_id -> все аниме из val этого пользователя
    ks: list[int],
) -> dict:
    metrics = {k: {"hit_rate": 0.0, "ndcg": 0.0, "recall": 0.0, "mrr": 0.0} for k in ks}

    users = [u for u in labels if u in preds and labels[u]]
    for uid in users:
        rel = set(labels[uid])
        pred = preds[uid]
        pred = list(dict.fromkeys(pred)) # Deduplication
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
    users = val_df["user_id"].unique()
    rng = np.random.default_rng(111)
    sampled_users = rng.choice(users, size=min(10_000, len(users)), replace=False)

    rates_sorted = (
        val_df[val_df["user_id"].isin(sampled_users)]
        .sort_values(["user_id", "ts_week"])
        .reset_index(drop=True)
    )

    preds_rows = model.predict_batch(rates_sorted, max(ks))

    preds = {}                                   # первая строка юзера
    for row, uid in enumerate(rates_sorted["user_id"]):
        preds.setdefault(uid, preds_rows[row])

    labels = rates_sorted.groupby("user_id")["anime_id"].apply(list).to_dict()

    return calculate_metrics(preds, labels, ks)


if __name__ == "__main__":
    # 1) Popularity-based recommendation
    model = models.BaselinePopularityModel(val_df, anime_df)
    metrics = run_evaluation(model, val_df, TOP_K_OPTIONS)

    print("Popularity-based: \n")
    for k in TOP_K_OPTIONS:
        print(f"k={k}:", metrics[k])

    # 2) ALS
    checkpoint_path = os.path.join(CHECKPOINTS_PATH, "ALS/2026-10-14_08-28-40")
    model = models.ALS(0, 0, 0)
    model.load(path=checkpoint_path)
    metrics = run_evaluation(model, val_df, TOP_K_OPTIONS)

    print("ALS: \n")
    for k in TOP_K_OPTIONS:
        print(f"k={k}:", metrics[k])