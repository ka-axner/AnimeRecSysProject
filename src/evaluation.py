import os
import numpy as np
import math
import src.models as models
import pandas as pd
from collections import defaultdict

CHECKPOINTS_PATH = "../models/"
DATA_FOLDER = f"../data/processed/2026-10-21_1"

train_df = pd.read_parquet(f"{DATA_FOLDER}/train.parquet", columns=["user_id", "ts_week", "anime_id", "is_positive"])
val_df = pd.read_parquet(f"{DATA_FOLDER}/val.parquet", columns=["user_id", "ts_week", "anime_id", "is_positive"])

# Отсеиваем negatives
train_df = train_df[train_df["is_positive"]]
val_df = val_df[val_df["is_positive"]]

Popularity_K = 600

ALS_K = 500
BM25_K = 100

TOP_K_OPTIONS = [ALS_K + BM25_K]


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

    known_users = getattr(model, "known_user_ids", None)
    if known_users is not None:
        rates_sorted = rates_sorted[rates_sorted["user_id"].isin(known_users)]

    known_items = getattr(model, "known_item_ids", None)
    if known_items is not None:
        rates_sorted = rates_sorted[rates_sorted["anime_id"].isin(known_items)]

    rates_sorted = rates_sorted.reset_index(drop=True)

    preds_rows = model.predict_batch(rates_sorted, max(ks))

    preds = {}                                   # первая строка юзера
    for row, uid in enumerate(rates_sorted["user_id"]):
        preds.setdefault(uid, preds_rows[row])

    labels = (
        rates_sorted.groupby("user_id")["anime_id"].apply(list)
        .to_dict()
    )

    return calculate_metrics(preds, labels, ks)


if __name__ == "__main__":
    als_checkpoint_path = os.path.join(CHECKPOINTS_PATH, "ALS/2026-10-21_22-39-09 0.3988")
    bm25_checkpoint_path = os.path.join(CHECKPOINTS_PATH, "BM25/2026-10-22_02-56-36 0.3674")

    popularity_model = models.BaselinePopularityModel(train_df, val_df)
    als_model = models.ALS(0, 0, 0)
    als_model.load(path=als_checkpoint_path)
    bm25_model = models.BM25(0, 0)
    bm25_model.load(path=bm25_checkpoint_path)

    """
    # 1) Popularity-based recommendation
    metrics = run_evaluation(popularity_model, val_df, TOP_K_OPTIONS)
    print("Popularity-based: \n")
    for k in TOP_K_OPTIONS:
        print(f"k={k}:", metrics[k])
    """

    # 2) ALS
    metrics = run_evaluation(als_model, val_df, TOP_K_OPTIONS)
    print("ALS: \n")
    for k in TOP_K_OPTIONS:
        print(f"k={k}:", metrics[k])

    # 3) ALS + BM25
    # Take 500 from als, 500 from bm25. Go through bm25 list. If and item already exists in als list, drop it.
    # If it doesn't merge it. Do it until all 500 places will be taken.
    als_BM25_model = models.HybridRetriever([(als_model, ALS_K), (bm25_model, BM25_K)])
    metrics = run_evaluation(als_BM25_model, val_df, TOP_K_OPTIONS)
    print("ALS(400) + BM25(200): \n")
    for k in TOP_K_OPTIONS:
        print(f"k={k}:", metrics[k])

    # 4) ALS + BM25 + Popularity
    # 5) ALS + BM25 + Popularity -> LightGBM
    # 6) ALS + BM25 + Popularity -> Wide&Deep