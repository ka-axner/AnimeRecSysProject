import src.config as config
import mlflow
from datetime import datetime
import os
import numpy as np
import math
import src.models as models
import pandas as pd
from collections import defaultdict
from src.utils import flatten_k_metrics, git_hash, _group_cols

config.init_mlflow()
CHECKPOINTS_PATH = "../models/"
DATA_FOLDER = f"../data/processed/2026-10-21_1"

Popularity_K = 200

ALS_K = 150
BM25_K = 50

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
    preds: dict,        # group_id -> список рекомендаций (group_id = user или (user, week))
    labels: dict,       # group_id -> все релевантные
    ks: list[int],
) -> dict:
    metrics = {k: {"hit_rate": 0.0, "ndcg": 0.0, "recall": 0.0, "mrr": 0.0} for k in ks}
    per_user = []

    groups = [g for g in labels if g in preds and labels[g]]
    for gid in groups:
        rel = set(labels[gid])
        pred = list(dict.fromkeys(preds[gid]))          # дедупликация

        for k in ks:
            top_k = pred[:k]
            ranks = [i + 1 for i, it in enumerate(top_k) if it in rel]  # позиции с 1
            n_hits = len(ranks)

            metrics[k]["hit_rate"] += n_hits > 0
            metrics[k]["recall"] += n_hits / len(rel)
            if ranks:
                metrics[k]["mrr"] += 1 / ranks[0]        # MRR — по определению первый релевант

            # честный binary NDCG
            dcg  = sum(1 / math.log2(r + 1) for r in ranks)
            idcg = sum(1 / math.log2(r + 1)
                       for r in range(1, min(len(rel), k) + 1))
            metrics[k]["ndcg"] += dcg / idcg

            per_user.append({**_group_cols(gid), "k": k, "n_relevant": len(rel),
                             "n_hits": n_hits, "recall": n_hits / len(rel),
                             "ndcg": dcg / idcg})

    n = len(groups)
    if n == 0:
        raise ValueError("Нет групп для оценки: проверь фильтры known_ids / выборку")
    for k in ks:
        for m in metrics[k]:
            metrics[k][m] /= n

    return metrics


def run_evaluation(run_name: str, model, val_df: pd.DataFrame, ks: list[int]) -> dict:
    with mlflow.start_run(run_name=run_name, nested=True):
        mlflow.set_tag("type", "evaluation")
        mlflow.log_params(model.params)
        mlflow.log_param("k_options", ks)
        mlflow.set_tag("git_hash", git_hash())

        users = val_df["user_id"].unique()
        rng = np.random.default_rng(111)
        sampled_users = rng.choice(users, size=min(10_000, len(users)), replace=False)

        # 1) ОДИН фрейм: выборка -> known-фильтры
        eval_df = val_df[val_df["user_id"].isin(sampled_users)]
        known_users = getattr(model, "known_user_ids", None)
        if known_users is not None:
            eval_df = eval_df[eval_df["user_id"].isin(known_users)]
        known_items = getattr(model, "known_item_ids", None)
        if known_items is not None:
            eval_df = eval_df[eval_df["anime_id"].isin(known_items)]

        # 2) labels — из того же фрейма
        labels = eval_df.groupby(["user_id", "ts_week"])["anime_id"].apply(list).to_dict()

        # 3) один предикт на (user, week)-группу
        pred_context = (
            eval_df.drop_duplicates(subset=["user_id", "ts_week"])
                   .sort_values(["user_id", "ts_week"])
                   .reset_index(drop=True)
        )
        preds_rows = model.predict_batch(pred_context, max(ks))
        preds = dict(zip(zip(pred_context["user_id"], pred_context["ts_week"]), preds_rows))

        metrics = calculate_metrics(preds, labels, ks)
        mlflow.log_metrics(flatten_k_metrics(metrics))

        return metrics


if __name__ == "__main__":
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    standard_mlflow_run_name = f"run_debug_{current_time}"

    train_df = pd.read_parquet(f"{DATA_FOLDER}/train.parquet", columns=["user_id", "ts_week", "anime_id", "is_positive"])
    val_df = pd.read_parquet(f"{DATA_FOLDER}/val.parquet", columns=["user_id", "ts_week", "anime_id", "is_positive"])

    # Отсеиваем negatives
    train_df = train_df[train_df["is_positive"]]
    val_df = val_df[val_df["is_positive"]]

    run_name = f"run_eval_debug_{current_time}"
    with mlflow.start_run(run_name=run_name):
        als_checkpoint_path = os.path.join(CHECKPOINTS_PATH, "ALS/2026-10-24_08-38-42 0.4027")
        bm25_checkpoint_path = os.path.join(CHECKPOINTS_PATH, "BM25/2026-10-24_08-39-53 0.3674")

        popularity_model = models.BaselinePopularityModel(train_df, val_df)
        als_model = models.ALS(0, 0, 0, 0)
        als_model.load(path=als_checkpoint_path)
        bm25_model = models.BM25(0, 0)
        bm25_model.load(path=bm25_checkpoint_path)

        # 1) Popularity-based recommendation
        metrics = run_evaluation(standard_mlflow_run_name, popularity_model, val_df, TOP_K_OPTIONS)
        print("Popularity-based: \n")
        for k in TOP_K_OPTIONS:
            print(f"k={k}:", metrics[k])

        # 2) ALS
        metrics = run_evaluation(standard_mlflow_run_name, als_model, val_df, TOP_K_OPTIONS)
        print("ALS: \n")
        for k in TOP_K_OPTIONS:
            print(f"k={k}:", metrics[k])

        # 3) ALS + BM25
        # Take 500 from als, 500 from bm25. Go through bm25 list. If and item already exists in als list, drop it.
        # If it doesn't merge it. Do it until all 500 places will be taken.
        als_BM25_model = models.HybridRetriever([(als_model, ALS_K), (bm25_model, BM25_K)], merge="round-robin")
        metrics = run_evaluation(standard_mlflow_run_name, als_BM25_model, val_df, TOP_K_OPTIONS)
        print(f"ALS({ALS_K}) + BM25({BM25_K}): \n")
        for k in TOP_K_OPTIONS:
            print(f"k={k}:", metrics[k])

        # 4) ALS + BM25 + Popularity
        # 5) ALS + BM25 + Popularity -> LightGBM
        # 6) ALS + BM25 + Popularity -> Wide&Deep