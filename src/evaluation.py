from pathlib import Path

import src.config as config
import mlflow
from datetime import datetime
import os
import numpy as np
import math
import src.models as models
import pandas as pd
from src.utils import flatten_k_metrics, git_hash, _group_cols

config.init_mlflow()
CHECKPOINTS_PATH = "../models/"
DATA_FOLDER = f"../data/processed for retrieval/2026-10-25_11"

# Случайная выборка пользователей в val
SAMPLE_SEED = 42
SAMPLE_SIZE = 10_000

def build_eval_filters(train: pd.DataFrame, val: pd.DataFrame):
    # Полные вселенные БЕЗ сэмплирования: 10k/seed=42 сэмплирует сам evaluate_model
    known_user_ids = np.unique(train["user_id"])
    known_item_ids = np.unique(train["anime_id"])
    return known_user_ids, known_item_ids

def calculate_metrics(
        preds: dict,  # (user, week) -> список рекомендаций
        labels: dict,  # (user, week) -> релевантные
        ks: list[int],
) -> tuple[dict, pd.DataFrame, int]:
    metrics = {k: {"hit_rate": 0.0, "ndcg": 0.0, "recall": 0.0, "mrr": 0.0} for k in ks}
    per_group = []

    groups = [g for g in labels if g in preds and labels[g]]
    for gid in groups:
        rel = set(labels[gid])
        pred = list(dict.fromkeys(preds[gid]))  # дедупликация

        for k in ks:
            top_k = pred[:k]
            ranks = [i + 1 for i, it in enumerate(top_k) if it in rel]
            n_hits = len(ranks)

            metrics[k]["hit_rate"] += n_hits > 0
            metrics[k]["recall"] += n_hits / len(rel)
            if ranks:
                metrics[k]["mrr"] += 1 / ranks[0]

            dcg = sum(1 / math.log2(r + 1) for r in ranks)
            idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(rel), k) + 1))
            metrics[k]["ndcg"] += dcg / idcg

            per_group.append({**_group_cols(gid), "k": k, "n_relevant": len(rel),
                              "n_hits": n_hits, "recall": n_hits / len(rel),
                              "ndcg": dcg / idcg, "mrr": 1 / ranks[0] if ranks else 0.0})

    n = len(groups)
    if n == 0:
        raise ValueError("Нет групп для оценки: проверь фильтры known_ids / выборку")
    for k in ks:
        for m in metrics[k]:
            metrics[k][m] /= n

    return metrics, pd.DataFrame(per_group), n


def evaluate_model(model, val_df: pd.DataFrame, ks: list[int]):
    """Чистая оценка без MLflow: выборка -> known-фильтры -> labels/preds -> метрики."""
    users = val_df["user_id"].unique()
    rng = np.random.default_rng(SAMPLE_SEED)
    sampled = rng.choice(users, size=min(SAMPLE_SIZE, len(users)), replace=False)

    eval_df = val_df[val_df["user_id"].isin(sampled)]
    if (known_users := getattr(model, "known_user_ids", None)) is not None:
        eval_df = eval_df[eval_df["user_id"].isin(known_users)]
    if (known_items := getattr(model, "known_item_ids", None)) is not None:
        eval_df = eval_df[eval_df["anime_id"].isin(known_items)]

    # labels и pred_context — из ОДНОГО фрейма (урок с нечестным NDCG)
    labels = eval_df.groupby(["user_id", "week"])["anime_id"].apply(list).to_dict()
    pred_context = (eval_df.drop_duplicates(subset=["user_id", "week"])
                           .sort_values(["user_id", "week"])
                           .reset_index(drop=True))
    rows = model.predict_batch(pred_context, max(ks))
    preds = dict(zip(zip(pred_context["user_id"], pred_context["week"]), rows))

    return calculate_metrics(preds, labels, ks)


def run_evaluation(run_name: str, model, val_df: pd.DataFrame, ks: list[int]) -> dict:
    """MLflow-обвязка: run, параметры протокола, метрики, per_group-артефакт."""
    with mlflow.start_run(run_name=run_name, nested=True):
        mlflow.set_tag("type", "evaluation")
        mlflow.set_tag("git_hash", git_hash())
        mlflow.log_params(model.params)
        mlflow.log_param("k_options", ks)
        mlflow.log_param("sample_size", SAMPLE_SIZE)
        mlflow.log_param("sample_seed", SAMPLE_SEED)

        metrics, per_group, n_groups = evaluate_model(model, val_df, ks)

        mlflow.log_metrics(flatten_k_metrics(metrics))
        mlflow.log_metric("n_eval_groups", n_groups)

        run_id = mlflow.active_run().info.run_id
        path = Path(f"per_group_{run_id[:8]}.parquet")
        per_group.to_parquet(path)
        mlflow.log_artifact(str(path), artifact_path="per_group")
        path.unlink()

        return metrics

if __name__ == "__main__":
    Popularity_K = 200
    ALS_K = 150
    BM25_K = 50
    TOP_K_OPTIONS = [200]

    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    standard_mlflow_run_name = f"run_debug_{current_time}"

    train_df = pd.read_parquet(f"{DATA_FOLDER}/train.parquet", columns=["user_id", "week", "anime_id", "is_positive"])
    val_df = pd.read_parquet(f"{DATA_FOLDER}/val.parquet", columns=["user_id", "week", "anime_id", "is_positive"])

    # Отсеиваем negatives
    train_df = train_df[train_df["is_positive"]]
    val_df = val_df[val_df["is_positive"]]

    run_name = f"run_eval_comparing_bpr_to_hybrid_{current_time}"
    dataset_version = DATA_FOLDER.split("/")[-1]
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("type", "evaluation")
        mlflow.log_param("dataset_version", dataset_version)
        als_checkpoint_path = os.path.join(CHECKPOINTS_PATH, "ALS/2026-10-25_12-07-22 0.3399")
        bm25_checkpoint_path = os.path.join(CHECKPOINTS_PATH, "BM25/2026-10-25_12-07-47 0.3262")
        bpr_checkpoint_path = os.path.join(CHECKPOINTS_PATH, "BPR/2026-10-25_12-15-44 0.3342")

        popularity_model = models.BaselinePopularityModel(train_df, val_df)
        als_model = models.ALS(0, 0, 0, 0)
        als_model.load(path=als_checkpoint_path)
        bm25_model = models.BM25(0, 0)
        bm25_model.load(path=bm25_checkpoint_path)
        als_BM25_model = models.HybridRetriever([(als_model, ALS_K), (bm25_model, BM25_K)], merge="round_robin")
        bpr_model = models.BPR(0, 0, 0)
        bpr_model.load(bpr_checkpoint_path)

        """
        # 1) Popularity-based recommendation
        metrics = run_evaluation(standard_mlflow_run_name, popularity_model, val_df, TOP_K_OPTIONS)
        print("Popularity-based: \n")
        for k in TOP_K_OPTIONS:
            print(f"k={k}:", metrics[k])

        
        # 2) ALS
        metrics = run_evaluation(standard_mlflow_run_name, als_model, val_df, TOP_K_OPTIONS)
        print("ALS: \n")
        for k in TOP_K_OPTIONS:
            print(f"k={k}", metrics[k])
        """

        # 3) ALS + BM25
        # Take N from als, M from bm25. Go through bm25 list. If and item already exists in als list, drop it.
        # If it doesn't merge it. Do it until all N + M places will be taken.
        metrics = run_evaluation(standard_mlflow_run_name, als_BM25_model, val_df, TOP_K_OPTIONS)
        print(f"ALS({ALS_K}) + BM25({BM25_K}): \n")
        for k in TOP_K_OPTIONS:
            print(f"k={k}:", metrics[k])


        # 4) BPR
        metrics = run_evaluation(standard_mlflow_run_name, bpr_model, val_df, TOP_K_OPTIONS)
        print(f"ALS({ALS_K}) + BM25({BM25_K}): \n")
        for k in TOP_K_OPTIONS:
            print(f"k={k}:", metrics[k])


        # 4) ALS + BM25 + Popularity
        # 5) ALS + BM25 + Popularity -> LightGBM
        # 6) ALS + BM25 + Popularity -> Wide&Deep