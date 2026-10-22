import src.models as models
import pandas as pd
import datetime
from implicit.evaluation import ranking_metrics_at_k
from src.evaluation import hit_rate_at_k, recall_at_k

TRAIN_PATH = "../data/processed/2026-10-21_1/train.parquet"
VAL_PATH = "../data/processed/2026-10-21_1/val.parquet"
CHECKPOINTS_PATH = "../models/"


def fit_als():
    factors_grid = [64]
    regularization_grid = [0.05]
    alpha_grid = [10, 15, 20]
    k_grid = [200] # 100, 200, 500
    train = pd.read_parquet(TRAIN_PATH, columns=["user_id", "anime_id", "is_positive"])
    val = pd.read_parquet(VAL_PATH, columns=["user_id", "anime_id", "is_positive"])

    # Отсекаем prepared negatives
    train = train[train["is_positive"]]
    val = val[val["is_positive"]]

    best_recall_at_k_200 = 0.0
    best_model = None
    for alpha in alpha_grid:
        for factors in factors_grid:
            for regularization in regularization_grid:
                print(f"Current parameters: factors {factors}, regularization {regularization}, alpha {alpha}")
                # Обучаем модель с параметрами
                model = models.ALS(factors, regularization, alpha)
                train_matrix, val_matrix = model.fit(train, val)
                # Проверяем на val
                for k in k_grid:
                    print(f"K: {k}")
                    metrics = ranking_metrics_at_k(
                        model=model.model,
                        train_user_items=train_matrix,
                        test_user_items=val_matrix,
                        K=k,
                        show_progress=True,
                        num_threads=0,
                    )
                    hit_rate = hit_rate_at_k(model.model, train_matrix, val_matrix, k)
                    recall = recall_at_k(model.model, train_matrix, val_matrix, k)
                    val_loss = model.compute_loss(val_matrix)
                    print(f"{metrics}, Hit Rate@{k}: {hit_rate}, Recall@{k}: {recall}, val loss: {val_loss}")
                    if (k == 200) and (recall > best_recall_at_k_200):
                        best_recall_at_k_200 = recall
                        best_model = model

    # Записываем лучшую модель
    best_model.save(CHECKPOINTS_PATH + f"ALS/{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {best_recall_at_k_200:.4f}/")


def fit_bm25recommender():
    train = pd.read_parquet(TRAIN_PATH, columns=["user_id", "anime_id", "is_positive"])
    val = pd.read_parquet(VAL_PATH, columns=["user_id", "anime_id", "is_positive"])

    # Отсекаем prepared negatives
    train = train[train["is_positive"]]
    val = val[val["is_positive"]]

    model = models.BM25(K1=1.2, B=0.75) # Standard parameters
    train_matrix, val_matrix = model.fit(train, val)

    k = 200
    metrics = ranking_metrics_at_k(
        model=model.model,
        train_user_items=train_matrix,
        test_user_items=val_matrix,
        K=k,
        show_progress=True,
        num_threads=0,
    )
    hit_rate = hit_rate_at_k(model.model, train_matrix, val_matrix, k)
    recall = recall_at_k(model.model, train_matrix, val_matrix, k)
    print(f"{metrics}, HitRate@{k}: {hit_rate}, Recall@{k}: {recall}")
    model.save(CHECKPOINTS_PATH + f"BM25/{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {recall:.4f}/")


if __name__ == "__main__":
    fit_bm25recommender()



