import src.config as config
import mlflow
import itertools
import json
import src.models as models
import pandas as pd
from datetime import datetime
from implicit.evaluation import ranking_metrics_at_k
from src.evaluation import hit_rate_at_k, recall_at_k
from src.utils import git_hash

config.init_mlflow()
TRAIN_PATH = "../data/processed/2026-10-21_1/train.parquet"
VAL_PATH = "../data/processed/2026-10-21_1/val.parquet"
CHECKPOINTS_PATH = "../models/"

# Params
K = 200
ALS_PARAMS = {"factors": 64, "regularization": 0.05, "alpha": 10, "iterations": 30, "k": K}
BM25_PARAMS = {"K1": 1.2, "B": 0.75, "k": K}
BPR_PARAMS = {"factors": 32, "lr": 1e-3, "regularization": 1e-3, "k": K}

# Grids
ALS_GRID = {"factors": [32, 64, 128], "regularization": [0.01, 0.025, 0.05, 0.1, 0.2], "alpha": [5, 10, 15, 20]}
BM25_GRID = {}
BPR_GRID = {}

def fit_als(run_name, train, val, params):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("type", "training")
        mlflow.log_params(params)
        mlflow.set_tag("git_hash", git_hash())

        # Обучаем модель с параметрами
        model = models.ALS(params["factors"], params["regularization"], params["alpha"], params["iterations"])
        train_matrix, val_matrix = model.fit(train, val)
        # Проверяем на val
        k = params["k"]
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

        mlflow.log_metrics(metrics)
        mlflow.log_metric("hit_rate", hit_rate)
        mlflow.log_metric("recall", recall)
        # Записываем лучшую модель
        model_dir = CHECKPOINTS_PATH + f"ALS/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {recall:.4f}/"
        model.save(model_dir)
        mlflow.log_artifact(model_dir)

def run_sweep_als(train, val):
    grid = ALS_GRID
    keys = list(grid)
    with mlflow.start_run(run_name="als_sweep") as parent:
        mlflow.log_param("grid", json.dumps(grid))
        for values in itertools.product(*grid.values()):
            params = dict(zip(keys, values))
            fit_als(f"als alpha={params['alpha']}", train, val, params)  # nested=True внутри

def fit_bm25recommender(run_name, train, val, params):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("stage", "training")
        mlflow.log_params(params)
        mlflow.set_tag("git_hash", git_hash)

        model = models.BM25(params["K1"], params["B"]) # Standard parameters
        train_matrix, val_matrix = model.fit(train, val)

        k = params["k"]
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

        mlflow.log_metrics(metrics)
        mlflow.log_metric("hit_rate", hit_rate)
        mlflow.log_metric("recall", recall)
        model.save(CHECKPOINTS_PATH + f"BM25/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {recall:.4f}/")


def fit_bpr(run_name, train, val, params):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("stage", "training")
        mlflow.log_params(params)
        mlflow.set_tag("git_hash", git_hash)

        model = models.BPR(params["factors"], params["lr"] , params["regularization"])
        train_matrix, val_matrix = model.fit(train, val)

        k = params["k"]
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

        mlflow.log_metrics(metrics)
        mlflow.log_metric("hit_rate", hit_rate)
        mlflow.log_metric("recall", recall)
        #model.save(CHECKPOINTS_PATH + f"BPR/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {recall:.4f}/")


if __name__ == "__main__":
    train = pd.read_parquet(TRAIN_PATH, columns=["user_id", "anime_id", "is_positive"])
    val = pd.read_parquet(VAL_PATH, columns=["user_id", "anime_id", "is_positive"])

    # Отсекаем prepared negatives
    train = train[train["is_positive"]]
    val = val[val["is_positive"]]

    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    standard_mlflow_train_run_name = f"run_train_debug_{current_time}"
    # Grids
    # Main -----------------------------------------------------------------------------------
    fit_als(f"als_fit_{current_time}", train, val, ALS_PARAMS)
    fit_bm25recommender(f"bm25_fit_{current_time}", train, val, BM25_PARAMS)
    #fit_bpr(standard_mlflow_train_run_name, train, val, BPR_PARAMS)



