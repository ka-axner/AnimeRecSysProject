import src.config as config
import itertools
import json
import src.models as models
import pandas as pd
from datetime import datetime
from src.evaluation import evaluate_model
from src.utils import git_hash, flatten_k_metrics
import mlflow
import mlflow.data

config.init_mlflow()
TRAIN_PATH = "../data/processed for retrieval/2026-10-25_11/train.parquet"
VAL_PATH = "../data/processed for retrieval/2026-10-25_11/val.parquet"
CHECKPOINTS_PATH = "../models/"

# Params
K = 200
ALS_PARAMS = {"factors": 64, "regularization": 0.05, "alpha": 10, "iterations": 30}
BM25_PARAMS = {"K1": 1.2, "B": 0.75}
BPR_PARAMS = {"factors": 32, "lr": 1e-3, "regularization": 1e-3}

# Grids
ALS_GRID = {"factors": [64, 128], "regularization": [1.0, 5.0, 10.0], "alpha": [10, 20], "iterations": [20]}
BM25_GRID = {}
BPR_GRID = {}

def fit_als(run_name, train, val, params, dataset_version):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("type", "training")
        mlflow.log_params(params)
        mlflow.set_tag("git_hash", git_hash())
        mlflow.log_param("dataset_version", dataset_version)

        # Обучаем модель с параметрами
        model = models.ALS(params["factors"], params["regularization"], params["alpha"], params["iterations"])
        model.fit(train, val)
        # Проверяем на val
        k = K
        metrics, per_group, n = evaluate_model(model, val, [k])
        hit_rate = metrics[k]["hit_rate"]
        recall = metrics[k]["recall"]
        print(f"{metrics}, Hit Rate@{k}: {hit_rate}, Recall@{k}: {recall}")

        mlflow.log_metrics(flatten_k_metrics(metrics))
        mlflow.log_metric("hit_rate", hit_rate)
        mlflow.log_metric("recall", recall)
        # Записываем лучшую модель
        save_path = CHECKPOINTS_PATH + f"ALS/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {recall:.4f}/"
        model.save(save_path)
        mlflow.log_artifact(save_path)


def run_sweep_als(run_name, train, val, dataset_version, k = K):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("type", "grid sweep")
        mlflow.log_param("grid", json.dumps(ALS_GRID))
        mlflow.set_tag("git_hash", git_hash())
        mlflow.log_param("dataset_version", dataset_version)

        keys = list(ALS_GRID)

        best_recall = 0
        best_model = None
        best_params = None
        for values in itertools.product(*ALS_GRID.values()):
            params = dict(zip(keys, values))
            run_name_params = f"{run_name}/{params}"
            with mlflow.start_run(run_name=run_name_params, nested=True):
                print(params)
                mlflow.log_params(params)
                model = models.ALS(params["factors"], params["regularization"], params["alpha"], params["iterations"])
                model.fit(train, val)
                # Проверяем на val
                k = K
                metrics, per_group, n = evaluate_model(model, val, [k])
                hit_rate = metrics[k]["hit_rate"]
                recall = metrics[k]["recall"]
                print(f"{metrics}, Hit Rate@{k}: {hit_rate}, Recall@{k}: {recall}")

                mlflow.log_metric("recall", recall)
                mlflow.log_metric("hit_rate", hit_rate)

                if recall > best_recall:
                    best_recall = recall
                    best_model = model
                    best_params = params

        save_path = CHECKPOINTS_PATH + f"BPR/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {recall:.4f}/"
        best_model.save(save_path)

        print("Best params:", best_params)
        mlflow.log_params(best_params)
        mlflow.log_artifact(save_path)


def fit_bm25recommender(run_name, train, val, params, dataset_version):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("stage", "training")
        mlflow.log_params(params)
        mlflow.set_tag("git_hash", git_hash())
        mlflow.log_param("dataset_version", dataset_version)

        model = models.BM25(params["K1"], params["B"]) # Standard parameters
        model.fit(train, val)
        # Проверяем на val
        k = K
        metrics, per_group, n = evaluate_model(model, val, [k])
        hit_rate = metrics[k]["hit_rate"]
        recall = metrics[k]["recall"]
        print(f"{metrics}, Hit Rate@{k}: {hit_rate}, Recall@{k}: {recall}")

        mlflow.log_metrics(flatten_k_metrics(metrics))
        mlflow.log_metric("hit_rate", hit_rate)
        mlflow.log_metric("recall", recall)
        save_path = CHECKPOINTS_PATH + f"BM25/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {recall:.4f}/"
        model.save(save_path)
        mlflow.log_artifact(save_path)



def fit_bpr(run_name, train, val, params, dataset_version):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("stage", "training")
        mlflow.log_params(params)
        mlflow.set_tag("git_hash", git_hash())
        mlflow.log_param("dataset_version", dataset_version)

        model = models.BPR(params["factors"], params["lr"], params["regularization"])
        model.fit(train, val)
        # Проверяем на val
        k = K
        metrics, per_group, n = evaluate_model(model, val, [k])
        hit_rate = metrics[k]["hit_rate"]
        recall = metrics[k]["recall"]
        print(f"{metrics}, Hit Rate@{k}: {hit_rate}, Recall@{k}: {recall}")

        mlflow.log_metrics(flatten_k_metrics(metrics))
        mlflow.log_metric("hit_rate", hit_rate)
        mlflow.log_metric("recall", recall)
        save_path = CHECKPOINTS_PATH + f"BPR/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {recall:.4f}/"
        model.save(save_path)
        mlflow.log_artifact(save_path)


def run_sweep_bpr(run_name, train, val, dataset_version, k = K):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("type", "grid sweep")
        mlflow.log_param("grid", json.dumps(BPR_GRID))
        mlflow.set_tag("git_hash", git_hash())
        mlflow.log_param("dataset_version", dataset_version)
        keys = list(BPR_GRID)

        best_recall = 0
        best_model = None
        for values in itertools.product(*BPR_GRID.values()):
            params = dict(zip(keys, values))
            run_name_params = f"{run_name}/{params}"
            with mlflow.start_run(run_name=run_name_params, nested=True):
                mlflow.log_params(params)
                model = models.BPR(params["factors"], params["lr"] , params["regularization"])
                model.fit(train, val)
                # Проверяем на val
                k = K
                metrics, per_group, n = evaluate_model(model, val, [k])
                hit_rate = metrics[k]["hit_rate"]
                recall = metrics[k]["recall"]
                print(f"{metrics}, Hit Rate@{k}: {hit_rate}, Recall@{k}: {recall}")

                mlflow.log_metric("recall", recall)
                mlflow.log_metric("hit_rate", hit_rate)

                if recall > best_recall:
                    best_recall = recall
                    best_model = model


        save_path = CHECKPOINTS_PATH + f"BPR/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {recall:.4f}/"
        best_model.save(save_path)
        mlflow.log_artifact(save_path)


if __name__ == "__main__":
    train = pd.read_parquet(TRAIN_PATH, columns=["user_id", "anime_id", "is_positive", "week"])
    val = pd.read_parquet(VAL_PATH, columns=["user_id", "anime_id", "is_positive", "week"])

    # Отсекаем prepared negatives
    train = train[train["is_positive"]]
    val = val[val["is_positive"]]

    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    standard_mlflow_train_run_name = f"run_train_debug_{current_time}"
    dataset_version = TRAIN_PATH.split("/")[-2].split(".")[0]
    # Grids
    # Main -----------------------------------------------------------------------------------
    #fit_als(f"als_fit_{current_time}", train, val, ALS_PARAMS, dataset_version)
    #fit_bm25recommender(f"bm25_fit_{current_time}", train, val, BM25_PARAMS, dataset_version)
    #fit_bpr(standard_mlflow_train_run_name, train, val, BPR_PARAMS, dataset_version)
    run_sweep_als(f"als_grid_sweep_{current_time}", train, val, dataset_version)


