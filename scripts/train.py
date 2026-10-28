import math

from matplotlib import pyplot as plt

import src.config as config
import itertools
import json
import src.models as models
import pandas as pd
from datetime import datetime
from src.evaluation import evaluate_model, build_eval_filters
from src.utils import git_hash, flatten_k_metrics
import mlflow
import mlflow.data

config.init_mlflow()
TRAIN_PATH = "../data/processed for retrieval/2026-10-25_11/train.parquet"
VAL_PATH = "../data/processed for retrieval/2026-10-25_11/val.parquet"
CHECKPOINTS_PATH = "../models/"

# Params
K = 800
ALS_PARAMS = {'factors': 256, 'regularization': 1.0, 'alpha': 10, 'iterations': 20}
BM25_PARAMS = {"K1": 1.2, "B": 0.75}
BPR_PARAMS = {"factors": 32, "lr": 1e-3, "regularization": 1e-3}

# Grids
ALS_GRID = {"factors": [256], "regularization": [1.0], "alpha": [1, 2.5, 5, 10], "iterations": [20]}
BM25_GRID = {"K1": [1.2, 5.0, 20.0, 100.0, 500.0], "B": [0.75, 1]}
BPR_GRID = {}
HYBRID_GRID = {
    "Popularity": [0, 100, 200, 300, 400, 500, 600, 700, 800],
    "ALS": [0, 100, 200, 300, 400, 500, 600, 700, 800],
    "BM25": [0, 100, 200, 300, 400, 500, 600, 700, 800],
}
DATASET_SHARE_GRID = [0.25, 0.3, 0.35] # Доли истории, начиная с конца, которую берем для обучения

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

        save_path = CHECKPOINTS_PATH + f"ALS/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {recall:.4f}/"
        best_model.save(save_path)

        print("Best params:", best_params)
        mlflow.log_params(best_params)
        mlflow.log_artifact(save_path)

# Прогоняем по различному набору данных: от небольшого набора недавних взаимодействий до полных исторических данных
def run_dataset_sweep_als(run_name, train: pd.DataFrame, val: pd.DataFrame, dataset_version, k = K):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("type", "grid sweep")
        mlflow.log_param("grid", json.dumps(DATASET_SHARE_GRID))
        mlflow.set_tag("git_hash", git_hash())
        mlflow.log_param("dataset_version", dataset_version)

        params = ALS_PARAMS
        # Предвычисляем known_items,known_users для всего train-датасета
        known_user_ids, known_item_ids = build_eval_filters(train, val)

        best_recall = 0
        best_model = None
        best_dataset_share = None
        recalls_table = []
        for share in DATASET_SHARE_GRID:
            run_name_share = f"{run_name}/dataset_share:{share}"
            with mlflow.start_run(run_name=run_name_share, nested=True):
                print(params)
                mlflow.log_params(params)
                mlflow.log_param("train share", share)

                n_rows = math.ceil(len(train) * share)
                train_slice = train.nlargest(n_rows, "week")

                model = models.ALS(params["factors"], params["regularization"], params["alpha"], params["iterations"])
                model.known_user_ids = known_user_ids
                model.known_item_ids = known_item_ids
                model.fit(train_slice, val)

                # Проверяем на val
                k = K
                metrics, per_group, n = evaluate_model(model, val, [k])
                hit_rate = metrics[k]["hit_rate"]
                recall = metrics[k]["recall"]
                print(f"{metrics}, Hit Rate@{k}: {hit_rate}, Recall@{k}: {recall}")
                recalls_table.append(recall)

                mlflow.log_metric("recall", recall)
                mlflow.log_metric("hit_rate", hit_rate)
                mlflow.log_metric("n_groups", n)

                if recall > best_recall:
                    best_recall = recall
                    best_model = model
                    best_dataset_share = share

        save_path = CHECKPOINTS_PATH + f"ALS/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {best_recall:.4f}/"
        best_model.save(save_path)

        # Making a plot
        fig, ax = plt.subplots()
        ax.plot(DATASET_SHARE_GRID, recalls_table)
        ax.set_title("Dataset share vs recall in ALS")
        ax.legend()

        # Logging artifacts
        print("Best dataset_share:", best_dataset_share)
        mlflow.log_param("best dataset share", best_dataset_share)
        mlflow.log_artifacts(save_path)
        mlflow.log_figure(fig, 'plots/dataset_share_vs_recall_plot.png')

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

def run_sweep_bm25(run_name, train, val, dataset_version, k = K):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("type", "grid sweep")
        mlflow.log_param("grid", json.dumps(BM25_GRID))
        mlflow.set_tag("git_hash", git_hash())
        mlflow.log_param("dataset_version", dataset_version)

        keys = list(BM25_GRID)

        best_recall = 0
        best_model = None
        best_params = None
        for values in itertools.product(*BM25_GRID.values()):
            params = dict(zip(keys, values))
            run_name_params = f"{run_name}/{params}"
            with mlflow.start_run(run_name=run_name_params, nested=True):
                print(params)
                mlflow.log_params(params)
                model = models.BM25(params["K1"], params["B"])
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

        save_path = CHECKPOINTS_PATH + f"BM25/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {recall:.4f}/"
        best_model.save(save_path)

        print("Best params:", best_params)
        mlflow.log_params(best_params)
        mlflow.log_artifact(save_path)

def run_dataset_sweep_bm25(run_name, train: pd.DataFrame, val: pd.DataFrame, dataset_version, k = K):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("type", "grid sweep")
        mlflow.log_param("grid", json.dumps(DATASET_SHARE_GRID))
        mlflow.set_tag("git_hash", git_hash())
        mlflow.log_param("dataset_version", dataset_version)

        params = BM25_PARAMS
        # Предвычисляем known_items,known_users для всего train-датасета
        known_user_ids, known_item_ids = build_eval_filters(train, val)

        best_recall = 0
        best_model = None
        best_dataset_share = None
        recalls_table = []
        for share in DATASET_SHARE_GRID:
            run_name_share = f"{run_name}/dataset_share:{share}"
            with mlflow.start_run(run_name=run_name_share, nested=True):
                print(params)
                mlflow.log_params(params)
                mlflow.log_param("train share", share)

                n_rows = math.ceil(len(train) * share)
                train_slice = train.nlargest(n_rows, "week")

                model = models.BM25(params["K1"], params["B"])
                model.known_user_ids = known_user_ids
                model.known_item_ids = known_item_ids
                model.fit(train_slice, val)

                # Проверяем на val
                k = K
                metrics, per_group, n = evaluate_model(model, val, [k])
                hit_rate = metrics[k]["hit_rate"]
                recall = metrics[k]["recall"]
                print(f"{metrics}, Hit Rate@{k}: {hit_rate}, Recall@{k}: {recall}")
                recalls_table.append(recall)

                mlflow.log_metric("recall", recall)
                mlflow.log_metric("hit_rate", hit_rate)
                mlflow.log_metric("n_groups", n)

                if recall > best_recall:
                    best_recall = recall
                    best_model = model
                    best_dataset_share = share

        save_path = CHECKPOINTS_PATH + f"BM25/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {best_recall:.4f}/"
        best_model.save(save_path)

        # Making a plot
        fig, ax = plt.subplots()
        ax.plot(DATASET_SHARE_GRID, recalls_table)
        ax.set_title("Dataset share vs recall in BM25")
        ax.legend()

        # Logging artifacts
        print("Best dataset_share:", best_dataset_share)
        mlflow.log_param("best dataset share", best_dataset_share)
        mlflow.log_artifacts(save_path)
        mlflow.log_figure(fig, 'plots/dataset_share_vs_recall_plot.png')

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

def run_dataset_sweep_bpr(run_name, train: pd.DataFrame, val: pd.DataFrame, dataset_version, k = K):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("type", "grid sweep")
        mlflow.log_param("grid", json.dumps(DATASET_SHARE_GRID))
        mlflow.set_tag("git_hash", git_hash())
        mlflow.log_param("dataset_version", dataset_version)

        params = BPR_PARAMS
        # Предвычисляем known_items,known_users для всего train-датасета
        known_user_ids, known_item_ids = build_eval_filters(train, val)

        best_recall = 0
        best_model = None
        best_dataset_share = None
        recalls_table = []
        for share in DATASET_SHARE_GRID:
            run_name_share = f"{run_name}/dataset_share:{share}"
            with mlflow.start_run(run_name=run_name_share, nested=True):
                print(params)
                mlflow.log_params(params)
                mlflow.log_param("train share", share)

                n_rows = math.ceil(len(train) * share)
                train_slice = train.nlargest(n_rows, "week")

                model = models.BPR(params["factors"], params["lr"], params["regularization"])
                model.known_user_ids = known_user_ids
                model.known_item_ids = known_item_ids
                model.fit(train_slice, val)

                # Проверяем на val
                k = K
                metrics, per_group, n = evaluate_model(model, val, [k])
                hit_rate = metrics[k]["hit_rate"]
                recall = metrics[k]["recall"]
                print(f"{metrics}, Hit Rate@{k}: {hit_rate}, Recall@{k}: {recall}")
                recalls_table.append(recall)

                mlflow.log_metric("recall", recall)
                mlflow.log_metric("hit_rate", hit_rate)
                mlflow.log_metric("n_groups", n)

                if recall > best_recall:
                    best_recall = recall
                    best_model = model
                    best_dataset_share = share

        save_path = CHECKPOINTS_PATH + f"BPR/{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")} {best_recall:.4f}/"
        best_model.save(save_path)

        # Making a plot
        fig, ax = plt.subplots()
        ax.plot(DATASET_SHARE_GRID, recalls_table)
        ax.set_title("Dataset share vs recall in BPR")
        ax.legend()

        # Logging artifacts
        print("Best dataset_share:", best_dataset_share)
        mlflow.log_param("best dataset share", best_dataset_share)
        mlflow.log_artifacts(save_path)
        mlflow.log_figure(fig, 'plots/dataset_share_vs_recall_plot.png')

def run_sweep_hybrid(run_name, models_list, val: pd.DataFrame, dataset_version, k = K):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("type", "grid sweep")
        mlflow.log_param("grid", json.dumps(HYBRID_GRID))
        mlflow.set_tag("git_hash", git_hash())
        mlflow.log_param("dataset_version", dataset_version)
        keys = list(HYBRID_GRID)

        best_recall = 0
        best_hitrate = 0
        for values in itertools.product(*HYBRID_GRID.values()):
            if sum(values) != K:
                continue
            params = dict(zip(keys, values))
            run_name_params = f"{run_name}/{params}"
            with mlflow.start_run(run_name=run_name_params, nested=True):
                mlflow.log_params(params)
                model = models.HybridRetriever([
                    (models_list[0], params["Popularity"]),
                    (models_list[1], params["ALS"]),
                    (models_list[2], params["BM25"])],
                    merge="quotas"
                )
                # Проверяем на val
                k = K
                metrics, per_group, n = evaluate_model(model, val, [k])
                hit_rate = metrics[k]["hit_rate"]
                recall = metrics[k]["recall"]
                print(params)
                print(f"{metrics}, Hit Rate@{k}: {hit_rate}, Recall@{k}: {recall}")

                mlflow.log_metric("recall", recall)
                mlflow.log_metric("hit_rate", hit_rate)

                if recall > best_recall:
                    best_recall = recall
                    best_hitrate = hit_rate
                    best_output_mode = params

        mlflow.log_param("Best output mode", best_output_mode)
        print(f"Best recall: {best_recall}, best hitrate: {best_hitrate}")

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
    als_path = "../models/ALS/2026-10-26_04-16-44 0.3627/"
    bm25_path = "../models/BM25/2026-10-26_05-07-38 0.2031/"
    popularity_model = models.BaselinePopularityModel(train, val)
    als_model = models.ALS(0, 0, 0, 0)
    als_model.load(als_path)
    bm25_model = models.BM25(0, 0)
    bm25_model.load(bm25_path)
    run_sweep_hybrid(f"run_sweep_hybrid_{current_time}", [popularity_model, als_model, bm25_model], val, dataset_version)