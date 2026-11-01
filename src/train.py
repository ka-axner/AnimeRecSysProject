import math

import polars as pl
import torch
from matplotlib import pyplot as plt
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import src.config as config
import itertools
import json
import src.models as models
import pandas as pd
from datetime import datetime
from src.evaluation import evaluate_model, build_eval_filters
from src.models import TwoTowersDataset
from src.utils import git_hash, flatten_k_metrics
import mlflow
import mlflow.data

config.init_mlflow()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
TRAIN_PATH = "../data/processed for retrieval/2026-11-01_17/train.parquet"
VAL_PATH = "../data/processed for retrieval/2026-11-01_17/val.parquet"
MAPPINGS_PATH  = "../data/processed for retrieval/2026-11-01_17/mapping.json"
CHECKPOINTS_PATH = "../models/"

# Params
K = 800
ALS_PARAMS = {'factors': 256, 'regularization': 1.0, 'alpha': 10, 'iterations': 20}
BM25_PARAMS = {"K1": 1.2, "B": 0.75}
BPR_PARAMS = {"factors": 32, "lr": 1e-3, "regularization": 1e-3}
TWO_TOWERS_PARAMS = {"lr": 1e-3, "weight_decay": 1e-4, "max_genres_len": 8, "batch_size": 8192, "num_epochs": 5}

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


def fit_two_towers(run_name: str, train: pd.DataFrame, val: pd.DataFrame, params: dict, mappings: dict):
    # ---------------------------------------------------------------------------

    train_dataset = TwoTowersDataset(train, params["max_genres_len"])
    val_dataset = TwoTowersDataset(val, params["max_genres_len"])

    print("Before dataloader creation")
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=params["batch_size"],
        shuffle=True,
        pin_memory=True,
        num_workers=0,
    )
    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=params["batch_size"],
        shuffle=True,
        pin_memory=True,
        num_workers=0,
    )
    print("After dataloader creation")

    with mlflow.start_run(run_name=run_name):
        model = models.TwoTowers(
            num_users=len(mappings["users_map"]) + 1,
            num_niche_bins=mappings["user_niche_bin_num"],
            num_items=len(mappings["items_map"]) + 1,
            num_kinds=len(mappings["kinds_map"]) + 1,
            num_episodes=len(mappings["episodes_map"]) + 1,
            num_years=len(mappings["years_map"]) + 1,
            num_seasons=len(mappings["seasons_map"]) + 1,
            num_ratings=len(mappings["ratings_map"]) + 1,
            num_genres=len(mappings["genres_map"]) + 1,
            num_studios=len(mappings["studios_map"]) + 2,
        ).to(device, non_blocking=True)
        criterion = nn.CrossEntropyLoss()
        no_decay = [n for n, _ in model.named_parameters() if "emb" in n or "temperature" in n]
        optimizer = torch.optim.AdamW(
            [
                {"params": [p for n, p in model.named_parameters() if n in no_decay], "weight_decay": 0.0},
                {"params": [p for n, p in model.named_parameters() if n not in no_decay], "weight_decay": params["weight_decay"]},
            ],
            lr=params["lr"],
        )

        NUM_EPOCHS = params["num_epochs"]

        for epoch in range(NUM_EPOCHS):
            print(f"\n=== Эпоха {epoch + 1}/{NUM_EPOCHS} ===")
            model.train()
            train_loss = 0.0

            pbar = tqdm(train_dataloader, desc="Training")
            for step, (user_features, item_features) in enumerate(pbar):
                optimizer.zero_grad()
                # Переносим ВСЕ входные тензоры на GPU внутри словарей
                user_features = {k: v.to(device, non_blocking=True) for k, v in user_features.items()}
                item_features = {k: v.to(device, non_blocking=True) for k, v in item_features.items()}

                # Making sure last batch doesnt cause crash
                batch_size = len(next(iter(user_features.values())))
                if batch_size < 2:
                    continue

                logits = model(user_features, item_features)
                targets = torch.arange(batch_size, device=device)

                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

                if step % 100 == 0:
                    print(f"Батч {step} | Текущий Loss: {loss.item():.4f} | Температура: {model.temperature.item():.4f}")

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for user_features, item_features in val_dataloader:
                    # Перенос данных на GPU
                    user_features = {k: v.to(device, non_blocking=True) for k, v in user_features.items()}
                    item_features = {k: v.to(device, non_blocking=True) for k, v in item_features.items()}

                    # Making sure last batch doesnt cause crash
                    batch_size = len(next(iter(user_features.values())))
                    if batch_size < 2:
                        continue

                    targets = torch.arange(batch_size, device=device)

                    # Считаем предсказания
                    logits = model(user_features, item_features)
                    loss = criterion(logits, targets)

                    val_loss += loss.item()

            avg_val_loss = val_loss / len(val_dataloader)
            print(f"-> Итог валидации | Средний Val Loss: {avg_val_loss:.4f}")
        torch.save(model.state_dict(), CHECKPOINTS_PATH + f"TwoTowers/{NUM_EPOCHS}_{val_loss:.4f}.pth")

if __name__ == "__main__":
    # Loading train, val, and meta data
    train = pl.read_parquet(TRAIN_PATH).to_pandas()
    val = pl.read_parquet(VAL_PATH).to_pandas()

    with open(MAPPINGS_PATH, "r", encoding="utf-8") as f:
        mappings = json.load(f)

    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    standard_mlflow_train_run_name = f"run_train_debug_{current_time}"
    dataset_version = TRAIN_PATH.split("/")[-2].split(".")[0]
    # Grids
    # Main -----------------------------------------------------------------------------------
    fit_two_towers(f"run_train_debug_two_tower_{current_time}", train, val, TWO_TOWERS_PARAMS, mappings)