import src.models as models
import pandas as pd
import datetime
from implicit.evaluation import ranking_metrics_at_k

TRAIN_PATH = "../data/processed/2026-10-21_1/train.parquet"
VAL_PATH = "../data/processed/2026-10-21_1/val.parquet"
CHECKPOINTS_PATH = "../models/"


def fit_als():
    factors_grid = [32, 64, 128]
    regularization_grid = [0.05, 0.1, 0.2, 0.3]
    alpha_grid = [15, 30, 45, 60]
    k_grid = [100, 200, 500]
    train = pd.read_parquet(TRAIN_PATH)
    val = pd.read_parquet(VAL_PATH)

    best_hit_rate_at_k_200 = 0.0
    best_model = None
    for factors in factors_grid:
        for regularization in regularization_grid:
            for alpha in alpha_grid:
                # Обучаем модель с параметрами
                model = models.ALS(factors, regularization, alpha)
                model.fit(train, val)
                # Проверяем на val
                for k in k_grid:
                    metrics = ranking_metrics_at_k(
                        model=model,
                        train_user_items=111,
                        test_user_items=111,
                        k=k,
                        show_progress=True,
                        num_threads=0,
                    )
                    if (k == 200) and (metrics["hit_rate"] > best_hit_rate_at_k_200):
                        best_hit_rate_at_k_200 = metrics["hit_rate"]
                        best_model = model

    # Записываем лучшую модель
    best_model.save(CHECKPOINTS_PATH + f"ALS/{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}/")


def fit_fm():
    return



if __name__ == "__main__":
    fit_fm()



