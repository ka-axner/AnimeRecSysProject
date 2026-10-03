from pyarrow.lib import timestamp

import src.models as models
import pandas as pd

DATA_FOLDER = f"../data/processed/2026-10-03 -- 22"
rates_df = pd.read_parquet(f"{DATA_FOLDER}/val.parquet")
anime_df = pd.read_parquet(f"{DATA_FOLDER}/anime.parquet")

def calculate_metrics(preds: , labels: int):
    return


def combine_metrics(preds: , labels: int):
    return

# Baseline popularity model evaluation
model = models.BaselinePopularityModel(rates_df, anime_df)
hitrate = 0
ndcg = 0
recall = 0
mrr = 0
for row in rates_df:
    for k in [10, 20, 100]:
    prediction = model.predict(row["user_id"], row["created_at"], k)
    label = row["anime_id"]
    metrics = calculate_metrics(prediction, label, k)
combine_metrics()