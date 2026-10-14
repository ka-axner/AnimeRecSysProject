import src.models as models
import pandas as pd
import datetime

TRAIN_PATH = "../data/processed/2026-10-09 -- 15/train.parquet"
VAL_PATH = "..//data/processed/2026-10-09 -- 15/val.parquet"
CHECKPOINTS_PATH = "../models/"

# Fitting ALS

train = pd.read_parquet(TRAIN_PATH)
val = pd.read_parquet(VAL_PATH)

model = models.ALS()
model.fit(train, val)
model.save(CHECKPOINTS_PATH + f"ALS/{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}/")