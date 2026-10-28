import json
from datetime import datetime
import os
import time
import polars as pl

from src import preprocessing
from src.features import mark_natural_negatives, user_score_to_weight
from src.preprocessing import ensure_links_inegrity
from src.utils import git_hash

# Увеличиваем лимит кэша Polars до 80 ГБ на всякий
os.environ["POLARS_OOC_DISK_BUDGET_MB"] = "80_000"
start_time = time.perf_counter()

MIN_RATES_PER_USER = 5
MIN_FRANCHISES_PER_USER = 5
MIN_RATES_PER_ANIME = 40
ALLOWED_STATUSES = ["completed", "watching", "dropped", "rewatching"]
GARBAGE_KINDS = ["pv", "cm"]
AVG_SCORE = 7.663
VAL_LIMITS = {"start": 11, "end": 4}   # 8 недель в val

NOW = str(datetime.now().date()) + "_" + str(datetime.now().hour)

os.makedirs(os.path.dirname(f"../../data/processed for retrieval/{NOW}/"), exist_ok=True)

RAW_ANIME_PATH = "../../data/raw/anime_2026-09-28.parquet"
RAW_USERS_PATH = "../../data/raw/users_2026-09-28.parquet"
RAW_RATES_PATH = "../../data/raw/users_rates_2026-09-28.parquet"

OUTPUT_TRAIN_PATH = f"../../data/processed for retrieval/{NOW}/train.parquet"
OUTPUT_VAL_PATH = f"../../data/processed for retrieval/{NOW}/val.parquet"
OUTPUT_SUMMARY_PATH = f"../../data/processed for retrieval/{NOW}/summary.json"

lf_anime = pl.scan_parquet(RAW_ANIME_PATH).select("id", "kind", "score", "aired_on")
lf_users = pl.scan_parquet(RAW_USERS_PATH).select("id")
lf_rates = pl.scan_parquet(RAW_RATES_PATH).select("rate_id", "user_id", "anime_id", "created_at", "score", "status")
#------------------------------------------------------------------------------------------------

# created_at string -> week datetime
lf_rates = preprocessing.convert_created_at_to_week_timestamp(lf_rates)
last_week = preprocessing.extract_last_week_number(lf_rates)

# aired_at string -> day datetime
lf_anime = preprocessing.convert_aired_on_to_day_timestamp(lf_anime)

# Удаление аномальных значений score
lf_anime = preprocessing.filter_anomalous_scores(lf_anime)
lf_rates = preprocessing.filter_anomalous_scores(lf_rates)

# Удаление тех оценок, у которых status not in (completed, watching...)
lf_rates = preprocessing.filter_unallowed_statuses(lf_rates, ALLOWED_STATUSES)

# Удаление лишних типов контента (kind)
lf_anime = preprocessing.filter_anomalous_scores(lf_anime)

# Удаление дубликатов
lf_users = preprocessing.ensure_no_duplicates(lf_users)
lf_anime = preprocessing.ensure_no_duplicates(lf_anime)
lf_rates = preprocessing.ensure_no_duplicates(lf_rates)

# Определим негативы
lf_rates = mark_natural_negatives(lf_rates)

# Score to weights
lf_rates = user_score_to_weight(lf_rates, AVG_SCORE)

# Making sure that all anime are in rates, and all rates items are in anime
lf_anime, lf_rates = ensure_links_inegrity(lf_anime, lf_rates)

# Making a correct time split
train_lf, val_lf = preprocessing.global_time_split(lf_rates, last_week, VAL_LIMITS)

# Miminal thresholds filtering
train_lf = preprocessing.filter_minimum_thresholds(train_lf, "user_id", MIN_RATES_PER_USER)
train_lf = preprocessing.filter_minimum_thresholds_franchises(train_lf, "franchise", MIN_FRANCHISES_PER_USER)
train_lf = preprocessing.filter_minimum_thresholds(train_lf, "anime_id", MIN_RATES_PER_ANIME)
train_lf.drop("franchise")

val_lf = val_lf.join(
    other=train_lf,
    on="anime_id",
    how="semi",
)
val_lf = val_lf.join(
    other=train_lf,
    on="user_id",
    how="semi",
)




train_df = train_lf.collect(engine="streaming")
val_df = val_lf.collect(engine="streaming")

# Sink parquet
train_df.write_parquet(OUTPUT_TRAIN_PATH)
val_df.write_parquet(OUTPUT_VAL_PATH)


# Dataset summary
params = {
    "val_limits": VAL_LIMITS,
    "avg_score": AVG_SCORE,
    "min_rates_per_user": MIN_RATES_PER_USER,
    "min_franchises_per_user": MIN_FRANCHISES_PER_USER,
    "min_rates_per_anime": MIN_RATES_PER_ANIME,
    "allowed_statuses": ALLOWED_STATUSES,
}
stats = {
    "train length": len(train_df),
    "val length": len(val_df)
}
summary = {
        "git_hash": git_hash(),
        "timestamp": NOW,
        "prep_params": params,
        "stats": stats,
    }
with open(OUTPUT_SUMMARY_PATH, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

end_time = time.perf_counter()
print(f"Done. Script execution time: {end_time - start_time}")