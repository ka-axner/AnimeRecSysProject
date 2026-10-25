import json
from datetime import datetime
import os
import time
import polars as pl

from src.utils import git_hash

# Увеличиваем лимит кэша Polars до 80 ГБ на всякий
os.environ["POLARS_OOC_DISK_BUDGET_MB"] = "80_000"
start_time = time.perf_counter()

MIN_RATES_PER_USER = 5
MIN_RATES_PER_ANIME = 40
ALLOWED_STATUSES = ["completed", "watching", "dropped", "rewatching"]
AVG_SCORE = 7.663
VAL_SHARE = {"start": 11, "end": 4}   # 8 недель в val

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

# created_at -> week
lf_rates = lf_rates.with_columns(
    pl.col("created_at").str.to_datetime(time_zone="Europe/Moscow")
).drop_nulls().with_columns(
    pl.col("created_at").dt.truncate("1w").alias("week")
).drop("created_at")
last_week = (
    lf_rates.select(pl.col("week").max())
    .collect(engine="streaming")
    .item()
)
print("Changed exact time to week")

# Удаление аномальных значений score
lf_anime = lf_anime.filter(pl.col("score").is_null() | ((pl.col("score") >= 0) & (pl.col("score") <= 10)))
lf_rates = lf_rates.filter(pl.col("score").is_null() | ((pl.col("score") >= 0) & (pl.col("score") <= 10)))
# По идее тут еще надо привести средние значения в lf_anime в порядок, но у нас слишком мало аномальных скоров
print("Anomalous scores deleted\n")

# Удаление тех оценок, у которых status not in (completed, watching...)
lf_rates = lf_rates.filter(pl.col("status").is_in(ALLOWED_STATUSES))
print("Ensured allowed statuses\n")

# Удаление лишних типов контента (kind)
lf_anime = lf_anime.filter(pl.col("kind").is_in(["pv", "cm"]).fill_null(False).not_())
print("Filtered garbage content")

# Определим негативы
lf_rates = lf_rates.with_columns(
    pl.when(
        (pl.col("status") == "dropped") | (pl.col("score") <= 4)
    ).then(False).otherwise(True).alias("is_positive")
).drop("status")
print("Written dropped statuses as negatives")

# Удаление дубликатов
lf_users = lf_users.unique(subset=["id"], keep="any")
lf_anime = lf_anime.unique(subset=["id"], keep="any")
lf_rates = lf_rates.sort("week").unique(subset=["user_id", "anime_id"], keep="last")
print("Duplicates deleted")

# Score to weights
lf_rates = lf_rates.with_columns(
    pl.when(
        (pl.col("score") == 0) | (pl.col("score").is_null())
    ).then(5 * (AVG_SCORE - 6)).
    when(
        pl.col("score") == 5
    ).then(1)
    .when(
        pl.col("score") == 6
    ).then(3)
    .when(
        pl.col("score") >= 7
    ).then(5 * (pl.col("score") - 6)).otherwise(0).alias("weight"),
).drop("score")


# Making sure that all anime are in rates, and all rates items are in anime
lf_rates = lf_rates.join(lf_anime.select("id"), left_on="anime_id", right_on="id", how="semi")
lf_anime = lf_anime.join(lf_rates.select("anime_id"), left_on="id", right_on="anime_id", how="semi")
print("Incorrect links deleted\n")

# Making a correct time split
lf_rates = lf_rates.with_columns(
    weeks_ago=(
        (pl.lit(last_week) - pl.col("week")).dt.total_days() // 7
    ).cast(pl.Int32)
)
train_lf = lf_rates.filter(
    (pl.col("weeks_ago") >= VAL_SHARE["start"] + 1)
)
val_lf = lf_rates.filter(
    (pl.col("weeks_ago") <= VAL_SHARE["start"]) & (pl.col("weeks_ago") >= VAL_SHARE["end"])
)
print("Time split done")

# Miminal thresholds filtering
train_lf = train_lf.join(train_lf.group_by("user_id").agg(pl.len()).filter(pl.col("len") >= MIN_RATES_PER_USER), on="user_id", how="semi")
train_lf = train_lf.join(train_lf.group_by("anime_id").agg(pl.len()).filter(pl.col("len") >= MIN_RATES_PER_ANIME), on="anime_id", how="semi")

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
    "val_share": VAL_SHARE,
    "avg_score": AVG_SCORE,
    "min_rates_per_user": MIN_RATES_PER_USER,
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