### RAW -> PROCESSED
import datetime
import gc
import os
import polars as pl

TRAIN_SHARE = 0.9
MIN_RATES_PER_USER = 5
MIN_RATES_PER_ANIME = 40
ALLOWED_STATUSES = ["completed", "watching"]

NOW = str(datetime.datetime.now().date()) + " -- " + str(datetime.datetime.now().hour)

os.makedirs(os.path.dirname(f"../../data/processed/{NOW}/"), exist_ok=True)
os.makedirs(os.path.dirname(f"../../data/tmp/{NOW}/"), exist_ok=True)

RAW_ANIME_PATH = "../../data/raw/anime_2026-09-28.parquet"
RAW_USERS_PATH = "../../data/raw/users_2026-09-28.parquet"
RAW_RATES_PATH = "../../data/raw/users_rates_2026-09-28.parquet"

TEMPORARY_ANIME_PATH = f"../../data/tmp/{NOW}/anime.parquet"
TEMPORARY_USERS_PATH = f"../../data/tmp/{NOW}/users.parquet"
TEMPORARY_RATES_PATH = f"../../data/tmp/{NOW}/rates.parquet"
TEMPORARY_TRAIN_PATH = f"../../data/tmp/{NOW}/train.parquet"
TEMPORARY_VAL_PATH = f"../../data/tmp/{NOW}/val.parquet"

PROCESSED_ANIME_PATH = f"../../data/processed/{NOW}/anime.parquet"
PROCESSED_USERS_PATH = f"../../data/processed/{NOW}/users.parquet"
PROCESSED_TRAIN_PATH = f"../../data/processed/{NOW}/train.parquet"
PROCESSED_VAL_PATH = f"../../data/processed/{NOW}/val.parquet"

lf_anime = pl.scan_parquet(RAW_ANIME_PATH)
lf_users = pl.scan_parquet(RAW_USERS_PATH)
lf_rates = pl.scan_parquet(RAW_RATES_PATH)

lf_anime_len_initial = lf_anime.select("id").count().collect(engine="streaming").item()
lf_users_len_initial = lf_users.select("id").count().collect(engine="streaming").item()
lf_rates_len_initial = lf_rates.select("rate_id").count().collect(engine="streaming").item()

# Удаление аномальных значений score
lf_anime = lf_anime.filter(
    pl.col("score").is_between(0, 10)
)
print("Anomalous scores deleted\n")


# Удаление тех, у которых status not in (completed, watching...)
lf_rates = lf_rates.filter(
    pl.col("status").is_in(ALLOWED_STATUSES),
)
print("Ensured allowed statuses\n")


# Удаление пропусков
#---


# Удаление рейтингов с некорректными ссылками на user_id, anime_id
lf_rates = lf_rates.join(
    lf_anime.select("id"),
    left_on="anime_id",
    right_on="id",
    how="semi",
)

lf_anime = lf_anime.join(
    lf_rates.select("anime_id"),
    left_on="id",
    right_on="anime_id",
    how="semi",
)
print("Incorrect links deleted\n")


# Удаление дубликатов
lf_users = lf_users.unique(subset=["id"], keep="last")
lf_rates = lf_rates.unique(subset=["user_id", "anime_id"], keep="last")
# TEMPORARY CHECKPOINT
lf_users.sink_parquet(TEMPORARY_USERS_PATH, engine="streaming")
lf_anime.sink_parquet(TEMPORARY_ANIME_PATH, engine="streaming")
lf_rates.sink_parquet(TEMPORARY_RATES_PATH, engine="streaming")
#---
lf_users = pl.scan_parquet(TEMPORARY_USERS_PATH)
lf_anime = pl.scan_parquet(TEMPORARY_ANIME_PATH)
lf_rates = pl.scan_parquet(TEMPORARY_RATES_PATH)
#---
print("Duplicates deleted\n")


# Temporal split
def temporal_split(lf: pl.LazyFrame, val_share: float):
    lf = lf.with_columns(
        pl.col("created_at").str.to_datetime(time_zone="Europe/Moscow").alias("created_at"),
    )
    T = lf.select(
        pl.col("created_at").quantile(1 - val_share, interpolation="nearest")
    ).collect(engine="streaming").item()

    train = lf.filter(pl.col("created_at") <  T)
    val   = lf.filter(pl.col("created_at") >= T)
    del T
    gc.collect()
    return train, val


train_rates, val_rates = temporal_split(lf_rates, 1 - TRAIN_SHARE)
print("Split data temporally\n")
del lf_rates
gc.collect()
# TEMPORARY CHECKPOINT (second stage)
train_rates.sink_parquet(TEMPORARY_TRAIN_PATH, engine="streaming")
val_rates.sink_parquet(TEMPORARY_VAL_PATH, engine="streaming")
#---
lf_train_rates = pl.scan_parquet(TEMPORARY_TRAIN_PATH)
lf_val_rates   = pl.scan_parquet(TEMPORARY_VAL_PATH)
#---


# Подсчет распределения популярности аниме
dist = train_rates.filter(
    pl.col("created_at")
).group_by("anime_id").agg(pl.len().alias("anime_rates_count"))


# Удаление пользователей с rates < N в train
train_rates = train_rates.join(
    train_rates.group_by("user_id").agg(pl.len()).filter(pl.col("len") >= MIN_RATES_PER_USER),
    left_on="user_id",
    right_on="user_id",
    how="semi",
)
# Удаление anime с rates < M в train
train_rates = train_rates.join(
    train_rates.group_by("anime_id").agg(pl.len()).filter(pl.col("len") >= MIN_RATES_PER_ANIME),
    left_on="anime_id",
    right_on="anime_id",
    how="semi",
)
print("Filtered train rates\n")


# Удаление всех пользователей в val, которых нет в train
val_rates = val_rates.join(
    train_rates,
    left_on="user_id",
    right_on="user_id",
    how="semi",
)


# Dropping status
train_rates.drop("status")
val_rates.drop("status")


# Adding popularity distribution to anime table
lf_anime = lf_anime.join(
    dist.select("anime_id", "anime_rates_count"),
    left_on="id",
    right_on="anime_id",
    how="left",
)


# Подсчет статистики и сохранение
print(lf_anime.collect_schema().names())
lf_anime.sink_parquet(PROCESSED_ANIME_PATH, engine="streaming")
lf_users.sink_parquet(PROCESSED_USERS_PATH, engine="streaming")
del lf_anime, lf_users
gc.collect()
train_rates.sink_parquet(PROCESSED_TRAIN_PATH, engine="streaming")
del train_rates
gc.collect()
val_rates.sink_parquet(PROCESSED_VAL_PATH, engine="streaming")
del val_rates
gc.collect()


print("Saved, now counting the stats")
lf_anime_len_final = pl.scan_parquet(PROCESSED_ANIME_PATH).select(
    pl.len().alias("len"),
).collect(engine="streaming").item()
lf_users_len_final = pl.scan_parquet(PROCESSED_USERS_PATH).select(
    pl.len().alias("len"),
).collect(engine="streaming").item()
lf_train_len_final = pl.scan_parquet(PROCESSED_TRAIN_PATH).select(
    pl.len().alias("len"),
).collect(engine="streaming").item()
lf_val_len_final = pl.scan_parquet(PROCESSED_VAL_PATH).select(
    pl.len().alias("len"),
).collect(engine="streaming").item()

print(f"Длина таблицы предметов: {lf_anime_len_final}. Оставлено {lf_anime_len_final / lf_anime_len_initial * 100}%")
print(f"Длина таблицы пользователей: {lf_users_len_final}. Оставлено {lf_users_len_final / lf_users_len_initial * 100}%")
print(f"Длина таблицы train events: {lf_train_len_final}. Оставлено {(lf_train_len_final + lf_val_len_final)/ lf_rates_len_initial * 100}%")
print(f"Длина таблицы val events: {lf_val_len_final}. Оставлено {(lf_train_len_final + lf_val_len_final)/ lf_rates_len_initial * 100}%")

print("Saved to data/processed with a current timestamp")

os.remove(TEMPORARY_ANIME_PATH)
os.remove(TEMPORARY_USERS_PATH)
os.remove(TEMPORARY_TRAIN_PATH)
os.remove(TEMPORARY_VAL_PATH)
os.remove(TEMPORARY_RATES_PATH)
print("Removed temp files. Done")