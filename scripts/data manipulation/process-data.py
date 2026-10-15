### RAW -> PROCESSED
import datetime
import gc
import os
import polars as pl

TRAIN_SHARE = 0.9
MIN_RATES_PER_USER = 5
MIN_RATES_PER_ANIME = 40
ALLOWED_STATUSES = ["completed", "watching"]
FEATURE_UPDATE_CADENCE = "1w"
AVG_ANIME_SCORE = 7.663 # Без учета нулей, взято из analysis.ipynb, LATER: REPLACE WITH ONLINE AVG COUNTING HERE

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
    pl.col("score").is_between(0, 10, closed="right"),
    pl.col("score").is_not_null(),
)
print("Anomalous scores deleted\n")


# Удаление тех, у которых status not in (completed, watching...)
lf_rates = lf_rates.filter(
    pl.col("status").is_in(ALLOWED_STATUSES),
)
print("Ensured allowed statuses\n")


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


# Functions helpful in feature engineering ---------------------------------------------------------------
def min_max_normalize(x: pl.Expr) -> pl.Expr:
    x_max = x.max()
    x_min = x.min()
    return (x - x_min) / (x_max - x_min)


def parse_multi_features(col: pl.Expr) -> pl.Expr:
    return (col.cast(pl.Utf8).fill_null("unknown").str.split(", ")
            .list.eval(pl.element().str.strip_chars())
    )


# Preparing features --------------------------------------------------------------------------------------


lf_rates = lf_rates.with_columns(
        pl.col("created_at").dt.truncate("1w").alias("interaction_week").sort()
)

# Static item features:
# Normalize score
# Bin episodes
# aired_on -> year (binning), season
# Genres, Studios multi-hot encoding
# Rating, Kind one-hot encoding

# Заметки на полях: доступа к реальным данным нет, но некоторые признаки должны быть в идеале также накопительными
# (например, average score предмета менялся в течение времени, но мы взяли лишь его снапшот из апреля 2026)
lf_anime = lf_anime.select(
    pl.col("id"), # id
    pl.col("kind"),     # kind, one-hot
    min_max_normalize(pl.col("score")),     # score normalized
    pl.when(pl.col("episodes").is_null() | pl.col("episodes") == 0)
    .then(pl.lit("unknown"))
    .otherwise(
        pl.col("episodes").cast(pl.Float64)
        .cut(
            breaks=[1.5, 9.5, 15.5, 22.5, 29.5, 49.5],
            labels=["1", "2-9", "10-15", "16-22", "23-29", "30-50", "51+"])
        .struct.field("category").cast(pl.Utf8)
    ),          # episodes binned

    # сезон аниме по месяцу релиза: (month-1)//3 -> 0..3
    pl.col("aired_on"),  # для item_age на событиях
    ((pl.col("aired_on").str.to_datetime().dt.month() - 1) // 3)
    .replace_strict({0: "winter", 1: "spring", 2: "summer", 3: "fall"}, default="unknown")
    .alias("season"),   # season
    pl.col("aired_on").str.to_datetime().dt.year().cast(pl.Float64)
    .cut(
        breaks=[1990.5, 2000.5, 2005.5, 2010.5, 2015.5, 2020.5],
        labels=["1970-1990", "1991-2000", "2000-2005", "2006-2010", "2011-2015", "2015-2020", "2020+"])
    .struct.field("category").cast(pl.Utf8),    # year, binned

    pl.col("rating"),   # rating, one-hot
    parse_multi_features(pl.col("genres")),
    parse_multi_features(pl.col("studios")),
    pl.col("anime_rates_count").alias("popularity_count")
)


# Expanding and preparing user features
# Total history len
# Their latest history statistics:
# level of activity last month in respect to average level of activity
# level of activity last month compared to user average level of activity last month
# Most active day of the week based on avg_time_watching
# Нишевость - the average rarity of watched items globally/lately
# Testing hypothesis for uniform distribution for watched genres (Насколько пользователь универсален)
# доли жанров в истории пользователя (multi-hot encoding)
# most popular rating


# Expanding and preparing interactions (context) features
# created_at -> month, time_of_day (cyclic encoding), weekday
#----------------------------------------------------------------------------------------------------------


# Making a time split
T_split = lf_rates.select(
    pl.col("created_at").quantile(TRAIN_SHARE, interpolation="nearest")
).collect(engine="streaming").item()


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