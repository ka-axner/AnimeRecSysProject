### RAW -> PROCESSED
import datetime
import gc
import os
import polars as pl

TRAIN_SHARE = 0.9
MIN_RATES_PER_USER = 5
MIN_RATES_PER_ANIME = 40
MIN_ANIME_PER_STUDIO = 10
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


# Making a time split
T_split = lf_rates.select(
    pl.col("created_at").quantile(TRAIN_SHARE, interpolation="nearest")
).collect(engine="streaming").item()

# Functions helpful in feature engineering ---------------------------------------------------------------
def min_max_normalize(x: pl.Expr) -> pl.Expr:
    x_max = x.max()
    x_min = x.min()
    return (x - x_min) / (x_max - x_min)


def parse_multi_features(col: pl.Expr) -> pl.Expr:
    return (col.cast(pl.Utf8).fill_null("unknown").str.split(", ")
            .list.eval(pl.element().str.strip_chars())
    )


def fit_vocab(s: pl.Series, extra=()):
    keys = (s.value_counts()
            .sort("count", descending=True)
            .get_column(s.name)
            .to_list())
    return {k: i for i, k in enumerate([*extra, *keys])}


def fit_scalar_vocab(df, col, min_count=None, extra=()):
    vc = (df.group_by(col).agg(pl.len().alias("n"))
            .filter(pl.col("n") >= (min_count or 1))
            .sort("n", descending=True))
    return {k: i for i, k in enumerate([*extra, *vc.get_column(col).to_list()])}



# TODO Обрабатываем выбросы в активности пользователей для фильтрации "вбросов" items в списки пользователей ---


# ---------------------------------------------------------------------------------------------------------


# Preparing features --------------------------------------------------------------------------------------
# Item features:
# Normalize score
# Bin episodes
# aired_on -> year (binning), season
# Genres, Studios multi-hot encoding
# Rating, Kind one-hot encoding

# User features
# Total history len
# Their latest history statistics:
# level of activity last month in respect to average level of activity
# level of activity last month compared to user average level of activity last month
# Most active day of the week based on avg_time_watching
# Нишевость - the average rarity of watched items globally/lately
# Entropy of distribution for watched genres (Насколько пользователь универсален)
# доли жанров в истории пользователя (multi-hot encoding)
# most popular rating

# Context features
# created_at -> month

# Удаление лишних типов контента (kind) (реклама и промо-ролики)
lf_anime = lf_anime.filter(
    (pl.col("kind") != "pv") &
    (pl.col("kind") != "cm")
)

# Обработка пропусков rating
lf_anime = lf_anime.with_columns(
    pl.when((pl.col("rating").is_null()) | (pl.col("rating") == "none")).then(pl.lit("unknown")).otherwise(pl.col("rating"))
)


# Получение статичных контекстных фич (время) и разделение на недели для накопительных фичей
lf_rates = (
    lf_rates
    .with_columns(pl.col("created_at").str.to_datetime(time_zone="Europe/Moscow"))
    .drop_nulls("created_at")
    .with_columns(
        pl.col("created_at").dt.truncate(FEATURE_UPDATE_CADENCE).alias("week"),
        pl.col("created_at").dt.month().alias("month").sub(1),
        pl.col("created_at").dt.weekday().alias("dow").sub(1),
    )
    .drop("created_at").sort("week")
)


# Заметки на полях: доступа к реальным данным нет, но некоторые признаки должны быть в идеале также накопительными
# (например, average score предмета менялся в течение времени, но мы взяли лишь его снапшот из апреля 2026)

lf_anime = lf_anime.select(
    pl.col("id"), # id
    pl.col("kind"),     # kind, one-hot
    pl.when(
        (pl.col("score").is_null()) | (pl.col("score") == 0)
    ).then(AVG_ANIME_SCORE).otherwise(min_max_normalize(pl.col("score"))).alias("community_score"),     # score normalized
    pl.when(
        (pl.col("episodes").is_null()) | (pl.col("episodes") == 0)
    )
    .then(pl.lit("unknown"))
    .otherwise(
        pl.col("episodes").cast(pl.Float64)
        .cut(
            breaks=[1.5, 9.5, 15.5, 22.5, 29.5, 49.5],
            labels=["1", "2-9", "10-15", "16-22", "23-29", "30-50", "51+"])
        .struct.field("category").cast(pl.Utf8)
    ).alias("episodes_binned"),          # episodes binned
    pl.col("episodes"), # episodes unchanged, for watchtime calculation in user features later

    # сезон аниме по месяцу релиза: (month-1)//3 -> 0..3
    pl.col("aired_on"),  # для item_age на событиях
    ((pl.col("aired_on").str.to_datetime().dt.month() - 1) // 3)
    .replace_strict({0: "winter", 1: "spring", 2: "summer", 3: "fall"}, default="unknown")
    .alias("season"),   # season
    pl.col("aired_on").str.to_datetime().dt.year().cast(pl.Float64)
    .cut(
        breaks=[1990.5, 2000.5, 2005.5, 2010.5, 2015.5, 2020.5],
        labels=["1970-1990", "1991-2000", "2001-2005", "2006-2010", "2011-2015", "2015-2020", "2020+"])
    .struct.field("category").cast(pl.Utf8).alias("year_binned"),    # year, binned

    pl.col("rating"),   # rating, one-hot
    parse_multi_features(pl.col("genres")),
    parse_multi_features(pl.col("studios")),
)

lf_rates = lf_rates.join(lf_anime, left_on="anime_id", right_on="id", how="left")

# Preparing vocabularies
train_rates = lf_rates.filter(pl.col("week") < T_split)

user_vocab   = fit_vocab(train_rates.select(pl.col("user_id")).collect().get_column("user_id"),   extra=("<UNK>",))     # индекс 0 = UNK
item_vocab   = fit_vocab(train_rates.select(pl.col("anime_id")).collect().get_column("anime_id"),   extra=("<UNK>",))
genre_vocab  = fit_scalar_vocab(train_rates.explode("genres"), "genres", extra=("<UNK>",))
studio_vocab = fit_scalar_vocab(train_rates.explode("studios"), "studios", min_count=MIN_ANIME_PER_STUDIO,
                                extra=("<UNK>", "<OTHER>"))     # 1 = OTHER (хвост)

# Фиксированные словари


KIND_VOCAB   = {"<UNK>": 0, "tv_special": 1, "ona": 2, "tv": 3, "movie": 4, "ova": 5, "special": 6}
RATING_VOCAB = {"<UNK>": 0, "pg": 1, "r": 2, "pg_13": 3, "g": 4, "r_plus": 5}
SEASON_VOCAB = {"<UNK>": 0, "winter": 1, "spring": 2, "summer": 3, "fall": 4}
#"1", "2-9", "10-15", "16-22", "23-29", "30-50", "51+"
EP_VOCAB     = {"<UNK>": 0, "1": 1, "2-9": 2, "10-15": 3, "16-22": 4, "23-29": 5, "30-50": 6, "51+": 7}
#"1970-1990", "1991-2000", "2001-2005", "2006-2010", "2011-2015", "2015-2020", "2020+"
YEAR_VOCAB   = {"<UNK>": 0, "1970-1990": 1, "1991-2000": 2, "2001-2005": 3, "2006-2010": 4, "2011-2015": 5, "2015-2020": 6, "2020+": 7}
#MONTH_VOCAB = {"january": 0, "february": 1, "march": 2, "april": 3, "may": 4, "june": 5, "july": 6, "august": 7, "september": 8, "october": 9, "november": 10, "december": 11, "<UNK>": 12}
#HLEN_VOCAB   = {"none": 0, "1": 1, "2-5": 2, "6-20": 3, "21-100": 4, "100+": 5}
#REC_VOCAB    = {"unknown": 0, "<1w": 1, "1-4w": 2, "1-3m": 3, "3-12m": 4, "1y+": 5}

def cat_idx(col, vocab):   # строка -> индекс, неизвестное -> 0 (UNK)
    return pl.col(col).replace_strict(vocab, default=0, return_dtype=pl.Int32)

item_genre_map = lf_anime.select("id", "genres").with_columns(
    pl.col("genres").map_elements(lambda gs: [genre_vocab.get(g, 0) for g in gs],
                                  return_dtype=pl.List(pl.Int32)).alias("genre_idx")
).select("id", "genre_idx")
item_studio_map = lf_anime.select("id", "studios").with_columns(
    pl.col("studios").map_elements(lambda gs: [studio_vocab.get(g, studio_vocab["<OTHER>"]) for g in gs],
                                  return_dtype=pl.List(pl.Int32)).alias("studio_idx")
).select("id", "studio_idx")

lf_rates = (
    lf_rates.join(item_genre_map, left_on="anime_id", right_on="id", how="left").join(item_studio_map, left_on="anime_id", right_on="id", how="left")
      .with_columns(
          cat_idx("studio", studio_vocab).alias("studio_idx"),
          cat_idx("kind",   KIND_VOCAB).alias("kind_idx"),
          cat_idx("rating", RATING_VOCAB).alias("rating_idx"),
          cat_idx("season", SEASON_VOCAB).alias("season_idx"),
          cat_idx("episodes_binned", EP_VOCAB).alias("ep_bin_idx"),
          cat_idx("year_binned", YEAR_VOCAB).alias("year_idx"),
          cat_idx("user_id", user_vocab).alias("user_idx"),
          cat_idx("anime_id", item_vocab).alias("anime_idx"),
      )
)


# Imitating daily snapshots and adding time-sensitive user and context features

# User накопительные фичи
# Their latest history statistics:
# level of activity last week in respect to average level of activity
# level of activity last week compared to user average level of activity last week

# Нишевость - the average rarity of watched items globally/lately (logarithm of (total interactions / this item interactions)). Need to account for low values when the item is cold
# Entropy of distribution for watched genres (Насколько пользователь универсален)

# доли жанров в истории пользователя (multi-hot encoding, genre[n] = 1 * share)
# Считаем watch_time и активность юзера. Если активность выше физической возможной (16 * 7 часов в неделю), ставим month = 13 (UNK) в фичах указанных событий?
u_week = (
    lf_rates.group_by_dynamic("week", every=FEATURE_UPDATE_CADENCE, group_by="user_idx",
                              closed="left", label="left")
      .agg(
          pl.len().alias("n"),
          pl.col("watch_min").sum().alias("wmin"),
          pl.col("item_idf").sum().alias("idf_sum"),
      )
      .sort("user_idx", "week")
      .with_columns(
          pl.col("n").cum_sum().over("user_idx").alias("hist_len"),
          pl.col("wmin").cum_sum().over("user_idx").alias("wmin_cum"),
          pl.col("idf_sum").cum_sum().over("user_idx").alias("idf_cum"),
          (pl.col("idf_sum").cum_sum() - pl.col("idf_sum").cum_sum().shift(1).fill_null(0))
            .over("user_idx").alias("idf_recent"),
          (pl.col("n").cum_sum() - pl.col("n").cum_sum().shift(1).fill_null(0))
            .over("user_idx").alias("n_recent"),
          pl.int_range(pl.len()).over("user_idx").alias("week_no"),   # 0,1,2... внутри юзера
      )
      .with_columns(
          # средняя активность за прошлые недели, БЕЗ текущей: (cum − текущая) / номер недели
          pl.when(pl.col("week_no") > 0)
            .then((pl.col("wmin_cum") - pl.col("wmin")) / pl.col("week_no"))
            .otherwise(None).alias("mean_wmin_prev"),
      )
      .with_columns(
          # уровень активности: лог-отношение, 0 = «как обычно» (ваш пункт про activity)
          pl.when(pl.col("mean_wmin_prev") > 0)
            .then((pl.col("wmin") / pl.col("mean_wmin_prev")).log())
            .otherwise(None).alias("activity_log_ratio"),
      )
)

#----------------------------------------------------------------------------------------------------------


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
train_rates = train_rates.drop("status")
val_rates = val_rates.drop("status")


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