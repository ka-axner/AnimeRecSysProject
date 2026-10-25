### RAW -> PROCESSED
import datetime
import gc
import json
import math
import os
import time
import numpy as np
import polars as pl

# Увеличиваем лимит до 120 ГБ (безопасно при 150 ГБ свободно)
os.environ["POLARS_OOC_DISK_BUDGET_MB"] = "120_000"
start_time = time.perf_counter()

TRAIN_SHARE = 0.9
MIN_RATES_PER_USER = 5
MIN_RATES_PER_ANIME = 40
MIN_ANIME_PER_STUDIO = 10
AMOUNT_OF_SCORES_REQUIRED_TO_SHOW_TRUE_AVERAGE = 100
AVG_COMMUNITY_SCORE = 7.663
ALLOWED_STATUSES = ["completed", "watching", "dropped"]
FEATURE_UPDATE_CADENCE = "1w"
USER_HISTORY_FEATURES_WINDOW = 4 # Weeks

NOW = str(datetime.datetime.now().date()) + "_" + str(datetime.datetime.now().hour)

os.makedirs(os.path.dirname(f"../../data/processed old/{NOW}/"), exist_ok=True)
os.makedirs(os.path.dirname(f"../../data/tmp/{NOW}/"), exist_ok=True)

RAW_ANIME_PATH = "../../data/raw/anime_2026-09-28.parquet"
RAW_USERS_PATH = "../../data/raw/users_2026-09-28.parquet"
RAW_RATES_PATH = "../../data/raw/users_rates_2026-09-28.parquet"

TEMPORARY_ANIME_PATH = f"../../data/tmp/{NOW}/anime.parquet"
TEMPORARY_USERS_PATH = f"../../data/tmp/{NOW}/users.parquet"
TEMPORARY_RATES_PATH = f"../../data/tmp/{NOW}/rates.parquet"
TEMPORARY_TRAIN_PATH = f"../../data/tmp/{NOW}/train.parquet"
TEMPORARY_VAL_PATH = f"../../data/tmp/{NOW}/val.parquet"

PROCESSED_ANIME_PATH = f"../../data/processed old/{NOW}/anime.parquet"
PROCESSED_USERS_PATH = f"../../data/processed old/{NOW}/users.parquet"
PROCESSED_TRAIN_PATH = f"../../data/processed old/{NOW}/train.parquet"
PROCESSED_VAL_PATH = f"../../data/processed old/{NOW}/val.parquet"

lf_anime = pl.scan_parquet(RAW_ANIME_PATH)
lf_users = pl.scan_parquet(RAW_USERS_PATH)
lf_rates = pl.scan_parquet(RAW_RATES_PATH)

# Temporary filtration
lf_rates = lf_rates.filter(
    pl.col("created_at").str.to_datetime(time_zone="Europe/Moscow").dt.year() >= 2023
)

lf_anime_len_initial = lf_anime.select("id").count().collect(engine="streaming").item()
lf_users_len_initial = lf_users.select("id").count().collect(engine="streaming").item()
lf_rates_len_initial = lf_rates.select("rate_id").count().collect(engine="streaming").item()

# Удаление аномальных значений score
lf_anime = lf_anime.filter(pl.col("score").is_null() | (pl.col("score") >= 0))
lf_rates = lf_rates.filter(pl.col("score").is_null() | (pl.col("score") >= 0))
print("Anomalous scores deleted\n")

# Удаление тех оценок, у которых status not in (completed, watching...)
lf_rates = lf_rates.filter(pl.col("status").is_in(ALLOWED_STATUSES))
print("Ensured allowed statuses\n")

# Удаление лишних типов контента (kind)
lf_anime = lf_anime.filter(pl.col("kind").is_in(["pv", "cm"]).fill_null(False).not_())

# Making sure that all anime are in rates, and all rates items are in anime
lf_rates = lf_rates.join(lf_anime.select("id"), left_on="anime_id", right_on="id", how="semi")
lf_anime = lf_anime.join(lf_rates.select("anime_id"), left_on="id", right_on="anime_id", how="semi")
print("Incorrect links deleted\n")

# Удаление дубликатов
lf_users = lf_users.unique(subset=["id"], keep="any")
lf_rates = lf_rates.sort("created_at", descending=True).unique(subset=["user_id", "anime_id"])
lf_anime = lf_anime.sort("aired_on", descending=True).unique(subset=["id"], keep="last")

lf_users.sink_parquet(TEMPORARY_USERS_PATH, engine="streaming")
lf_anime.sink_parquet(TEMPORARY_ANIME_PATH, engine="streaming")
lf_rates.sink_parquet(TEMPORARY_RATES_PATH, engine="streaming")

lf_users = pl.scan_parquet(TEMPORARY_USERS_PATH)
lf_anime = pl.scan_parquet(TEMPORARY_ANIME_PATH)
lf_rates = pl.scan_parquet(TEMPORARY_RATES_PATH)
print("Duplicates deleted\n")

# Making a time split
T_split = lf_rates.select(
    pl.col("created_at").str.to_datetime(time_zone="Europe/Moscow").dt.timestamp("ms").quantile(TRAIN_SHARE, interpolation="nearest")
).collect(engine="streaming").item()

# Functions helpful in feature engineering ---------------------------------------------------------------
def parse_multi_features(col: pl.Expr) -> pl.Expr:
    return col.cast(pl.Utf8).fill_null("unknown").str.split(", ").list.eval(pl.element().str.strip_chars())

def fit_vocab(s: pl.Series, extra=()):
    keys = s.value_counts(sort=True).get_column(s.name).to_list()
    return {k: i for i, k in enumerate([*extra, *keys])}

def fit_scalar_vocab(df, col, min_count=None, extra=()):
    vc = (df.group_by(col).agg(pl.len().alias("n"))
            .filter(pl.col("n") >= (min_count or 1))
            .sort("n", descending=True))
    return {k: i for i, k in enumerate([*extra, *vc.get_column(col).to_list()])}

def cat_idx(col, vocab):
    return pl.col(col).cast(pl.Utf8).replace_strict(vocab, default=0, return_dtype=pl.Int32).fill_null(0)

# ==============================================================================
# ЭТАП 1: Базовые фичи и словари (сохраняем в Checkpoint 1)
# ==============================================================================
print("Stage 1: Base features and vocab mapping...")

lf_anime = lf_anime.with_columns(
    pl.when((pl.col("rating").is_null()) | (pl.col("rating") == "none")).then(pl.lit("unknown")).otherwise(pl.col("rating"))
)

lf_rates = (
    lf_rates
    .with_columns(pl.col("created_at").str.to_datetime(time_zone="Europe/Moscow").alias("timestamp"))
    .drop("created_at")
    .drop_nulls("timestamp")
    .with_columns(
        pl.col("timestamp").dt.truncate(FEATURE_UPDATE_CADENCE).alias("ts_week"),
        pl.col("timestamp").dt.month().alias("month").sub(1),
        pl.col("timestamp").dt.weekday().sub(1).alias("dow"),
        pl.col("score").alias("personal_score")
    )
    .drop("timestamp").sort("ts_week")
)

lf_anime = lf_anime.select(
    pl.col("id"), pl.col("kind"),
    pl.when((pl.col("episodes").is_null()) | (pl.col("episodes") == 0)).then(pl.lit("unknown"))
      .otherwise(pl.col("episodes").cast(pl.Float64).cut(breaks=[1.5, 9.5, 15.5, 22.5, 29.5, 49.5], labels=["1", "2-9", "10-15", "16-22", "23-29", "30-50", "51+"]).cast(pl.Utf8)).alias("episodes_binned"),
    pl.col("episodes"), pl.col("aired_on"),
    ((pl.col("aired_on").str.to_datetime().dt.month() - 1) // 3).replace_strict({0: "winter", 1: "spring", 2: "summer", 3: "fall"}, default="unknown").alias("season"),
    pl.col("aired_on").str.to_datetime().dt.year().cast(pl.Float64).cut(breaks=[1990.5, 2000.5, 2005.5, 2010.5, 2015.5, 2020.5], labels=["1970-1990", "1991-2000", "2001-2005", "2006-2010", "2011-2015", "2015-2020", "2020+"]).cast(pl.Utf8).alias("year_binned"),
    pl.col("rating"),
    pl.col("genres").cast(pl.Utf8).fill_null("unknown").str.split(",").list.eval(pl.element().str.strip_chars()).alias("genres"),
    pl.col("studios").cast(pl.Utf8).fill_null("unknown").str.split(",").list.eval(pl.element().str.strip_chars()).alias("studios"),
)

lf_rates = lf_rates.join(lf_anime, left_on="anime_id", right_on="id", how="left")

# Словари
train_rates_initial = lf_rates.filter(pl.col("ts_week").dt.timestamp("ms") < T_split)
user_vocab = fit_vocab(train_rates_initial.select(pl.col("user_id").cast(pl.Utf8)).collect().get_column("user_id"), extra=("<UNK>",))
item_vocab = fit_vocab(train_rates_initial.select(pl.col("anime_id").cast(pl.Utf8)).collect().get_column("anime_id"), extra=("<UNK>",))
genre_vocab = fit_scalar_vocab(lf_anime.select("genres").explode("genres").cast(pl.Utf8).collect(), "genres", extra=("<UNK>",))
studio_vocab = fit_scalar_vocab(lf_anime.select("studios").explode("studios").cast(pl.Utf8).collect(), "studios", min_count=MIN_ANIME_PER_STUDIO, extra=("<UNK>", "<OTHER>"))

KIND_VOCAB = {"<UNK>": 0, "tv_special": 1, "ona": 2, "tv": 3, "movie": 4, "ova": 5, "special": 6}
KIND_EP_MIN = {"<UNK>": 24.0, "tv": 24.0, "tv_special": 45.0, "movie": 100.0, "ova": 35.0, "ona": 22.0, "special": 20.0}
RATING_VOCAB = {"<UNK>": 0, "pg": 1, "r": 2, "pg_13": 3, "g": 4, "r_plus": 5}
SEASON_VOCAB = {"<UNK>": 0, "winter": 1, "spring": 2, "summer": 3, "fall": 4}
EP_VOCAB = {"<UNK>": 0, "1": 1, "2-9": 2, "10-15": 3, "16-22": 4, "23-29": 5, "30-50": 6, "51+": 7}
YEAR_VOCAB = {"<UNK>": 0, "1970-1990": 1, "1991-2000": 2, "2001-2005": 3, "2006-2010": 4, "2011-2015": 5, "2015-2020": 6, "2020+": 7}

item_genre_map = lf_anime.select("id", "genres").with_columns(
    pl.col("genres").list.eval(pl.element().cast(pl.Utf8).replace_strict(genre_vocab, default=0)).alias("genre_idx")
).select("id", "genre_idx")

item_studio_map = lf_anime.select("id", "studios").with_columns(
    pl.col("studios").list.eval(pl.element().cast(pl.Utf8).replace_strict(studio_vocab, default=studio_vocab["<OTHER>"])).alias("studio_idx")
).select("id", "studio_idx")

print("Saving CP1a (genres join)...")
CP1_PATH = f"../../data/tmp/{NOW}/rates_cp1.parquet"
cp1a_path = f"../../data/tmp/{NOW}/rates_cp1a.parquet"
cp1b_path = f"../../data/tmp/{NOW}/rates_cp1b.parquet"
cp1c_path = f"../../data/tmp/{NOW}/rates_cp1c.parquet"
cp1d_path = f"../../data/tmp/{NOW}/rates_cp1d.parquet"

(
    lf_rates
    .join(item_genre_map, left_on="anime_id", right_on="id", how="left")
    .join(item_studio_map, left_on="anime_id", right_on="id", how="left")
    .sink_parquet(cp1a_path, engine="streaming")
)

print("Saving CP1b (ID encoding)...")
lf_rates_temp2 = pl.scan_parquet(cp1a_path)
lf_rates_ids = (
    lf_rates_temp2.with_columns(
        cat_idx("user_id", user_vocab).alias("user_idx"),
        cat_idx("anime_id", item_vocab).alias("anime_idx"),
    )
)
lf_rates_ids.sink_parquet(cp1b_path, engine="streaming")

print("Saving CP1c (categoricals part 1)...")
lf_rates_temp3 = pl.scan_parquet(cp1b_path)
lf_rates_cats1 = (
    lf_rates_temp3.with_columns(
        cat_idx("kind", KIND_VOCAB).alias("kind_idx"),
        cat_idx("rating", RATING_VOCAB).alias("rating_idx"),
    )
)
lf_rates_cats1.sink_parquet(cp1c_path, engine="streaming")

print("Saving CP1d (categoricals part 2)...")
lf_rates_temp4 = pl.scan_parquet(cp1c_path)
lf_rates_cats2 = (
    lf_rates_temp4.with_columns(
        cat_idx("season", SEASON_VOCAB).alias("season_idx"),
        cat_idx("episodes_binned", EP_VOCAB).alias("ep_bin_idx"),
    )
)
lf_rates_cats2.sink_parquet(cp1d_path, engine="streaming")

print("Saving CP1 (final categoricals)...")
lf_rates_temp5 = pl.scan_parquet(cp1d_path)
lf_rates_base = (
    lf_rates_temp5.with_columns(
        cat_idx("year_binned", YEAR_VOCAB).alias("year_idx"),
    )
)
lf_rates_base.sink_parquet(CP1_PATH, engine="streaming")
lf_rates = pl.scan_parquet(CP1_PATH)
print("Checkpoint 1 saved.")


# ==============================================================================
# ЭТАП 2: Item Features (РАЗБИТ НА ПОДБЛОКИ для снижения нагрузки на диск)
# ==============================================================================
print("Stage 2: Item point-in-time features...")

cp2a_path = f"../../data/tmp/{NOW}/rates_cp2a.parquet"
cp2b_path = f"../../data/tmp/{NOW}/rates_cp2b.parquet"
cp2c_path = f"../../data/tmp/{NOW}/rates_cp2c.parquet"
CP2_PATH = f"../../data/tmp/{NOW}/rates_cp2.parquet"

# 2a: Базовый расчет watch_min
print("  -> 2a: Calculating watch_min...")
(
    lf_rates.with_columns(
        (pl.col("episodes").fill_null(0).cast(pl.Float64) * pl.col("kind").fill_null("<UNK>").replace_strict(KIND_EP_MIN, default=0.0, return_dtype=pl.Float64)).alias("watch_min")
    ).sink_parquet(cp2a_path, engine="streaming")
)

# 2b: Глобальные недельные агрегаты
print("  -> 2b: Calculating week_total...")
(
    pl.scan_parquet(cp2a_path)
    .sort("ts_week")
    .group_by_dynamic("ts_week", every=FEATURE_UPDATE_CADENCE, closed="left", label="left")
    .agg(pl.len().alias("n"))
    .sort("ts_week")
    .with_columns(
        pl.col("ts_week").dt.offset_by(FEATURE_UPDATE_CADENCE).alias("wt_sw"),
        pl.col("n").cum_sum().alias("cum_total")
    )
    .select("wt_sw", "cum_total")
    .sink_parquet(cp2b_path, engine="streaming")
)

# 2c: Агрегаты по предметам (anime) и расчет метрик
print("  -> 2c: Calculating item metrics (idf, community_score)...")
(
    pl.scan_parquet(cp2a_path)
    .sort("anime_idx", "ts_week") # Сортируем для group_by_dynamic
    .group_by_dynamic("ts_week", every=FEATURE_UPDATE_CADENCE, group_by="anime_idx", closed="left", label="left")
    .agg(
        pl.len().alias("n"),
        (pl.col("score") > 0).sum().alias("ns"),
        pl.when(pl.col("score") > 0).then(pl.col("score")).otherwise(0.0).sum().alias("s_sum")
    )
    .with_columns(
        pl.col("ts_week").dt.offset_by(FEATURE_UPDATE_CADENCE).alias("i_sw"),
        pl.col("n").cum_sum().over("anime_idx").alias("cum_n"),
        pl.col("ns").cum_sum().over("anime_idx").alias("cum_ns"),
        pl.col("s_sum").cum_sum().over("anime_idx").alias("cum_s"),
    )
    # 🔥 КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ:
    # join_asof БЕЗ аргумента 'by' требует, чтобы левая таблица была отсортирована
    # строго по ключу объединения (left_on="i_sw")!
    .sort("i_sw")
    .join_asof(
        pl.scan_parquet(cp2b_path).sort("wt_sw"),
        left_on="i_sw", right_on="wt_sw", strategy="backward"
    )
    .with_columns(
        ((pl.col("cum_total") + 1) / pl.col("cum_n").clip(5, 10**9)).log().alias("item_idf"),
        ((pl.col("cum_ns") / (pl.col("cum_ns") + AMOUNT_OF_SCORES_REQUIRED_TO_SHOW_TRUE_AVERAGE)) * (pl.col("cum_s") / pl.col("cum_ns").clip(1.0))
         + (AMOUNT_OF_SCORES_REQUIRED_TO_SHOW_TRUE_AVERAGE / (pl.col("cum_ns") + AMOUNT_OF_SCORES_REQUIRED_TO_SHOW_TRUE_AVERAGE)) * AVG_COMMUNITY_SCORE).alias("community_score_t"),
    )
    .select("anime_idx", "i_sw", "item_idf", "community_score_t")
    # Сортируем для следующего шага (2d), где уже будет использоваться by="anime_idx"
    .sort(["anime_idx", "i_sw"])
    .sink_parquet(cp2c_path, engine="streaming")
)

# 2d: Финальный join_asof для Этапа 2
print("  -> 2d: Final join for Stage 2...")
(
    pl.scan_parquet(cp2a_path)
    # КРИТИЧЕСКИ ВАЖНО: сортируем левую таблицу по 'by', затем по 'on'
    .sort(["anime_idx", "ts_week"])
    .join_asof(
        pl.scan_parquet(cp2c_path).sort(["anime_idx", "i_sw"]),
        left_on="ts_week", right_on="i_sw", by="anime_idx", strategy="backward"
    )
    .drop("i_sw")
    .with_columns(
        pl.col("item_idf").fill_null(0.0),
        pl.col("community_score_t").fill_null(AVG_COMMUNITY_SCORE / 10)
    )
    .sink_parquet(CP2_PATH, engine="streaming")
)
lf_rates = pl.scan_parquet(CP2_PATH)
print("Checkpoint 2 saved.")


# ==============================================================================
# ЭТАП 3: User Features (РАЗБИТ НА ПОДБЛОКИ для снижения нагрузки на диск)
# ==============================================================================
print("Stage 3: User point-in-time features...")

cp3a_path = f"../../data/tmp/{NOW}/rates_cp3a.parquet"
cp3b_path = f"../../data/tmp/{NOW}/rates_cp3b.parquet"
cp3c_path = f"../../data/tmp/{NOW}/rates_cp3c.parquet"
cp3d_path = f"../../data/tmp/{NOW}/rates_cp3d.parquet"
cp3e_path = f"../../data/tmp/{NOW}/rates_cp3e.parquet"
CP3_PATH = f"../../data/tmp/{NOW}/rates_cp3.parquet"

# 3a: Базовые недельные агрегаты пользователя
print("  -> 3a: Calculating base user weekly metrics...")
(
    pl.scan_parquet(CP2_PATH)
    .sort("ts_week")
    .group_by_dynamic("ts_week", every=FEATURE_UPDATE_CADENCE, group_by="user_idx", closed="left", label="left")
    .agg(
        pl.len().alias("n"),
        pl.col("watch_min").sum().alias("wmin"),
        pl.col("item_idf").sum().alias("idf_sum")
    )
    .sort("user_idx", "ts_week")
    .with_columns(
        pl.col("n").cum_sum().over("user_idx").alias("hist_len"),
        pl.col("wmin").cum_sum().over("user_idx").alias("wmin_cum"),
        pl.col("idf_sum").cum_sum().over("user_idx").alias("idf_cum"),
        (pl.col("idf_sum").cum_sum() - pl.col("idf_sum").cum_sum().shift(USER_HISTORY_FEATURES_WINDOW).fill_null(0)).over("user_idx").alias("idf_recent"),
        (pl.col("n").cum_sum() - pl.col("n").cum_sum().shift(USER_HISTORY_FEATURES_WINDOW).fill_null(0)).over("user_idx").alias("n_recent"),
        pl.int_range(pl.len()).over("user_idx").alias("week_no"),
    )
    .with_columns(
        pl.when(pl.col("week_no") > 0).then((pl.col("wmin_cum") - pl.col("wmin")) / pl.col("week_no")).otherwise(None).alias("mean_wmin_prev"),
    )
    .with_columns(
        pl.when(pl.col("mean_wmin_prev") > 0).then((pl.col("wmin") / pl.col("mean_wmin_prev")).log()).otherwise(None).alias("activity_log_ratio"),
    )
    .sink_parquet(cp3a_path, engine="streaming")
)

# 3b: Расчет глобальной активности и финальный u_snap
print("  -> 3b: Calculating global activity and u_snap...")
(
    pl.scan_parquet(cp3a_path)
    .join(
        pl.scan_parquet(cp3a_path)
        .group_by("ts_week")
        .agg((pl.col("wmin").sum() / pl.len()).alias("glob_mean"))
        .sort("ts_week")
        .with_columns(pl.col("glob_mean").shift(USER_HISTORY_FEATURES_WINDOW).alias("glob_mean_prev"))
        .select("ts_week", "glob_mean_prev"),
        on="ts_week", how="left"
    )
    .with_columns(
        (pl.col("wmin") / pl.col("glob_mean_prev")).log().fill_null(0.0).alias("activity_vs_global")
    )
    .with_columns(pl.col("ts_week").dt.offset_by(FEATURE_UPDATE_CADENCE).alias("u_sw"))
    .select(
        "user_idx", "u_sw", "hist_len",
        (pl.col("idf_cum") / pl.col("hist_len")).alias("niche_avg"),
        (pl.col("idf_recent") / pl.col("n_recent")).alias("niche_recent"),
        "activity_log_ratio", "activity_vs_global"
    )
    .sort("user_idx", "u_sw")
    .sink_parquet(cp3b_path, engine="streaming")
)

# 3c: ud_snap (любимый день недели)
print("  -> 3c: Calculating ud_snap (fav_dow)...")
(
    pl.scan_parquet(CP2_PATH)
    .sort("user_idx", "ts_week")
    .group_by_dynamic("ts_week", every=FEATURE_UPDATE_CADENCE, group_by=["user_idx", "dow"], closed="left", label="left")
    .agg(pl.col("watch_min").sum().alias("wmin_d"))
    .sort("user_idx", "dow", "ts_week")
    .with_columns(pl.col("wmin_d").cum_sum().over(["user_idx", "dow"]).alias("wmin_d_cum"))
    .group_by(["user_idx", "ts_week"])
    .agg(pl.col("dow").sort_by(["wmin_d_cum", "dow"]).last().alias("fav_dow"))
    .with_columns(pl.col("ts_week").dt.offset_by(FEATURE_UPDATE_CADENCE).alias("d_sw"))
    .drop("ts_week")
    .sort("user_idx", "d_sw")
    .sink_parquet(cp3c_path, engine="streaming")
)

# 3d: ur_snap (любимый рейтинг)
print("  -> 3d: Calculating ur_snap (fav_rating)...")
(
    pl.scan_parquet(CP2_PATH)
    .filter(pl.col("rating_idx") > 0)
    .sort("user_idx", "ts_week")
    .group_by_dynamic("ts_week", every=FEATURE_UPDATE_CADENCE, group_by=["user_idx", "rating_idx"], closed="left", label="left")
    .agg(pl.len().alias("nr"))
    .sort("user_idx", "rating_idx", "ts_week")
    .with_columns(pl.col("nr").cum_sum().over(["user_idx", "rating_idx"]).alias("nr_cum"))
    .group_by(["user_idx", "ts_week"])
    .agg(pl.col("rating_idx").sort_by(["nr_cum", "rating_idx"]).last().alias("fav_rating"))
    .with_columns(pl.col("ts_week").dt.offset_by(FEATURE_UPDATE_CADENCE).alias("r_sw"))
    .drop("ts_week")
    .sort("user_idx", "r_sw")
    .sink_parquet(cp3d_path, engine="streaming")
)

# 3e: ug_snap (жанры пользователя и энтропия)
print("  -> 3e: Calculating ug_snap (genre entropy)...")
(
    pl.scan_parquet(CP2_PATH)
    .sort("user_idx", "ts_week")
    .explode("genre_idx")
    .drop_nulls("genre_idx")
    .group_by_dynamic("ts_week", every=FEATURE_UPDATE_CADENCE, group_by=["user_idx", "genre_idx"], closed="left", label="left")
    .agg(pl.len().alias("gn"))
    .with_columns(pl.col("gn").sum().over(["user_idx", "ts_week"]).alias("week_total"))
    .with_columns((pl.col("gn") / pl.col("week_total")).cast(pl.Float32).alias("share"))
    .group_by(["user_idx", "ts_week"])
    .agg(
        pl.col("genre_idx").alias("ug_idx"),
        pl.col("share").alias("ug_w"),
        (-(pl.col("share") * pl.col("share").log()).sum()).fill_null(0.0).cast(pl.Float32).alias("genre_entropy")
    )
    .with_columns(pl.col("ts_week").dt.offset_by(FEATURE_UPDATE_CADENCE).alias("g_sw"))
    .drop("ts_week")
    .sort("user_idx", "g_sw")
    .sink_parquet(cp3e_path, engine="streaming")
)

# 3f: Финальный join_asof всех пользовательских снапшотов
print("  -> 3f.1: Joining u_snap and ug_snap...")
cp3f_1_path = f"../../data/tmp/{NOW}/rates_3f_1.parquet"

(
    pl.scan_parquet(CP2_PATH)
    # КРИТИЧЕСКИ ВАЖНО: сортировка сначала по 'by', потом по 'on' для join_asof!
    .sort("user_idx", "ts_week")
    .join_asof(
        pl.scan_parquet(cp3b_path).sort("user_idx", "u_sw"),
        left_on="ts_week", right_on="u_sw", by="user_idx", strategy="backward"
    )
    .join_asof(
        pl.scan_parquet(cp3e_path).sort("user_idx", "g_sw"),
        left_on="ts_week", right_on="g_sw", by="user_idx", strategy="backward"
    )
    .sink_parquet(cp3f_1_path, engine="streaming")
)

print("  -> 3f.2: Joining ud_snap and ur_snap (Final Stage 3)...")
(
    pl.scan_parquet(cp3f_1_path)
    .sort("user_idx", "ts_week") # Снова сортируем перед следующей парой джойнов
    .join_asof(
        pl.scan_parquet(cp3c_path).sort("user_idx", "d_sw"),
        left_on="ts_week", right_on="d_sw", by="user_idx", strategy="backward"
    )
    .join_asof(
        pl.scan_parquet(cp3d_path).sort("user_idx", "r_sw"),
        left_on="ts_week", right_on="r_sw", by="user_idx", strategy="backward"
    )
    .sink_parquet(CP3_PATH, engine="streaming")
)

lf_rates = pl.scan_parquet(CP3_PATH)
print("Checkpoint 3 saved.")


# ==============================================================================
# ЭТАП 4: Финальная сборка, сплит и FM-векторы
# ==============================================================================
print("Stage 4: Final polish, split and FM vectors...")

HLEN_VOCAB = {"none": 0, "1": 1, "2-5": 2, "6-20": 3, "21-100": 4, "100+": 5}
ACT_VOCAB = {"unknown": 0, "--": 1, "-": 2, "=": 3, "+": 4, "++": 5}

lf_rates = lf_rates.with_columns(
    pl.col("hist_len").cast(pl.Float64).cut(breaks=[1.5, 5.5, 20.5, 100.5], labels=["1", "2-5", "6-20", "21-100", "100+"]).cast(pl.Utf8).fill_null("none").alias("hlen_bin"),
    pl.col("activity_log_ratio").cut(breaks=[-1.5, -0.5, 0.5, 1.5], labels=["--", "-", "=", "+", "++"]).cast(pl.Utf8).fill_null("unknown").alias("act_bin"),
)

train_rates = lf_rates.filter(pl.col("ts_week").dt.timestamp("ms") < T_split)
val_rates = lf_rates.filter(pl.col("ts_week").dt.timestamp("ms") >= T_split)

# Фильтрация по минимальному количеству
train_rates = train_rates.join(train_rates.group_by("user_id").agg(pl.len()).filter(pl.col("len") >= MIN_RATES_PER_USER), on="user_id", how="semi")
train_rates = train_rates.join(train_rates.group_by("anime_id").agg(pl.len()).filter(pl.col("len") >= MIN_RATES_PER_ANIME), on="anime_id", how="semi")
val_rates = val_rates.join(train_rates.select("user_id").unique(), on="user_id", how="semi")

def add_labels_and_weights(df):
    return df.with_columns(
        pl.when(pl.col("status") == "dropped").then(pl.lit(False))
          .when((pl.col("score") >= 1) & (pl.col("score") <= 5)).then(pl.lit(False))
          .otherwise(pl.lit(True)).alias("is_positive")
    ).with_columns(
        pl.when(pl.col("status") == "dropped").then(1.0)
        .when(pl.col("score").is_in([1, 2, 3, 4, 5])).then((6.0 - pl.col("score")) / 5.0 * 0.5)
        .when(pl.col("score").is_null() | (pl.col("score") == 0)).then(0.4)
        .when(pl.col("score") <= 7).then(0.6)
        .otherwise(1.0).cast(pl.Float32).alias("sample_weight")
    ).drop("status")

train_rates = add_labels_and_weights(train_rates)
val_rates = add_labels_and_weights(val_rates)

# FM Vectors
BLOCKS = [
    ("user", len(user_vocab)), ("anime", len(item_vocab)),
    ("genre", len(genre_vocab)), ("studio", len(studio_vocab)),
    ("kind", len(KIND_VOCAB)), ("rating", len(RATING_VOCAB)),
    ("season", len(SEASON_VOCAB)), ("ep", len(EP_VOCAB)), ("year", len(YEAR_VOCAB)),
    ("hlen", len(HLEN_VOCAB)), ("act", len(ACT_VOCAB)), ("dow", 7),
    ("fav_dow", 8), ("fav_rating", len(RATING_VOCAB)),
    ("slot_score", 1), ("slot_niche", 1), ("slot_niche_rec", 1),
    ("slot_enth", 1), ("slot_act", 1), ("slot_act_glob", 1),
    ("slot_msin", 1), ("slot_mcos", 1),
]
OFF, N_FEATURES = {}, 0
for name, size in BLOCKS:
    OFF[name] = N_FEATURES; N_FEATURES += size

def assemble_fm_vectors(df: pl.LazyFrame) -> pl.LazyFrame:
    return (
        df.with_columns(
            cat_idx("hlen_bin", HLEN_VOCAB).alias("hlen_bin_idx"),
            cat_idx("act_bin", ACT_VOCAB).alias("act_bin_idx"),
            pl.col("fav_dow").cast(pl.Int32).fill_null(7).alias("fav_dow_idx"),
            pl.col("fav_rating").cast(pl.Int32).fill_null(0).alias("fav_rating_idx"),
            (2 * math.pi * pl.col("month") / 12).sin().cast(pl.Float32).alias("month_sin"),
            (2 * math.pi * pl.col("month") / 12).cos().cast(pl.Float32).alias("month_cos"),
        )
        .with_columns(
            pl.col("genre_idx").fill_null(pl.lit([], dtype=pl.List(pl.Int32))),
            pl.col("studio_idx").fill_null(pl.lit([], dtype=pl.List(pl.Int32))),
            pl.col("ug_idx").fill_null(pl.lit([], dtype=pl.List(pl.Int32))),
            pl.col("ug_w").fill_null(pl.lit([], dtype=pl.List(pl.Float32))),
        )
        .with_columns(
            feat_idx=pl.concat_list([
                pl.col("user_idx") + OFF["user"], pl.col("anime_idx") + OFF["anime"],
                pl.col("kind_idx") + OFF["kind"], pl.col("rating_idx") + OFF["rating"],
                pl.col("season_idx") + OFF["season"], pl.col("ep_bin_idx") + OFF["ep"],
                pl.col("year_idx") + OFF["year"], pl.col("hlen_bin_idx") + OFF["hlen"],
                pl.col("act_bin_idx") + OFF["act"], pl.col("dow") + OFF["dow"],
                pl.col("fav_dow_idx") + OFF["fav_dow"], pl.col("fav_rating_idx") + OFF["fav_rating"],
                pl.lit(OFF["slot_score"], dtype=pl.Int32), pl.lit(OFF["slot_niche"], dtype=pl.Int32),
                pl.lit(OFF["slot_niche_rec"], dtype=pl.Int32), pl.lit(OFF["slot_enth"], dtype=pl.Int32),
                pl.lit(OFF["slot_act"], dtype=pl.Int32), pl.lit(OFF["slot_act_glob"], dtype=pl.Int32),
                pl.lit(OFF["slot_msin"], dtype=pl.Int32), pl.lit(OFF["slot_mcos"], dtype=pl.Int32),
                pl.col("studio_idx").list.eval(pl.element() + OFF["studio"]),
                pl.col("genre_idx").list.eval(pl.element() + OFF["genre"]),
                pl.col("ug_idx").list.eval(pl.element() + OFF["genre"]),
            ]),
            feat_w=pl.concat_list([
                pl.lit(1.0, dtype=pl.Float32), pl.lit(1.0, dtype=pl.Float32), pl.lit(1.0, dtype=pl.Float32), pl.lit(1.0, dtype=pl.Float32),
                pl.lit(1.0, dtype=pl.Float32), pl.lit(1.0, dtype=pl.Float32), pl.lit(1.0, dtype=pl.Float32), pl.lit(1.0, dtype=pl.Float32),
                pl.lit(1.0, dtype=pl.Float32), pl.lit(1.0, dtype=pl.Float32), pl.lit(1.0, dtype=pl.Float32), pl.lit(1.0, dtype=pl.Float32),
                (pl.col("community_score_t") / 10).fill_null(AVG_COMMUNITY_SCORE / 10),
                pl.col("niche_avg").fill_null(0.0), pl.col("niche_recent").fill_null(0.0),
                pl.col("genre_entropy").fill_null(0.0), pl.col("activity_log_ratio").fill_null(0.0),
                pl.col("activity_vs_global").fill_null(0.0), pl.col("month_sin"), pl.col("month_cos"),
                pl.col("studio_idx").list.eval(pl.element() * 0 + 1).cast(pl.List(pl.Float32)),
                pl.col("genre_idx").list.eval(pl.element() * 0 + 1).cast(pl.List(pl.Float32)),
                pl.col("ug_w"),
            ]),
        )
    )

def write_meta():
    ALPHA = 1.0
    pc = train_rates.filter(pl.col("is_positive")).group_by("anime_idx").agg(pl.len().alias("c")).collect()
    V, N = len(item_vocab), pc["c"].sum()
    logq = np.full(V, np.log(ALPHA / (N + ALPHA * V)), dtype=np.float32)
    logq[pc["anime_idx"].to_numpy()] = np.log((pc["c"].to_numpy() + ALPHA) / (N + ALPHA * V))
    np.save(f"../../data/processed old/{NOW}/item_logq.npy", logq)

    meta = {
        "n_features": N_FEATURES, "offsets": OFF, "blocks": dict(BLOCKS),
        "t_split": str(T_split), "cadence": FEATURE_UPDATE_CADENCE,
        "vocabs": {"user": user_vocab, "item": item_vocab, "genre": genre_vocab,
                   "studio": studio_vocab, "kind": KIND_VOCAB, "rating": RATING_VOCAB,
                   "season": SEASON_VOCAB, "ep": EP_VOCAB, "year": YEAR_VOCAB,
                   "hlen": HLEN_VOCAB, "act": ACT_VOCAB},
    }
    with open(f"../../data/processed old/{NOW}/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, default=str)

train_rates = assemble_fm_vectors(train_rates)
val_rates = assemble_fm_vectors(val_rates)
write_meta()

# Финальное сохранение
print("Saving final processed old files...")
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

print("Saved to data/processed old with a current timestamp")

# Очистка временных файлов (ОБНОВЛЕННЫЙ СПИСОК)
all_temp_files = [
    TEMPORARY_ANIME_PATH, TEMPORARY_USERS_PATH, TEMPORARY_RATES_PATH,
    TEMPORARY_TRAIN_PATH, TEMPORARY_VAL_PATH,
    CP1_PATH, CP2_PATH, CP3_PATH,
    cp1a_path, cp1b_path, cp1c_path, cp1d_path,
    f"../../data/tmp/{NOW}/rates_cp2a.parquet",
    f"../../data/tmp/{NOW}/rates_cp2b.parquet",
    f"../../data/tmp/{NOW}/rates_cp2c.parquet",
    f"../../data/tmp/{NOW}/rates_cp3a.parquet",
    f"../../data/tmp/{NOW}/rates_cp3b.parquet",
    f"../../data/tmp/{NOW}/rates_cp3c.parquet",
    f"../../data/tmp/{NOW}/rates_cp3d.parquet",
    f"../../data/tmp/{NOW}/rates_cp3e.parquet",
    f"../../data/tmp/{NOW}/rates_3f_1.parquet"  # <--- ДОБАВЛЕНО
]

for tmp_file in all_temp_files:
    if os.path.exists(tmp_file):
        os.remove(tmp_file)
print("Removed temp files. Done")

end_time = time.perf_counter()
print(f"Время выполнения: {(end_time - start_time):.2f} секунд")