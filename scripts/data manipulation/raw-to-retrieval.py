import json
from datetime import datetime
import os
import time
import polars as pl
from src.utils import to_npy
from src import preprocessing
from src.features import mark_natural_negatives, add_user_niche_appeal, encode_item_kind, \
    encode_item_episodes, encode_item_air_year_season, encode_item_rating, map_genres, map_studios, encode_item_genres, \
    encode_item_studios, map_users, map_items, encode_users, encode_items
from src.preprocessing import ensure_links_inegrity
from src.utils import git_hash

# Увеличиваем лимит кэша Polars до 80 ГБ на всякий
os.environ["POLARS_OOC_DISK_BUDGET_MB"] = "80_000"
start_time = time.perf_counter()

MIN_RATES_PER_USER = 5
MIN_FRANCHISES_PER_USER = 5
MIN_RATES_PER_ANIME = 40
MAX_GENRES_PER_ANIME = 8
MIN_ANIME_PER_STUDIO = 1
USER_NICHE_BIN_NUM = 32
ALLOWED_STATUSES = ["completed", "watching", "rewatching"]
GARBAGE_KINDS = ["pv", "cm"]
AVG_SCORE = 7.663
VAL_LIMITS = {"start": 11, "end": 4}   # 8 недель в val

NOW = str(datetime.now().date()) + "_" + str(datetime.now().hour)

os.makedirs(os.path.dirname(f"../../data/processed for retrieval/{NOW}/"), exist_ok=True)

RAW_ANIME_PATH = "../../data/raw/anime_2026-10-28.parquet"
RAW_USERS_PATH = "../../data/raw/users_2026-10-28.parquet"
RAW_RATES_PATH = "../../data/raw/users_rates_2026-10-28.parquet"

OUTPUT_TRAIN_PATH = f"../../data/processed for retrieval/{NOW}/train.parquet"
OUTPUT_VAL_PATH = f"../../data/processed for retrieval/{NOW}/val.parquet"
OUTPUT_SUMMARY_PATH = f"../../data/processed for retrieval/{NOW}/"

# MAPS ------------------------------------------------------------------------------------------
KINDS_MAP = {"UNK": 0, "tv_special": 1, "movie": 2, "special": 3, "tv": 4, "ona": 5, "ova": 6}
EPISODES_MAP = {"UNK": 0, "1": 1, "2-9": 2, "10-15": 3, "16-22": 4, "23-29": 5, "30-50": 6, "51+": 7}
YEARS_MAP = {"UNK": 0, "1970-1990": 1, "1991-2000": 2, "2001-2005": 3, "2006-2010": 4, "2011-2015": 5, "2015-2020": 6,
            "2020+": 7}
SEASONS_MAP = {"UNK": 0, "0": 1, "1": 2, "2": 3, "3": 4}
RATINGS_MAP = {"<UNK>": 0, "pg": 1, "r": 2, "pg_13": 3, "g": 4, "r_plus": 5}
#------------------------------------------------------------------------------------------------
def process_dataset():
    lf_anime = pl.scan_parquet(RAW_ANIME_PATH)
    lf_users = pl.scan_parquet(RAW_USERS_PATH)
    lf_rates = pl.scan_parquet(RAW_RATES_PATH)

    lf_anime = lf_anime.drop("name")

    # created_at string -> week datetime
    lf_rates = preprocessing.convert_created_at_to_week_timestamp(lf_rates)
    last_week = preprocessing.extract_last_week_number(lf_rates)

    # FOR DEBUG PURPOSES AND FOR THE SAKE OF MY PC SURVIVAL, LET'S LIMIT DATASET VOLUME
    lf_rates = lf_rates.filter(pl.col("week").dt.year() >= last_week.year - 3)

    # aired_at string -> day datetime
    lf_anime = preprocessing.convert_aired_on_to_day_timestamp(lf_anime)

    # Удаление аномальных значений score
    lf_anime = preprocessing.filter_anomalous_scores(lf_anime)
    lf_rates = preprocessing.filter_anomalous_scores(lf_rates)

    # Удаление тех оценок, у которых status not in (completed, watching...)
    lf_rates = preprocessing.filter_unallowed_statuses(lf_rates, ALLOWED_STATUSES)

    # Удаление лишних типов контента (kind)
    lf_anime = preprocessing.filter_garbage_kinds(lf_anime, GARBAGE_KINDS)

    # Удаление дубликатов
    lf_users = preprocessing.ensure_no_duplicates(lf_users, ["id"])
    lf_anime = preprocessing.ensure_no_duplicates(lf_anime, ["id"])
    lf_rates = preprocessing.ensure_no_duplicates(lf_rates, ["user_id", "anime_id"])

    # Определим негативы
    lf_rates = mark_natural_negatives(lf_rates)

    # Making sure that all anime are in rates, and all rates items are in anime
    lf_anime, lf_rates = ensure_links_inegrity(lf_anime, lf_rates)

    # Making a correct time split
    train_lf, val_lf = preprocessing.global_time_split(lf_rates, last_week, VAL_LIMITS)

    # Joining metadata tables
    train_lf = train_lf.join(
        other=lf_anime,
        left_on="anime_id",
        right_on="id",
        how="left",
    )
    val_lf = val_lf.join(
        other=lf_anime,
        left_on="anime_id",
        right_on="id",
        how="left",
    )

    # Miminal thresholds filtering
    train_lf = preprocessing.filter_minimum_thresholds(train_lf, "user_id", MIN_RATES_PER_USER)
    train_lf = preprocessing.filter_minimum_thresholds_franchises(train_lf, "franchise", MIN_FRANCHISES_PER_USER)
    train_lf = preprocessing.filter_minimum_thresholds(train_lf, "anime_id", MIN_RATES_PER_ANIME)
    train_lf = train_lf.drop("franchise")

    # Ensuring no things get to val that dont exist in train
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

    # Adding train features
    train_lf = add_user_niche_appeal(train_lf, train_lf, USER_NICHE_BIN_NUM)
    val_lf = add_user_niche_appeal(val_lf, train_lf, USER_NICHE_BIN_NUM)

    # Encoding existing features
    GENRES_MAP = map_genres(lf_anime)
    STUDIOS_MAP = map_studios(lf_anime)
    USERS_MAP = map_users(lf_users)
    ITEMS_MAP = map_items(lf_anime)

    train_lf = encode_users(train_lf, USERS_MAP)
    train_lf = encode_items(train_lf, ITEMS_MAP)
    train_lf = encode_item_kind(train_lf, KINDS_MAP)
    train_lf = encode_item_episodes(train_lf, EPISODES_MAP)
    train_lf = encode_item_air_year_season(train_lf, YEARS_MAP, SEASONS_MAP)
    train_lf = encode_item_rating(train_lf, RATINGS_MAP)
    train_lf = encode_item_genres(train_lf, GENRES_MAP, MAX_GENRES_PER_ANIME)
    train_lf = encode_item_studios(train_lf, STUDIOS_MAP, MIN_ANIME_PER_STUDIO)

    val_lf = encode_users(val_lf, USERS_MAP)
    val_lf = encode_items(val_lf, ITEMS_MAP)
    val_lf = encode_item_kind(val_lf, KINDS_MAP)
    val_lf = encode_item_episodes(val_lf, EPISODES_MAP)
    val_lf = encode_item_air_year_season(val_lf, YEARS_MAP, SEASONS_MAP)
    val_lf = encode_item_rating(val_lf, RATINGS_MAP)
    val_lf = encode_item_genres(val_lf, GENRES_MAP, MAX_GENRES_PER_ANIME)
    val_lf = encode_item_studios(val_lf, STUDIOS_MAP, MIN_ANIME_PER_STUDIO)

    # Final cleaning
    train_lf = train_lf.drop("status")
    val_lf = val_lf.drop("status")
    train_lf = train_lf.with_columns(pl.col("score_right").alias("avg_anime_score"))
    val_lf = val_lf.with_columns(pl.col("score_right").alias("avg_anime_score"))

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
        "max_genres_per_anime": MAX_GENRES_PER_ANIME,
        "max_studios_per_anime": MIN_ANIME_PER_STUDIO,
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
    mappings = {
        "items_map": ITEMS_MAP,
        "kinds_map": KINDS_MAP,
        "episodes_map": EPISODES_MAP,
        "years_map": YEARS_MAP,
        "seasons_map": SEASONS_MAP,
        "ratings_map": RATINGS_MAP,
        "genres_map": GENRES_MAP,
        "studios_map": STUDIOS_MAP,
        "users_map": USERS_MAP,
        "user_niche_bin_num": USER_NICHE_BIN_NUM,
    }
    with open(OUTPUT_SUMMARY_PATH + "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    with open(OUTPUT_SUMMARY_PATH + "mapping.json", "w", encoding="utf-8") as f:
        json.dump(mappings, f, ensure_ascii=False, indent=2, default=str)

    end_time = time.perf_counter()
    print(f"Done. Script execution time: {end_time - start_time}")

if __name__ == "__main__":
    process_dataset()