### RAW -> PROCESSED
import polars as pl

TRAIN_SHARE = 0.9
MIN_RATES_PER_USER = 10
MIN_RATES_PER_ANIME = 100


RAW_ANIME_PATH = "../../data/raw/anime_2026-09-28.parquet"
RAW_USERS_PATH = "../../data/raw/users_2026-09-28.parquet"
RAW_RATES_PATH = "../../data/raw/users_rates_2026-09-28.parquet"

lf_anime = pl.scan_parquet(RAW_ANIME_PATH)
lf_users = pl.scan_parquet(RAW_USERS_PATH)
lf_rates = pl.scan_parquet(RAW_RATES_PATH)


# Удаление аномальных значений score
lf_anime = lf_anime.filter(
    pl.col("score") <= 10 && pl.col("score") >= 0
)


# Удаление дубликатов
lf_users.unique(subset=["id"])
lf_rates.unique(subset=["user_id", "anime_id"])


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
    lf_users.select("id"),
    left_on="id",
    right_on="anime_id",
    how="semi",
)


# Удаление тех, у которых status not in (completed, watching...)
lf_rates = lf_rates.filter(
    pl.col("status").is_in(("completed", "watching")),
)


# Temporal split
lf_rates = lf_rates.with_columns(pl.col("created_at").str.to_datetime(time_zone="Europe/Moscow"))
lf_rates.sort("user_id", "created_at").with_columns(
          idx=pl.int_range(pl.len()).over("user_id"),   # номер строки в истории пользователя: 0, 1, 2...
          n_user=pl.len().over("user_id"),              # всего взаимодействий у пользователя
      )
cut = (pl.col("n_user") * TRAIN_SHARE).floor()
train_rates = lf_rates.filter(pl.col("idx") <  cut).drop("idx", "n_user")
val_rates   = lf_rates.filter(pl.col("idx") >= cut).drop("idx", "n_user")


# Удаление пользователей с rates < N в train
train_rates = train_rates.join(
    train_rates.group_by("user_id").agg(pl.count()).filter(pl.col("cnt") >= 10),
    left_on="user_id",
    right_on="user_id",
)
# Удаление anime с rates < M в train