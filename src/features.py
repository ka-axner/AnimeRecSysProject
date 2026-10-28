import polars as  pl


# - **User features:** История последних просмотров пользователя с затуханием, "Нишевость".
# - **Item features:** Тип анимации (фильм, сериал, т.д.), число эпизодов, год/сезон выпуска, рейтинг (возрастной), жанры, студии


def mark_natural_negatives(lf: pl.LazyFrame) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.when(
            (pl.col("status") == "dropped") | (pl.col("score") <= 4)
        ).then(False).otherwise(True).alias("is_positive")
    ).drop("status")
    print("Written dropped statuses as negatives")

    return lf


def user_score_to_weight(lf: pl.LazyFrame, avg_score: float) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.when(
            (pl.col("score") == 0) | (pl.col("score").is_null())
        ).then(5 * (avg_score - 6)).
        when(
            pl.col("score") == 5
        ).then(1)
        .when(
            pl.col("score") == 6
        ).then(3)
        .when(
            pl.col("score") >= 7
        ).then(5 * (pl.col("score") - 6)).otherwise(0).alias("score_weight"),
    ).drop("score")

    return lf


def encode_item_kind(lf: pl.LazyFrame, kind_map: dict) -> pl.LazyFrame:
    map_kind = {"UNK": 0, "tv_special": 1, "movie": 2, "special": 3, "tv": 4, "ona": 5, "ova": 6}
    lf = lf.with_columns(
        pl.col("kind").replace(kind_map, default=0).cast(pl.Int8)
    )

    return lf

def encode_item_episodes(lf: pl.LazyFrame) -> pl.LazyFrame:
    episodes_map = {"UNK": 0, "1": 1, "2-9": 2, "10-15": 3, "16-22": 4, "23-29": 5, "30-50": 6, "51+": 7}
    lf = lf.with_columns(
        pl.col("episodes").cut(
            breaks=[1.5, 9.5, 15.5, 22.5, 29.5, 49.5],
            labels=["1", "2-9", "10-15", "16-22", "23-29", "30-50", "51+"]
        )
    )
    lf = lf.with_columns(
        pl.col("episodes").replace(episodes_map, default=0).cast(pl.Int8)
    )

    return lf

def encode_item_air_year_season(lf: pl.LazyFrame) -> pl.LazyFrame:
    year_map = {"UNK": 0, "1970-1990": 1, "1991-2000": 2, "2001-2005": 3, "2006-2010": 4, "2011-2015": 5, "2015-2020": 6, "2020+": 7}
    season_map = {"UNK": 0,"winter": 1, "spring": 2, "summer": 3, "fall": 4}
    lf = lf.with_columns(
        pl.col("day").cut(
            breaks=[1990.5, 2000.5, 2005.5, 2010.5, 2015.5, 2020.5],
            labels=["1970-1990", "1991-2000", "2001-2005", "2006-2010", "2011-2015", "2015-2020", "2020+"]
        ).alias("air_year"),
        ((pl.col("day").str.to_datetime().dt.month() - 1) // 3).alias("air_season"),
    ).drop("day")
    lf = lf.with_columns(
        pl.col("air_year").replace(year_map, default=0).cast(pl.Int8),
        pl.col("air_season").replace(season_map, default=0).cast(pl.Int8),
    )

    return lf

def encode_item_rating(lf: pl.LazyFrame) -> pl.LazyFrame:
    rating_map = {"<UNK>": 0, "pg": 1, "r": 2, "pg_13": 3, "g": 4, "r_plus": 5}
    lf = lf.with_columns(
        pl.col("rating").replace(rating_map, default=0).cast(pl.Int8)
    )

    return lf


def map_genres(lf: pl.LazyFrame) -> dict:
    lf = lf.with_columns(
        pl.col("genres").str.split(", ")
    )
    unique_genres = lf.explode("genres", empty_as_null=True).select(
        pl.col("genres").unique()
    ).collect()["genres"].to_list()
    genres_map = {genre: idx + 1 for idx, genre in enumerate(unique_genres)}

    return genres_map

def encode_item_genres(lf: pl.LazyFramem, genre_map: dict, max_genres_per_anime) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.col("genres").str.split(", ")[:max_genres_per_anime]
    )
    lf = lf.with_columns(
        pl.col("genres").list.eval(
            pl.element().replace(genre_map, default=0).cast(pl.Int8)
        )
    )

    return lf

def map_studios(lf: pl.LazyFrame) -> dict:
    lf = lf.with_columns(
        pl.col("studios").str.split(", ")
    )
    unique_studios = lf.explode("studios", empty_as_null=True).select(
        pl.col("studios").unique()
    ).collect()["studios"].to_list()
    # UNK - 0, OTHER - 1
    studios_map = {studio: idx + 2 for idx, studio in enumerate(unique_studios)}

    return studios_map


def encode_item_studios(lf: pl.LazyFrame, studios_map: dict, min_anime_per_studio: int) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.col("studios").str.split(", ").list.get(0)
    )

    rare_studios = (
        lf.group_by("studios")
        .agg(pl.len().alias("count"))
        .filter((pl.col("count") < min_anime_per_studio) & pl.col("studios").is_not_null())
        .collect()["studios"]
        .to_list()
    )

    rare_map = {studio: 1 for studio in rare_studios}
    final_map = {**studios_map, **rare_map}

    return lf.with_columns(
        pl.col("studios").replace(final_map, default=0).cast(pl.Int8)
    )


def count_anime_niche_value(lf: pl.LazyFrame) -> pl.LazyFrame:
    anime_popularity = (
        lf.group_by("anime_id")
        .agg(pl.len().alias("anime_popularity"))
    )
    total_users = 1_723_439
    anime_niche_value = (
        anime_popularity.with_columns(
            ((total_users / pl.col("anime_popularity")).log() + 1).alias("anime_niche_value")
        )
    ).drop("anime_popularity")
    return anime_niche_value


def add_user_niche_appeal(lf: pl.LazyFrame) -> pl.LazyFrame:
    lf = lf.join(
        other=count_anime_niche_value(lf),
        on="anime_id",
        how="left",
    ).groupby("user_id").agg(
        (pl.sum("anime_niche_value") / pl.len()).alias("user_avg_niche_value")
    )
    return lf


# Берем топ N последних просмотров пользователя. Если они недавние -
def add_user_top_n_latest_rates(lf: pl.LazyFrame, n_latest) -> pl.LazyFrame:
    return
