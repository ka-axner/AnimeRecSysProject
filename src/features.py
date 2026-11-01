import polars as  pl


# - **User features:** История последних просмотров пользователя с затуханием, "Нишевость".
# - **Item features:** Тип анимации (фильм, сериал, т.д.), число эпизодов, год/сезон выпуска, рейтинг (возрастной), жанры, студии


def mark_natural_negatives(lf: pl.LazyFrame) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.when(
            (pl.col("status") == "dropped") | (pl.col("score") <= 4)
        ).then(False).otherwise(True).alias("is_positive")
    )
    print("Written dropped statuses as negatives")

    return lf

def encode_item_kind(lf: pl.LazyFrame, kind_map: dict) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.col("kind").replace_strict(kind_map, default=0).cast(pl.Int32)
    )

    return lf

def encode_item_episodes(lf: pl.LazyFrame, episodes_map: dict) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.col("episodes").cut(
            breaks=[1.5, 9.5, 15.5, 22.5, 29.5, 49.5],
            labels=["1", "2-9", "10-15", "16-22", "23-29", "30-50", "51+"]
        ).cast(pl.String)
    )
    lf = lf.with_columns(
        pl.col("episodes").replace_strict(episodes_map, default=0).cast(pl.String).cast(pl.Int32)
    )

    return lf

def encode_item_air_year_season(lf: pl.LazyFrame, year_map: dict, season_map: dict) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.col("day").dt.year().cut(
            breaks=[1990.5, 2000.5, 2005.5, 2010.5, 2015.5, 2020.5],
            labels=["1970-1990", "1991-2000", "2001-2005", "2006-2010", "2011-2015", "2015-2020", "2020+"]
        ).cast(pl.String).alias("air_year"),
        ((pl.col("day").dt.month() - 1) // 3).cast(pl.String).cast(pl.String).alias("air_season"),
    )
    lf = lf.with_columns(
        pl.col("air_year").replace_strict(year_map, default=0).cast(pl.String).cast(pl.Int32),
        pl.col("air_season").replace_strict(season_map, default=0).cast(pl.String).cast(pl.Int32),
    )

    return lf

def encode_item_rating(lf: pl.LazyFrame, rating_map: dict) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.col("rating").replace_strict(rating_map, default=0).cast(pl.Int32)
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

def encode_item_genres(lf: pl.LazyFrame, genre_map: dict, max_genres_per_anime) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.col("genres").str.split(", ").list.slice(0, max_genres_per_anime)
    )
    lf = lf.with_columns(
        pl.col("genres").list.eval(
            pl.element().replace_strict(genre_map, default=0).cast(pl.Int32)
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
        pl.col("studios").replace_strict(final_map, default=0).cast(pl.Int32)
    )


def map_users(lf_users: pl.LazyFrame) -> dict:
    users_map = {user: idx + 1 for idx, user in enumerate(lf_users.collect()["id"])}

    return users_map


def map_items(lf_anime: pl.LazyFrame) -> dict:
    items_map = {item: idx + 1 for idx, item in enumerate(lf_anime.collect()["id"])}

    return items_map


def encode_users(lf: pl.LazyFrame, users_map: dict) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.col("user_id").replace_strict(users_map, default=0).cast(pl.Int32)
    )
    return lf


def encode_items(lf: pl.LazyFrame, items_map: dict) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.col("anime_id").replace_strict(items_map, default=0).cast(pl.Int32)
    )

    return lf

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


# разбить на корзины по квантилям, замаппить
def add_user_niche_appeal(lf: pl.LazyFrame, train_lf: pl.LazyFrame, bin_num: int) -> pl.LazyFrame:
    # агрегаты и квантили — строго по train
    user_stats = (
        train_lf
        .join(count_anime_niche_value(train_lf), on="anime_id", how="left")
        .group_by("user_id")
        .agg(
            pl.mean("anime_niche_value").alias("user_avg_niche_value"),
            pl.std("anime_niche_value").alias("user_std_niche_value"),
        )
        .with_columns(
            # юзер с одной оценкой -> std = null; юзер без известных аниме -> всё null
            pl.col("user_avg_niche_value").fill_null(0.0),
            pl.col("user_std_niche_value").fill_null(0.0).fill_nan(0.0),
        )
        .with_columns(
            pl.col("user_avg_niche_value").qcut(bin_num, labels=[str(i) for i in range(bin_num)], allow_duplicates=True).cast(pl.String).cast(pl.Int32),
            pl.col("user_std_niche_value").qcut(bin_num, labels=[str(i) for i in range(bin_num)], allow_duplicates=True).cast(pl.String).cast(pl.Int32),
        )
    )

    return (
        lf
        .join(user_stats, on="user_id", how="left")
        .with_columns(
            # холодные юзеры, которых не было в train, -> отдельная корзина bin_num
            pl.col("user_avg_niche_value").fill_null(bin_num),
            pl.col("user_std_niche_value").fill_null(bin_num),
        )
    )

    return lf.join(user_niche_appeal, on="user_id", how="left")


# Берем топ N последних просмотров пользователя. Если они недавние -
def add_user_top_n_latest_rates(lf: pl.LazyFrame, n_latest) -> pl.LazyFrame:
    return lf
