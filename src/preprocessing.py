from datetime import datetime
import polars as pl


def convert_created_at_to_week_timestamp(lf: pl.LazyFrame) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.col("created_at").str.to_datetime(time_zone="utc").dt.replace_time_zone("Europe/Moscow", non_existent="null", ambiguous="latest")
    ).drop_nulls().with_columns(
        pl.col("created_at").dt.truncate("1w").alias("week")
    ).drop("created_at")

    return lf


def convert_aired_on_to_day_timestamp(lf: pl.LazyFrame) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.col("aired_on").str.to_datetime(time_zone="utc").dt.replace_time_zone("Europe/Moscow", non_existent="null", ambiguous="latest")
    ).drop_nulls().with_columns(
        pl.col("aired_on").dt.truncate("1d").alias("day")
    ).drop("aired_on")

    return lf


def extract_last_week_number(lf: pl.LazyFrame) -> datetime:
    last_week = (
    lf.select(pl.col("week").max())
    .collect(engine="streaming")
    .item()
    )

    return last_week


def filter_anomalous_scores(lf: pl.LazyFrame) -> pl.LazyFrame:
    lf = lf.filter(pl.col("score").is_null() | ((pl.col("score") >= 0) & (pl.col("score") <= 10)))
    # По идее тут еще надо привести средние значения в lf_anime в порядок, но у нас слишком мало аномальных скоров
    print("Anomalous scores deleted\n")

    return lf


def filter_unallowed_statuses(lf: pl.LazyFrame, allowed_statuses: list[str]) -> pl.LazyFrame:
    lf = lf.filter(pl.col("status").is_in(allowed_statuses))
    print("Ensured allowed statuses\n")

    return lf


def filter_garbage_kinds(lf: pl.LazyFrame, garbabge_kinds: list[str]) -> pl.LazyFrame:
    lf = lf.filter(pl.col("kind").is_in(garbabge_kinds).fill_null(False).not_())
    print("Filtered garbage content")

    return lf


def ensure_no_duplicates(lf: pl.LazyFrame, subset) -> pl.LazyFrame:
    # Удаление дубликатов
    lf = lf.unique(subset=subset, keep="any")
    print("Duplicates deleted")

    return lf


def ensure_links_inegrity(lf_anime: pl.LazyFrame, lf_rates: pl.LazyFrame) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    lf_rates = lf_rates.join(lf_anime.select("id"), left_on="anime_id", right_on="id", how="semi")
    lf_anime = lf_anime.join(lf_rates.select("anime_id"), left_on="id", right_on="anime_id", how="semi")
    print("Incorrect links deleted\n")

    return lf_anime, lf_rates


def filter_minimum_thresholds(lf: pl.LazyFrame, column: str, minimal_threshold) -> pl.LazyFrame:
    count_col = pl.len().over(column)
    condition = (count_col >= minimal_threshold)

    lf = lf.filter(condition)
    return lf


# Отличие в том, что мы хотим, чтобы пропуски франшиз не записывались как одна франшиза
def filter_minimum_thresholds_franchises(lf: pl.LazyFrame, column: str, minimal_threshold) -> pl.LazyFrame:
    count_col = pl.len().over(column)
    condition = (
            (count_col >= minimal_threshold) |
            pl.col(column).is_null()
    )
    lf = lf.filter(condition)
    return lf

def global_time_split(lf: pl.LazyFrame, last_week: datetime, val_limits: dict) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    lf = lf.with_columns(
        weeks_ago=(
                (pl.lit(last_week) - pl.col("week")).dt.total_days() // 7
        ).cast(pl.Int32)
    )
    train_lf = lf.filter(
        (pl.col("weeks_ago") >= val_limits["start"] + 1)
    )
    val_lf = lf.filter(
        (pl.col("weeks_ago") <= val_limits["start"]) & (pl.col("weeks_ago") >= val_limits["end"])
    )
    print("Time split done")

    return train_lf, val_lf