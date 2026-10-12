import pandas as pd
from tqdm import tqdm


# BASELINE POPULARITY
class BaselinePopularityModel():

    def __init__(self, rates_df: pd.DataFrame, anime_df: pd.DataFrame):
        self.rates_df = rates_df
        self.anime_df = anime_df
        # Популярность считается один раз при создании модели
        self.popular_ids = (
            rates_df.groupby("anime_id")["score"]
            .count()
            .sort_values(ascending=False)
            .index.tolist()
        )

    def predict_batch(self, rates_df: pd.DataFrame, k: int) -> list[list]:
        predictions = []
        prev_user = None
        watched: set = set()

        # Sampling to reduce evaluation time
        rates_df = rates_df.sample(n=200_000, random_state=111)

        for uid, anime_id in tqdm(
            zip(rates_df["user_id"], rates_df["anime_id"]),
            total=len(rates_df),
            desc="Predicting",
        ):
            if uid != prev_user:  # новый пользователь — сбрасываем историю
                watched = set()
                prev_user = uid

            recs = [aid for aid in self.popular_ids if aid not in watched][:k]
            predictions.append(recs)

            watched.add(anime_id)  # текущий просмотр — история для следующих строк

        return predictions
