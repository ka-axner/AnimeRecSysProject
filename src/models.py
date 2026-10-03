# top-K = {10, 20, 100}
import pandas as pd
import datetime


# BASELINE POPULARITY
class BaselinePopularityModel():
    def __init__(self, rates_df: pd.DataFrame, anime_df: pd.DataFrame):
        self.rates_df = rates_df.sort_values(by=["created at"], ascending=True)
        self.anime_df = anime_df.sort_values(by=["anime rates count"], ascending=False)
        return


    def form_history(self, user_id: int, timestamp: datetime.datetime) -> pd.DataFrame:
        history = self.rates_df[self.rates_df["user_id"] == user_id]
        exclude_rates = {h[h["created_at"] >= timestamp] for h in self.rates_df}
        history = history[~history["anime_id"].isin(exclude_rates)]
        return history



    def predict(self, user_id, timestamp, k):
        # Найти историю
        hist = self.form_history(user_id, timestamp)
        # Взять top (100 + len(hist)) популярных тайтлов
        top_k = 100 + len(hist) # Чтобы точно взять минимум 100
        top_titles = self.anime_df.head(top_k)
        # Исключить историю
        exclude_ids = {h["anime id"] for h in hist}
        top_titles = top_titles[~top_titles["id"].isin(exclude_ids)]
        return top_titles.head(k)
