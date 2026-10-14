import pickle
from pathlib import Path

import pandas as pd
from implicit.als import AlternatingLeastSquares
from tqdm import tqdm
from scipy.sparse import csr_matrix
import numpy as np

# BASELINE POPULARITY
class BaselinePopularityModel:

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


class ALS:
    def __init__(self):
        self.model = AlternatingLeastSquares(
            factors=64,
            regularization=0.05,
            alpha=40,
            iterations=5,
            num_threads=4,
            calculate_training_loss=True,
        )
        self.u_map = None
        self.i_map = None
        self.user_item_matrix = None


    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        train["u"], u_vocab = pd.factorize(train["user_id"])
        train["i"], i_vocab = pd.factorize(train["anime_id"])
        self.u_map = pd.Series(np.arange(len(u_vocab)), index=u_vocab)
        self.i_map = pd.Series(np.arange(len(i_vocab)), index=i_vocab)

        val["u"] = val["user_id"].map(self.u_map)
        val["i"] = val["anime_id"].map(self.i_map)

        matrix = csr_matrix((np.ones(len(train), np.float32), (train["u"], train["i"])),
                        shape=(len(u_vocab), len(i_vocab)))
        self.user_item_matrix = matrix

        self.model.fit(matrix)


    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "als.npz"))
        with open(path / "metadata.pkl", "wb") as f:
            pickle.dump({"u_map": self.u_map, "i_map": self.i_map}, f)


    def load(self, path):
        path = Path(path)
        self.model = AlternatingLeastSquares().load(path / "als.npz")
        with open(path / "metadata.pkl", "rb") as f:
            metadata = pickle.load(f)
            self.u_map = metadata["u_map"]
            self.i_map = metadata["i_map"]


    def predict(self, id: int, k: int) -> list[int]:
        if id not in self.u_map:
            print("user_id not found")
            return [0]*k
        user_id = self.u_map[id]
        ids, scores = self.model.recommend(user_id, self.user_item_matrix, N=k)
        return [self.i_map[i] for i in ids]  # внутренние индексы -> anime_id


    def predict_batch(self, rates_df: pd.DataFrame, k: int) -> list[list]:
        predictions = []
        for user in tqdm(rates_df["user_id"], total=len(rates_df)):
            ids, scores = self.predict(user, k)
            predictions.append(ids)
        return predictions
