import os
import pickle
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import pandas as pd
import torch
from implicit.als import AlternatingLeastSquares
from implicit.cpu.als import calculate_loss
from tqdm import tqdm
from scipy.sparse import csr_matrix
import numpy as np

import torch.nn as nn
import torch.nn.functional as F
# BASELINE POPULARITY
class BaselinePopularityModel:
    def __init__(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        self.train_df = train_df
        self.val_df = val_df
        # Популярность считается один раз при создании модели
        self.popular_ids = (
            train_df.groupby("anime_id")
            .size()
            .sort_values(ascending=False)
            .index.tolist()
        )


    def predict_batch(self, val_df: pd.DataFrame, k: int) -> list[list]:
        predictions = []
        prev_user = None
        watched: set = set()


        for uid, anime_id in tqdm(
            zip(val_df["user_id"], val_df["anime_id"]),
            total=len(val_df),
            desc="Predicting",
        ):
            if uid != prev_user:  # новый пользователь — сбрасываем историю
                watched = set()
                prev_user = uid

            recs = [aid for aid in self.popular_ids if aid not in watched][:k]
            predictions.append(recs)

            watched.add(anime_id)  # текущий просмотр — история для следующих строк

        return predictions


# ALS model
class ALS:
    def __init__(self, factors, regularization, alpha):
        self.regularization = regularization
        self.alpha = alpha
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            alpha=alpha,
            iterations=20,
            num_threads=3,
            calculate_training_loss=True,
        )
        self.u_map = None
        self.i_map = None
        self.u_vocab = None
        self.i_vocab = None
        self.user_item_matrix = None
        self.user_item_matrix_val = None

    def _to_matrix(self, df: pd.DataFrame) -> csr_matrix:
        m = csr_matrix(
            (np.ones(len(df), np.float32),
             (df["u"].astype(np.int32), df["i"].astype(np.int32))),
            shape=(len(self.u_vocab), len(self.i_vocab)),
        )
        m.indices = m.indices.astype(np.int32)
        m.indptr = m.indptr.astype(np.int32)
        return m


    def compute_loss(self, matrix: csr_matrix) -> float:
        Cui = matrix.tocsr().astype(np.float32)
        Cui.indices = Cui.indices.astype(np.int32)
        Cui.indptr = Cui.indptr.astype(np.int32)
        if self.alpha != 1.0:
            Cui = self.alpha * Cui  # ровно как в fit()
        return float(calculate_loss(
            Cui,
            self.model.user_factors,
            self.model.item_factors,
            self.regularization,
            num_threads=self.model.num_threads,
        ))


    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        train["u"], u_vocab = pd.factorize(train["user_id"])
        train["i"], i_vocab = pd.factorize(train["anime_id"])

        self.u_vocab = np.asarray(u_vocab)  # внутренний -> исходный
        self.i_vocab = np.asarray(i_vocab)  # внутренний -> anime_id
        self.u_map = pd.Series(np.arange(len(u_vocab)), index=u_vocab)  # исходный -> внутренний
        self.i_map = pd.Series(np.arange(len(i_vocab)), index=i_vocab)

        val["u"] = val["user_id"].map(self.u_map)
        val["i"] = val["anime_id"].map(self.i_map)

        train_matrix = self._to_matrix(train.assign(u=train["u"], i=train["i"]))
        self.user_item_matrix = train_matrix

        val = val.dropna(subset=["u", "i"])
        val_matrix = self._to_matrix(val)
        self.user_item_matrix_val = val_matrix

        self.model.fit(train_matrix)
        return train_matrix, val_matrix


    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "als.npz"))
        with open(path / "metadata.pkl", "wb") as f:
            pickle.dump({"u_map": self.u_map, "i_map": self.i_map, "u_vocab": self.u_vocab, "i_vocab": self.i_vocab,
                         "user_item_matrix": self.user_item_matrix, "user_item_matrix_val": self.user_item_matrix_val}, f)


    def load(self, path):
        path = Path(path)
        self.model = AlternatingLeastSquares().load(path / "als.npz")
        with open(path / "metadata.pkl", "rb") as f:
            metadata = pickle.load(f)
            self.u_map = metadata["u_map"]
            self.i_map = metadata["i_map"]
            self.u_vocab = metadata["u_vocab"]
            self.i_vocab = metadata["i_vocab"]
            self.user_item_matrix = metadata["user_item_matrix"]


    def predict(self, id: int, k: int) -> list[int]:
        if id not in self.u_map:
            print("user_id not found")
            return [0]*k
        user_id = self.u_map[id]
        ids, scores = self.model.recommend(user_id, self.user_item_matrix[user_id], N=k)
        return [self.i_vocab[i] for i in ids]  # внутренние индексы -> anime_id

    def predict_batch(self, rates_df: pd.DataFrame, k: int) -> list[list]:
        rows = {}
        predictions = []

        for uid, anime_id in tqdm(
                zip(rates_df["user_id"], rates_df["anime_id"]),
                total=len(rates_df), desc="Predicting",
        ):
            if uid not in self.u_map.index:
                predictions.append([0] * k)
                continue

            u = int(self.u_map.at[uid])

            if u not in rows:
                rows[u] = self.user_item_matrix[u].copy()

            ids, _ = self.model.recommend(u, rows[u], N=k,
                                          filter_already_liked_items=True)
            predictions.append([self.i_vocab[i] for i in ids])

            # Adding val history
            if anime_id in self.i_map.index:
                i = int(self.i_map.at[anime_id])
                rows[u][0, i] = 1.0

        return predictions


# FM with features model
class FM(nn.Module):
    def __init__(self, n_features: int, embedding_dim: int):
        super().__init__()
        self.w0 = nn.Parameter(torch.zeros(1))
        self.linear = nn.Embedding(n_features, 1)
        self.emb = nn.Embedding(n_features, embedding_dim)

        # Weight initializing
        nn.init.normal_(self.linear.weight, std=0.01)
        nn.init.normal_(self.emb.weight, std=0.01)


    def forward(self, x):
        v = self.emb(x)
        w = self.linear(x).squeeze(-1)

        square_of_sum = v.sum(dim=1).pow(2)
        sum_of_square = v.pow(2).sum(dim=1)
        second_order  = 0.5 * (square_of_sum - sum_of_square).sum(dim=1)

        return self.w0 + w.sum(dim=1) + second_order
