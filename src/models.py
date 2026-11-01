import pickle
from pathlib import Path
#os.environ["OPENBLAS_NUM_THREADS"] = "1"

import pandas as pd
import torch
from implicit.als import AlternatingLeastSquares
from implicit.bpr import BayesianPersonalizedRanking
from implicit.nearest_neighbours import BM25Recommender
from implicit.cpu.als import calculate_loss
from tqdm import tqdm
from scipy.sparse import csr_matrix
import numpy as np

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

# BASELINE POPULARITY
class BaselinePopularityModel:
    def __init__(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        self.params = {}
        self.train_df = train_df
        self.val_df = val_df
        # Популярность считается один раз при создании модели
        self.popular_ids = (
            train_df.groupby("anime_id")
            .size()
            .sort_values(ascending=False)
            .index.tolist()
        )
        self.known_user_ids = pd.Index(train_df["user_id"].unique())
        self.known_item_ids = pd.Index(self.popular_ids)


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
    def __init__(self, factors, regularization, alpha, iterations):
        self.factors = factors
        self.regularization = regularization
        self.alpha = alpha
        self.iterations = iterations
        self.params = {"factors": self.factors, "regularization": self.regularization, "alpha": self.alpha, "iterations": self.iterations}
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            alpha=alpha,
            iterations=iterations,
            num_threads=4,
            calculate_training_loss=True,
        )
        self.u_map = None
        self.i_map = None
        self.u_vocab = None
        self.i_vocab = None
        self.known_user_ids = None
        self.known_item_ids = None
        self.user_item_matrix = None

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

        if self.known_user_ids is None:
            self.known_user_ids = self.u_vocab
        if self.known_item_ids is None:
            self.known_item_ids = self.i_vocab

        train_matrix = self._to_matrix(train.assign(u=train["u"], i=train["i"]))
        self.user_item_matrix = train_matrix

        self.model.fit(train_matrix)


    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "als.npz"))
        with open(path / "metadata.pkl", "wb") as f:
            pickle.dump({"u_map": self.u_map, "i_map": self.i_map, "u_vocab": self.u_vocab, "i_vocab": self.i_vocab,
                         "user_item_matrix": self.user_item_matrix, "known users": self.known_user_ids, "known items": self.known_item_ids}, f)
        with open(path / "params.pkl", "wb") as f:
            pickle.dump({"factors": self.factors, "regularization": self.regularization, "alpha": self.alpha, "iterations": self.iterations}, f)


    def load(self, path):
        path = Path(path)
        self.model = AlternatingLeastSquares().load(path / "als.npz")
        with open(path / "params.pkl", "rb") as f:
            params = pickle.load(f)
            self.factors = params["factors"]
            self.regularization = params["regularization"]
            self.alpha = params["alpha"]
            self.iterations = params["iterations"]
            self.params = params
        with open(path / "metadata.pkl", "rb") as f:
            metadata = pickle.load(f)
            self.u_map = metadata["u_map"]
            self.i_map = metadata["i_map"]
            self.u_vocab = metadata["u_vocab"]
            self.i_vocab = metadata["i_vocab"]
            self.user_item_matrix = metadata["user_item_matrix"]
            self.known_user_ids = metadata["known users"]
            self.known_item_ids = metadata["known items"]

        return params

    def predict(self, id: int, k: int) -> list[int]:
        if id not in self.u_map:
            print("user_id not found")
            return [-1]*k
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


# BM25Recommender
class BM25:
    def __init__(self, K1, B):
        self.K1 = K1
        self.B = B
        self.params = {"K1": self.K1, "B": self.B}
        self.model = BM25Recommender(K1=K1, B=B)
        self.u_map = self.i_map = self.u_vocab = self.i_vocab = None
        self.user_item_matrix = None
        self.known_user_ids = None
        self.known_item_ids = None

    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        # Vocab строим ТОЛЬКО по train
        train["u"], u_vocab = pd.factorize(train["user_id"])
        train["i"], i_vocab = pd.factorize(train["anime_id"])
        self.u_vocab = np.asarray(u_vocab)
        self.i_vocab = np.asarray(i_vocab)
        self.u_map = pd.Series(np.arange(len(u_vocab)), index=u_vocab)
        self.i_map = pd.Series(np.arange(len(i_vocab)), index=i_vocab)
        self.known_user_ids = self.u_map.index
        self.known_item_ids = self.i_vocab

        # val мапим в пространство train (ровно как в ALS.fit)
        val["u"] = val["user_id"].map(self.u_map)
        val["i"] = val["anime_id"].map(self.i_map)
        val = val.dropna(subset=["u", "i"])  # cold-юзеры/айтемы не влезают в матрицу

        m = csr_matrix(
            (np.ones(len(train), np.float32),
             (train["u"].astype(np.int32), train["i"].astype(np.int32))),
            shape=(len(self.u_vocab), len(self.i_vocab)),
        )
        self.user_item_matrix = m

        self.model.fit(m)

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

            # Adding val history — ровно как в ALS/BPR
            if anime_id in self.i_map.index:
                i = int(self.i_map.at[anime_id])
                rows[u][0, i] = 1.0
        return predictions


    def predict(self, user_id: int, k: int):
        ids, scores = self.model.recommend(
            userid=user_id,
            user_items=self.user_item_matrix[user_id],  # Текущая история пользователя
            N=k,
            filter_already_liked_items=True  # Исключить товары из обучения
        )
        return ids, scores


    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "bm25.npz"))
        with open(path / "metadata.pkl", "wb") as f:
            pickle.dump({"u_map": self.u_map, "i_map": self.i_map, "u_vocab": self.u_vocab, "i_vocab": self.i_vocab,
                         "user_item_matrix": self.user_item_matrix, "known users": self.known_user_ids, "known items": self.known_item_ids}, f)
        with open(path / "params.pkl", "wb") as f:
            pickle.dump({"K1": self.K1, "B": self.B}, f)


    def load(self, path):
        path = Path(path)
        self.model = BM25Recommender.load(path / "bm25.npz")
        with open(path / "params.pkl", "rb") as f:
            params = pickle.load(f)
            self.params = params
        with open(path / "metadata.pkl", "rb") as f:
            metadata = pickle.load(f)
            self.u_map = metadata["u_map"]
            self.i_map = metadata["i_map"]
            self.u_vocab = metadata["u_vocab"]
            self.i_vocab = metadata["i_vocab"]
            self.user_item_matrix = metadata["user_item_matrix"]
            self.known_user_ids = metadata["known users"]
            self.known_item_ids = metadata["known items"]

        return params

class HybridRetriever:
    def __init__(self, models: list, merge):
        # Формат: (модель, квота), (модель, квота)
        self.models = models
        self.merge = merge

        user_sets = [set(m.known_user_ids) for m, _ in models
                     if getattr(m, "known_user_ids", None) is not None]
        item_sets = [set(m.known_item_ids) for m, _ in models
                     if getattr(m, "known_item_ids", None) is not None]
        self.known_user_ids = set.intersection(*user_sets) if user_sets else None
        self.known_item_ids = set.intersection(*item_sets) if item_sets else None

        self.params = self._get_params()


    def _get_params(self):
        params = {}
        for model in self.models:
            for key in model[0].params:
                params[f"{str(model[0].__class__.__name__)}.{str(key)}"] = model[0].params[key]
        params["merge"] = self.merge
        return params

    def merge_quotas(self, lists_with_quota, k_total):
        merged, seen = [], set()

        for recs, quota in lists_with_quota:
            taken = 0
            for item in recs:
                if taken >= quota or len(merged) >= k_total:
                    break
                if item not in seen:
                    merged.append(item)
                    seen.add(item)
                    taken += 1

        for recs, _ in lists_with_quota:  # фаза добора
            for item in recs:
                if len(merged) >= k_total:
                    return merged
                if item not in seen:
                    merged.append(item)
                    seen.add(item)
        return merged


    def merge_round_robin(self, lists, k_total):
        merged, seen = [], set()
        ptrs = [0] * len(lists)
        while len(merged) < k_total:
            added = False
            for i, (recs, _) in enumerate(lists):
                p = ptrs[i]
                while p < len(recs) and recs[p] in seen:
                    p += 1
                if p < len(recs) and len(merged) < k_total:
                    merged.append(recs[p])
                    seen.add(recs[p])
                    ptrs[i] = p + 1
                    added = True
            if not added:
                break
        return merged


    def predict_batch(self, rates_df: pd.DataFrame, k: int) -> list[list]:
        # просим у каждой модели max(quota, k), чтобы хватило на фазу добора
        child_rows = [m.predict_batch(rates_df, max(quota, k))
                      for m, quota in self.models]

        merged = []
        for rows in zip(*child_rows):          # идём по строкам
            lists = [(recs, quota) for recs, (_, quota) in zip(rows, self.models)]
            if self.merge == "round_robin":
                merged.append(self.merge_round_robin(lists, k))
            elif self.merge == "quotas":
                merged.append(self.merge_quotas(lists, k))
            else:
                raise ValueError(f"Unknown merge strategy: {self.merge}")  # иначе молча вернётся пустой список
        return merged


# BPR
class BPR:
    def __init__(self, factors, lr, regularization):
        self.params = {"factors": factors, "lr": lr, "regularization": regularization}
        self.model = BayesianPersonalizedRanking(
            factors=factors,
            learning_rate=lr,
            regularization=regularization,
            verify_negative_samples=True
        )
        self.user_item_matrix = None

        self.u_vocab = None
        self.i_vocab = None
        self.u_map = None
        self.i_map = None
        self.known_user_ids = None
        self.known_item_ids = None

    def _to_matrix(self, df: pd.DataFrame) -> csr_matrix:
        m = csr_matrix(
            (np.ones(len(df), np.float32),
             (df["u"].astype(np.int32), df["i"].astype(np.int32))),
            shape=(len(self.u_vocab), len(self.i_vocab)),
        )
        m.indices = m.indices.astype(np.int32)
        m.indptr = m.indptr.astype(np.int32)
        return m


    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        # Vocab строим ТОЛЬКО по train
        train["u"], u_vocab = pd.factorize(train["user_id"])
        train["i"], i_vocab = pd.factorize(train["anime_id"])
        self.u_vocab = np.asarray(u_vocab)
        self.i_vocab = np.asarray(i_vocab)
        self.u_map = pd.Series(np.arange(len(u_vocab)), index=u_vocab)
        self.i_map = pd.Series(np.arange(len(i_vocab)), index=i_vocab)
        self.known_user_ids = self.u_map.index
        self.known_item_ids = self.i_vocab

        # val мапим в пространство train (ровно как в ALS.fit)
        val["u"] = val["user_id"].map(self.u_map)
        val["i"] = val["anime_id"].map(self.i_map)
        val = val.dropna(subset=["u", "i"])  # cold-юзеры/айтемы не влезают в матрицу

        m = csr_matrix(
            (np.ones(len(train), np.float32),
             (train["u"].astype(np.int32), train["i"].astype(np.int32))),
            shape=(len(self.u_vocab), len(self.i_vocab)),
        )
        self.user_item_matrix = m

        self.model.fit(m)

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

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "bpr.npz"))
        with open(path / "metadata.pkl", "wb") as f:
            pickle.dump({"u_map": self.u_map, "i_map": self.i_map, "u_vocab": self.u_vocab, "i_vocab": self.i_vocab,
                         "user_item_matrix": self.user_item_matrix, "known users": self.known_user_ids, "known items": self.known_item_ids}, f)
        with open(path / "params.pkl", "wb") as f:
            pickle.dump(self.params, f)


    def load(self, path):
        path = Path(path)
        self.model = BayesianPersonalizedRanking().load(path / "bpr.npz")
        with open(path / "params.pkl", "rb") as f:
            params = pickle.load(f)
            self.params = params
        with open(path / "metadata.pkl", "rb") as f:
            metadata = pickle.load(f)
            self.u_map = metadata["u_map"]
            self.i_map = metadata["i_map"]
            self.u_vocab = metadata["u_vocab"]
            self.i_vocab = metadata["i_vocab"]
            self.user_item_matrix = metadata["user_item_matrix"]
            self.known_user_ids = metadata["known users"]
            self.known_item_ids = metadata["known items"]

        return params


# TwoTowers Dataset
class TwoTowersDataset(Dataset):
    def __init__(self, df: pd.DataFrame, max_genres_len: int):
        self.max_genres_len = max_genres_len
        self.pad_idx = 0

        # 1. Заранее переводим простые колонки в NumPy массивы (это намного быстрее, чем iloc)
        self.user_ids = df['user_id'].to_numpy(dtype=np.int32)
        self.user_avg = df['user_avg_niche_value'].to_numpy(dtype=np.int32)
        self.user_std = df['user_std_niche_value'].to_numpy(dtype=np.int32)

        self.item_ids = df['anime_id'].to_numpy(dtype=np.int32)
        self.item_kinds = df['kind'].to_numpy(dtype=np.int32)
        self.item_episodes = df['episodes'].to_numpy(dtype=np.int32)
        self.item_years = df['air_year'].to_numpy(dtype=np.int32)
        self.item_seasons = df['air_season'].to_numpy(dtype=np.int32)
        self.item_ratings = df['rating'].to_numpy(dtype=np.int32)
        self.item_studios = df['studios'].to_numpy(dtype=np.int32)

        # 2. Векторизованный паддинг жанров (создаем одну большую матрицу заранее)
        # Предполагаем, что df["genres"] — это списки или массивы
        genres_nested = df["genres"].values
        num_rows = len(df)

        # Инициализируем матрицу нулями (наш pad_idx)
        genres_matrix = np.full((num_rows, self.max_genres_len), self.pad_idx, dtype=np.int32)

        # Заполняем матрицу жанрами с обрезкой по max_genres_len
        for i, g in enumerate(genres_nested):
            length = min(len(g), self.max_genres_len)
            if length > 0:
                genres_matrix[i, :length] = g[:length]

        self.item_genres = genres_matrix
        self.length = num_rows


    def __len__(self):
        return self.length


    def __getitem__(self, idx):
        # Теперь здесь нет никаких тяжелых конвертаций и циклов
        user_features = {
            'user_id': torch.tensor(self.user_ids[idx], dtype=torch.int32),
            'user_avg_niche_value': torch.tensor(self.user_avg[idx], dtype=torch.int32),
            'user_std_niche_value': torch.tensor(self.user_std[idx], dtype=torch.int32),
        }

        item_features = {
            'item_id': torch.tensor(self.item_ids[idx], dtype=torch.int32),
            'item_kind': torch.tensor(self.item_kinds[idx], dtype=torch.int32),
            'item_episodes': torch.tensor(self.item_episodes[idx], dtype=torch.int32),
            'item_year': torch.tensor(self.item_years[idx], dtype=torch.int32),
            'item_season': torch.tensor(self.item_seasons[idx], dtype=torch.int32),
            'item_rating': torch.tensor(self.item_ratings[idx], dtype=torch.int32),
            'item_genres': torch.tensor(self.item_genres[idx], dtype=torch.int32),
            'item_studio': torch.tensor(self.item_studios[idx], dtype=torch.int32),
        }

        return user_features, item_features


# TwoTowers
class UserTower(nn.Module):
    def __init__(self, num_users, num_niche_bins):
        super().__init__()
        self.user_emb = nn.Embedding(num_users + 1, 64)
        self.niche_avg_emb = nn.Embedding(num_niche_bins, 16)
        self.niche_std_emb = nn.Embedding(num_niche_bins, 16)
        self.user_tower = nn.Sequential(
            nn.Linear(64 + 16 + 16, 256),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
        )


    def embedUserFeatures(self, user_id, user_avg_niche, user_std_niche):
        user_emb = self.user_emb(user_id)
        niche_avg_emb = self.niche_avg_emb(user_avg_niche)
        niche_std_emb = self.niche_std_emb(user_std_niche)

        x = torch.cat([user_emb, niche_avg_emb, niche_std_emb], dim=1)
        return x


    def forward(self, user_id, user_avg_niche, user_std_niche):
        x = self.embedUserFeatures(user_id, user_avg_niche, user_std_niche)
        x = self.user_tower(x)
        return x


class ItemTower(nn.Module):
    def __init__(self, num_items, num_kinds, num_episodes, num_years, num_seasons, num_ratings, num_genres, num_studios):
        super().__init__()
        self.item_emb = nn.Embedding(num_items, 32)
        self.kind_emb = nn.Embedding(num_kinds, 16)
        self.episodes_emb = nn.Embedding(num_episodes, 16)
        self.year_emb = nn.Embedding(num_years, 16)
        self.season_emb = nn.Embedding(num_seasons, 16)
        self.rating_emb = nn.Embedding(num_ratings, 16)
        self.genres_emb = nn.EmbeddingBag(num_genres, 32, padding_idx=0)
        self.studio_emb = nn.Embedding(num_studios, 16)
        self.item_tower = nn.Sequential(
            nn.Linear(32 + 16 + 16 + 16 + 16 + 16 + 32 + 16, 256),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64)
        )


    def embedItemFeatures(self, item_id, item_kind, item_episodes, item_year, item_season, item_rating, item_genres, item_studio):
        item_emb = self.item_emb(item_id)
        kind_emb = self.kind_emb(item_kind)
        episodes_emb = self.episodes_emb(item_episodes)
        year_emb = self.year_emb(item_year)
        season_emb = self.season_emb(item_season)
        rating_emb = self.rating_emb(item_rating)
        genres_emb = self.genres_emb(item_genres)
        studio_emb = self.studio_emb(item_studio)
        x = torch.cat([item_emb, kind_emb, episodes_emb, year_emb, season_emb, rating_emb, genres_emb, studio_emb], dim=1)

        return x

    def forward(self, item_id, item_kind, item_episodes, item_year, item_season, item_rating, item_genres, item_studio):
        x = self.embedItemFeatures(item_id, item_kind, item_episodes, item_year, item_season, item_rating, item_genres, item_studio)
        x = self.item_tower(x)
        return x


class TwoTowers(nn.Module):
    def __init__(self, num_users, num_niche_bins, num_items, num_kinds, num_episodes, num_years, num_seasons, num_ratings, num_genres, num_studios):
        super().__init__()
        self.user_tower = UserTower(num_users, num_niche_bins)
        self.item_tower = ItemTower(num_items, num_kinds, num_episodes, num_years, num_seasons, num_ratings, num_genres, num_studios)
        self.temperature = nn.Parameter(torch.tensor(0.07))


    def forward(self, user_features, item_features):
        user_vector = self.user_tower(
            user_features['user_id'],
            user_features['user_avg_niche_value'],
            user_features['user_std_niche_value'],
        )
        item_vector = self.item_tower(
            item_features["item_id"],
            item_features["item_kind"],
            item_features["item_episodes"],
            item_features["item_year"],
            item_features["item_season"],
            item_features["item_rating"],
            item_features["item_genres"],
            item_features["item_studio"],
        )

        user_vector = F.normalize(user_vector, p=2, dim=1)
        item_vector = F.normalize(item_vector, p=2, dim=1)

        scores = user_vector @ item_vector.T
        return scores / self.temperature



# LightGBM
# Wide&Deep
