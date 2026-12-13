from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


REQUIRED_COLUMNS = {
    "product_id",
    "name",
    "category",
    "description",
    "price",
    "brand",
    "rating",
}


class ProductRecommender:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.products: pd.DataFrame | None = None
        self._vectors = None

    @staticmethod
    def validate_products(products: pd.DataFrame) -> pd.DataFrame:
        missing = REQUIRED_COLUMNS.difference(products.columns)
        if missing:
            raise ValueError(
                "Missing required columns: " + ", ".join(sorted(missing))
            )

        frame = products.copy()
        frame["product_id"] = frame["product_id"].astype(str)
        frame["name"] = frame["name"].fillna("").astype(str)
        frame["category"] = frame["category"].fillna("Other").astype(str)
        frame["description"] = frame["description"].fillna("").astype(str)
        frame["brand"] = frame["brand"].fillna("Unknown").astype(str)
        frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
        frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce").fillna(0)
        frame = frame.dropna(subset=["price"]).reset_index(drop=True)

        if frame["product_id"].duplicated().any():
            raise ValueError("product_id values must be unique.")
        if frame.empty:
            raise ValueError("The product dataset has no valid rows.")
        return frame

    def fit(self, products: pd.DataFrame) -> "ProductRecommender":
        self.products = self.validate_products(products)
        text = (
            self.products["name"]
            + " "
            + self.products["category"]
            + " "
            + self.products["brand"]
            + " "
            + self.products["description"]
        )
        self._vectors = self.vectorizer.fit_transform(text)
        return self

    def recommend_similar(
        self,
        product_id: str,
        top_n: int = 5,
        category: str | None = None,
    ) -> pd.DataFrame:
        if self.products is None or self._vectors is None:
            raise RuntimeError("Fit the recommender before making recommendations.")

        matches = np.flatnonzero(
            self.products["product_id"].astype(str).eq(str(product_id)).to_numpy()
        )
        if len(matches) == 0:
            raise KeyLookupError(f"Unknown product_id: {product_id}")

        source_index = int(matches[0])
        similarities = linear_kernel(
            self._vectors[source_index], self._vectors
        ).ravel()
        candidates = self.products.copy()
        candidates["_similarity"] = similarities
        candidates["_rating"] = candidates["rating"].clip(0, 5) / 5
        candidates["_score"] = (
            0.85 * candidates["_similarity"] + 0.15 * candidates["_rating"]
        )
        candidates = candidates[candidates.index != source_index]

        if category:
            candidates = candidates[candidates["category"] == category]

        return candidates.sort_values(
            ["_score", "_similarity", "rating"],
            ascending=False,
        ).head(top_n).drop(columns=["_similarity", "_rating", "_score"])

    def recommend_for_query(
        self,
        query: str,
        top_n: int = 5,
        category: str | None = None,
    ) -> pd.DataFrame:
        if self.products is None or self._vectors is None:
            raise RuntimeError("Fit the recommender before making recommendations.")

        query = query.strip()
        if not query:
            return self.popular(top_n=top_n, category=category)

        query_vector = self.vectorizer.transform([query])
        similarities = linear_kernel(query_vector, self._vectors).ravel()
        candidates = self.products.copy()
        candidates["_similarity"] = similarities
        candidates["_rating"] = candidates["rating"].clip(0, 5) / 5
        candidates["_score"] = (
            0.75 * candidates["_similarity"] + 0.25 * candidates["_rating"]
        )

        if category:
            candidates = candidates[candidates["category"] == category]

        return candidates.sort_values(
            ["_score", "_similarity", "rating"],
            ascending=False,
        ).head(top_n).drop(columns=["_similarity", "_rating", "_score"])

    def popular(
        self,
        top_n: int = 5,
        category: str | None = None,
    ) -> pd.DataFrame:
        if self.products is None:
            raise RuntimeError("Fit the recommender before making recommendations.")

        candidates = self.products.copy()
        if category:
            candidates = candidates[candidates["category"] == category]
        return candidates.sort_values(
            ["rating", "price"],
            ascending=[False, True],
        ).head(top_n)


class KeyLookupError(KeyError):
    pass


def load_products(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(path))
