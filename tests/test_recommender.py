import unittest

import pandas as pd

from recommender import KeyLookupError, ProductRecommender


class ProductRecommenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.products = pd.DataFrame(
            [
                {
                    "product_id": "1",
                    "name": "Wireless Headphones",
                    "category": "Electronics",
                    "description": "Bluetooth noise cancelling headphones",
                    "price": 100,
                    "brand": "SoundCo",
                    "rating": 4.8,
                },
                {
                    "product_id": "2",
                    "name": "Wireless Earbuds",
                    "category": "Electronics",
                    "description": "Bluetooth noise cancelling earbuds",
                    "price": 80,
                    "brand": "SoundCo",
                    "rating": 4.6,
                },
                {
                    "product_id": "3",
                    "name": "Coffee Maker",
                    "category": "Kitchen",
                    "description": "Programmable drip coffee machine",
                    "price": 60,
                    "brand": "BrewCo",
                    "rating": 4.4,
                },
            ]
        )

    def setUp(self):
        self.recommender = ProductRecommender().fit(self.products)

    def test_similar_product_excludes_source(self):
        result = self.recommender.recommend_similar("1", top_n=2)
        self.assertNotIn("1", result["product_id"].tolist())

    def test_category_filter_is_applied(self):
        result = self.recommender.recommend_for_query(
            "wireless audio",
            top_n=3,
            category="Electronics",
        )
        self.assertTrue(result["category"].eq("Electronics").all())

    def test_unknown_product_raises_clear_error(self):
        with self.assertRaises(KeyLookupError):
            self.recommender.recommend_similar("missing")

    def test_query_returns_requested_count(self):
        result = self.recommender.recommend_for_query("coffee", top_n=2)
        self.assertLessEqual(len(result), 2)


if __name__ == "__main__":
    unittest.main()
