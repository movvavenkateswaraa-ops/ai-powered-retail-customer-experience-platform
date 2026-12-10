"""AI features of the retail platform. All data here is made-up sample data."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PRODUCTS = {
    "Electronics": ["Phone", "Phone Case", "Earphones", "Charger", "Laptop", "Mouse"],
    "Grocery": ["Rice", "Cooking Oil", "Milk", "Bread", "Eggs", "Coffee"],
    "Fashion": ["T-Shirt", "Jeans", "Sneakers", "Socks", "Jacket", "Cap"],
}
PRICES = {
    "Phone": 250, "Phone Case": 10, "Earphones": 20, "Charger": 15,
    "Laptop": 600, "Mouse": 12, "Rice": 14, "Cooking Oil": 8, "Milk": 2,
    "Bread": 2, "Eggs": 4, "Coffee": 7, "T-Shirt": 12, "Jeans": 30,
    "Sneakers": 55, "Socks": 5, "Jacket": 60, "Cap": 9,
}


def generate_purchases(customers=200, seed=42):
    rng = np.random.default_rng(seed)
    categories = list(PRODUCTS)
    rows = []
    for cid in range(1, customers + 1):
        favourite = rng.choice(categories)
        for _ in range(rng.integers(3, 25)):
            category = favourite if rng.random() < 0.8 else rng.choice(categories)
            product = str(rng.choice(PRODUCTS[category]))
            rows.append((cid, product, PRICES[product]))
    return pd.DataFrame(rows, columns=["customer_id", "product", "price"])


def recommend(purchases, customer_id, n=5):
    """Item-based collaborative filtering: suggest items often bought together."""
    matrix = pd.crosstab(purchases.customer_id, purchases["product"]).clip(upper=1)
    similarity = pd.DataFrame(
        cosine_similarity(matrix.T), index=matrix.columns, columns=matrix.columns
    )
    owned = matrix.columns[matrix.loc[customer_id] > 0]
    scores = similarity[owned].sum(axis=1).drop(owned)
    return list(scores.sort_values(ascending=False).head(n).index)


def segment_customers(purchases):
    """Group customers by number of orders and total spend (K-Means)."""
    stats = purchases.groupby("customer_id").agg(
        orders=("product", "size"), total_spend=("price", "sum")
    )
    scaled = StandardScaler().fit_transform(stats)
    stats["cluster"] = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(scaled)
    order = stats.groupby("cluster").total_spend.mean().sort_values().index
    names = dict(zip(order, ["Low value", "Medium value", "High value"]))
    stats["segment"] = stats.pop("cluster").map(names)
    return stats


POSITIVE = [
    "great product", "very good quality", "i love it", "excellent service",
    "fast delivery", "happy with my purchase", "works perfectly", "good value",
    "amazing experience", "highly recommend", "very comfortable", "nice and fresh",
]
NEGATIVE = [
    "bad product", "very poor quality", "i hate it", "terrible service",
    "late delivery", "disappointed with my purchase", "stopped working", "waste of money",
    "awful experience", "do not recommend", "very uncomfortable", "stale and damaged",
]


def train_sentiment():
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=10))
    model.fit(POSITIVE + NEGATIVE, [1] * len(POSITIVE) + [0] * len(NEGATIVE))
    return model


def sentiment(model, text):
    score = model.predict_proba([text])[0][1]
    if score > 0.6:
        return "Positive", score
    if score < 0.4:
        return "Negative", score
    return "Neutral / unsure", score


ANSWERS = {
    ("return", "refund", "exchange"): "You can return items within 7 days with the bill.",
    ("deliver", "shipping", "order"): "Delivery usually takes 3 to 5 days.",
    ("pay", "card", "cash", "upi"): "We accept cash, cards and UPI.",
    ("time", "open", "close", "hours"): "The store is open 9 AM to 9 PM every day.",
    ("hello", "hi", "hey"): "Hello! How can I help you?",
}


def chatbot(message):
    words = message.lower().replace("?", " ").replace("!", " ").replace(".", " ").replace(",", " ").split()
    for keywords, answer in ANSWERS.items():
        if any(w == k or (len(k) > 3 and w.startswith(k)) for w in words for k in keywords):
            return answer
    return "Sorry, I did not understand. Ask about returns, delivery, payment or store hours."
