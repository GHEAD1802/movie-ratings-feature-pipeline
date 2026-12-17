# Movie/book ratings batch pipeline with recommendation-ready feature tables.
# Synthetic catalogue and ratings only. The focus is feature engineering and
# cold-start handling, not training a production recommender.

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def clean_ratings(rows: list[dict[str, str]]) -> tuple[list[dict], list[dict]]:
    """De-duplicate user/item ratings, keeping the latest timestamp."""
    latest: dict[tuple[str, str], dict] = {}
    rejects = []
    for row in rows:
        try:
            rating = float(row["rating"])
            if not 0.5 <= rating <= 5.0:
                raise ValueError("rating_out_of_range")
            cleaned = {
                "user_id": row["user_id"],
                "item_id": row["item_id"],
                "rating": rating,
                "rated_at": row["rated_at"],
            }
        except (KeyError, ValueError) as exc:
            rejects.append({"row": row, "reason": str(exc)})
            continue
        key = (cleaned["user_id"], cleaned["item_id"])
        if key not in latest or cleaned["rated_at"] > latest[key]["rated_at"]:
            latest[key] = cleaned
    return sorted(latest.values(), key=lambda r: (r["user_id"], r["item_id"])), rejects


def bayesian_average(ratings: list[float], global_mean: float, prior_weight: int = 5) -> float:
    return (sum(ratings) + prior_weight * global_mean) / (len(ratings) + prior_weight)


def build_features(items: list[dict[str, str]], ratings: list[dict]) -> dict:
    item_by_id = {item["item_id"]: item for item in items}
    global_mean = sum(row["rating"] for row in ratings) / len(ratings)

    by_item: dict[str, list[dict]] = defaultdict(list)
    by_user: dict[str, list[dict]] = defaultdict(list)
    for row in ratings:
        by_item[row["item_id"]].append(row)
        by_user[row["user_id"]].append(row)

    item_features = []
    for item in items:
        rows = by_item.get(item["item_id"], [])
        values = [row["rating"] for row in rows]
        item_features.append(
            {
                "item_id": item["item_id"],
                "title": item["title"],
                "item_type": item["item_type"],
                "genres": item["genres"].split("|"),
                "rating_count": len(values),
                "avg_rating": round(sum(values) / len(values), 3) if values else None,
                "bayesian_avg_rating": round(bayesian_average(values, global_mean), 3),
                "positive_rate": round(sum(v >= 4 for v in values) / len(values), 3) if values else None,
                "is_cold_start": int(len(values) < 3),
            }
        )

    user_features = []
    for user_id, rows in sorted(by_user.items()):
        genre_counts = Counter()
        for row in rows:
            if row["rating"] >= 4:
                genre_counts.update(item_by_id[row["item_id"]]["genres"].split("|"))
        user_features.append(
            {
                "user_id": user_id,
                "rating_count": len(rows),
                "avg_rating_given": round(sum(r["rating"] for r in rows) / len(rows), 3),
                "positive_rate": round(sum(r["rating"] >= 4 for r in rows) / len(rows), 3),
                "top_genres": [genre for genre, _ in genre_counts.most_common(3)],
                "is_cold_start": int(len(rows) < 3),
            }
        )

    # Item co-occurrence among users who rated both items positively.
    positive_by_user = {
        user: {row["item_id"] for row in rows if row["rating"] >= 4}
        for user, rows in by_user.items()
    }
    pair_counts = Counter()
    item_positive_counts = Counter()
    for item_set in positive_by_user.values():
        item_positive_counts.update(item_set)
        for left in item_set:
            for right in item_set:
                if left < right:
                    pair_counts[(left, right)] += 1

    similar_items = []
    for (left, right), count in pair_counts.items():
        similarity = count / math.sqrt(item_positive_counts[left] * item_positive_counts[right])
        similar_items.append(
            {
                "item_id": left,
                "similar_item_id": right,
                "co_positive_users": count,
                "cosine_similarity": round(similarity, 3),
            }
        )
        similar_items.append(
            {
                "item_id": right,
                "similar_item_id": left,
                "co_positive_users": count,
                "cosine_similarity": round(similarity, 3),
            }
        )
    similar_items.sort(
        key=lambda row: (row["item_id"], -row["cosine_similarity"], row["similar_item_id"])
    )

    genre_rows = []
    genres = sorted({genre for item in items for genre in item["genres"].split("|")})
    for genre in genres:
        genre_item_ids = {item["item_id"] for item in items if genre in item["genres"].split("|")}
        values = [row["rating"] for row in ratings if row["item_id"] in genre_item_ids]
        genre_rows.append(
            {
                "genre": genre,
                "items": len(genre_item_ids),
                "ratings": len(values),
                "avg_rating": round(sum(values) / len(values), 3) if values else None,
            }
        )

    return {
        "global_mean_rating": round(global_mean, 3),
        "item_features": item_features,
        "user_features": user_features,
        "similar_items": similar_items,
        "genre_aggregates": genre_rows,
        "cold_start_items": [row for row in item_features if row["is_cold_start"]],
    }


def load_sqlite(db_path: Path, items: list[dict], ratings: list[dict], features: dict) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE dim_item (
                item_id TEXT PRIMARY KEY,
                title TEXT,
                item_type TEXT,
                genres TEXT,
                release_year INTEGER
            );
            CREATE TABLE fact_rating (
                user_id TEXT,
                item_id TEXT,
                rating REAL,
                rated_at TEXT,
                PRIMARY KEY (user_id, item_id)
            );
            CREATE TABLE feature_item (
                item_id TEXT PRIMARY KEY,
                rating_count INTEGER,
                avg_rating REAL,
                bayesian_avg_rating REAL,
                positive_rate REAL,
                is_cold_start INTEGER
            );
            CREATE TABLE feature_user (
                user_id TEXT PRIMARY KEY,
                rating_count INTEGER,
                avg_rating_given REAL,
                positive_rate REAL,
                top_genres TEXT,
                is_cold_start INTEGER
            );
            CREATE TABLE feature_similar_item (
                item_id TEXT,
                similar_item_id TEXT,
                co_positive_users INTEGER,
                cosine_similarity REAL
            );
            """
        )
        conn.executemany(
            "INSERT INTO dim_item VALUES (?, ?, ?, ?, ?)",
            [(i["item_id"], i["title"], i["item_type"], i["genres"], int(i["release_year"])) for i in items],
        )
        conn.executemany(
            "INSERT INTO fact_rating VALUES (?, ?, ?, ?)",
            [(r["user_id"], r["item_id"], r["rating"], r["rated_at"]) for r in ratings],
        )
        conn.executemany(
            "INSERT INTO feature_item VALUES (?, ?, ?, ?, ?, ?)",
            [
                (r["item_id"], r["rating_count"], r["avg_rating"], r["bayesian_avg_rating"], r["positive_rate"], r["is_cold_start"])
                for r in features["item_features"]
            ],
        )
        conn.executemany(
            "INSERT INTO feature_user VALUES (?, ?, ?, ?, ?, ?)",
            [
                (r["user_id"], r["rating_count"], r["avg_rating_given"], r["positive_rate"], "|".join(r["top_genres"]), r["is_cold_start"])
                for r in features["user_features"]
            ],
        )
        conn.executemany(
            "INSERT INTO feature_similar_item VALUES (?, ?, ?, ?)",
            [(r["item_id"], r["similar_item_id"], r["co_positive_users"], r["cosine_similarity"]) for r in features["similar_items"]],
        )


def run(root: Path) -> dict:
    items = read_csv(root / "data/items.csv")
    ratings, rejects = clean_ratings(read_csv(root / "data/ratings.csv"))
    features = build_features(items, ratings)
    load_sqlite(root / "output/ratings_features.sqlite", items, ratings, features)
    result = {"clean_ratings": len(ratings), "rejected_ratings": rejects, **features}
    (root / "output/feature_tables.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = run(args.root)
    print(json.dumps({key: result[key] for key in ["clean_ratings", "global_mean_rating", "genre_aggregates"]}, indent=2))


if __name__ == "__main__":
    main()
