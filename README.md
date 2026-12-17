# Movie & Book Ratings Feature Pipeline

Independent personal portfolio project with a synthetic catalogue and ratings.

## Industry problem

Recommendation systems fail new users and new items when feature tables only store raw averages. This batch pipeline builds stable user/item features, Bayesian-smoothed item quality, genre aggregates, similar-item signals, and explicit cold-start flags.

## Architecture

```mermaid
flowchart LR
    A[Synthetic items + ratings] --> B[Validate and de-duplicate]
    B --> C[(dim_item + fact_rating)]
    C --> D[Item features]
    C --> E[User features]
    C --> F[Similar-item co-occurrence]
    C --> G[Genre aggregates]
    D --> H[Recommendation-ready feature tables]
    E --> H
    F --> H
```

## Demonstrates

- Rating validation and latest-record de-duplication
- Bayesian average to reduce small-sample distortion
- User genre affinity features
- Item-item cosine similarity from positive co-ratings
- Cold-start identification for sparse users/items
- SQLite feature-store-style tables

## Run

```bash
python3 src/pipeline.py
python3 -m unittest discover -s tests -v
```

Outputs: `output/ratings_features.sqlite` and `output/feature_tables.json`.

Modern portfolio layer: GitHub Actions CI, Dockerfile, and an optional PySpark feature-aggregation example.
