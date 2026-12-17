# Optional PySpark example for item feature aggregation at larger scale.
# Local core uses Python + SQLite. Portfolio example code only.

from pathlib import Path


def main() -> None:
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
    except ImportError as exc:
        raise SystemExit("Install pyspark to run this optional example") from exc

    root = Path(__file__).resolve().parents[1]
    spark = SparkSession.builder.appName("ratings-item-features-example").getOrCreate()
    ratings = spark.read.option("header", True).option("inferSchema", True).csv(
        str(root / "data/ratings.csv")
    )
    features = ratings.groupBy("item_id").agg(
        F.count("*").alias("rating_count"),
        F.avg("rating").alias("avg_rating"),
        F.avg(F.when(F.col("rating") >= 4, 1).otherwise(0)).alias("positive_rate"),
    )
    features.show(truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()
