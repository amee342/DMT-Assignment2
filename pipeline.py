#!/usr/bin/env python3
"""
=============================================================
DMT Assignment 2 — Fixed & Improved Expedia Ranking Pipeline
VU Amsterdam | Hotel Ranking | NDCG@5
Polars + LightGBM | 16 GB RAM Friendly
=============================================================
"""

import gc
import warnings
import numpy as np
import polars as pl
import lightgbm as lgb

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
TRAIN_PATH = "training_set_VU_DM.csv"
TEST_PATH = "test_set_VU_DM.csv"
OUTPUT_PATH = "submission.csv"

RANDOM_SEED = 42
SMOOTHING_ALPHA = 10  # smoothing for target encoding

NULL_STRINGS = ["NULL", "null", "NA", "N/A", ""]

# ─────────────────────────────────────────────────────────────
# 1. LOAD RAW TRAIN
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("1. LOADING RAW TRAIN")
print("=" * 60)

train_raw = pl.read_csv(
    TRAIN_PATH,
    infer_schema_length=10000,
    null_values=NULL_STRINGS,
)

print(f"Train raw: {train_raw.shape[0]:,} rows × {train_raw.shape[1]} cols")

# ─────────────────────────────────────────────────────────────
# 2. TEMPORAL TRAIN/VALID SPLIT
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. TEMPORAL TRAIN/VALID SPLIT")
print("=" * 60)

train_raw = train_raw.with_columns(
    pl.col("date_time").str.to_datetime().alias("dt")
)

qid_dates = (
    train_raw
    .group_by("srch_id")
    .agg(pl.min("dt").alias("min_dt"))
    .sort("min_dt")
)

split_idx = int(len(qid_dates) * 0.9)

train_qids = set(qid_dates[:split_idx]["srch_id"].to_list())
val_qids = set(qid_dates[split_idx:]["srch_id"].to_list())

tr_raw = train_raw.filter(pl.col("srch_id").is_in(train_qids))
va_raw = train_raw.filter(pl.col("srch_id").is_in(val_qids))

print(f"Train rows: {tr_raw.shape[0]:,}")
print(f"Val rows:   {va_raw.shape[0]:,}")

# ─────────────────────────────────────────────────────────────
# 3. TARGET ENCODING (TRAIN ONLY) with Smoothing
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. TARGET ENCODING")
print("=" * 60)

global_means = {
    "booking_mean": tr_raw.select(pl.mean("booking_bool")).item(),
    "click_mean": tr_raw.select(pl.mean("click_bool")).item(),
    "price_mean": tr_raw.select(pl.mean("price_usd")).item(),
}

prop_stats = (
    tr_raw
    .group_by("prop_id")
    .agg([
        pl.mean("booking_bool").alias("prop_booking_rate"),
        pl.mean("click_bool").alias("prop_click_rate"),
        pl.len().alias("prop_count"),
        pl.mean("price_usd").alias("prop_mean_price"),
    ])
    .with_columns([
        (
            (pl.col("prop_count") * pl.col("prop_booking_rate") + SMOOTHING_ALPHA * global_means["booking_mean"]) /
            (pl.col("prop_count") + SMOOTHING_ALPHA)
        ).alias("prop_booking_rate_smooth"),
        (
            (pl.col("prop_count") * pl.col("prop_click_rate") + SMOOTHING_ALPHA * global_means["click_mean"]) /
            (pl.col("prop_count") + SMOOTHING_ALPHA)
        ).alias("prop_click_rate_smooth"),
    ])
)

print(f"Unique hotels: {prop_stats.shape[0]:,}")

# ─────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────
def build_features(df: pl.DataFrame,
                   prop_stats_df: pl.DataFrame,
                   gmeans: dict) -> pl.DataFrame:

    # ─────────────────────────────────────────────────────────
    # Join target encodings
    # ─────────────────────────────────────────────────────────
    df = df.join(prop_stats_df, on="prop_id", how="left")

    df = df.with_columns([
        pl.col("prop_booking_rate").fill_null(gmeans["booking_mean"]).cast(pl.Float32),
        pl.col("prop_click_rate").fill_null(gmeans["click_mean"]).cast(pl.Float32),
        pl.col("prop_booking_rate_smooth").fill_null(gmeans["booking_mean"]).cast(pl.Float32),
        pl.col("prop_click_rate_smooth").fill_null(gmeans["click_mean"]).cast(pl.Float32),
        pl.col("prop_count").fill_null(0).cast(pl.Int32),
        pl.col("prop_mean_price").fill_null(gmeans["price_mean"]).cast(pl.Float32),
    ])

    # ─────────────────────────────────────────────────────────
    # Datetime features
    # ─────────────────────────────────────────────────────────
    if "dt" not in df.columns:
        df = df.with_columns(
            pl.col("date_time").str.to_datetime().alias("dt")
        )

    df = df.with_columns([
        pl.col("dt").dt.month().cast(pl.Int8).alias("month"),
        pl.col("dt").dt.day().cast(pl.Int8).alias("day"),
        pl.col("dt").dt.weekday().cast(pl.Int8).alias("weekday"),
        pl.col("dt").dt.hour().cast(pl.Int8).alias("hour"),
    ])

    df = df.with_columns([
        (pl.col("weekday") >= 5).cast(pl.Int8).alias("is_weekend"),
        (pl.col("hour") < 12).cast(pl.Int8).alias("is_morning"),
        (pl.col("hour") > 18).cast(pl.Int8).alias("is_evening"),
    ])

    # ─────────────────────────────────────────────────────────
    # Query size
    # ─────────────────────────────────────────────────────────
    df = df.with_columns([
        pl.len().over("srch_id").cast(pl.Int16).alias("query_size")
    ])

    # ─────────────────────────────────────────────────────────
    # Query-level aggregates
    # ─────────────────────────────────────────────────────────
    df = df.with_columns([
        pl.col("price_usd").max().over("srch_id").cast(pl.Float32).alias("query_max_price"),
        pl.col("price_usd").min().over("srch_id").cast(pl.Float32).alias("query_min_price"),
        pl.col("price_usd").std().over("srch_id").fill_null(0).cast(pl.Float32).alias("query_std_price"),
        pl.col("prop_starrating").max().over("srch_id").cast(pl.Float32).alias("query_max_star"),
        pl.col("prop_starrating").min().over("srch_id").cast(pl.Float32).alias("query_min_star"),
    ])

    # ─────────────────────────────────────────────────────────
    # Query-normalized features
    # ─────────────────────────────────────────────────────────
    norm_cols = [
        "price_usd",
        "prop_starrating",
        "prop_review_score",
        "prop_location_score1",
        "prop_location_score2",
    ]

    for col in norm_cols:
        if col not in df.columns:
            continue

        col_num = pl.col(col).cast(pl.Float32)

        qmean = col_num.mean().over("srch_id")
        qstd = col_num.std().over("srch_id").fill_null(1.0)

        df = df.with_columns([
            (col_num / (qmean + 1e-6)).cast(pl.Float32).alias(f"{col}_rel"),
            col_num.rank(method="dense", descending=True).over("srch_id").cast(pl.Float32).alias(f"{col}_rank"),
            ((col_num - qmean) / (qstd + 1e-6)).cast(pl.Float32).alias(f"{col}_znorm"),
        ])

    # Price percentile within query
    df = df.with_columns([
        (
            pl.col("price_usd").rank(method="dense", descending=False).over("srch_id") /
            pl.len().over("srch_id")
        ).cast(pl.Float32).alias("price_percentile")
    ])

    # ─────────────────────────────────────────────────────────
    # Price features
    # ─────────────────────────────────────────────────────────
    df = df.with_columns([
        pl.col("price_usd").log1p().cast(pl.Float32).alias("log_price"),
        (pl.col("price_usd") / (pl.col("prop_mean_price") + 1e-6)).cast(pl.Float32).alias("price_vs_prop_mean"),
        (
            pl.col("price_usd") <
            (pl.col("prop_log_historical_price").fill_null(0).exp() - 1)
        ).cast(pl.Int8).alias("is_price_deal"),
        (pl.col("prop_log_historical_price").fill_null(0).exp() - 1).cast(pl.Float32).alias("prop_historical_price"),
    ])

    # Need a second with_columns because Polars evaluates expressions in parallel
    df = df.with_columns([
        (pl.col("price_usd") / (pl.col("prop_historical_price") + 1e-6)).cast(pl.Float32).alias("price_vs_historical"),
        (pl.col("price_usd") - pl.col("query_min_price")).cast(pl.Float32).alias("price_diff_to_min"),
        (pl.col("query_max_price") - pl.col("price_usd")).cast(pl.Float32).alias("price_diff_to_max"),
    ])

    # ─────────────────────────────────────────────────────────
    # Competitor features
    # ─────────────────────────────────────────────────────────
    rate_cols = [f"comp{i}_rate" for i in range(1, 9)]
    existing_rate = [c for c in rate_cols if c in df.columns]

    if existing_rate:
        df = df.with_columns([
            pl.sum_horizontal([
                (pl.col(c) == -1).cast(pl.Int8) for c in existing_rate
            ]).cast(pl.Int8).alias("num_comp_cheaper"),
            pl.sum_horizontal([
                (pl.col(c) == 1).cast(pl.Int8) for c in existing_rate
            ]).cast(pl.Int8).alias("num_comp_expensive"),
            pl.mean_horizontal([
                pl.col(c).fill_null(0).cast(pl.Float32) for c in existing_rate
            ]).fill_null(0).cast(pl.Float32).alias("comp_rate_mean"),
        ])

    inv_cols = [f"comp{i}_inv" for i in range(1, 9)]
    existing_inv = [c for c in inv_cols if c in df.columns]
    if existing_inv:
        df = df.with_columns([
            pl.sum_horizontal([
                (pl.col(c) == 0).cast(pl.Int8) for c in existing_inv
            ]).cast(pl.Int8).alias("num_comp_avail"),
        ])

    # ─────────────────────────────────────────────────────────
    # Affinity
    # ─────────────────────────────────────────────────────────
    if "srch_query_affinity_score" in df.columns:
        median_aff = df.select(pl.median("srch_query_affinity_score")).item()
        df = df.with_columns([
            pl.col("srch_query_affinity_score").is_null().cast(pl.Int8).alias("affinity_missing"),
            pl.col("srch_query_affinity_score").fill_null(median_aff).cast(pl.Float32),
        ])

    # ─────────────────────────────────────────────────────────
    # Visitor preference match
    # ─────────────────────────────────────────────────────────
    df = df.with_columns([
        (
            pl.col("prop_starrating") -
            pl.col("visitor_hist_starrating").fill_null(pl.col("prop_starrating"))
        ).abs().cast(pl.Float32).alias("star_pref_match"),
        (
            pl.col("price_usd") -
            pl.col("visitor_hist_adr_usd").fill_null(pl.col("price_usd"))
        ).abs().cast(pl.Float32).alias("price_pref_match"),
        pl.col("visitor_hist_starrating").is_null().cast(pl.Int8).alias("visitor_star_missing"),
        pl.col("visitor_hist_adr_usd").is_null().cast(pl.Int8).alias("visitor_price_missing"),
    ])

    # ─────────────────────────────────────────────────────────
    # Distance
    # ─────────────────────────────────────────────────────────
    if "orig_destination_distance" in df.columns:
        df = df.with_columns([
            pl.col("orig_destination_distance").is_null().cast(pl.Int8).alias("dist_missing"),
            pl.col("orig_destination_distance").fill_null(0).log1p().cast(pl.Float32).alias("log_distance"),
        ])

    # ─────────────────────────────────────────────────────────
    # Interactions
    # ─────────────────────────────────────────────────────────
    df = df.with_columns([
        (pl.col("prop_starrating") * pl.col("prop_review_score").fill_null(0)).cast(pl.Float32).alias("star_x_review"),
        (pl.col("prop_review_score").fill_null(0) / (pl.col("log_price") + 1)).cast(pl.Float32).alias("review_per_price"),
        (0.6 * pl.col("prop_location_score1").fill_null(0) + 0.4 * pl.col("prop_location_score2").fill_null(0)).cast(pl.Float32).alias("location_score"),
        (pl.col("prop_starrating") - pl.col("query_min_star")).cast(pl.Float32).alias("star_diff_to_min"),
        (pl.col("query_max_star") - pl.col("prop_starrating")).cast(pl.Float32).alias("star_diff_to_max"),
    ])

    # ─────────────────────────────────────────────────────────
    # Cast bool columns
    # ─────────────────────────────────────────────────────────
    bool_cols = [
        "promotion_flag",
        "random_bool",
        "prop_brand_bool",
        "srch_saturday_night_bool",
    ]

    for col in bool_cols:
        if col in df.columns:
            df = df.with_columns(pl.col(col).cast(pl.Int8))

    # ─────────────────────────────────────────────────────────
    # Fill remaining nulls & downcast
    # ─────────────────────────────────────────────────────────
    numeric_cols = [
        c for c in df.columns
        if df[c].dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.Int16, pl.Int8)
    ]

    for col in numeric_cols:
        # fill with median; if entire column is null (median=null), fill with 0
        df = df.with_columns(
            pl.col(col).fill_null(pl.median(col)).fill_null(0)
        )
        if df[col].dtype == pl.Float64:
            df = df.with_columns(pl.col(col).cast(pl.Float32))
        elif df[col].dtype == pl.Int64:
            df = df.with_columns(pl.col(col).cast(pl.Int32))

    return df

# ─────────────────────────────────────────────────────────────
# 4. BUILD FEATURES
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. FEATURE ENGINEERING")
print("=" * 60)

tr = build_features(tr_raw, prop_stats, global_means)
va = build_features(va_raw, prop_stats, global_means)

# Relevance labels
tr = tr.with_columns(
    pl.when(pl.col("booking_bool") == 1).then(2)
    .when(pl.col("click_bool") == 1).then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("relevance")
)

va = va.with_columns(
    pl.when(pl.col("booking_bool") == 1).then(2)
    .when(pl.col("click_bool") == 1).then(1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias("relevance")
)

# Free raw
del train_raw, tr_raw, va_raw
gc.collect()

# ─────────────────────────────────────────────────────────────
# 5. FEATURE LIST
# ─────────────────────────────────────────────────────────────
TARGET_COLS = ["click_bool", "booking_bool", "relevance"]
LEAKAGE_COLS = ["gross_bookings_usd", "position"]  # MUST exclude leakage
ID_COLS = ["srch_id", "prop_id"]

DROP_COLS = TARGET_COLS + LEAKAGE_COLS + ID_COLS

FEATURE_COLS = [
    c for c in tr.columns
    if c not in DROP_COLS
    and tr[c].dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Float32, pl.Float64)
]

# Pass categorical IDs to LightGBM
CATEGORICAL_COLS = [
    c for c in FEATURE_COLS
    if c in {
        "site_id",
        "visitor_location_country_id",
        "prop_country_id",
        "srch_destination_id",
    }
]

print(f"Features used: {len(FEATURE_COLS)}")
print(f"Categorical features: {CATEGORICAL_COLS}")

# ─────────────────────────────────────────────────────────────
# 6. SORT
# ─────────────────────────────────────────────────────────────
tr = tr.sort("srch_id")
va = va.sort("srch_id")

# ─────────────────────────────────────────────────────────────
# 7. GROUPS
# ─────────────────────────────────────────────────────────────
def get_groups(df: pl.DataFrame):
    return (
        df.group_by("srch_id", maintain_order=True)
        .len()
        .get_column("len")
        .to_numpy()
        .astype(np.int32)
    )

g_train = get_groups(tr)
g_val = get_groups(va)

# ─────────────────────────────────────────────────────────────
# 8. NUMPY MATRICES
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("5. BUILDING MATRICES")
print("=" * 60)

X_train = np.ascontiguousarray(tr.select(FEATURE_COLS).to_numpy(), dtype=np.float32)
y_train = np.ascontiguousarray(tr["relevance"].to_numpy(), dtype=np.float32)
X_val = np.ascontiguousarray(va.select(FEATURE_COLS).to_numpy(), dtype=np.float32)
y_val = np.ascontiguousarray(va["relevance"].to_numpy(), dtype=np.float32)

assert g_train.sum() == X_train.shape[0]
assert g_val.sum() == X_val.shape[0]

print(f"Train shape: {X_train.shape}")
print(f"Val shape:   {X_val.shape}")

# ─────────────────────────────────────────────────────────────
# 9. LIGHTGBM DATASETS
# ─────────────────────────────────────────────────────────────
lgb_train = lgb.Dataset(
    X_train,
    label=y_train,
    group=g_train,
    feature_name=FEATURE_COLS,
    categorical_feature=CATEGORICAL_COLS,
)

lgb_val = lgb.Dataset(
    X_val,
    label=y_val,
    group=g_val,
    reference=lgb_train,
    feature_name=FEATURE_COLS,
    categorical_feature=CATEGORICAL_COLS,
)

# ─────────────────────────────────────────────────────────────
# 10. TRAIN
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("6. TRAINING")
print("=" * 60)

params = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [5],
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": 10,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
    "label_gain": [0, 5, 31],
    "seed": RANDOM_SEED,
    "verbose": -1,
    "num_threads": 0,
}

callbacks = [
    lgb.early_stopping(stopping_rounds=100, verbose=True),
    lgb.log_evaluation(period=50),
]

model = lgb.train(
    params,
    lgb_train,
    num_boost_round=2000,
    valid_sets=[lgb_val],
    valid_names=["val"],
    callbacks=callbacks,
)

print(f"\nBest iteration: {model.best_iteration}")
print(f"Best NDCG@5: {model.best_score['val']['ndcg@5']:.5f}")

# ─────────────────────────────────────────────────────────────
# 11. FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("7. FEATURE IMPORTANCE")
print("=" * 60)

imp = pl.DataFrame({
    "feature": model.feature_name(),
    "importance": model.feature_importance(importance_type="gain").astype(np.float32),
})

imp = imp.sort("importance", descending=True)
print(imp.head(20).to_pandas().to_string(index=False))
imp.write_csv("feature_importance.csv")

# ─────────────────────────────────────────────────────────────
# 12. LOAD TEST
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("8. PROCESSING TEST")
print("=" * 60)

test = pl.read_csv(
    TEST_PATH,
    infer_schema_length=10000,
    null_values=NULL_STRINGS,
)

test = build_features(test, prop_stats, global_means)
test = test.sort("srch_id")

# ─────────────────────────────────────────────────────────────
# 13. TEST PREDICTIONS
# ─────────────────────────────────────────────────────────────
# ROBUSTNESS: if any feature column is missing in test, zero-fill it
missing_in_test = [c for c in FEATURE_COLS if c not in test.columns]
if missing_in_test:
    print(f"Warning: columns missing in test, zero-filling: {missing_in_test}")
    for c in missing_in_test:
        test = test.with_columns(pl.lit(0.0).cast(pl.Float32).alias(c))

X_test = np.ascontiguousarray(
    test.select(FEATURE_COLS).to_numpy(),
    dtype=np.float32
)

preds = model.predict(X_test, num_iteration=model.best_iteration)

# Safety: replace any NaN predictions
if np.isnan(preds).any():
    print("Warning: NaN predictions found, filling with 0")
    preds = np.nan_to_num(preds, nan=0.0)

# ─────────────────────────────────────────────────────────────
# 14. SUBMISSION
# ─────────────────────────────────────────────────────────────
submission = (
    test
    .select(["srch_id", "prop_id"])
    .with_columns(pl.Series("score", preds))
    .sort(["srch_id", "score"], descending=[False, True])
    .drop("score")
)

submission.write_csv(OUTPUT_PATH)

print(f"\nSubmission saved: {OUTPUT_PATH}")
print(f"Rows: {submission.shape[0]:,}")
print("\nSample:")
print(submission.head(10).to_pandas().to_string(index=False))

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)