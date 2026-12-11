"""
Step 1: Profile ONE ExtraTrees fit+predict for Variant A and Variant B.
Prints top-15 slowest functions via cProfile and step timings.
Run from project root: python scripts/profile_yield_speed.py
"""
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from ml.yield_prediction.src.data import clean_and_validate_data, load_raw_dataset, split_temporal_data
from ml.yield_prediction.src.features import YieldFeatureTransformer
from ml.yield_prediction.src.models import create_yield_pipeline

DATA_DIR = PROJECT_ROOT / "data" / "yield_prediction"
CONFIG = {
    "filename": "yield_df.csv",
    "default_url": "https://raw.githubusercontent.com/Faissal-00/Crop-Yield-Prediction/master/yield_df.csv",
    "train_end_year": 2008,
    "val_start_year": 2009,
    "val_end_year": 2010,
    "test_start_year": 2011,
    "test_end_year": 2013,
}


def load_splits():
    raw_df = load_raw_dataset(DATA_DIR, CONFIG["filename"], CONFIG["default_url"])
    df_clean, _ = clean_and_validate_data(raw_df)
    df_train, df_val, df_test, df_train_val, _, _ = split_temporal_data(
        df=df_clean,
        data_dir=DATA_DIR,
        train_end_year=CONFIG["train_end_year"],
        val_start_year=CONFIG["val_start_year"],
        val_end_year=CONFIG["val_end_year"],
        test_start_year=CONFIG["test_start_year"],
        test_end_year=CONFIG["test_end_year"],
    )
    return df_train, df_val


def profile_pipeline(label: str, include_area: bool, X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame) -> None:
    print(f"\n{'='*70}")
    print(f"PROFILING: {label}")
    print(f"  Train rows: {len(X_tr)} | Val rows: {len(X_va)} | include_area={include_area}")
    print(f"{'='*70}")

    pipe = create_yield_pipeline("ExtraTrees", include_area=include_area, random_state=42)

    # --- Step-level timing ---
    transformer = pipe.named_steps["features"]

    t0 = time.perf_counter()
    transformer.fit(X_tr, y_tr)
    t_feat_fit = time.perf_counter() - t0

    t0 = time.perf_counter()
    X_tr_transformed = transformer.transform(X_tr)
    t_feat_transform_tr = time.perf_counter() - t0

    t0 = time.perf_counter()
    X_va_transformed = transformer.transform(X_va)
    t_feat_transform_va = time.perf_counter() - t0

    # Build a minimal estimator-only pipeline for step timing
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import ExtraTreesRegressor
    est = TransformedTargetRegressor(
        regressor=ExtraTreesRegressor(random_state=42, n_jobs=-1),
        func=np.log1p, inverse_func=np.expm1, check_inverse=False,
    )
    t0 = time.perf_counter()
    est.fit(X_tr_transformed, y_tr)
    t_fit = time.perf_counter() - t0

    t0 = time.perf_counter()
    est.predict(X_va_transformed)
    t_predict = time.perf_counter() - t0

    total_manual = t_feat_fit + t_feat_transform_tr + t_feat_transform_va + t_fit + t_predict

    print(f"\n--- Step timings ---")
    print(f"  feature.fit()          : {t_feat_fit:.4f}s")
    print(f"  feature.transform(tr)  : {t_feat_transform_tr:.4f}s  [shape={X_tr_transformed.shape}]")
    print(f"  feature.transform(val) : {t_feat_transform_va:.4f}s")
    print(f"  estimator.fit()        : {t_fit:.4f}s")
    print(f"  estimator.predict()    : {t_predict:.4f}s")
    print(f"  TOTAL (manual steps)   : {total_manual:.4f}s")

    # --- cProfile on the full pipe ---
    print(f"\n--- cProfile: top-15 cumulative time ---")
    pr = cProfile.Profile()
    pr.enable()
    pipe.fit(X_tr, y_tr)
    pipe.predict(X_va)
    pr.disable()

    stream = io.StringIO()
    ps = pstats.Stats(pr, stream=stream).sort_stats("cumulative")
    ps.print_stats(15)
    print(stream.getvalue())


def main():
    print("Loading data...")
    df_train, df_val = load_splits()
    print(f"Train rows: {len(df_train)} | Val rows: {len(df_val)}")

    target_col = "hg/ha_yield"
    X_tr = df_train.drop(columns=[target_col])
    y_tr = df_train[target_col].to_numpy()
    X_va = df_val.drop(columns=[target_col])

    # Variant A
    profile_pipeline("Variant A (No Area)", include_area=False, X_tr=X_tr, y_tr=y_tr, X_va=X_va)

    # Variant B
    profile_pipeline("Variant B (With Area)", include_area=True, X_tr=X_tr, y_tr=y_tr, X_va=X_va)

    print("\n\n=== PROFILING COMPLETE ===\n")


if __name__ == "__main__":
    main()
