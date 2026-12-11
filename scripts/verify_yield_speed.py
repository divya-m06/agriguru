"""
Step 4: Re-time Variant B after the speed fix and verify R2 is within 0.005 of 0.976.
Run from project root: python scripts/verify_yield_speed.py
"""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.metrics import r2_score

from ml.yield_prediction.src.data import clean_and_validate_data, load_raw_dataset, split_temporal_data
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

BEFORE_B_SECONDS = 3124.0  # from ablation run before fix (ablation: Variant B 3,124s)
TARGET_R2 = 0.976
R2_TOLERANCE = 0.005


def main():
    print("Loading data...")
    raw_df = load_raw_dataset(DATA_DIR, CONFIG["filename"], CONFIG["default_url"])
    df_clean, _ = clean_and_validate_data(raw_df)
    df_train, df_val, _, _, _, _ = split_temporal_data(
        df=df_clean,
        data_dir=DATA_DIR,
        train_end_year=CONFIG["train_end_year"],
        val_start_year=CONFIG["val_start_year"],
        val_end_year=CONFIG["val_end_year"],
        test_start_year=CONFIG["test_start_year"],
        test_end_year=CONFIG["test_end_year"],
    )

    target_col = "hg/ha_yield"
    X_tr = df_train.drop(columns=[target_col])
    y_tr = df_train[target_col].to_numpy()
    X_va = df_val.drop(columns=[target_col])
    y_va = df_val[target_col].to_numpy()

    print(f"\nTrain rows: {len(X_tr)} | Val rows: {len(X_va)}")

    # --- Time Variant A (reference) ---
    print("\n--- Timing Variant A (No Area) ---")
    pipe_a = create_yield_pipeline("ExtraTrees", include_area=False, random_state=42)
    t0 = time.perf_counter()
    pipe_a.fit(X_tr, y_tr)
    preds_a = pipe_a.predict(X_va)
    t_a = time.perf_counter() - t0
    r2_a = r2_score(y_va, preds_a)
    print(f"  Variant A fit+predict: {t_a:.2f}s | Temporal Val R2: {r2_a:.4f}")

    # --- Time Variant B (after fix) ---
    print("\n--- Timing Variant B (With Area) AFTER fix ---")
    pipe_b = create_yield_pipeline("ExtraTrees", include_area=True, random_state=42)
    t0 = time.perf_counter()
    pipe_b.fit(X_tr, y_tr)
    preds_b = pipe_b.predict(X_va)
    t_b = time.perf_counter() - t0
    r2_b = r2_score(y_va, preds_b)
    print(f"  Variant B fit+predict: {t_b:.2f}s | Temporal Val R2: {r2_b:.4f}")

    # --- Report ---
    speedup = BEFORE_B_SECONDS / t_b if t_b > 0 else float("inf")
    r2_delta = abs(r2_b - TARGET_R2)
    r2_ok = r2_delta <= R2_TOLERANCE

    print(f"\n{'='*60}")
    print(f"SPEED COMPARISON")
    print(f"  Variant B BEFORE fix : {BEFORE_B_SECONDS:.1f}s  (ablation single-fold estimate)")
    print(f"  Variant B AFTER  fix : {t_b:.2f}s")
    print(f"  Speedup              : {speedup:.1f}x")
    print(f"  Variant A (reference): {t_a:.2f}s")
    print(f"  B/A ratio after fix  : {t_b/t_a:.1f}x")
    print(f"\nR2 CHECK")
    print(f"  Variant B R2 (after) : {r2_b:.4f}")
    print(f"  Target R2            : {TARGET_R2:.3f}")
    print(f"  Delta                : {r2_delta:.4f} (tolerance: {R2_TOLERANCE})")
    print(f"  R2 within tolerance  : {'YES ✓' if r2_ok else 'NO ✗ — INVESTIGATE!'}")

    # --- Extrapolate remaining time ---
    # Remaining stages that need B fits:
    # - leaky_random_split_cv: 3 folds × 1 fit each = 3 fits (on 30% subsample ~ 0.3x rows)
    # - tune_yield_model B: n_iter=8 trials × n_temporal_folds(~4) + 1 refit = ~33 fits (on 50% subsample)
    # - evaluate_final_test B: 1 fit on train+val (larger dataset, ~1.3x rows)
    # - quantile B: 2 fits
    t_subsample_30 = t_b * 0.30  # rough scaling by rows (ExtraTrees fit is not perfectly linear, but close)
    t_subsample_50 = t_b * 0.50
    t_trainval = t_b * 1.3  # train+val is bigger than train

    n_leaky_fits = 3
    n_tune_fits = 8 * 4 + 1  # n_iter * n_folds + 1 refit
    n_final_fits = 1
    n_quantile_fits = 2

    t_leaky = n_leaky_fits * t_subsample_30
    t_tune = n_tune_fits * t_subsample_50 + t_b  # search on subsample + refit on full
    t_final = n_final_fits * t_trainval
    t_quant = n_quantile_fits * t_b

    total_remaining_b = t_leaky + t_tune + t_final + t_quant
    # Add Variant A tuning (cached) and other stages
    total_remaining_est = total_remaining_b * 1.3  # ~30% overhead for A, plots, export

    print(f"\nREMAINING TIME ESTIMATE (Variant B fits only)")
    print(f"  Leaky CV  ({n_leaky_fits} fits × {t_subsample_30:.1f}s):   {t_leaky:.0f}s")
    print(f"  Tuning    ({n_tune_fits} fits):                 {t_tune:.0f}s")
    print(f"  Final fit (train+val):               {t_final:.0f}s")
    print(f"  Quantile  ({n_quantile_fits} fits):                   {t_quant:.0f}s")
    print(f"  B subtotal:                          {total_remaining_b:.0f}s ({total_remaining_b/60:.1f} min)")
    print(f"  Est. total incl. overhead:           {total_remaining_est:.0f}s ({total_remaining_est/60:.1f} min)")
    print(f"{'='*60}")

    return r2_ok


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
