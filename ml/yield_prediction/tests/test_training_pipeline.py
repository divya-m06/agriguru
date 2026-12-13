"""Regression tests for the stages that made the full training run take hours."""
import numpy as np
import pandas as pd

from ml.common.metrics import calculate_per_crop_metrics
from ml.yield_prediction.src.evaluate import run_leaky_random_split_cv, tune_yield_model
from ml.yield_prediction.src.features import YieldFeatureTransformer
from ml.yield_prediction.src.models import create_yield_pipeline
from ml.yield_prediction.train import compute_code_hash


def make_frame(n: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "Area": rng.choice(["India", "Brazil", "Kenya", "France"], n),
        "Item": rng.choice(["Maize", "Wheat", "Potatoes"], n),
        "Year": np.sort(rng.integers(1990, 2009, n)),
        "average_rain_fall_mm_per_year": rng.uniform(100, 3000, n),
        "pesticides_tonnes": rng.uniform(0, 1e5, n),
        "avg_temp": rng.uniform(2, 30, n),
        "hg/ha_yield": rng.integers(1000, 300000, n),  # integers, like the real target
    })


def test_area_is_encoded_as_one_column_for_integer_targets():
    """TargetEncoder(target_type="auto") treats integer yields as classes: one column per distinct yield."""
    df = make_frame()
    X, y = df.drop(columns="hg/ha_yield"), df["hg/ha_yield"].to_numpy()
    with_area = YieldFeatureTransformer(include_area=True).fit(X, y).transform(X)
    without_area = YieldFeatureTransformer(include_area=False).fit(X, y).transform(X)
    assert with_area.shape[1] == without_area.shape[1] + 1


def test_leaky_cv_stage_completes_and_is_cached(tmp_path):
    df = make_frame()
    pipe = create_yield_pipeline("ExtraTrees", include_area=True)
    kwargs = dict(n_splits=5, cache_dir=tmp_path, model_name="ExtraTrees", code_hash="abc")
    first = run_leaky_random_split_cv(pipe, df, **kwargs)
    assert first["n_rows"] == 500 and first["n_splits"] == 5
    assert run_leaky_random_split_cv(pipe, df, **kwargs) == first


def test_tuning_cache_depends_on_number_of_trials(tmp_path):
    df = make_frame(400)
    for n_iter in (1, 2):
        tune_yield_model("ExtraTrees", df, include_area=True, n_iter=n_iter, cache_dir=tmp_path, code_hash="abc")
    assert len(list(tmp_path.glob("tuning_*.json"))) == 2


def test_cache_key_changes_with_source_and_data(tmp_path):
    model_dir = tmp_path / "model"
    (model_dir / "src").mkdir(parents=True)
    source, data = model_dir / "src" / "features.py", tmp_path / "data.csv"
    source.write_text("a = 1")
    data.write_text("1")
    keys = [compute_code_hash(model_dir, data)]
    source.write_text("a = 2")
    keys.append(compute_code_hash(model_dir, data))
    data.write_text("2")
    keys.append(compute_code_hash(model_dir, data))
    assert len(set(keys)) == 3


def test_per_crop_metrics_are_returned():
    result = calculate_per_crop_metrics([1.0, 2.0, 3.0, 5.0], [1.0, 2.5, 3.0, 4.0], ["Maize", "Maize", "Wheat", "Wheat"])
    assert set(result) == {"Maize", "Wheat"} and result["Maize"]["sample_count"] == 2
