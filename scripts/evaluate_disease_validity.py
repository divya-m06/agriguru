"""Run the disease endpoint's real logic over a labelled image folder and report accept/reject rates.

Expected layout (git-ignored): reports/disease_detection/ood_eval/images/<group>/<image>
Groups starting with "leaf" hold leaves; every other group holds images that should not get a confident diagnosis.
Within each group, images are alternately assigned to a tuning half and a held-out half.

Run:  python scripts/evaluate_disease_validity.py [--tag clip] [--max-seconds 150]
Set LEAF_GATE=clip in the environment to include the optional gate. Run again to continue an unfinished run.
"""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pandas as pd  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "reports" / "disease_detection" / "ood_eval")
    parser.add_argument("--tag", default="default", help="Name of the results file: results_<tag>.csv")
    parser.add_argument("--max-seconds", type=float, default=150)
    args = parser.parse_args()
    start = time.time()

    files = sorted(p for p in (args.data / "images").rglob("*") if p.is_file())
    out = args.data / f"results_{args.tag}.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["group"], r["name"]) for r in rows}
    todo = [p for p in files if (p.parent.name, p.name) not in done]

    if todo:
        from app.registry import get_registry
        from app.services.disease_service import predict_plant_disease

        registry = get_registry()
        info = registry.models["disease_detection"]
        info.predictor, info.is_loaded = registry._load_disease(info.artifact_path), True
        if registry.leaf_gate_error:
            raise SystemExit(f"Leaf gate failed to load: {registry.leaf_gate_error}")
        for path in todo:
            if time.time() - start > args.max_seconds:
                break
            r = predict_plant_disease(path.read_bytes(), return_gradcam=False)
            rows.append({"group": path.parent.name, "name": path.name, **{
                k: r[k] for k in ("status", "reason", "predicted_class", "confidence")}})
        pd.DataFrame(rows).to_csv(out, index=False)
        if len(rows) < len(files):
            print(f"{len(rows)}/{len(files)} done; run again to continue.")
            return

    df = pd.DataFrame(rows).sort_values(["group", "name"])
    df["half"] = (df.groupby("group").cumcount() % 2).map({0: "tuning", 1: "held-out"})
    for name, part in [("ALL", df), *df.groupby("half")]:
        table = pd.crosstab(part["group"], part["status"]).reindex(columns=["ok", "uncertain", "rejected"], fill_value=0)
        table.insert(0, "n", table.sum(axis=1))
        for status in ("ok", "rejected"):
            table[f"{status} %"] = (100 * table[status] / table["n"]).round(1)
        print(f"\n== {name}\n{table.to_string()}")
    print("\nReasons\n" + pd.crosstab(df["group"], df["reason"]).to_string())


if __name__ == "__main__":
    main()
