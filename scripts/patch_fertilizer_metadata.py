"""Add `artifact_version` and `library_versions` to the fertilizer metadata.json.

The training export stores library versions under `libraries` and has no version string, so the app
showed "unknown". Only metadata.json is edited: the model file is hashed before and after, and the
training-time `libraries` record is kept. Safe to run again.

Run from anywhere:  python scripts/patch_fertilizer_metadata.py [--version 1.0.0]
"""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["scikit-learn", "joblib", "numpy", "pandas", "scipy", "xgboost", "catboost", "optuna"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def installed_versions() -> dict:
    found = {"python": platform.python_version(), "platform": platform.platform()}
    for package in PACKAGES:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            pass
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts" / "fertilizer_recommendation")
    parser.add_argument("--version", default="1.0.0", help="Model version string (default: 1.0.0)")
    args = parser.parse_args()

    meta_path = args.artifacts_dir / "metadata.json"
    model_path = args.artifacts_dir / "fertilizer_model.joblib"
    model_hash = sha256(model_path)

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    added = {"artifact_version": args.version, "library_versions": installed_versions()}
    added = {key: value for key, value in added.items() if key not in metadata}  # never replace a real record
    if not added:
        print(f"Nothing to add: {meta_path} already has both keys.")
        return
    metadata.update(added)

    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(tmp, meta_path)

    if sha256(model_path) != model_hash:
        raise SystemExit("The model file changed while patching; check the artifact folder.")
    print(f"Wrote to {meta_path}:\n{json.dumps(added, indent=2)}")
    print(f"Model unchanged (sha256 {model_hash[:16]}...)")

    trained_with, installed = metadata.get("libraries", {}), metadata["library_versions"]
    for name in PACKAGES:
        if name in trained_with and trained_with[name] != installed.get(name):
            print(f"NOTE {name}: trained with {trained_with[name]}, installed {installed.get(name)}")


if __name__ == "__main__":
    main()
