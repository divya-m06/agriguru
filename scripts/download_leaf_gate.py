"""Download the optional CLIP leaf gate (about 156 MB, MIT licence) to artifacts/clip_leaf_gate/.

Run from anywhere:  python scripts/download_leaf_gate.py
Then set LEAF_GATE=clip in .env and restart the backend.
"""
import hashlib
from pathlib import Path
from urllib.request import urlopen

TARGET = Path(__file__).resolve().parents[1] / "artifacts" / "clip_leaf_gate"
BASE = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
FILES = {  # remote path -> sha256
    "onnx/model_quantized.onnx": "0898a3facfdb27f0a041e57649b4989cfd094e4a0040d6ae75ed69917dfc7328",
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    for remote, expected in FILES.items():
        path = TARGET / Path(remote).name
        if path.exists() and sha256(path) == expected:
            print(f"{path.name}: already present")
            continue
        print(f"{path.name}: downloading...")
        partial = path.with_name(path.name + ".part")
        with urlopen(BASE + remote, timeout=60) as response, open(partial, "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
        if sha256(partial) != expected:
            partial.unlink()
            raise SystemExit(f"{path.name}: checksum mismatch, file discarded. Try again.")
        partial.replace(path)
    print(f"Ready in {TARGET}. Set LEAF_GATE=clip in .env and restart the backend.")


if __name__ == "__main__":
    main()
