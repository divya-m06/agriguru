"""Optional zero-shot "is this a leaf?" gate using CLIP ViT-B/32 (ONNX, CPU). Off by default.

Needs requirements-optional.txt and the files fetched by scripts/download_leaf_gate.py.
"""
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

LEAF_PROMPTS = [
    "a photo of a plant leaf",
    "a close-up photo of a single leaf",
    "a photo of a diseased plant leaf with spots",
    "a photo of a green crop leaf",
    "a leaf on a plain background",
]
OTHER_PROMPTS = [
    "a photo of a person",
    "a photo of an animal",
    "a photo of a building or street",
    "a photo of food",
    "a photo of a vehicle",
    "a photo of furniture or a room",
    "a photo of a landscape with sky",
    "a photo of a flower",
    "a photo of a lawn or grass",
    "a photo of bare soil",
    "a screenshot of text or a document",
    "a plain colored background",
    "random noise or an abstract pattern",
    "a photo of an object",
]
SIDE = 224
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
LOGIT_SCALE = 100.0  # CLIP's trained temperature


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class ClipLeafGate:
    def __init__(self, model_dir: Path | str, threads: int = 4):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(model_dir / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
        )
        tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._any_text = np.array([tokenizer.encode("a").ids], dtype=np.int64)
        blank = np.zeros((1, 3, SIDE, SIDE), dtype=np.float32)

        def embed(prompts: List[str]) -> np.ndarray:
            rows = [self._run("text_embeds", np.array([tokenizer.encode(p).ids], dtype=np.int64), blank) for p in prompts]
            return _unit(np.concatenate(rows))

        self._prompts = np.concatenate([embed(LEAF_PROMPTS), embed(OTHER_PROMPTS)])

    def _run(self, output: str, ids: np.ndarray, pixels: np.ndarray) -> np.ndarray:
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "pixel_values": pixels}
        return self._session.run([output], feed)[0]

    @staticmethod
    def _preprocess(image: Image.Image) -> np.ndarray:
        image = image.convert("RGB")
        scale = SIDE / min(image.size)
        w, h = (max(SIDE, round(side * scale)) for side in image.size)
        image = image.resize((w, h), Image.Resampling.BICUBIC)
        left, top = (w - SIDE) // 2, (h - SIDE) // 2
        pixels = np.asarray(image.crop((left, top, left + SIDE, top + SIDE)), dtype=np.float32) / 255
        return ((pixels - MEAN) / STD).transpose(2, 0, 1)[None]

    def leaf_probability(self, image: Image.Image) -> float:
        """Share of the zero-shot probability that goes to the leaf prompts."""
        embedding = _unit(self._run("image_embeds", self._any_text, self._preprocess(image)))[0]
        scores = LOGIT_SCALE * (self._prompts @ embedding)
        probs = np.exp(scores - scores.max())
        return float(probs[: len(LEAF_PROMPTS)].sum() / probs.sum())
