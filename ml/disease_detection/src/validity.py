"""Is this photo a usable picture of a plant leaf?

The classifier always answers with one of its 38 leaf classes, however unsuitable the photo is, so
its own confidence cannot be trusted on its own. This module measures the photo and the raw model
scores and turns them into ok / uncertain / rejected plus a reason code. It contains no thresholds:
they are passed in (backend: `DiseaseValidity` in app/config.py). See docs/DISEASE_VALIDITY.md.
"""
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

OK, UNCERTAIN, REJECTED = "ok", "uncertain", "rejected"


def image_signals(rgb: np.ndarray, original_size: Tuple[int, int]) -> Dict[str, float]:
    """Cheap measurements of the photo at model input size (H, W, 3), values 0-255."""
    rgb = np.asarray(rgb, dtype=np.float32)
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    laplacian = 4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    variance = float(gray.var())
    neighbour_diff = float((np.diff(gray, axis=0) ** 2).mean() + (np.diff(gray, axis=1) ** 2).mean())

    hsv = np.asarray(Image.fromarray(rgb.astype(np.uint8)).convert("HSV"), dtype=np.float32)
    hue, saturation, value = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    coloured = (saturation >= 0.15) & (value >= 0.12)
    return {
        "short_side": float(min(original_size)),
        "contrast": float(rgb.reshape(-1, 3).std(axis=0).mean()),
        "dark_fraction": float((gray < 16).mean()),
        "bright_fraction": float((gray > 240).mean()),
        "sharpness": float(laplacian.var()),
        # Correlation of neighbouring pixels: near 1 in photos, near 0 in random noise.
        "smoothness": 1.0 - neighbour_diff / (4 * variance) if variance > 1e-6 else 1.0,
        "green_fraction": float((coloured & (hue >= 60) & (hue <= 170)).mean()),
        # Yellow and brown are reported but not used to judge: soil, skin, wood and food share them.
        "yellow_brown_fraction": float((coloured & (hue >= 15) & (hue < 60)).mean()),
    }


def confidence_signals(logits: np.ndarray, temperature: float = 1.0) -> Dict[str, float]:
    """Confidence measures from the raw class scores of one image."""
    z = np.asarray(logits, dtype=np.float64) / max(1e-3, temperature)
    peak = z.max()
    energy = float(peak + np.log(np.exp(z - peak).sum()))
    probs = np.exp(z - energy)
    second, first = np.sort(probs)[-2:]
    return {
        "max_probability": float(first),
        "margin": float(first - second),
        "entropy": float(-(probs * np.log(probs + 1e-12)).sum()),
        # Total evidence for any known class (log-sum-exp, the negated "energy score"): higher = more familiar.
        "energy": energy,
    }


def check_quality(s: Dict[str, float], t: Any) -> Optional[str]:
    """Layer 1. Reason code when the photo is unusable, whatever it shows; otherwise None."""
    if s["short_side"] < t.min_side_px:
        return "image_too_small"
    if s["dark_fraction"] > t.max_dark_fraction:
        return "image_too_dark"
    if s["bright_fraction"] > t.max_bright_fraction:
        return "image_too_bright"
    if s["contrast"] < t.min_contrast:
        return "image_too_uniform"
    if s["sharpness"] < t.min_sharpness:
        return "image_too_blurry"
    if s["smoothness"] < t.min_smoothness:
        return "image_too_noisy"
    return None


def judge_prediction(
    image: Dict[str, float],
    confidence: Dict[str, float],
    uncertainty_threshold: float,
    t: Any,
    leaf_probability: Optional[float] = None,
) -> Tuple[str, Optional[str]]:
    """Layers 2-4. Returns (status, reason code).

    Little green alone never rejects a photo (diseased leaves can be brown); it only does so when the
    model evidence is not strong either. If the optional leaf gate has recognised a leaf, colour and
    evidence can still make the result uncertain but no longer reject it.
    """
    few_green = image["green_fraction"] < t.min_green_fraction
    if leaf_probability is not None:
        if leaf_probability < t.min_leaf_probability:
            return REJECTED, "not_leaf_like"
    elif confidence["energy"] < t.reject_below_energy or (
        few_green and confidence["energy"] < t.reject_below_energy_if_not_green
    ):
        return REJECTED, "not_leaf_like"

    if (
        confidence["max_probability"] < uncertainty_threshold
        or confidence["margin"] < t.min_margin
        or confidence["entropy"] > t.max_entropy
    ):
        return UNCERTAIN, "low_confidence"
    if confidence["energy"] < t.uncertain_below_energy:
        return UNCERTAIN, "unfamiliar_image"
    if few_green:
        return UNCERTAIN, "few_leaf_colours"
    return OK, None
