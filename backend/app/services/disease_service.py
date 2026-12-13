import base64
import io
import logging
from typing import Any, Dict, Optional

from PIL import Image, ImageOps

from app.config import settings
from app.errors import AppException, FileTooLargeException, UnsupportedMediaTypeException
from app.registry import get_registry
from app.services.common import require_model
from ml.disease_detection.src.validity import OK, REJECTED, UNCERTAIN, check_quality, image_signals, judge_prediction

logger = logging.getLogger("backend.disease")

# Pillow format names. MPO is the multi-picture JPEG many phone cameras write.
ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP"}
MAX_SIDE = 8192
OVERLAY_MAX_SIDE = 640

NOTE = (
    "Trained on laboratory photos of single leaves on plain backgrounds (PlantVillage). "
    "Accuracy on field photos with shadows, soil or several leaves can be much lower."
)

# reason code -> message for people. Rejected reasons first, then uncertain ones.
MESSAGES = {
    "image_too_small": "This image is too small to examine. Use a photo at least {min_side} pixels on each side.",
    "image_too_dark": "This photo is almost completely black. Take it again in daylight.",
    "image_too_bright": "This photo is almost completely white. Take it again with less direct light.",
    "image_too_uniform": "This image is almost a single colour, so there is no leaf to examine.",
    "image_too_blurry": "This photo is too blurry to examine. Hold the camera still and tap the leaf to focus.",
    "image_too_noisy": "This image looks like noise or a fine texture rather than one leaf.",
    "not_leaf_like": "This doesn't look like a plant leaf, so no disease was suggested.",
    "low_confidence": "The model is not sure which disease this is.",
    "unfamiliar_image": "This photo looks different from the leaf photos the model learned from, so the result may be wrong.",
    "few_leaf_colours": "There is very little green in this photo, so it may not show a leaf clearly.",
}


def validate_and_process_image(file_bytes: bytes, max_mb: int) -> Image.Image:
    """Check the real image content (not the filename or client MIME type) and return an RGB image."""
    if len(file_bytes) > max_mb * 1024 * 1024:
        raise FileTooLargeException(max_mb=max_mb)
    if not file_bytes:
        raise AppException(code="empty_file", message="The uploaded file is empty.", status_code=400)

    try:
        probe = Image.open(io.BytesIO(file_bytes))
        image_format = (probe.format or "").upper()
        probe.verify()
    except Exception:
        raise UnsupportedMediaTypeException("The file is not a valid image. Upload a JPEG, PNG or WEBP photo.")

    if image_format not in ALLOWED_FORMATS:
        raise UnsupportedMediaTypeException(
            f"Image format '{image_format or 'unknown'}' is not supported. Upload a JPEG, PNG or WEBP photo."
        )

    img = Image.open(io.BytesIO(file_bytes))  # verify() leaves the image unusable; reopen
    width, height = img.size
    if max(width, height) > MAX_SIDE:  # small photos are answered with status "rejected" instead
        raise AppException(
            code="invalid_dimensions",
            message=f"Image is {width}x{height} pixels; each side can be at most {MAX_SIDE}.",
            status_code=400,
        )

    try:
        img = ImageOps.exif_transpose(img)  # phone photos store rotation in EXIF
        img.load()
    except Exception:
        raise UnsupportedMediaTypeException("The image data is damaged and could not be decoded.")
    return img.convert("RGB")


def _rounded(signals: Dict[str, float]) -> Dict[str, float]:
    return {k: round(v, 3) for k, v in signals.items()}


def _overlay_png(gradcam_b64: str, size: tuple) -> str:
    """Resize the 224x224 Grad-CAM overlay back to the photo's aspect ratio and encode as PNG,
    so it lines up with the original image when both are shown with object-contain."""
    overlay = Image.open(io.BytesIO(base64.b64decode(gradcam_b64))).convert("RGB")
    w, h = size
    scale = min(1.0, OVERLAY_MAX_SIDE / max(w, h))
    target = (max(1, round(w * scale)), max(1, round(h * scale)))
    overlay = overlay.resize(target, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    overlay.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _rejected(reason: str, threshold: float) -> Dict[str, Any]:
    """No disease name, confidence or heat map: there is nothing meaningful to show."""
    return {
        "status": REJECTED,
        "reason": reason,
        "message": MESSAGES[reason].format(min_side=settings.DISEASE_VALIDITY.min_side_px),
        "predicted_crop": None,
        "predicted_disease": None,
        "predicted_class": None,
        "confidence": None,
        "uncertain": False,
        "uncertainty_threshold": threshold,
        "calibrated": False,
        "top_predictions": [],
        "gradcam_base64": None,
        "note": NOTE,
    }


def predict_plant_disease(file_bytes: bytes, return_gradcam: bool = True, top_k: int = 3) -> Dict[str, Any]:
    # Client errors (bad file) are reported before server state (model missing).
    img = validate_and_process_image(file_bytes, max_mb=settings.MAX_UPLOAD_MB)
    info = require_model("disease_detection")
    registry, predictor, limits = get_registry(), info.predictor, settings.DISEASE_VALIDITY
    threshold = float(predictor.uncertainty_threshold)

    pixels = predictor.preprocess_image(img)
    image = image_signals(pixels, img.size)
    reason = check_quality(image, limits)
    if reason:
        logger.info("Photo rejected: %s %s", reason, _rounded(image))
        return _rejected(reason, threshold)

    try:
        with registry.disease_lock:
            raw = predictor.predict(pixels, top_k=top_k, return_gradcam=False)
            leaf_probability: Optional[float] = registry.leaf_gate.leaf_probability(img) if registry.leaf_gate else None
            status, reason = judge_prediction(image, raw["signals"], threshold, limits, leaf_probability)
            if return_gradcam and status != REJECTED:
                raw["gradcam_base64"] = predictor.explain(pixels, raw["top_predictions"][0]["class_index"])
    except Exception:
        logger.exception("Disease inference failed")
        raise AppException(code="inference_error", message="The disease model could not process this image.", status_code=500)

    if status != OK:
        logger.info("Photo %s: %s %s %s leaf_probability=%s", status, reason, _rounded(image),
                    _rounded(raw["signals"]), leaf_probability)
    if status == REJECTED:
        return _rejected(reason, threshold)

    gradcam = None
    if return_gradcam and raw.get("gradcam_base64"):
        try:
            gradcam = _overlay_png(raw["gradcam_base64"], img.size)
        except Exception:
            logger.exception("Could not re-encode Grad-CAM overlay")

    top = [
        {
            "class_index": int(p["class_index"]),
            "class_label": p["class_label"],
            "crop_name": p["crop_name"],
            "disease_name": p["disease_name"],
            "confidence": round(float(p["confidence"]), 4),
            "percentage": f"{float(p['confidence']) * 100:.1f}%",
        }
        for p in raw.get("top_predictions", [])
    ]
    return {
        "status": status,
        "reason": reason,
        "message": MESSAGES[reason] if reason else None,
        "predicted_crop": raw["predicted_crop"],
        "predicted_disease": raw["predicted_disease"],
        "predicted_class": raw["predicted_class"],
        "confidence": round(float(raw["confidence"]), 4),
        "uncertain": status == UNCERTAIN,
        "uncertainty_threshold": threshold,
        "calibrated": bool(raw.get("calibrated", False)),
        "top_predictions": top,
        "gradcam_base64": gradcam,
        "note": NOTE,
    }
