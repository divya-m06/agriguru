import base64
import io
import logging
from typing import Any, Dict

from PIL import Image, ImageOps

from app.config import settings
from app.errors import AppException, FileTooLargeException, UnsupportedMediaTypeException
from app.registry import get_registry
from app.services.common import require_model

logger = logging.getLogger("backend.disease")

# Pillow format names. MPO is the multi-picture JPEG many phone cameras write.
ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP"}
MIN_SIDE, MAX_SIDE = 32, 8192
OVERLAY_MAX_SIDE = 640

NOTE = (
    "Trained on laboratory photos of single leaves on plain backgrounds (PlantVillage). "
    "Accuracy on field photos with shadows, soil or several leaves can be much lower."
)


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
    if min(width, height) < MIN_SIDE or max(width, height) > MAX_SIDE:
        raise AppException(
            code="invalid_dimensions",
            message=f"Image is {width}x{height} pixels; each side must be between {MIN_SIDE} and {MAX_SIDE}.",
            status_code=400,
        )

    try:
        img = ImageOps.exif_transpose(img)  # phone photos store rotation in EXIF
        img.load()
    except Exception:
        raise UnsupportedMediaTypeException("The image data is damaged and could not be decoded.")
    return img.convert("RGB")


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


def predict_plant_disease(file_bytes: bytes, return_gradcam: bool = True, top_k: int = 3) -> Dict[str, Any]:
    # Client errors (bad file) are reported before server state (model missing).
    img = validate_and_process_image(file_bytes, max_mb=settings.MAX_UPLOAD_MB)
    info = require_model("disease_detection")

    try:
        with get_registry().disease_lock:
            raw = info.predictor.predict(img, top_k=top_k, return_gradcam=return_gradcam)
    except Exception:
        logger.exception("Disease inference failed")
        raise AppException(code="inference_error", message="The disease model could not process this image.", status_code=500)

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
        "predicted_crop": raw["predicted_crop"],
        "predicted_disease": raw["predicted_disease"],
        "predicted_class": raw["predicted_class"],
        "confidence": round(float(raw["confidence"]), 4),
        "uncertain": bool(raw["uncertain"]),
        "uncertainty_threshold": float(raw.get("uncertainty_threshold", 0.65)),
        "calibrated": bool(raw.get("calibrated", False)),
        "top_predictions": top,
        "gradcam_base64": gradcam,
        "note": NOTE,
    }
