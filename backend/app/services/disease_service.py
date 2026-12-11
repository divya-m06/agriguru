import io
import base64
import logging
from typing import Any, Dict, Optional
from PIL import Image, ImageOps, UnidentifiedImageError
from app.config import settings
from app.registry import get_registry
from app.errors import (
    ModelUnavailableException,
    FileTooLargeException,
    UnsupportedMediaTypeException,
    AppException,
)

logger = logging.getLogger("backend.disease")


def validate_and_process_image(file_bytes: bytes, max_mb: int = 8) -> Image.Image:
    """Verify image content with Pillow, enforce size limits, and apply EXIF orientation."""
    # 1. Size check
    max_bytes = max_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise FileTooLargeException(max_mb=max_mb)

    if len(file_bytes) == 0:
        raise AppException(code="empty_file", message="Uploaded file is empty.", status_code=400)

    # 2. Inspect real image content with Pillow
    try:
        pil_img = Image.open(io.BytesIO(file_bytes))
        pil_img.verify()
    except Exception as e:
        raise UnsupportedMediaTypeException(f"Invalid image file: {e}. Supported formats: JPEG, PNG, WEBP.")

    # Re-open after verify() closes the file descriptor
    pil_img = Image.open(io.BytesIO(file_bytes))
    image_format = (pil_img.format or "").upper()
    if image_format not in ["JPEG", "JPG", "PNG", "WEBP"]:
        raise UnsupportedMediaTypeException(
            f"Image format '{image_format}' is not supported. Supported formats: JPEG, PNG, WEBP."
        )

    # 3. Dimension checks
    width, height = pil_img.size
    if width < 16 or height < 16:
        raise AppException(
            code="invalid_dimensions",
            message=f"Image resolution {width}x{height} is too small. Minimum resolution is 16x16.",
            status_code=400,
        )
    if width > 8192 or height > 8192:
        raise AppException(
            code="invalid_dimensions",
            message=f"Image resolution {width}x{height} exceeds maximum allowed boundary of 8192x8192.",
            status_code=400,
        )

    # 4. Apply EXIF orientation and convert to RGB
    try:
        pil_img = ImageOps.exif_transpose(pil_img)
    except Exception:
        pass

    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    return pil_img


def predict_plant_disease(
    file_bytes: bytes,
    return_gradcam: bool = True,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Execute plant disease inference with Grad-CAM and uncertainty calibration."""
    registry = get_registry()
    model_info = registry.get_model("disease_detection")
    if not model_info or not model_info.is_loaded or model_info.predictor is None:
        logger.info("disease_detection not loaded, attempting on-demand reload...")
        try:
            registry._load_disease_detection()
            model_info = registry.get_model("disease_detection")
        except Exception as reload_err:
            logger.warning("On-demand reload of disease_detection failed: %s", reload_err)

    if not model_info or not model_info.is_loaded or model_info.predictor is None:
        raise ModelUnavailableException("disease_detection", model_info.error if model_info else "Not registered")

    # Validate and process image
    pil_img = validate_and_process_image(file_bytes, max_mb=settings.MAX_UPLOAD_MB)

    predictor = model_info.predictor
    try:
        raw_res = predictor.predict(pil_img, top_k=top_k, return_gradcam=return_gradcam)
    except Exception as e:
        logger.exception("Disease prediction runtime error: %s", e)
        raise AppException(code="inference_error", message=f"Disease prediction failed: {e}", status_code=500)

    # Format top predictions with clean percentage string
    formatted_predictions = []
    for item in raw_res.get("top_predictions", []):
        conf = float(item["confidence"])
        formatted_predictions.append({
            "class_index": item["class_index"],
            "class_label": item["class_label"],
            "crop_name": item["crop_name"],
            "disease_name": item["disease_name"],
            "confidence": round(conf, 4),
            "percentage": f"{conf * 100:.1f}%",
        })

    # Ensure Grad-CAM is PNG without data: prefix
    gradcam_b64 = raw_res.get("gradcam_base64")
    if return_gradcam and gradcam_b64:
        # If it was saved as JPEG in the inference wrapper, re-encode as PNG for crisp overlay
        try:
            raw_img_data = base64.b64decode(gradcam_b64)
            overlay_pil = Image.open(io.BytesIO(raw_img_data))
            buf = io.BytesIO()
            overlay_pil.save(buf, format="PNG")
            gradcam_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception:
            pass

    return {
        "predicted_crop": raw_res["predicted_crop"],
        "predicted_disease": raw_res["predicted_disease"],
        "predicted_class": raw_res["predicted_class"],
        "confidence": round(float(raw_res["confidence"]), 4),
        "uncertain": bool(raw_res["uncertain"]),
        "top_predictions": formatted_predictions,
        "gradcam_base64": gradcam_b64,
        "note": (
            "Trained on laboratory single-leaf images against uniform backgrounds. "
            "Accuracy on real field photos with complex shadows or multiple leaves may differ."
        ),
    }
