import logging
import weakref
from typing import Any, Dict, Optional, Tuple
import matplotlib.cm as cm
import numpy as np

logger = logging.getLogger("ml.disease_detection.gradcam")

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False


def _is_4d(layer: Any) -> bool:
    """True if the layer outputs a 4D feature map. Keras 3 layers have no `output_shape`."""
    try:
        shape = layer.output.shape
    except Exception:
        shape = getattr(layer, "output_shape", None)
    return shape is not None and len(shape) == 4


def find_target_conv_layer(model: Any) -> Tuple[Any, str]:
    """Inspect model and find the deepest suitable 4D convolutional activation layer,
    supporting both flat models and nested backbone submodels.
    """
    if not HAS_TF:
        raise ImportError("TensorFlow required for Grad-CAM layer resolution.")

    # 1. Check if model has a nested backbone submodel (e.g. mobilenetv2, efficientnetb0, resnet50)
    for layer in reversed(model.layers):
        if hasattr(layer, "layers") and len(layer.layers) > 5:
            # Nested submodel
            submodel = layer
            for sublayer in reversed(submodel.layers):
                name = sublayer.name.lower()
                if _is_4d(sublayer) and ("conv" in name or "top_activation" in name or "out_relu" in name):
                    return submodel, sublayer.name

    # 2. Check flat model layers
    for layer in reversed(model.layers):
        if _is_4d(layer):
            return model, layer.name

    raise ValueError(f"Could not automatically locate a 4D convolutional feature map layer in model: {model.name}")


def _linear_head(layer: Any, x: Any) -> Any:
    """Apply the last layer without its softmax.

    The gradient of a softmax output is p * (1 - p), which is exactly 0 for a confident
    prediction (p = 1.0) and would leave the heatmap blank; the gradient of the logit is not.
    """
    if not isinstance(layer, tf.keras.layers.Dense) or layer.get_config().get("activation") != "softmax":
        return layer(x)
    logits = tf.keras.layers.Dense(layer.units, use_bias=layer.use_bias, dtype="float32", name="logits")
    out = logits(x)
    logits.set_weights(layer.get_weights())
    return out


def build_logits_model(model: Any) -> Any:
    """The same network, returning raw class scores instead of softmax probabilities."""
    last = model.layers[-1]
    return tf.keras.models.Model(inputs=model.inputs[0], outputs=_linear_head(last, last.input))


def _build_grad_fn(model: Any, conv_layer_name: Optional[str]) -> Any:
    """Compile fn(images, class_idx) -> (conv feature map, d logit / d feature map)."""
    submodel, found_layer_name = find_target_conv_layer(model)
    layer_name = conv_layer_name or found_layer_name
    layers = [l for l in model.layers if not isinstance(l, tf.keras.layers.InputLayer)]

    if submodel is not model:
        # Nested submodel architecture (e.g. transfer learning backbone)
        sub_extractor = tf.keras.models.Model(
            inputs=submodel.inputs,
            outputs=[submodel.get_layer(layer_name).output, submodel.output],
        )
        split = next(i for i, l in enumerate(layers) if l is submodel)
        x = model.inputs[0]
        for layer in layers[:split]:
            x = layer(x)
        conv_out, x = sub_extractor(x)
        head = layers[split + 1:]
        for layer in head[:-1]:
            x = layer(x)
        scores = _linear_head(head[-1], x) if head else x
    else:
        # Flat model architecture
        conv_out = model.get_layer(layer_name).output
        scores = _linear_head(layers[-1], layers[-1].input)

    grad_model = tf.keras.models.Model(inputs=model.inputs[0], outputs=[conv_out, scores])

    @tf.function(reduce_retracing=True)
    def grad_fn(images: Any, class_idx: Any) -> Tuple[Any, Any]:
        with tf.GradientTape() as tape:
            # training=False is required: Keras 3 augmentation layers default to training=True
            # and would explain a randomly flipped/rotated copy of the photo.
            conv_outputs, class_scores = grad_model(images, training=False)
            score = tf.gather(class_scores, class_idx, axis=1)
        return tf.cast(conv_outputs, tf.float32), tf.cast(tape.gradient(score, conv_outputs), tf.float32)

    return grad_fn


# Building and tracing the gradient graph takes seconds, so do it once per model.
_grad_fns: "weakref.WeakKeyDictionary[Any, Dict[Optional[str], Any]]" = weakref.WeakKeyDictionary()


def generate_gradcam_heatmap(
    model: Any,
    img_array: np.ndarray,
    target_class_idx: Optional[int] = None,
    conv_layer_name: Optional[str] = None,
) -> np.ndarray:
    """Generate Grad-CAM activation heatmap for an input image (224, 224, 3) in [0, 255].

    Returns:
        2D float32 numpy array with shape (224, 224) normalized to [0, 1].
    """
    if not HAS_TF:
        raise ImportError("TensorFlow required to compute Grad-CAM heatmaps.")

    img_tensor = np.expand_dims(img_array, axis=0) if img_array.ndim == 3 else img_array
    img_tensor = tf.convert_to_tensor(img_tensor, dtype=tf.float32)
    if target_class_idx is None:
        target_class_idx = int(np.argmax(model(img_tensor, training=False)[0]))

    per_model = _grad_fns.setdefault(model, {})
    if conv_layer_name not in per_model:
        per_model[conv_layer_name] = _build_grad_fn(model, conv_layer_name)
    conv_outputs, grads = per_model[conv_layer_name](img_tensor, tf.constant(target_class_idx, tf.int32))

    # Global average pooling of gradients gives feature map importance weights
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight the channels by gradient importance
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # ReLU on weighted map
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    heatmap_np = heatmap.numpy()

    # Resize heatmap to match image spatial resolution (224, 224)
    heatmap_resized = tf.image.resize(
        heatmap_np[..., np.newaxis],
        (img_array.shape[0] if img_array.ndim == 3 else img_array.shape[1],
         img_array.shape[1] if img_array.ndim == 3 else img_array.shape[2]),
    ).numpy().squeeze()

    return np.clip(heatmap_resized, 0.0, 1.0)


def overlay_gradcam_on_image(
    img_array: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: str = "jet",
) -> np.ndarray:
    """Blend Grad-CAM heatmap over original RGB leaf image.

    Args:
        img_array: RGB image array shape (H, W, 3), range [0, 255].
        heatmap: 2D heatmap shape (H, W), range [0, 1].
        alpha: Blend factor for overlay.
        colormap: Matplotlib colormap name.

    Returns:
        Blended RGB uint8 image array shape (H, W, 3).
    """
    try:
        import matplotlib as mpl
        cmap = mpl.colormaps[colormap]
    except (AttributeError, KeyError):
        cmap = cm.get_cmap(colormap)
    colored_heatmap = cmap(heatmap)  # (H, W, 4) in [0, 1]
    colored_heatmap = (colored_heatmap[:, :, :3] * 255).astype(np.float32)

    base_img = img_array.astype(np.float32)
    overlay = (1.0 - alpha) * base_img + alpha * colored_heatmap
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return overlay
