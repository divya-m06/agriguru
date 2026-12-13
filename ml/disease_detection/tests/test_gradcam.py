"""Grad-CAM behaviour on a small nested model: no artifact or download needed."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from ml.disease_detection.src.gradcam import find_target_conv_layer, generate_gradcam_heatmap  # noqa: E402

SIZE = 64


@pytest.fixture(scope="module")
def saturated_model():
    """Augmentation -> nested conv backbone -> softmax head, like the production model.

    The single conv filter passes brightness through, and the huge head weight makes softmax return exactly 1.0.
    """
    L = tf.keras.layers
    inp = L.Input((SIZE, SIZE, 3))
    x = inp
    for i in range(3):
        x = L.AveragePooling2D(2, name=f"pool{i}")(x)
    x = L.Conv2D(1, 1, use_bias=False, kernel_initializer="ones", name="top_conv")(x)
    x = L.Activation("relu", name="top_activation")(x)
    x = L.Activation("linear", name="tail")(x)
    backbone = tf.keras.Model(inp, x, name="backbone")

    img = L.Input((SIZE, SIZE, 3))
    y = tf.keras.Sequential([L.RandomFlip("horizontal_and_vertical")], name="data_augmentation")(img)
    y = L.GlobalAveragePooling2D()(backbone(y))
    out = L.Dense(2, activation="softmax", name="predictions")(y)
    model = tf.keras.Model(img, out)
    model.get_layer("predictions").set_weights([np.array([[10.0, -10.0]]), np.zeros(2)])
    return model


def bright_corner() -> np.ndarray:
    img = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    img[:16, :16] = 255.0
    return img


def test_picks_last_conv_activation(saturated_model):
    submodel, name = find_target_conv_layer(saturated_model)
    assert submodel.name == "backbone" and name == "top_activation"


def test_heatmap_not_blank_when_softmax_saturates(saturated_model):
    img = bright_corner()
    assert float(saturated_model(img[None], training=False)[0, 0]) == 1.0
    heatmap = generate_gradcam_heatmap(saturated_model, img, target_class_idx=0)
    assert heatmap.shape == (SIZE, SIZE)
    assert heatmap.max() > 0.9 and heatmap.min() < 0.1


def test_heatmap_ignores_random_augmentation(saturated_model):
    """The hot spot must stay where the bright corner is, on every call."""
    for _ in range(8):
        heatmap = generate_gradcam_heatmap(saturated_model, bright_corner(), target_class_idx=0)
        assert heatmap[:16, :16].mean() > 0.7
        assert heatmap[-16:].max() < 0.1 and heatmap[:, -16:].max() < 0.1
