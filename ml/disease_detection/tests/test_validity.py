"""Signals behind the leaf-photo checks; no model needed. The thresholds are tested in backend/tests."""
import numpy as np
import pytest

from ml.disease_detection.src.validity import confidence_signals, image_signals

SIDE = 224


def signals(pixels, size=(SIDE, SIDE)):
    return image_signals(np.asarray(pixels, dtype=np.float32), size)


def test_plain_colour_has_no_contrast_or_sharpness():
    s = signals(np.full((SIDE, SIDE, 3), (40, 90, 200)))
    assert s["contrast"] == pytest.approx(0, abs=1e-3) and s["sharpness"] == pytest.approx(0, abs=1e-3)
    assert s["green_fraction"] == 0 and s["smoothness"] == 1.0


def test_noise_is_not_smooth_but_a_gradient_is():
    noise = np.random.default_rng(0).integers(0, 256, (SIDE, SIDE, 3))
    ramp = np.repeat(np.linspace(0, 255, SIDE)[None, :, None], SIDE, axis=0).repeat(3, axis=2)
    assert signals(noise)["smoothness"] < 0.2
    assert signals(ramp)["smoothness"] > 0.95


def test_colour_fractions():
    img = np.full((SIDE, SIDE, 3), 255.0)
    img[:112] = (60, 140, 50)
    img[112:168] = (120, 80, 40)
    s = signals(img)
    assert s["green_fraction"] == pytest.approx(0.5) and s["yellow_brown_fraction"] == pytest.approx(0.25)
    assert s["bright_fraction"] == pytest.approx(0.25)


def test_short_side_is_the_original_size():
    assert signals(np.zeros((SIDE, SIDE, 3)), size=(900, 40))["short_side"] == 40


def test_energy_separates_strong_from_weak_evidence_with_equal_probabilities():
    strong, weak = confidence_signals([30.0, 25.0, 0.0]), confidence_signals([10.0, 5.0, -20.0])
    assert strong["max_probability"] == pytest.approx(weak["max_probability"], abs=1e-4)
    assert strong["energy"] - weak["energy"] == pytest.approx(20, abs=1e-3)


def test_uniform_scores():
    s = confidence_signals(np.zeros(4))
    assert s["max_probability"] == pytest.approx(0.25) and s["margin"] == pytest.approx(0)
    assert s["entropy"] == pytest.approx(np.log(4))
