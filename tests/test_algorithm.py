"""
Tests for autofocus algorithm module.
"""

import numpy as np
import pytest
import cv2

from autofocus.algorithm import (
    laplacian_variance,
    tenengrad,
    brenner,
    compute_focus_map,
    find_optimal_frame,
    adaptive_autofocus,
)


@pytest.fixture
def sharp_image():
    """Create a sharp test image with clear edges."""
    image = np.zeros((100, 100), dtype=np.uint8)
    cv2.line(image, (0, 0), (100, 100), 255, 2)
    cv2.rectangle(image, (20, 20), (80, 80), 200, -1)
    return image


@pytest.fixture
def blurred_image(sharp_image):
    """Create a blurred version of the sharp image."""
    return cv2.GaussianBlur(sharp_image, (11, 11), 5)


@pytest.fixture
def color_image():
    """Create a color test image."""
    return np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)


class TestLaplacianVariance:
    """Tests for Laplacian variance focus measure."""

    def test_sharp_higher_than_blurred(self, sharp_image, blurred_image):
        """Sharp images should have higher Laplacian variance."""
        sharp_score = laplacian_variance(sharp_image)
        blurred_score = laplacian_variance(blurred_image)
        assert sharp_score > blurred_score

    def test_returns_float(self, sharp_image):
        """Should return a float value."""
        score = laplacian_variance(sharp_image)
        assert isinstance(score, float)

    def test_handles_color_image(self, color_image):
        """Should handle color images by converting to grayscale."""
        score = laplacian_variance(color_image)
        assert isinstance(score, float)
        assert score >= 0


class TestTenengrad:
    """Tests for Tenengrad focus measure."""

    def test_sharp_higher_than_blurred(self, sharp_image, blurred_image):
        """Sharp images should have higher Tenengrad score."""
        sharp_score = tenengrad(sharp_image)
        blurred_score = tenengrad(blurred_image)
        assert sharp_score > blurred_score

    def test_handles_color_image(self, color_image):
        """Should handle color images."""
        score = tenengrad(color_image)
        assert isinstance(score, float)


class TestBrenner:
    """Tests for Brenner gradient focus measure."""

    def test_sharp_higher_than_blurred(self, sharp_image, blurred_image):
        """Sharp images should have higher Brenner score."""
        sharp_score = brenner(sharp_image)
        blurred_score = brenner(blurred_image)
        assert sharp_score > blurred_score


class TestComputeFocusMap:
    """Tests for spatial focus map computation."""

    def test_returns_2d_array(self, sharp_image):
        """Should return a 2D array."""
        focus_map = compute_focus_map(sharp_image, block_size=10)
        assert focus_map.ndim == 2

    def test_correct_shape(self, sharp_image):
        """Map shape should be image size / block size."""
        focus_map = compute_focus_map(sharp_image, block_size=10)
        assert focus_map.shape == (10, 10)

    def test_different_methods(self, sharp_image):
        """Should work with different methods."""
        for method in ["laplacian", "tenengrad", "brenner"]:
            focus_map = compute_focus_map(sharp_image, method=method, block_size=20)
            assert focus_map.shape == (5, 5)


class TestFindOptimalFrame:
    """Tests for finding optimal frame in stack."""

    def test_finds_optimal(self, sharp_image, blurred_image):
        """Should correctly identify sharpest image."""
        stack = [blurred_image, sharp_image, blurred_image]
        idx, score = find_optimal_frame(stack, method="laplacian")
        assert idx == 1

    def test_top_k(self, sharp_image, blurred_image):
        """Should return multiple frames when top_k > 1."""
        stack = [blurred_image, sharp_image, blurred_image]
        results = find_optimal_frame(stack, top_k=2)
        assert len(results) == 2
        assert results[0][0] == 1

    def test_different_methods(self, sharp_image, blurred_image):
        """Should work with all methods."""
        stack = [blurred_image, sharp_image, blurred_image]
        for method in ["laplacian", "tenengrad", "brenner"]:
            idx, score = find_optimal_frame(stack, method=method)
            assert idx == 1


class TestAdaptiveAutofocus:
    """Tests for adaptive autofocus."""

    def test_returns_all_scores(self, sharp_image, blurred_image):
        """Should return all scores."""
        stack = [blurred_image, sharp_image, blurred_image]
        idx, score, all_scores = adaptive_autofocus(stack)
        assert len(all_scores) == 3


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_invalid_method(self, sharp_image):
        """Should raise error for invalid method."""
        with pytest.raises(ValueError):
            find_optimal_frame([sharp_image], method="invalid")

    def test_empty_stack(self):
        """Should handle empty stack gracefully."""
        with pytest.raises(Exception):
            find_optimal_frame([])
