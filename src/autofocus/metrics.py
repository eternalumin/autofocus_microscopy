"""
Extended focus metrics for autofocus systems.

This module provides additional focus measures beyond the basic
implementations in algorithm.py, including normalized and
specialized metrics for different imaging modalities.
"""

import numpy as np
import cv2
from typing import Dict, Callable


def normalized_laplacian(image: np.ndarray) -> float:
    """
    Normalized Laplacian focus measure.

    A normalized version of Laplacian variance that is more robust
    to overall image intensity variations.

    Args:
        image: Input grayscale image

    Returns:
        Focus score (normalized Laplacian energy)
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = image.astype(np.float64)
    mean = np.mean(image)
    normalized = image - mean

    laplacian = cv2.Laplacian(normalized, cv2.CV_64F)
    return float(np.mean(laplacian**2))


def variance_of_gradient(image: np.ndarray) -> float:
    """
    Variance of Gradient (VOG) focus measure.

    Computes the variance of gradient magnitudes, which is high
    for in-focus images with sharp edges.

    Args:
        image: Input grayscale image

    Returns:
        Focus score (variance of gradients)
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = image.astype(np.float64)
    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0)
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1)

    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    return float(np.var(gradient_magnitude))


def image_entropy(image: np.ndarray, num_bins: int = 256) -> float:
    """
    Image entropy as a focus measure.

    Higher entropy indicates more information content, which tends
    to correlate with in-focus images.

    Args:
        image: Input grayscale image
        num_bins: Number of histogram bins

    Returns:
        Focus score (image entropy)
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    hist, _ = np.histogram(image.flatten(), bins=num_bins, range=(0, 256))
    hist = hist[hist > 0]

    probability = hist / hist.sum()
    entropy = -np.sum(probability * np.log2(probability))

    return float(entropy)


def square_gradient(image: np.ndarray) -> float:
    """
    Sum of squared gradients focus measure.

    Args:
        image: Input grayscale image

    Returns:
        Focus score (sum of squared gradients)
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = image.astype(np.float64)
    grad_x = np.diff(image, axis=1)
    grad_y = np.diff(image, axis=0)

    return float(np.sum(grad_x**2) + np.sum(grad_y**2))


def unsharp_mask_score(image: np.ndarray, sigma: float = 1.5) -> float:
    """
    Focus measure based on unsharp mask energy.

    Measures the high-frequency content by comparing the original
    to a blurred version.

    Args:
        image: Input grayscale image
        sigma: Blur sigma for unsharp mask

    Returns:
        Focus score (unsharp mask energy)
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    unsharp = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)

    return float(np.var(unsharp))


def auto_correlation(image: np.ndarray, direction: str = "x") -> float:
    """
    Focus measure using autocorrelation.

    In-focus images have lower autocorrelation at small shifts.

    Args:
        image: Input grayscale image
        direction: 'x', 'y', or 'both'

    Returns:
        Focus score (inverse of autocorrelation)
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = image.astype(np.float64)
    image = image - np.mean(image)

    if direction == "x":
        shifted = np.roll(image, 1, axis=1)
    elif direction == "y":
        shifted = np.roll(image, 1, axis=0)
    else:
        shifted_x = np.roll(image, 1, axis=1)
        shifted_y = np.roll(image, 1, axis=0)
        shifted = (shifted_x + shifted_y) / 2

    corr = np.mean(image * shifted)
    return 1.0 / (corr + 1e-10)


def wavelet_energy(image: np.ndarray, level: int = 2) -> float:
    """
    Wavelet-based focus measure.

    Uses Haar wavelet decomposition to measure high-frequency energy.

    Args:
        image: Input grayscale image
        level: Decomposition level

    Returns:
        Focus score (wavelet detail energy)
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = image.astype(np.float32)

    for _ in range(level):
        image = cv2.pyrDown(image)

    sobel_x = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    sobel_y = cv2.Sobel(image, cv2.CV_32F, 0, 1)

    energy = np.mean(sobel_x**2 + sobel_y**2)
    return float(energy)


def get_all_metrics() -> Dict[str, Callable]:
    """
    Get dictionary of all available focus metrics.

    Returns:
        Dictionary mapping metric names to functions
    """
    from autofocus.algorithm import (
        laplacian_variance,
        tenengrad,
        brenner,
    )

    return {
        "laplacian": laplacian_variance,
        "normalized_laplacian": normalized_laplacian,
        "tenengrad": tenengrad,
        "brenner": brenner,
        "variance_of_gradient": variance_of_gradient,
        "image_entropy": image_entropy,
        "square_gradient": square_gradient,
        "unsharp_mask": unsharp_mask_score,
        "auto_correlation": auto_correlation,
        "wavelet_energy": wavelet_energy,
    }


def compare_metrics(
    image: np.ndarray,
    metrics: Optional[list] = None
) -> Dict[str, float]:
    """
    Compare multiple focus metrics on a single image.

    Args:
        image: Input image
        metrics: List of metric names (None = all metrics)

    Returns:
        Dictionary of metric_name: score

    Example:
        >>> scores = compare_metrics(img, ['laplacian', 'tenengrad', 'brenner'])
        >>> print(scores)
    """
    all_metrics = get_all_metrics()

    if metrics is None:
        metrics = list(all_metrics.keys())

    results = {}
    for name in metrics:
        if name in all_metrics:
            results[name] = all_metrics[name](image)

    return results
