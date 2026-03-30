"""
Core autofocus algorithm implementations.

This module provides various focus measure algorithms commonly used in
autofocus systems for microscopy and computational imaging.
"""

import numpy as np
import cv2
from typing import Tuple, Optional


def laplacian_variance(image: np.ndarray, ksize: int = 3) -> float:
    """
    Compute focus measure using Laplacian variance.

    The Laplacian operator is sensitive to edges and fine details.
    A sharper image will have higher variance in its Laplacian,
    making this an excellent focus measure for microscopy.

    Args:
        image: Input image (grayscale or will be converted)
        ksize: Kernel size for Laplacian (default: 3)

    Returns:
        Focus score (variance of Laplacian)

    Example:
        >>> img = cv2.imread('microscopy_frame.tif', cv2.IMREAD_GRAYSCALE)
        >>> score = laplacian_variance(img)
        >>> print(fF"Focus score: {score:.2f}")
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    laplacian = cv2.Laplacian(image, cv2.CV_64F, ksize=ksize)
    return float(np.var(laplacian))


def tenengrad(image: np.ndarray, ksize: int = 3) -> float:
    """
    Compute focus measure using Tenengrad (Sobel-based).

    Tenengrad uses the gradient magnitude from Sobel operators.
    In-focus images have sharper edges, resulting in higher
    gradient magnitudes.

    Args:
        image: Input image (grayscale or will be converted)
        ksize: Kernel size for Sobel (default: 3)

    Returns:
        Focus score (sum of squared gradient magnitudes)

    Example:
        >>> score = tenengrad(microscopy_frame)
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=ksize)
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=ksize)

    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    return float(np.sum(gradient_magnitude**2))


def brenner(image: np.ndarray) -> float:
    """
    Compute focus measure using Brenner gradient.

    The Brenner gradient computes the squared difference between
    pixels separated by two columns. Simple yet effective for
    detecting out-of-focus blur.

    Args:
        image: Input image (grayscale or will be converted)

    Returns:
        Focus score (sum of Brenner gradient)

    Example:
        >>> score = brenner(microscopy_frame)
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = image.astype(np.float64)
    brenner_grad = (image[:, 2:] - image[:, :-2])**2
    return float(np.sum(brenner_grad))


def compute_focus_map(
    image: np.ndarray,
    method: str = "laplacian",
    block_size: int = 8
) -> np.ndarray:
    """
    Compute a spatial focus map for an image.

    Divides the image into blocks and computes focus measure for each block,
    producing a 2D map showing relative focus across the image.

    Args:
        image: Input image
        method: Focus method ('laplacian', 'tenengrad', 'brenner')
        block_size: Size of blocks for local focus computation

    Returns:
        2D array of focus scores per block

    Example:
        >>> focus_map = compute_focus_map(img, method='tenengrad')
        >>> cv2.imwrite('focus_map.png', (focus_map / focus_map.max() * 255).astype(np.uint8))
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    h, w = image.shape
    map_h = h // block_size
    map_w = w // block_size

    focus_map = np.zeros((map_h, map_w), dtype=np.float64)

    methods = {
        "laplacian": laplacian_variance,
        "tenengrad": tenengrad,
        "brenner": brenner,
    }

    if method not in methods:
        raise ValueError(f"Unknown method: {method}. Choose from {list(methods.keys())}")

    focus_func = methods[method]

    for i in range(map_h):
        for j in range(map_w):
            block = image[
                i * block_size:(i + 1) * block_size,
                j * block_size:(j + 1) * block_size
            ]
            focus_map[i, j] = focus_func(block)

    return focus_map


def find_optimal_frame(
    images: list,
    method: str = "laplacian",
    top_k: int = 1
) -> Tuple[int, float]:
    """
    Find the optimal frame(s) from an image stack based on focus measure.

    Args:
        images: List of images (numpy arrays)
        method: Focus method ('laplacian', 'tenengrad', 'brenner')
        top_k: Number of top frames to return (default: 1)

    Returns:
        If top_k=1: Tuple of (frame_index, focus_score)
        If top_k>1: List of tuples [(frame_index, focus_score), ...]

    Example:
        >>> stack = [cv2.imread(f'frame_{i}.tif') for i in range(100)]
        >>> idx, score = find_optimal_frame(stack)
        >>> print(f"Optimal frame: {idx} with score {score:.2f}")
    """
    methods = {
        "laplacian": laplacian_variance,
        "tenengrad": tenengrad,
        "brenner": brenner,
    }

    if method not in methods:
        raise ValueError(f"Unknown method: {method}. Choose from {list(methods.keys())}")

    focus_func = methods[method]

    scores = []
    for idx, img in enumerate(images):
        score = focus_func(img)
        scores.append((idx, score))

    scores.sort(key=lambda x: x[1], reverse=True)

    if top_k == 1:
        return scores[0]
    return scores[:top_k]


def adaptive_autofocus(
    images: list,
    method: str = "laplacian",
    search_range: Optional[int] = None
) -> Tuple[int, float, list]:
    """
    Perform adaptive autofocus with optional local search optimization.

    For large stacks, this can use a golden section search or similar
    to find the optimal frame more efficiently.

    Args:
        images: List of images
        method: Focus method
        search_range: Optional range for local search (None = full scan)

    Returns:
        Tuple of (optimal_index, focus_score, all_scores)
    """
    methods = {
        "laplacian": laplacian_variance,
        "tenengrad": tenengrad,
        "brenner": brenner,
    }

    focus_func = methods[method]

    if search_range is None:
        scores = [(i, focus_func(img)) for i, img in enumerate(images)]
    else:
        full_scores = [(i, focus_func(img)) for i, img in enumerate(images)]
        peak_idx = max(range(len(full_scores)), key=lambda i: full_scores[i][1])

        start = max(0, peak_idx - search_range)
        end = min(len(full_scores), peak_idx + search_range + 1)
        scores = full_scores[start:end]

    scores.sort(key=lambda x: x[1], reverse=True)
    all_scores = [s[1] for s in sorted(enumerate(images), key=lambda x: focus_func(x[1]))]

    return scores[0][0], scores[0][1], all_scores
