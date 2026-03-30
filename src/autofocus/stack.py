"""
Image stack processing for microscopy Z-stacks.

This module provides the ImageStack class for loading, processing,
and analyzing multi-frame microscopy image stacks.
"""

import os
import glob
from typing import List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
import cv2


class ImageStack:
    """
    Container for microscopy image stacks (Z-stacks).

    Provides efficient loading, caching, and focus analysis for
    sequences of microscopy frames acquired at different focal planes.

    Attributes:
        frames: List of image arrays
        file_paths: List of file paths (if loaded from disk)
        metadata: Optional dictionary for stack metadata

    Example:
        >>> stack = ImageStack.from_directory('data/z-stack/*.tif')
        >>> optimal_idx, score = stack.find_optimal()
        >>> stack.save_focused('output.tif', optimal_idx)
    """

    def __init__(
        self,
        frames: Optional[List[np.ndarray]] = None,
        file_paths: Optional[List[str]] = None,
        metadata: Optional[dict] = None
    ):
        """
        Initialize ImageStack.

        Args:
            frames: List of image arrays
            file_paths: List of file paths
            metadata: Optional metadata dictionary
        """
        self.frames = frames or []
        self.file_paths = file_paths or []
        self.metadata = metadata or {}
        self._cached_scores: Optional[List[float]] = None

    @classmethod
    def from_directory(
        cls,
        pattern: str,
        load_all: bool = True,
        sort_key: Optional[callable] = None
    ) -> "ImageStack":
        """
        Load image stack from directory matching glob pattern.

        Args:
            pattern: Glob pattern (e.g., 'data/*.tif' or 'data/stack_*.png')
            load_all: If True, load all images into memory
            sort_key: Optional function to sort file paths

        Returns:
            ImageStack instance

        Example:
            >>> stack = ImageStack.from_directory('data/z-stack/*.tif')
            >>> print(f"Loaded {len(stack)} frames")
        """
        file_paths = sorted(glob.glob(pattern), key=sort_key)

        if not file_paths:
            raise ValueError(f"No files found matching pattern: {pattern}")

        frames = []
        if load_all:
            frames = [cv2.imread(fp) for fp in file_paths]
            frames = [f for f in frames if f is not None]

        return cls(frames=frames, file_paths=file_paths)

    @classmethod
    def from_numpy(cls, array: np.ndarray) -> "ImageStack":
        """
        Create ImageStack from numpy array.

        Args:
            array: 3D numpy array (frames x height x width) or 4D (frames x height x width x channels)

        Returns:
            ImageStack instance

        Example:
            >>> data = np.random.rand(50, 512, 512)
            >>> stack = ImageStack.from_numpy(data)
        """
        if array.ndim == 3:
            frames = [array[i] for i in range(array.shape[0])]
        elif array.ndim == 4:
            frames = [array[i] for i in range(array.shape[0])]
        else:
            raise ValueError(f"Expected 3D or 4D array, got {array.ndim}D")

        return cls(frames=frames)

    def __len__(self) -> int:
        """Return number of frames in stack."""
        return len(self.frames)

    def __getitem__(self, idx: int) -> np.ndarray:
        """Get frame by index."""
        return self.frames[idx]

    def load_frame(self, idx: int) -> np.ndarray:
        """
        Load a single frame from disk.

        Args:
            idx: Frame index

        Returns:
            Image array
        """
        if idx < len(self.frames):
            return self.frames[idx]
        if idx < len(self.file_paths):
            return cv2.imread(self.file_paths[idx])
        raise IndexError(f"Frame index {idx} out of range")

    def compute_focus_scores(
        self,
        method: str = "laplacian",
        force_recompute: bool = False
    ) -> List[float]:
        """
        Compute focus scores for all frames.

        Args:
            method: Focus metric ('laplacian', 'tenengrad', 'brenner')
            force_recompute: Force recomputation even if cached

        Returns:
            List of focus scores

        Example:
            >>> scores = stack.compute_focus_scores(method='tenengrad')
            >>> best_frame = np.argmax(scores)
        """
        if self._cached_scores is not None and not force_recompute:
            return self._cached_scores

        from autofocus.algorithm import (
            laplacian_variance,
            tenengrad,
            brenner
        )

        methods = {
            "laplacian": laplacian_variance,
            "tenengrad": tenengrad,
            "brenner": brenner,
        }

        if method not in methods:
            raise ValueError(f"Unknown method: {method}")

        focus_func = methods[method]
        self._cached_scores = [focus_func(frame) for frame in self.frames]

        return self._cached_scores

    def find_optimal(
        self,
        method: str = "laplacian",
        top_k: int = 1
    ) -> Union[Tuple[int, float], List[Tuple[int, float]]]:
        """
        Find optimal frame(s) based on focus measure.

        Args:
            method: Focus metric
            top_k: Number of top frames to return

        Returns:
            If top_k=1: (frame_index, focus_score)
            If top_k>1: [(frame_index, focus_score), ...]

        Example:
            >>> idx, score = stack.find_optimal()
            >>> top5 = stack.find_optimal(top_k=5)
        """
        scores = self.compute_focus_scores(method)
        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        if top_k == 1:
            return indexed_scores[0]
        return indexed_scores[:top_k]

    def get_focus_curve(self, method: str = "laplacian") -> Tuple[List[int], List[float]]:
        """
        Get focus scores as x,y coordinates for plotting.

        Args:
            method: Focus metric

        Returns:
            Tuple of (frame_indices, focus_scores)
        """
        scores = self.compute_focus_scores(method)
        return list(range(len(scores))), scores

    def save_focused(self, output_path: str, frame_idx: int) -> None:
        """
        Save the focused frame to file.

        Args:
            output_path: Output file path
            frame_idx: Index of frame to save
        """
        if frame_idx >= len(self.frames):
            frame = self.load_frame(frame_idx)
        else:
            frame = self.frames[frame_idx]

        cv2.imwrite(output_path, frame)

    def save_stack(self, output_dir: str, prefix: str = "frame_") -> None:
        """
        Save entire stack to directory.

        Args:
            output_dir: Output directory
            prefix: Filename prefix
        """
        os.makedirs(output_dir, exist_ok=True)

        for i, frame in enumerate(self.frames):
            output_path = os.path.join(output_dir, f"{prefix}{i:04d}.tif")
            cv2.imwrite(output_path, frame)

    def apply_blur_series(
        self,
        blur_range: Tuple[float, float] = (0.0, 10.0),
        num_steps: int = 50
    ) -> "ImageStack":
        """
        Create a synthetic defocus series from a sharp image.

        Args:
            blur_range: Min/max blur sigma
            num_steps: Number of blur steps

        Returns:
            New ImageStack with blurred frames
        """
        if len(self.frames) == 0:
            raise ValueError("Stack is empty")

        sharp = self.frames[0]
        blurred_frames = []

        for i in range(num_steps):
            sigma = blur_range[0] + (blur_range[1] - blur_range[0]) * i / (num_steps - 1)
            blurred = cv2.GaussianBlur(sharp, (0, 0), sigma)
            blurred_frames.append(blurred)

        return ImageStack(frames=blurred_frames, metadata={"blur_sigma": blur_range})

    def to_numpy(self) -> np.ndarray:
        """
        Convert stack to numpy array.

        Returns:
            4D numpy array (frames x height x width x channels)
        """
        return np.array(self.frames)
