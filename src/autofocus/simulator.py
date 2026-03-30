"""
Camera acquisition simulator for autofocus systems.

This module simulates the image acquisition pipeline for microscopy
cameras, including noise models, exposure control, and focus scanning.
"""

import time
from typing import List, Optional, Tuple, Callable

import numpy as np
import cv2


class CameraSimulator:
    """
    Simulates a microscopy camera for autofocus algorithm testing.

    Provides realistic camera behavior including:
    - Read noise, shot noise, and dark current
    - Exposure/gain control
    - Focus sweep simulation
    - Frame rate control

    Example:
        >>> camera = CameraSimulator(resolution=(512, 512), bit_depth=16)
        >>> stack = camera.acquire_focus_stack(focus_range=(-10, 10), num_frames=50)
    """

    def __init__(
        self,
        resolution: Tuple[int, int] = (512, 512),
        bit_depth: int = 16,
        read_noise: float = 5.0,
        dark_current: float = 1.0,
        exposure_time: float = 10.0,
        gain: float = 1.0,
        frame_rate: float = 30.0
    ):
        """
        Initialize camera simulator.

        Args:
            resolution: Image resolution (width, height)
            bit_depth: Bit depth (8, 12, 16)
            read_noise: Read noise standard deviation (counts)
            dark_current: Dark current (counts/second)
            exposure_time: Exposure time in ms
            gain: Analog gain factor
            frame_rate: Target frame rate (fps)
        """
        self.resolution = resolution
        self.bit_depth = bit_depth
        self.read_noise = read_noise
        self.dark_current = dark_current
        self.exposure_time = exposure_time
        self.gain = gain
        self.frame_rate = frame_rate

        self.max_value = (2 ** bit_depth) - 1

    def add_noise(
        self,
        image: np.ndarray,
        shot_noise: bool = True,
        poisson_noise: bool = True
    ) -> np.ndarray:
        """
        Add realistic camera noise to image.

        Args:
            image: Input image (should be float)
            shot_noise: Add shot noise
            poisson_noise: Add Poisson noise

        Returns:
            Noisy image
        """
        result = image.copy()

        if shot_noise:
            read_noise = np.random.normal(0, self.read_noise, result.shape)
            result += read_noise

        if poisson_noise and result.max() > 0:
            result = np.random.poisson(result).astype(np.float64)

        dark = np.random.normal(0, self.dark_current * self.exposure_time / 1000)
        result += dark

        result = np.clip(result, 0, self.max_value)

        return result

    def apply_exposure(self, image: np.ndarray) -> np.ndarray:
        """
        Apply exposure and gain to image.

        Args:
            image: Input image

        Returns:
            Exposed image
        """
        exposed = image * self.gain * (self.exposure_time / 10.0)
        return np.clip(exposed, 0, self.max_value)

    def acquire_frame(
        self,
        scene: np.ndarray,
        focus_offset: float = 0.0,
        add_noise: bool = True
    ) -> np.ndarray:
        """
        Acquire a single frame with given focus offset.

        Args:
            scene: Ground truth sharp scene
            focus_offset: Defocus amount (affects blur)
            add_noise: Whether to add camera noise

        Returns:
            Acquired frame
        """
        if focus_offset != 0:
            sigma = abs(focus_offset) * 0.5 + 0.5
            scene = cv2.GaussianBlur(scene, (0, 0), sigma)

        scene = self.apply_exposure(scene)

        if add_noise:
            scene = self.add_noise(scene)

        if self.bit_depth <= 8:
            scene = np.clip(scene, 0, 255).astype(np.uint8)
        else:
            scene = np.clip(scene, 0, self.max_value).astype(np.uint16)

        return scene

    def acquire_focus_stack(
        self,
        scene: np.ndarray,
        focus_range: Tuple[float, float] = (-10, 10),
        num_frames: int = 50,
        add_noise: bool = True,
        progress_callback: Optional[Callable[[int], None]] = None
    ) -> List[np.ndarray]:
        """
        Acquire a focus stack (Z-stack).

        Args:
            scene: Ground truth sharp scene
            focus_range: Min/max focus offset
            num_frames: Number of frames to acquire
            add_noise: Add camera noise
            progress_callback: Optional callback for progress

        Returns:
            List of frames
        """
        focus_offsets = np.linspace(
            focus_range[0],
            focus_range[1],
            num_frames
        )

        frames = []
        for i, offset in enumerate(focus_offsets):
            frame = self.acquire_frame(scene, offset, add_noise)
            frames.append(frame)

            if progress_callback:
                progress_callback(i + 1)

            time.sleep(1.0 / self.frame_rate)

        return frames

    def set_exposure(self, exposure_time: float) -> None:
        """Set exposure time in ms."""
        self.exposure_time = exposure_time

    def set_gain(self, gain: float) -> None:
        """Set analog gain."""
        self.gain = gain


class FocusScanner:
    """
    High-level interface for focus scanning workflows.

    Provides methods for different autofocus strategies:
    - Full scan (evaluate all frames)
    - Binary search (fast convergence)
    - hill climbing (local optimization)

    Example:
        >>> scanner = FocusScanner(camera)
        >>> optimal_offset = scanner.hill_climb(scene, initial_offset=0)
    """

    def __init__(self, camera: CameraSimulator, focus_metric: str = "laplacian"):
        """
        Initialize focus scanner.

        Args:
            camera: CameraSimulator instance
            focus_metric: Focus metric to use
        """
        self.camera = camera
        self.focus_metric = focus_metric

    def full_scan(
        self,
        scene: np.ndarray,
        focus_range: Tuple[float, float] = (-10, 10),
        num_frames: int = 50
    ) -> Tuple[float, float, List[float]]:
        """
        Perform full focus scan.

        Args:
            scene: Ground truth scene
            focus_range: Focus offset range
            num_frames: Number of frames

        Returns:
            Tuple of (optimal_offset, optimal_score, all_scores)
        """
        from autofocus.algorithm import laplacian_variance

        frames = self.camera.acquire_focus_stack(
            scene, focus_range, num_frames
        )

        scores = [laplacian_variance(f) for f in frames]

        best_idx = np.argmax(scores)
        best_offset = np.linspace(focus_range[0], focus_range[1], num_frames)[best_idx]

        return best_offset, scores[best_idx], scores

    def binary_search(
        self,
        scene: np.ndarray,
        focus_range: Tuple[float, float] = (-10, 10),
        max_iterations: int = 10
    ) -> Tuple[float, float]:
        """
        Perform binary search for optimal focus.

        Faster than full scan but may miss global optimum.

        Args:
            scene: Ground truth scene
            focus_range: Initial search range
            max_iterations: Number of iterations

        Returns:
            Tuple of (optimal_offset, focus_score)
        """
        from autofocus.algorithm import laplacian_variance

        low, high = focus_range

        for _ in range(max_iterations):
            mid1 = low + (high - low) / 3
            mid2 = high - (high - low) / 3

            frame1 = self.camera.acquire_frame(scene, mid1)
            frame2 = self.camera.acquire_frame(scene, mid2)

            score1 = laplacian_variance(frame1)
            score2 = laplacian_variance(frame2)

            if score1 < score2:
                low = mid1
            else:
                high = mid2

        final_offset = (low + high) / 2
        final_frame = self.camera.acquire_frame(scene, final_offset)
        final_score = laplacian_variance(final_frame)

        return final_offset, final_score

    def hill_climb(
        self,
        scene: np.ndarray,
        initial_offset: float = 0.0,
        step_size: float = 1.0,
        max_iterations: int = 20,
        tolerance: float = 1e-4
    ) -> Tuple[float, float]:
        """
        Perform hill climbing search for optimal focus.

        Starts from initial position and moves in direction
        of increasing focus score.

        Args:
            scene: Ground truth scene
            initial_offset: Starting focus offset
            step_size: Initial step size
            max_iterations: Maximum iterations
            tolerance: Convergence tolerance

        Returns:
            Tuple of (optimal_offset, focus_score)
        """
        from autofocus.algorithm import laplacian_variance

        current_offset = initial_offset
        frame = self.camera.acquire_frame(scene, current_offset)
        current_score = laplacian_variance(frame)

        direction = 1

        for _ in range(max_iterations):
            next_offset = current_offset + direction * step_size
            next_frame = self.camera.acquire_frame(scene, next_offset)
            next_score = laplacian_variance(next_frame)

            if next_score > current_score:
                current_offset = next_offset
                current_score = next_score
            else:
                direction *= -1
                step_size *= 0.5

                if step_size < tolerance:
                    break

        return current_offset, current_score
