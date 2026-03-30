"""
Tests for simulator module.
"""

import numpy as np
import pytest
import cv2

from autofocus.simulator import CameraSimulator, FocusScanner


@pytest.fixture
def test_scene():
    """Create a test scene."""
    scene = np.zeros((100, 100), dtype=np.float64)
    cv2.circle(scene, (50, 50), 20, 200, -1)
    return scene


@pytest.fixture
def camera():
    """Create a camera simulator."""
    return CameraSimulator(resolution=(100, 100), bit_depth=8)


class TestCameraSimulator:
    """Tests for CameraSimulator."""

    def test_initialization(self, camera):
        """Should initialize with correct parameters."""
        assert camera.resolution == (100, 100)
        assert camera.bit_depth == 8

    def test_apply_exposure(self, camera, test_scene):
        """Should apply exposure correctly."""
        exposed = camera.apply_exposure(test_scene)
        assert exposed.shape == test_scene.shape

    def test_add_noise(self, camera, test_scene):
        """Should add noise to image."""
        noisy = camera.add_noise(test_scene.copy())
        assert noisy.shape == test_scene.shape

    def test_acquire_frame(self, camera, test_scene):
        """Should acquire a frame."""
        frame = camera.acquire_frame(test_scene, focus_offset=0)
        assert frame.shape == test_scene.shape

    def test_acquire_frame_with_blur(self, camera, test_scene):
        """Should apply blur based on focus offset."""
        sharp_frame = camera.acquire_frame(test_scene, focus_offset=0)
        blurred_frame = camera.acquire_frame(test_scene, focus_offset=5)
        assert not np.array_equal(sharp_frame, blurred_frame)

    def test_acquire_focus_stack(self, camera, test_scene):
        """Should acquire a focus stack."""
        frames = camera.acquire_focus_stack(
            test_scene,
            focus_range=(-5, 5),
            num_frames=10,
            add_noise=False
        )
        assert len(frames) == 10


class TestFocusScanner:
    """Tests for FocusScanner."""

    def test_initialization(self, camera):
        """Should initialize correctly."""
        scanner = FocusScanner(camera)
        assert scanner.camera == camera

    def test_full_scan(self, camera, test_scene):
        """Should perform full scan."""
        scanner = FocusScanner(camera)
        offset, score, all_scores = scanner.full_scan(
            test_scene,
            focus_range=(-5, 5),
            num_frames=10
        )
        assert isinstance(offset, float)
        assert isinstance(score, float)
        assert len(all_scores) == 10

    def test_hill_climb(self, camera, test_scene):
        """Should perform hill climbing search."""
        scanner = FocusScanner(camera)
        offset, score = scanner.hill_climb(
            test_scene,
            initial_offset=0,
            max_iterations=5
        )
        assert isinstance(offset, float)
        assert isinstance(score, float)
