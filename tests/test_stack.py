"""
Tests for image stack module.
"""

import os
import tempfile
import numpy as np
import pytest
import cv2

from autofocus.stack import ImageStack


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def sample_frames():
    """Create sample frames for testing."""
    frames = []
    for i in range(5):
        frame = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        frame = cv2.GaussianBlur(frame, (5, 5), i + 1)
        frames.append(frame)
    return frames


@pytest.fixture
def stack_with_files(temp_dir, sample_frames):
    """Create a stack with files saved to disk."""
    for i, frame in enumerate(sample_frames):
        cv2.imwrite(os.path.join(temp_dir, f"frame_{i:04d}.tif"), frame)
    return ImageStack.from_directory(os.path.join(temp_dir, "*.tif"))


class TestImageStackCreation:
    """Tests for ImageStack creation."""

    def test_from_numpy_3d(self):
        """Should create stack from 3D numpy array."""
        array = np.random.randint(0, 256, (10, 50, 50), dtype=np.uint8)
        stack = ImageStack.from_numpy(array)
        assert len(stack) == 10

    def test_from_numpy_4d(self):
        """Should create stack from 4D numpy array."""
        array = np.random.randint(0, 256, (10, 50, 50, 3), dtype=np.uint8)
        stack = ImageStack.from_numpy(array)
        assert len(stack) == 10


class TestImageStackBasic:
    """Basic tests for ImageStack."""

    def test_len(self, stack_with_files):
        """Should return correct length."""
        assert len(stack_with_files) == 5

    def test_getitem(self, stack_with_files):
        """Should allow indexing."""
        frame = stack_with_files[0]
        assert frame is not None

    def test_find_optimal(self, stack_with_files):
        """Should find optimal frame."""
        idx, score = stack_with_files.find_optimal()
        assert isinstance(idx, (int, np.integer))
        assert isinstance(score, (float, np.floating))


class TestImageStackFocus:
    """Tests for focus-related functionality."""

    def test_compute_focus_scores(self, stack_with_files):
        """Should compute focus scores."""
        scores = stack_with_files.compute_focus_scores()
        assert len(scores) == 5

    def test_scores_cached(self, stack_with_files):
        """Scores should be cached."""
        scores1 = stack_with_files.compute_focus_scores()
        scores2 = stack_with_files.compute_focus_scores()
        assert scores1 == scores2

    def test_get_focus_curve(self, stack_with_files):
        """Should return x,y coordinates for plotting."""
        indices, scores = stack_with_files.get_focus_curve()
        assert len(indices) == len(scores) == 5


class TestImageStackPersistence:
    """Tests for save/load functionality."""

    def test_save_focused(self, stack_with_files, temp_dir):
        """Should save focused frame."""
        output_path = os.path.join(temp_dir, "focused.tif")
        stack_with_files.save_focused(output_path, 0)
        assert os.path.exists(output_path)

    def test_save_stack(self, stack_with_files, temp_dir):
        """Should save entire stack."""
        output_dir = os.path.join(temp_dir, "output")
        stack_with_files.save_stack(output_dir)
        assert os.path.exists(output_dir)
        files = os.listdir(output_dir)
        assert len(files) == 5
