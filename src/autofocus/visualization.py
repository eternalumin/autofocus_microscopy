"""
Visualization tools for autofocus analysis.

This module provides plotting and visualization functions for
focus scores, focus maps, and stack comparisons.
"""

import os
from typing import List, Optional, Tuple, Union

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize

import cv2


def plot_focus_curve(
    scores: List[float],
    indices: Optional[List[int]] = None,
    title: str = "Focus Score Curve",
    xlabel: str = "Frame Index",
    ylabel: str = "Focus Score",
    output_path: Optional[str] = None,
    show_optimal: bool = True,
    method: str = "Laplacian Variance"
) -> plt.Figure:
    """
    Plot focus scores across frames.

    Args:
        scores: List of focus scores
        indices: Optional frame indices (defaults to 0,1,2,...)
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        output_path: Optional path to save figure
        show_optimal: Highlight optimal frame
        method: Focus method name for title

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_focus_curve(scores, title="Z-Stack Focus Analysis")
        >>> plt.savefig('focus_curve.png', dpi=150)
    """
    if indices is None:
        indices = list(range(len(scores)))

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(indices, scores, 'b-', linewidth=2, label=f'{method}')
    ax.fill_between(indices, scores, alpha=0.3)

    if show_optimal and scores:
        optimal_idx = np.argmax(scores)
        optimal_score = scores[optimal_idx]
        ax.scatter([optimal_idx], [optimal_score], color='red', s=150, 
                   zorder=5, label=f'Optimal (Frame {optimal_idx})')
        ax.axvline(x=optimal_idx, color='red', linestyle='--', alpha=0.5)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    return fig


def plot_focus_map(
    focus_map: np.ndarray,
    title: str = "Focus Map",
    colormap: str = 'hot',
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Visualize spatial focus distribution.

    Args:
        focus_map: 2D array of focus scores
        title: Plot title
        colormap: Matplotlib colormap name
        output_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(focus_map, cmap=colormap)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Focus Score', fontsize=12)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    return fig


def compare_methods(
    stack,
    methods: List[str],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Compare multiple focus metrics on the same stack.

    Args:
        stack: ImageStack instance
        methods: List of method names
        output_path: Optional path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = compare_methods(stack, ['laplacian', 'tenengrad', 'brenner'])
        >>> plt.savefig('method_comparison.png')
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(methods)))

    for method, color in zip(methods, colors):
        indices, scores = stack.get_focus_curve(method)
        ax.plot(indices, scores, linewidth=2, label=method.capitalize(), color=color)

    ax.set_xlabel("Frame Index", fontsize=12)
    ax.set_ylabel("Focus Score", fontsize=12)
    ax.set_title("Focus Metric Comparison", fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    return fig


def visualize_stack_comparison(
    frames: List[np.ndarray],
    focus_scores: List[float],
    optimal_idx: int,
    output_path: Optional[str] = None,
    max_frames: int = 6
) -> plt.Figure:
    """
    Create a comparison visualization of multiple frames.

    Args:
        frames: List of image frames
        focus_scores: Focus scores for each frame
        optimal_idx: Index of optimal frame
        output_path: Optional path to save figure
        max_frames: Maximum frames to display

    Returns:
        Matplotlib figure
    """
    n_frames = min(len(frames), max_frames)
    indices = np.linspace(0, len(frames) - 1, n_frames, dtype=int)

    fig, axes = plt.subplots(2, n_frames, figsize=(4*n_frames, 8))

    for i, idx in enumerate(indices):
        frame = frames[idx]
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        axes[0, i].imshow(frame, cmap='gray')
        axes[0, i].set_title(f'Frame {idx}', fontsize=10)
        axes[0, i].axis('off')

        axes[1, i].bar(0, focus_scores[idx], color='red' if idx == optimal_idx else 'steelblue')
        axes[1, i].set_title(f'Score: {focus_scores[idx]:.1f}', fontsize=10)
        axes[1, i].set_ylim(0, max(focus_scores) * 1.1)
        axes[1, i].axis('off')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    return fig


def plot_metric_heatmap(
    images: List[np.ndarray],
    methods: List[str],
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Create a heatmap comparing multiple metrics across frames.

    Args:
        images: List of image frames
        methods: List of focus method names
        output_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    from autofocus.algorithm import (
        laplacian_variance,
        tenengrad,
        brenner,
    )
    from autofocus.metrics import get_all_metrics

    all_metrics = get_all_metrics()
    results = {m: [] for m in methods}

    for img in images:
        for method in methods:
            if method in all_metrics:
                results[method].append(all_metrics[method](img))

    for method in methods:
        if results[method]:
            scores = np.array(results[method])
            scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)
            results[method] = scores

    data = np.array([results[m] for m in methods])

    fig, ax = plt.subplots(figsize=(12, 6))

    im = ax.imshow(data, aspect='auto', cmap='viridis')
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([m.capitalize() for m in methods])
    ax.set_xlabel("Frame Index", fontsize=12)
    ax.set_title("Normalized Focus Metrics Heatmap", fontsize=14, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Normalized Score', fontsize=12)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

    return fig


def create_animation_frames(
    stack,
    output_dir: str,
    prefix: str = "frame_"
) -> List[str]:
    """
    Generate PNG frames for creating an animation.

    Args:
        stack: ImageStack instance
        output_dir: Output directory
        prefix: Filename prefix

    Returns:
        List of output file paths
    """
    os.makedirs(output_dir, exist_ok=True)

    scores = stack.compute_focus_scores()
    optimal_idx = np.argmax(scores)

    file_paths = []
    for i, frame in enumerate(stack.frames):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        if len(frame.shape) == 3:
            display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            display_frame = frame

        axes[0].imshow(display_frame, cmap='gray')
        axes[0].set_title(f'Frame {i}', fontsize=12)
        axes[0].axis('off')

        axes[1].plot(scores[:i+1], 'b-', linewidth=2)
        axes[1].axvline(i, color='red', linestyle='--', alpha=0.7)
        axes[1].scatter([i], [scores[i]], color='red', s=100, zorder=5)
        axes[1].set_xlabel('Frame Index')
        axes[1].set_ylabel('Focus Score')
        axes[1].set_title(f'Focus Curve (Optimal: Frame {optimal_idx})')
        axes[1].grid(True, alpha=0.3)

        output_path = os.path.join(output_dir, f'{prefix}{i:04d}.png')
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close(fig)

        file_paths.append(output_path)

    return file_paths
