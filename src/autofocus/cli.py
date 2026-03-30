"""
Command-line interface for autofocus microscopy tools.

Provides CLI commands for:
- Analyzing image stacks
- Running autofocus algorithms
- Generating synthetic data
- Creating visualizations
"""

import os
import sys
from pathlib import Path
from typing import Optional

import click
import numpy as np


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """
    Autofocus Microscopy Tools

    Contrast-based autofocus algorithms for microscopy image stacks.
    """
    pass


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--method", "-m",
    type=click.Choice(["laplacian", "tenengrad", "brenner"]),
    default="laplacian",
    help="Focus metric method"
)
@click.option(
    "--top-k", "-k",
    type=int,
    default=5,
    help="Number of top frames to report"
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    help="Output file for results"
)
@click.option(
    "--plot",
    type=click.Path(),
    help="Output path for focus curve plot"
)
def analyze(input_path: str, method: str, top_k: int, output: Optional[str], plot: Optional[str]):
    """
    Analyze image stack and find optimal focus frame.
    """
    from autofocus.stack import ImageStack
    from autofocus.visualization import plot_focus_curve

    click.echo(f"Loading stack from: {input_path}")

    stack = ImageStack.from_directory(os.path.join(input_path, "*"))
    click.echo(f"Loaded {len(stack)} frames")

    click.echo(f"Computing focus scores using {method}...")
    indices, scores = stack.get_focus_curve(method)

    if plot:
        plot_focus_curve(
            scores,
            indices=indices,
            title=f"Focus Analysis - {method.capitalize()}",
            output_path=plot,
            method=method.capitalize()
        )
        click.echo(f"Plot saved to: {plot}")

    optimal = stack.find_optimal(method, top_k=top_k)

    click.echo(f"\n{'='*50}")
    click.echo(f"Optimal Frame(s) using {method.upper()}):")
    click.echo(f"{'='*50}")

    if top_k == 1:
        click.echo(f"  Frame {optimal[0]}: Score = {optimal[1]:.2f}")
    else:
        for idx, score in optimal:
            click.echo(f"  Frame {idx}: Score = {score:.2f}")

    if output:
        with open(output, 'w') as f:
            f.write(f"# Focus Analysis Results\n")
            f.write(f"# Method: {method}\n")
            f.write(f"# Total Frames: {len(stack)}\n\n")
            f.write("frame_index,focus_score\n")
            for idx, score in zip(indices, scores):
                f.write(f"{idx},{score:.4f}\n")
        click.echo(f"\nResults saved to: {output}")


@cli.command()
@click.argument("output_dir", type=click.Path())
@click.option(
    "--type", "-t",
    "stack_type",
    type=click.Choice(["cells", "particles", "mixed"]),
    default="cells",
    help="Type of synthetic stack"
)
@click.option(
    "--frames", "-n",
    type=int,
    default=50,
    help="Number of frames"
)
@click.option(
    "--resolution", "-r",
    type=int,
    default=512,
    help="Image resolution (square)"
)
def generate(output_dir: str, stack_type: str, frames: int, resolution: int):
    """
    Generate synthetic microscopy stack for testing.
    """
    from autofocus.generator import create_demo_stack

    click.echo(f"Generating {stack_type} stack with {frames} frames...")
    create_demo_stack(
        output_dir,
        stack_type=stack_type,
        num_frames=frames,
        resolution=(resolution, resolution)
    )
    click.echo("Done!")


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--method", "-m",
    type=click.Choice(["laplacian", "tenengrad", "brenner"]),
    default="laplacian",
    help="Focus metric"
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    help="Output image path"
)
def compare_methods(input_path: str, method: str, output: Optional[str]):
    """
    Compare multiple focus metrics on a stack.
    """
    from autofocus.stack import ImageStack
    from autofocus.visualization import compare_methods

    click.echo(f"Loading stack from: {input_path}")

    stack = ImageStack.from_directory(os.path.join(input_path, "*"))
    click.echo(f"Loaded {len(stack)} frames")

    methods = ["laplacian", "tenengrad", "brenner"]

    click.echo(f"Comparing methods: {', '.join(methods)}...")

    output_path = output or "method_comparison.png"

    compare_methods(stack, methods, output_path)

    click.echo(f"Comparison plot saved to: {output_path}")


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--method", "-m",
    type=click.Choice(["laplacian", "tenengrad", "brenner"]),
    default="laplacian",
    help="Focus metric"
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    help="Output directory for frames"
)
def visualize_stack(input_path: str, method: str, output: Optional[str]):
    """
    Create visualization comparing frames in a stack.
    """
    from autofocus.stack import ImageStack
    from autofocus.visualization import visualize_stack_comparison

    click.echo(f"Loading stack from: {input_path}")

    stack = ImageStack.from_directory(os.path.join(input_path, "*"))
    click.echo(f"Loaded {len(stack)} frames")

    scores = stack.compute_focus_scores(method)
    optimal_idx = stack.find_optimal(method)[0]

    output_path = output or "stack_comparison.png"

    visualize_stack_comparison(
        stack.frames,
        scores,
        optimal_idx,
        output_path,
        max_frames=6
    )

    click.echo(f"Visualization saved to: {output_path}")


@cli.command()
@click.argument("input_image", type=click.Path(exists=True))
@click.option(
    "--method", "-m",
    type=click.Choice(["laplacian", "tenengrad", "brenner", "normalized_laplacian",
                      "variance_of_gradient", "image_entropy", "unsharp_mask"]),
    default="laplacian",
    help="Focus metric"
)
def score_image(input_image: str, method: str):
    """
    Compute focus score for a single image.
    """
    import cv2
    from autofocus.algorithm import laplacian_variance, tenengrad, brenner
    from autofocus.metrics import compare_metrics

    click.echo(f"Loading image: {input_image}")

    img = cv2.imread(input_image)

    if img is None:
        click.echo("Error: Could not load image", err=True)
        sys.exit(1)

    click.echo(f"Image shape: {img.shape}")

    methods_dict = {
        "laplacian": laplacian_variance,
        "tenengrad": tenengrad,
        "brenner": brenner,
    }

    if method in methods_dict:
        score = methods_dict[method](img)
        click.echo(f"\n{method.upper()} Focus Score: {score:.2f}")
    else:
        scores = compare_metrics(img, [method])
        click.echo(f"\n{method.upper()} Focus Score: {list(scores.values())[0]:.2f}")


@cli.command()
@click.option(
    "--output-dir", "-o",
    type=click.Path(),
    default="demo_output",
    help="Output directory"
)
@click.option(
    "--frames", "-n",
    type=int,
    default=30,
    help="Number of frames"
)
def demo(output_dir: str, frames: int):
    """
    Run a complete demo of the autofocus system.
    """
    from autofocus.generator import StackGenerator

    click.echo("=" * 50)
    click.echo("Autofocus Microscopy Demo")
    click.echo("=" * 50)

    click.echo("\n1. Generating synthetic cell stack...")
    os.makedirs(output_dir, exist_ok=True)

    generator = StackGenerator(resolution=(256, 256))
    sharp = generator.generate_cell_image(num_cells=20)
    frames_list, sigmas = generator.generate_z_stack(
        sharp, num_frames=frames, focus_range=(0.5, 8)
    )

    stack_dir = os.path.join(output_dir, "generated_stack")
    os.makedirs(stack_dir, exist_ok=True)

    for i, frame in enumerate(frames_list):
        cv2.imwrite(os.path.join(stack_dir, f"frame_{i:04d}.tif"), frame)

    click.echo(f"   Generated {frames} frames in {stack_dir}")

    click.echo("\n2. Analyzing stack with Laplacian variance...")
    from autofocus.stack import ImageStack

    stack = ImageStack.from_directory(os.path.join(stack_dir, "*"))
    idx, score = stack.find_optimal(method="laplacian")

    click.echo(f"   Optimal frame: {idx} (score: {score:.2f})")

    click.echo("\n3. Generating visualizations...")
    from autofocus.visualization import plot_focus_curve

    plot_focus_curve(
        stack.compute_focus_scores("laplacian"),
        output_path=os.path.join(output_dir, "focus_curve.png"),
        title="Demo: Focus Score Curve"
    )

    click.echo(f"   Saved focus_curve.png")

    click.echo("\n" + "=" * 50)
    click.echo("Demo complete!")
    click.echo("=" * 50)


def main():
    """Entry point for CLI."""
    cli()


if __name__ == "__main__":
    main()
