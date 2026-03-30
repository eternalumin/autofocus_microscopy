# Autofocus Microscopy

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/OpenCV-4.8+-orange.svg" alt="OpenCV">
  <img src="https://img.shields.io/badge/NumPy-1.24+-cyan.svg" alt="NumPy">
</p>

> Contrast-based autofocus algorithms for microscopy image stacks using Laplacian variance and other focus metrics.

---

## Overview

This project implements **contrast-based autofocus** for microscopy Z-stacks using state-of-the-art focus measurement algorithms. It identifies the sharpest frames from multi-layer image stacks, enabling rapid focusing in diagnostic imaging systems.

### Key Features

- **Multiple Focus Metrics**: Laplacian Variance, Tenengrad, Brenner Gradient, and more
- **Z-Stack Processing**: Efficient handling of 100+ frame microscopy stacks
- **Camera Simulation**: Realistic camera acquisition pipeline for algorithm testing
- **Synthetic Data Generation**: Create test data with known ground truth
- **Interactive Visualization**: Generate focus curves, heatmaps, and comparison plots
- **Production-Ready CLI**: Full command-line interface for easy integration

---

## Installation

```bash
# Clone the repository
git clone https://github.com/eternalumin/autofocus_microscopy.git
cd autofocus_microscopy

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

---

## Quick Start

### Command Line Interface

```bash
# Analyze a stack of microscopy images
autofocus analyze /path/to/z-stack --method laplacian --top-k 5

# Generate synthetic test data
autofocus generate ./data/demo --type cells --frames 50

# Compare different focus metrics
autofocus compare-methods /path/to/z-stack --output comparison.png

# Score a single image
autofocus score-image microscopy.tif --method laplacian

# Run complete demo
autofocus demo
```

### Python API

```python
from autofocus import ImageStack, find_optimal_frame, laplacian_variance
import cv2

# Load image stack
stack = ImageStack.from_directory("data/z-stack/*.tif")

# Find optimal frame
optimal_idx, score = stack.find_optimal(method="laplacian")
print(f"Optimal frame: {optimal_idx}, Score: {score:.2f}")

# Get focus curve for visualization
indices, scores = stack.get_focus_curve(method="laplacian")

# Compute focus on single image
img = cv2.imread("frame.tif", cv2.IMREAD_GRAYSCALE)
score = laplacian_variance(img)
```

---

## How It Works

### Focus Metrics

The autofocus algorithm uses **contrast-based** measures to evaluate image sharpness:

| Method | Description | Best For |
|--------|-------------|----------|
| **Laplacian Variance** | Measures variance of Laplacian operator | General purpose, recommended |
| **Tenengrad** | Sum of squared Sobel gradients | Edge-heavy samples |
| **Brenner** | Squared gradient at 2-pixel offset | Computational efficiency |

```
┌─────────────────────────────────────────────────────────────┐
│                    Autofocus Pipeline                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   ┌──────────┐    ┌─────────────┐    ┌──────────────────┐  │
│   │  Z-Stack │ -> │ Focus Score │ -> │ Find Maximum     │  │
│   │ (100+    │    │ Computation │    │ (Optimal Frame) │  │
│   │  frames) │    │ (Laplacian) │    │                  │  │
│   └──────────┘    └─────────────┘    └──────────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
autofocus_microscopy/
├── src/autofocus/
│   ├── algorithm.py       # Core focus metrics (Laplacian, Tenengrad, Brenner)
│   ├── stack.py           # ImageStack class for Z-stack processing
│   ├── metrics.py         # Extended focus metrics
│   ├── visualization.py   # Plotting and visualization tools
│   ├── simulator.py       # Camera acquisition simulation
│   ├── generator.py       # Synthetic microscopy data
│   └── cli.py             # Command-line interface
├── tests/
│   ├── test_algorithm.py
│   ├── test_stack.py
│   └── test_simulator.py
├── docs/
│   ├── architecture.md
│   └── algorithm_explanation.md
├── examples/
│   └── demo_notebook.ipynb
└── README.md
```

---

## Visualization Examples

### Focus Score Curve

```
Focus Score
    │
 5000│                    ╭───╮
    │                 ╭──╯   ╰──╮
 4000│              ╭─╯         ╰─╮
    │           ╭─╯             ╰─╮
 3000│        ╭─╯                 ╰─╮
    │      ╭─╯                     ╰─╮
 2000│    ╭╯                         ╰╮
    │   ╭╯                           ╰╮
 1000│──╯                               ╰──
    │
    └────────────────────────────────────────
    0    10   20   30   40   50   60   70
                    Frame Index
```

---

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/autofocus --cov-report=html

# Run specific test file
pytest tests/test_algorithm.py -v
```

---

## Use Cases

1. **Diagnostic Imaging**: Rapid focusing in medical microscopy
2. **Live Cell Imaging**: Real-time focus tracking during time-lapse
3. **Slide Scanning**: Automated focus mapping for whole slide imaging
4. **Research**: Focus quality assessment for publication

---

## Dependencies

- **Python** 3.8+
- **OpenCV** 4.8+ - Image processing
- **NumPy** 1.24+ - Numerical operations
- **Matplotlib** 3.7+ - Visualization
- **Click** 8.1+ - CLI framework
- **tqdm** 4.65+ - Progress bars

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## License

MIT License - See [LICENSE](LICENSE) for details.

---

## Citation

If you use this software in your research, please cite:

```bibtex
@software{autofocus_microscopy,
  author = {eternalumin},
  title = {Autofocus Microscopy},
  year = {2025},
  url = {https://github.com/eternalumin/autofocus_microscopy}
}
```

---

## Contact

- GitHub Issues: [https://github.com/eternalumin/autofocus_microscopy/issues](https://github.com/eternalumin/autofocus_microscopy/issues)

---

<p align="center">
  <strong>Built with OpenCV, NumPy, and Python</strong>
</p>
