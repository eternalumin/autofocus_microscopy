# Architecture Documentation

## System Overview

The autofocus microscopy system is designed as a modular package with clear separation of concerns:

```
┌─────────────────────────────────────────────────────────────┐
│                    CLI Interface                             │
│                  (autofocus.cli)                             │
└─────────────────────────────────────────────────────────────┘
                            │
┌─────────────────────────────────────────────────────────────┐
│                    Core Modules                               │
├──────────────┬──────────────┬──────────────┬───────────────┤
│  algorithm   │    stack     │   metrics    │visualization  │
│              │              │              │               │
│ - laplacian  │ - ImageStack │ - ext. metrics│ - plots      │
│ - tenengrad  │ - from_files │ - comparison │ - heatmaps    │
│ - brenner    │ - focus APIs │               │               │
└──────────────┴──────────────┴──────────────┴───────────────┘
                            │
┌─────────────────────────────────────────────────────────────┐
│                   Simulation Layer                            │
├─────────────────────┬────────────────────────────────────────┤
│     simulator       │            generator                  │
│                     │                                        │
│ - CameraSimulator   │ - synthetic Z-stacks                   │
│ - FocusScanner      │ - PSF models                           │
│ - noise models      │ - cell/particle images                 │
└─────────────────────┴────────────────────────────────────────┘
```

## Module Descriptions

### algorithm.py
Core focus measure implementations using OpenCV and NumPy.

### stack.py
ImageStack class handles loading, caching, and focus analysis of Z-stacks.

### metrics.py
Extended focus metrics beyond the core three.

### visualization.py
Matplotlib-based plotting functions for analysis.

### simulator.py
Camera acquisition simulation for testing autofocus algorithms.

### generator.py
Synthetic microscopy data generation.

## Design Decisions

1. **Lazy Loading**: Images can be loaded on-demand to handle large stacks
2. **Caching**: Focus scores are cached to avoid recomputation
3. **Type Hints**: Full type annotations for IDE support
4. **Plugin Architecture**: Easy to add new focus metrics
