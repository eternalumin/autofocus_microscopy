# Algorithm Explanation

## Focus Metrics

### Laplacian Variance

The Laplacian operator is a second-order derivative operator that highlights regions of rapid intensity change (edges). For an in-focus image, edges are sharp and the Laplacian response has high variance. Blurred images have smoother transitions, resulting in lower variance.

**Mathematical Formulation:**
```
L = Laplacian(image)
focus_score = variance(L)
```

**Advantages:**
- High sensitivity to blur
- Computationally efficient
- Works well with various image types

### Tenengrad

Tenengrad uses the magnitude of image gradients, typically computed with Sobel operators. Sharp images have larger gradient magnitudes at edges.

**Mathematical Formulation:**
```
Gx = Sobel_x(image)
Gy = Sobel_y(image)
G = sqrt(Gx² + Gy²)
focus_score = sum(G²)
```

### Brenner Gradient

The Brenner gradient is computed as the squared difference between pixels separated by two columns. Simple yet effective for detecting defocus blur.

**Mathematical Formulation:**
```
focus_score = sum((I(x+2,y) - I(x,y))²)
```

## Autofocus Strategies

### Full Scan
Evaluate every frame in the Z-stack and select the one with maximum focus score.

### Binary Search
Divide the search range in thirds, compare focus scores, and eliminate the section with lower focus. O(log n) complexity.

### Hill Climbing
Start from an initial position, move in the direction of increasing focus score. Converges quickly for unimodal focus curves.

## Performance Considerations

1. **ROI Selection**: Compute focus on a smaller region of interest
2. **Downsampling**: Reduce image size before computing focus
3. **Parallel Processing**: Use multiprocessing for large stacks
4. **Caching**: Store computed focus scores for reuse

## References

1. Santos, A., et al. "Autofocusing in digital microscopy." Pattern Recognition (1997)
2. Sun, Y., et al. "Autofocus algorithms evaluation." SPIE (2005)
