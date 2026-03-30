"""
Synthetic microscopy image stack generator.

This module creates realistic synthetic microscopy data for
testing and validating autofocus algorithms.
"""

import os
from typing import List, Optional, Tuple, Callable

import numpy as np
import cv2


class StackGenerator:
    """
    Generates synthetic microscopy Z-stacks for testing.

    Creates realistic defocused image stacks with:
    - Configurable point spread function (PSF)
    - Various sample patterns (cells, particles, textures)
    - Realistic noise models

    Example:
        >>> generator = StackGenerator(resolution=(512, 512))
        >>> stack = generator.generate_cell_stack(num_frames=50)
    """

    def __init__(
        self,
        resolution: Tuple[int, int] = (512, 512),
        bit_depth: int = 8
    ):
        """
        Initialize stack generator.

        Args:
            resolution: Image resolution (width, height)
            bit_depth: Bit depth for output images
        """
        self.resolution = resolution
        self.bit_depth = bit_depth

    def gaussian_psf(self, size: int, sigma: float) -> np.ndarray:
        """
        Generate Gaussian point spread function.

        Args:
            size: Kernel size (should be odd)
            sigma: Standard deviation

        Returns:
            PSF kernel
        """
        ax = np.arange(-size // 2 + 1., size // 2 + 1.)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
        return kernel / kernel.sum()

    def diffraction_psf(
        self,
        size: int,
        wavelength: float = 550,
        numerical_aperture: float = 1.4,
        pixel_size: float = 0.1
    ) -> np.ndarray:
        """
        Generate diffraction-limited PSF (Airy pattern).

        Args:
            size: Kernel size
            wavelength: Light wavelength in nm
            numerical_aperture: Objective NA
            pixel_size: Pixel size in um

        Returns:
            PSF kernel
        """
        k = size // 2
        x = np.arange(-k, k + 1)
        y = np.arange(-k, k + 1)
        xx, yy = np.meshgrid(x, y)
        r = np.sqrt(xx**2 + yy**2)

        alpha = np.pi * numerical_aperture * r * pixel_size / wavelength
        alpha = np.maximum(alpha, 1e-10)

        kernel = (2 * np.j1(alpha) / alpha) ** 2
        kernel[k, k] = 1.0

        return kernel / kernel.sum()

    def apply_psf(
        self,
        image: np.ndarray,
        psf: np.ndarray,
        noise: bool = True,
        noise_std: float = 5.0
    ) -> np.ndarray:
        """
        Apply PSF to simulate defocus blur.

        Args:
            image: Sharp input image
            psf: Point spread function
            noise: Add Gaussian noise
            noise_std: Noise standard deviation

        Returns:
            Blurred image
        """
        blurred = cv2.filter2D(image, -1, psf)

        if noise:
            noise = np.random.normal(0, noise_std, image.shape)
            blurred = blurred + noise

        return np.clip(blurred, 0, 255).astype(np.uint8)

    def generate_cell_image(
        self,
        num_cells: int = 20,
        cell_radius: Tuple[int, int] = (10, 30),
        background: int = 30
    ) -> np.ndarray:
        """
        Generate synthetic cell microscopy image.

        Args:
            num_cells: Number of cells
            cell_radius: Min/max cell radius
            background: Background intensity

        Returns:
            Synthetic cell image
        """
        image = np.ones(self.resolution) * background

        for _ in range(num_cells):
            x = np.random.randint(0, self.resolution[1])
            y = np.random.randint(0, self.resolution[0])
            radius = np.random.randint(*cell_radius)
            intensity = np.random.randint(150, 250)

            cv2.circle(image, (x, y), radius, intensity, -1)

            gradient = np.random.rand() * 0.3 + 0.85
            image = (image * gradient).astype(np.uint8)

        return image

    def generate_particle_image(
        self,
        num_particles: int = 100,
        particle_size: int = 3,
        background: int = 20
    ) -> np.ndarray:
        """
        Generate synthetic particle/microbeads image.

        Args:
            num_particles: Number of particles
            particle_size: Particle radius
            background: Background intensity

        Returns:
            Synthetic particle image
        """
        image = np.ones(self.resolution) * background

        for _ in range(num_particles):
            x = np.random.randint(0, self.resolution[1])
            y = np.random.randint(0, self.resolution[0])
            intensity = np.random.randint(180, 255)

            cv2.circle(image, (x, y), particle_size, intensity, -1)

        return image

    def generate_texture_image(
        self,
        texture_type: str = "fibers"
    ) -> np.ndarray:
        """
        Generate synthetic texture (useful for testing).

        Args:
            texture_type: Type of texture ('fibers', 'grid', 'noise')

        Returns:
            Synthetic texture image
        """
        image = np.zeros(self.resolution, dtype=np.float32)

        if texture_type == "fibers":
            for _ in range(50):
                x1 = np.random.randint(0, self.resolution[1])
                y1 = np.random.randint(0, self.resolution[0])
                length = np.random.randint(50, 200)
                angle = np.random.uniform(0, np.pi)

                x2 = int(x1 + length * np.cos(angle))
                y2 = int(y1 + length * np.sin(angle))

                cv2.line(image, (x1, y1), (x2, y2), 255, np.random.randint(1, 3))

        elif texture_type == "grid":
            spacing = 20
            for i in range(0, self.resolution[0], spacing):
                cv2.line(image, (0, i), (self.resolution[1], i), 200, 1)
            for i in range(0, self.resolution[1], spacing):
                cv2.line(image, (i, 0), (i, self.resolution[0]), 200, 1)

        elif texture_type == "noise":
            image = np.random.randint(20, 100, self.resolution, dtype=np.uint8)
            image = cv2.GaussianBlur(image, (5, 5), 1)

        return image.astype(np.uint8)

    def generate_z_stack(
        self,
        sharp_image: np.ndarray,
        num_frames: int = 50,
        focus_range: Tuple[float, float] = (0, 10),
        psf_type: str = "gaussian",
        noise: bool = True,
        noise_std: float = 5.0,
        add_shot_noise: bool = True
    ) -> Tuple[List[np.ndarray], List[float]]:
        """
        Generate a defocus Z-stack from sharp image.

        Args:
            sharp_image: Input sharp image
            num_frames: Number of frames in stack
            focus_range: Min/max blur sigma
            psf_type: 'gaussian' or 'diffraction'
            noise: Add Gaussian noise
            noise_std: Noise standard deviation
            add_shot_noise: Add Poisson shot noise

        Returns:
            Tuple of (frame_list, blur_sigmas)
        """
        sigmas = np.linspace(focus_range[0], focus_range[1], num_frames)
        frames = []

        for sigma in sigmas:
            if psf_type == "gaussian":
                kernel_size = int(6 * sigma + 1) | 1
                psf = self.gaussian_psf(kernel_size, sigma)
            else:
                psf = self.diffraction_psf(kernel_size=21, sigma=sigma)

            frame = self.apply_psf(sharp_image, psf, noise, noise_std)

            if add_shot_noise and frame.max() > 0:
                frame = np.random.poisson(frame.astype(np.float32) / 255 * 10) / 10 * 255
                frame = np.clip(frame, 0, 255).astype(np.uint8)

            frames.append(frame)

        return frames, sigmas.tolist()

    def generate_cell_stack(
        self,
        num_frames: int = 50,
        num_cells: int = 30,
        focus_frame: int = 25,
        focus_width: float = 2.0
    ) -> Tuple[List[np.ndarray], List[float]]:
        """
        Generate cell microscopy stack with known optimal frame.

        Args:
            num_frames: Number of frames
            num_cells: Number of cells
            focus_frame: Frame that should be in focus
            focus_width: Width of focus peak

        Returns:
            Tuple of (frame_list, blur_sigmas)
        """
        sharp = self.generate_cell_image(num_cells=num_cells)

        blur_profile = np.exp(-((np.arange(num_frames) - focus_frame) ** 2) / (2 * focus_width ** 2))
        sigmas = blur_profile * 8

        frames = []
        for sigma in sigmas:
            if sigma < 0.1:
                frame = sharp.copy()
            else:
                kernel_size = int(6 * sigma + 1) | 1
                psf = self.gaussian_psf(kernel_size, sigma)
                frame = self.apply_psf(sharp, psf, noise=True, noise_std=3.0)

            frames.append(frame)

        return frames, sigmas.tolist()


def create_demo_stack(
    output_dir: str,
    stack_type: str = "cells",
    num_frames: int = 50,
    resolution: Tuple[int, int] = (512, 512)
) -> None:
    """
    Create and save a demo stack for testing.

    Args:
        output_dir: Output directory
        stack_type: Type of stack ('cells', 'particles', 'mixed')
        num_frames: Number of frames
        resolution: Image resolution
    """
    os.makedirs(output_dir, exist_ok=True)

    generator = StackGenerator(resolution=resolution)

    if stack_type == "cells":
        sharp = generator.generate_cell_image(num_cells=30)
        frames, sigmas = generator.generate_z_stack(
            sharp, num_frames=num_frames, focus_range=(0.5, 10)
        )
    elif stack_type == "particles":
        sharp = generator.generate_particle_image(num_particles=200)
        frames, sigmas = generator.generate_z_stack(
            sharp, num_frames=num_frames, focus_range=(0.5, 8)
        )
    else:
        sharp1 = generator.generate_cell_image(num_cells=20)
        sharp2 = generator.generate_particle_image(num_particles=100)
        sharp = cv2.addWeighted(sharp1, 0.6, sharp2, 0.4, 0)
        frames, sigmas = generator.generate_z_stack(
            sharp, num_frames=num_frames, focus_range=(0.5, 10)
        )

    for i, frame in enumerate(frames):
        output_path = os.path.join(output_dir, f"frame_{i:04d}.tif")
        cv2.imwrite(output_path, frame)

    print(f"Created {num_frames} frames in {output_dir}")
