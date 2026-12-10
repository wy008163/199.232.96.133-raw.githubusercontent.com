"""Calibrated Lambertian photometric stereo using pure Python.

The public :func:`photometric_stereo` function takes a stack of grayscale
images and corresponding light directions, and estimates a surface normal and
albedo at each pixel by solving a per-pixel least-squares system.
"""

from dataclasses import dataclass
import math
from typing import Sequence


Vector3 = tuple[float, float, float]


@dataclass(frozen=True)
class PhotometricStereoResult:
    """Estimated maps. Invalid pixels contain zero normals and zero albedo."""

    normals: list[list[list[float]]]
    albedo: list[list[float]]
    valid: list[list[bool]]


def _materialize_images(images: Sequence[Sequence[Sequence[float]]]) -> list[list[list[float]]]:
    try:
        stack = [[[float(value) for value in row] for row in image] for image in images]
    except (TypeError, ValueError) as exc:
        raise ValueError("images must be a stack of rectangular 2D grayscale images") from exc

    if len(stack) < 3:
        raise ValueError("at least three images are required")
    height = len(stack[0])
    if height == 0:
        raise ValueError("images must not be empty")
    width = len(stack[0][0]) if stack[0][0] else 0
    if width == 0:
        raise ValueError("images must not be empty")

    for image in stack:
        if len(image) != height or any(len(row) != width for row in image):
            raise ValueError("all images must have the same non-empty height and width")
        if any(not math.isfinite(value) for row in image for value in row):
            raise ValueError("image intensities must be finite")
    return stack


def _normalize_lights(light_directions: Sequence[Sequence[float]], count: int) -> list[Vector3]:
    try:
        lights = [tuple(float(component) for component in light) for light in light_directions]
    except (TypeError, ValueError) as exc:
        raise ValueError("light_directions must contain 3D vectors") from exc
    if len(lights) != count:
        raise ValueError("the number of light directions must match the number of images")

    normalized: list[Vector3] = []
    for light in lights:
        if len(light) != 3 or any(not math.isfinite(component) for component in light):
            raise ValueError("each light direction must contain three finite values")
        largest = max(abs(component) for component in light)
        if largest == 0.0:
            raise ValueError("light directions must be non-zero")
        scaled = tuple(component / largest for component in light)
        length = math.sqrt(sum(component * component for component in scaled))
        normalized.append(tuple(component / length for component in scaled))
    return normalized


def _solve_3x3(matrix: list[list[float]], vector: list[float]) -> list[float] | None:
    """Solve a 3x3 system with pivoting; return None when it is rank deficient."""
    augmented = [matrix[row][:] + [vector[row]] for row in range(3)]
    scale = max(abs(value) for row in matrix for value in row)
    tolerance = max(1.0, scale) * 1e-12

    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) <= tolerance:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        for item in range(column, 4):
            augmented[column][item] /= divisor
        for row in range(3):
            if row == column:
                continue
            factor = augmented[row][column]
            for item in range(column, 4):
                augmented[row][item] -= factor * augmented[column][item]
    return [augmented[row][3] for row in range(3)]


def photometric_stereo(
    images: Sequence[Sequence[Sequence[float]]],
    light_directions: Sequence[Sequence[float]],
    *,
    valid_samples: Sequence[Sequence[Sequence[bool]]] | None = None,
    epsilon: float = 1e-8,
) -> PhotometricStereoResult:
    """Estimate per-pixel surface normals and diffuse albedo.

    Args:
        images: ``N`` grayscale images with the same ``height x width`` shape.
            Image values should be linear intensities (not gamma-encoded).
        light_directions: One calibrated 3D direction per image. Directions are
            normalized internally; light powers must be equal or already
            accounted for in the image intensities.
        valid_samples: Optional boolean ``N x height x width`` mask. Set a
            sample to false to exclude it (for example, a cast shadow or a
            saturated observation). A pixel needs at least three independent
            valid light directions.
        epsilon: Minimum estimated albedo for a pixel to be marked valid.

    Returns:
        A :class:`PhotometricStereoResult`. ``normals`` has shape
        ``height x width x 3`` and contains unit vectors; ``albedo`` and
        ``valid`` have shape ``height x width``. Rank-deficient or near-zero
        pixels are marked invalid and contain zero estimates.

    Raises:
        ValueError: If shapes, light directions, or numeric values are invalid,
            or if all supplied light directions are rank deficient.

    The Lambertian model is ``I = albedo * max(dot(normal, light), 0)``.
    Shadows are not inferred automatically: exclude shadowed observations with
    ``valid_samples`` to avoid biasing the least-squares fit.
    """
    try:
        epsilon = float(epsilon)
    except (TypeError, ValueError) as exc:
        raise ValueError("epsilon must be a finite positive number") from exc
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be a finite positive number")

    stack = _materialize_images(images)
    image_count = len(stack)
    height = len(stack[0])
    width = len(stack[0][0])
    lights = _normalize_lights(light_directions, image_count)

    try:
        samples = (
            [[[True for _ in range(width)] for _ in range(height)] for _ in range(image_count)]
            if valid_samples is None
            else [[[bool(value) for value in row] for row in image] for image in valid_samples]
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("valid_samples must be a boolean stack matching images") from exc
    if (
        len(samples) != image_count
        or any(len(image) != height for image in samples)
        or any(len(row) != width for image in samples for row in image)
    ):
        raise ValueError("valid_samples must have the same N x height x width shape as images")

    full_matrix = [[sum(light[row] * light[column] for light in lights) for column in range(3)] for row in range(3)]
    if _solve_3x3(full_matrix, [1.0, 1.0, 1.0]) is None:
        raise ValueError("light directions must span three dimensions")

    normals = [[[0.0, 0.0, 0.0] for _ in range(width)] for _ in range(height)]
    albedo = [[0.0 for _ in range(width)] for _ in range(height)]
    valid = [[False for _ in range(width)] for _ in range(height)]

    for y in range(height):
        for x in range(width):
            selected = [index for index in range(image_count) if samples[index][y][x]]
            if len(selected) < 3:
                continue

            matrix = [[0.0] * 3 for _ in range(3)]
            right_hand_side = [0.0] * 3
            for index in selected:
                light = lights[index]
                intensity = stack[index][y][x]
                for row in range(3):
                    right_hand_side[row] += light[row] * intensity
                    for column in range(3):
                        matrix[row][column] += light[row] * light[column]

            scaled_normal = _solve_3x3(matrix, right_hand_side)
            if scaled_normal is None:
                continue
            magnitude = math.sqrt(sum(component * component for component in scaled_normal))
            if not math.isfinite(magnitude) or magnitude <= epsilon:
                continue

            normals[y][x] = [component / magnitude for component in scaled_normal]
            albedo[y][x] = magnitude
            valid[y][x] = True

    return PhotometricStereoResult(normals=normals, albedo=albedo, valid=valid)


__all__ = ["PhotometricStereoResult", "photometric_stereo"]
