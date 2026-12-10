# Photometric Stereo

A dependency-free Python implementation of calibrated Lambertian photometric
stereo. For each pixel, it solves the least-squares system

```text
I = albedo * max(dot(normal, light_direction), 0)
```

using the calibrated light directions to recover a unit surface normal and
diffuse albedo.

## Usage

```python
from photometric_stereo import photometric_stereo

# images: N grayscale images, each shaped height x width
# lights: N calibrated 3D light directions
result = photometric_stereo(images, lights, valid_samples=measurement_mask)

normal_map = result.normals  # height x width x 3
albedo_map = result.albedo   # height x width
valid_map = result.valid     # height x width
```

Light directions are normalized internally. Intensities should be linearized,
and the lighting powers should be equal or already compensated in the images.
Pass an optional `valid_samples` mask shaped like the image stack to exclude
cast shadows, saturated pixels, or other invalid observations. A pixel needs at
least three independent valid light directions. Invalid or rank-deficient
pixels return zero estimates and `valid=False`; globally rank-deficient light
sets raise `ValueError`.

## Tests

Run `python3 -m unittest -v` from this directory.
