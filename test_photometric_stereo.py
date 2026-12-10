import math
import unittest

from photometric_stereo import photometric_stereo


class PhotometricStereoTests(unittest.TestCase):
    def test_recovers_normals_and_albedo(self):
        lights = [
            (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1),
        ]
        true_normals = [(0.2, 0.3, math.sqrt(0.87)), (0.4, 0.1, math.sqrt(0.83))]
        albedos = [0.7, 1.3]
        images = [[] for _ in lights]
        masks = [[] for _ in lights]

        for light_index, light in enumerate(lights):
            image_row, mask_row = [], []
            for normal, albedo in zip(true_normals, albedos):
                dot = sum(a * b for a, b in zip(light, normal))
                image_row.append(albedo * max(0.0, dot))
                mask_row.append(dot > 0.0)
            images[light_index].append(image_row)
            masks[light_index].append(mask_row)

        result = photometric_stereo(images, lights, valid_samples=masks)
        for x, expected in enumerate(true_normals):
            self.assertTrue(result.valid[0][x])
            self.assertAlmostEqual(result.albedo[0][x], albedos[x], places=10)
            for actual, component in zip(result.normals[0][x], expected):
                self.assertAlmostEqual(actual, component, places=10)

    def test_omitting_degenerate_pixel_samples_marks_pixel_invalid(self):
        lights = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]
        images = [[[0.0]], [[0.0]], [[0.0]], [[0.0]], [[1.0]]]
        masks = [[[False]], [[False]], [[False]], [[False]], [[True]]]
        result = photometric_stereo(images, lights, valid_samples=masks)
        self.assertFalse(result.valid[0][0])
        self.assertEqual(result.albedo[0][0], 0.0)
        self.assertEqual(result.normals[0][0], [0.0, 0.0, 0.0])

    def test_rejects_rank_deficient_lighting(self):
        images = [[[1.0]], [[2.0]], [[3.0]]]
        with self.assertRaisesRegex(ValueError, "span three dimensions"):
            photometric_stereo(images, [(1, 0, 0), (2, 0, 0), (3, 0, 0)])

    def test_rejects_mismatched_image_dimensions(self):
        images = [[[1.0]], [[1.0, 2.0]], [[0.0]]]
        with self.assertRaisesRegex(ValueError, "same non-empty"):
            photometric_stereo(images, [(1, 0, 0), (0, 1, 0), (0, 0, 1)])

    def test_normalizes_non_unit_light_vectors(self):
        images = [[[0.4]], [[0.6]], [[0.8]]]
        result = photometric_stereo(images, [(2, 0, 0), (0, 3, 0), (0, 0, 4)])
        self.assertTrue(result.valid[0][0])
        self.assertAlmostEqual(result.albedo[0][0], math.sqrt(0.4**2 + 0.6**2 + 0.8**2))
        self.assertAlmostEqual(result.normals[0][0][0], 0.4 / math.sqrt(1.16))

    def test_rejects_non_positive_epsilon(self):
        images = [[[1.0]], [[1.0]], [[1.0]]]
        with self.assertRaisesRegex(ValueError, "epsilon"):
            photometric_stereo(images, [(1, 0, 0), (0, 1, 0), (0, 0, 1)], epsilon=0)

    def test_rejects_mask_shape_mismatch(self):
        images = [[[1.0]], [[1.0]], [[1.0]]]
        with self.assertRaisesRegex(ValueError, "same N x height x width"):
            photometric_stereo(
                images,
                [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
                valid_samples=[[[True]]],
            )


if __name__ == "__main__":
    unittest.main()
