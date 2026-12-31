"""The image operations of dashcv/filters.py against OpenCV, which DASH used before."""
import cv2
import numpy as np
import pytest

from dashengine import filters as F


def photo(h=160, w=211, seed=0):
    x = np.random.default_rng(seed).integers(0, 256, (h, w), np.uint8)
    return cv2.normalize(cv2.GaussianBlur(x, (0, 0), 1.5), None, 0, 255, cv2.NORM_MINMAX)


@pytest.mark.parametrize("r", [1, 3, 12])
@pytest.mark.parametrize("shape", [(160, 211), (9, 40), (40, 7)])
def test_blur_equals_opencv(r, shape):
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / (r / 3)) ** 2).astype(np.float32)
    k /= k.sum()
    im = photo(*shape).astype(np.float32) / 255
    np.testing.assert_allclose(F.blur(im, k), cv2.sepFilter2D(im, cv2.CV_32F, k, k, borderType=cv2.BORDER_REPLICATE), atol=1e-6)


@pytest.mark.parametrize("centre", [True, False])
def test_neighbour_max_equals_opencv(centre):
    v, ring = np.random.default_rng(1).normal(size=(50, 61)).astype(np.float32), np.ones((3, 3), np.uint8)
    ring[1, 1] = centre
    assert np.array_equal(F.neighbour_max(v, centre), cv2.dilate(v, ring))
