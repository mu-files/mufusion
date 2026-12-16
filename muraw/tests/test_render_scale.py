# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files

"""A ``scale`` that no page of the file has. ``DngFile.render_raw``
resizes the camera data before the render when an axis shrinks, and the
rendered image after it when both grow. ``create_dng_from_page`` resizes
the camera data it writes. Each resize takes the area mean on an axis
that shrinks and bilinear on one that grows."""

import numpy as np
import pytest
from synthetic_dng import rgb_ramp, stored_samples, write_synthetic_dng

from muraw.dngio import DngFile, create_dng_from_page

HEIGHT, WIDTH = 64, 96


def _write(path, unit):
    """A one-page linear-raw DNG of the float32 samples ``unit``."""
    return write_synthetic_dng(path, stored_samples(unit, "float32"), "LINEAR_RAW")


def _render(path, scale=None):
    with DngFile(path) as dng:
        return dng.render_raw(output_dtype=np.uint8, scale=scale).realize()


def test_a_shrink_renders_the_area_mean_of_the_camera_data(tmp_path):
    """At scale 0.5 the render is the render of the 2 x 2 block means of
    the file's samples, within one code."""
    unit = rgb_ramp(HEIGHT, WIDTH)
    halves = unit.reshape(HEIGHT // 2, 2, WIDTH // 2, 2, 3).mean(axis=(1, 3))
    got = _render(_write(tmp_path / "full.dng", unit), scale=0.5)
    expected = _render(_write(tmp_path / "half.dng", halves))
    assert got.shape == (HEIGHT // 2, WIDTH // 2, 3)
    assert np.abs(got.astype(np.int64) - expected.astype(np.int64)).max() <= 1


def test_a_grow_resizes_the_render_as_opencv_linear(tmp_path):
    """At scale 1.5 the render is the full render grown as
    ``cv2.INTER_LINEAR`` grows it, within one code."""
    cv2 = pytest.importorskip("cv2")
    path = _write(tmp_path / "full.dng", rgb_ramp(HEIGHT, WIDTH))
    got = _render(path, scale=1.5)
    full = _render(path)
    size = (WIDTH * 3 // 2, HEIGHT * 3 // 2)
    expected = cv2.resize(full, size, interpolation=cv2.INTER_LINEAR)
    assert got.shape == expected.shape
    assert np.abs(got.astype(np.int64) - expected.astype(np.int64)).max() <= 1


def test_a_write_shrinks_to_the_area_mean_of_the_camera_data(tmp_path):
    """At scale 0.25 the written camera data is the 4 x 4 block means of
    the file's. A bilinear shrink reads only the middle 2 x 2 of each
    block, which differs on the ramp's texture."""
    unit = rgb_ramp(HEIGHT, WIDTH).astype(np.float32)
    with DngFile(_write(tmp_path / "full.dng", unit)) as dng:
        written = create_dng_from_page(dng.get_main_page(), scale=0.25)
    camera = written.get_camera_raw(working_dtype=np.float32).realize()
    quarters = unit.reshape(HEIGHT // 4, 4, WIDTH // 4, 4, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(camera, quarters, rtol=1e-6, atol=1e-6)
