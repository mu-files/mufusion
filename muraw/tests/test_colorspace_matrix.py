# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files

import itertools

import numpy as np
import pytest

from muraw.raw_render import compute_colorspace_matrix
from muraw.splines import ColorSpace

_LINEAR_SPACES = (
    ColorSpace.PROPHOTO_LINEAR,
    ColorSpace.ADOBERGB_LINEAR,
    ColorSpace.SRGB_LINEAR,
)


@pytest.mark.parametrize(
    ("source", "dest"),
    list(itertools.permutations(_LINEAR_SPACES, 2)),
    ids=lambda space: space.name,
)
def test_white_and_gray_stay_neutral(source: ColorSpace, dest: ColorSpace) -> None:
    """Each space's white maps to the other's, and a gray to the same gray.

    The matrices come from the DNG SDK to four or seven digits, so a white
    lands within 1e-3 of white, not exactly on it.
    """
    matrix = compute_colorspace_matrix(source, dest)
    assert matrix is not None
    np.testing.assert_allclose(matrix @ np.ones(3), np.ones(3), atol=1e-3)
    np.testing.assert_allclose(matrix @ np.full(3, 0.18), np.full(3, 0.18), atol=2e-4)


@pytest.mark.parametrize("space", _LINEAR_SPACES, ids=lambda space: space.name)
def test_a_curved_space_shares_its_linear_matrix(space: ColorSpace) -> None:
    """A space's curve changes no matrix: each pair is its linear spaces' pair."""
    for other in _LINEAR_SPACES:
        if other == space:
            continue
        np.testing.assert_array_equal(
            compute_colorspace_matrix(space.to_gamma(), other.to_gamma()),
            compute_colorspace_matrix(space, other),
        )
