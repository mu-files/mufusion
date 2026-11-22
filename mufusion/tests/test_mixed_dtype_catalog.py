"""Every catalog op with two or more array inputs, called on arrays of
every pair of dtypes: one node that reads the arrays as given,
with NumPy's result dtype (float32 for float64); or NumPy's exception;
or ``NotImplementedError`` where NumPy's result is a dtype mu does not
hold. Python casting an operand, as a ``cast_dtype`` node or by
converting a source's data, gives the op another array and fails. An op
added to the catalog is checked the day it is added."""

from __future__ import annotations

import numpy as np
import pytest

import mufusion as mu
import mufusion._engines.ops as catalog
from mufusion._engines.ops import CatalogOp

_DTYPES = (np.bool_, np.uint8, np.uint16, np.float16, np.float32)
_MU_DTYPES = tuple(np.dtype(dtype) for dtype in _DTYPES)

# Ops whose Python function is not named for the op, with the call that
# reaches it from two arrays.
_CALLS = {
    "composite": lambda lib, first, second: lib.concatenate([first, second], axis=-1),
}

# Ops with two array inputs that are not NumPy functions, so there is no
# NumPy result to compare with.
_NOT_NUMPY = {
    "apply_gain_map": "a DNG gain map, with no NumPy counterpart",
    "rgb_apply_gain_table_map": "a DNG gain table map, with no NumPy counterpart",
}

# Temporary: goes away in step 8 of mufusion-engine's
# docs/mixed-dtype-ops-plan.md. Python casts an operand of these ops on a
# mixed pair; the test checks that it still does, so an op the engine
# learns to read fails until it leaves this set.
_CASTS_IN_PYTHON = {
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "left_shift",
    "right_shift",
}


def _ops_with_two_arrays() -> list[str]:
    """The name of every catalog op with two or more array inputs."""
    specs = (getattr(catalog, name) for name in dir(catalog))
    return sorted(
        spec.meta.name
        for spec in specs
        if isinstance(spec, CatalogOp) and (spec.n_inputs >= 2 or spec.variable_input)
    )


def _checked_ops() -> list[str]:
    return [name for name in _ops_with_two_arrays() if name not in _NOT_NUMPY]


def _call(lib, name, first, second):
    """Op ``name`` of ``first`` and ``second``, through ``lib``."""
    if name in _CALLS:
        return _CALLS[name](lib, first, second)
    return getattr(lib, name)(first, second)


def _values(dtype, low):
    """Whole numbers from ``low`` to ``low + 4``, which every dtype holds
    and every shift count takes. A bool alternates."""
    values = low + np.arange(5 * 7 * 3).reshape(5, 7, 3) % 5
    if dtype is np.bool_:
        return values % 2 == 0
    return values.astype(dtype)


def _reads_as_given(result: mu.Array, *arrays: mu.Array) -> bool:
    """Whether ``result`` is a node with each of ``arrays`` itself among
    its inputs. The op may be another one that gives NumPy's result, as
    ``logical_or`` does for ``add`` of two bools."""
    node = result._node
    if node is None:
        return False
    return all(any(given is array for given in node.inputs) for array in arrays)


def test_every_op_with_two_arrays_is_checked():
    """A new op with two array inputs either has a NumPy function of its
    name or a call in ``_CALLS``, or is in ``_NOT_NUMPY`` with a reason."""
    unchecked = [
        name for name in _checked_ops() if name not in _CALLS and not hasattr(np, name)
    ]
    assert not unchecked, f"no NumPy function or entry in _CALLS for {unchecked}"


@pytest.mark.parametrize("second_dtype", _DTYPES)
@pytest.mark.parametrize("first_dtype", _DTYPES)
@pytest.mark.parametrize("name", _checked_ops())
def test_a_pair_of_dtypes_reads_the_arrays_given(name, first_dtype, second_dtype):
    first = _values(first_dtype, 0)
    second = _values(second_dtype, 1)
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            want = np.dtype(_call(np, name, first, second).dtype)
    except Exception as error:
        with pytest.raises(type(error)):
            _call(mu, name, mu.Array(first), mu.Array(second))
        return
    if want == np.float64:
        want = np.dtype(np.float32)
    if want not in _MU_DTYPES:
        with pytest.raises(NotImplementedError):
            _call(mu, name, mu.Array(first), mu.Array(second))
        return
    first, second = mu.Array(first), mu.Array(second)
    got = _call(mu, name, first, second)
    assert got.dtype == want
    assert got.realize().dtype == want
    reads = _reads_as_given(got, first, second)
    if name in _CASTS_IN_PYTHON and first_dtype is not second_dtype:
        assert not reads, (
            f"{name} reads the arrays it was given; remove it from _CASTS_IN_PYTHON"
        )
        return
    assert reads, (
        f"{name} does not read the arrays it was given: Python cast an operand"
    )
