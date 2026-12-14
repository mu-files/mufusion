"""The zero-dimensional ``mu.Array``: an array of shape ``()``, one sample
and no axes, which mu gives where NumPy gives a scalar.

It comes from ``mu.Array`` of a NumPy scalar or a zero-dimensional
ndarray, from indexing every axis with an int, from ``reshape(())`` and
``squeeze``, and from an op whose array operands are all
zero-dimensional. It is an operand as NumPy's zero-dimensional array is,
and later nodes of the same graph read it: ``x / x[0, 0, 0]`` is one
graph. ``float``, ``int``, ``complex``, ``bool``, ``operator.index``,
``item`` and ``format`` would compute it, so they raise
``NotImplementedError`` naming the same call on ``realize()``, and NumPy's
error where NumPy refuses the call for the array's shape or dtype.

A zero-dimensional array can reach every public function, so the sweep
here takes the call ``test_building_computes_nothing.py`` lists for each
public function of ``mu`` and each public method of ``mu.Array``, and puts
a zero-dimensional array in place of each array argument in turn, and of
every one at once. Each call gives NumPy's result, raises NumPy's
exception type, or raises ``NotImplementedError`` where this file names
the call and the reason.
"""

from __future__ import annotations

import operator

import numpy as np
import pytest
from test_building_computes_nothing import _IMAGE as _IMAGE_OF_METHODS
from test_building_computes_nothing import (
    _METHOD_CALLS,
    _call_of,
    _public_functions,
)

import mufusion as mu
from mufusion._array import Array, _with_meta
from mufusion._engines.ops import Op

_DTYPES = (np.float32, np.float16, np.uint8, np.uint16, np.bool_)

# A sample of each dtype that every function in the sweep accepts:
# inside the domain of arccos and arctanh, and a valid shift.
_SAMPLES = {
    np.dtype(np.float32): 0.5,
    np.dtype(np.float16): 0.5,
    np.dtype(np.uint8): 7,
    np.dtype(np.uint16): 7,
    np.dtype(np.bool_): True,
}


def _zero_dim(dtype, form):
    """A zero-dimensional array of ``dtype`` for mu, as a ``source`` that
    has its sample or a ``computed`` node, and the same for NumPy."""
    values = np.array(_SAMPLES[np.dtype(dtype)], dtype)
    source = mu.Array(values)
    return (source if form == "source" else mu.maximum(source, source)), values


def _numpy_values(array):
    """The values of ``array`` for NumPy's call. A new handle on its node
    is realized, so ``array``, which the building sweep shares, keeps no
    pixels."""
    return np.asarray(_with_meta(array, array.meta))


def _slots(value, path=()):
    """The path to each Array in ``value``: the argument itself, or an
    entry of a list or tuple, at any depth."""
    if isinstance(value, Array):
        yield path
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _slots(item, path + (index,))


def _replaced(value, paths, replacement, convert):
    """``value`` with the Array at each of ``paths`` replaced by
    ``replacement``, and every other Array by ``convert`` of it."""
    if isinstance(value, Array):
        return replacement if () in paths else convert(value)
    if isinstance(value, (list, tuple)):
        items = [
            _replaced(
                item,
                {path[1:] for path in paths if path and path[0] == index},
                replacement,
                convert,
            )
            for index, item in enumerate(value)
        ]
        return type(value)(items)
    return value


def _substitutions(args, kwargs):
    """Each ``(label, paths)`` that puts a zero-dimensional array in place
    of one array argument, and of every one at once, where there are
    several. A path is ``("args", position, ...)`` or ``("kwargs", key,
    ...)``."""
    slots = [("args",) + path for path in _slots(list(args))]
    slots += [("kwargs", key) + path for key in kwargs for path in _slots(kwargs[key])]
    for slot in slots:
        yield "/".join(map(str, slot[1:])), {slot}
    if len(slots) > 1:
        yield "every array", set(slots)


def _calls_with(args, kwargs, paths, dtype, form):
    """The mu and the NumPy arguments of a call with a zero-dimensional
    array of ``dtype`` at ``paths``."""
    mu_value, np_value = _zero_dim(dtype, form)
    arg_paths = {path[1:] for path in paths if path[0] == "args"}
    mu_args = _replaced(list(args), arg_paths, mu_value, lambda array: array)
    np_args = _replaced(list(args), arg_paths, np_value, _numpy_values)
    mu_kwargs, np_kwargs = {}, {}
    for key, value in kwargs.items():
        key_paths = {path[2:] for path in paths if path[:2] == ("kwargs", key)}
        mu_kwargs[key] = _replaced(value, key_paths, mu_value, lambda array: array)
        np_kwargs[key] = _replaced(value, key_paths, np_value, _numpy_values)
    return (mu_args, mu_kwargs), (np_args, np_kwargs)


def _array_dtype(args, kwargs, paths):
    """The dtype of the first Array a substitution replaces."""
    for path in sorted(paths, key=str):
        value = args if path[0] == "args" else kwargs
        for step in path[1:]:
            value = value[step]
        return value.dtype
    raise AssertionError("no array at the paths")


# mu's functions and methods that NumPy has no function of the same
# meaning for, with what NumPy has instead. The sweep requires their calls
# to give a result or raise NotImplementedError, ValueError or TypeError.
_MU_ONLY = {
    "composite": "an mu op that places arrays on a base",
    "convert_colormodel": "an mu op of color models",
    "resize": "an image resize; NumPy's resize repeats an array to a new shape",
    "Array.composite": "an mu op that places arrays on a base",
    "Array.convert_type": "an mu pixel-range conversion",
    "Array.crop": "an mu window of rows and columns",
    "Array.window": "an mu window of rows and columns",
}

# Calls that raise NotImplementedError for a zero-dimensional array where
# NumPy gives a result, with the reason.
_NOT_IMPLEMENTED = {
    "Array.item": "a Python number would compute the array; the caller "
    "writes x.realize().item()",
}


def _sweep_cases():
    cases = []
    for name in _public_functions():
        call = _call_of(name)
        if call is None:
            continue
        for label, paths in _substitutions(*call):
            cases.append(pytest.param(name, *call, paths, id=f"{name}: {label}"))
    for name, call in _METHOD_CALLS.items():
        # The method's own array is argument 0 of the call.
        args, kwargs = call
        full = ((_IMAGE_OF_METHODS,) + tuple(args), kwargs)
        for label, paths in _substitutions(*full):
            cases.append(
                pytest.param(f"Array.{name}", *full, paths, id=f"Array.{name}: {label}")
            )
    return cases


def _call(lib, name, args, kwargs):
    """The function ``name`` of ``lib``, or the method of argument 0 for
    ``Array.<method>``."""
    if name.startswith("Array."):
        return getattr(args[0], name.removeprefix("Array."))(*args[1:], **kwargs)
    return getattr(lib, name)(*args, **kwargs)


def _outcome(call):
    try:
        return call(), None
    except Exception as error:  # noqa: BLE001 - every outcome is compared
        return None, error


def _as_results(result):
    """``result`` as a tuple of NumPy arrays: a tuple or list of results
    is each of them."""
    parts = result if isinstance(result, (tuple, list)) else (result,)
    return tuple(np.asarray(part) for part in parts)


_MU_DTYPES = {np.dtype(dtype) for dtype in _DTYPES}


@pytest.mark.parametrize("form", ("source", "computed"))
@pytest.mark.parametrize(("name", "args", "kwargs", "paths"), _sweep_cases())
def test_a_zero_dimensional_argument_matches_numpy(name, args, kwargs, paths, form):
    dtype = _array_dtype(args, kwargs, paths)
    (mu_args, mu_kwargs), (np_args, np_kwargs) = _calls_with(
        args, kwargs, paths, dtype, form
    )
    got, mu_error = _outcome(lambda: _call(mu, name, mu_args, mu_kwargs))
    if name in _MU_ONLY:
        if mu_error is not None and not isinstance(
            mu_error, (NotImplementedError, ValueError, TypeError)
        ):
            raise mu_error
        return
    with np.errstate(all="ignore"):
        want, np_error = _outcome(lambda: _call(np, name, np_args, np_kwargs))
    if np_error is not None:
        assert mu_error is not None, f"NumPy raises {np_error!r}, mu does not"
        assert isinstance(mu_error, type(np_error)), (
            f"NumPy raises {np_error!r}, mu {mu_error!r}"
        )
        return
    wants = _as_results(want)
    wants = tuple(
        part.astype(np.float32) if part.dtype == np.float64 else part for part in wants
    )
    if any(part.dtype not in _MU_DTYPES for part in wants):
        assert isinstance(mu_error, NotImplementedError), (
            f"NumPy gives {[part.dtype for part in wants]}, mu {mu_error or got!r}"
        )
        return
    if isinstance(mu_error, NotImplementedError) and name in _NOT_IMPLEMENTED:
        return
    if mu_error is not None:
        raise mu_error
    gots = _as_results(got)
    assert len(gots) == len(wants)
    for got_part, want_part in zip(gots, wants):
        assert got_part.dtype == want_part.dtype
        assert got_part.shape == want_part.shape
        rtol = {"f2": 1e-3, "f4": 1e-6}.get(want_part.dtype.str[1:], 0)
        np.testing.assert_allclose(got_part, want_part, rtol=rtol, atol=0)


def test_the_sweep_leaves_the_shared_arrays_without_pixels():
    """NumPy's values come from new handles, so the arrays the building
    sweep checks never hold pixels it could read in place of computing."""
    assert _IMAGE_OF_METHODS._data is None


# Arrays of each layout, as (shape, channel_axis), whose every axis an
# index of ints picks.
_LAYOUTS = {
    "1d": ((7,), None),
    "hw": ((4, 5), None),
    "hwc": ((4, 5, 3), 2),
    "chw": ((3, 4, 5), 0),
    "stack": ((2, 4, 5, 3), 3),
}


def _image(shape, dtype=np.float32):
    """Samples from 1 up, which every dtype holds and none is zero."""
    count = int(np.prod(shape))
    if np.dtype(dtype) == np.bool_:
        return (np.arange(count) % 3 != 0).reshape(shape)
    return (1 + np.arange(count) % 200).reshape(shape).astype(dtype)


def _wrapped(values, channel_axis, form):
    """``values`` as an mu.Array: a ``source`` or a ``computed`` node."""
    source = (
        mu.Array(values)
        if channel_axis is None
        else mu.Array(values, channel_axis=channel_axis)
    )
    return source if form == "source" else mu.maximum(source, source)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("make", ("NumPy scalar", "zero-dimensional ndarray"))
def test_an_array_of_a_scalar_is_zero_dimensional(make, dtype):
    value = np.array(_SAMPLES[np.dtype(dtype)], dtype)
    if make == "NumPy scalar":
        value = value[()]
    got = mu.Array(value)
    assert (got.shape, got.ndim, got.size, got.dtype) == ((), 0, 1, np.dtype(dtype))
    realized = got.realize()
    assert realized.shape == () and realized.dtype == np.dtype(dtype)
    assert realized == value


def test_an_array_of_a_python_float_raises_as_any_float64_does():
    with pytest.raises(NotImplementedError, match="float64"):
        mu.Array(2.5)


def _divided_by_one_sample(lib, x, key):
    """``x`` times 2, divided by one of its own samples."""
    doubled = x * 2
    return doubled / doubled[key]


@pytest.mark.parametrize("form", ("source", "computed"))
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_an_array_divided_by_one_of_its_samples_is_one_graph(layout, form):
    """``x / x[i, j, k]`` is one realize, in which the divide reads the
    window of one sample, with no reshape node between them."""
    shape, channel_axis = _LAYOUTS[layout]
    values = _image(shape)
    key = tuple(size - 1 for size in shape)
    got = _divided_by_one_sample(mu, _wrapped(values, channel_axis, form), key)
    want = _divided_by_one_sample(np, values, key)
    assert got.shape == want.shape and got.dtype == want.dtype
    np.testing.assert_array_equal(got.realize(), want)
    divisor = got._node.inputs[1]
    assert divisor._node.op is Op.window


def _one_sample(lib, x, how):
    """The one sample of ``x``, of shape ``(1, 1, 1)``, by ``how``."""
    if how == "reshape":
        return x.reshape(())
    if how == "squeeze":
        return lib.squeeze(x)
    return x[0, 0, 0]


@pytest.mark.parametrize("form", ("source", "computed"))
@pytest.mark.parametrize("how", ("reshape", "squeeze", "index"))
def test_one_sample_becomes_zero_dimensional(how, form):
    values = np.full((1, 1, 1), 2.5, np.float32)
    got = _one_sample(mu, _wrapped(values, 2, form), how)
    want = _one_sample(np, values, how)
    assert got.shape == np.shape(want) == ()
    assert got.realize() == want


def _operands_of_zero_dimensional(lib, a, b):
    """Ops of zero-dimensional operands, each of which is one too. ``sin``
    is last."""
    return (a + 1, a * b, lib.maximum(a, b), (a > b), a.astype(np.uint8), lib.sin(a))


@pytest.mark.parametrize("form", ("source", "computed"))
def test_an_op_of_zero_dimensional_operands_is_zero_dimensional(form):
    a, b = np.array(2.5, np.float32), np.array(1.5, np.float16)
    gots = _operands_of_zero_dimensional(
        mu, _wrapped(a, None, form), _wrapped(b, None, form)
    )
    wants = _operands_of_zero_dimensional(np, a, b)
    for got, want in zip(gots, wants):
        assert got.shape == () and got.dtype == np.asarray(want).dtype
    for got, want in zip(gots[:-1], wants[:-1]):
        assert got.realize() == want
    # sin is compared as test_trig.py compares it. NumPy's float32 sin of
    # 2.5 is a unit in the last place from the correctly rounded value,
    # which the core engine gives on x86.
    np.testing.assert_allclose(gots[-1].realize(), wants[-1], rtol=1e-6, atol=1e-7)


def test_a_zero_dimensional_operand_promotes_as_an_array_of_its_dtype():
    """NEP 50: a zero-dimensional array is not a weak Python number, so a
    uint8 array beside a float16 one gives float16."""
    values = _image((4, 5, 3), np.uint8)
    half = np.array(0.5, np.float16)
    got = mu.Array(values) * mu.Array(half)
    want = values * half
    assert got.dtype == want.dtype == np.float16
    np.testing.assert_array_equal(got.realize(), want)


def _joined(lib, arrays, how):
    if how == "stack":
        return lib.stack(arrays)
    if how == "stack axis -1":
        return lib.stack(arrays, axis=-1)
    if how == "hstack":
        return lib.hstack(arrays)
    if how == "vstack":
        return lib.vstack(arrays)
    return lib.concatenate(arrays)


@pytest.mark.parametrize("form", ("source", "computed"))
@pytest.mark.parametrize(
    "how", ("stack", "stack axis -1", "hstack", "vstack", "concatenate")
)
def test_zero_dimensional_arrays_join_as_in_numpy(how, form):
    """``stack``, ``hstack`` and ``vstack`` give NumPy's arrays, and
    ``concatenate`` raises NumPy's ``ValueError``."""
    samples = [np.array(value, np.float32) for value in (1.5, 2.5, 3.5)]
    arrays = [_wrapped(sample, None, form) for sample in samples]
    try:
        want = _joined(np, samples, how)
    except ValueError:
        with pytest.raises(ValueError):
            _joined(mu, arrays, how)
        return
    got = _joined(mu, arrays, how)
    assert got.shape == want.shape
    np.testing.assert_array_equal(got.realize(), want)


def _converted(lib, x, how):
    """``x`` converted by ``how``, a conversion a caller writes."""
    conversions = {
        "float": float,
        "int": int,
        "complex": complex,
        "bool": bool,
        "operator.index": operator.index,
        "item": lambda array: array.item(),
        "format": lambda array: format(array, ".3f"),
        "len": len,
        "list": list,
    }
    return conversions[how](x)


_CONVERSIONS = (
    "float",
    "int",
    "complex",
    "bool",
    "operator.index",
    "item",
    "format",
    "len",
    "list",
)


@pytest.mark.parametrize("form", ("source", "computed"))
@pytest.mark.parametrize("how", _CONVERSIONS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", ((), (1,), (2, 3)))
def test_a_conversion_names_realize_or_raises_numpy_s_error(shape, dtype, how, form):
    """NumPy's exception type for a shape or dtype NumPy refuses:
    ``float``, ``int`` and ``operator.index`` take a zero-dimensional array
    only, ``item`` and ``bool`` an array of one sample, ``len`` and ``list``
    an array with an axis, and ``operator.index`` an integer dtype. A
    conversion NumPy takes raises ``NotImplementedError`` naming the call
    on ``realize()``, except ``len`` and ``list``, which read the shape
    alone and give NumPy's answer."""
    values = _image(shape, dtype)
    array = _wrapped(values, None, form)
    try:
        want = _converted(np, values, how)
    except Exception as error:
        with pytest.raises(type(error)):
            _converted(mu, array, how)
        return
    if how not in ("len", "list"):
        with pytest.raises(NotImplementedError, match=r"realize\(\)"):
            _converted(mu, array, how)
        assert array._data is None or form == "source"
        return
    got = _converted(mu, array, how)
    if how == "list":
        assert [item.shape for item in got] == [np.shape(item) for item in want]
        assert [item.realize().tolist() for item in got] == [
            np.asarray(item).tolist() for item in want
        ]
        return
    assert type(got) is type(want)
    assert got == want


def test_format_with_no_spec_gives_the_handle_and_computes_nothing():
    computed = _wrapped(np.array(2.5, np.float32), None, "computed")
    assert format(computed, "") == str(computed)
    assert computed._data is None
