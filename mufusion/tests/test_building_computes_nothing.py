"""Building a call computes nothing. Only ``realize()`` computes, and
NumPy's ``np.asarray(a)``. A conversion to a Python value, such as
``bool(a)``, ``x in a``, ``float(a)`` or ``a.item()``, raises
``NotImplementedError`` naming the same call on ``a.realize()``.

A parameter mu reads as values when it builds a node, such as a table, a
count, a shape, an index or a constant operand, takes numbers, lists and
ndarrays. A ``mu.Array`` there, computed or not, or a list that holds one,
raises ``NotImplementedError`` naming the parameter: the caller converts
it with ``np.asarray``, so that whatever computing that takes is in the
caller's code.

The sweep calls every public function of ``mu``, every public method of
``mu.Array`` and every operator ``np.ndarray`` defines, with a computed
array in place of each argument in turn, and fails on any realize of a
computed array, whatever the call returns or raises. ``conftest.py`` holds
every test to the same rule: a test fails when mufusion's own code ran the
engine.
"""

from __future__ import annotations

import inspect
import operator
from pathlib import Path

import numpy as np
import pytest

import mufusion as mu
from mufusion._array import Array


def _computed(values) -> Array:
    """``values`` as an array the graph computes: the maximum of an array
    and itself, which has its values. A Python float is float32, and a
    Python int is uint16, as mu holds neither float64 nor int64. A scalar
    is a zero-dimensional array."""
    values = np.asarray(values)
    if values.dtype == np.float64:
        values = values.astype(np.float32)
    elif values.dtype == np.int64:
        values = values.astype(np.uint16 if values.min() >= 0 else np.float32)
    source = mu.Array(values)
    out = mu.maximum(source, source)
    assert out._node is not None
    return out


_RNG = np.random.default_rng(3)
_IMAGE = _computed(_RNG.random((8, 10, 3), dtype=np.float32))
_GRAY = _computed(_RNG.random((8, 10), dtype=np.float32))
_IMAGE8 = _computed(_RNG.integers(0, 256, (8, 10, 3), dtype=np.uint8))
_PATCH = _computed(_RNG.random((2, 3, 3), dtype=np.float32))
_ROW = _computed(np.arange(4, dtype=np.float32))

# A call of each public function that mu builds, as its positional and
# keyword arguments. A function whose one parameter is ``x`` is called
# on the image, and is not listed.
_CALLS = {
    "add": ((_IMAGE, 2.0), {}),
    "arange": ((0, 5, 1), {"dtype": np.float32}),
    "arctan2": ((_IMAGE, 2.0), {}),
    "atan2": ((_IMAGE, 2.0), {}),
    "bitwise_and": ((_IMAGE8, 3), {}),
    "bitwise_count": ((_IMAGE8,), {}),
    "bitwise_invert": ((_IMAGE8,), {}),
    "bitwise_left_shift": ((_IMAGE8, 2), {}),
    "bitwise_not": ((_IMAGE8,), {}),
    "bitwise_or": ((_IMAGE8, 3), {}),
    "bitwise_right_shift": ((_IMAGE8, 2), {}),
    "bitwise_xor": ((_IMAGE8, 3), {}),
    "broadcast_to": ((_GRAY, (2, 8, 10)), {}),
    "clip": ((_IMAGE, 0.2, 0.8), {}),
    "composite": ((_IMAGE, ((1, 2), _PATCH, (0, 1, 2))), {}),
    "concatenate": (([_IMAGE, _IMAGE], 0), {}),
    "convert_colormodel": ((_IMAGE, "rgb", "hsv"), {}),
    "divide": ((_IMAGE, 2.0), {}),
    "divmod": ((_IMAGE, 2.0), {}),
    "dstack": (([_GRAY, _GRAY],), {}),
    "equal": ((_IMAGE, 0.5), {}),
    "expand_dims": ((_GRAY, 0), {}),
    "flip": ((_IMAGE, 0), {}),
    "fliplr": ((_IMAGE,), {}),
    "flipud": ((_IMAGE,), {}),
    "floor_divide": ((_IMAGE, 2.0), {}),
    "fmod": ((_IMAGE, 2.0), {}),
    "full": (((4, 5, 3), (1.0, 2.0, 3.0)), {}),
    "full_like": ((_IMAGE, 2.0), {}),
    "greater": ((_IMAGE, 0.5), {}),
    "greater_equal": ((_IMAGE, 0.5), {}),
    "hstack": (([_GRAY, _GRAY],), {}),
    "hypot": ((_IMAGE, 2.0), {}),
    "invert": ((_IMAGE8,), {}),
    "left_shift": ((_IMAGE8, 2), {}),
    "less": ((_IMAGE, 0.5), {}),
    "less_equal": ((_IMAGE, 0.5), {}),
    "linspace": ((0.0, 1.0, 5), {}),
    "logical_and": ((_IMAGE, 0.5), {}),
    "logical_or": ((_IMAGE, 0.5), {}),
    "logical_xor": ((_IMAGE, 0.5), {}),
    "matmul": ((_IMAGE, np.eye(3, dtype=np.float32)), {}),
    "maximum": ((_IMAGE, 2.0), {}),
    "meshgrid": ((_ROW, _ROW), {}),
    "minimum": ((_IMAGE, 2.0), {}),
    "mod": ((_IMAGE, 2.0), {}),
    "moveaxis": ((_IMAGE, 2, 0), {}),
    "multiply": ((_IMAGE, 2.0), {}),
    "not_equal": ((_IMAGE, 0.5), {}),
    "ones": (((4, 5),), {}),
    "ones_like": ((_IMAGE,), {}),
    "pad": (
        (_IMAGE, ((1, 1), (2, 2), (0, 0))),
        {"constant_values": (1.0, 2.0, 3.0)},
    ),
    "permute_dims": ((_IMAGE, (2, 0, 1)), {}),
    "pow": ((_IMAGE, 2.0), {}),
    "power": ((_IMAGE, 2.0), {}),
    "remainder": ((_IMAGE, 2.0), {}),
    "repeat": ((_GRAY, 2, 0), {}),
    "reshape": ((_GRAY, (10, 8)), {}),
    "resize": ((_GRAY,), {"size": (16, 20), "scale": (2.0, 2.0)}),
    "right_shift": ((_IMAGE8, 2), {}),
    "rot90": ((_IMAGE, 1, (0, 1)), {}),
    "round": ((_IMAGE, 1), {}),
    "squeeze": ((mu.expand_dims(_GRAY, 0), 0), {}),
    "stack": (([_GRAY, _GRAY], 0), {}),
    "subtract": ((_IMAGE, 2.0), {}),
    "swapaxes": ((_IMAGE, 0, 1), {}),
    "take": ((_GRAY, [1, 2], 1), {}),
    "tile": ((_GRAY, (1, 2)), {}),
    "transpose": ((_IMAGE, (1, 0, 2)), {}),
    "vstack": (([_GRAY, _GRAY],), {}),
    "zeros": (((4, 5),), {}),
    "zeros_like": ((_IMAGE,), {}),
}

# Public names the sweep does not call, with the reason.
_NOT_CALLED = {
    "emit": "it takes a catalog op and its attrs, which "
    "test_a_computed_array_attr_is_not_realized covers",
    "get_engine_timing": "it takes no array",
    "set_engine_timing": "it takes no array",
    "rgb_apply_hue_sat_map": "its tables are catalog attrs, which "
    "test_a_computed_array_attr_is_not_realized covers",
    "rgb_apply_hue_sat_val_map": "its tables are catalog attrs, which "
    "test_a_computed_array_attr_is_not_realized covers",
}

# A call of each public method of mu.Array, on the image.
_METHOD_CALLS = {
    "astype": ((np.float16,), {}),
    "composite": ((((1, 2), _PATCH),), {}),
    "convert_type": ((np.float32,), {"src_bits": 12, "clip_max": 0.5}),
    "crop": ((), {"left": 1, "top": 2, "width": 4, "height": 3}),
    "item": ((0,), {}),
    "repeat": ((2, 0), {}),
    "reshape": (((10, 24),), {}),
    "squeeze": ((), {}),
    "swapaxes": ((0, 1), {}),
    "take": (([1, 2], 1), {}),
    "transpose": (((1, 0, 2),), {}),
    "view": ((np.float32,), {}),
    "window": ((), {"left": 1, "top": 2, "width": 4, "height": 3}),
}

# Methods that compute by design.
_COMPUTES = {
    "realize": "it is the call that computes",
}


def _is_bound_catalog_op(function) -> bool:
    """Whether ``function`` is a catalog op bound as it is, whose
    arguments past its inputs are its attrs."""
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    kinds = [parameter.kind for parameter in parameters.values()]
    return inspect.Parameter.VAR_KEYWORD in kinds and "attrs" in parameters


def _public_functions():
    for name in sorted(mu.__all__):
        function = getattr(mu, name, None)
        if inspect.isclass(function) or not callable(function):
            continue
        if _is_bound_catalog_op(function) and name not in _CALLS:
            continue
        yield name


def _call_of(name):
    if name in _CALLS:
        return _CALLS[name]
    parameters = list(inspect.signature(getattr(mu, name)).parameters)
    if parameters == ["x"]:
        return (_IMAGE,), {}
    return None


def _holds_array(value) -> bool:
    if isinstance(value, Array):
        return True
    if isinstance(value, (list, tuple)):
        return any(_holds_array(item) for item in value)
    return False


def _computed_forms(value):
    """The computed forms of ``value``, an argument: for an array, a list
    that holds it, which NumPy would read as an array of its values; for a
    value that is not an array, an array of its values, and a list that
    holds an array in place of each of its entries."""
    if isinstance(value, Array):
        return [("a list that holds the array", [value])]
    if (
        value is None
        or isinstance(value, (bool, str, type, np.dtype))
        or _holds_array(value)
    ):
        return []
    values = np.asarray(value)
    if values.dtype.kind not in "biuf":
        return []
    if values.ndim == 0:
        held = [_computed(values)]
    else:
        held = [_computed(np.asarray(item).reshape(-1)) for item in value]
    return [("an array", _computed(values)), ("a list that holds arrays", held)]


def _substituted(args, kwargs):
    """Each call that ``args`` and ``kwargs`` give with one argument, or
    one entry of a tuple argument, in a computed form, by a label."""
    for position, value in enumerate(args):
        forms = [(f"argument {position}", form) for form in _computed_forms(value)]
        if isinstance(value, tuple) and _holds_array(value):
            for entry, item in enumerate(value):
                for form in _computed_forms(item):
                    inner = value[:entry] + (form[1],) + value[entry + 1 :]
                    forms.append((f"argument {position}[{entry}]", (form[0], inner)))
        for where, (form_name, form) in forms:
            changed = args[:position] + (form,) + args[position + 1 :]
            yield f"{where} as {form_name}", changed, kwargs
    for key, value in kwargs.items():
        for form_name, form in _computed_forms(value):
            yield f"{key} as {form_name}", args, {**kwargs, key: form}


def _cases(calls, prefix):
    for name, (args, kwargs) in calls:
        yield pytest.param(args, kwargs, id=f"{prefix}{name}: as written")
        for label, changed_args, changed_kwargs in _substituted(args, kwargs):
            yield pytest.param(
                changed_args, changed_kwargs, id=f"{prefix}{name}: {label}"
            )


def _function_cases():
    for name in _public_functions():
        call = _call_of(name)
        if call is not None:
            for case in _cases([(name, call)], ""):
                yield pytest.param(name, *case.values, id=case.id)


def _method_cases():
    for case in _cases(_METHOD_CALLS.items(), "Array."):
        name = case.id.split(":")[0].removeprefix("Array.")
        yield pytest.param(name, *case.values, id=case.id)


def _ndarray_operators():
    """The binary operators ``np.ndarray`` defines, by their names in the
    ``operator`` module: each that has a reflected form, and the six
    comparisons."""
    names = dir(np.ndarray)
    reflected = [
        name[3:-2]
        for name in names
        if name.startswith("__r") and name.endswith("__") and f"__{name[3:]}" in names
    ]
    comparisons = ["eq", "ne", "lt", "le", "gt", "ge"]
    return tuple(sorted(set(reflected) | set(comparisons)))


def _operator(name):
    for attribute in (name, f"{name}_"):
        if hasattr(operator, attribute):
            return getattr(operator, attribute)
    return {"divmod": divmod}[name]


def _operator_cases():
    """Each binary operator, its reflected form and its in-place form, with
    a constant operand in each computed form."""
    for name in _ndarray_operators():
        array = _IMAGE8 if name in ("and", "or", "xor", "lshift", "rshift") else _IMAGE
        constant = np.eye(3, dtype=np.float32) if name == "matmul" else 2
        functions = {name: _operator(name)}
        if f"__i{name}__" in dir(np.ndarray):
            functions[f"i{name}"] = getattr(operator, f"i{name}")
        for label, form in _computed_forms(constant):
            for function_name, function in functions.items():
                yield pytest.param(
                    function, array, form, False, id=f"{function_name}: {label}"
                )
            yield pytest.param(
                functions[name], array, form, True, id=f"reflected {name}: {label}"
            )


@pytest.fixture
def realized(monkeypatch):
    """The computed arrays realized while a test runs, in order."""
    arrays = []
    realize = Array.realize

    def recording(self, *args, **kwargs):
        if self._node is not None:
            arrays.append(self)
        return realize(self, *args, **kwargs)

    monkeypatch.setattr(Array, "realize", recording)
    return arrays


def test_every_public_function_is_called_or_named():
    unlisted = [
        name
        for name in _public_functions()
        if _call_of(name) is None and name not in _NOT_CALLED
    ]
    assert unlisted == []
    assert not set(_NOT_CALLED) & set(_CALLS)


def test_every_public_method_is_called_or_named():
    methods = {
        name
        for name, value in vars(Array).items()
        if callable(value) and not name.startswith("_")
    }
    assert methods == set(_METHOD_CALLS) | set(_COMPUTES)


@pytest.mark.parametrize(("name", "args", "kwargs"), _function_cases())
def test_a_function_realizes_no_argument(realized, name, args, kwargs):
    try:
        getattr(mu, name)(*args, **kwargs)
    except Exception:
        pass
    assert realized == []


@pytest.mark.parametrize(("name", "args", "kwargs"), _method_cases())
def test_a_method_realizes_no_argument(realized, name, args, kwargs):
    try:
        getattr(_IMAGE, name)(*args, **kwargs)
    except Exception:
        pass
    assert realized == []


@pytest.mark.parametrize(
    ("function", "array", "constant", "reverse"), _operator_cases()
)
def test_an_operator_realizes_no_constant(realized, function, array, constant, reverse):
    try:
        function(constant, array) if reverse else function(array, constant)
    except Exception:
        pass
    assert realized == []


@pytest.mark.parametrize(
    "key",
    [
        _computed(np.array([1, 2], np.uint16)),
        _computed(np.arange(8) % 2 == 0),
        [_computed(np.array([1], np.uint16)), _computed(np.array([2], np.uint16))],
        (_computed(np.array([1, 2], np.uint16)), slice(0, 2)),
    ],
    ids=["index array", "mask", "list that holds arrays", "index array and slice"],
)
def test_indexing_realizes_no_key(realized, key):
    with pytest.raises(NotImplementedError):
        _GRAY[key]
    with pytest.raises(NotImplementedError):
        _GRAY[key] = 1.0
    assert realized == []


def _indexed(lib, array, key):
    return array[key]


@pytest.mark.parametrize(
    "key",
    [np.array([1.0, 2.0], np.float32), np.array([True, False])],
    ids=["float indices", "mask of the wrong length"],
)
def test_a_computed_key_numpy_rejects_raises_numpy_s_error(realized, key):
    """NumPy checks a key's arrays by their shapes and dtypes, which a
    stand-in has."""
    values = np.zeros((8, 10), np.float32)
    with pytest.raises(IndexError):
        _indexed(np, values, key)
    with pytest.raises(IndexError):
        _indexed(mu, _computed(values), _computed(key))
    assert realized == []


_SOURCE = mu.Array(np.array([1.0, 2.0, 3.0], np.float32))

# A call with a mu.Array made from an ndarray where a parameter takes
# values, and the name the error gives that parameter.
_REFUSED = {
    "take's indices": (
        lambda: mu.take(_GRAY, mu.Array(np.array([1, 2], np.uint16)), axis=1),
        "mu.take's indices",
    ),
    "pad's pad_width": (
        lambda: mu.pad(_GRAY, mu.Array(np.array([1, 1], np.uint16))),
        "mu.pad's pad_width",
    ),
    "pad's constant_values": (
        lambda: mu.pad(_IMAGE, ((1, 1), (1, 1), (0, 0)), constant_values=_SOURCE),
        "mu.pad's constant_values",
    ),
    "resize's scale": (
        lambda: mu.resize(_GRAY, scale=mu.Array(np.array([2.0, 2.0], np.float32))),
        "mu.resize's scale",
    ),
    "repeat's repeats": (
        lambda: _GRAY.repeat(mu.Array(np.array([2], np.uint16)), 0),
        "mu.repeat's repeats",
    ),
    "tile's reps": (
        lambda: mu.tile(_GRAY, mu.Array(np.array([1, 2], np.uint16))),
        "mu.tile's reps",
    ),
    "reshape's shape": (
        lambda: _GRAY.reshape(mu.Array(np.array([10, 8], np.uint16))),
        "mu.reshape's shape",
    ),
    "broadcast_to's shape": (
        lambda: mu.broadcast_to(_GRAY, mu.Array(np.array([2, 8, 10], np.uint16))),
        "mu.broadcast_to's shape",
    ),
    "rot90's axes": (
        lambda: mu.rot90(_IMAGE, 1, [mu.Array(np.zeros(1, np.uint16)), 1]),
        "mu.rot90's axes",
    ),
    "zeros's shape": (
        lambda: mu.zeros(mu.Array(np.array([4, 5], np.uint16))),
        "mu.zeros's shape",
    ),
    "full's fill_value": (
        lambda: mu.full((4, 5, 3), _SOURCE),
        "mu.full's fill_value",
    ),
    "linspace's start": (
        lambda: mu.linspace(_SOURCE, 1.0, 5),
        "mu.linspace's start",
    ),
    "arange's stop": (
        lambda: mu.arange(0, _SOURCE, dtype=np.float32),
        "mu.arange's stop",
    ),
    "matmul's matrix": (
        lambda: _IMAGE @ mu.Array(np.eye(3, dtype=np.float32)),
        "matmul's matrix",
    ),
    "lut's table": (
        lambda: mu.lut(_GRAY, lut=mu.Array(np.linspace(0, 1, 16, dtype=np.float32))),
        "lut's attr 'lut'",
    ),
    "an operand list": (lambda: _IMAGE + [_SOURCE], "the operand of add"),
    "an array argument list": (lambda: mu.sin([_SOURCE]), "an array argument"),
    "an index": (lambda: _GRAY[mu.Array(np.array([1, 2], np.uint16))], "an index"),
}


@pytest.mark.parametrize("call, name", _REFUSED.values(), ids=list(_REFUSED))
def test_an_array_where_values_go_is_refused_by_name(call, name):
    """A mu.Array made from an ndarray holds its values, but it is refused
    as a computed one is: the parameter takes values, and the caller
    converts the array."""
    with pytest.raises(NotImplementedError) as error:
        call()
    assert str(error.value).startswith(name), str(error.value)


def _conversions():
    """The conversions to a Python value a caller writes, each of an array
    of one sample, by name."""
    return {
        "bool": bool,
        "if": lambda array: 1 if array else 0,
        "float": float,
        "int": int,
        "complex": complex,
        "operator.index": operator.index,
        "item": lambda array: array.item(),
        "format": lambda array: format(array, ".3f"),
        "in": lambda array: 0.5 in array,
    }


@pytest.mark.parametrize("how", _conversions())
def test_a_conversion_names_realize_and_computes_nothing(realized, how):
    """A conversion to a Python value would compute the array, so it
    raises ``NotImplementedError`` naming the call on ``realize()``."""
    dtype = np.uint8 if how == "operator.index" else np.float32
    with pytest.raises(NotImplementedError, match=r"realize\(\)"):
        _conversions()[how](_computed(np.ones((), dtype)))
    assert realized == []


def test_asarray_computes_as_asked(realized):
    """``np.asarray`` hands the array to NumPy, so it realizes."""
    np.asarray(_computed(np.zeros((8, 10), np.float32)))
    assert len(realized) == 1


def test_a_run_mufusion_s_code_starts_is_recorded(internal_engine_runs):
    """The fixture in ``conftest.py`` records an engine run started by a
    function whose code is in the mufusion package, here one compiled under a
    file name there, and not a conversion the test writes."""
    namespace = {"np": np}
    source = "def converted(array):\n    return np.asarray(array)\n"
    file_name = str(Path(mu.__file__).parent / "_converts_an_argument.py")
    exec(compile(source, file_name, "exec"), namespace)
    np.asarray(_computed(np.ones((2, 3), np.float32)))
    assert internal_engine_runs == []
    namespace["converted"](_computed(np.ones((2, 3), np.float32)))
    assert internal_engine_runs == ["converted at _converts_an_argument.py:2"]
    # The run was the test's to start, so the fixture does not fail it.
    internal_engine_runs.clear()
