# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files

"""The check that mufusion's own code never runs the engine, a fixture that
both the mufusion and the muraw test suites use from their ``conftest.py``.

The engine runs only when the caller asks for values: through
``realize``, ``bool(a)``, ``x in a`` or ``np.asarray(a)``. A function such
as ``mu.take`` that converted an argument with ``np.asarray`` would run the
graph that computes the argument as the call builds its node. The fixture
fails a test in which that happened, naming the function.
"""

import os
import sys
from pathlib import Path

import pytest

import mufusion
from mufusion._array import Array
from mufusion._engines import graph

_PACKAGE = str(Path(mufusion.__file__).parent) + os.sep

# The methods through which code outside mufusion asks for an array's
# values: realize, and the conversions bool(a), x in a and np.asarray(a).
_ASKS_FOR_VALUES = {
    Array.__dict__[name].__code__
    for name in ("realize", "__bool__", "__contains__", "__array__")
}


def _in_mufusion(frame) -> bool:
    return frame.f_code.co_filename.startswith(_PACKAGE)


def _in_numpy(frame) -> bool:
    return frame.f_globals.get("__name__", "").partition(".")[0] == "numpy"


def _outermost_mufusion_frame(frame):
    """The outermost frame of mufusion's code in the calls that led to
    ``frame``, the one that code outside mufusion called. NumPy's frames
    are passed over, since ``np.asarray(a)`` or ``np.any(a)`` reaches
    ``__array__`` through them, whether a test or mufusion called it."""
    outermost = None
    while frame is not None and (_in_mufusion(frame) or _in_numpy(frame)):
        if _in_mufusion(frame):
            outermost = frame
        frame = frame.f_back
    return outermost


@pytest.fixture(autouse=True)
def internal_engine_runs(monkeypatch):
    """The engine runs that mufusion's own code started while a test ran,
    each named by the mufusion function that code outside mufusion called.
    A test in which there was one fails at its end, whatever it checked.
    """
    runs = []
    run_op_arrays = graph._run_op_arrays

    def checked(*args, **kwargs):
        called = _outermost_mufusion_frame(sys._getframe(1))
        if called is not None and called.f_code not in _ASKS_FOR_VALUES:
            file_name = Path(called.f_code.co_filename).name
            run = f"{called.f_code.co_qualname} at {file_name}:{called.f_lineno}"
            if run not in runs:
                runs.append(run)
        return run_op_arrays(*args, **kwargs)

    monkeypatch.setattr(graph, "_run_op_arrays", checked)
    yield runs
    if runs:
        pytest.fail(
            "mufusion's own code ran the engine, where only realize and the "
            "conversions the caller writes may: " + "; ".join(runs),
            pytrace=False,
        )
