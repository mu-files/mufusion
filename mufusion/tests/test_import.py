"""What ``import mufusion`` loads, checked in a fresh interpreter."""

from __future__ import annotations

import json
import subprocess
import sys

_LOADED = """
import json, sys
import mufusion
import numpy as np
loaded = set(sys.modules)
x = mufusion.Array(np.zeros((8, 8), np.float32))
y = mufusion.Array(np.ones((8, 8), np.float32))
(x - y).realize()
added = sorted(
    name for name in set(sys.modules) - loaded if name.startswith("mufusion")
)
print(json.dumps({"modules": sorted(loaded), "added": added}))
"""


def test_import_loads_the_engine_and_neither_muraw_nor_cv2(tmp_path) -> None:
    # Run outside the checkout, where a mufusion/ directory would be
    # imported in place of the installed package.
    result = subprocess.run(
        [sys.executable, "-c", _LOADED],
        check=True,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    report = json.loads(result.stdout)
    loaded = report["modules"]
    assert not [name for name in loaded if name == "muraw" or name.startswith("muraw.")]
    assert "cv2" not in loaded
    assert any(name.endswith("._core_engine") for name in loaded)
    assert report["added"] == []


def test_public_classes_name_mufusion() -> None:
    import mufusion as mu

    assert mu.Array.__module__ == "mufusion"
    assert mu.ArrayMeta.__module__ == "mufusion"
    assert mu.EngineTiming.__module__ == "mufusion"
    assert mu.PerfTimer.__module__ == "mufusion"


def _numpy_names_mu_lacks(numpy_owner, mu_owner):
    """The public names of ``numpy_owner`` that ``mu_owner`` lacks, after
    checking that reaching each raises an error that is both
    NotImplementedError and AttributeError."""
    lacking = []
    for name in dir(numpy_owner):
        if name.startswith("_"):
            continue
        try:
            getattr(mu_owner, name)
        except NotImplementedError as error:
            assert isinstance(error, AttributeError), name
            assert error.name == name
            assert not hasattr(mu_owner, name)
            lacking.append(name)
    return lacking


def test_every_public_numpy_name_is_there_or_not_implemented() -> None:
    """Every public name of NumPy and of ``np.ndarray`` is on ``mufusion``
    and on ``mu.Array``, or reaching it raises an error that ``except
    NotImplementedError`` catches and that leaves ``hasattr`` false."""
    import numpy as np

    import mufusion as mu

    array = mu.Array(np.zeros((2, 3), np.float32))
    assert "where" in _numpy_names_mu_lacks(np, mu)
    assert "max" in _numpy_names_mu_lacks(np.ndarray, array)
    assert getattr(mu, "where", None) is None


def test_a_name_numpy_lacks_raises_a_plain_attribute_error() -> None:
    import numpy as np

    import mufusion as mu

    array = mu.Array(np.zeros((2, 3), np.float32))
    for owner in (mu, array):
        for name in ("not_a_numpy_name", "_private"):
            try:
                getattr(owner, name)
            except AttributeError as error:
                assert not isinstance(error, NotImplementedError)
                assert error.name == name
            else:
                raise AssertionError(f"{owner!r} has {name!r}")
