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
