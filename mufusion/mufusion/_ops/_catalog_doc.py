"""Docstrings that end with the catalog's definition of an op.

The catalog, ``_engines/catalog/ops.yaml``, says what each op computes,
as every engine computes it. A public function's own docstring says how
the Python call maps to that op; the definition is appended from the
catalog, so it is written in one place.
"""

from __future__ import annotations

import inspect
from typing import Callable, TypeVar

from .._engines.ops import CatalogOp

_Function = TypeVar("_Function", bound=Callable)


def with_catalog_definition(op: CatalogOp) -> Callable[[_Function], _Function]:
    """Append ``op.doc``, under a heading that names the op, to the
    decorated function's docstring.

    A docstring that Python dropped, under ``-OO``, stays ``None``. An op
    the catalog has no comment on leaves the docstring as it is, rather
    than raising, since the generator of ``ops.py`` imports this package;
    ``tests/test_catalog_doc.py`` checks that each decorated function
    has its definition.
    """

    def decorate(function: _Function) -> _Function:
        if function.__doc__ is None or not op.doc:
            return function
        heading = f"Definition, from the catalog op ``{op.meta.name}``"
        function.__doc__ = (
            f"{inspect.cleandoc(function.__doc__)}\n\n"
            f"{heading}\n{'-' * len(heading)}\n\n{op.doc}\n"
        )
        return function

    return decorate
