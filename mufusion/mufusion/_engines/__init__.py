# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""mufusion._engines — compute engines, portable op catalog, and graph execution.

Importing the catalog does not import the graph. The names below load the
graph when they are first asked for.
"""

__all__ = [
    "Engine",
    "EngineTiming",
    "get_default_engine",
    "get_engine_timing",
    "set_default_engine",
    "set_engine_timing",
]


def __getattr__(name: str):
    if name in __all__:
        from . import graph

        return getattr(graph, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
