# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Load the platform-tagged abi3 ``_core_engine`` extension from ``_binaries/``.

Built in private mufusion-engine (Rust/PyO3 + linked C++) and synced via
copy_to_public.sh. One binary per platform (abi3, Python >= 3.12).

The binaries in ``_binaries/`` are CI's, and are the ones committed. A
build of the engine made on this machine goes to ``_binaries/local/``,
which git ignores and no package ships, and is loaded in their place
while it is there; ``engine_path`` names the file that was loaded, and
the test runs print it in their header.

This module is the Python loader only; the extension filename / PyInit symbol
remain ``_core_engine``.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import platform
import sys
from pathlib import Path

__all__ = ["engine_path", "execute_graph", "version"]


def _is_android() -> bool:
    if sys.platform == "android" or hasattr(sys, "getandroidapilevel"):
        return True
    # Termux reports Linux. The Android dynamic linker is on the device.
    return os.path.exists("/system/bin/linker64") or os.path.exists(
        "/system/bin/linker"
    )


def _host_tagged_name() -> str:
    system = platform.system()
    machine = platform.machine().lower()
    if _is_android():
        raise ImportError("Android is not a published CoreEngine target")
    if system == "Windows":
        if machine in ("arm64", "aarch64"):
            raise ImportError("Windows on ARM is not a supported CoreEngine target")
        return "_core_engine.windows-amd64.abi3.pyd"
    if system == "Darwin":
        tag = "macos-arm64" if machine in ("arm64", "aarch64") else "macos-x86_64"
        return f"_core_engine.{tag}.abi3.so"
    if machine in ("arm64", "aarch64"):
        return "_core_engine.linux-aarch64.abi3.so"
    return "_core_engine.linux-x86_64.abi3.so"


def _engine_file() -> Path:
    """The host's engine binary: a local build when there is one, else CI's."""
    name = _host_tagged_name()
    binaries = Path(__file__).resolve().parent / "_binaries"
    local = binaries / "local" / name
    return local if local.is_file() else binaries / name


def _load():
    path = _engine_file()
    if not path.is_file():
        raise ImportError(
            f"Native CoreEngine extension not found: {path}\n"
            "Build in mufusion-engine and run ./copy_to_public.sh local|ci"
        )
    # Last path component must be `_core_engine` so PyInit__core_engine is used.
    mod_name = "mufusion._engines.core._binaries._core_engine"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    loader = importlib.machinery.ExtensionFileLoader(mod_name, str(path))
    spec = importlib.util.spec_from_loader(mod_name, loader)
    if spec is None:
        raise ImportError(f"Failed to create import spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    loader.exec_module(mod)
    return mod


engine_path = _engine_file()
_mod = _load()
execute_graph = _mod.execute_graph
version = getattr(_mod, "version", None)
