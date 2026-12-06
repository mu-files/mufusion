# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files

"""Pytest configuration for the mufusion tests."""

from engine_runs import internal_engine_runs  # noqa: F401

from mufusion._engines.core import _engine_load


def pytest_report_header(config):
    """The engine binary the tests run on: a local build in
    ``_binaries/local/`` when there is one, else CI's."""
    return f"core engine: {_engine_load.engine_path}"
