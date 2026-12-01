"""Docstrings that end with the catalog's definition of an op."""

from __future__ import annotations

import pytest

import mufusion as mu
from mufusion._engines import ops as catalog
from mufusion._engines.tools.gen_ops import load_op_docs


@pytest.mark.parametrize(
    "function, op",
    [
        (mu.convert_colormodel, catalog.convert_colormodel),
        (mu.matmul, catalog.matmul),
    ],
)
def test_a_docstring_ends_with_its_catalog_definition(function, op) -> None:
    heading = f"Definition, from the catalog op ``{op.meta.name}``"
    assert op.doc
    assert heading in function.__doc__
    assert function.__doc__.rstrip().endswith(op.doc.rstrip())


def test_every_op_has_a_definition_of_its_own() -> None:
    missing = [
        name
        for name in catalog.__all__
        if isinstance(getattr(catalog, name), catalog.CatalogOp)
        and not getattr(catalog, name).doc
    ]
    assert missing == []


def test_the_definitions_cite_standards() -> None:
    doc = catalog.convert_colormodel.doc
    for source in ("ITU-R BT.709", "ITU-T T.871", "Smith", "Joblove"):
        assert source in doc


def test_an_op_doc_is_the_comment_block_directly_above_it(tmp_path) -> None:
    path = tmp_path / "ops.yaml"
    path.write_text(
        "ops:\n"
        "  # Heads the group below, set off by a blank line.\n"
        "\n"
        "  # First line.\n"
        "  #\n"
        "  #   an indented formula\n"
        "  - name: first\n"
        "    id: 0\n"
        "  - name: second\n"
        "    id: 1\n"
    )
    assert load_op_docs(path) == {"first": "First line.\n\n  an indented formula"}


def test_an_op_doc_may_not_hold_a_backslash(tmp_path) -> None:
    path = tmp_path / "ops.yaml"
    path.write_text("ops:\n  # a \\ b\n  - name: first\n    id: 0\n")
    with pytest.raises(ValueError, match="backslash"):
        load_op_docs(path)
