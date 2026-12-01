"""Docstrings built from the catalog's definition of an op, as
``.claude/rules/op-docs.md`` lays out."""

from __future__ import annotations

import pytest

import mufusion as mu
from mufusion._engines import ops as catalog
from mufusion._engines.tools.gen_ops import load_op_docs

_OPS = [
    getattr(catalog, name)
    for name in catalog.__all__
    if isinstance(getattr(catalog, name), catalog.CatalogOp)
]

# The functions whose arguments do not map onto their op's attrs, so
# their docstrings append no definition.
_OWN_DOCSTRING = {"composite", "pad", "reshape", "resize", "take", "tile", "transpose"}


@pytest.mark.parametrize("op", _OPS, ids=lambda op: op.meta.name)
def test_each_public_function_documents_its_op(op) -> None:
    name = op.meta.name
    doc = getattr(mu, name).__doc__
    if name in _OWN_DOCSTRING:
        assert doc and "Definition, from the catalog op" not in doc
    elif doc == op.doc:
        pass  # an op bound as it is: its docstring is the definition
    else:
        heading = f"Definition, from the catalog op ``{name}``"
        assert heading in doc
        assert doc.rstrip().endswith(op.doc.rstrip())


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
