#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files
"""Generate mufusion._engines.ops from the portable ops.yaml catalog.

Reads:
  mufusion/_engines/catalog/ops.yaml

Writes:
  mufusion/_engines/ops.py

Run from anywhere (stdlib only, no PyYAML):
  python -m mufusion._engines.tools.gen_ops

The output goes through ``ruff format`` before it is written, so CI's
``ruff format --check`` passes on it: the ruff named by ``$RUFF``, else
the one on ``PATH``. Without one the file is written unformatted, with a
warning. Use the ruff version CI pins, since another version may format
differently.

Catalog YAML is a constrained subset: top-level maps, list-of-maps,
scalar string/int values, ``#`` comments.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ENGINES_DIR = Path(__file__).resolve().parents[1]
YAML_PATH = ENGINES_DIR / "catalog" / "ops.yaml"
OPS_OUT = ENGINES_DIR / "ops.py"

# Defined in the header of catalog/ops.yaml. The engine's
# tools/gen_op_catalog.py applies the same rules in validate_op_properties.
OP_PROPERTIES = ("requires_2d", "is_cfa", "is_3chan")


def _parse_scalar(raw: str):
    raw = raw.strip()
    if not raw:
        return ""
    if (raw[0] == raw[-1]) and raw[0] in "\"'":
        return raw[1:-1]
    if raw == "true":
        return True
    if raw == "false":
        return False
    if raw == "[]":
        return []
    if re.fullmatch(r"-?\d+", raw):
        return int(raw)
    return raw


def load_ops_yaml(path: Path) -> dict[str, Any]:
    """Indentation-based loader for the catalog YAML subset."""
    lines = []
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        content = raw.strip()
        if "#" in content and '"' not in content and "'" not in content:
            content = content.split("#", 1)[0].rstrip()
        lines.append((lineno, indent, content))

    def parse_block(start: int, min_indent: int):
        if start >= len(lines):
            return None, start
        _, ind0, c0 = lines[start]
        if ind0 <= min_indent:
            return None, start
        if c0.startswith("- "):
            return parse_seq(start, ind0)
        return parse_map(start, ind0)

    def parse_map(start: int, map_indent: int):
        result = {}
        i = start
        while i < len(lines):
            lineno, ind, content = lines[i]
            if ind < map_indent:
                break
            if ind > map_indent:
                raise ValueError(f"line {lineno}: unexpected indent in map")
            if content.startswith("- "):
                break
            if ":" not in content:
                raise ValueError(f"line {lineno}: expected key: {content!r}")
            k, _, v = content.partition(":")
            k = k.strip()
            v = v.strip()
            if k in result:
                raise ValueError(f"line {lineno}: key {k!r} repeats")
            i += 1
            if v == "":
                child, i = parse_block(i, map_indent)
                result[k] = child if child is not None else None
            else:
                result[k] = _parse_scalar(v)
        return result, i

    def parse_seq(start: int, seq_indent: int):
        result = []
        i = start
        while i < len(lines):
            lineno, ind, content = lines[i]
            if ind < seq_indent:
                break
            if ind > seq_indent:
                raise ValueError(f"line {lineno}: unexpected indent in seq")
            if not content.startswith("- "):
                break
            rest = content[2:].strip()
            i += 1
            if ":" not in rest:
                # Plain scalar list item (e.g. an attr `values` entry).
                result.append(_parse_scalar(rest))
                continue
            k, _, v = rest.partition(":")
            k = k.strip()
            v = v.strip()
            if v:
                item = {k: _parse_scalar(v)}
            else:
                # The key sits two columns right of the "- ", so its block is
                # indented further than that.
                child, i = parse_block(i, seq_indent + 2)
                item = {k: child}
            while i < len(lines):
                ln, ind2, c2 = lines[i]
                if ind2 <= seq_indent:
                    break
                if c2.startswith("- "):
                    break
                if ":" not in c2:
                    raise ValueError(f"line {ln}: expected key in list item")
                ck, _, cv = c2.partition(":")
                ck = ck.strip()
                cv = cv.strip()
                i += 1
                if cv == "":
                    child, i = parse_block(i, ind2)
                    item[ck] = child
                else:
                    item[ck] = _parse_scalar(cv)
            result.append(item)
        return result, i

    doc, end = parse_map(0, 0)
    if end != len(lines):
        raise ValueError(f"unconsumed YAML starting line {lines[end][0]}")
    if "ops" not in doc or not isinstance(doc["ops"], list):
        raise ValueError("ops.yaml must contain an ops: list")
    return doc


def load_op_docs(path: Path) -> dict[str, str]:
    """The comment block directly above each op's ``- name:`` line, keyed
    by the op's name, with each line's ``#`` and the one space after it
    removed. A blank line, or any line that is not a comment, between the
    block and the op ends the block, so a comment that heads a group of
    ops, set off by a blank line, is no op's doc."""
    docs: dict[str, str] = {}
    block: list[str] = []
    for raw in path.read_text().splitlines():
        stripped = raw.strip()
        if stripped.startswith("#"):
            text = stripped[1:]
            block.append(text[1:] if text.startswith(" ") else text)
            continue
        match = re.fullmatch(r"\s*- name:\s*(\S+)", raw)
        if match and block:
            name = _parse_scalar(match.group(1))
            text = "\n".join(block).strip("\n")
            if '"""' in text or "\\" in text:
                raise ValueError(f'op {name!r}: its comment holds """ or a backslash')
            docs[name] = text
        block = []
    return docs


# A fixed dtype name the catalog may name. The array module resolves it
# with supported_dtype when a node is built.
_DTYPE_NAMES = ("float32", "float16", "uint8", "uint16", "bool")


def _out_dtype_expr(out_spec: dict[str, Any]) -> str:
    """The dtype rule, as data: a name, not a function.

    ``{from_attr: key}`` is ``"attr:key"``. With ``default: rule`` it is
    ``"attr:key|rule"``: the attr is optional, and without it the result
    follows ``rule``.
    """
    dtype_spec = out_spec.get("dtype", "same")
    if dtype_spec is None or dtype_spec == "same":
        return '"same"'
    if dtype_spec in (
        "float_of_input",
        "float_holding_input",
        "promoted",
        "float_of_promoted",
        "float_holding_promoted",
    ):
        return f'"{dtype_spec}"'
    if isinstance(dtype_spec, dict):
        attr_key = dtype_spec.get("from_attr")
        if not attr_key:
            raise ValueError(f"invalid dtype spec: {dtype_spec!r}")
        default = dtype_spec.get("default")
        if default is None:
            return f'"attr:{attr_key}"'
        if isinstance(default, dict):
            raise ValueError(f"invalid dtype spec: {dtype_spec!r}")
        default_expr = _out_dtype_expr({"dtype": default})
        return f'"attr:{attr_key}|{default_expr[1:-1]}"'
    if isinstance(dtype_spec, str):
        if dtype_spec not in _DTYPE_NAMES:
            raise ValueError(f"invalid dtype spec: {dtype_spec!r}")
        return f'"dtype:{dtype_spec}"'
    raise ValueError(f"invalid dtype spec: {dtype_spec!r}")


def _out_channels_expr(out_spec: dict[str, Any]) -> str:
    """The channel rule, as data: a name, not a function."""
    ch = out_spec.get("channels", "same")
    if ch == "same":
        return '"same"'
    if isinstance(ch, dict):
        attr_key = ch.get("from_attr")
        if not attr_key:
            raise ValueError(f"invalid channels spec: {ch!r}")
        return f'"attr:{attr_key}"'
    return f'"n:{int(ch)}"'


def _geometry_expr(out_spec: dict[str, Any]) -> str:
    """The geometry policy name, or ``None``. The array module applies it."""
    geom = out_spec.get("geometry")
    if geom is None:
        return "None"
    if not isinstance(geom, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", geom):
        raise ValueError(f"outputs.geometry must be a Python identifier, got {geom!r}")
    return repr(geom)


def _in_channels_expr(inputs: list[dict[str, Any]]) -> str:
    """One channel count per input entry; ``None`` is ``channels: any``."""
    counts = []
    for entry in inputs:
        ch = entry.get("channels", "any")
        counts.append("None" if ch == "any" else str(int(ch)))
    trailing_comma = "," if len(counts) == 1 else ""
    return "(" + ", ".join(counts) + trailing_comma + ")"


def _has_variable_input(inputs: list[dict[str, Any]]) -> bool:
    return bool(inputs) and inputs[-1].get("variable", False) is True


def resolve_attr_enums(doc: dict[str, Any]) -> None:
    """Inline `enum: <name>` attr references from the top-level `enums:` map.

    The emitted attr spec carries the enum's `values`, each name mapped to
    its integer, so runtime validation and the wire need no catalog lookup.
    """
    enums = doc.get("enums") or {}
    _validate_enums(enums)
    for op in doc["ops"]:
        for a in op.get("attrs") or []:
            ref = a.pop("enum", None)
            if ref is None:
                continue
            if a.get("type") != "string":
                raise ValueError(
                    f"op {op['name']!r} attr {a.get('key')!r}: "
                    "enum requires type: string"
                )
            if "values" in a:
                raise ValueError(
                    f"op {op['name']!r} attr {a.get('key')!r}: "
                    "enum and values are mutually exclusive"
                )
            if ref not in enums:
                raise ValueError(
                    f"op {op['name']!r} attr {a.get('key')!r}: "
                    f"unknown enum {ref!r} (defined: {sorted(enums)})"
                )
            a["values"] = dict(enums[ref])


def _validate_enums(enums: dict[str, Any]) -> None:
    """Each enum maps value names to integers, distinct within the enum. A
    name is an identifier, and an integer is non-negative and fits in an
    int32. The core engine's catalog generator applies the same rule."""
    for name, values in enums.items():
        if not isinstance(values, dict) or not values:
            raise ValueError(f"enums.{name}: must map each value to an integer")
        seen: dict[int, str] = {}
        for text, number in values.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text):
                raise ValueError(f"enums.{name}: value {text!r} must be an identifier")
            if type(number) is not int or not 0 <= number < 2**31:
                raise ValueError(
                    f"enums.{name}.{text}: must be a non-negative integer, "
                    f"got {number!r}"
                )
            if number in seen:
                raise ValueError(
                    f"enums.{name}.{text}: {number} is already the integer "
                    f"of {seen[number]!r}"
                )
            seen[number] = text


def gen_ops_py(doc: dict[str, Any], op_docs: dict[str, str]) -> str:
    ops = doc["ops"]
    lines = [
        "# Generated by mufusion._engines.tools.gen_ops — do not edit.",
        "# Catalog records + OPS_BY_OP from _engines/catalog/ops.yaml.",
        "# This module imports neither the graph nor the array.",
        "from __future__ import annotations",
        "",
        "import json",
        "from dataclasses import dataclass",
        "from enum import IntEnum",
        "",
        "",
        "class Op(IntEnum):",
        '    """Each catalog op, valued by its ``id`` in the catalog.',
        "",
        "    Every engine identifies an op by this integer. ``Op(n)`` is the op",
        "    with id ``n`` and ``.name`` is its catalog name.",
        '    """',
        "",
    ]
    for op in ops:
        lines.append(f"    {op['name']} = {op['id']}")
    lines += [
        "",
        "",
        "@dataclass(frozen=True)",
        "class OpMeta:",
        '    """One catalog op and its properties that are not attrs."""',
        "",
        "    op: Op",
        "    requires_2d: bool = False",
        "    is_cfa: bool = False",
        "    is_3chan: bool = False",
        "",
        "    @property",
        "    def name(self) -> str:",
        '        """The op\'s catalog name."""',
        "        return self.op.name",
        "",
        "",
        "@dataclass(frozen=True)",
        "class CatalogOp:",
        '    """One catalog op: counts, attrs, and the rules for its result.',
        "",
        "    ``dtype`` is ``same``, ``float_of_input``, ``float_holding_input``,",
        "    ``promoted``, ``float_of_promoted``, ``float_holding_promoted``,",
        "    ``dtype:<name>``, or ``attr:<key>``. ``channels`` is ``same``,",
        "    ``n:<count>``, or ``attr:<key>``. ``geometry`` names the result-meta",
        "    policy, or is ``None`` when the result keeps input 0's shape.",
        "    ``doc`` is the catalog's comment on the op, what it computes, or",
        '    ``""`` when the op has none of its own.',
        '    """',
        "",
        "    meta: OpMeta",
        "    in_channels: tuple",
        "    n_inputs: int",
        "    variable_input: bool",
        "    attr_specs: tuple",
        "    dtype: str",
        "    channels: str",
        "    geometry: str | None",
        '    doc: str = ""',
        "",
        "    def writes_input_meta(self) -> bool:",
        '        """True when the result of matching inputs, with no attrs, is',
        "        input 0's meta.",
        "",
        "        Every attr of the op is optional, its geometry is ``broadcast``,",
        "        and its dtype rule without attrs is ``same`` or ``promoted``,",
        "        which keep a dtype both inputs have.",
        '        """',
        '        rule = self.dtype.rsplit("|", 1)[-1]',
        "        return (",
        '            all(item.get("optional") for item in self.attr_specs)',
        '            and self.geometry == "broadcast"',
        '            and rule in ("same", "promoted")',
        "        )",
        "",
        "",
    ]

    names: list[str] = []
    for op in ops:
        name = op["name"]
        names.append(name)
        attrs = op.get("attrs") or []
        inputs = op.get("inputs")
        if inputs is None:
            inputs = [{"channels": "any"}]
        outputs = op.get("outputs") or [{"channels": "same"}]
        if len(outputs) != 1:
            raise ValueError(f"op {name!r}: only single-output ops are supported")
        out_spec = outputs[0]
        attrs_json = json.dumps(attrs, indent=2, sort_keys=True)
        props = ", ".join(f"{key}={bool(op.get(key, False))}" for key in OP_PROPERTIES)
        lines.append(f"{name} = CatalogOp(")
        lines.append(f"    meta=OpMeta(op=Op.{name}, {props}),")
        lines.append(f"    in_channels={_in_channels_expr(inputs)},")
        lines.append(f"    n_inputs={len(inputs)},")
        lines.append(f"    variable_input={_has_variable_input(inputs)},")
        lines.append(f"    attr_specs=tuple(json.loads(r'''{attrs_json}''')),")
        lines.append(f"    dtype={_out_dtype_expr(out_spec)},")
        lines.append(f"    channels={_out_channels_expr(out_spec)},")
        lines.append(f"    geometry={_geometry_expr(out_spec)},")
        if name in op_docs:
            lines.append(f'    doc="""\\\n{op_docs[name]}""",')
        lines.append(")")
        lines.append("")

    # Code names an op by its record, such as ``ops.add``, never by a
    # string, so no table here is keyed by name.
    lines.append("OPS_BY_OP = {")
    for name in names:
        lines.append(f"    Op.{name}: {name},")
    lines.append("}")
    lines.append("")
    # __all__ lets mufusion star-import exactly the catalog surface.
    lines.append("__all__ = [")
    lines.append("    'OPS_BY_OP',")
    lines.append("    'Op',")
    for name in sorted(names):
        lines.append(f"    {name!r},")
    lines.append("]")
    lines.append("")
    return "\n".join(lines)


def validate_ops(ops: list[dict[str, Any]]) -> None:
    if not ops:
        raise ValueError("No ops in catalog")
    for op in ops:
        if "name" not in op:
            raise ValueError(f"op missing name: {op}")
        if "affinity" in op:
            raise ValueError(
                f"op {op['name']!r}: affinity is not allowed "
                "(catalog is portable interface only)"
            )
        if "inputs" not in op or not op.get("outputs"):
            raise ValueError(f"op {op['name']!r}: inputs and outputs are required")
        if not isinstance(op["inputs"], list):
            raise ValueError(f"op {op['name']!r}: inputs must be a list")
        if len(op["outputs"]) != 1:
            raise ValueError(f"op {op['name']!r}: only single-output ops are supported")
        geom = (op["outputs"][0] or {}).get("geometry")
        if geom is not None:
            _geometry_expr({"geometry": geom})
        _validate_input_entries(op)
        _validate_op_properties(op)
    _validate_op_ids(ops)


def _validate_op_ids(ops: list[dict[str, Any]]) -> None:
    """Every op has an ``id`` no other op has: a non-negative integer that
    fits in an int32. The core engine's catalog generator applies the same
    rule."""
    seen: dict[int, str] = {}
    for op in ops:
        name = op["name"]
        op_id = op.get("id")
        if type(op_id) is not int or not 0 <= op_id < 2**31:
            raise ValueError(
                f"op {name!r}: id must be a non-negative integer, got {op_id!r}"
            )
        if op_id in seen:
            raise ValueError(
                f"op {name!r}: id {op_id} is already the id of {seen[op_id]!r}"
            )
        seen[op_id] = name


def _validate_input_entries(op: dict[str, Any]) -> None:
    """Each ``inputs:`` entry has ``channels`` an int or ``any``, and only the
    last entry may say ``variable: true``. The engine's tools/gen_op_catalog.py
    applies the same rules in validate_input_entries."""
    name = op["name"]
    entries = op["inputs"]
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"op {name!r}: inputs[{index}] must be a map")
        channels = entry.get("channels", "any")
        if channels != "any" and not isinstance(channels, int):
            raise ValueError(
                f"op {name!r}: inputs[{index}].channels must be an int or any"
            )
        variable = entry.get("variable", False)
        if not isinstance(variable, bool):
            raise ValueError(
                f"op {name!r}: inputs[{index}].variable must be true or false"
            )
        if variable and index != len(entries) - 1:
            raise ValueError(f"op {name!r}: only the last input entry may be variable")


def _validate_op_properties(op: dict[str, Any]) -> None:
    """Raise ``ValueError`` when the op properties disagree with the name or channels."""
    name = op["name"]
    for key in OP_PROPERTIES:
        if not isinstance(op.get(key, False), bool):
            raise ValueError(f"op {name!r}: {key} must be true or false")
    requires_2d = op.get("requires_2d", False)
    is_cfa = op.get("is_cfa", False)
    is_3chan = op.get("is_3chan", False)
    inputs = op["inputs"]
    in_channels = inputs[0].get("channels", "any") if inputs else "any"
    if is_cfa and is_3chan:
        raise ValueError(f"op {name!r}: is_cfa and is_3chan are both true")
    if is_cfa != name.startswith("cfa_"):
        raise ValueError(
            f"op {name!r}: an op is named cfa_... exactly when it sets is_cfa: true"
        )
    if is_3chan != name.startswith("rgb_"):
        raise ValueError(
            f"op {name!r}: an op is named rgb_... exactly when it sets is_3chan: true"
        )
    if is_cfa and not requires_2d:
        raise ValueError(f"op {name!r}: is_cfa requires requires_2d: true")
    if is_cfa and in_channels != 1:
        raise ValueError(f"op {name!r}: is_cfa requires inputs[0].channels: 1")
    if is_3chan and in_channels != 3:
        raise ValueError(f"op {name!r}: is_3chan requires inputs[0].channels: 3")


def ruff_formatted(text: str) -> str:
    """``text`` as ``ruff format`` writes ``OPS_OUT``, or ``text`` itself,
    with a warning, when no ruff is found."""
    ruff = os.environ.get("RUFF") or shutil.which("ruff")
    if ruff is None:
        print(
            f"warning: no ruff found; {OPS_OUT.name} is unformatted and CI's "
            "ruff format --check will fail on it. Set RUFF to CI's ruff.",
            file=sys.stderr,
        )
        return text
    result = subprocess.run(
        [ruff, "format", "--stdin-filename", str(OPS_OUT), "-"],
        input=text,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def main() -> int:
    if not YAML_PATH.is_file():
        print(f"Missing catalog: {YAML_PATH}", file=sys.stderr)
        return 1
    try:
        doc = load_ops_yaml(YAML_PATH)
        validate_ops(doc.get("ops") or [])
        resolve_attr_enums(doc)
        text = gen_ops_py(doc, load_op_docs(YAML_PATH))
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1

    OPS_OUT.write_text(ruff_formatted(text))
    print(f"Wrote {OPS_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
