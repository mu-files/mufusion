"""The requires_2d / is_cfa / is_3chan op properties and the rgb_ / cfa_ naming rule."""

from __future__ import annotations

import numpy as np
import pytest

import mufusion as mu
from mufusion._array import Array
from mufusion._engines import ops
from mufusion._engines.build import infer_out_meta
from mufusion._engines.ops import OPS_BY_OP
from mufusion._engines.tools.gen_ops import (
    load_ops_yaml,
    resolve_attr_enums,
    validate_ops,
)


def _catalog_op(name, channels, op_id=0, **props):
    return {
        "name": name,
        "id": op_id,
        "inputs": [{"channels": channels}],
        "outputs": [{"channels": "same"}],
        **props,
    }


@pytest.mark.parametrize(
    ("op", "message"),
    [
        (_catalog_op("cfa_thing", 1, requires_2d=True), "named cfa_"),
        (_catalog_op("thing", 1, is_cfa=True, requires_2d=True), "named cfa_"),
        (_catalog_op("rgb_thing", 3), "named rgb_"),
        (_catalog_op("thing", 3, is_3chan=True), "named rgb_"),
        (_catalog_op("cfa_thing", 1, is_cfa=True), "requires requires_2d"),
        (_catalog_op("cfa_thing", "any", is_cfa=True, requires_2d=True), "channels: 1"),
        (_catalog_op("rgb_thing", 1, is_3chan=True), "channels: 3"),
        (
            _catalog_op("rgb_thing", 3, is_3chan=True, is_cfa=True, requires_2d=True),
            "both true",
        ),
    ],
)
def test_gen_ops_rejects_property_violations(op, message):
    with pytest.raises(ValueError, match=message):
        validate_ops([op])


def test_gen_ops_accepts_consistent_properties():
    validate_ops(
        [
            _catalog_op("cfa_thing", 1, 0, is_cfa=True, requires_2d=True),
            _catalog_op("rgb_thing", 3, 1, is_3chan=True),
            _catalog_op("warp_thing", "any", 2, requires_2d=True),
        ]
    )


@pytest.mark.parametrize(
    ("ops", "message"),
    [
        ([_catalog_op("thing", 1, None)], "id must be a non-negative integer"),
        ([_catalog_op("thing", 1, -1)], "id must be a non-negative integer"),
        ([_catalog_op("thing", 1, 2.0)], "id must be a non-negative integer"),
        (
            [_catalog_op("thing", 1, 4), _catalog_op("other", 1, 4)],
            "id 4 is already the id of 'thing'",
        ),
    ],
)
def test_gen_ops_rejects_a_missing_or_repeated_id(ops, message):
    with pytest.raises(ValueError, match=message):
        validate_ops(ops)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (["edge", "reflect"], "must map each value to an integer"),
        ({"edge": None}, "must be a non-negative integer"),
        ({"edge": -1}, "must be a non-negative integer"),
        ({"edge": 0, "reflect": 0}, "0 is already the integer of 'edge'"),
        ({"two words": 0}, "must be an identifier"),
    ],
)
def test_gen_ops_rejects_an_enum_without_distinct_integers(values, message):
    with pytest.raises(ValueError, match=message):
        resolve_attr_enums({"enums": {"pad_mode": values}, "ops": []})


def test_gen_ops_rejects_a_repeated_yaml_key(tmp_path):
    path = tmp_path / "ops.yaml"
    path.write_text("enums:\n  pad_mode:\n    edge: 0\n    edge: 1\nops: []\n")
    with pytest.raises(ValueError, match="line 4: key 'edge' repeats"):
        load_ops_yaml(path)


@pytest.mark.parametrize(
    ("spec", "requires_2d", "is_cfa", "is_3chan"),
    [
        (ops.cfa_demosaic, True, True, False),
        (ops.cfa_normalize_raw, True, True, False),
        (ops.rgb_normalize_raw, True, False, True),
        (ops.rgb_transform, False, False, True),
        (ops.warp_rectilinear, True, False, False),
        (ops.apply_gain_map, True, False, False),
        (ops.lut, False, False, False),
    ],
    ids=lambda value: value.meta.name if isinstance(value, ops.CatalogOp) else None,
)
def test_catalog_op_meta_reports_properties(spec, requires_2d, is_cfa, is_3chan):
    meta = spec.meta
    assert (meta.requires_2d, meta.is_cfa, meta.is_3chan) == (
        requires_2d,
        is_cfa,
        is_3chan,
    )


def test_every_catalog_op_follows_the_naming_rule():
    for op in OPS_BY_OP.values():
        meta = op.meta
        name = meta.name
        assert meta.is_cfa == name.startswith("cfa_"), name
        assert meta.is_3chan == name.startswith("rgb_"), name
        assert not meta.is_cfa or meta.requires_2d, name


def _normalize_attrs(channels):
    return dict(
        black_level=np.full(channels, 100.0, dtype=np.float32),
        black_repeat_rows=1,
        black_repeat_cols=1,
        white_level=np.full(channels, 1100.0, dtype=np.float32),
    )


@pytest.mark.parametrize(
    ("op_name", "src"),
    [
        (
            "rgb_normalize_raw",
            np.array([[[100, 600, 1100], [350, 850, 1600]]], dtype=np.uint16),
        ),
        ("cfa_normalize_raw", np.array([[100, 600], [1100, 1600]], dtype=np.uint16)),
    ],
    ids=["rgb", "mono"],
)
def test_normalize_raw_matches_numpy(op_name, src):
    channels = src.shape[2] if src.ndim == 3 else 1
    normalize_raw = getattr(mu, op_name)
    out = normalize_raw(Array(src), **_normalize_attrs(channels)).realize()
    expected = np.clip((src.astype(np.float32) - 100.0) / 1000.0, 0.0, 1.0)
    np.testing.assert_allclose(np.asarray(out).reshape(src.shape), expected, atol=1e-6)


def test_cfa_normalize_raw_rejects_three_channels():
    with pytest.raises(ValueError, match="expected 1 channel"):
        mu.cfa_normalize_raw(
            Array(np.zeros((2, 2, 3), dtype=np.uint16)), **_normalize_attrs(1)
        )


def test_rgb_normalize_raw_rejects_one_channel():
    with pytest.raises(ValueError, match="expected 3 channel"):
        mu.rgb_normalize_raw(
            Array(np.zeros((2, 2), dtype=np.uint16)), **_normalize_attrs(3)
        )


# The ops that set their output's placement themselves. Each one moves,
# resizes or reorders the rows and columns, or, for the broadcast ops,
# picks one of several inputs. Every other op keeps its input's.
_OPS_WITH_OWN_PLACEMENT = {
    "add",
    "subtract",
    "multiply",
    "divide",
    "floor_divide",
    "remainder",
    "fmod",
    "minimum",
    "maximum",
    "hypot",
    "power",
    "arctan2",
    "convert_colormodel",
    "logical_and",
    "logical_or",
    "logical_xor",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "left_shift",
    "right_shift",
    "equal",
    "not_equal",
    "less",
    "less_equal",
    "greater",
    "greater_equal",
    "window",
    "pad",
    "tile",
    "take",
    "resize",
    "orientation",
    "transpose",
    "reshape",
}


def test_only_the_listed_ops_set_their_own_placement():
    """An op added with its own output meta has to be added to the list,
    after checking that it means to change the placement."""
    own = {op.meta.name for op in OPS_BY_OP.values() if op.geometry is not None}
    assert own == _OPS_WITH_OWN_PLACEMENT


def _offset_inputs(channels):
    """An odd-offset slice and an odd-offset window of a larger image, with
    ``channels`` channels."""
    shape = (40, 60) if channels == 1 else (40, 60, channels)
    x = Array(np.zeros(shape, np.float32))
    return {
        "slice": x[5:31, 7:51],
        "window": x.window(np.s_[5:31, 7:51], mode="crop_oob_valid"),
    }


@pytest.mark.parametrize(
    "op",
    sorted(
        (op for op in OPS_BY_OP.values() if op.geometry is None and op.n_inputs >= 1),
        key=lambda op: op.meta.name,
    ),
    ids=lambda op: op.meta.name,
)
def test_an_op_without_its_own_placement_keeps_its_inputs(op):
    """The output of an op that does not move the rows and columns has its
    input's origin, canvas and ``oob_valid``, so a later op that reads
    pixel positions measures them as on the input."""
    channels = op.in_channels[0] or 3
    attrs = {"dest_dtype": "float32", "dtype": "float32", "columns": 3}
    for kind, x in _offset_inputs(channels).items():
        out = infer_out_meta(op, x, attrs)
        placement = (out.origin, out.canvas, out.oob_valid)
        assert placement == (x.meta.origin, x.meta.canvas, x.meta.oob_valid), kind
