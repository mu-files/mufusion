"""Python binding smoke tests for mufusion._engines.core._engine_load."""

import numpy as np
import pytest

from mufusion._engines.ops import catalog_op

_TAG_SIDE = 3


def _desc(ident, shape):
    """One array desc: the whole image, origin zero, channels last."""
    ndim = len(shape)
    padded = tuple(shape) + (0,) * (4 - ndim)
    width = shape[0] if ndim == 1 else shape[1]
    height = 1 if ndim == 1 else shape[0]
    return [
        ident,
        np.dtype(np.float32).num,
        ndim,
        *padded,
        -1,
        0,
        0,
        0,
        0,
        width,
        height,
        1,
    ]


def _graph(descs, inputs, output, nodes):
    """The integer wire for ``nodes``.

    An attr is ``(key, tag, payload)``. A side attr's payload is the
    value itself. A node has one output.
    """
    words = [len(descs), len(inputs), output, len(nodes)]
    for desc in descs:
        words.extend(desc)
    words.extend(inputs)
    sides = []
    for _node_id, op, node_inputs, node_outputs, attrs in nodes:
        spec = catalog_op(op)
        packed = []
        for key, tag, payload in attrs:
            key_index = next(
                index
                for index, item in enumerate(spec.attr_specs)
                if item["key"] == key
            )
            if tag == _TAG_SIDE:
                packed.append((key_index, tag, len(sides)))
                sides.append(payload)
            else:
                packed.append((key_index, tag, payload))
        words.extend((int(spec.meta.op), len(node_inputs), len(packed)))
        words.extend(node_inputs)
        words.append(node_outputs[0])
        for key_index, tag, payload in packed:
            words.extend((key_index, tag, payload))
    return np.array(words, np.int32), sides


def test_execute_graph_sub_mul():
    from mufusion._engines.core import _engine_load

    h = w = 2
    desc = _desc(0, (h, w))
    graph = _graph(
        [desc, _desc(1, (h, w)), _desc(2, (h, w))],
        [0],
        2,
        [
            (0, "sub_scalar", [0], [1], [("value", _TAG_SIDE, [1.0])]),
            (1, "mul_scalar", [1], [2], [("value", _TAG_SIDE, [2.0])]),
        ],
    )
    inp = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    out = np.full((h, w), -1.0, dtype=np.float32)
    _engine_load.execute_graph(graph, [inp, None, None], out)
    np.testing.assert_allclose(out, [[0.0, 2.0], [4.0, 6.0]])


def test_execute_graph_unknown_op():
    from mufusion._engines.core import _engine_load

    words = [2, 1, 1, 1]
    words.extend(_desc(0, (1, 1)))
    words.extend(_desc(1, (1, 1)))
    words.append(0)
    words.extend((1_000_000, 1, 0, 0, 1))
    graph = (np.array(words, np.int32), [])
    inp = np.zeros((1, 1), dtype=np.float32)
    out = np.zeros((1, 1), dtype=np.float32)
    with pytest.raises(RuntimeError, match="UNKNOWN_OP"):
        _engine_load.execute_graph(graph, [inp, None], out)


def test_execute_graph_rgb_matrix_3x3_identity():
    from mufusion._engines.core import _engine_load

    eye = np.eye(3, dtype=np.float32).reshape(-1)
    graph = _graph(
        [_desc(0, (1, 1, 3)), _desc(1, (1, 1, 3))],
        [0],
        1,
        [(0, "rgb_matrix_3x3", [0], [1], [("matrix", _TAG_SIDE, eye)])],
    )
    inp = np.array([[[0.25, 0.5, 0.75]]], dtype=np.float32)
    out = np.zeros_like(inp)
    _engine_load.execute_graph(graph, [inp, None], out)
    np.testing.assert_allclose(out, inp)


_ROW = np.arange(8, dtype=np.float32)


@pytest.mark.parametrize(
    "src",
    [
        _ROW[None, :],
        np.broadcast_to(_ROW, (1, 8)),
        _ROW[:, None],
        np.array([1.0, 2.0, 3.0], dtype=np.float32)[None, None, :],
        np.arange(6, dtype=np.float32).reshape(2, 3)[:, :, None],
    ],
    ids=[
        "row_newaxis",
        "row_broadcast",
        "column_newaxis",
        "pixel_newaxis",
        "channel_newaxis",
    ],
)
def test_length_one_axis_binds_without_a_copy(src):
    """NumPy gives an axis of length 1 an arbitrary stride, often 0."""
    import mufusion as mu

    arr = mu.Array(src)
    assert arr._node is None
    assert np.shares_memory(arr.realize(), src)
    np.testing.assert_array_equal((arr * 2).realize(), src * 2)
