# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 mu-files

"""The render's working dtype: the linearization sets it, and every op after
it keeps it to the output of OpcodeList3, so a 16-bit working dtype runs the
engine's 16-bit ops and the graph holds no dtype convert. The first color
step reads it and computes in float32.

How close a 16-bit render comes to dng_validate's is checked by the
dng_validate comparisons in ``test_dng_render.py``, for each working dtype.
"""

import numpy as np
import pytest
from click.testing import CliRunner
from synthetic_dng import (
    fix_vignette_radial,
    gain_map,
    map_polynomial,
    opcode_list,
    rgb_ramp,
    rggb,
    stored_samples,
    write_synthetic_dng,
)

from mufusion import Array
from mufusion._engines.ops import Op
from muraw import imgio
from muraw.cli import cli
from muraw.dngio import DngFile
from muraw.raw_render import (
    DemosaicAlgorithm,
    apply_opcodes,
    apply_opcodes_cfa,
    parse_opcode_list,
)

HEIGHT, WIDTH = 64, 96
FULL = (0, 0, HEIGHT, WIDTH)
BLACK_LEVEL = 512
WORKING_DTYPES = ["uint16", "float16", "float32"]

# A gain map of 3 x 4 points that brightens the image by 10 to 40%.
GAINS = np.linspace(1.1, 1.4, 12, dtype=np.float32).reshape(3, 4, 1)
GAIN_MAP = gain_map(GAINS, FULL, origin=(0.0, 0.0), spacing=(0.5, 1 / 3))
VIGNETTE = fix_vignette_radial((0.3, -0.1), 0.5, 0.5)


def _arrays(array, op):
    """The arrays of ``array``'s graph that ``op`` computes, each once."""
    found, seen, pending = [], set(), [array]
    while pending:
        current = pending.pop()
        node = current._node
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        if node.op is op:
            found.append(current)
        pending.extend(node.inputs)
    return found


def _cfa_dng(path, opcode_lists=None):
    """A uint16 RGGB DNG of the ramp, with a black level, so that the
    linearization normalizes it rather than only converting it."""
    cfa = stored_samples(rggb(rgb_ramp(HEIGHT, WIDTH)), "uint16")
    return write_synthetic_dng(path, cfa, "CFA", opcode_lists, black_level=BLACK_LEVEL)


def _unit(array):
    """``array``'s samples as float64 in [0, 1]."""
    samples = array.realize()
    if samples.dtype == np.uint16:
        return samples / 65535
    return samples.astype(np.float64)


@pytest.mark.parametrize("dtype", WORKING_DTYPES)
@pytest.mark.parametrize(
    "algorithm",
    [DemosaicAlgorithm.BILINEAR, DemosaicAlgorithm.EA, DemosaicAlgorithm.EA_FAST],
)
def test_camera_raw_stays_in_the_working_dtype(tmp_path, dtype, algorithm):
    with DngFile(_cfa_dng(tmp_path / "cfa.dng")) as dng:
        camera = dng.get_camera_raw(demosaic_algorithm=algorithm, working_dtype=dtype)
    assert camera.dtype == dtype
    for op in (Op.cfa_normalize_raw, Op.cfa_demosaic):
        (computed,) = _arrays(camera, op)
        assert computed.dtype == dtype
        assert computed._node.inputs[0].dtype == (
            "uint16" if op is Op.cfa_normalize_raw else dtype
        )
    assert not _arrays(camera, Op.convert_dtype)


# How far a 16-bit bilinear camera image may be from the float32 one, as
# (rtol, atol). A uint16 image is rounded to a code at the normalization
# and at the demosaic; measured, it is within 0.9 codes. A float16 image,
# of 11 significant bits, is rounded at the same steps; measured, it is
# within 1.3 units in the last place, and the test allows 2 units, 2**-9
# of the value.
BILINEAR_TOLERANCE = {"uint16": (0, 1.5 / 65535), "float16": (2.0**-9, 2.0**-14)}


@pytest.mark.parametrize("dtype", ["uint16", "float16"])
def test_bilinear_camera_raw_matches_float32(tmp_path, dtype):
    with DngFile(_cfa_dng(tmp_path / "cfa.dng")) as dng:
        want = _unit(
            dng.get_camera_raw(
                demosaic_algorithm=DemosaicAlgorithm.BILINEAR, working_dtype="float32"
            )
        )
        got = _unit(
            dng.get_camera_raw(
                demosaic_algorithm=DemosaicAlgorithm.BILINEAR, working_dtype=dtype
            )
        )
    rtol, atol = BILINEAR_TOLERANCE[dtype]
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)


def test_camera_raw_rejects_another_working_dtype(tmp_path):
    with DngFile(_cfa_dng(tmp_path / "cfa.dng")) as dng:
        with pytest.raises(ValueError, match="working_dtype"):
            dng.get_camera_raw(working_dtype=np.uint8)


@pytest.mark.parametrize("dtype", WORKING_DTYPES)
def test_opcode_list2_runs_in_the_working_dtype(tmp_path, dtype):
    """GainMap and FixVignetteRadial read a float16 map in a 16-bit working
    dtype, and a float32 map in float32."""
    lists = {"OpcodeList2": opcode_list(GAIN_MAP, VIGNETTE)}
    with DngFile(_cfa_dng(tmp_path / "cfa.dng", lists)) as dng:
        camera = dng.get_camera_raw(
            demosaic_algorithm=DemosaicAlgorithm.BILINEAR, working_dtype=dtype
        )
    map_dtype = "float32" if dtype == "float32" else "float16"
    gained = _arrays(camera, Op.apply_gain_map)
    assert len(gained) == 2
    for array in gained:
        image, gains = array._node.inputs
        assert (array.dtype, image.dtype, gains.dtype) == (dtype, dtype, map_dtype)
    assert camera.dtype == dtype


@pytest.mark.parametrize("dtype", WORKING_DTYPES)
def test_cfa_opcodes_run_in_the_image_dtype(dtype):
    """OpcodeList1 runs in the stored samples' dtype, whatever the working
    dtype, and OpcodeList2 in the working dtype."""
    opcodes = parse_opcode_list(
        opcode_list(GAIN_MAP, map_polynomial([0.01, 0.9], FULL))
    )
    cfa = stored_samples(rggb(rgb_ramp(HEIGHT, WIDTH)) * 0.6, dtype)
    got = apply_opcodes_cfa(Array(cfa), opcodes, "OpcodeList1")
    (gained,) = _arrays(got, Op.apply_gain_map)
    (mapped,) = _arrays(got, Op.map_polynomial)
    assert got.dtype == gained.dtype == mapped.dtype == dtype
    map_dtype = "float32" if dtype == "float32" else "float16"
    assert gained._node.inputs[1].dtype == map_dtype
    assert not _arrays(got, Op.convert_dtype)


def _warp(radial):
    """A WarpRectilinear opcode as ``parse_opcode_list`` gives it, with one
    plane's radial coefficients kr0, kr2, kr4, kr6 and no tangential term."""
    return {
        "type": "WarpRectilinear",
        "id": 1,
        "num_planes": 1,
        "planes": [{"radial": list(radial), "tangential": [0.0, 0.0]}],
        "center_x": 0.5,
        "center_y": 0.5,
    }


@pytest.mark.parametrize("dtype", ["uint16", "float16"])
def test_opcode_list3_runs_in_float32_from_a_warp(dtype):
    (poly,) = parse_opcode_list(
        opcode_list(map_polynomial([0.01, 0.9], FULL, planes=3))
    )
    rgb = Array(stored_samples(rgb_ramp(HEIGHT, WIDTH), dtype))

    kept = apply_opcodes(rgb, [poly])
    assert kept.dtype == dtype

    got = apply_opcodes(rgb, [poly, _warp((1.0, 0.01, 0.0, 0.0)), poly])
    assert got.dtype == "float32"
    (warped,) = _arrays(got, Op.warp_rectilinear)
    assert warped._node.inputs[0].dtype == "float32"
    assert sorted(
        str(array.dtype) for array in _arrays(got, Op.map_polynomial)
    ) == sorted([dtype, "float32"])


@pytest.mark.parametrize("dtype", WORKING_DTYPES)
def test_render_holds_no_dtype_convert(tmp_path, dtype):
    """The first color step reads the demosaic's output in the working dtype
    and writes float32."""
    with DngFile(_cfa_dng(tmp_path / "cfa.dng")) as dng:
        rendered = dng.render_raw(
            output_dtype=np.uint16,
            demosaic_algorithm=DemosaicAlgorithm.BILINEAR,
            working_dtype=dtype,
        )
    assert rendered.dtype == "uint16"
    assert not _arrays(rendered, Op.convert_dtype)
    (demosaiced,) = _arrays(rendered, Op.cfa_demosaic)
    assert demosaiced.dtype == dtype
    (clipped,) = [
        array
        for array in _arrays(rendered, Op.minimum)
        if array._node.inputs[0] is demosaiced
    ]
    assert clipped.dtype == "float32"


@pytest.mark.parametrize("dtype", WORKING_DTYPES)
def test_linear_raw_of_16_bits_is_normalized_in_the_working_dtype(tmp_path, dtype):
    """A uint16 LinearRaw with no black level, whose samples are already
    full-scale codes, still goes through the normalization, which sets the
    working dtype."""
    rgb = stored_samples(rgb_ramp(HEIGHT, WIDTH), "uint16")
    path = write_synthetic_dng(tmp_path / "rgb.dng", rgb, "LINEAR_RAW")
    with DngFile(path) as dng:
        camera = dng.get_camera_raw(working_dtype=dtype)
    (normalized,) = _arrays(camera, Op.rgb_normalize_raw)
    assert normalized is camera
    assert normalized.dtype == dtype
    np.testing.assert_allclose(
        _unit(camera), rgb / 65535, rtol=2.0**-10 if dtype == "float16" else 1e-6
    )


@pytest.mark.parametrize(
    ("stored", "want"),
    [
        ("uint8", "uint16"),
        ("uint16", "uint16"),
        ("float16", "float16"),
        ("float32", "float32"),
    ],
)
def test_render_defaults_to_the_stored_dtype(tmp_path, stored, want):
    """With no working_dtype, the render keeps the dtype of the stored
    samples, and widens uint8 to uint16."""
    unit = rggb(rgb_ramp(HEIGHT, WIDTH))
    if stored.startswith("uint"):
        cfa = np.round(unit * np.iinfo(stored).max).astype(stored)
    else:
        cfa = unit.astype(stored)
    with DngFile(write_synthetic_dng(tmp_path / "cfa.dng", cfa, "CFA")) as dng:
        rendered = dng.render_raw(
            output_dtype=np.uint16, demosaic_algorithm=DemosaicAlgorithm.BILINEAR
        )
    (normalized,) = _arrays(rendered, Op.cfa_normalize_raw)
    (demosaiced,) = _arrays(rendered, Op.cfa_demosaic)
    assert normalized.dtype == demosaiced.dtype == want


@pytest.mark.parametrize(
    ("args", "want"),
    [([], None), (["--working-dtype", "float32"], np.float32)],
)
def test_cli_passes_the_working_dtype(tmp_path, monkeypatch, args, want):
    passed = {}

    def record(**kwargs):
        passed.update(kwargs)
        return True

    monkeypatch.setattr(imgio, "convert_dng", record)
    src = _cfa_dng(tmp_path / "cfa.dng")
    result = CliRunner().invoke(
        cli, ["dng", "convert", str(src), str(tmp_path / "out.tif"), *args]
    )
    assert result.exit_code == 0, result.output
    assert passed["working_dtype"] == want


def test_cli_rejects_another_working_dtype(tmp_path):
    src = _cfa_dng(tmp_path / "cfa.dng")
    result = CliRunner().invoke(
        cli,
        [
            "dng",
            "convert",
            str(src),
            str(tmp_path / "out.tif"),
            "--working-dtype",
            "uint8",
        ],
    )
    assert result.exit_code == 2
    assert "uint8" in result.output
