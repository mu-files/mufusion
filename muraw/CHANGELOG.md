# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

### Changed
- **A scaled render or write resizes with `mu.resize`, not `cv2.resize`**: each resize takes the area mean on an axis that shrinks and bilinear on an axis that grows (`interpolation="auto"`). Where no page of the file has the size `render_raw(scale=...)` asks for, it resizes the camera data before the render when an axis shrinks, or the rendered image after it when both grow, as before, now in the render's own graph, so the image is not realized around the resize. An axis that grows while the other shrinks took OpenCV's area grow before. A `float16` image stays `float16` through the resize, where it became `float32` for the rest of the render. The area shrink is the exact area mean, where OpenCV's was up to 3 codes off on a `uint16` image. The `scale` of `write_dng_from_array`, `write_dng_from_page`, `create_dng_from_page` and `muraw dng convert --scale` resizes the same way, where it was bilinear on both axes, so a shrink now averages every pixel it covers. The `pre_scale (opencv)` and `post_scale (opencv)` timing rows are gone.
- **`mu.resize` reads past the edge as `"edge"` by default (breaking)**: `mode` defaults to `"edge"`, where it was `"reflect"`, as OpenCV, PyTorch and TensorFlow read past the edge, so `interpolation="bilinear"` with no `mode` is `cv2.INTER_LINEAR`. A bilinear grow keeps the value of the edge pixel at the border, where `"reflect"` mixed in the next pixel inward. A resize that reads nothing past the edge, such as an area shrink by a whole factor, gives the same result. `mode="reflect"` gives the old result.
- **A render keeps the stored samples' dtype from linearization to OpcodeList3**: `render_raw` and `get_camera_raw`, on `DngFile` and `DngPage`, and `decode_dng`, `convert_dng` and `convert_dng_to_stream` take `working_dtype`, the dtype of the image from linearization to the output of OpcodeList3: `np.uint16`, `np.float16`, or `np.float32`, which is the render before this change. By default it is the dtype of the stored samples, with `uint8` as `uint16`, so a `uint16` or `uint8` file renders in `uint16`, a `float16` one in `float16`, and a `float32` one in `float32`. The linearization writes that dtype, and OpcodeList2, the demosaic and OpcodeList3 keep it, so a `uint16` or `float16` image runs the 16-bit paths of each op, with no dtype convert between them. OpcodeList1 runs in the dtype of the stored samples, whatever the working dtype: a `uint16` CFA runs its OpcodeList1 in `uint16`, where it ran in `float32`. A LinearRaw whose samples are already full-scale codes goes through the linearization too, which sets the dtype. In a 16-bit working dtype, GainMap and FixVignetteRadial read their gains as `float16`. WarpRectilinear runs in `float32` only, so the image is `float32` from a WarpRectilinear on. The first color step after OpcodeList3 reads the working dtype and computes in `float32`. `get_camera_raw` returns the image in the working dtype, in that dtype's range. Another dtype raises `ValueError`. `muraw dng convert` takes `--working-dtype`, with the same default.
- **`EA_FAST` takes the horizontal green on a tie**: where the greens across an R or B site differ by as much as the two down it, `algorithm="ea_fast"` now takes the mean of the two across, as OpenCV's EA does, where it took the two down. Other pixels are unchanged.
- **`DemosaicAlgorithm.OPENCV_EA` removed (breaking)**: muraw no longer runs OpenCV's edge-aware demosaic, `cv2.demosaicing`, which it kept for comparison, and `--demosaic` no longer offers it. `EA_FAST`, which the catalog defines as equivalent to OpenCV's EA, takes its place; `EA`, Hamilton–Adams, stays the default. The private `_demosaic_vng_rcd_opencv` is `_demosaic_vng_rcd`, and the `opencv_ea_demosaic` timing row is gone.
- **`Array.view` is NumPy's `view`, and the window is `Array.window` (breaking, no aliases)**: `x.view(region, left=..., top=..., width=..., height=..., mode=...)` is `x.window(...)`, with the same arguments, and the old catalog op `view` is `window`, so `mu.view(x, left=...)` is `mu.window(x, left=...)`. `x.view()` and `x.view(x.dtype)` give a new handle to the same samples, as NumPy's do. A dtype of the same size, `uint8` for a bool array or `float16` for a `uint16` one and the reverse, keeps every byte, as NumPy's view does, and a source array shares its bytes. The view of a computed array is a node of the new catalog op `view`, which `mu.view(x, dtype=...)` also builds; a call of `mu.view` with the window's attrs raises `ValueError`. What an operation gives for a bool byte other than 0 or 1 is not specified. A dtype of another size, which changes the length of the last axis, a dtype mufusion does not hold, and a `type` raise `NotImplementedError`; `x.realize().view(...)` gives NumPy's result.
- **`rgb_matrix_3x3` and `rgb_clip_and_transform` removed (breaking, no aliases)**: `mu.rgb_matrix_3x3(x, matrix=m)` is `mu.clip(x @ m.T, 0, 1)`, and `mu.rgb_clip_and_transform(x, clip_max=c, matrix=m)` is `mu.clip(mu.minimum(x, c) @ m.T, 0, 1)`, as in NumPy. The engine runs a clip after a matmul as one node, so the matrix step of a render costs no more than before. `muraw.raw_render.rgb_clip_and_transform` is removed too; the render writes the expression itself.
- **VNG and RCD move to the optional `muraw-demosaic` package (breaking)**: muraw is pure Python and compiles nothing. The VNG and RCD C extensions are in `muraw-demosaic`, next to muraw in the repository, which is built from source and is not on PyPI: `pip install ./muraw-demosaic` from a checkout. RCD is still enabled by renaming `rcd.txt` to `rcd.c`, now under `muraw-demosaic/c-src/demosaic/`. `DemosaicAlgorithm.VNG` and `DemosaicAlgorithm.RCD` raise `ImportError` naming the package when it is not installed. The default algorithms, `EA` and `BILINEAR`, need nothing extra.
- **The array library is its own package, `mufusion` (breaking, no aliases)**: `import muimage as mi` is now `import mufusion as mu`, installed with `pip install mufusion`, whose only dependency is NumPy. `muraw` depends on `mufusion` and uses only its public names. `muraw.array` and `muraw.engines` are gone; their code is in `mufusion`'s private modules, and `mufusion` is the public surface. `PerfTimer`, `EngineTiming` and `set_engine_timing` are `mufusion.PerfTimer` and so on; `muraw.common.PerfTimer` is gone. Importing `mufusion` loads neither `muraw` nor OpenCV. The pickles and repr of `mu.Array` and `mu.ArrayMeta` name `mufusion`. The change notes below keep the old `mi` spelling.
- **`mi.pad` is `np.pad` (breaking, no aliases)**: `mi.pad(array, pad_width, mode="constant", **kwargs)` takes NumPy's arguments, and the `Array.pad` method is removed, as NumPy has no `ndarray.pad`. The engine op's `top`, `bottom`, `left` and `right` attrs are no longer the public `mi.pad`; `mi.op("pad", ...)` still reaches them. A mode or keyword NumPy rejects raises NumPy's `ValueError`. NumPy's modes past `constant`, `edge`, `reflect` and `symmetric`, and `reflect_type="odd"`, raise `NotImplementedError`. One `constant_values` per channel stays as an extension.
- **`rgb_apply_gain_table_map` (breaking, no aliases)**: `rgb_apply_profile_gain_table_map` is renamed `rgb_apply_gain_table_map(x, table, ...)`. The gain table is the second input, an array of shape `(points_v, points_h, table_points)`, in place of the `gains`, `points_v`, `points_h` and `num_table_points` attrs. The grid attrs are `origin_x`, `origin_y`, `spacing_x` and `spacing_y`, still fractions of the canvas as DNG gives them. A pixel's position is measured on its canvas, so on a crop the op gives the crop of the op on the whole image. `clamp` (`none`, the default, `max_one` or `zero_one`) replaces the fixed clamp to [0, 1]; the renderer passes `zero_one`. The op now runs one row at a time instead of on the whole frame.
- **One demosaic op (breaking, no aliases)**: `cfa_bilinear_demosaic` and `cfa_ea_demosaic` are replaced by `cfa_demosaic(x, cfa_pattern=..., algorithm=...)`. `algorithm` is `"bilinear"`, `"ea"` (Hamilton–Adams, the default) or `"ea_fast"`; it replaces the `fast` attr. The output pixels are unchanged. The `--timing ops` row is named for the algorithm, for example `cfa_demosaic (ea)`.
- **Op names (breaking, no aliases)**: Ops that need one-channel CFA input start with `cfa_`, and ops that need three-channel RGB input start with `rgb_`. The redundant `_color` suffix is dropped. Renamed:
  - `bilinear_demosaic` → `cfa_bilinear_demosaic`, `ea_demosaic` → `cfa_ea_demosaic`, `demosaic_op` → `cfa_demosaic_op`
  - `apply_gain_map_cfa` → `cfa_apply_gain_map`, `fix_bad_pixels_constant` → `cfa_fix_bad_pixels_constant`
  - `apply_gain_map` → `rgb_apply_gain_map`, `matrix_3x3` → `rgb_matrix_3x3`
  - `transform_color` → `rgb_transform`, `clip_and_transform_color` → `rgb_clip_and_transform`
  - `apply_hue_sat_map` → `rgb_apply_hue_sat_map`, `apply_hue_sat_val_map` → `rgb_apply_hue_sat_val_map`
  - `apply_profile_gain_table_map` → `rgb_apply_profile_gain_table_map`, `channel_luts_op` → `rgb_channel_luts_op`
- **`normalize_raw` split**: `cfa_normalize_raw` takes one-channel input (CFA or monochrome LinearRaw). `rgb_normalize_raw` takes three-channel LinearRaw input. `normalize_raw` is removed. Both keep every linearization attribute. The `samples_per_pixel` attribute is removed, because the channel count comes from the input.
- **`ArrayMeta` stores the shape (breaking)**: `ArrayMeta(dtype=..., shape=...)` takes the NumPy shape `(N,)`, `(H, W)`, or `(H, W, C)`. `height`, `width`, `channels`, `channel_axis`, `is_1d`, `ndim`, and `buffer_shape` are read-only properties computed from it. `meta.with_size(height=, width=, channels=, ndim=)` returns a copy with new sizes or a new rank. `meta.copy()` no longer accepts the size fields.
- **Strided NumPy views**: One decoder, built from the array's own strides, replaces the two that searched the `.base` chain and guessed a packed layout of the memory owner. Column steps, flips, and channel picks with a constant step are still read without a copy, including from a camera buffer with padded rows. Planar and transposed layouts are still copied.
- **NumPy 2 required**: `numpy>=2`, for both the build and the runtime dependency.
- **Python graph ops removed (breaking, no aliases)**: `@graph_op` and `OpNode.fn` are gone, and `realize()` runs the whole graph in one engine call. The three Python ops are now plain NumPy functions in `muraw.raw_render`, and `muraw.engines.pyops` is gone: `cfa_demosaic_op` → `_demosaic_vng_rcd_opencv` (private; `demosaic()` is its caller), `rgb_channel_luts_op` → `rgb_channel_luts`, `radial_distortion_op` → `radial_distortion`. Each takes an `Array` or an ndarray, reads it with `np.asarray` (which realizes an `Array`), and returns an ndarray. Wrap the result in `Array(...)` to keep calling `Array` methods. With `--timing`, the realize has its own `graph_compute` row, and the function's own work has a row of its own: `rgb_channel_luts`, `radial_distortion`, or the demosaic algorithm (`vng_demosaic`, `rcd_demosaic`, `opencv_ea_demosaic`).
- **Arrays read by several ops**: An array that several ops read, as in `(y - c) * (y - c)`, `y + y`, or `y + mi.flipud(y)`, no longer goes to a full-image buffer between engine stages when every op that reads it works row by row. Its rows are computed as the readers need them and shared by readers that read them close together. Rows whose reads are far apart, as with a flip or a shifted read, are computed again for the later read. To compute such an array once, `realize()` it first. An array read by a tiled or whole-image op (`rot90`, `transpose`) still goes to a buffer.
- **`ElementType` removed (breaking, no aliases)**: `Array.dtype` and `ArrayMeta.dtype` are a NumPy `dtype`. `mi.ElementType` and `mi.ElementTypeLike` are gone. Pass `np.float32`, `"float32"`, or any other value NumPy accepts; unsupported types still raise `ValueError`. `Array.ndim` matches NumPy.

### Added
- **16-bit MapPolynomial**: `mu.map_polynomial` takes `precision`, `"default"` or `"high"`. At `"default"`, a `uint16` image runs in 16-bit fixed point and a `float16` image in float16 arithmetic, where they ran in `float32`, so a 16-bit render's MapPolynomial opcodes run at their own depth. `"high"`, and a `float32` image, run in `float32`. The `mu.map_polynomial` docstring says what each dtype computes. The core engine option `{"core": {"force_float16": true}}` is gone; it fails as an unknown key.
- **16-bit demosaic**: `mu.cfa_demosaic` runs `uint16` and `float16` CFAs at their own depth with every algorithm, where it converted them to `float32` and back. On a `uint16` CFA, `bilinear` and `ea_fast` give OpenCV's integer results away from the edges. The `mu.cfa_demosaic` docstring says what each dtype computes.
- **Op properties**: Each op declares `requires_2d`, `is_cfa`, and `is_rgb`, exposed as `op.meta.requires_2d` / `.is_cfa` / `.is_rgb`. The catalog generators reject a `cfa_` / `rgb_` name that disagrees with these properties.
- **1D arrays**: `Array`, `zeros`, `ones`, `full`, and the `_like` forms accept a NumPy 1D shape `(N,)`. `shape` and `realize()` report `(N,)`, and elementwise ops keep it. Indexing, `flipud`, `transpose` / `.T`, `pad`, and `tile` follow NumPy's 1D rules: `v[None, :]` is `(1, N)`, `v[:, None]` is `(N, 1)`, and `tile(v, (4, 1))` is `(4, N)`. `fliplr` and `rot90` raise, as in NumPy. An op with `requires_2d` raises `ValueError` on a 1D input. `tile` with three reps on a 1D array is not supported yet.

### Fixed
- **Length-1 axes**: A NumPy array with an axis of length 1 and a stride of 0 on it, such as `v[None, :]`, `v[:, None]`, `rgb[None, None, :]`, or `np.broadcast_to(v, (1, N))`, failed in the engine with "binding array must have a positive row stride" or "must have packed pixels". The stride of a length-1 axis is now ignored, and these arrays bind without a copy.
- **Misaligned buffers**: A C-contiguous array that starts on a byte that is not a multiple of its item size, such as `np.frombuffer(data, "<u2", offset=1)`, was bound to the engine as is. It is now copied to an aligned buffer at ingest.

## [0.1.20260710.1135] - 2026-07-10

### Changed
- **Error Reporting**: Add `log_callback` parameter to `run_batch_convert()`, `run_batch_copy_dng()`, and `run_batch_to_video()` to pass rendering errors to GUI applications instead of only logging to stderr

## [0.1.20260709.1718] - 2026-07-09

### Added
- **XMP Crop Support**: Read and apply XMP crop metadata (`crs:HasCrop`, `CropTop/Left/Bottom/Right`) during DNG rendering
- **Batch DNG Copy/Transcode**: New `run_batch_copy_dng()` function for GUI batch DNG copy and transcode operations with progress callbacks

### Changed
- **Preview/Pyramid Copy**: Intelligently copy existing preview and pyramid pages when no transforms are applied, regenerate only when needed (scale/demosaic applied or structure mismatch)
- **Pyramid Levels**: Set default pyramid levels to 2 for better fast-load performance
- **Metadata Operations**: Improved timezone handling in DNG metadata operations
- **Time Shift**: Fix time shift to update all datetime tags (DateTime, DateTimeOriginal, DateTimeDigitized)

### Fixed
- **Uncompressed Transcode**: Fixed uncompressed transcode to use `COMPRESSION.NONE` correctly
- **XMP Rendering**: Apply XMP adjustments (except crop) to preview rendering
- **Video XMP Crop**: Fixed video XMP crop rendering and UI layout

## [0.1.20260601.0852] - 2026-06-01

### Changed
- **Dependency**: Updated minimum `tifffile` requirement to `>=2026.6.1`. This version changed `PHOTOMETRIC_SAMPLES[LINEAR_RAW]` from 3 to 1 for single-channel images allowing for monochrome or color LINEAR_RAW
- **Preview**: Monochrome (`MINISBLACK`) previews are converted to RGB (single channel replicated across all three) before JPEG compression, avoiding yet to be debugged issue `imagecodecs.jpeg8_encode` with MINISBLACK multi-threaded jpeg encode

## [0.1.20260531.1501] - 2026-05-31

### Added
- **Monochrome DNG support**: Write single-channel (grayscale) LINEAR_RAW DNGs from 2D `(H, W)` or 3D `(H, W, 1)` arrays via `write_dng_from_array`.
- **Monochrome preview/pyramid**: Preview and pyramid generation for monochrome DNGs, rendering via a dedicated `_render_camera_monochrome` pipeline (exposure, tone curve, gamma) `MINISBLACK` preview.
- **Optimized `mono_lut` C++ function**: Fast single-channel LUT application with 8-bit direct lookup optimization.

## [0.1.20260527.0727] - 2026-05-27

### Changed
- **Performance**: Release Python GIL in all 17 C++ compute kernels (`raw_render_ops.cpp`), enabling true multi-threaded parallelism. With `--num-workers 4`: 2.1x speedup (was ~14% before).
- **Performance**: Set Core Image `use_gpu=False` (software renderer benchmarks faster on Apple Silicon).
- **Refactor**: Extract reusable `run_batch_convert()` and `run_batch_to_video()` functions from CLI for shared use by GUI app.
- **Refactor**: Add `on_task_done` callback to `ProcessingPipeline` for unified progress reporting and cancellation.

## [0.1.20260522.1828] - 2026-05-22

### Added
- **Synchronous Processing Mode**: `ProcessingPipeline` supports `num_workers=0` for single-threaded operation, useful for debugging and resource-constrained environments.
- **Background Module Loader**: Lazy loading of slow dependencies to reduce startup time.

### Changed
- **Preview Generation**: Faster preview rendering in `write_dng_from_array` and `write_dng_from_page` with optimized color pipeline.
- **Pyramid Images**: Faster multi-resolution pyramid generation with configurable filter types (`CATMULL_ROM`, `LANCZOS`)
- **Performance**: Major refactor of `normalize_black_white` with NEON implementation, fused uint16→float32 conversion, and specialized fast paths for common black/white level configurations.
- **Performance**: NEON-optimized `DtypeConverter` for `convert_dtype` on AArch64.
- **Performance**: Added `__restrict` qualifiers to non-inplace C++ pixel-processing functions.
- **Performance**: Replaced `fminf`/`fmaxf` with `std::clamp`/`std::min`/`std::max` in C++ ops.
- **Performance**: `BitsPerSample` and `CFAPattern` resolved from spec fields or metadata tags with priority (spec > metadata > default), with validation against data dtype.
- **Refactor**: Extracted raw-to-camera-RGB path (`_raw_to_camera_rgb`, `_render_camera_rgb`) to allow standalone use outside `Page`.
- **Refactor**: Removed eager re-exports from `__init__.py`; tests use explicit submodule imports.

## [0.1.20260519.1642] - 2026-05-19

### Added
- **Performance Timing**: Comprehensive hierarchical timing of DNG rendering pipeline. Run `muraw dng convert -v` to get a per-step breakdown (decode, linearize, color transforms, tone curves, etc.) with milliseconds and percentage of total render time.
- **NEON Optimization**: AArch64 NEON SIMD acceleration for the 3x3 color matrix transform (`ColorMatrix3x3`), improving performance on ARM platforms (Raspberry Pi, Apple Silicon).

### Changed
- **Performance**: Fused input clipping into `clip_and_transform_color` C++ function, eliminating a separate pass over pixel data.

### Technical Details
- Added hierarchical `PerfTimer` with thread-local storage root ownership (`common.py`, `raw_render_ops.cpp`)
- `ColorMatrix3x3` uses NEON intrinsics on AArch64, scalar fallback on all other platforms
- GCC AArch64 compatibility fixes for NEON code path
- All tests passing on macOS (x86_64/ARM), Linux/AArch64 (Raspberry Pi), and Windows (x86_64)

## [0.1.20260515.1312] - 2026-05-15

### Changed
- **Performance**: Fused color transform C++ function provides 2x speedup over previous implementation
- **Refactor**: Consolidated color transforms into unified transform_color C++ function with optimized clip_and_transform_color operation
- **Refactor**: Converted all C++ functions to use RAII PyPtr helpers for better memory safety
- **Refactor**: Consolidated LUT handling and removed duplicate curve functions
- **Code Quality**: Removed unnecessary dtype conversions in rendering pipeline
- **Enhancement**: Added templated hue-preserving transforms and refined post-rendering logic
- **Architecture**: Added LUT and ColorSpaceLUT classes to splines.py for better abstraction

### Technical Details
- Major refactoring of `raw_render_ops.cpp` (+1848/-1221 lines)
- Enhanced `splines.py` with new LUT infrastructure (+289 lines)
- Streamlined `raw_render.py` color pipeline (+752/-752 lines)
- All tests passing (562 passed, 2 skipped, 46 xfailed)
