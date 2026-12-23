"""Pool a 2.4 µm surface volume into a 21-slice isotropic input Zarr."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from vc_reader.reader import ZarrReader, ZarrWriteGroup, ZarrWriter, create_group

from vesuvius.ink_detection.preprocessing.staged_write import publish_staged_output
from vesuvius.ink_detection.volume_io import open_volume_root
from vesuvius.utils.cli import HyphenUnderscoreParser


OUTPUT_Z = 21
POOL_Z = 4
INPUT_Z = OUTPUT_Z * POOL_Z
TILE = 512
CHUNK_XY = 128
FORMAT_TAG = "level2-zmean4-21slice-v1"


def centered_slice(length: int, requested: int) -> tuple[int, int]:
    """Return a centered half-open slice with an odd margin before the slice."""
    if requested > length:
        raise ValueError(f"Cannot take {requested} centered planes from {length}")
    start = math.ceil((length - requested) / 2)
    return start, start + requested


def open_source_array(path: str, level: str) -> ZarrReader:
    """Open a bare ZYX array or one named level from a local or remote group."""
    node = open_volume_root(path)
    if hasattr(node, "shape"):
        return node
    if level not in node:
        available = sorted(node.array_keys())
        raise KeyError(
            f"Pyramid level '{level}' not found in {path}; available: {available}"
        )
    return node[level]


def _create_target_array(
    partial_path: Path,
    *,
    shape_zyx: tuple[int, int, int],
) -> tuple[ZarrWriteGroup, ZarrWriter]:
    group = create_group(partial_path, overwrite=True, auth=None)
    chunks = (
        OUTPUT_Z,
        min(CHUNK_XY, shape_zyx[1]),
        min(CHUNK_XY, shape_zyx[2]),
    )
    target = group.create_array(
        "0", shape=shape_zyx, chunks=chunks, dtype=np.uint8, cname="zstd", level=5, shuffle=2, fill_value=0
    )
    return group, target


def _mean4_uint8(block: np.ndarray) -> np.ndarray:
    """Pool four uint8 planes with exactly the original ties-to-even rounding."""
    if block.dtype != np.uint8 or block.ndim != 3 or block.shape[0] != INPUT_Z:
        raise ValueError(f"Expected {INPUT_Z} uint8 planes, got {block.shape} {block.dtype}")
    # The sum is at most 1020; uint16 cannot overflow. For any sum s,
    # round(s / 4) with ties-to-even equals (s + 1 + ((s >> 2) & 1)) >> 2.
    sums = block[0::4].astype(np.uint16)
    np.add(sums, block[1::4], out=sums)
    np.add(sums, block[2::4], out=sums)
    np.add(sums, block[3::4], out=sums)
    # The tie parity needs only one bit. Keep it in one byte per
    # output voxel; bitwise-AND yields 0 or 4 before the safe cast.
    parity = np.empty(sums.shape, dtype=np.uint8)
    np.bitwise_and(sums, 4, out=parity, casting="unsafe")
    parity >>= 2
    sums += 1
    sums += parity
    sums >>= 2
    return sums.astype(np.uint8)


def prepare_isotropic_input(
    input_zarr: str,
    output_zarr: Path,
    *,
    level: str = "2",
    workers: int = 8,
) -> Path:
    """Write the centered four-plane rounded-mean ZYX volume transactionally."""
    source = open_source_array(input_zarr, level)
    shape = tuple(int(value) for value in source.shape)
    if source.dtype != np.uint8 or len(shape) != 3:
        raise ValueError(f"Expected 3D uint8 source, got {shape} {source.dtype}")
    z0, z1 = centered_slice(shape[0], INPUT_Z)

    output_zarr = Path(output_zarr)
    partial = output_zarr.with_name(output_zarr.name + ".partial")
    if output_zarr.exists() or partial.exists():
        raise FileExistsError(f"Refusing to replace {output_zarr} or {partial}")

    group, target = _create_target_array(
        partial,
        shape_zyx=(OUTPUT_Z, shape[1], shape[2]),
    )
    group.attrs.update(
        {
            "format": FORMAT_TAG,
            "source": str(input_zarr),
            "source_level": str(level),
            "source_shape_zyx": list(shape),
            "source_z_slice": [z0, z1],
            "z_pool": "rounded mean of 4 centered source planes",
        }
    )
    tiles = [
        (y0, min(shape[1], y0 + TILE), x0, min(shape[2], x0 + TILE))
        for y0 in range(0, shape[1], TILE)
        for x0 in range(0, shape[2], TILE)
    ]

    def process(tile: tuple[int, int, int, int]) -> None:
        y0, y1, x0, x1 = tile
        block_ZYX = np.asarray(source[z0:z1, y0:y1, x0:x1])
        pooled_ZYX = _mean4_uint8(block_ZYX)
        target[:, y0:y1, x0:x1] = pooled_ZYX

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for completed, _ in enumerate(pool.map(process, tiles), start=1):
            if completed % 50 == 0 or completed == len(tiles):
                print(f"tiles={completed}/{len(tiles)}", flush=True)
    publish_staged_output(partial, output_zarr)
    print(f"wrote {output_zarr} shape={tuple(target.shape)}")
    return output_zarr


def parse_args(argv: Sequence[str] | None = None):
    """Parse the surface-volume preparation command line."""
    parser = HyphenUnderscoreParser(description=__doc__)
    parser.add_argument(
        "input_zarr",
        help="Surface-volume OME-Zarr group path or URL (or a bare 3D array).",
    )
    parser.add_argument(
        "output_zarr", type=Path, help="Output Zarr path; refuses to overwrite."
    )
    parser.add_argument(
        "--level",
        default="2",
        help=(
            "Input pyramid level to read (default 2: one level-2 pixel of a "
            "2.399 µm render is ~9.6 µm)."
        ),
    )
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the 9 µm preparation command."""
    args = parse_args(argv)
    prepare_isotropic_input(
        args.input_zarr,
        args.output_zarr,
        level=args.level,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
