# Exact integer depth pooling for Vesuvius ink-model inputs

A small, backwards-compatible optimization of Villa's 9 µm ink-model preprocessing. It replaces a per-tile float32 conversion and mean with exact uint16 arithmetic. No model, CT intensity, segmentation, or output format changes.

## Results on actual scroll data

Devon Sawyer personally executed independent native Colab tests on real scans: five timings per variant on each of three specimens. Separate local native reader/writer runs checked the exact input/output hashes and every voxel. Native Colab timings are entrant-reported measurements; the remote VM itself was not independently attested.

| Genuine specimen | Native original median | Reviewed patch median | Less time | Exact voxels |
|---|---:|---:|---:|---:|
| PHerc0814 contiguous 84×512×512 | 217.674 ms | 168.928 ms | 22.4% | 5,505,024 |
| PHerc1667 w029 tile (28,54), 109×128×128 | 16.049 ms | 12.695 ms | 20.9% | 344,064 |
| PHerc1667 w029 tile (37,38), 109×128×128 | 27.670 ms | 20.618 ms | 25.5% | 344,064 |
| **Total compared** | | | | **6,193,152** |

Zero differences; exact output hashes and metadata. Compressed output byte sizes matched within each original/candidate pair. On the contiguous ROI, separate local fresh-process peak RSS: 210,048→102,460 KiB (51.2% lower). This is not a Colab memory measurement. Two local PHerc1667 downstream prediction arrays from the unchanged official pretrained ink model were bit-identical. No new ink or legible text is claimed.

The image below shows original, optimized, and absolute difference panels (black represents zero difference, same fixed grayscale scale). It is an independently generated native comparison, not the entrant's screenshot.

![Real PHerc1667 cropped tile original, optimized, and difference](images/tile-1-native-before-after-diff.png)

More: [ROI](images/roi-native-before-after-diff.png), [second tile](images/tile-2-native-before-after-diff.png), [downstream prediction check](images/downstream-ink-identical.png). CT data and derived images: CC BY-NC 4.0, Vesuvius Challenge; see [NOTICE](NOTICE.md).

## Why it is exact

When pooling 4 uint8 values, their integer sum is at most 1020 and division by 4 is exactly representable in binary32. Nearest-even rounding of the original mean is exactly:

~~~python
rounded = (s + 1 + ((s >> 2) & 1)) >> 2
~~~

Remainder 2 (a tie) is rounded to even; all other remainders round as usual. The implementation uses a uint16 sum and uint8 parity temporary, without a full float32 input copy. It preserves all existing CLI parameters, tile selection, depth centering, output format and publication behavior.

## Use and reproduce

Frozen Villa revision: [71b92c0c0fd64c5b4bd573a59c651540c63af160](https://github.com/ScrollPrize/villa/tree/71b92c0c0fd64c5b4bd573a59c651540c63af160).

1. Obtain that public Villa source and install its native vc_reader/Python environment per [upstream documentation](https://github.com/ScrollPrize/villa/blob/main/CONTRIBUTING.md).
2. Obtain the 18 public raw CT objects named in [the manifest](source-data/public_capture_manifest.json) under their recorded filenames, or put their exact captured depth windows there. Optional: run python technical/fetch_public_inputs.py --object-dir ./objects to fetch only the listed public objects and check every selected payload. It stops on a fetch error or checksum mismatch. This is not part of benchmark timing.
3. From this repository root, run:

~~~sh
python technical/reproduce_native.py --villa-root /path/to/frozen/villa \
  --object-dir ./objects --output ./results
~~~

The output folder must be new. The script executes the actual original and reviewed candidate preprocessing using native vc_reader, checking source hashes, all 1,021 possible four-value sums, deterministic strided arrays, exact output hashes and equal Zarr metadata. Default five paired runs, one worker. Reported benchmark timing excludes network downloads. Run directly against the frozen source; the script imports the original and reviewed source separately, so do not apply the patch to that reproduction checkout first.

To install only the one-file optimization into an independent Villa checkout:

~~~sh
cd /path/to/villa
git apply --check /path/to/this-repository/technical/prepare-9um-exact-integer.patch
git apply /path/to/this-repository/technical/prepare-9um-exact-integer.patch
~~~

Tested against the frozen source; run the apply check against any newer revision. Use Villa's original preprocessing command unchanged afterward.

## Evidence, attribution and limitations

- [Verified entrant native timings and output hashes](evidence/verified_user_native_results.json); [separate local native timings](evidence/native_pool_pipeline_results.json); [RSS](evidence/native_pool_rss_results.json); [test run](evidence/reproduction_smoke_results.json).
- [Source-manifest](source-data/public_capture_manifest.json) includes original public URLs, coordinates and exact SHA256 checks.
- Preprocessing speed and memory impact vary by hardware, thread count and data size. Supplementary geometry timing uses reused real voxel values/representative geometry, not an entire original scroll. No whole-scroll walltime or award guarantee is claimed; the model's predictions are preserved rather than improved.
- [Entrant's verbatim human review](HUMAN_REVIEW.txt). The entrant directed the research, personally executed the native review and inspected the change. The initial profiling/proposal, implementation and technical documentation were AI-assisted; the entrant confirms his separate review commentary was entirely human-authored.
- [Licensing and dataset attribution](NOTICE.md). Only the exact reviewed optimization is included; no later experimental variants, unrelated projects, raw scan chunks, personal contact information, or credentials.
