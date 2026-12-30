# Changelog

## 1.3.1 (30 December 2026)

The functions are the same as in 1.3.0.

- **Shared test set:** [`benchmarks/fixed-starts/`](benchmarks/fixed-starts/README.md) has 312 fixed starting poses on public pelvis and femur X-rays and one scoring script, for comparing registration methods. It is not part of the package.
- **Corrected description of `register_two_views`:** image columns grow along **minus** the first column of the pose, and the central ray meets the detector at column `(N-1)/2 + x0/delx`. The text of 1.3.0 had both the other way round. The function itself is unchanged. If you prepared images by that text and not with DiffDRR, mirror them left to right.

## 1.3.0 (30 December 2026)

### New

- **`register_two_views`** registers a CT to two X-rays with one call. It needs the camera geometry and a rough starting pose. Install with `pip install "diff-fvr[registration]"`; [`examples/register_two_xrays.py`](examples/register_two_xrays.py) runs it on a phantom without data or a GPU.
- **`use_fourier_images`** makes [XVR](https://github.com/eigenvivek/xvr)'s own trainer draw its training images with PoU-FVR ([example](examples/train_xvr_fourier_images.py)).
- `PerspectiveSlabFVR` can be built directly on a GPU, one block at a time, with `build_device`. That needs much less memory. It also accepts detectors that are not square, and `from_diffdrr_subject` accepts `energy_thresh`.

### Changed: check your code before upgrading

- **`TorchDiffFVREngine` (parallel beam) uses corrected geometry, so its results differ from 1.2.0.** Do not mix images, poses or losses from the two versions. The full definition is in [parallel geometry](docs/PARALLEL_GEOMETRY.md). What changed:
  - Translations are in millimetres. In the lateral view they are (-tz, ty); before, tz had no effect.
  - The image axes are no longer swapped, and the lateral view has defined axes (-z, +y).
  - The volume turns about its central voxel, and that point lies on the central pixel.
  - Pixel values are line integrals: density times length in millimetres.
  - The high-pass filter is centred exactly. Its cutoff keeps its unit.
- **`TorchDiffFVREngine` raises an error** when the volume does not fit on the detector, instead of folding it over the edge; set the pixel size with `detector_spacing`. It also checks the volume, spacing, padding, poses, view name and output size, and refuses `float16` when the values are too large for it.
- `TorchDiffFVREngine` uses Triton only with `use_triton=True`. Its stored spectrum is two samples larger on each axis, so a `state_dict` saved with 1.2.0 does not load.
- Without Triton, volumes stored in half precision are computed in `float32` on a GPU too. This is more exact but needs more GPU memory.
- **`load_dicom_series` refuses folders that it cannot read safely.** Before, it could return a wrong volume without a warning. For a regular series, the values, slice order and spacing are the same as before. `fvr-render` and `fvr-register` read DICOM through it.
  - It needs one CT series of at least two single-frame `MONOCHROME2` slices, with a frame of reference, equal slice distances and no gantry tilt.
  - It reads at most 512 x 512 x 512 voxels and 10,000 files.
  - It skips files that are not CT without a message.
- `PerspectiveSlabFVR.from_diffdrr_subject` flips an axis only if the file stores it in reverse. Before, it always flipped the first two, so CTs stored the other way round now give different, correct images. Oblique CTs are not supported.

### Corrected

- The training times stated for [XVR](https://github.com/eigenvivek/xvr). PoU-FVR in the image loss makes training 1.5 to 1.6 times faster, not 1.7 to 1.8: the old times came from a PyTorch mode that slows XVR's renderer ([details](docs/evidence/README.md)).

Known limits: rigid motion only, two views with known relative geometry, and not for clinical use. See the [README](README.md#what-it-cannot-do).

## 1.2.0 and earlier

See the [release pages](https://github.com/pareelamre/diff-fvr/releases).
