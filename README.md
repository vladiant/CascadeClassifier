# CascadeClassifier

[![Ubuntu GCC build](https://github.com/vladiant/CascadeClassifier/actions/workflows/ubuntu.yml/badge.svg)](https://github.com/vladiant/CascadeClassifier/actions/workflows/ubuntu.yml)
[![Windows](https://github.com/vladiant/CascadeClassifier/actions/workflows/windows.yml/badge.svg)](https://github.com/vladiant/CascadeClassifier/actions/workflows/windows.yml)
[![macOS](https://github.com/vladiant/CascadeClassifier/actions/workflows/macos.yml/badge.svg)](https://github.com/vladiant/CascadeClassifier/actions/workflows/macos.yml)
[![Static Check](https://github.com/vladiant/CascadeClassifier/actions/workflows/static_check.yml/badge.svg)](https://github.com/vladiant/CascadeClassifier/actions/workflows/static_check.yml)
[![CodeQL](https://github.com/vladiant/CascadeClassifier/actions/workflows/codeql-analysis.yml/badge.svg)](https://github.com/vladiant/CascadeClassifier/actions/workflows/codeql-analysis.yml)
## About

Haar Cascade Classifier implementation, tools and docs.

This repository revives the classic Viola–Jones cascade trainer that used
to ship with OpenCV (the legacy `opencv_traincascade` program plus its
companion utilities) so it can keep building against modern OpenCV
releases. It contains:

- a stand-alone trainer library and CLI (`traincascade/`) that can train
  a multi-stage cascade with Haar, LBP or HOG features;
- the original sample-preparation, annotation, detection and
  visualisation utilities (`tools/`);
- documentation on the relevant command-line flags (`docs/`).

## Repository layout

| Path | Contents |
| ---- | -------- |
| `traincascade/`          | Cascade trainer library (`lib/`), `traincascade` executable and unit tests (`test/`). |
| `traincascade/python/`   | `pybind11` module source that exposes the trainer as `pytraincascade`. |
| `traincascade/lib/include/` | Public headers, fully Doxygen-annotated. |
| `traincascade/lib/src/`     | Implementation; the `o_*.cpp` files are extracted from OpenCV's legacy ML module and retain their original copyright headers. |
| `tools/createsamples/`   | `opencv_createsamples` — generates `.vec` files of positives. |
| `tools/annotation/`      | `opencv_annotation` — interactive bounding-box tool. |
| `tools/detection/Cpp/`   | C++ sample that runs a trained cascade on an image. |
| `tools/detection/Python/`| Equivalent Python detection sample. |
| `tools/visualisation/`   | `opencv_visualisation` — visualises the stages of a trained cascade. |
| `docs/`                  | Markdown documentation of CLI parameters. |
| `external/`              | CMake helpers (e.g. `FindOpenCV.cmake`). |

## Building

The project uses CMake (>= 3.10) and depends on OpenCV (core, imgproc,
imgcodecs, ml, objdetect, highgui).

```sh
cmake -S . -B build -G Ninja
cmake --build build
```

### Optional: Python bindings (`pybind11`)

The trainer can also be built as a Python extension module:

```sh
cmake -S . -B build -G Ninja -DTRAINCASCADE_BUILD_PYTHON_BINDINGS=ON -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)"
cmake --build build --target pytraincascade
```

Then import it from Python (module lives in the build tree):

```python
import pytraincascade as tc

opts = tc.TrainerOptions()
opts.data_dir = "classifier/"
opts.vec_file = "positives.vec"
opts.bg_file = "bg.txt"
opts.feature_type = tc.FeatureType.HAAR
opts.haar_mode = tc.HaarMode.BASIC

ok = tc.train(opts)
```

A coverage-enabled build is also available under `build-coverage/`.

## Architecture overview

The trainer is structured as a small hierarchy of legacy OpenCV ML
classes plus cascade-specific subclasses:

```
CvStatModel
  └── CvDTree                       (CART decision tree, o_cvdtree.h)
        └── CvBoostTree              (boosting weak learner, o_cvboostree.h)
              └── CvCascadeBoostTree (cascade-aware weak tree)

CvStatModel
  └── CvBoost                        (AdaBoost ensemble, o_cvboost.h)
        └── CvCascadeBoost           (single cascade stage, boost.h)

CvCascadeClassifier                  (multi-stage trainer, cascadeclassifier.h)
```

Feature evaluation is decoupled through `CvFeatureEvaluator`
(`traincascade_features.h`) with concrete subclasses
`CvHaarEvaluator`, `CvLBPEvaluator` and `CvHOGEvaluator`. Sample
streaming is handled by `CvCascadeImageReader` (`imagestorage.h`).
Refer to the Doxygen comments in `traincascade/lib/include/` for class-
and method-level documentation.

## Documentation

* [Cascade trainer parameters](docs/traincascade_params.md)
* [createsamples parameters](docs/createsamples_params.md)
* [Useful links and references](docs/links.md)
* [Test-suite README](traincascade/test/README.md)

## Results

The detection workflow is demonstrated on a public sample from the COCO 2017 validation set (image `000000000285.jpg`). The raw image is shown before the ROI overlay, followed by the annotated result that highlights the detected area.

<p align="center">
  <img src="docs/results/bear-before.png" alt="COCO 2017 validation sample before detection" width="420" />
  <img src="docs/results/bear-after.png" alt="COCO 2017 validation sample after detection" width="420" />
</p>

The post-processing pass marks the selected region with a cyan bounding box and a short label so the localized region of interest is easy to inspect in a single glance. Source dataset: COCO 2017 validation set, publicly available from the COCO dataset archive.

### Timing benchmark

A lightweight sample benchmark was run on a 200-frame synthetic dataset to estimate the end-to-end ROI annotation throughput. The local reference measurement was:

| Metric | Value |
| --- | --- |
| Frames processed | 200 |
| Average latency | 0.53 ms/frame |
| Throughput | 1,885 FPS |

This benchmark is meant to provide a small, reproducible reference point for checking the detection/annotation loop during development and tuning, rather than a formal cross-platform performance certification.

## License

See [LICENSE](LICENSE). Files derived from OpenCV's legacy ML module
(`traincascade/lib/src/o_*.cpp` and the tools under `tools/`) keep their
original Intel / OpenCV Foundation copyright headers.
