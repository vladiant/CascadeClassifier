# CascadeClassifier

[![Ubuntu GCC build](https://github.com/vladiant/CascadeClassifier/actions/workflows/ubuntu.yml/badge.svg)](https://github.com/vladiant/CascadeClassifier/actions/workflows/ubuntu.yml)
[![Windows](https://github.com/vladiant/CascadeClassifier/actions/workflows/windows.yml/badge.svg)](https://github.com/vladiant/CascadeClassifier/actions/workflows/windows.yml)
[![macOS](https://github.com/vladiant/CascadeClassifier/actions/workflows/macos.yml/badge.svg)](https://github.com/vladiant/CascadeClassifier/actions/workflows/macos.yml)
[![Static Check](https://github.com/vladiant/CascadeClassifier/actions/workflows/static_check.yml/badge.svg)](https://github.com/vladiant/CascadeClassifier/actions/workflows/static_check.yml)
[![CodeQL](https://github.com/vladiant/CascadeClassifier/actions/workflows/codeql-analysis.yml/badge.svg)](https://github.com/vladiant/CascadeClassifier/actions/workflows/codeql-analysis.yml)
[![Coverage](https://raw.githubusercontent.com/vladiant/CascadeClassifier/badges/coverage.svg)](https://github.com/vladiant/CascadeClassifier/actions/workflows/coverage.yml)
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

## Why this project exists

OpenCV's legacy `opencv_traincascade` is the reference implementation of the Viola-Jones cascade trainer, but it depends on the old C-style ML classes (`CvDTree`, `CvBoost`, ...). This repository keeps that trainer buildable on its own, with modern CMake and C++17, and with tests around it.

### Reproducibility
- The legacy ML code the trainer needs is vendored (`traincascade/lib/src/o_*.cpp`), so training does not depend on what a given OpenCV release still ships.
- A doctest suite covers the parameter handling and feature evaluators. Integration tests train real LBP and HAAR stages end to end and check that `cascade.xml` is produced.
- CI builds and tests on Ubuntu, Windows and macOS, with static analysis and CodeQL.

### Embedded and resource-constrained targets
- Training is offline. Only a small `cascade.xml` ships to the device.
- Inference needs no GPU or ML runtime: integral images or LBP lookups with early stage rejection.
- LBP features are integer-only and fast; Haar features are more accurate but costlier; HOG is also available. This lets you choose the accuracy/speed trade-off per target.
- Well suited to single-class detectors (fixed-pose parts, markers, simple objects) on CPU-only boards where a CNN is overkill.

### Education
- The whole pipeline is readable end to end: sample generation, feature evaluation, weak learners, AdaBoost and stage thresholds.
- The class hierarchy is documented in the Doxygen-annotated headers, and the CLI parameters in `docs/`.
- `opencv_visualisation` shows what each trained stage has learned.
- The test suite and CI make it safe to experiment and modify.

> **Scope note:** this is a maintained copy of a classic algorithm, not a replacement for modern deep-learning detectors. Choose it when size, simplicity, transparency or reproducibility matter more than state-of-the-art accuracy.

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
| `models/`                | Pre-trained example cascade XMLs (face, eye, full body) sourced from OpenCV. |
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

### Coverage

A coverage-enabled build is also available under `build-coverage/`.
Configure it with GCC/Clang coverage instrumentation, build, run the
tests and generate an HTML report with `lcov`:

```sh
cmake -S . -B build-coverage -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_C_FLAGS="--coverage -O0 -g" \
  -DCMAKE_CXX_FLAGS="--coverage -O0 -g"
cmake --build build-coverage
ctest --test-dir build-coverage/traincascade --output-on-failure

lcov --directory build-coverage --capture --output-file coverage.info
lcov --remove coverage.info '/usr/*' '*/build-coverage/*' \
  '*/traincascade/test/*' '*/doctest/*' --output-file coverage.info
genhtml coverage.info --output-directory build-coverage/coverage-html
```

The HTML report lands in `build-coverage/coverage-html/`.

The [Coverage workflow](.github/workflows/coverage.yml) runs the same
instrumented build in CI, measures line coverage with `gcovr`, and
publishes the badge shown at the top of this README to the `badges`
branch (no external coverage service required).

## 10-minute end-to-end tutorial (real public dataset)

This walkthrough trains a small **face** cascade in a few minutes using
the public **Caltech-101** dataset:

- positives from `Faces_easy`
- negatives from `BACKGROUND_Google`
- dataset source: https://data.caltech.edu/records/mzrjq-6wc02

The model is intentionally tiny (for speed), but the pipeline is the same
one used for larger production-quality runs.

> On a modern laptop CPU, the commands below typically finish in about
> 5-10 minutes.

```sh
# 1) Build the trainer + createsamples
cmake -S . -B build -G Ninja
cmake --build build --target traincascade createsamples

# 2) Prepare a quick workspace
mkdir -p quickstart/{downloads,data,positives,negatives,classifier}

# 3) Download and unpack Caltech-101
curl -L "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1" \
  -o quickstart/downloads/caltech-101.zip
unzip -q quickstart/downloads/caltech-101.zip -d quickstart/data
tar -xzf quickstart/data/caltech-101/101_ObjectCategories.tar.gz \
  -C quickstart/data/caltech-101

# 4) Build positive/negative lists
# NOTE: createsamples resolves image paths relative to info.dat location,
# so positives are written as ../data/... relative paths.
find quickstart/data/caltech-101/101_ObjectCategories/Faces_easy -name "*.jpg" | sort | head -n 400 \
  | sed 's#^quickstart/#../#' > quickstart/positives/images_rel.txt

# NOTE: traincascade resolves bg entries as regular paths, so we store
# absolute paths for negatives.
find "$(pwd)/quickstart/data/caltech-101/101_ObjectCategories/BACKGROUND_Google" -name "*.jpg" | sort \
  > quickstart/negatives/bg_abs.txt

# 5) Create info.dat (one object covering full image dimensions)
python3 - <<'PY'
from pathlib import Path
from PIL import Image

images = [line.strip() for line in Path("quickstart/positives/images_rel.txt").read_text().splitlines() if line.strip()]
with Path("quickstart/positives/info.dat").open("w") as out:
    for rel_path in images:
        full_path = (Path("quickstart/positives") / rel_path).resolve()
        with Image.open(full_path) as im:
            w, h = im.size
        out.write(f"{rel_path} 1 0 0 {w} {h}\n")
PY

# 6) Convert positives to .vec
./build/tools/createsamples/createsamples \
  -info quickstart/positives/info.dat \
  -vec quickstart/positives/faces_easy_24x24.vec \
  -num 380 \
  -w 24 -h 24

# 7) Train a compact cascade (LBP is much faster than HAAR)
./build/traincascade/traincascade \
  -data quickstart/classifier \
  -vec quickstart/positives/faces_easy_24x24.vec \
  -bg quickstart/negatives/bg_abs.txt \
  -numPos 350 \
  -numNeg 400 \
  -numStages 4 \
  -featureType LBP \
  -w 24 -h 24 \
  -minHitRate 0.995 \
  -maxFalseAlarmRate 0.5 \
  -precalcValBufSize 256 \
  -precalcIdxBufSize 256

# 8) Result
ls -lh quickstart/classifier/cascade.xml
```

Notes:

- If training aborts with "insufficient samples", reduce `-numPos` and
  `-numNeg` slightly.
- For higher accuracy, scale up: more positives/negatives, more stages,
  and optionally HAAR features.
- To test interactively, use `tools/detection/Cpp` or
  `tools/detection/Python/detect.py` with
  `quickstart/classifier/cascade.xml`.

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
* [Benchmarking Cascade vs OpenCV/HOG/YOLO](docs/benchmark.md)
* [Useful links and references](docs/links.md)
* [Test-suite README](traincascade/test/README.md)

## Pre-trained example cascades

The repository includes pre-trained XML cascades under `models/`:

* `haarcascade_frontalface_default.xml`
* `haarcascade_eye.xml`
* `haarcascade_fullbody.xml`

These files are sourced from OpenCV's `data/haarcascades` and keep their
original embedded license headers.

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
