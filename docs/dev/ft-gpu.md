# Free-threaded GPU wheels: the hardware gate

Plan: [inferna-restructured.md](inferna-restructured.md), sections 5.4, 7.3 and 7.4, phase 8.

A backend gets a free-threaded (`cp313t`, `cp314t`) wheel in
`.github/workflows/build-gpu-wheels-ft.yml` only after `tests/ft` passes on
that backend's hardware. Stock GitHub runners have no GPU, so CI cannot run
this gate. Each row below is the record. Backends without a row ship GIL-only
(`build-gpu-wheels-abi3.yml`).

## Running the gate

From a checkout, with the backend's SDK installed:

```sh
GGML_CUDA=1 python3 scripts/manage.py build --all --deps-only --cuda
GGML_CUDA=1 UV_PROJECT_ENVIRONMENT=.venv-ft uv sync --python 3.14t --no-editable --reinstall-package inferna
for i in 1 2 3 4 5; do
  UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.14t --no-sync pytest -q -o pythonpath=tests tests/ft
done
```

Replace `GGML_CUDA`/`--cuda` with the backend's flag. Check the load log
shows the model on the device (`assigned to device CUDA0`). Five clean runs
pass the gate; one failure fails it.

## Record

| Backend | Date | Hardware, driver | Toolkit | Result |
|-|-|-|-|-|
| CUDA | 2026-11-30 | RTX 4060 (sm_89), driver 595.91.07 | CUDA 12.0, CPython 3.14t | `tests/ft` 8/8, five runs |

## Not covered

- `tests/ft` runs whisper on the CPU (`use_gpu=False`) and does not run sd.
- 7.4's ThreadSanitizer job is not in CI: it needs a TSan build of
  free-threaded CPython, which neither the runners nor the gate machine have.
- The CUDA wheel builds on cibuildwheel's `manylinux2014` image; that image
  providing `cp313t`/`cp314t` interpreters is unverified until the first run.
