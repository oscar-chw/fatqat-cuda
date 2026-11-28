# FatQat CUDA & Metal

[![CPU checks](https://github.com/oscar-chw/fatqat-cuda/actions/workflows/cuda-fork-ci.yml/badge.svg)](https://github.com/oscar-chw/fatqat-cuda/actions/workflows/cuda-fork-ci.yml)

GPU simulation for [FatQat](https://github.com/spaceqat/fatqat), using the same
`Program`, `Simulator`, and `Result` interfaces. This independent fork adds
NVIDIA CUDA for four simulation methods and a hybrid Apple Metal/CPU runtime for statevectors.
Developed by CHOI Hei Wang (Oscar), inspired by CENG5280 at CUHK.

[Run the demo](#quick-start) · [Measured performance](#results) ·
[Runtime coverage](docs/cuda-coverage.md) · [Rust toolkit proposal](docs/rust-toolkit.md)

## Quick start

From a clone of this repository, use Python 3.12 or newer.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/runtime-demo/app.py
```

Open [127.0.0.1:8765](http://127.0.0.1:8765). Pick GHZ or phase interference to
see basis-state probabilities, runtime, wall time, and the error against the
analytic state. The app uses FatQat directly. Its two circuits are small enough
to run on a laptop. [Demo source and options](examples/runtime-demo/)

| Where | Install from the clone | Runtime | Simulation methods |
| --- | --- | --- | --- |
| CPU on macOS or Linux | `python -m pip install .` | `numpy`, `numba` | Statevector, density matrix, unitary, superoperator |
| Apple silicon | `python -m pip install '.[metal]'` | `metal` | Statevector, with work shared between the CPU and GPU |
| Linux with an NVIDIA GPU | `python -m pip install '.[cuda13]'` | `cuda` | Statevector, density matrix, unitary, superoperator |

Use exactly one CUDA extra. Choose `cuda12` for a compatible CUDA 12 setup.
`runtime="auto"` selects among locally
available engines according to the method and workload. [CUDA runtime guide](docs/mkdocs/en/api/cupy-simulator.md)

### Python example

```python
from fatqat import Program, operations
from fatqat.simulator import Simulator

bell = Program(2)
bell.add(operations.H, 0)
bell.add(operations.CX, (0, 1))

result = Simulator("statevector", runtime="auto").run(
    bell, shots=0, result_config={"counts": False, "final_state": True}
).result()

print(result.get_statevector())
```

## Results

![Two panels of archived speedups. One CUDA device is 17.4–20.7× faster for observables and 6.1–6.7× for full states against 32-thread Numba. Metal plus CPU is 1.18–1.52× faster than Numba alone on the tested workloads.](docs/assets/runtime-benchmarks.svg)

The CUDA panel compares **one NVIDIA GPU** with **32-thread Numba** at 24,
26, and 28 qubits. Each point uses five warm complex128 calls, with
simplification disabled. Times include synchronization and the requested host
output. The Metal panel uses a separate same-machine comparison of adaptive
Metal plus CPU against Numba alone. The speedups use different baselines.
[CUDA data](results/scaling-r14.json) · [Metal data](results/metal-check.json)

Returning an observable transfers less data than returning the whole state.
Small jobs can favor the CPU because of setup and device overhead. Accuracy
tests compare 110 small circuits with a 60-digit reference. Their component
errors describe that test set. [Precision data](results/precision-r15-compensated.json) ·
[Benchmark methods and archived runs](results/README.md)

## How the runtimes work

FatQat validates and lowers the program on the host. The chosen numerical
engine evolves a complex128 state or operator. CUDA keeps the state resident
and returns the requested results. Metal shares statevector gate tiles with
Numba and implements binary64 arithmetic in software on the GPU.
[Execution diagram and coverage](docs/cuda-coverage.md) · [Optimization details](docs/optimisations.md)

Multiple CUDA devices can split sweeps or eligible independent shots. One state
fits within a single device’s memory budget. Pulse emulation and neutral-atom
occupancy and loss belong to separate paths. [Experiments and reproduction](docs/experiments.md)

## Development

```sh
python -m pip install --upgrade 'pip>=25.1'
python -m pip install --editable . --group test-full --group lint --group perf
python -m pytest
python -m black --check --diff src tests conftest.py
python -m pylint src/fatqat tests conftest.py
```

The [CPU workflow](.github/workflows/cuda-fork-ci.yml) covers Python 3.12 and
3.13 on Ubuntu. Enable the matching extra and use the relevant hardware to run
the CUDA or Metal tests. Regenerate the figure with
`python perf/plot_runtime_overview.py`. [Contribution guide](CONTRIBUTING.md)

## Rust toolkit proposal

The [design notes](docs/rust-toolkit.md) sketch a Rust-native circuit API and
reference simulator. The first milestone would run a small qubit circuit
entirely in Rust and check its state against analytic answers and the pinned
Python fork. Device engines would follow a stable circuit and result contract.

## Credits and license

FatQat is developed by the [FatQat contributors](https://github.com/spaceqat/fatqat).
The fork’s additions are copyright 2026 CHOI Hei Wang (Oscar), under
[Apache-2.0](LICENSE). See [NOTICE](NOTICE) and the
[preserved upstream README](docs/upstream-README.md).
Development used AI coding assistance under Oscar’s design and review.
