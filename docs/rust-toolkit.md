# Rust-native quantum toolkit proposal

The goal is a toolkit that Rust programs can use to construct and simulate
quantum circuits. FatQat provides a useful Python reference for circuit
ordering, runtime selection, output formats, and comparison fixtures. Its
alpha versions provide a moving reference, so fixture generation should record
an exact commit and the public semantics used by each case.

## First runnable milestone

- Define an ordered qubit circuit and a small set of unitary gates. Start with
  H, X, Z, RX, RY, RZ, CX, CZ, and SWAP. Check wire ranges, distinct operands,
  and finite rotation angles when assembling the circuit.
- Specify the bit order, rotation convention, and phase contract before
  writing kernels. Start with wire zero as the most significant bit, angles in
  radians, and complex128 statevectors. Apply gates to amplitudes directly.
  One statevector requires `16 × 2^n` bytes for `n` qubits, plus workspace.
- Make the first executable run Bell, GHZ, and phase-interference examples
  on macOS and Linux. Compare statevectors against analytic references,
  including a case that distinguishes relative phase and reversed CNOT
  operands. Compare additional mixed circuits against a pinned FatQat build.
- Record gate throughput and end-to-end elapsed time separately, with
  circuit width, depth, output type, process warmup, and hardware listed.
  Use those measurements to choose a CPU optimization or the first GPU backend.

## Runtime boundary

The Rust circuit representation defines the meaning of every gate. A backend
consumes a validated circuit and returns its state or requested statistics
under that same contract. The first implementation can exercise the whole
path on CPU. An optional CUDA or Metal adapter can then work behind that
boundary, with the same fixture suite and hardware-specific measurements.

FatQat's current CUDA and Metal engines already provide comparison data and
lessons about resident state, host transfer, and batching. Those timings
establish the baseline for a future Rust performance study.
Measurements, reset, noise, qudits,
and operator simulation each need their own semantics and conformance tests
before they can be treated as supported Rust features.
