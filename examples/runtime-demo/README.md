# Local runtime demo

This browser example runs a real FatQat statevector simulation on the selected
runtime. GHZ produces two equal-probability basis states. Phase interference
converts the relative sign into a single output. Both circuits include a
statevector check against their analytic result.

Install this fork from the repository root and launch the example:

```sh
python -m pip install .
python examples/runtime-demo/app.py
```

Open the printed loopback URL. Pass `--port 8766` to choose a different port.
Install `.[metal]` on Apple silicon or the matching CUDA extra on an NVIDIA
Linux machine to enable that runtime. The runtime menu shows the
platform's possible choices. A GPU option requires its dependencies and a
compatible device.

The demo uses 2–18 qubits and returns the full state so it can check the
analytic answer. Wall time includes startup, JIT compilation when needed,
execution, and retrieval. Use the [benchmark harness and results](../../results/)
to compare steady-state GPU performance.
