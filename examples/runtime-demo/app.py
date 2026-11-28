"""Local FatQat statevector demo. The server listens only on loopback."""

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from math import sqrt
from pathlib import Path
from time import perf_counter

import fatqat as fq
import numpy as np
from fatqat import operations as ops
from fatqat.simulator import Simulator

HERE = Path(__file__).resolve().parent
RUNTIMES = ["auto", "numpy", "numba"]
if sys.platform == "darwin":
    RUNTIMES.append("metal")
elif sys.platform.startswith("linux"):
    RUNTIMES.append("cuda")


def simulate(name, width, runtime):
    if name not in ("ghz", "interference"):
        raise ValueError("Choose GHZ or Phase interference.")
    if type(width) is not int or not 2 <= width <= 18:
        raise ValueError("Choose an integer from 2 to 18 qubits.")
    if runtime not in RUNTIMES:
        raise ValueError("Choose a runtime available for this platform.")

    circuit = fq.Program(width)
    circuit.add(ops.H, 0)
    if name == "interference":
        circuit.add(ops.Z, 0)
        circuit.add(ops.H, 0)
    for wire in range(width - 1):
        circuit.add(ops.CX, (wire, wire + 1))

    start = perf_counter()
    result = (
        Simulator("statevector", runtime=runtime)
        .run(circuit, shots=0, result_config={"counts": False, "final_state": True})
        .result()
    )
    state = np.asarray(result.get_statevector())
    elapsed_ms = (perf_counter() - start) * 1000

    reference = np.zeros(1 << width, dtype=np.complex128)
    if name == "ghz":
        reference[[0, -1]] = 1 / sqrt(2)
    else:
        reference[-1] = 1
    probabilities = np.abs(state) ** 2
    visible = np.flatnonzero(probabilities > 1e-10)
    return {
        "runtime": result.metadata["runtime"],
        "elapsed_ms": elapsed_ms,
        "state_error": float(np.linalg.norm(state - reference)),
        "probabilities": [
            {"bits": f"{index:0{width}b}", "probability": float(probabilities[index])}
            for index in visible
        ],
    }


class Handler(BaseHTTPRequestHandler):
    def check_host(self):
        if self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}":
            return True
        self.send_error(403)
        return False

    def send_body(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, payload):
        self.send_body(status, json.dumps(payload).encode(), "application/json")

    def do_GET(self):
        if not self.check_host():
            return
        if self.path == "/":
            self.send_body(
                200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8"
            )
        elif self.path == "/runtimes":
            self.send_json(200, {"runtimes": RUNTIMES})
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.check_host():
            return
        if self.path != "/simulate":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Send a JSON request."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1024:
                raise ValueError("Invalid request length.")
            request = json.loads(self.rfile.read(size))
            result = simulate(request["circuit"], request["qubits"], request["runtime"])
        except (ValueError, TypeError, KeyError, RuntimeError, ImportError) as error:
            self.send_json(400, {"error": str(error)})
        else:
            self.send_json(200, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
