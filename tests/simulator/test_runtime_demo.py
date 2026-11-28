"""Exercise the local example through the same HTTP interface as its browser UI."""

import json
import runpy
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path
from threading import Thread

import pytest


@pytest.fixture(name="demo_connection")
def fixture_demo_connection():
    """Start the example on a temporary loopback port."""
    path = Path(__file__).resolve().parents[2] / "examples/runtime-demo/app.py"
    handler = runpy.run_path(str(path))["Handler"]
    with HTTPServer(("127.0.0.1", 0), handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        try:
            yield connection
        finally:
            connection.close()
            server.shutdown()
            worker.join(timeout=5)


def simulate(connection, circuit, qubits):
    """Return the HTTP status and simulation JSON."""
    payload = json.dumps({"circuit": circuit, "qubits": qubits, "runtime": "numpy"})
    connection.request(
        "POST", "/simulate", payload, {"Content-Type": "application/json"}
    )
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def test_runtime_demo(demo_connection):
    """Serve the page, calculate both known states, and enforce the demo boundary."""
    demo_connection.request("GET", "/")
    response = demo_connection.getresponse()
    assert response.status == 200
    assert b"FatQat simulator demo" in response.read()

    for circuit, expected in (
        ("ghz", {"0000": 0.5, "1111": 0.5}),
        ("interference", {"1111": 1.0}),
    ):
        status, result = simulate(demo_connection, circuit, 4)
        assert status == 200
        assert result["runtime"] == "numpy"
        assert result["state_error"] < 1e-12
        probabilities = {
            row["bits"]: row["probability"] for row in result["probabilities"]
        }
        assert probabilities == pytest.approx(expected)

    assert simulate(demo_connection, "ghz", 19)[0] == 400
    demo_connection.request("GET", "/", headers={"Host": "example.test"})
    response = demo_connection.getresponse()
    assert response.status == 403
    response.read()
