"""The application of `agent_api.Rig` on a port of 127.0.0.1, for the hardware scripts of the coding-agent features."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import uvicorn


@contextlib.contextmanager
def serving(app: Any) -> Iterator[str]:
    """Serves `app` and gives its address."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", lifespan="off"))
    thread = threading.Thread(target=lambda: asyncio.run(server.serve()), daemon=True)
    thread.start()
    try:
        until = time.monotonic() + 20
        while not server.started:
            assert time.monotonic() < until, "the server did not start"
            time.sleep(0.01)
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(20)


def run(script: ModuleType, monkeypatch: Any, capsys: Any, app: Any, *arguments: str) -> tuple[int, list[dict[str, Any]], str]:
    """(exit status, the JSON records it printed, what it wrote to stderr)."""
    with serving(app) as address:
        monkeypatch.setattr("sys.argv", [script.__name__, "--server", address, "--model", "tiny", *arguments])
        capsys.readouterr()
        status = script.main()
    printed = capsys.readouterr()
    records, reader, text = [], json.JSONDecoder(), printed.out
    while (begin := text.find("{\n")) >= 0:
        record, end = reader.raw_decode(text[begin:])
        records.append(record)
        text = text[begin + end:]
    return status, records, printed.err
