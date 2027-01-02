"""A fake miServer for `jlens_acceptance.py` (ENH-016 046 IC-046-18, FTASKS 9.9).

The cutover fake (`cutover_fake_server.py`: health, models, approvals, batches, with its `busy` conditions) plus the
ten `/api/jlens` routes, the weights status and a model unload and load, in the real server's shapes (the `ApiResponse`
envelope, `JLensDetail`, `JLensStatus`, `JLensReadout`, real HTTP statuses for refusals). It is NOT a model of the
server's correctness: the harness's decisions are proven against it by switching on one condition or defect at a time
(`tests/unit/hardware/test_jlens_acceptance_harness.py`).

`jdefects`: `acceptance_fail` (the mount's ACCEPTANCE reads fail), `import_fails` (the import ends `failed`),
`unmount_keeps_placed` (the status still shows layers after an unmount), `unload_keeps_lens` (a model unload leaves
the lens mounted), `no_served_identity` (the weights status lacks `served_identity`), `override_without_approval`
(the override answer's `approval_id` is not an `apr_` id); and two window conditions, `inference_in_flight` (a request
running) and `other_model_resident` (the resident model is not the one asked for).
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import cutover_fake_server as base

MODEL = base.MODEL
CARD = "GPU-247aa582-0000-4000-8000-0000000fake0"
LENS_ID = "jl_0123456789ab"
SHA = "ab" * 32
FITTED = [26, 27, 28, 29]
OTHER_MODEL = "other-org/other-model"
TOKENS = ["Paris", "Berlin", "France", "the", "capital", "city", "of", "is"]


def _ok(data: Any) -> tuple[int, Any, None]:
    return 200, {"success": True, "data": data, "error": None}, None


def _refuse(status: int, code: str, details: dict[str, Any] | None = None) -> tuple[int, Any, None]:
    return status, base._error(code, code.lower(), details), None


class JLensFakeServer(base.FakeServer):
    def __init__(self) -> None:
        super().__init__()
        self.jdefects: set[str] = set()
        self.lens: dict[str, Any] | None = None
        self.overrides: dict[str, dict[str, Any]] = {}
        self.model_loaded = True
        self.bodies: list[tuple[str, str, Any]] = []

    # ── answers ────────────────────────────────────────────────────────────────────────────────────────────

    def _models(self) -> list[dict[str, Any]]:
        rows = super()._models()
        rows[0]["status"] = "loaded" if self.model_loaded else "ready"
        return rows

    def _detailed(self) -> dict[str, Any]:
        d = super()._detailed()
        d["model_loaded"] = self.model_loaded
        d["model_name"] = (OTHER_MODEL if "other_model_resident" in self.jdefects else MODEL) if self.model_loaded else None
        if "inference_in_flight" in self.jdefects:
            d["inference"] = {**d["inference"], "in_flight": 1}
        return d

    def _validation(self, *classes: str, status: str = "pass") -> dict[str, Any]:
        return {c: {"status": status, "detail": None, "when": "2026-12-10T15:00:00Z", "model": MODEL, "case": None}
                for c in classes}

    def _detail(self) -> dict[str, Any]:
        assert self.lens is not None
        return dict(self.lens)

    def _status_lens(self) -> dict[str, Any]:
        lens = self._detail()
        return {"lens_id": lens["id"], "slug": lens["slug"], "lens_sha256": lens["lens_sha256"],
                "model": lens["model_id"], "lens_gate": lens["lens_gate"], "lens_gate_note": None,
                "overrides": {u: self.overrides.get(u) for u in ("watch", "intervene")},
                "workbench_override": None, "identity_check": "not_checked" if lens["mounted"] else None,
                "validation": lens["validation"], "mounted": lens["mounted"], "placed": lens["placed"],
                "stale": False, "stale_reason": None, "file_changed": False, "uses": []}

    def _readout(self, body: dict[str, Any]) -> dict[str, Any]:
        n = len(body["text"].split())
        layers = body.get("layers") or FITTED
        top = body.get("top_n", 8)
        results = [{"type": t, "top_tokens": [TOKENS[:top] for _ in layers], "top_probs": [[0.1] * top for _ in layers]}
                   for t in body.get("types", ["jacobian", "logit"])]
        return {"request_id": "jr_0123456789ab",
                "meta": {"model": MODEL, "types": [r["type"] for r in results],
                         "layers_by_type": {r["type"]: list(layers) for r in results}, "top_n": top, "prompt_len": n},
                "positions": [{"position": i, "token": w, "id": i, "is_generated": False, "results": results}
                              for i, w in enumerate(body["text"].split())],
                "add_special_tokens": True, "lens_id": LENS_ID, "lens_sha256": SHA, "lens_gate": "ungated",
                "lens_gate_note": None, "ungated_override": {u: (self.overrides.get(u) or {}).get("id")
                                                              for u in ("watch", "intervene")},
                "identity_check": "not_checked", "stale": False, "stale_reason": None}

    def answer(self, method: str, path: str, query: dict[str, list[str]], host: str, body: Any,
               headers: dict[str, str]) -> tuple[int, Any, dict[str, str] | None]:
        if path.startswith(("/api/jlens", "/api/weights")) or (path.startswith("/api/models/") and method == "POST"):
            self.bodies.append((method, path, body))
        if method == "GET" and path == "/api/weights/status":
            identity = None if "no_served_identity" in self.jdefects else {
                "origin": "hub", "repo_id": MODEL, "revision": "c" * 40, "dtype": "bfloat16",
                "quantization": None, "commits_since_load": 0, "unrecorded": {}}
            return _ok({"attached": False, "served_identity": identity if self.model_loaded else None})
        if method == "POST" and path == "/api/jlens/lenses/import":
            failed = "import_fails" in self.jdefects
            self.lens = {"id": LENS_ID, "slug": "tiny", "lens_sha256": None if failed else SHA,
                         "workbench_lens_sha256": None, "source": "hub", "model_id": MODEL, "d_model": 4096,
                         "fitted_layers": FITTED, "file_dtype": "bfloat16", "size_bytes": 4 * 4096 * 4096 * 2,
                         "identity": None, "lens_gate": "ungated", "lens_gate_note": None, "workbench_override": None,
                         "validation": None if failed else self._validation(
                             "STRUCTURAL", "NAMING", "ENVELOPE"),
                         "import_status": "failed" if failed else "importing",
                         "import_error": {"code": "JLENS_UNSAFE_FILE"} if failed else None,
                         "mounted": False, "mount_fact": None, "mounted_at": None, "placed": {}, "stale": False,
                         "stale_reason": None, "file_changed": False}
            return _ok(self._detail())
        if method == "GET" and path == f"/api/jlens/lenses/{LENS_ID}":
            if self.lens is None:
                return _refuse(404, "JLENS_NOT_FOUND")
            if self.lens["import_status"] == "importing":
                self.lens["import_status"] = "imported"  # the next poll sees the background import done
                return _ok({**self._detail(), "import_status": "importing"})
            return _ok(self._detail())
        if method == "POST" and path == f"/api/jlens/lenses/{LENS_ID}/override":
            use = body["use_class"]
            approval = "op_not_an_approval" if "override_without_approval" in self.jdefects else "apr_" + "1" * 32
            self.overrides[use] = {"id": f"jo_{use[:4]}00000000", "lens_sha256": SHA, "use_class": use,
                                   "approval_id": approval, "approved_at": "2026-12-10T15:01:00Z",
                                   "reason": body["reason"], "requested_by": "operator", "ended_at": None,
                                   "ended_reason": None}
            return _ok(self.overrides[use])
        if method == "DELETE" and path.startswith(f"/api/jlens/lenses/{LENS_ID}/override/"):
            use = path.rsplit("/", 1)[1]
            o = self.overrides.pop(use, None)
            if o is None:
                return _refuse(404, "JLENS_OVERRIDE_NOT_FOUND")
            return _ok({"override": {**o, "ended_at": "2026-12-10T15:09:00Z", "ended_reason": "revoked"},
                        "uses_stopped": [], "failures": []})
        if method == "POST" and path == f"/api/jlens/lenses/{LENS_ID}/mount":
            if not self.model_loaded:
                return _refuse(409, "MODEL_NOT_RESIDENT")
            assert self.lens is not None
            acc = "fail" if "acceptance_fail" in self.jdefects else "pass"
            self.lens["validation"] = {**(self.lens["validation"] or {}), **self._validation("ACCEPTANCE", status=acc),
                                       **self._validation("SEMANTIC"),
                                       **self._validation("ROUND_TRIP")}
            self.lens["mounted"] = True
            self.lens["placed"] = ({CARD: {"layers": FITTED, "mb": 128.0}} if (body or {}).get("place_all") else {})
            return _ok(self._detail())
        if method == "POST" and path == f"/api/jlens/lenses/{LENS_ID}/unmount":
            assert self.lens is not None
            self.lens["mounted"] = False
            if "unmount_keeps_placed" not in self.jdefects:
                self.lens["placed"] = {}
            return _ok({"lens_id": LENS_ID, "uses_stopped": []})
        if method == "GET" and path == "/api/jlens/status":
            return _ok({"served_identity": None, "weights_may_change": False,
                        "lenses": [self._status_lens()] if self.lens else [], "watchlists": [], "profiles": []})
        if method == "POST" and path == "/api/jlens/readout":
            return _ok(self._readout(body))
        if method == "POST" and path == "/api/models/1/unload":
            self.model_loaded = False
            if self.lens is not None and "unload_keeps_lens" not in self.jdefects:
                self.lens.update(mounted=False, placed={})
            return _ok({"id": 1, "status": "ready"})
        if method == "POST" and path == "/api/models/1/load":
            self.model_loaded = True
            return _ok({"id": 1, "status": "loaded"})
        return super().answer(method, path, query, host, body, headers)

    # ── the server (the cutover fake's, with DELETE) ───────────────────────────────────────────────────────

    def start(self) -> JLensFakeServer:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:  # noqa: ARG002 - quiet
                return None

            def _route(self, method: str) -> None:
                url = urlparse(self.path)
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.loads(raw) if raw else None
                with fake.lock:
                    fake.calls[f"{method} {url.path}"] += 1
                    status, obj, headers = fake.answer(method, url.path, parse_qs(url.query),
                                                       (self.headers.get("Host") or "").rsplit(":", 1)[0], body,
                                                       dict(self.headers))
                data = obj.encode() if isinstance(obj, str) else json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                self._route("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._route("POST")

            def do_DELETE(self) -> None:  # noqa: N802
                self._route("DELETE")

        self._server = ThreadingHTTPServer((base.NEW_HOST, 0), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        server = self._server
        threading.Thread(target=lambda: server.serve_forever(poll_interval=0.05), daemon=True).start()
        return self
