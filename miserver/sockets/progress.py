"""
Socket.IO progress event handlers for miServer.

Handles real-time progress updates for model downloads, loads, and other
long-running operations via WebSocket connections.
"""

import asyncio
import subprocess  # noqa: F401  (tests patch progress.subprocess.run; nvidia_smi runs it)
from typing import Any, Optional

import socketio
import structlog

logger = structlog.get_logger()

# Track clients subscribed to system metrics
_system_metrics_subscribers: set[str] = set()
_system_metrics_task: Optional[asyncio.Task] = None


# The parser and the query live in miserver.ml.nvidia_smi, which placement shares:
# it reads every card without creating a CUDA context. Re-exported here for
# existing importers.
from miserver.ml import nvidia_smi  # noqa: E402
from miserver.ml.nvidia_smi import parse_nvidia_smi_gpus  # noqa: E402,F401


def get_gpu_metrics() -> dict[str, Any]:
    """
    Get GPU metrics for every GPU using nvidia-smi.

    Returns:
        `gpus`: one entry per card. The single-GPU fields existing clients read
        are kept as aggregates across all cards: mean utilization, summed
        memory, hottest temperature. Returns zeros if nvidia-smi is unavailable.
    """
    stdout = nvidia_smi._run_query()
    gpus = parse_nvidia_smi_gpus(stdout) if stdout else []
    if gpus:
        return {
            "gpu_utilization": round(sum(gpu["utilization"] for gpu in gpus) / len(gpus)),
            "gpu_memory_used_mb": sum(gpu["memory_used_mb"] for gpu in gpus),
            "gpu_memory_total_mb": sum(gpu["memory_total_mb"] for gpu in gpus),
            "gpu_temperature": max(gpu["temperature"] for gpu in gpus),
            "gpu_count": len(gpus),
            "gpus": gpus,
        }

    return {
        "gpu_utilization": 0,
        "gpu_memory_used_mb": 0,
        "gpu_memory_total_mb": 0,
        "gpu_temperature": 0,
        "gpu_count": 0,
        "gpus": [],
    }


async def system_metrics_loop(sio: socketio.AsyncServer) -> None:
    """
    Background task that emits system metrics periodically.

    Args:
        sio: The Socket.IO async server instance
    """
    global _system_metrics_subscribers
    logger.info("system_metrics_loop_started")

    while True:
        try:
            await asyncio.sleep(2)  # Emit every 2 seconds

            if not _system_metrics_subscribers:
                continue

            metrics = get_gpu_metrics()
            await sio.emit("system:metrics", metrics)
        except asyncio.CancelledError:
            logger.info("system_metrics_loop_cancelled")
            break
        except Exception as e:
            logger.warning("system_metrics_loop_error", error=str(e))
            await asyncio.sleep(5)  # Back off on error


def register_handlers(sio: socketio.AsyncServer) -> None:
    """
    Register Socket.IO event handlers.

    Args:
        sio: The Socket.IO async server instance
    """
    global _system_metrics_task

    @sio.event
    async def connect(sid: str, environ: dict) -> None:
        """Handle client connection."""
        logger.info("socket_connected", sid=sid)

    @sio.event
    async def disconnect(sid: str) -> None:
        """Handle client disconnection."""
        global _system_metrics_subscribers
        _system_metrics_subscribers.discard(sid)
        logger.info("socket_disconnected", sid=sid)

    @sio.on("system:join")
    async def on_system_join(sid: str) -> None:
        """Handle client subscribing to system metrics."""
        global _system_metrics_task, _system_metrics_subscribers
        _system_metrics_subscribers.add(sid)
        logger.info("system_metrics_subscribed", sid=sid)

        # Start the metrics loop if not already running
        if _system_metrics_task is None or _system_metrics_task.done():
            _system_metrics_task = asyncio.create_task(system_metrics_loop(sio))

        # Send immediate metrics on join
        metrics = get_gpu_metrics()
        await sio.emit("system:metrics", metrics, to=sid)


class ProgressEmitter:
    """
    Emits progress events via Socket.IO.

    This class provides a convenient interface for emitting various
    progress events to connected clients.
    """

    def __init__(self, sio: Optional[socketio.AsyncServer] = None) -> None:
        """
        Initialize the progress emitter.

        Args:
            sio: The Socket.IO async server instance. Can be None for testing.
        """
        self._sio = sio

    def set_sio(self, sio: socketio.AsyncServer) -> None:
        """Set the Socket.IO server instance."""
        self._sio = sio
        # Capture the main event loop so background threads can schedule
        # coroutines (e.g. monitoring activation emissions during inference)
        try:
            self._main_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._main_loop = None

    async def emit_download_progress(
        self,
        model_id: int,
        progress: float,
        downloaded_bytes: int,
        total_bytes: int,
        speed_bps: Optional[int] = None,
    ) -> None:
        """
        Emit download progress event.

        Args:
            model_id: Database ID of the model being downloaded
            progress: Progress percentage (0-100)
            downloaded_bytes: Bytes downloaded so far
            total_bytes: Total bytes to download
            speed_bps: Download speed in bytes per second (optional)
        """
        if self._sio is None:
            return

        data = {
            "modelId": model_id,
            "progress": progress,
            "downloadedBytes": downloaded_bytes,
            "totalBytes": total_bytes,
        }
        if speed_bps is not None:
            data["speedBps"] = speed_bps

        await self._sio.emit("model:download:progress", data)

    async def emit_download_complete(
        self,
        model_id: int,
        local_path: str,
    ) -> None:
        """
        Emit download complete event.

        Args:
            model_id: Database ID of the model
            local_path: Path where the model was downloaded
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "model:download:complete",
            {
                "modelId": model_id,
                "localPath": local_path,
            },
        )
        logger.info("emitted_download_complete", model_id=model_id)

    async def emit_download_error(
        self,
        model_id: int,
        error_code: str,
        error_message: str,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Emit download error event.

        Args:
            model_id: Database ID of the model
            error_code: Error code from MiServerError
            error_message: Human-readable error message
            details: Additional error details (optional)
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "model:download:error",
            {
                "modelId": model_id,
                "error": {
                    "code": error_code,
                    "message": error_message,
                    "details": details or {},
                },
            },
        )
        logger.warning(
            "emitted_download_error",
            model_id=model_id,
            error_code=error_code,
        )

    async def emit_load_progress(
        self,
        model_id: int,
        stage: str,
        progress: float,
    ) -> None:
        """
        Emit model load progress event.

        Args:
            model_id: Database ID of the model being loaded
            stage: Current loading stage (e.g., "loading_weights", "loading_tokenizer")
            progress: Progress percentage (0-100)
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "model:load:progress",
            {
                "modelId": model_id,
                "stage": stage,
                "progress": progress,
            },
        )

    async def emit_load_complete(
        self,
        model_id: int,
        memory_used_mb: int,
    ) -> None:
        """
        Emit model load complete event.

        Args:
            model_id: Database ID of the model
            memory_used_mb: GPU memory used in megabytes
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "model:load:complete",
            {
                "modelId": model_id,
                "memoryUsedMb": memory_used_mb,
            },
        )
        logger.info("emitted_load_complete", model_id=model_id)

    async def emit_load_error(
        self,
        model_id: int,
        error_code: str,
        error_message: str,
    ) -> None:
        """
        Emit model load error event.

        Args:
            model_id: Database ID of the model
            error_code: Error code from MiServerError
            error_message: Human-readable error message
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "model:load:error",
            {
                "modelId": model_id,
                "error": {
                    "code": error_code,
                    "message": error_message,
                },
            },
        )
        logger.warning(
            "emitted_load_error",
            model_id=model_id,
            error_code=error_code,
        )

    async def emit_unload_complete(self, model_id: int) -> None:
        """
        Emit model unload complete event.

        Args:
            model_id: Database ID of the model that was unloaded
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "model:unload:complete",
            {
                "modelId": model_id,
            },
        )
        logger.info("emitted_unload_complete", model_id=model_id)

    # =========================================================================
    # SAE Events
    # =========================================================================

    async def emit_sae_download_progress(
        self,
        sae_id: str,
        percent: int,
    ) -> None:
        """
        Emit SAE download progress event.

        Args:
            sae_id: ID of the SAE being downloaded
            percent: Progress percentage (0-100)
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "sae:download:progress",
            {
                "saeId": sae_id,
                "percent": percent,
            },
        )

    async def emit_sae_download_complete(self, sae_id: str) -> None:
        """
        Emit SAE download complete event.

        Args:
            sae_id: ID of the SAE that finished downloading
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "sae:download:complete",
            {
                "saeId": sae_id,
            },
        )
        logger.info("emitted_sae_download_complete", sae_id=sae_id)

    async def emit_sae_download_error(
        self,
        sae_id: str,
        error: str,
    ) -> None:
        """
        Emit SAE download error event.

        Args:
            sae_id: ID of the SAE
            error: Error message
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "sae:download:error",
            {
                "saeId": sae_id,
                "error": error,
            },
        )
        logger.warning("emitted_sae_download_error", sae_id=sae_id, error=error)

    async def emit_sae_attached(
        self,
        sae_id: str,
        layer: int,
        memory_mb: int,
    ) -> None:
        """
        Emit SAE attached event.

        Args:
            sae_id: ID of the attached SAE
            layer: Layer where SAE is attached
            memory_mb: Memory used in MB
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "sae:attached",
            {
                "saeId": sae_id,
                "layer": layer,
                "memoryMb": memory_mb,
            },
        )
        logger.info("emitted_sae_attached", sae_id=sae_id, layer=layer)

    async def emit_sae_detached(self, sae_id: str) -> None:
        """
        Emit SAE detached event.

        Args:
            sae_id: ID of the detached SAE
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "sae:detached",
            {
                "saeId": sae_id,
            },
        )
        logger.info("emitted_sae_detached", sae_id=sae_id)

    def emit_jlens_changed_event(self, payload: dict) -> None:
        """`jlens:changed` `{lens_id, mounted, stale}` (ENH-016 046, IC-046-3): a lens mounted, unmounted, went
        stale or its file changed. NEVER TEXT: ids and two booleans. Fire-and-forget from any thread."""
        if self._sio is None:
            return
        try:
            asyncio.get_running_loop()
            asyncio.create_task(self._sio.emit("jlens:changed", payload))
        except RuntimeError:
            if getattr(self, "_main_loop", None):
                asyncio.run_coroutine_threadsafe(self._sio.emit("jlens:changed", payload), self._main_loop)
        except Exception as e:  # noqa: BLE001
            logger.warning("jlens_changed_emit_failed", error=type(e).__name__)

    # =========================================================================
    # Steering Events
    # =========================================================================

    async def emit_steering_changed(
        self,
        enabled: bool,
        values: dict[str, float],
        active_count: int = 0,
    ) -> None:
        """
        Emit steering state changed event.

        Args:
            enabled: Whether steering is enabled
            values: Current steering values {feature_idx: strength}
            active_count: Number of active features
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "steering:update",
            {
                "enabled": enabled,
                "values": values,
                "activeCount": active_count,
            },
        )

    # =========================================================================
    # Monitoring Events
    # =========================================================================

    def emit_activation_update(
        self,
        timestamp: str,
        features: list[tuple[int, float]],
        request_id: Optional[str] = None,
        position: int = 0,
    ) -> None:
        """
        Emit feature activation update event.

        This is a synchronous method for use in the forward pass.
        Emits to connected clients watching the "monitoring" room.

        Args:
            timestamp: ISO format timestamp
            features: List of (feature_idx, value) tuples for top features
            request_id: Associated inference request ID
            position: Token position in sequence
        """
        if self._sio is None:
            return

        import asyncio

        data = {
            "timestamp": timestamp,
            # Field names match the frontend ActivationEvent TypeScript type:
            # activations: FeatureActivation[] where each item is {feature_index, activation}
            "activations": [
                {"feature_index": idx, "activation": val} for idx, val in features
            ],
            "request_id": request_id,
            "position": position,
        }

        # Schedule async emit from thread (don't block forward pass)
        try:
            # Called from a background thread, so use run_coroutine_threadsafe
            try:
                asyncio.get_running_loop()  # raises RuntimeError outside a loop
                # We're in an async context - create task directly
                asyncio.create_task(
                    self._sio.emit("monitoring:activation", data)
                )
            except RuntimeError:
                # No running loop in this thread - find the main loop
                # and schedule the coroutine there
                if hasattr(self, "_main_loop") and self._main_loop:
                    asyncio.run_coroutine_threadsafe(
                        self._sio.emit("monitoring:activation", data),
                        self._main_loop,
                    )
                else:
                    logger.warning("monitoring_emit_no_loop", msg="No event loop available for WebSocket emission")
        except Exception as e:
            # Don't let emission errors affect inference
            logger.warning("monitoring_emit_failed", error=str(e))

    def emit_probe_session(self, payload: dict) -> None:
        """Emit a probe-session update (Feature 36): ids, counts and a timestamp only.

        ⚠ NEVER TEXT. `ProbeEventService._emit_session` builds the payload from named fields and
        strips conversation text; this method adds nothing. Fire-and-forget, like the others.
        """
        if self._sio is None:
            return

        import asyncio

        try:
            try:
                asyncio.get_running_loop()
                asyncio.create_task(self._sio.emit("probe:session", payload))
            except RuntimeError:
                if hasattr(self, "_main_loop") and self._main_loop:
                    asyncio.run_coroutine_threadsafe(
                        self._sio.emit("probe:session", payload),
                        self._main_loop,
                    )
        except Exception as e:
            logger.warning("probe_session_emit_failed", error=str(e))

    def emit_probe_rule_results(self, payload: dict) -> None:
        """`probe:rule_results` — a request's operator-code rule results, REVISED after the response
        (039 S3, D41): `{request_id, results: [...]}`, each the stored row's shape (`rule_summary`)
        with the same `result_id` the request's `probe:results` message carried as pending. A
        count and never a value; `context_*` stripped by the caller. Fire-and-forget."""
        if self._sio is None:
            return

        import asyncio

        try:
            asyncio.get_running_loop()
            asyncio.create_task(self._sio.emit("probe:rule_results", payload))
        except RuntimeError:
            if getattr(self, "_main_loop", None):
                asyncio.run_coroutine_threadsafe(
                    self._sio.emit("probe:rule_results", payload), self._main_loop)
        except Exception as e:
            logger.warning("probe_rule_results_emit_failed", error=type(e).__name__)

    def emit_probe_results(self, payload: dict) -> None:
        """`probe:results` — ONE message per request: `{request_id, results: [...]}` (039 TD39-28).

        Replaces the per-verdict `probe:event` (FR-39.14): a request's probe and rule results
        arrive together, in contract order, and under load a request is dropped WHOLE (counted in
        status), never a subset of it. Same privacy contract as before: ⚠ every result EXCLUDES
        `context_*` — `ProbeEventService` strips it per result (`strip_context`); this method adds
        nothing. Fire-and-forget.
        """
        if self._sio is None:
            return

        import asyncio

        try:
            try:
                asyncio.get_running_loop()
                asyncio.create_task(self._sio.emit("probe:results", payload))
            except RuntimeError:
                if hasattr(self, "_main_loop") and self._main_loop:
                    asyncio.run_coroutine_threadsafe(
                        self._sio.emit("probe:results", payload),
                        self._main_loop,
                    )
                else:
                    logger.warning(
                        "probe_emit_no_loop",
                        msg="No event loop available for WebSocket emission",
                    )
        except Exception as e:
            logger.warning("probe_emit_failed", error=str(e))

    def emit_batch_progress(self, payload: dict) -> None:
        """`batch:progress` (Feature 26, FR-26.6.2): `{id, status, request_counts}`.

        Fire-and-forget, never blocking a chunk commit (FTDD §7 "Side effects"). The payload is
        built by the runner from the batch row and carries NO row text — counts and status only.
        """
        if self._sio is None:
            return

        import asyncio

        try:
            asyncio.get_running_loop()
            asyncio.create_task(self._sio.emit("batch:progress", payload))
        except RuntimeError:
            logger.warning("batch_progress_emit_no_loop")
        except Exception as e:  # noqa: BLE001 - a socket failure must never fail a batch
            logger.warning("batch_progress_emit_failed", error=str(e))

    def emit_sensing_event(self, payload: dict) -> None:
        """
        Emit a persisted co-activation event (Feature 11).

        Thread-safe fire-and-forget, mirroring emit_activation_update: called
        from the post-generation flush which may run without a running loop
        in this thread. Payload EXCLUDES context_text/context_token_ids —
        user content and size; the UI fetches detail via REST.
        """
        if self._sio is None:
            return

        import asyncio

        try:
            try:
                asyncio.get_running_loop()
                asyncio.create_task(self._sio.emit("sensing:event", payload))
            except RuntimeError:
                if hasattr(self, "_main_loop") and self._main_loop:
                    asyncio.run_coroutine_threadsafe(
                        self._sio.emit("sensing:event", payload),
                        self._main_loop,
                    )
                else:
                    logger.warning(
                        "sensing_emit_no_loop",
                        msg="No event loop available for WebSocket emission",
                    )
        except Exception as e:
            logger.warning("sensing_emit_failed", error=str(e))



# Global emitter instance - will be configured with sio on app startup

    def emit_circuit_sensing_event(self, payload: dict) -> None:
        """Broadcast one observed circuit edge firing (Feature 15).

        The payload carries NO decoded prompt text — callers pass
        to_dict(include_context=False).
        """
        if self._sio is None:
            return

        import asyncio

        try:
            try:
                asyncio.get_running_loop()
                asyncio.create_task(self._sio.emit("circuit:sensing:event", payload))
            except RuntimeError:
                if hasattr(self, "_main_loop") and self._main_loop:
                    asyncio.run_coroutine_threadsafe(
                        self._sio.emit("circuit:sensing:event", payload),
                        self._main_loop,
                    )
                else:
                    logger.warning(
                        "circuit_sensing_emit_no_loop",
                        msg="No event loop available for WebSocket emission",
                    )
        except Exception as e:
            logger.warning("sensing_emit_failed", error=str(e))

    async def emit_monitoring_state_changed(
        self,
        enabled: bool,
        monitored_features: Optional[list[int]] = None,
    ) -> None:
        """
        Emit monitoring state changed event.

        Args:
            enabled: Whether monitoring is now enabled
            monitored_features: List of monitored feature indices
        """
        if self._sio is None:
            return

        await self._sio.emit(
            "monitoring:state",
            {
                "enabled": enabled,
                "monitoredFeatures": monitored_features,
            },
        )

    # =========================================================================
    # Approval queue (ENH-008 D7)
    # =========================================================================

    def _fire(self, event: str, payload: dict) -> None:
        """Fire-and-forget on the running loop, or on the main loop from a thread."""
        if self._sio is None:
            return

        import asyncio

        try:
            asyncio.get_running_loop()
            asyncio.create_task(self._sio.emit(event, payload))
        except RuntimeError:
            if getattr(self, "_main_loop", None):
                asyncio.run_coroutine_threadsafe(self._sio.emit(event, payload), self._main_loop)
        except Exception as e:
            logger.warning("approval_emit_failed", event_name=event, error=type(e).__name__)

    def emit_approval_created(self, payload: dict) -> None:
        """`approval:created` `{id, action}`: an agent's request is waiting. Ids only, never the
        request's facts (the page reads those over REST)."""
        self._fire("approval:created", {"id": payload["id"], "action": payload["action"]})

    def emit_approval_resolved(self, payload: dict) -> None:
        """`approval:resolved` `{id, status}`: a request was decided, expired, or finished
        running (`executed` / `failed`)."""
        self._fire("approval:resolved", {"id": payload["id"], "status": payload["status"]})


progress_emitter = ProgressEmitter()


def emit_jlens_changed(lens_id: str, *, mounted: bool, stale: bool) -> None:
    """`jlens:changed` through the process's emitter (ENH-016 046): exactly `{lens_id, mounted, stale}`."""
    progress_emitter.emit_jlens_changed_event(
        {"lens_id": str(lens_id), "mounted": bool(mounted), "stale": bool(stale)}
    )





def create_socket_io() -> socketio.AsyncServer:
    """
    Create and configure the Socket.IO async server.

    Returns:
        Configured Socket.IO AsyncServer instance
    """
    from miserver.core.config import settings

    # Use the same CORS_ORIGINS as the HTTP layer rather than a hardcoded wildcard.
    # Socket.IO cors_allowed_origins accepts "*" or a list of origin strings.
    sio_cors: str | list[str] = (
        "*" if settings.CORS_ORIGINS == "*" else settings.cors_origins_list
    )

    sio = socketio.AsyncServer(
        async_mode="asgi",
        cors_allowed_origins=sio_cors,
        logger=False,  # Use structlog instead
        engineio_logger=False,
        ping_timeout=60,    # Increased from 20s for Cloudflare tunnel latency
        ping_interval=25,   # Keep default but pair with longer timeout
    )

    # Register event handlers
    register_handlers(sio)

    # Configure global emitter
    progress_emitter.set_sio(sio)

    return sio
