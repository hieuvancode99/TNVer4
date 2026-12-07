"""Cloud Server Entrypoint: FastAPI REST/WebSocket + Global Schema Registry + Flower gRPC Server."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import flwr as fl
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from server.cloud_xai import CloudXAIBenchmarkService
from server.fl_control import AutoEventGate, GlobalSchemaRegistry
from server.strategy import DynamicFedAvgStrategy
from server.ws_manager import ConnectionManager
from shared.config import (
    DEFAULT_LEARNING_RATE,
    DEFAULT_LOCAL_EPOCHS,
    DEFAULT_ROUNDS_PER_SESSION,
    PERIODIC_FL_INTERVAL_SEC,
    SERVER_GRPC_PORT,
    SERVER_HOST,
    SERVER_HTTP_PORT,
)
from shared.ood_engine import ClassPrototypeBank
from shared.schemas import (
    AutoFLSignalRequest,
    CloudXAIBenchmarkRequest,
    CloudXAIBenchmarkResponse,
    ManualFLTriggerRequest,
    SOCTriageRequest,
    utc_now_iso,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("cloud.server")

STATIC_DIR = Path(__file__).resolve().parent / "static"

ws_manager = ConnectionManager()
cloud_xai_service = CloudXAIBenchmarkService()
schema_registry = GlobalSchemaRegistry()
control_gate = AutoEventGate(schema_registry=schema_registry)
control_gate.periodic_fl_interval_sec = PERIODIC_FL_INTERVAL_SEC

_min_clients = int(os.getenv("FL_MIN_CLIENTS", "2"))
_num_rounds = int(os.getenv("FL_MAX_ROUNDS", "200"))
_start_flower = os.getenv("START_FLOWER_SERVER", "1") == "1"

def _bridge_session_abort_to_edges(session_id: int | None, reason: str) -> None:
    if _main_loop is not None and _main_loop.is_running():
        asyncio.run_coroutine_threadsafe(
            ws_manager.broadcast_command_to_all_edges(
                {
                    "action": "fl_session_aborted",
                    "session_id": session_id,
                    "reason": reason,
                }
            ),
            _main_loop,
        )


strategy = DynamicFedAvgStrategy(
    control_gate=control_gate,
    min_clients=_min_clients,
    on_global_weights_updated=cloud_xai_service.update_weights,
    on_session_aborted=_bridge_session_abort_to_edges,
)

_flower_thread: threading.Thread | None = None
_grpc_server: Any = None
_main_loop: asyncio.AbstractEventLoop | None = None
_periodic_task: asyncio.Task | None = None
_last_sync_hint_ts: dict[str, float] = {}


def _bridge_fl_event_to_ws(payload: dict[str, Any]) -> None:
    if _main_loop is not None and _main_loop.is_running():
        asyncio.run_coroutine_threadsafe(
            ws_manager.broadcast_to_dashboards(payload), _main_loop
        )


def _run_flower_server() -> None:
    global _grpc_server
    from flwr.compat.server.app import init_defaults, run_fl, start_grpc_server

    grpc_addr = f"{SERVER_HOST}:{SERVER_GRPC_PORT}"
    logger.info(
        "Starting Flower DynamicFedAvg+FedRS gRPC Server on %s (min_clients=%d)...",
        grpc_addr,
        _min_clients,
    )
    try:
        initialized_server, initialized_config = init_defaults(
            server=None,
            config=fl.server.ServerConfig(num_rounds=_num_rounds),
            strategy=strategy,
            client_manager=None,
        )
        _grpc_server = start_grpc_server(
            client_manager=initialized_server.client_manager(),
            server_address=grpc_addr,
            max_message_length=64 * 1024 * 1024,
        )
        run_fl(server=initialized_server, config=initialized_config)
    except Exception as exc:
        logger.exception("Flower gRPC Server stopped with error: %s", exc)
    finally:
        strategy.abort_active_session("flower_grpc_server_stopped")
        if _grpc_server is not None:
            try:
                _grpc_server.stop(grace=1)
            except Exception:
                pass


async def _periodic_fl_scheduler() -> None:
    """Optional background periodic FL scheduler: triggers only if interval > 0 and clients have new data."""
    while True:
        await asyncio.sleep(5.0)
        interval = control_gate.periodic_fl_interval_sec
        if interval <= 0 or control_gate.is_busy():
            continue
        last_ts = max(control_gate.last_trigger_ts, control_gate.last_session_completed_ts)
        if last_ts > 0 and (time.time() - last_ts) < interval:
            continue
        states = ws_manager.client_states.values()
        has_untrained = any(int(st.get("untrained_new_samples", 0)) > 0 for st in states)
        if has_untrained and len(ws_manager.edge_sockets) >= _min_clients:
            req = ManualFLTriggerRequest(
                rounds_per_session=DEFAULT_ROUNDS_PER_SESSION,
                local_epochs=DEFAULT_LOCAL_EPOCHS,
                learning_rate=DEFAULT_LEARNING_RATE,
                reason="periodic_scheduler_untrained_data",
            )
            control_gate.request_manual_trigger(
                req, trigger_mode="PERIODIC_SCHEDULER", triggered_by="periodic_timer"
            )


def _install_win_proactor_filter(loop: asyncio.AbstractEventLoop) -> None:
    default_handler = loop.get_exception_handler()

    def _handler(ev_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exc = context.get("exception")
        if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
            return
        if default_handler is not None:
            default_handler(ev_loop, context)
        else:
            ev_loop.default_exception_handler(context)

    loop.set_exception_handler(_handler)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _flower_thread, _main_loop, _periodic_task
    _main_loop = asyncio.get_running_loop()
    _install_win_proactor_filter(_main_loop)
    control_gate.set_event_callback(_bridge_fl_event_to_ws)

    if _start_flower:
        _flower_thread = threading.Thread(
            target=_run_flower_server, name="FlowerServerThread", daemon=True
        )
        _flower_thread.start()

    _periodic_task = asyncio.create_task(_periodic_fl_scheduler())

    yield
    if _periodic_task is not None:
        _periodic_task.cancel()
    control_gate.shutdown()
    if _grpc_server is not None:
        try:
            _grpc_server.stop(grace=1)
        except Exception:
            pass


app = FastAPI(
    title="Federated BotnetGAT + Dynamic FCIL + Graph XAI Cloud SOC & FL Orchestrator",
    version="3.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_dashboard():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"status": "Server running. Dashboard UI at /static/index.html"}


@app.get("/api/health")
async def health():
    schema = schema_registry.get_state()
    return {
        "status": "ok",
        "grpc_port": SERVER_GRPC_PORT,
        "model_version": control_gate.model_version,
        "schema_version": schema.schema_version,
        "class_names": schema.class_names,
        "num_classes": schema.num_classes,
        "fl_state": control_gate.state,
    }


@app.get("/api/schema")
async def get_schema():
    return schema_registry.get_state().model_dump()


@app.get("/api/state")
async def get_full_state():
    schema = schema_registry.get_state()
    return {
        "schema": schema.model_dump(),
        "class_names": schema.class_names,
        "fl": control_gate.get_snapshot(),
        "network": ws_manager.get_snapshot(),
        "prototype_count": len(strategy.get_global_prototypes().entries),
    }


@app.get("/api/model/sync")
async def sync_latest_global_model():
    """Late-joining / reconnecting Edge Client sync endpoint (weights + schema + prototypes)."""
    return await asyncio.to_thread(strategy.get_sync_bundle)


@app.post("/api/model/prototypes")
async def submit_local_prototypes(body: dict[str, Any]):
    """Edge Client registers aggregate latent class prototypes (0 B raw data) on connect."""
    entries = body.get("prototypes", [])
    if not isinstance(entries, list):
        raise HTTPException(status_code=400, detail="prototypes must be a list")
    bank = ClassPrototypeBank.from_list(entries)
    merged = await asyncio.to_thread(strategy.merge_client_prototypes, bank)
    return {
        "status": "merged",
        "global_prototypes": merged.to_list(),
        "schema": schema_registry.get_state().model_dump(),
        "model_version": control_gate.model_version,
    }


@app.post("/api/soc/triage")
async def soc_triage_ood(req: SOCTriageRequest):
    """HITL SOC Triage: Branch A (assign existing class) OR Branch B (register new class K->K+1)."""
    if control_gate.is_busy():
        raise HTTPException(
            status_code=409,
            detail="Không thể thay đổi Schema/Triage khi phiên FL đang chạy. Chờ phiên hoàn tất.",
        )

    # Guard against creating phantom empty classes when target client has 0 quarantined OOD samples
    client_st = ws_manager.client_states.get(req.client_id)
    if client_st is not None and int(client_st.get("pending_ood_count", 0)) <= 0:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{req.client_id} đang có 0 mẫu OOD chờ duyệt — không thể gán nhãn hoặc tạo lớp rỗng. "
                "Hãy thu thập mẫu OOD mới (hoặc dùng nút 'Báo nhận nhầm → Đưa vào OOD' trên Edge Client)."
            ),
        )

    created_new = False
    if req.action == "assign_existing":
        if req.target_class_id is None:
            raise HTTPException(status_code=400, detail="target_class_id is required for assign_existing")
        try:
            target_name = schema_registry.get_class_name(req.target_class_id)
        except IndexError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target_id = int(req.target_class_id)
        branch_mode = "DRIFT_EXISTING_CLASS"
        schema_state = schema_registry.get_state()
    else:
        if not req.new_class_name or not req.new_class_name.strip():
            raise HTTPException(status_code=400, detail="new_class_name is required for create_new_class")
        try:
            target_id, created_new, schema_state = schema_registry.register_new_class(req.new_class_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target_name = schema_state.class_names[target_id]
        branch_mode = "FCIL_NEW_CLASS"
        if created_new:
            await asyncio.to_thread(strategy.ensure_head_matches_schema)
            await ws_manager.broadcast_to_dashboards(
                {
                    "event_type": "schema_updated",
                    "timestamp": utc_now_iso(),
                    "schema": schema_state.model_dump(),
                    "new_class_id": target_id,
                    "new_class_name": target_name,
                    "message": (
                        f"[SCHEMA REGISTRY] Registered Class #{target_id} '{target_name}' "
                        f"(v{schema_state.schema_version}: {schema_state.num_classes} classes)."
                    ),
                }
            )
            # Notify all Edge Clients about new Global Schema immediately
            await ws_manager.broadcast_command_to_all_edges(
                {
                    "action": "schema_sync",
                    "schema": schema_state.model_dump(),
                }
            )

    triage_cmd = {
        "action": "apply_soc_triage",
        "branch_mode": branch_mode,
        "target_class_id": target_id,
        "target_class_name": target_name,
        "variant_tag": req.variant_tag or (f"variant:{target_name}" if branch_mode == "DRIFT_EXISTING_CLASS" else f"class:{target_name}"),
        "trigger_fl_if_ready": req.trigger_fl_if_ready,
        "schema": schema_state.model_dump(),
    }
    sent = await ws_manager.send_command_to_edge(req.client_id, triage_cmd)

    control_gate.emit(
        {
            "event_type": "fl_lifecycle",
            "stage": "SOC_TRIAGE_APPLIED",
            "timestamp": utc_now_iso(),
            "client_id": req.client_id,
            "branch_mode": branch_mode,
            "target_class_id": target_id,
            "target_class_name": target_name,
            "created_new_class": created_new,
            "message": (
                f"[SOC HITL] Approved OOD on {req.client_id} -> "
                + (
                    f"NEW Class #{target_id} '{target_name}' (Dynamic FCIL {schema_state.num_classes} classes)"
                    if branch_mode == "FCIL_NEW_CLASS"
                    else f"Existing Class #{target_id} '{target_name}' (4-Class Drift Adaptation)"
                )
            ),
        }
    )

    return {
        "status": "applied",
        "sent_to_client_ws": sent,
        "client_id": req.client_id,
        "branch_mode": branch_mode,
        "target_class_id": target_id,
        "target_class_name": target_name,
        "created_new_class": created_new,
        "schema": schema_state.model_dump(),
    }


@app.post("/api/fl/auto-signal", status_code=202)
async def receive_auto_fl_signal(req: AutoFLSignalRequest):
    """Event-Driven FL trigger sent by Edge Client once SOC-confirmed local buffer hits threshold."""
    accepted, msg = control_gate.request_auto_trigger(req)
    return {
        "accepted": accepted,
        "message": msg,
        "fl_state": control_gate.state,
        "current_round": control_gate.current_round,
        "model_version": control_gate.model_version,
        "schema": schema_registry.get_state().model_dump(),
    }


@app.post("/api/fl/trigger", status_code=202)
async def manual_fl_trigger(req: ManualFLTriggerRequest):
    """SOC operator trigger for a multi-round FL convergence session."""
    accepted, msg = control_gate.request_manual_trigger(req)
    if not accepted:
        raise HTTPException(status_code=409, detail=msg)
    return {
        "status": "triggered",
        "message": msg,
        "connected_clients": sorted(ws_manager.edge_sockets.keys()),
        "model_version": control_gate.model_version,
        "schema": schema_registry.get_state().model_dump(),
    }


@app.post("/api/fl/auto-mode")
async def toggle_auto_fl_mode(body: dict[str, Any]):
    enabled = bool(body.get("enabled", True))
    control_gate.auto_fl_enabled = enabled
    payload = {
        "event_type": "fl_auto_mode_changed",
        "auto_fl_enabled": enabled,
    }
    await ws_manager.broadcast_to_dashboards(payload)
    return payload


@app.post("/api/fl/periodic")
async def configure_periodic_fl(body: dict[str, Any]):
    interval_sec = max(0.0, float(body.get("interval_sec", 0.0)))
    control_gate.periodic_fl_interval_sec = interval_sec
    payload = {
        "event_type": "fl_periodic_changed",
        "periodic_fl_interval_sec": interval_sec,
    }
    await ws_manager.broadcast_to_dashboards(payload)
    return payload


@app.post("/api/system/reset")
async def reset_entire_system():
    """Reset Cloud Server Global Model + Schema Registry + all Edge Clients back to Base 4-Class v1."""
    if control_gate.is_busy():
        raise HTTPException(
            status_code=409,
            detail="Không thể reset khi phiên FL đang chạy. Vui lòng chờ phiên kết thúc.",
        )
    await asyncio.to_thread(strategy.reset_to_base_model)
    await ws_manager.reset_history()
    reset_clients = await ws_manager.broadcast_command_to_all_edges({"action": "reset_to_base"})
    schema = schema_registry.get_state()
    await ws_manager.broadcast_to_dashboards(
        {
            "event_type": "demo_reset",
            "model_version": 1,
            "schema": schema.model_dump(),
            "reset_clients": reset_clients,
        }
    )
    return {
        "status": "reset_complete",
        "model_version": 1,
        "schema": schema.model_dump(),
        "reset_clients": reset_clients,
    }


@app.post("/api/benchmark/offline-xai", response_model=CloudXAIBenchmarkResponse)
async def run_offline_baseline_xai_benchmark(body: dict[str, Any] | None = None):
    """Explicit Offline Baseline Benchmark on synthetic data (0 B live client traffic uploaded)."""
    wan_rtt = float((body or {}).get("simulated_wan_rtt_ms", 85.0))
    res = await asyncio.to_thread(cloud_xai_service.run_synthetic_offline_comparison, wan_rtt)
    await ws_manager.broadcast_to_dashboards(
        {
            "event_type": "offline_benchmark_result",
            "timestamp": utc_now_iso(),
            **res.model_dump(),
        }
    )
    return res


@app.post("/api/benchmark/cloud-xai", response_model=CloudXAIBenchmarkResponse)
async def benchmark_cloud_xai(req: CloudXAIBenchmarkRequest):
    """Offline evaluation endpoint only (never invoked by Edge live defense pipeline)."""
    return await asyncio.to_thread(cloud_xai_service.benchmark, req)


@app.post("/api/clients/{client_id}/command")
async def forward_command_to_client(client_id: str, cmd: dict[str, Any]):
    ok = await ws_manager.send_command_to_edge(client_id, cmd)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Edge client '{client_id}' not connected via WS")
    return {"status": "sent", "client_id": client_id, "command": cmd}


@app.websocket("/ws/edge/{client_id}")
async def edge_websocket(ws: WebSocket, client_id: str):
    await ws_manager.connect_edge(client_id, ws)
    logger.info("Edge client connected via WebSocket: %s", client_id)
    try:
        while True:
            data = await ws.receive_json()
            await ws_manager.record_and_broadcast_edge_event(data)
            # Fallback version reconciliation via heartbeat: if a client missed EvaluateIns at R3/3,
            # detect version/schema lag whenever no FL session is in progress and prompt immediate sync.
            if data.get("event_type") == "client_status" and not control_gate.is_busy():
                client_ver = int(data.get("model_version", 1))
                client_schema = int(data.get("schema_version", 1))
                srv_ver = control_gate.model_version
                srv_schema = schema_registry.schema_version
                if client_ver < srv_ver or client_schema < srv_schema:
                    now = time.time()
                    if (now - _last_sync_hint_ts.get(client_id, 0.0)) >= 4.0:
                        _last_sync_hint_ts[client_id] = now
                        await ws_manager.send_command_to_edge(
                            client_id,
                            {
                                "action": "sync_required",
                                "server_model_version": srv_ver,
                                "server_schema_version": srv_schema,
                            },
                        )
    except WebSocketDisconnect:
        await ws_manager.disconnect_edge(client_id)
        logger.info("Edge client disconnected: %s", client_id)
    except Exception as exc:
        await ws_manager.disconnect_edge(client_id)
        logger.warning("Edge WS error for %s: %s", client_id, exc)


@app.websocket("/ws/dashboard")
async def dashboard_websocket(ws: WebSocket):
    await ws_manager.connect_dashboard(ws)
    try:
        schema = schema_registry.get_state()
        await ws.send_json(
            {
                "event_type": "initial_snapshot",
                "schema": schema.model_dump(),
                "class_names": schema.class_names,
                "fl": control_gate.get_snapshot(),
                "network": ws_manager.get_snapshot(),
                "prototype_count": len(strategy.get_global_prototypes().entries),
            }
        )
        while True:
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_text("pong")
    except WebSocketDisconnect:
        await ws_manager.disconnect_dashboard(ws)
    except Exception:
        await ws_manager.disconnect_dashboard(ws)


if __name__ == "__main__":
    uvicorn.run(
        "server.app:app",
        host=SERVER_HOST,
        port=SERVER_HTTP_PORT,
        reload=False,
        log_level="info",
    )
