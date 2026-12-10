"""Edge Client FastAPI Server (Own Web UI on :8001 / :8002), Late-Joiner Sync & Cloud WS Uplink."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import requests
import uvicorn
import websockets
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from edge_client.defense_worker import LiveDefenseWorker
from edge_client.fl_worker import IoTGATFlowerClient, start_flower_client_loop
from edge_client.model_store import ThreadSafeModelStore
from edge_client.replay_buffer import ExperienceReplayBuffer
from edge_client.traffic_capture import LiveTrafficCapture
from shared.gat_model import decode_ndarrays_b64
from shared.config import (
    AUTO_TRIGGER_THRESHOLD,
    CLIENT_1_GRAPHS_PATH,
    CLIENT_2_GRAPHS_PATH,
    DEFAULT_ROUNDS_PER_SESSION,
)
from shared.flow_extractor import generate_kali_attack_packets
from shared.ood_engine import ClassPrototypeBank, compute_prototypes_from_graphs
from shared.schemas import ClientStatusTelemetry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("edge.main")

STATIC_DIR = Path(__file__).resolve().parent / "static"


class EdgeClientRuntime:
    """Coordinates Thread 1 (Capture/Defense/OOD/XAI), Thread 2 (Flower gRPC), Sync & Local UI."""

    def __init__(
        self,
        client_id: str,
        domain: str,
        ui_port: int,
        target_port: int,
        graphs_path: str | Path,
        server_http_url: str,
        server_ws_url: str,
        server_grpc_addr: str,
        enable_capture: bool = True,
        enable_fl: bool = True,
    ) -> None:
        self.client_id = client_id
        self.domain = domain
        self.ui_port = ui_port
        self.target_port = target_port
        self.server_http_url = server_http_url.rstrip("/")
        self.server_ws_url = server_ws_url.rstrip("/")
        self.server_grpc_addr = server_grpc_addr
        self.enable_capture = enable_capture
        self.enable_fl = enable_fl

        self._stop_event = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._local_ui_sockets: set[WebSocket] = set()
        self._cloud_outbox: asyncio.Queue[dict[str, Any]] | None = None
        self._packet_log: list[dict[str, Any]] = []
        self._pkt_lock = threading.Lock()

        self.replay_buffer = ExperienceReplayBuffer(graphs_path=graphs_path)
        self.model_store = ThreadSafeModelStore()

        # Compute initial local base prototypes strictly from local client_X_graphs.pt
        base_model, _, _, _, _ = self.model_store.get_inference_snapshot()
        self._base_prototypes: ClassPrototypeBank = compute_prototypes_from_graphs(
            base_model, self.replay_buffer.get_prototype_buckets(base_only=True)
        )
        self.model_store.set_prototype_bank(self._base_prototypes)

        self.defense_worker = LiveDefenseWorker(
            client_id=client_id,
            domain=domain,
            server_http_url=self.server_http_url,
            model_store=self.model_store,
            replay_buffer=self.replay_buffer,
            auto_trigger_threshold=AUTO_TRIGGER_THRESHOLD,
            rounds_per_session=DEFAULT_ROUNDS_PER_SESSION,
            on_local_event=self._dispatch_local_ui,
            on_cloud_event=self._enqueue_cloud_event,
        )
        self.fl_client = IoTGATFlowerClient(
            client_id=client_id,
            domain=domain,
            model_store=self.model_store,
            replay_buffer=self.replay_buffer,
            on_fl_event=self._on_fl_event,
            on_session_started=self.defense_worker.on_fl_session_started,
            on_session_completed=self.defense_worker.on_fl_session_completed,
            on_session_aborted=self.defense_worker.on_fl_session_aborted,
        )
        self.capture = LiveTrafficCapture(
            domain=domain,
            target_port=target_port,
            on_graph_ready=self._on_captured_graph,
            on_packet_logged=self._on_packet_logged,
            sniff_iface=os.getenv("SNIFF_IFACE") or None,
        )

    def sync_with_server(self) -> dict[str, Any]:
        """Late-joiner / reconnect sync: fetch latest Global Model + Schema + Prototypes and register local base prototypes."""
        result: dict[str, Any] = {"synced": False}
        try:
            # 1. Register local base class prototypes (aggregate 128-dim means, 0 B raw data)
            resp_p = requests.post(
                f"{self.server_http_url}/api/model/prototypes",
                json={
                    "client_id": self.client_id,
                    "prototypes": self._base_prototypes.to_list(),
                },
                timeout=3.0,
            )
            if resp_p.ok:
                merged_raw = resp_p.json().get("global_prototypes", [])
                if merged_raw:
                    self.model_store.merge_prototype_bank(ClassPrototypeBank.from_list(merged_raw))

            # 2. Pull latest Global Model + Schema + Prototypes if server is ahead
            resp_s = requests.get(f"{self.server_http_url}/api/model/sync", timeout=4.0)
            if resp_s.ok:
                bundle = resp_s.json()
                srv_ver = int(bundle.get("model_version", 1))
                srv_schema_ver = int(bundle.get("schema_version", 1))
                srv_classes = bundle.get("class_names", self.model_store.class_names)
                srv_protos = ClassPrototypeBank.from_list(bundle.get("prototypes", []))

                prev_ver = self.model_store.version
                if (
                    srv_ver > prev_ver
                    or srv_schema_ver > self.model_store.schema_version
                    or len(srv_classes) != self.model_store.num_classes
                ):
                    ndarrays = decode_ndarrays_b64(bundle["weights_b64"])
                    self.model_store.commit_global_weights(
                        ndarrays,
                        new_version=srv_ver,
                        class_names=srv_classes,
                        schema_version=srv_schema_ver,
                        prototype_bank=srv_protos,
                    )
                    if srv_ver > prev_ver:
                        # Commit any local snapshot matching a missed R3/3 broadcast & batch-prune stale pending_ood
                        if self.fl_client._active_session_id is not None:
                            self.replay_buffer.commit_session_snapshot(
                                session_id=self.fl_client._active_session_id
                            )
                            self.fl_client._active_session_id = None
                        self.fl_client.fl_state = "HOT_RELOADED"
                        self.defense_worker.on_fl_session_completed()
                    snap = self.build_status_telemetry().model_dump()
                    self._dispatch_local_ui({"event_type": "client_status", **snap})
                    self._enqueue_cloud_event(snap)
                    logger.info(
                        "[%s] Synced to Global Model v%d (schema v%d: %s)",
                        self.client_id,
                        srv_ver,
                        srv_schema_ver,
                        srv_classes,
                    )
                elif srv_protos.entries:
                    self.model_store.merge_prototype_bank(srv_protos)

                result = {
                    "synced": True,
                    "model_version": self.model_store.version,
                    "schema_version": self.model_store.schema_version,
                    "class_names": self.model_store.class_names,
                }
        except Exception as exc:
            logger.debug("[%s] Server sync skipped (%s)", self.client_id, exc)
        return result

    def check_and_sync_if_behind(self) -> dict[str, Any]:
        """Lightweight /api/health version fallback: pulls /api/model/sync only if server is ahead & idle."""
        if self.fl_client.fl_state in ("RECEIVING_GLOBAL", "LOCAL_TRAINING", "UPLOADING_WEIGHTS"):
            return {"synced": False, "reason": "fl_in_progress"}
        try:
            resp = requests.get(f"{self.server_http_url}/api/health", timeout=2.0)
            if not resp.ok:
                return {"synced": False}
            health = resp.json()
            if health.get("fl_state") == "ROUND_IN_PROGRESS":
                return {"synced": False, "reason": "server_round_in_progress"}
            srv_ver = int(health.get("model_version", 1))
            srv_schema = int(health.get("schema_version", 1))
            if srv_ver > self.model_store.version or srv_schema > self.model_store.schema_version:
                logger.info(
                    "[%s] Heartbeat fallback detected version lag (local v%d/s%d < server v%d/s%d) -> syncing...",
                    self.client_id,
                    self.model_store.version,
                    self.model_store.schema_version,
                    srv_ver,
                    srv_schema,
                )
                return self.sync_with_server()
        except Exception:
            pass
        return {"synced": False}

    def _on_packet_logged(self, pkt_info: dict[str, Any]) -> None:
        with self._pkt_lock:
            self._packet_log.insert(0, pkt_info)
            if len(self._packet_log) > 40:
                self._packet_log = self._packet_log[:40]
        self._dispatch_local_ui(
            {"event_type": "packet_captured", "packet": pkt_info, "capture": self.capture.status}
        )

    def _on_captured_graph(self, graph, live_stats: dict[str, float], source_mode: str) -> None:
        self.defense_worker.process_graph(
            graph, live_stats=live_stats, source_mode=source_mode
        )
        self._enqueue_cloud_event(self.build_status_telemetry().model_dump())

    def _on_fl_event(self, payload: dict[str, Any]) -> None:
        self._dispatch_local_ui(payload)
        self._enqueue_cloud_event(payload)
        self._enqueue_cloud_event(self.build_status_telemetry().model_dump())

    def _dispatch_local_ui(self, payload: dict[str, Any]) -> None:
        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast_local_ui(payload), self._loop)

    def _enqueue_cloud_event(self, payload: dict[str, Any]) -> None:
        if self._loop is not None and self._loop.is_running() and self._cloud_outbox is not None:
            def _put() -> None:
                if self._cloud_outbox is not None and not self._cloud_outbox.full():
                    self._cloud_outbox.put_nowait(payload)
            self._loop.call_soon_threadsafe(_put)

    async def broadcast_local_ui(self, payload: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self._local_ui_sockets):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._local_ui_sockets.discard(ws)

    def build_status_telemetry(self) -> ClientStatusTelemetry:
        counts = self.replay_buffer.get_counts()
        return ClientStatusTelemetry(
            client_id=self.client_id,
            domain=self.domain,
            ui_url=f"http://localhost:{self.ui_port}",
            target_port=self.target_port,
            model_version=self.model_store.version,
            schema_version=self.model_store.schema_version,
            class_names=self.model_store.class_names,
            fl_state=self.fl_client.fl_state,
            triage_mode="STRICT_HITL",
            pending_ood_count=len(self.defense_worker.pending_ood),
            confirmed_new_samples_total=counts["total_confirmed_seen"],
            untrained_new_samples=counts["untrained_new_count"],
            local_buffer_threshold=self.defense_worker.auto_trigger_threshold,
            active_cluster_label=self.defense_worker.get_active_cluster_label(),
            raw_data_sent_bytes=0,
            raw_data_received_from_peers_bytes=0,
            packets_captured=self.capture.total_packets,
            graphs_processed=self.defense_worker.graphs_processed,
            last_prediction=self.defense_worker.last_prediction,
            last_confidence=self.defense_worker.last_confidence,
            last_is_ood=self.defense_worker.last_is_ood,
            extra={
                "last_entropy": self.defense_worker.last_entropy,
                "last_ood_score": self.defense_worker.last_ood_score,
                "last_min_proto_dist": self.defense_worker.last_min_proto_dist,
                "last_probs": self.defense_worker.last_probs,
                "total_weight_kb_sent": self.fl_client.total_weight_kb_sent,
                "prototype_count": len(self.model_store.get_prototype_bank().entries),
                "capture_status": self.capture.status,
            },
        )

    def get_full_ui_snapshot(self) -> dict[str, Any]:
        with self._pkt_lock:
            pkts = list(self._packet_log[:20])
        return {
            "event_type": "client_snapshot",
            "class_names": self.model_store.class_names,
            "schema_version": self.model_store.schema_version,
            "status": self.build_status_telemetry().model_dump(),
            "replay_counts": self.replay_buffer.get_counts(),
            "recent_events": list(self.defense_worker.recent_events[:15]),
            "pending_ood_count": len(self.defense_worker.pending_ood),
            "fl_train_history": list(self.fl_client.last_train_history),
            "fl_round_logs": list(self.fl_client.round_logs[:15]),
            "recent_packets": pkts,
        }

    async def _cloud_ws_uplink_loop(self) -> None:
        ws_url = f"{self.server_ws_url}/ws/edge/{self.client_id}"
        while not self._stop_event.is_set():
            try:
                # Synchronize latest global model/schema/prototypes on every connect/reconnect!
                await asyncio.to_thread(self.sync_with_server)
                async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20) as ws:
                    logger.info("[%s] Connected to Cloud WebSocket Hub: %s", self.client_id, ws_url)
                    await ws.send(self.build_status_telemetry().model_dump_json())

                    async def _sender():
                        heartbeat_ticks = 0
                        while not self._stop_event.is_set():
                            try:
                                item = await asyncio.wait_for(self._cloud_outbox.get(), timeout=3.0)  # type: ignore[union-attr]
                                await ws.send(json.dumps(item))
                            except asyncio.TimeoutError:
                                heartbeat_ticks += 1
                                await ws.send(self.build_status_telemetry().model_dump_json())
                                if heartbeat_ticks % 5 == 0:
                                    await asyncio.to_thread(self.check_and_sync_if_behind)

                    async def _receiver():
                        async for raw in ws:
                            try:
                                cmd = json.loads(raw)
                                await self.handle_remote_command(cmd)
                            except Exception:
                                pass

                    done, pending = await asyncio.wait(
                        [asyncio.create_task(_sender()), asyncio.create_task(_receiver())],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
            except Exception as exc:
                logger.warning("[%s] Cloud WS disconnected (%s); retrying in 2s...", self.client_id, exc)
                await asyncio.sleep(2.0)

    async def handle_remote_command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        action = cmd.get("action")
        if action == "apply_soc_triage":
            schema = cmd.get("schema") or {}
            res = await asyncio.to_thread(
                self.defense_worker.apply_soc_triage,
                str(cmd.get("branch_mode", "DRIFT_EXISTING_CLASS")),
                int(cmd.get("target_class_id", 2)),
                str(cmd.get("target_class_name", "DoS")),
                cmd.get("variant_tag"),
                bool(cmd.get("trigger_fl_if_ready", True)),
                schema.get("class_names"),
                schema.get("schema_version"),
            )
            snap = self.build_status_telemetry().model_dump()
            await self.broadcast_local_ui({"event_type": "client_status", **snap})
            self._enqueue_cloud_event(snap)
            return res
        if action == "schema_sync":
            schema = cmd.get("schema") or {}
            if schema.get("class_names"):
                self.model_store.sync_schema_only(
                    schema["class_names"], int(schema.get("schema_version", 1))
                )
                snap = self.build_status_telemetry().model_dump()
                await self.broadcast_local_ui({"event_type": "client_status", **snap})
                self._enqueue_cloud_event(snap)
            return {"status": "schema_synced"}
        if action == "sync_required":
            res = await asyncio.to_thread(self.sync_with_server)
            snap = self.build_status_telemetry().model_dump()
            await self.broadcast_local_ui({"event_type": "client_status", **snap})
            self._enqueue_cloud_event(snap)
            return res
        if action == "fl_session_aborted":
            preserved = await asyncio.to_thread(
                self.fl_client.abort_session,
                cmd.get("session_id"),
                str(cmd.get("reason", "server_session_aborted")),
            )
            snap = self.build_status_telemetry().model_dump()
            await self.broadcast_local_ui({"event_type": "client_status", **snap})
            self._enqueue_cloud_event(snap)
            return {"status": "rolled_back", "preserved_untrained": preserved}
        if action == "quarantine_last":
            cnt = int(cmd.get("count", 1))
            res = await asyncio.to_thread(self.defense_worker.quarantine_recent_as_ood, cnt)
            snap = self.build_status_telemetry().model_dump()
            await self.broadcast_local_ui({"event_type": "client_status", **snap})
            self._enqueue_cloud_event(snap)
            return res
        if action == "dry_run_kali":
            style = str(cmd.get("attack_style", "slowloris"))
            bursts = int(cmd.get("bursts", 1))
            return await asyncio.to_thread(self.run_dry_run_kali, style, bursts)
        if action == "replay_base_class":
            cls_id = int(cmd.get("class_id", 0))
            return await asyncio.to_thread(self.run_base_replay_sample, cls_id)
        if action == "reset_to_base":
            return await asyncio.to_thread(self.reset_to_base)
        return {"status": "ignored", "action": action}

    def reset_to_base(self) -> dict[str, Any]:
        """Reset local GAT model, schema & buffers back to Base 4-Class v1."""
        self.model_store.reset_to_base_model(base_prototypes=self._base_prototypes)
        self.replay_buffer.reset_confirmed()
        self.defense_worker.reset()
        self.fl_client.reset()
        self.capture.total_packets = 0
        self.capture.current_window_fill = 0
        with self._pkt_lock:
            self._packet_log.clear()

        # Re-register local base prototypes with Server after reset
        try:
            requests.post(
                f"{self.server_http_url}/api/model/prototypes",
                json={"client_id": self.client_id, "prototypes": self._base_prototypes.to_list()},
                timeout=2.0,
            )
        except Exception:
            pass

        self._dispatch_local_ui({"event_type": "demo_reset", **self.get_full_ui_snapshot()})
        self._enqueue_cloud_event(self.build_status_telemetry().model_dump())
        logger.info("[%s] Reset complete -> Base 4-Class Model v1", self.client_id)
        return {"status": "reset_complete", "client_id": self.client_id, "model_version": 1}

    def run_dry_run_kali(self, attack_style: str = "slowloris", bursts: int = 1) -> dict[str, Any]:
        results = []
        for i in range(bursts):
            pkts = generate_kali_attack_packets(
                attack_style=attack_style,
                src_ip="192.168.56.101",
                dst_ip="192.168.56.10" if self.client_id == "client1" else "192.168.56.20",
                dst_port=self.target_port,
                num_packets=36,
                base_ts=time.time() + i * 2.0,
            )
            self.capture.inject_packets(pkts, source_mode="dry_run")
            results.append({"burst": i + 1, "packets": len(pkts)})
        return {"status": "ok", "bursts": results}

    def run_base_replay_sample(self, class_id: int) -> dict[str, Any]:
        g = self.replay_buffer.sample_base_graph(class_id=class_id)
        res = self.defense_worker.process_graph(g, live_stats={}, source_mode="replay")
        self._enqueue_cloud_event(self.build_status_telemetry().model_dump())
        return res

    def submit_local_triage_via_server(self, body: dict[str, Any]) -> dict[str, Any]:
        """Forward Edge Admin HITL decision to Server Global Schema Registry so class_id never collides."""
        if len(self.defense_worker.pending_ood) == 0:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Hàng đợi cách ly OOD cục bộ đang có 0 mẫu chờ duyệt — không thể gán nhãn hoặc tạo lớp rỗng. "
                    "Nếu mô hình vừa nhận nhầm tấn công mới, hãy bấm 'Báo nhận nhầm → Đưa vào OOD' trước."
                ),
            )
        payload = {
            "client_id": self.client_id,
            "action": body.get("action", "assign_existing"),
            "target_class_id": body.get("target_class_id"),
            "new_class_name": body.get("new_class_name"),
            "variant_tag": body.get("variant_tag"),
            "trigger_fl_if_ready": bool(body.get("trigger_fl_if_ready", True)),
        }
        resp = requests.post(
            f"{self.server_http_url}/api/soc/triage",
            json=payload,
            timeout=5.0,
        )
        if not resp.ok:
            try:
                err_detail = resp.json().get("detail", resp.text)
            except Exception:
                err_detail = resp.text
            raise HTTPException(status_code=resp.status_code, detail=err_detail)
        data = resp.json()
        # Fallback direct local apply if WS uplink was momentarily down
        if not data.get("sent_to_client_ws"):
            schema = data.get("schema") or {}
            self.defense_worker.apply_soc_triage(
                branch_mode=data["branch_mode"],
                target_class_id=int(data["target_class_id"]),
                target_class_name=str(data["target_class_name"]),
                trigger_fl_if_ready=bool(payload["trigger_fl_if_ready"]),
                class_names=schema.get("class_names"),
                schema_version=schema.get("schema_version"),
            )
        return data

    def start_background(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        default_handler = loop.get_exception_handler()

        def _win_reset_filter(ev_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
            exc = context.get("exception")
            if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
                return
            if default_handler is not None:
                default_handler(ev_loop, context)
            else:
                ev_loop.default_exception_handler(context)

        loop.set_exception_handler(_win_reset_filter)
        self._cloud_outbox = asyncio.Queue(maxsize=500)
        if self.enable_capture:
            self.capture.start()
        if self.enable_fl:
            start_flower_client_loop(
                server_grpc_addr=self.server_grpc_addr,
                fl_client=self.fl_client,
                stop_event=self._stop_event,
            )
        loop.create_task(self._cloud_ws_uplink_loop())

    def stop(self) -> None:
        self._stop_event.set()
        self.capture.stop()


def create_edge_app(runtime: EdgeClientRuntime) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        runtime.start_background(asyncio.get_running_loop())
        yield
        runtime.stop()

    app = FastAPI(
        title=f"Edge Client UI — {runtime.client_id} ({runtime.domain})",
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
    async def index():
        idx = STATIC_DIR / "index.html"
        if idx.exists():
            return FileResponse(str(idx))
        return {"client_id": runtime.client_id, "domain": runtime.domain}

    @app.get("/api/state")
    async def state():
        return runtime.get_full_ui_snapshot()

    @app.post("/api/triage")
    async def local_triage(body: dict[str, Any]):
        """Edge Admin HITL triage (coordinated via Server Global Schema Registry)."""
        res = await asyncio.to_thread(runtime.submit_local_triage_via_server, body)
        runtime._enqueue_cloud_event(runtime.build_status_telemetry().model_dump())
        return res

    @app.post("/api/quarantine-last")
    async def quarantine_last_sample(body: dict[str, Any] | None = None):
        """SOC Override: move recent misclassified In-Distribution graph(s) into local OOD queue."""
        cnt = int((body or {}).get("count", 1))
        res = await asyncio.to_thread(runtime.defense_worker.quarantine_recent_as_ood, cnt)
        snap = runtime.build_status_telemetry().model_dump()
        await runtime.broadcast_local_ui({"event_type": "client_status", **snap})
        runtime._enqueue_cloud_event(snap)
        return res

    @app.post("/api/sync")
    async def force_sync():
        res = await asyncio.to_thread(runtime.sync_with_server)
        snap = runtime.build_status_telemetry().model_dump()
        await runtime.broadcast_local_ui({"event_type": "client_status", **snap})
        return res

    @app.post("/api/dry-run/kali")
    async def dry_run_kali(body: dict[str, Any]):
        style = str(body.get("attack_style", "slowloris"))
        bursts = int(body.get("bursts", 1))
        return await asyncio.to_thread(runtime.run_dry_run_kali, style, bursts)

    @app.post("/api/replay-base")
    async def replay_base(body: dict[str, Any]):
        cls_id = int(body.get("class_id", 0))
        return await asyncio.to_thread(runtime.run_base_replay_sample, cls_id)

    @app.post("/api/reset")
    async def reset_client():
        return await asyncio.to_thread(runtime.reset_to_base)

    @app.websocket("/ws/client-ui")
    async def client_ui_ws(ws: WebSocket):
        await ws.accept()
        runtime._local_ui_sockets.add(ws)
        try:
            await ws.send_json(runtime.get_full_ui_snapshot())
            while True:
                msg = await ws.receive_text()
                if msg == "ping":
                    await ws.send_text("pong")
        except WebSocketDisconnect:
            runtime._local_ui_sockets.discard(ws)
        except Exception:
            runtime._local_ui_sockets.discard(ws)

    return app


def build_runtime_from_env() -> EdgeClientRuntime:
    client_id = os.getenv("CLIENT_ID", "client1")
    is_c1 = client_id == "client1"
    domain = os.getenv("DOMAIN_NAME", "smart_home" if is_c1 else "smart_factory")
    ui_port = int(os.getenv("CLIENT_UI_PORT", "8001" if is_c1 else "8002"))
    target_port = int(os.getenv("TARGET_PORT", "9001" if is_c1 else "9002"))
    default_graphs = CLIENT_1_GRAPHS_PATH if is_c1 else CLIENT_2_GRAPHS_PATH
    graphs_path = os.getenv("CLIENT_GRAPHS_PATH", str(default_graphs))
    server_http = os.getenv("SERVER_HTTP_URL", "http://127.0.0.1:8000")
    server_ws = os.getenv("SERVER_WS_URL", "ws://127.0.0.1:8000")
    server_grpc = os.getenv("SERVER_GRPC_ADDR", "127.0.0.1:8080")

    return EdgeClientRuntime(
        client_id=client_id,
        domain=domain,
        ui_port=ui_port,
        target_port=target_port,
        graphs_path=graphs_path,
        server_http_url=server_http,
        server_ws_url=server_ws,
        server_grpc_addr=server_grpc,
    )


if __name__ == "__main__":
    rt = build_runtime_from_env()
    edge_app = create_edge_app(rt)
    logger.info(
        "Starting Edge Client %s (%s) | UI http://0.0.0.0:%d | Kali Target Port :%d",
        rt.client_id,
        rt.domain,
        rt.ui_port,
        rt.target_port,
    )
    uvicorn.run(edge_app, host="0.0.0.0", port=rt.ui_port, reload=False, log_level="info")
