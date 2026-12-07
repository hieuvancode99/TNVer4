"""WebSocket Hub connecting Edge Clients and Cloud SOC Dashboards."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import WebSocket


class ConnectionManager:
    def __init__(self) -> None:
        self.dashboard_sockets: set[WebSocket] = set()
        self.edge_sockets: dict[str, WebSocket] = {}
        self.client_states: dict[str, dict[str, Any]] = {}
        self.recent_alerts: list[dict[str, Any]] = []
        self.domain_latest_xai: dict[str, dict[str, Any]] = {}
        self._lock = asyncio.Lock()

    async def connect_dashboard(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self.dashboard_sockets.add(ws)

    async def disconnect_dashboard(self, ws: WebSocket) -> None:
        async with self._lock:
            self.dashboard_sockets.discard(ws)

    async def connect_edge(self, client_id: str, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self.edge_sockets[client_id] = ws

    async def disconnect_edge(self, client_id: str) -> None:
        async with self._lock:
            self.edge_sockets.pop(client_id, None)

    async def record_and_broadcast_edge_event(self, payload: dict[str, Any]) -> None:
        evt_type = payload.get("event_type")
        async with self._lock:
            if evt_type == "client_status":
                cid = payload.get("client_id")
                if cid:
                    self.client_states[cid] = payload
            elif evt_type == "pending_ood_pruned":
                cid = payload.get("client_id")
                if cid and cid in self.client_states:
                    self.client_states[cid]["pending_ood_count"] = int(
                        payload.get("remaining_pending_ood_count", 0)
                    )
                pruned_ids = set(payload.get("pruned_event_ids") or [])
                if pruned_ids:
                    self.recent_alerts = [
                        a for a in self.recent_alerts if a.get("event_id") not in pruned_ids
                    ]
            elif evt_type in ("xai_alert", "inference_event"):
                self.recent_alerts.insert(0, payload)
                if len(self.recent_alerts) > 50:
                    self.recent_alerts = self.recent_alerts[:50]
                if evt_type == "xai_alert" and payload.get("subgraph"):
                    dom = payload.get("domain", "unknown")
                    self.domain_latest_xai[dom] = payload

        await self.broadcast_to_dashboards(payload)

    async def broadcast_to_dashboards(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            targets = list(self.dashboard_sockets)
        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self.dashboard_sockets.discard(ws)

    async def send_command_to_edge(self, client_id: str, command: dict[str, Any]) -> bool:
        async with self._lock:
            ws = self.edge_sockets.get(client_id)
        if ws is None:
            return False
        try:
            await ws.send_json(command)
            return True
        except Exception:
            await self.disconnect_edge(client_id)
            return False

    async def broadcast_command_to_all_edges(self, command: dict[str, Any]) -> list[str]:
        async with self._lock:
            items = list(self.edge_sockets.items())
        sent: list[str] = []
        for cid, ws in items:
            try:
                await ws.send_json(command)
                sent.append(cid)
            except Exception:
                await self.disconnect_edge(cid)
        return sent

    async def reset_history(self) -> None:
        async with self._lock:
            self.recent_alerts.clear()
            self.domain_latest_xai.clear()

    def get_snapshot(self) -> dict[str, Any]:
        return {
            "connected_edge_clients": sorted(self.edge_sockets.keys()),
            "client_states": dict(self.client_states),
            "recent_alerts": list(self.recent_alerts[:25]),
            "domain_latest_xai": dict(self.domain_latest_xai),
        }
