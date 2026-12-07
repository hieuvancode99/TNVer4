"""Offline Cloud vs Edge XAI Baseline Benchmark Service (NEVER called on live client traffic)."""

from __future__ import annotations

import threading
import time

import numpy as np
import torch
from torch_geometric.data import Data

from shared.flow_extractor import build_live_graph_from_packets, generate_kali_attack_packets
from shared.gat_model import (
    BotnetGAT,
    create_botnet_gat,
    infer_num_classes_from_ndarrays,
    load_base_4cls_model,
    set_model_ndarrays,
)
from shared.schemas import CloudXAIBenchmarkRequest, CloudXAIBenchmarkResponse
from shared.xai_engine import run_hybrid_graph_xai


class CloudXAIBenchmarkService:
    """Explicit offline baseline comparison tool using synthetic/public graphs (0 B live client upload)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model: BotnetGAT = load_base_4cls_model()
        self.model_version: int = 1

    def update_weights(self, ndarrays: list[np.ndarray], version: int) -> None:
        num_classes = infer_num_classes_from_ndarrays(ndarrays)
        staging = create_botnet_gat(num_classes=num_classes)
        set_model_ndarrays(staging, ndarrays)
        staging.eval()
        with self._lock:
            self._model = staging
            self.model_version = version

    def benchmark(self, req: CloudXAIBenchmarkRequest) -> CloudXAIBenchmarkResponse:
        with self._lock:
            model_snapshot = self._model

        x = torch.tensor(req.x, dtype=torch.float32)
        edge_index = torch.tensor(req.edge_index, dtype=torch.long)
        edge_attr = torch.tensor(req.edge_attr, dtype=torch.float32)
        g = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        target_cls = min(req.target_class, model_snapshot.num_classes - 1)
        t0 = time.perf_counter()
        xai_res = run_hybrid_graph_xai(model_snapshot, g, target_cls=target_cls)
        cloud_compute_ms = (time.perf_counter() - t0) * 1000.0

        est_bytes = req.payload_bytes if req.payload_bytes > 0 else max(4096, len(req.x) * 256)
        upload_tx_ms = (est_bytes * 8.0) / 12_000.0  # 12 Mbps WAN uplink
        network_overhead_ms = req.simulated_wan_rtt_ms + upload_tx_ms + 25.0
        total_cloud_ms = cloud_compute_ms + network_overhead_ms

        return CloudXAIBenchmarkResponse(
            cloud_compute_ms=round(cloud_compute_ms, 2),
            network_overhead_ms=round(network_overhead_ms, 2),
            cloud_latency_ms=round(total_cloud_ms, 2),
            fidelity_plus=xai_res.metrics.fidelity_plus,
            fidelity_minus=xai_res.metrics.fidelity_minus,
            sparsity_pct=xai_res.metrics.sparsity_pct,
        )

    def run_synthetic_offline_comparison(
        self, simulated_wan_rtt_ms: float = 85.0
    ) -> CloudXAIBenchmarkResponse:
        """Run Edge-vs-Cloud latency baseline on a synthetic graph so ZERO live client data leaves Edge."""
        with self._lock:
            model_snapshot = self._model

        pkts = generate_kali_attack_packets(
            attack_style="slowloris",
            src_ip="198.51.100.10",  # RFC 5737 documentation/synthetic IP
            dst_ip="198.51.100.1",
            dst_port=9001,
            num_packets=36,
            base_ts=5000.0,
        )
        g, _ = build_live_graph_from_packets(pkts, domain="benchmark", seed=1234)
        with torch.no_grad():
            logits = model_snapshot(g.x, g.edge_index, edge_attr=g.edge_attr)
            target_cls = int(logits.argmax(dim=-1).item())

        t_edge = time.perf_counter()
        edge_xai = run_hybrid_graph_xai(model_snapshot, g, target_cls=target_cls)
        edge_ms = (time.perf_counter() - t_edge) * 1000.0

        est_bytes = int(g.x.nelement() * 4 + g.edge_attr.nelement() * 4 + 4096)
        upload_tx_ms = (est_bytes * 8.0) / 12_000.0
        network_overhead_ms = simulated_wan_rtt_ms + upload_tx_ms + 25.0
        total_cloud_ms = edge_ms + network_overhead_ms
        reduction_pct = ((total_cloud_ms - edge_ms) / max(total_cloud_ms, 1e-6)) * 100.0

        return CloudXAIBenchmarkResponse(
            cloud_compute_ms=round(edge_ms, 2),
            network_overhead_ms=round(network_overhead_ms, 2),
            cloud_latency_ms=round(total_cloud_ms, 2),
            edge_baseline_ms=round(edge_ms, 2),
            latency_reduction_pct=round(reduction_pct, 1),
            fidelity_plus=edge_xai.metrics.fidelity_plus,
            fidelity_minus=edge_xai.metrics.fidelity_minus,
            sparsity_pct=edge_xai.metrics.sparsity_pct,
        )
