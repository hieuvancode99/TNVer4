"""Thread 1: Live Defense, Model-Based OOD Detection, Strict HITL Quarantine, Local XAI & Zero-Raw-Data Egress."""

from __future__ import annotations

import copy
import logging
import threading
import time
import uuid
from typing import Any, Callable

import numpy as np
import requests
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from edge_client.model_store import ThreadSafeModelStore
from edge_client.replay_buffer import ExperienceReplayBuffer
from shared.anonymizer import SubgraphAnonymizer
from shared.config import (
    AUTO_TRIGGER_THRESHOLD,
    CLUSTER_MATCH_COSINE_THRESHOLD,
    CLUSTER_MATCH_FEAT_DIST_THRESHOLD,
    DEFAULT_ROUNDS_PER_SESSION,
)
from shared.ood_engine import (
    cosine_similarity,
    extract_graph_feature_summary,
    score_ood,
)
from shared.schemas import (
    AutoFLSignalRequest,
    PredictionPayload,
    XAIAlertEvent,
    utc_now_iso,
)
from shared.xai_engine import run_hybrid_graph_xai

logger = logging.getLogger("edge.defense")


class LiveDefenseWorker:
    """Thread 1 live engine: model-based OOD (Prototype+Energy), strict HITL, local XAI (0 B raw upload)."""

    def __init__(
        self,
        client_id: str,
        domain: str,
        server_http_url: str,
        model_store: ThreadSafeModelStore,
        replay_buffer: ExperienceReplayBuffer,
        auto_trigger_threshold: int = AUTO_TRIGGER_THRESHOLD,
        rounds_per_session: int = DEFAULT_ROUNDS_PER_SESSION,
        on_local_event: Callable[[dict[str, Any]], None] | None = None,
        on_cloud_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.client_id = client_id
        self.domain = domain
        self.server_http_url = server_http_url.rstrip("/")
        self.model_store = model_store
        self.replay_buffer = replay_buffer
        self.anonymizer = SubgraphAnonymizer(domain=domain)
        self.auto_trigger_threshold = auto_trigger_threshold
        self.rounds_per_session = rounds_per_session
        self._on_local_event = on_local_event
        self._on_cloud_event = on_cloud_event

        self._lock = threading.RLock()
        self.graphs_processed: int = 0
        self.last_prediction: str = "Normal"
        self.last_confidence: float = 1.0
        self.last_entropy: float = 0.0
        self.last_ood_score: float = 0.0
        self.last_min_proto_dist: float = 0.0
        self.last_is_ood: bool = False
        self.last_probs: dict[str, float] = {
            c: (1.0 if i == 0 else 0.0) for i, c in enumerate(model_store.class_names)
        }
        self.recent_events: list[dict[str, Any]] = []

        # Strictly local OOD quarantine: list of (event_id, graph, embedding_np, feat_np, ood_score)
        self.pending_ood: list[tuple[str, Data, np.ndarray, np.ndarray, float]] = []
        # Recent in-distribution samples kept strictly in local RAM for SOC false-negative override
        self._recent_in_dist: list[tuple[str, Data, np.ndarray, np.ndarray, float]] = []
        # SOC-approved dual-space cluster anchors in current session -> auto-collects matching samples
        self._confirmed_clusters: list[dict[str, Any]] = []
        self._last_fl_signal_ts: float = 0.0

    def reset(self) -> None:
        with self._lock:
            self.graphs_processed = 0
            self.last_prediction = "Normal"
            self.last_confidence = 1.0
            self.last_entropy = 0.0
            self.last_ood_score = 0.0
            self.last_min_proto_dist = 0.0
            self.last_is_ood = False
            self.last_probs = {
                c: (1.0 if i == 0 else 0.0) for i, c in enumerate(self.model_store.class_names)
            }
            self.recent_events.clear()
            self.pending_ood.clear()
            self._recent_in_dist.clear()
            self._confirmed_clusters.clear()
            self._last_fl_signal_ts = 0.0

    def on_fl_session_completed(self) -> None:
        """Clear temporary session cluster anchors once Global Model + Prototypes hot-reload."""
        with self._lock:
            self._confirmed_clusters.clear()

    def get_active_cluster_label(self) -> str | None:
        with self._lock:
            if not self._confirmed_clusters:
                return None
            return str(self._confirmed_clusters[-1]["class_name"])

    def _emit_local(self, payload: dict[str, Any]) -> None:
        if self._on_local_event is not None:
            try:
                self._on_local_event(payload)
            except Exception:
                pass

    def _emit_cloud(self, payload: dict[str, Any]) -> None:
        if self._on_cloud_event is not None:
            try:
                self._on_cloud_event(payload)
            except Exception:
                pass

    def _maybe_send_auto_fl_signal(
        self,
        new_count: int,
        target_class_id: int,
        target_class_name: str,
        branch_mode: str,
    ) -> bool:
        """Signal Server to start a multi-round FL convergence session once confirmed buffer >= threshold."""
        now = time.time()
        with self._lock:
            if now - self._last_fl_signal_ts < 5.0:
                return False
            self._last_fl_signal_ts = now

        req = AutoFLSignalRequest(
            client_id=self.client_id,
            domain=self.domain,
            reason="soc_confirmed_buffer_threshold_reached",
            target_class_id=int(target_class_id),
            target_class_name=target_class_name,
            branch_mode=branch_mode,  # type: ignore[arg-type]
            new_samples_count=int(new_count),
            model_version=self.model_store.version,
            schema_version=self.model_store.schema_version,
            rounds_per_session=self.rounds_per_session,
        )
        try:
            resp = requests.post(
                f"{self.server_http_url}/api/fl/auto-signal",
                json=req.model_dump(),
                timeout=3.0,
            )
            data = resp.json() if resp.ok else {"accepted": False, "message": resp.text}
            self._emit_local(
                {
                    "event_type": "auto_fl_signal_sent",
                    "timestamp": utc_now_iso(),
                    "accepted": data.get("accepted", False),
                    "message": data.get("message", ""),
                    "new_samples_count": new_count,
                    "target_class_name": target_class_name,
                    "branch_mode": branch_mode,
                }
            )
            logger.info(
                "[%s] Sent Event-Driven FL session signal (%s, samples=%d) -> %s",
                self.client_id,
                branch_mode,
                new_count,
                data,
            )
            return bool(data.get("accepted", False))
        except Exception as exc:
            logger.warning("[%s] Failed to send FL session signal: %s", self.client_id, exc)
            return False

    def quarantine_recent_as_ood(self, count: int = 1) -> dict[str, Any]:
        """SOC override: move the most recent in-distribution graph(s) into local OOD quarantine."""
        moved = 0
        with self._lock:
            n = max(1, min(int(count), len(self._recent_in_dist)))
            if n > 0:
                picked = self._recent_in_dist[-n:]
                self._recent_in_dist = self._recent_in_dist[:-n]
                for item in picked:
                    self.pending_ood.append(item)
                    moved += 1
                if len(self.pending_ood) > 20:
                    self.pending_ood = self.pending_ood[-20:]
            pending_cnt = len(self.pending_ood)

        msg = (
            f"[SOC OVERRIDE] Đã chuyển {moved} đồ thị gần nhất vào hàng đợi OOD "
            f"(hiện có {pending_cnt} mẫu chờ duyệt)."
            if moved > 0
            else "[SOC OVERRIDE] Không có đồ thị In-Distribution gần đây để chuyển sang OOD."
        )
        self._emit_local(
            {
                "event_type": "hitl_confirmed",
                "timestamp": utc_now_iso(),
                "moved_count": moved,
                "pending_ood_count": pending_cnt,
                "message": msg,
            }
        )
        return {"moved_count": moved, "pending_ood_count": pending_cnt, "message": msg}

    def apply_soc_triage(
        self,
        branch_mode: str,
        target_class_id: int,
        target_class_name: str,
        variant_tag: str | None = None,
        trigger_fl_if_ready: bool = True,
        class_names: list[str] | None = None,
        schema_version: int | None = None,
    ) -> dict[str, Any]:
        """Apply SOC Analyst HITL decision locally (Branch A existing class OR Branch B new class)."""
        if class_names is not None and schema_version is not None:
            self.model_store.sync_schema_only(class_names, schema_version)

        tag = variant_tag or (
            f"variant:{target_class_name}"
            if branch_mode == "DRIFT_EXISTING_CLASS"
            else f"class:{target_class_name}"
        )

        with self._lock:
            to_confirm = list(self.pending_ood)
            self.pending_ood.clear()

        if to_confirm:
            embs = [emb for _, _, emb, _, _ in to_confirm]
            feats = [ft for _, _, _, ft, _ in to_confirm]
            anchor = np.mean(np.stack(embs, axis=0), axis=0)
            norm = float(np.linalg.norm(anchor))
            if norm > 1e-12:
                anchor = anchor / norm
            anchor_feat = np.mean(np.stack(feats, axis=0), axis=0).astype(np.float32)
            with self._lock:
                self._confirmed_clusters.append(
                    {
                        "anchor_emb": anchor.astype(np.float32),
                        "anchor_feat": anchor_feat,
                        "class_id": int(target_class_id),
                        "class_name": target_class_name,
                        "tag": tag,
                        "branch_mode": branch_mode,
                    }
                )

        buf_count = self.replay_buffer.get_counts()["confirmed_buffer_count"]
        for _, g, _, _, _ in to_confirm:
            buf_count = self.replay_buffer.add_confirmed_graph(
                g, class_id=int(target_class_id), class_name=target_class_name, tag=tag
            )

        untrained = self.replay_buffer.get_counts()["untrained_new_count"]
        fl_triggered = False
        if trigger_fl_if_ready and untrained >= self.auto_trigger_threshold:
            fl_triggered = self._maybe_send_auto_fl_signal(
                new_count=untrained,
                target_class_id=int(target_class_id),
                target_class_name=target_class_name,
                branch_mode=branch_mode,
            )

        msg = (
            f"[SOC HITL] Confirmed {len(to_confirm)} OOD graphs as '{target_class_name}' "
            f"(class_id={target_class_id}, mode={branch_mode}) | "
            f"Untrained buffer: {untrained}/{self.auto_trigger_threshold}"
        )
        self._emit_local(
            {
                "event_type": "hitl_confirmed",
                "timestamp": utc_now_iso(),
                "confirmed_count": len(to_confirm),
                "target_class_id": int(target_class_id),
                "target_class_name": target_class_name,
                "branch_mode": branch_mode,
                "untrained_new_count": untrained,
                "confirmed_buffer_count": buf_count,
                "fl_triggered": fl_triggered,
                "message": msg,
            }
        )
        return {
            "confirmed_count": len(to_confirm),
            "target_class_id": int(target_class_id),
            "target_class_name": target_class_name,
            "branch_mode": branch_mode,
            "untrained_new_count": untrained,
            "confirmed_buffer_count": buf_count,
            "fl_triggered": fl_triggered,
        }

    def _match_confirmed_cluster(
        self, emb_np: np.ndarray, feat_np: np.ndarray
    ) -> dict[str, Any] | None:
        with self._lock:
            clusters = list(self._confirmed_clusters)
        best_cluster = None
        best_sim = -1.0
        for cl in clusters:
            sim = cosine_similarity(emb_np, cl["anchor_emb"])
            feat_dist = float(np.linalg.norm(feat_np - cl["anchor_feat"]))
            if (
                sim >= CLUSTER_MATCH_COSINE_THRESHOLD
                and feat_dist <= CLUSTER_MATCH_FEAT_DIST_THRESHOLD
                and sim > best_sim
            ):
                best_sim = sim
                best_cluster = cl
        return best_cluster

    def process_graph(
        self,
        graph: Data,
        live_stats: dict[str, float] | None = None,
        source_mode: str = "live_kali",
    ) -> dict[str, Any]:
        """Run Thread-1 GAT inference, model-based OOD check, local XAI & anonymized WS egress (0 B raw)."""
        t_infer_start = time.perf_counter()
        (
            model,
            model_version,
            schema_version,
            class_names,
            prototype_bank,
        ) = self.model_store.get_inference_snapshot()

        with torch.no_grad():
            batch_vec = torch.zeros(graph.num_nodes, dtype=torch.long)
            logits, graph_emb = model(
                graph.x,
                graph.edge_index,
                edge_attr=graph.edge_attr,
                batch=batch_vec,
                return_embedding=True,
            )
            probs = F.softmax(logits, dim=-1)[0]

        infer_ms = (time.perf_counter() - t_infer_start) * 1000.0
        prob_list = [float(v) for v in probs.cpu().tolist()]
        pred_cls = int(torch.argmax(probs).item())
        emb_np = graph_emb[0].detach().cpu().numpy()
        feat_np = extract_graph_feature_summary(graph)

        # Pure Model-Based Dual-Space OOD detection (GAT Prototype + Behavioral Edge Prototype + Energy/Entropy)
        ood_res = score_ood(logits[0], graph_emb[0], prototype_bank, feat_vec=feat_np)

        pred_label = (
            class_names[pred_cls] if pred_cls < len(class_names) else f"Class_{pred_cls}"
        )
        display_label = f"Unknown_OOD (nearest: {pred_label})" if ood_res.is_ood else pred_label
        is_attack = (pred_cls != 0) or ood_res.is_ood
        probs_dict = {
            (class_names[i] if i < len(class_names) else f"Class_{i}"): round(prob_list[i], 4)
            for i in range(len(prob_list))
        }

        event_id = f"evt_{self.client_id}_{uuid.uuid4().hex[:8]}"

        # Strict HITL Quarantine & Post-Approval Embedding Cluster Collection (0 B raw uploaded!)
        auto_fl_triggered = False
        matched_cluster_name = None
        if ood_res.is_ood:
            matched = self._match_confirmed_cluster(emb_np, feat_np)
            if matched is not None:
                # SOC already approved this exact dual-space OOD cluster -> auto-collect toward threshold
                matched_cluster_name = matched["class_name"]
                self.replay_buffer.add_confirmed_graph(
                    graph,
                    class_id=int(matched["class_id"]),
                    class_name=str(matched["class_name"]),
                    tag=str(matched["tag"]),
                )
                untrained = self.replay_buffer.get_counts()["untrained_new_count"]
                if untrained >= self.auto_trigger_threshold:
                    auto_fl_triggered = self._maybe_send_auto_fl_signal(
                        new_count=untrained,
                        target_class_id=int(matched["class_id"]),
                        target_class_name=str(matched["class_name"]),
                        branch_mode=str(matched["branch_mode"]),
                    )
            else:
                # Quarantined strictly in local Edge RAM awaiting SOC Analyst HITL triage
                with self._lock:
                    self.pending_ood.append(
                        (
                            event_id,
                            copy.deepcopy(graph),
                            emb_np.copy(),
                            feat_np.copy(),
                            ood_res.ood_score,
                        )
                    )
                    if len(self.pending_ood) > 20:
                        self.pending_ood = self.pending_ood[-20:]
        else:
            # Keep last few In-Distribution graphs locally so SOC can override misclassifications
            with self._lock:
                self._recent_in_dist.append(
                    (
                        event_id,
                        copy.deepcopy(graph),
                        emb_np.copy(),
                        feat_np.copy(),
                        ood_res.ood_score,
                    )
                )
                if len(self._recent_in_dist) > 10:
                    self._recent_in_dist = self._recent_in_dist[-10:]

        # Local Graph XAI + Dual View Builder (Local UI sees real IP; Cloud SOC gets HMAC pseudonym, 0 B raw!)
        xai_metrics = None
        local_subgraph = None
        cloud_subgraph = None
        privacy_audit = None
        if is_attack:
            xai_res = run_hybrid_graph_xai(model, graph, target_cls=pred_cls)
            local_subgraph, cloud_subgraph, privacy_audit = self.anonymizer.build_dual_subgraphs(
                graph, xai_res
            )
            xai_metrics = xai_res.metrics
            xai_metrics.edge_latency_ms = round(xai_metrics.edge_latency_ms + infer_ms, 2)

        pred_payload = PredictionPayload(
            label=display_label,
            class_id=pred_cls,
            confidence=ood_res.confidence,
            entropy=ood_res.entropy,
            energy_score=ood_res.energy_score,
            min_prototype_dist=ood_res.min_prototype_dist,
            ood_score=ood_res.ood_score,
            ood_reason=ood_res.reason,
            probabilities=probs_dict,
            is_attack=is_attack,
            is_ood=ood_res.is_ood,
            source_mode=source_mode,
        )

        event = XAIAlertEvent(
            event_type="xai_alert" if is_attack else "inference_event",
            event_id=event_id,
            client_id=self.client_id,
            domain=self.domain,
            model_version=model_version,
            schema_version=schema_version,
            prediction=pred_payload,
            xai_metrics=xai_metrics,
            subgraph=cloud_subgraph,
            **({"privacy_audit": privacy_audit} if privacy_audit is not None else {}),
        )
        evt_dict = event.model_dump()

        with self._lock:
            self.graphs_processed += 1
            self.last_prediction = display_label
            self.last_confidence = ood_res.confidence
            self.last_entropy = ood_res.entropy
            self.last_ood_score = ood_res.ood_score
            self.last_min_proto_dist = ood_res.min_prototype_dist
            self.last_is_ood = ood_res.is_ood
            self.last_probs = probs_dict
            local_record = dict(evt_dict)
            if local_subgraph is not None:
                local_record["subgraph"] = local_subgraph.model_dump()
            local_record["live_stats"] = live_stats or {}
            local_record["auto_fl_triggered"] = auto_fl_triggered
            local_record["matched_cluster_name"] = matched_cluster_name
            local_record["pending_ood_count"] = len(self.pending_ood)
            self.recent_events.insert(0, local_record)
            if len(self.recent_events) > 30:
                self.recent_events = self.recent_events[:30]

        self._emit_local(local_record)
        self._emit_cloud(evt_dict)
        return local_record
