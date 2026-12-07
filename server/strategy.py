"""Dynamic Class-Incremental FedAvg + FedRS Strategy with Federated Prototype Sync.

Mathematical foundations:
1. True Sample-Weighted FedAvg (McMahan et al., 2017):
   - Backbone + base 4-class head rows [0..3]: weighted strictly by w_k = n_k / sum(n_j).
   - NO arbitrary hardcoded 80/20 weighting!
2. FedRS Class-Presence-Weighted Masked Aggregation (Li & Zhan, KDD 2021):
   - Activated ONLY for dynamically expanded incremental class rows c >= 4 when some clients
     do not yet have samples of class c.
   - Row c is aggregated strictly across clients that observed class c, weighted by n_{k,c} / sum(n_{j,c}).
3. Federated Class Prototype Synchronization:
   - Merges tiny 128-dim class/variant centroids (0 B raw traffic) across clients and broadcasts
     them with Global Model v(t+1) so all clients immediately recognize newly learned attacks/variants
     as In-Distribution (eliminating false OOD flags on Client 2).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import threading
import time
from typing import Any, Callable, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from flwr.common import (
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from server.fl_control import AutoEventGate
from shared.config import BASE_NUM_CLASSES, DEFAULT_LEARNING_RATE, DEFAULT_LOCAL_EPOCHS
from shared.gat_model import (
    compute_weight_delta_metrics,
    create_botnet_gat,
    expand_ndarrays_head,
    get_model_ndarrays,
    get_state_dict_keys,
    infer_num_classes_from_ndarrays,
    load_base_4cls_model,
    set_model_ndarrays,
)
from shared.ood_engine import ClassPrototypeBank
from shared.schemas import ClientFLContribution, FLWeightUpdateEvent, utc_now_iso

logger = logging.getLogger("flower.strategy")


def encode_ndarrays_b64(ndarrays: list[np.ndarray]) -> str:
    """Serialize numpy parameter arrays into a compact base64 .npz payload for late-joiner sync."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **{f"p{i}": a for i, a in enumerate(ndarrays)})
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_ndarrays_b64(payload_b64: str) -> list[np.ndarray]:
    raw = base64.b64decode(payload_b64.encode("ascii"))
    with np.load(io.BytesIO(raw)) as data:
        return [data[f"p{i}"].copy() for i in range(len(data.files))]


class DynamicFedAvgStrategy(FedAvg):
    """Event-driven Multi-Round FedAvg + FedRS strategy supporting dynamic 4 -> 5 -> K expansion."""

    def __init__(
        self,
        control_gate: AutoEventGate,
        min_clients: int = 2,
        on_global_weights_updated: Callable[[list[np.ndarray], int], None] | None = None,
        on_session_aborted: Callable[[int | None, str], None] | None = None,
    ) -> None:
        base_model = load_base_4cls_model()
        init_ndarrays = get_model_ndarrays(base_model)
        self._state_keys = get_state_dict_keys(base_model)
        self._head_w_idx = self._state_keys.index("classifier.4.weight")
        self._head_b_idx = self._state_keys.index("classifier.4.bias")

        self.control_gate = control_gate
        self.schema_registry = control_gate.schema_registry
        self._min_clients = min_clients
        self._on_global_weights_updated = on_global_weights_updated
        self._on_session_aborted = on_session_aborted
        self._weights_lock = threading.RLock()

        # Committed / published global model & prototypes (served via /api/model/sync)
        self.latest_global_ndarrays: list[np.ndarray] = [a.copy() for a in init_ndarrays]
        self.global_prototypes: ClassPrototypeBank = ClassPrototypeBank()

        # Ephemeral per-session staging state (intermediate rounds R1..R(n-1) never publish)
        self._staging_ndarrays: list[np.ndarray] | None = None
        self._staging_prototypes: ClassPrototypeBank | None = None
        self._ready_to_broadcast_eval: bool = False
        self._parameters_dirty: bool = False
        self._active_round_cfg: dict[str, Any] = {}

        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=min_clients,
            min_evaluate_clients=min_clients,
            min_available_clients=min_clients,
            initial_parameters=ndarrays_to_parameters(init_ndarrays),
        )

    def get_latest_global_ndarrays(self) -> list[np.ndarray]:
        with self._weights_lock:
            return [a.copy() for a in self.latest_global_ndarrays]

    def get_training_ndarrays(self) -> list[np.ndarray]:
        """Return staging weights if a multi-round session is mid-flight, else published weights."""
        with self._weights_lock:
            src = self._staging_ndarrays if self._staging_ndarrays is not None else self.latest_global_ndarrays
            return [a.copy() for a in src]

    def get_global_prototypes(self) -> ClassPrototypeBank:
        with self._weights_lock:
            return self.global_prototypes.clone()

    def abort_active_session(self, reason: str = "session_aborted") -> None:
        """Discard uncommitted staging weights/prototypes and unconditionally release session lock."""
        with self._weights_lock:
            self._staging_ndarrays = None
            self._staging_prototypes = None
            self._ready_to_broadcast_eval = False
            self._parameters_dirty = True
            self._active_round_cfg = {}

        aborted_sid = self.control_gate.abort_session(reason=reason)
        if aborted_sid is not None and self._on_session_aborted is not None:
            try:
                self._on_session_aborted(aborted_sid, reason)
            except Exception:
                pass

    def merge_client_prototypes(self, client_bank: ClassPrototypeBank) -> ClassPrototypeBank:
        """Merge a client's aggregate class prototypes (0 B raw data) into the Global Prototype Bank."""
        with self._weights_lock:
            self.global_prototypes = ClassPrototypeBank.merge_federated(
                [self.global_prototypes, client_bank]
            )
            return self.global_prototypes.clone()

    def ensure_head_matches_schema(self) -> bool:
        """Expand global classifier head dynamically if Schema Registry registered new class(es)."""
        target_c = self.schema_registry.num_classes
        with self._weights_lock:
            cur_c = infer_num_classes_from_ndarrays(self.latest_global_ndarrays, self._state_keys)
            expanded = False
            if target_c > cur_c:
                self.latest_global_ndarrays = expand_ndarrays_head(
                    self.latest_global_ndarrays,
                    new_num_classes=target_c,
                    state_keys=self._state_keys,
                )
                self._parameters_dirty = True
                expanded = True
                logger.info(
                    "Expanded Global Model classifier head dynamically: %d -> %d classes (%s)",
                    cur_c,
                    target_c,
                    self.schema_registry.class_names,
                )
            if self._staging_ndarrays is not None:
                stg_c = infer_num_classes_from_ndarrays(self._staging_ndarrays, self._state_keys)
                if target_c > stg_c:
                    self._staging_ndarrays = expand_ndarrays_head(
                        self._staging_ndarrays,
                        new_num_classes=target_c,
                        state_keys=self._state_keys,
                    )
            if expanded and self._on_global_weights_updated is not None:
                try:
                    self._on_global_weights_updated(
                        [a.copy() for a in self.latest_global_ndarrays],
                        self.control_gate.model_version,
                    )
                except Exception:
                    pass
            return expanded

    def get_sync_bundle(self) -> dict[str, Any]:
        """Full sync payload for late-joining or reconnecting Edge Clients."""
        with self._weights_lock:
            schema = self.schema_registry.get_state()
            return {
                "model_version": self.control_gate.model_version,
                "schema_version": schema.schema_version,
                "class_names": schema.class_names,
                "num_classes": schema.num_classes,
                "prototypes": self.global_prototypes.to_list(),
                "weights_b64": encode_ndarrays_b64(self.latest_global_ndarrays),
            }

    def reset_to_base_model(self) -> None:
        """Reset Global Model, Schema Registry, and Prototypes back to genuine 4-Class Base v1."""
        fresh_model = load_base_4cls_model()
        fresh_nd = get_model_ndarrays(fresh_model)
        with self._weights_lock:
            self.latest_global_ndarrays = [a.copy() for a in fresh_nd]
            self.global_prototypes = ClassPrototypeBank()
            self._staging_ndarrays = None
            self._staging_prototypes = None
            self._ready_to_broadcast_eval = False
            self._active_round_cfg = {}
            self._parameters_dirty = True
        self.control_gate.reset()
        if self._on_global_weights_updated is not None:
            try:
                self._on_global_weights_updated(self.get_latest_global_ndarrays(), 1)
            except Exception:
                pass

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: ClientManager,
    ) -> list[tuple[ClientProxy, FitIns]]:
        """Pause until AutoEventGate releases a round, sync schema expansion, dispatch FitIns."""
        logger.info(
            "[Flower #%d] Waiting at DynamicFedAvg gate (connected gRPC clients: %d)...",
            server_round,
            client_manager.num_available(),
        )
        round_cfg = self.control_gate.wait_for_trigger()
        if round_cfg is None:
            logger.info("[Flower #%d] Shutdown received; aborting configure_fit.", server_round)
            return []

        try:
            wait_deadline = time.time() + 15.0
            while client_manager.num_available() < self._min_clients and time.time() < wait_deadline:
                time.sleep(0.2)

            available = client_manager.num_available()
            if available <= 0:
                logger.warning(
                    "[Flower #%d] No gRPC clients connected after timeout; aborting FL session.",
                    server_round,
                )
                self.abort_active_session("no_grpc_clients_available")
                return []

            sample_size = max(1, min(available, max(self._min_clients, available)))
            clients = client_manager.sample(num_clients=sample_size, min_num_clients=1)

            round_in_sess = int(round_cfg.get("round_in_session", 1))
            total_in_sess = int(round_cfg.get("total_rounds_in_session", 1))
            session_id = int(round_cfg.get("session_id", 1))

            self._active_round_cfg = round_cfg
            self.control_gate.current_round += 1
            display_round = self.control_gate.current_round

            # Ensure classifier head matches Global Schema Registry (handles dynamic 4->5->K)
            self.ensure_head_matches_schema()
            schema = self.schema_registry.get_state()

            with self._weights_lock:
                self._ready_to_broadcast_eval = False
                if round_in_sess == 1 or self._staging_ndarrays is None or self._parameters_dirty:
                    self._staging_ndarrays = [a.copy() for a in self.latest_global_ndarrays]
                    self._staging_prototypes = self.global_prototypes.clone()
                    self._parameters_dirty = False
                elif infer_num_classes_from_ndarrays(self._staging_ndarrays, self._state_keys) != schema.num_classes:
                    self._staging_ndarrays = expand_ndarrays_head(
                        self._staging_ndarrays,
                        new_num_classes=schema.num_classes,
                        state_keys=self._state_keys,
                    )
                parameters = ndarrays_to_parameters(self._staging_ndarrays)
                protos_json = json.dumps(
                    (self._staging_prototypes or self.global_prototypes).to_list()
                )

            self.control_gate.emit(
                {
                    "event_type": "fl_lifecycle",
                    "stage": "DISPATCHING_FIT",
                    "timestamp": utc_now_iso(),
                    "session_id": session_id,
                    "round_id": display_round,
                    "round_in_session": round_in_sess,
                    "total_rounds_in_session": total_in_sess,
                    "model_version": self.control_gate.model_version,
                    "schema_version": schema.schema_version,
                    "num_classes": schema.num_classes,
                    "num_clients": len(clients),
                    "trigger_mode": round_cfg.get("trigger_mode", "EVENT_DRIVEN_HITL"),
                    "triggered_by": round_cfg.get("triggered_by", "unknown"),
                    "message": (
                        f"[Session #{session_id} | Round {round_in_sess}/{total_in_sess}] "
                        f"Dispatching {'Staging' if round_in_sess > 1 else f'Global v{self.control_gate.model_version}'} "
                        f"weights ({schema.num_classes} classes) to {len(clients)} clients over gRPC..."
                    ),
                }
            )

            fit_config: dict[str, Scalar] = {
                "server_round": int(display_round),
                "session_id": session_id,
                "round_in_session": round_in_sess,
                "total_rounds_in_session": total_in_sess,
                "model_version": int(self.control_gate.model_version),
                "schema_version": int(schema.schema_version),
                "num_classes": int(schema.num_classes),
                "class_names_json": json.dumps(schema.class_names),
                "prototypes_json": protos_json,
                "local_epochs": int(round_cfg.get("local_epochs", DEFAULT_LOCAL_EPOCHS)),
                "learning_rate": float(round_cfg.get("learning_rate", DEFAULT_LEARNING_RATE)),
                "triggered_by": str(round_cfg.get("triggered_by", "soc_operator")),
                "trigger_mode": str(round_cfg.get("trigger_mode", "EVENT_DRIVEN_HITL")),
                "branch_mode": str(round_cfg.get("branch_mode", "DRIFT_EXISTING_CLASS")),
            }
            fit_ins = FitIns(parameters, fit_config)
            return [(client, fit_ins) for client in clients]
        except Exception as exc:
            logger.exception("[Flower #%d] configure_fit error: %s", server_round, exc)
            self.abort_active_session(f"configure_fit_error: {exc}")
            return []

    def _calibrate_classifier_ccvr(
        self,
        ndarrays: list[np.ndarray],
        proto_bank: ClassPrototypeBank,
        num_classes: int,
    ) -> list[np.ndarray]:
        """CCVR Virtual Prototype Classifier Calibration (Luo et al., NeurIPS 2021).

        When 2+ incremental classes (c >= 4) live on disjoint clients (0 B raw data shared),
        calibrates ONLY the classifier MLP on virtual Gaussian latent representations sampled
        from the aggregated 128-dim class prototypes, with an L2 anchor preserving base classes.
        """
        inc_classes = {
            e.class_id for e in proto_bank.entries if e.class_id >= BASE_NUM_CLASSES and e.class_id < num_classes
        }
        if len(inc_classes) < 2:
            return ndarrays

        valid_entries = [e for e in proto_bank.entries if 0 <= e.class_id < num_classes]
        if len(valid_entries) < 3:
            return ndarrays

        model = create_botnet_gat(num_classes=num_classes)
        set_model_ndarrays(model, ndarrays)
        model.eval()  # Keep dropout deterministic/off during virtual prototype calibration

        # Freeze entire GAT backbone; calibrate only classifier layers
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("classifier")

        # Anchor base classifier rows & hidden projection to FedAvg parameters to protect Base 0..3
        anchor_head_w = model.classifier[4].weight[:BASE_NUM_CLASSES].detach().clone()
        anchor_head_b = model.classifier[4].bias[:BASE_NUM_CLASSES].detach().clone()
        anchor_hid_w = model.classifier[0].weight.detach().clone()
        anchor_hid_b = model.classifier[0].bias.detach().clone()

        gen = torch.Generator().manual_seed(42 + num_classes)
        z_list: list[torch.Tensor] = []
        y_list: list[torch.Tensor] = []
        for entry in valid_entries:
            mu = torch.tensor(entry.centroid * float(entry.emb_norm), dtype=torch.float32)
            # Sample virtual latent cloud covering cross-domain / cross-seed variance
            sigma = min(0.55, max(0.18, float(entry.emb_std) * 0.9))
            n_virt = 36 if entry.class_id >= BASE_NUM_CLASSES else 20
            noise = torch.randn((n_virt, mu.numel()), generator=gen) * sigma
            z_list.append(mu.unsqueeze(0) + noise)
            y_list.append(torch.full((n_virt,), int(entry.class_id), dtype=torch.long))

        z_all = torch.cat(z_list, dim=0)
        y_all = torch.cat(y_list, dim=0)

        opt = torch.optim.Adam(
            [p for p in model.classifier.parameters() if p.requires_grad],
            lr=0.015,
        )
        criterion = nn.CrossEntropyLoss()

        for _ in range(60):
            opt.zero_grad()
            logits = model.classifier(z_all)
            ce = criterion(logits, y_all)
            reg_base = (
                torch.mean((model.classifier[4].weight[:BASE_NUM_CLASSES] - anchor_head_w) ** 2)
                + torch.mean((model.classifier[4].bias[:BASE_NUM_CLASSES] - anchor_head_b) ** 2)
                + 0.4 * torch.mean((model.classifier[0].weight - anchor_hid_w) ** 2)
                + 0.4 * torch.mean((model.classifier[0].bias - anchor_hid_b) ** 2)
            )
            loss = ce + 0.6 * reg_base
            loss.backward()
            opt.step()

        return get_model_ndarrays(model)

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[Union[tuple[ClientProxy, FitRes], BaseException]],
    ) -> tuple[Optional[Parameters], dict[str, Scalar]]:
        """True Sample-Weighted FedAvg (n_k / sum n_j) + FedRS Masked Aggregation.

        Intermediate rounds (R1..R(n-1)) update ONLY ephemeral staging weights/prototypes without
        bumping model_version. Only the final round commits & publishes Global Model v(t+1).
        Any gRPC failure/exception rolls back staging state and releases the session lock.
        """
        if not results or (failures and len(results) < self._min_clients):
            logger.warning(
                "[Flower #%d] Fit round failed (results=%d, failures=%d); rolling back staging session.",
                server_round,
                len(results),
                len(failures),
            )
            self.abort_active_session(
                f"fit_round_failed(results={len(results)},failures={len(failures)})"
            )
            return None, {}

        try:
            prev_global = self.get_training_ndarrays()
            schema = self.schema_registry.get_state()
            num_classes = infer_num_classes_from_ndarrays(prev_global, self._state_keys)

            parsed: list[dict[str, Any]] = []
            client_proto_banks: list[ClassPrototypeBank] = []

            for _, fit_res in results:
                nds = parameters_to_ndarrays(fit_res.parameters)
                # Align head shape defensively if any client returned fewer classes
                if infer_num_classes_from_ndarrays(nds, self._state_keys) < num_classes:
                    nds = expand_ndarrays_head(nds, num_classes, self._state_keys)

                m = fit_res.metrics or {}
                try:
                    present_classes = [int(c) for c in json.loads(str(m.get("present_classes_json", "[]")))]
                except Exception:
                    present_classes = list(range(BASE_NUM_CLASSES))
                try:
                    class_counts = {
                        int(k): int(v) for k, v in json.loads(str(m.get("class_counts_json", "{}"))) .items()
                    }
                except Exception:
                    class_counts = {}
                try:
                    raw_protos = json.loads(str(m.get("local_prototypes_json", "[]")))
                    if raw_protos:
                        client_proto_banks.append(ClassPrototypeBank.from_list(raw_protos))
                except Exception:
                    pass

                delta_info = compute_weight_delta_metrics(prev_global, nds, self._state_keys)
                parsed.append(
                    {
                        "ndarrays": nds,
                        "num_examples": max(1, int(fit_res.num_examples)),
                        "client_id": str(m.get("client_id", "unknown")),
                        "domain": str(m.get("domain", "unknown")),
                        "present_classes": sorted(set(present_classes)),
                        "class_counts": class_counts,
                        "new_samples": int(m.get("new_samples", 0)),
                        "replay_samples": int(m.get("replay_samples", fit_res.num_examples)),
                        "local_loss": float(m.get("local_loss", 0.0)),
                        "local_epochs": int(m.get("local_epochs", 1)),
                        "delta_l2": float(delta_info["global_delta_l2"]),
                        "incremental_delta_l2": float(delta_info["incremental_head_delta_l2"]),
                        "payload_kb": float(delta_info["payload_kb"]),
                    }
                )

            # 1. Standard Sample-Weighted FedAvg weights: w_k = n_k / sum(n_j)
            total_examples = sum(c["num_examples"] for c in parsed)
            for c in parsed:
                c["w_fedavg"] = c["num_examples"] / float(max(1, total_examples))
                c["inc_weights"] = {}

            # 2. FedRS Class-Presence weights for incremental rows c >= BASE_NUM_CLASSES
            inc_class_weights: dict[int, dict[int, float]] = {}
            for cls_id in range(BASE_NUM_CLASSES, num_classes):
                holders = [
                    (idx, c)
                    for idx, c in enumerate(parsed)
                    if cls_id in c["present_classes"] and c["class_counts"].get(cls_id, 0) > 0
                ]
                if holders:
                    total_c = sum(c["class_counts"].get(cls_id, 1) for _, c in holders)
                    inc_class_weights[cls_id] = {}
                    for idx, c in holders:
                        w_c = c["class_counts"].get(cls_id, 1) / float(max(1, total_c))
                        inc_class_weights[cls_id][idx] = w_c
                        cls_label = (
                            schema.class_names[cls_id]
                            if cls_id < len(schema.class_names)
                            else f"class_{cls_id}"
                        )
                        c["inc_weights"][cls_label] = round(w_c, 3)

            # 3. Layer-by-layer Aggregation
            num_layers = len(prev_global)
            aggregated: list[np.ndarray] = []
            for layer_idx in range(num_layers):
                if layer_idx in (self._head_w_idx, self._head_b_idx):
                    merged = np.zeros_like(prev_global[layer_idx], dtype=np.float64)
                    # Base 4 classes [0..3]: pure sample-weighted FedAvg across ALL clients
                    for c in parsed:
                        merged[:BASE_NUM_CLASSES] += (
                            c["w_fedavg"] * c["ndarrays"][layer_idx][:BASE_NUM_CLASSES].astype(np.float64)
                        )
                    # Incremental classes [4..K-1]: FedRS Class-Presence Masked Aggregation
                    for cls_id in range(BASE_NUM_CLASSES, num_classes):
                        holders_map = inc_class_weights.get(cls_id, {})
                        if holders_map:
                            for idx, w_c in holders_map.items():
                                merged[cls_id] += (
                                    w_c * parsed[idx]["ndarrays"][layer_idx][cls_id].astype(np.float64)
                                )
                        else:
                            merged[cls_id] = prev_global[layer_idx][cls_id].astype(np.float64)
                    aggregated.append(merged.astype(prev_global[layer_idx].dtype))
                else:
                    merged = np.zeros_like(prev_global[layer_idx], dtype=np.float64)
                    for c in parsed:
                        merged += c["w_fedavg"] * c["ndarrays"][layer_idx].astype(np.float64)
                    aggregated.append(merged.astype(prev_global[layer_idx].dtype))

            # Merge client prototypes into staging bank (never touches published bank until final round)
            with self._weights_lock:
                working_protos = (
                    self._staging_prototypes.clone()
                    if self._staging_prototypes is not None
                    else self.global_prototypes.clone()
                )
                if client_proto_banks:
                    round_merged = ClassPrototypeBank.merge_federated(client_proto_banks)
                    for entry in round_merged.entries:
                        working_protos.upsert(entry)
                self._staging_prototypes = working_protos.clone()
                proto_snapshot = working_protos.clone()

            # CCVR Virtual Prototype Calibration (0 B raw data) when >= 2 incremental classes coexist
            if num_classes > BASE_NUM_CLASSES and proto_snapshot.entries:
                aggregated = self._calibrate_classifier_ccvr(
                    aggregated, proto_snapshot, num_classes=num_classes
                )

            global_delta = compute_weight_delta_metrics(prev_global, aggregated, self._state_keys)

            display_round = max(1, self.control_gate.current_round)
            session_id = int(self._active_round_cfg.get("session_id", 1))
            round_in_sess = int(self._active_round_cfg.get("round_in_session", 1))
            total_in_sess = int(self._active_round_cfg.get("total_rounds_in_session", 1))
            is_final_round = round_in_sess >= total_in_sess

            if is_final_round:
                # Commit staging -> published global weights + prototypes & increment version ONCE per session
                with self._weights_lock:
                    self.latest_global_ndarrays = [a.copy() for a in aggregated]
                    self.global_prototypes = proto_snapshot.clone()
                    self._staging_ndarrays = None
                    self._staging_prototypes = None
                    self._parameters_dirty = False
                    self.control_gate.model_version += 1
                    published_version = self.control_gate.model_version
                    self._ready_to_broadcast_eval = True

                if self._on_global_weights_updated is not None:
                    try:
                        self._on_global_weights_updated(
                            self.get_latest_global_ndarrays(), published_version
                        )
                    except Exception:
                        pass
            else:
                # Intermediate round: keep inside staging only; do NOT bump model_version or broadcast
                with self._weights_lock:
                    self._staging_ndarrays = [a.copy() for a in aggregated]
                    self._ready_to_broadcast_eval = False
                    published_version = self.control_gate.model_version

            contributions = [
                ClientFLContribution(
                    client_id=c["client_id"],
                    domain=c["domain"],
                    present_classes=c["present_classes"],
                    new_samples=c["new_samples"],
                    replay_samples=c["replay_samples"],
                    total_examples=c["num_examples"],
                    local_loss=round(c["local_loss"], 4),
                    local_epochs=c["local_epochs"],
                    weight_delta_l2=round(c["delta_l2"], 4),
                    incremental_delta_l2=round(c["incremental_delta_l2"], 4),
                    payload_kb=c["payload_kb"],
                    agg_weight_fedavg=round(c["w_fedavg"], 3),
                    incremental_class_weights=dict(c["inc_weights"]),
                )
                for c in parsed
            ]

            branch_mode = str(self._active_round_cfg.get("branch_mode", "DRIFT_EXISTING_CLASS"))
            strategy_name = (
                "FedAvg (n_k/N) + FedRS Masked Head"
                if num_classes > BASE_NUM_CLASSES
                else "Standard FedAvg (n_k/N)"
            )

            update_evt = FLWeightUpdateEvent(
                session_id=session_id,
                round_id=display_round,
                round_in_session=round_in_sess,
                total_rounds_in_session=total_in_sess,
                trigger_mode=str(self._active_round_cfg.get("trigger_mode", "EVENT_DRIVEN_HITL")),
                triggered_by=str(self._active_round_cfg.get("triggered_by", "soc_operator")),
                branch_mode=branch_mode,
                new_model_version=published_version,
                is_published=is_final_round,
                schema_version=schema.schema_version,
                class_names=schema.class_names,
                strategy=strategy_name,
                global_weight_delta_l2=round(float(global_delta["global_delta_l2"]), 4),
                incremental_head_delta_l2=round(float(global_delta["incremental_head_delta_l2"]), 4),
                layer_deltas=dict(global_delta["layer_deltas"]),  # type: ignore[arg-type]
                total_weight_payload_kb=round(sum(c["payload_kb"] for c in parsed), 2),
                raw_data_uploaded_bytes=0,
                clients=contributions,
            )
            evt_dict = update_evt.model_dump()
            self.control_gate.mark_round_completed(evt_dict)
            self.control_gate.emit(evt_dict)

            return ndarrays_to_parameters(aggregated), {
                "new_model_version": published_version,
                "is_published": is_final_round,
                "num_classes": num_classes,
                "global_weight_delta_l2": float(global_delta["global_delta_l2"]),
                "incremental_head_delta_l2": float(global_delta["incremental_head_delta_l2"]),
            }
        except Exception as exc:
            logger.exception("[Flower #%d] aggregate_fit error: %s", server_round, exc)
            self.abort_active_session(f"aggregate_fit_error: {exc}")
            return None, {}

    def configure_evaluate(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: ClientManager,
    ) -> list[tuple[ClientProxy, EvaluateIns]]:
        """Push committed Global Model v(t+1) + Schema + Prototypes ONLY after final round completes."""
        with self._weights_lock:
            ready = self._ready_to_broadcast_eval
            self._ready_to_broadcast_eval = False
            if not ready:
                return []
            published_params = ndarrays_to_parameters(self.latest_global_ndarrays)
            protos_json = json.dumps(self.global_prototypes.to_list())
            proto_cnt = len(self.global_prototypes.entries)

        session_id = int(self._active_round_cfg.get("session_id", 1))
        try:
            available = client_manager.num_available()
            if available == 0:
                self.control_gate.complete_session(session_id=session_id)
                return []
            clients = client_manager.sample(num_clients=available, min_num_clients=1)
            schema = self.schema_registry.get_state()

            display_round = max(1, self.control_gate.current_round)
            round_in_sess = int(self._active_round_cfg.get("round_in_session", 1))
            total_in_sess = int(self._active_round_cfg.get("total_rounds_in_session", 1))

            eval_cfg: dict[str, Scalar] = {
                "server_round": int(display_round),
                "session_id": session_id,
                "round_in_session": round_in_sess,
                "total_rounds_in_session": total_in_sess,
                "new_model_version": int(self.control_gate.model_version),
                "schema_version": int(schema.schema_version),
                "num_classes": int(schema.num_classes),
                "class_names_json": json.dumps(schema.class_names),
                "prototypes_json": protos_json,
            }
            eval_ins = EvaluateIns(published_params, eval_cfg)
            self.control_gate.emit(
                {
                    "event_type": "fl_lifecycle",
                    "stage": "BROADCASTING_GLOBAL_MODEL",
                    "timestamp": utc_now_iso(),
                    "session_id": session_id,
                    "round_id": display_round,
                    "round_in_session": round_in_sess,
                    "total_rounds_in_session": total_in_sess,
                    "new_model_version": self.control_gate.model_version,
                    "num_classes": schema.num_classes,
                    "num_clients": len(clients),
                    "message": (
                        f"[Session #{session_id} | Round {round_in_sess}/{total_in_sess}] "
                        f"Publishing Global Model v{self.control_gate.model_version} "
                        f"({schema.num_classes} classes + {proto_cnt} prototypes) "
                        f"to {len(clients)} Edge Clients for atomic hot-reload!"
                    ),
                }
            )
            return [(client, eval_ins) for client in clients]
        except Exception as exc:
            logger.exception("[Flower #%d] configure_evaluate error: %s", server_round, exc)
            self.control_gate.complete_session(session_id=session_id)
            return []

    def aggregate_evaluate(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, EvaluateRes]],
        failures: list[Union[tuple[ClientProxy, EvaluateRes], BaseException]],
    ) -> tuple[Optional[float], dict[str, Scalar]]:
        """Collect post-hot-reload accuracy and always release session lock in finally."""
        display_round = max(1, self.control_gate.current_round)
        session_id = int(self._active_round_cfg.get("session_id", 1))
        round_in_sess = int(self._active_round_cfg.get("round_in_session", 1))
        total_in_sess = int(self._active_round_cfg.get("total_rounds_in_session", 1))
        session_done = round_in_sess >= total_in_sess

        try:
            if not results:
                return None, {}

            acc_base_list: list[float] = []
            acc_new_list: list[float] = []
            losses: list[float] = []
            client_evals: list[dict[str, Any]] = []

            for _, eval_res in results:
                losses.append(float(eval_res.loss))
                m = eval_res.metrics or {}
                ab = m.get("eval_acc_base")
                an = m.get("eval_acc_new")
                if ab is not None:
                    acc_base_list.append(float(ab))
                if an is not None and float(an) >= 0.0:
                    acc_new_list.append(float(an))
                client_evals.append(
                    {
                        "client_id": str(m.get("client_id", "unknown")),
                        "model_version": int(m.get("model_version", self.control_gate.model_version)),
                        "eval_acc_base": float(ab) if ab is not None else None,
                        "eval_acc_new": float(an) if an is not None and float(an) >= 0 else None,
                    }
                )

            mean_loss = float(np.mean(losses)) if losses else 0.0
            mean_base = float(np.mean(acc_base_list)) if acc_base_list else None
            mean_new = float(np.mean(acc_new_list)) if acc_new_list else None
            self.control_gate.update_last_round_eval(mean_base, mean_new)

            self.control_gate.emit(
                {
                    "event_type": "fl_round_evaluated",
                    "timestamp": utc_now_iso(),
                    "session_id": session_id,
                    "round_id": display_round,
                    "round_in_session": round_in_sess,
                    "total_rounds_in_session": total_in_sess,
                    "session_completed": session_done,
                    "model_version": self.control_gate.model_version,
                    "global_eval_acc_base": round(mean_base, 2) if mean_base is not None else None,
                    "global_eval_acc_new": round(mean_new, 2) if mean_new is not None else None,
                    "clients": client_evals,
                    "message": (
                        f"[Session #{session_id} | Round {round_in_sess}/{total_in_sess}] "
                        f"Hot-reloaded Global Model v{self.control_gate.model_version} | "
                        f"Base Acc: {mean_base:.1f}%"
                        + (f" | New/Variant Acc: {mean_new:.1f}%" if mean_new is not None else "")
                        if mean_base is not None
                        else f"[Round {display_round}] Hot-reloaded Global Model v{self.control_gate.model_version}"
                    ),
                }
            )
            return mean_loss, {
                "global_eval_acc_base": mean_base if mean_base is not None else -1.0,
                "global_eval_acc_new": mean_new if mean_new is not None else -1.0,
            }
        finally:
            if session_done:
                self.control_gate.complete_session(session_id=session_id)


# Backward-compatible alias
AutoEventFedAvg = DynamicFedAvgStrategy
