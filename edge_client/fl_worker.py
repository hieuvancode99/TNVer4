"""Thread 2: Flower NumPyClient with Dynamic K->K+1 Head, FedRS Masked Softmax, Replay & Prototype Sync."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from edge_client.model_store import ThreadSafeModelStore
from edge_client.replay_buffer import ExperienceReplayBuffer
from shared.config import BASE_NUM_CLASSES, DEFAULT_LEARNING_RATE, DEFAULT_LOCAL_EPOCHS
from shared.gat_model import (
    compute_weight_delta_metrics,
    create_botnet_gat,
    get_model_ndarrays,
    infer_num_classes_from_ndarrays,
    set_model_ndarrays,
)
from shared.ood_engine import ClassPrototypeBank, compute_prototypes_from_graphs
from shared.schemas import utc_now_iso

logger = logging.getLogger("edge.fl_worker")


class IoTGATFlowerClient(fl.client.NumPyClient):
    """Flower NumPyClient running on Thread 2 — never blocks Thread 1 live defense."""

    def __init__(
        self,
        client_id: str,
        domain: str,
        model_store: ThreadSafeModelStore,
        replay_buffer: ExperienceReplayBuffer,
        on_fl_event: Callable[[dict[str, Any]], None] | None = None,
        on_session_started: Callable[[int], None] | None = None,
        on_session_completed: Callable[[], Any] | None = None,
        on_session_aborted: Callable[[int | None], None] | None = None,
    ) -> None:
        self.client_id = client_id
        self.domain = domain
        self.model_store = model_store
        self.replay_buffer = replay_buffer
        self._on_fl_event = on_fl_event
        self._on_session_started = on_session_started
        self._on_session_completed = on_session_completed
        self._on_session_aborted = on_session_aborted

        self.fl_state: str = "IDLE"
        self._active_session_id: int | None = None
        self.raw_data_sent_bytes: int = 0
        self.total_weight_kb_sent: float = 0.0
        self.last_train_history: list[dict[str, Any]] = []
        self.round_logs: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.fl_state = "IDLE"
        self._active_session_id = None
        self.raw_data_sent_bytes = 0
        self.total_weight_kb_sent = 0.0
        self.last_train_history.clear()
        self.round_logs.clear()

    def abort_session(self, session_id: int | None = None, reason: str = "session_aborted") -> int:
        """Roll back local frozen snapshot on session failure/timeout so samples stay untrained."""
        preserved = self.replay_buffer.rollback_session_snapshot(session_id=session_id)
        if session_id is None or self._active_session_id == session_id:
            self._active_session_id = None
        self.fl_state = "IDLE"
        if self._on_session_aborted is not None:
            try:
                self._on_session_aborted(session_id)
            except Exception:
                pass
        evt = {
            "event_type": "fl_client_step",
            "timestamp": utc_now_iso(),
            "client_id": self.client_id,
            "session_id": session_id,
            "stage": "IDLE",
            "message": (
                f"[SESSION ABORTED] Phiên #{session_id or '?'} rollback ({reason}) — "
                f"đã giữ nguyên {preserved} mẫu chưa train để thử lại."
            ),
        }
        self.round_logs.insert(0, evt)
        self._emit(evt)
        return preserved

    def _emit(self, payload: dict[str, Any]) -> None:
        if self._on_fl_event is not None:
            try:
                self._on_fl_event(payload)
            except Exception:
                pass

    def get_parameters(self, config: dict[str, Any]) -> list[np.ndarray]:
        return self.model_store.get_parameters()

    def fit(
        self,
        parameters: list[np.ndarray],
        config: dict[str, Any],
    ) -> tuple[list[np.ndarray], int, dict[str, Any]]:
        server_round = int(config.get("server_round", 1))
        session_id = int(config.get("session_id", 1))
        round_in_sess = int(config.get("round_in_session", 1))
        total_in_sess = int(config.get("total_rounds_in_session", 1))
        local_epochs = int(config.get("local_epochs", DEFAULT_LOCAL_EPOCHS))
        lr = float(config.get("learning_rate", DEFAULT_LEARNING_RATE))
        num_classes = int(
            config.get("num_classes", infer_num_classes_from_ndarrays(parameters))
        )

        # On Round 1 of a session, lock auto-collection & freeze exact sample-ID snapshot for R1..Rn
        if round_in_sess == 1 or self._active_session_id != session_id:
            self._active_session_id = session_id
            if self._on_session_started is not None:
                try:
                    self._on_session_started(session_id)
                except Exception:
                    pass
            self.replay_buffer.freeze_session_snapshot(session_id)

        self.fl_state = "RECEIVING_GLOBAL"
        self._emit(
            {
                "event_type": "fl_client_step",
                "timestamp": utc_now_iso(),
                "client_id": self.client_id,
                "session_id": session_id,
                "round_id": server_round,
                "round_in_session": round_in_sess,
                "total_rounds_in_session": total_in_sess,
                "stage": "RECEIVING_GLOBAL",
                "message": (
                    f"[Session #{session_id} R{round_in_sess}/{total_in_sess}] "
                    f"Received {'Staging' if round_in_sess > 1 else 'Global'} weights "
                    f"({num_classes} classes) via gRPC. Building off-lock shadow model..."
                ),
            }
        )

        try:
            # Build clean shadow model matching Server's dynamic num_classes completely OFF-LOCK
            shadow_model = create_botnet_gat(num_classes=num_classes)
            set_model_ndarrays(shadow_model, parameters)
            shadow_model.train()

            (
                train_graphs,
                new_count,
                replay_count,
                present_classes,
                class_counts,
            ) = self.replay_buffer.build_training_batch(session_id=session_id)

            # FedRS Frozen-Anchor setup:
            # - Missing incremental head rows (c >= 4 absent on this client) are kept FROZEN (zero-grad +
            #   exact weight restore + Server FedRS masked aggregation) so they never suffer false-negative
            #   updates.
            # - When this client trains a NEW incremental class (e.g., Slowloris cls=5) while another
            #   incremental class already exists (e.g., BruteForce cls=4), keeping the frozen anchor logit
            #   in the softmax denominator lets the backbone & new row explicitly push Slowloris embeddings
            #   away from BruteForce's hyperplane WITHOUT modifying BruteForce's head row or sharing raw data!
            active_cols = list(range(min(BASE_NUM_CLASSES, num_classes))) + [
                c for c in range(BASE_NUM_CLASSES, num_classes) if c in present_classes
            ]
            missing_inc_cols = [
                c for c in range(BASE_NUM_CLASSES, num_classes) if c not in present_classes
            ]
            has_local_inc = any(c >= BASE_NUM_CLASSES for c in present_classes)
            use_fedrs_mask = len(missing_inc_cols) > 0
            # Replay-only clients (no local incremental class) use pure Restricted Softmax;
            # Clients holding an incremental class use Frozen-Anchor Full Softmax for inter-class separation.
            use_restricted_softmax = use_fedrs_mask and (not has_local_inc)
            col_remap = {orig_c: idx for idx, orig_c in enumerate(active_cols)}
            active_cols_tensor = torch.tensor(active_cols, dtype=torch.long)

            # Snapshot frozen incremental rows to protect them from AdamW weight decay / momentum drift
            frozen_head_w = shadow_model.classifier[4].weight.detach().clone()
            frozen_head_b = shadow_model.classifier[4].bias.detach().clone()

            # Clients with new confirmed data train full local_epochs; replay-only anchor clients keep gentle epochs
            effective_epochs = local_epochs if new_count > 0 else max(1, min(2, local_epochs))

            loader = DataLoader(train_graphs, batch_size=16, shuffle=True)

            # Differential LR: keep GAT backbone gentle & aligned across disjoint clients (prevents
            # backbone client-drift so Server CCVR prototypes remain in the exact shared latent space),
            # while training the classifier head briskly.
            backbone_params = [
                p for name, p in shadow_model.named_parameters() if not name.startswith("classifier")
            ]
            head_params = [
                p for name, p in shadow_model.named_parameters() if name.startswith("classifier")
            ]
            backbone_lr_mult = 0.15 if (use_fedrs_mask and has_local_inc) else 0.25
            optimizer = torch.optim.AdamW(
                [
                    {"params": backbone_params, "lr": lr * backbone_lr_mult},
                    {"params": head_params, "lr": lr * 1.8},
                ],
                weight_decay=1e-4,
            )
            criterion = nn.CrossEntropyLoss()

            self.fl_state = "LOCAL_TRAINING"
            epoch_history: list[dict[str, Any]] = []
            last_loss = 0.0
            mode_label = (
                f"FedRS Frozen-Anchor ({len(active_cols)}/{num_classes} cls)"
                if (use_fedrs_mask and has_local_inc)
                else f"FedRS Masked ({len(active_cols)}/{num_classes} cls)"
                if use_fedrs_mask
                else f"Full {num_classes}-Class + Replay"
            )

            for ep in range(1, effective_epochs + 1):
                total_loss = 0.0
                correct = 0
                total = 0

                for batch in loader:
                    optimizer.zero_grad()
                    out = shadow_model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                    if use_restricted_softmax:
                        # Pure FedRS Restricted Softmax for replay-only clients
                        masked_out = out[:, active_cols_tensor]
                        mapped_y = torch.tensor(
                            [col_remap[int(v)] for v in batch.y.tolist()], dtype=torch.long
                        )
                        loss = criterion(masked_out, mapped_y)
                        preds = masked_out.argmax(dim=-1)
                        correct += int((preds == mapped_y).sum().item())
                    else:
                        # Full Softmax (with frozen missing incremental head rows if any)
                        loss = criterion(out, batch.y)
                        preds = out.argmax(dim=-1)
                        correct += int((preds == batch.y).sum().item())

                    loss.backward()
                    if use_fedrs_mask:
                        # Explicitly zero gradients on unseen incremental classifier rows
                        for m_col in missing_inc_cols:
                            if shadow_model.classifier[4].weight.grad is not None:
                                shadow_model.classifier[4].weight.grad[m_col].zero_()
                            if shadow_model.classifier[4].bias.grad is not None:
                                shadow_model.classifier[4].bias.grad[m_col].zero_()

                    optimizer.step()
                    if use_fedrs_mask:
                        # Keep unseen incremental head rows bit-for-bit frozen against AdamW decay
                        with torch.no_grad():
                            for m_col in missing_inc_cols:
                                shadow_model.classifier[4].weight[m_col].copy_(frozen_head_w[m_col])
                                shadow_model.classifier[4].bias[m_col].copy_(frozen_head_b[m_col])
                    total_loss += float(loss.item()) * batch.num_graphs
                    total += int(batch.num_graphs)

                ep_loss = total_loss / max(1, total)
                ep_acc = (correct / max(1, total)) * 100.0
                last_loss = ep_loss
                ep_record = {
                    "session_id": session_id,
                    "round_id": server_round,
                    "round_in_session": round_in_sess,
                    "epoch": ep,
                    "total_epochs": effective_epochs,
                    "loss": round(ep_loss, 4),
                    "acc": round(ep_acc, 2),
                    "mode": mode_label,
                }
                epoch_history.append(ep_record)
                self._emit(
                    {
                        "event_type": "fl_local_epoch",
                        "timestamp": utc_now_iso(),
                        "client_id": self.client_id,
                        **ep_record,
                    }
                )

            self.last_train_history = epoch_history
            trained_ndarrays = get_model_ndarrays(shadow_model)
            delta_info = compute_weight_delta_metrics(parameters, trained_ndarrays)
            payload_kb = float(delta_info["payload_kb"])
            self.total_weight_kb_sent = round(self.total_weight_kb_sent + payload_kb, 2)

            # Compute OOD prototypes STRICTLY on unique, un-duplicated original graphs from the frozen snapshot!
            local_proto_bank = compute_prototypes_from_graphs(
                shadow_model,
                self.replay_buffer.get_prototype_buckets(session_id=session_id),
            )
            # Do NOT mark samples trained here: wait until R3/3 hot-reload confirms published v(t+1) in evaluate()!
        except Exception as exc:
            logger.exception("[%s] Local fit failed on S%d R%d: %s", self.client_id, session_id, round_in_sess, exc)
            self.abort_session(session_id=session_id, reason=f"local_fit_error: {exc}")
            raise

        self.fl_state = "UPLOADING_WEIGHTS"
        summary = {
            "event_type": "fl_client_step",
            "timestamp": utc_now_iso(),
            "client_id": self.client_id,
            "session_id": session_id,
            "round_id": server_round,
            "round_in_session": round_in_sess,
            "total_rounds_in_session": total_in_sess,
            "stage": "UPLOADING_WEIGHTS",
            "new_samples": new_count,
            "replay_samples": replay_count,
            "present_classes": present_classes,
            "local_loss": round(last_loss, 4),
            "weight_delta_l2": round(float(delta_info["global_delta_l2"]), 4),
            "incremental_delta_l2": round(float(delta_info["incremental_head_delta_l2"]), 4),
            "payload_kb": payload_kb,
            "raw_data_sent_bytes": 0,
            "message": (
                f"[Session #{session_id} R{round_in_sess}/{total_in_sess}] "
                f"Uploading ONLY weights ({payload_kb} KB, ||ΔW||₂={delta_info['global_delta_l2']:.3f}) "
                f"+ {len(local_proto_bank.entries)} prototypes via gRPC. Raw traffic uploaded: 0 B."
            ),
        }
        self.round_logs.insert(0, summary)
        self._emit(summary)

        return (
            trained_ndarrays,
            len(train_graphs),
            {
                "client_id": self.client_id,
                "domain": self.domain,
                "new_samples": int(new_count),
                "replay_samples": int(replay_count),
                "local_loss": float(last_loss),
                "local_epochs": int(effective_epochs),
                "present_classes_json": json.dumps(present_classes),
                "class_counts_json": json.dumps({str(k): int(v) for k, v in class_counts.items()}),
                "local_prototypes_json": json.dumps(local_proto_bank.to_list()),
            },
        )

    def evaluate(
        self,
        parameters: list[np.ndarray],
        config: dict[str, Any],
    ) -> tuple[float, int, dict[str, Any]]:
        """Receive aggregated Global Model v(t+1) + Schema + Prototypes and Atomic Hot-Reload (<1ms)."""
        server_round = int(config.get("server_round", 1))
        session_id = int(config.get("session_id", 1))
        round_in_sess = int(config.get("round_in_session", 1))
        total_in_sess = int(config.get("total_rounds_in_session", 1))
        new_ver_hint = int(config.get("new_model_version", self.model_store.version + 1))
        schema_ver = int(config.get("schema_version", self.model_store.schema_version))

        class_names: list[str] | None = None
        if "class_names_json" in config:
            try:
                class_names = json.loads(str(config["class_names_json"]))
            except Exception:
                class_names = None

        proto_bank: ClassPrototypeBank | None = None
        if "prototypes_json" in config:
            try:
                raw_p = json.loads(str(config["prototypes_json"]))
                if raw_p:
                    proto_bank = ClassPrototypeBank.from_list(raw_p)
            except Exception:
                proto_bank = None

        # 1. ATOMIC HOT-RELOAD (<1ms single-lock swap of GAT weights + Schema + OOD Prototypes/Radii)
        active_ver, delta_info = self.model_store.commit_global_weights(
            parameters,
            new_version=new_ver_hint,
            class_names=class_names,
            schema_version=schema_ver,
            prototype_bank=proto_bank,
        )

        # 2. ONLY after published v(t+1) is committed atomically: mark frozen sample IDs trained
        #    and run batched pending_ood pruning against the newly swapped model + prototypes!
        if round_in_sess >= total_in_sess:
            self.replay_buffer.commit_session_snapshot(session_id=session_id)
            self._active_session_id = None
            if self._on_session_completed is not None:
                try:
                    self._on_session_completed()
                except Exception:
                    pass

        # Evaluate post-hot-reload accuracy on local base test set & local confirmed new/variant buffer
        model, _, _, active_names, _ = self.model_store.get_inference_snapshot()
        base_eval, new_eval = self.replay_buffer.get_eval_sets(max_base=48)

        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        base_correct = 0
        with torch.no_grad():
            for g in base_eval:
                b = torch.zeros(g.num_nodes, dtype=torch.long)
                out = model(g.x, g.edge_index, edge_attr=g.edge_attr, batch=b)
                total_loss += float(criterion(out, g.y).item())
                base_correct += int(out.argmax(dim=-1).item() == int(g.y.item()))

            new_correct = 0
            for g in new_eval:
                b = torch.zeros(g.num_nodes, dtype=torch.long)
                out = model(g.x, g.edge_index, edge_attr=g.edge_attr, batch=b)
                new_correct += int(out.argmax(dim=-1).item() == int(g.y.item()))

        acc_base = (base_correct / max(1, len(base_eval))) * 100.0
        acc_new = (new_correct / len(new_eval)) * 100.0 if new_eval else -1.0
        mean_loss = total_loss / max(1, len(base_eval))

        self.fl_state = "HOT_RELOADED"
        hot_evt = {
            "event_type": "fl_client_step",
            "timestamp": utc_now_iso(),
            "client_id": self.client_id,
            "session_id": session_id,
            "round_id": server_round,
            "round_in_session": round_in_sess,
            "total_rounds_in_session": total_in_sess,
            "stage": "HOT_RELOADED",
            "model_version": active_ver,
            "schema_version": schema_ver,
            "num_classes": len(active_names),
            "swap_latency_ms": self.model_store.last_swap_ms,
            "eval_acc_base": round(acc_base, 2),
            "eval_acc_new": round(acc_new, 2) if acc_new >= 0 else None,
            "incremental_delta_l2": round(float(delta_info["incremental_head_delta_l2"]), 4),
            "message": (
                f"[Session #{session_id} R{round_in_sess}/{total_in_sess}] "
                f"Atomic Hot-Reloaded Global Model v{active_ver} ({len(active_names)} cls) "
                f"in {self.model_store.last_swap_ms}ms! (Base Acc: {acc_base:.1f}%)"
            ),
        }
        self.round_logs.insert(0, hot_evt)
        self._emit(hot_evt)

        return (
            float(mean_loss),
            len(base_eval),
            {
                "client_id": self.client_id,
                "model_version": active_ver,
                "eval_acc_base": round(acc_base, 2),
                "eval_acc_new": round(acc_new, 2),
            },
        )


def start_flower_client_loop(
    server_grpc_addr: str,
    fl_client: IoTGATFlowerClient,
    stop_event: threading.Event,
) -> threading.Thread:
    """Launch Thread 2 with automatic gRPC reconnect backoff."""

    def _runner() -> None:
        while not stop_event.is_set():
            try:
                logger.info(
                    "[%s] Connecting Flower gRPC client to %s...",
                    fl_client.client_id,
                    server_grpc_addr,
                )
                fl.client.start_client(
                    server_address=server_grpc_addr,
                    client=fl_client.to_client(),
                    grpc_max_message_length=64 * 1024 * 1024,
                )
            except Exception as exc:
                logger.warning(
                    "[%s] Flower gRPC disconnected (%s); retrying in 3s...",
                    fl_client.client_id,
                    exc,
                )
            if not stop_event.is_set():
                time.sleep(3.0)

    t = threading.Thread(
        target=_runner,
        name=f"FlowerClient-{fl_client.client_id}",
        daemon=True,
    )
    t.start()
    return t
