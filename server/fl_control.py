"""Thread-safe Global Schema Registry & Multi-Round Event Gate for Federated Learning."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from shared.config import (
    AUTO_FL_COOLDOWN_SEC,
    BASE_CLASS_NAMES,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LOCAL_EPOCHS,
    DEFAULT_ROUNDS_PER_SESSION,
)
from shared.schemas import (
    AutoFLSignalRequest,
    ManualFLTriggerRequest,
    SchemaRegistryState,
    utc_now_iso,
)


class GlobalSchemaRegistry:
    """Single source of truth for dynamic class labels (4 -> 5 -> K) preventing class_id collision."""

    def __init__(self, initial_classes: list[str] | None = None) -> None:
        self._lock = threading.RLock()
        self._class_names: list[str] = list(
            initial_classes if initial_classes is not None else BASE_CLASS_NAMES
        )
        self._schema_version: int = 1

    @property
    def num_classes(self) -> int:
        with self._lock:
            return len(self._class_names)

    @property
    def schema_version(self) -> int:
        with self._lock:
            return self._schema_version

    @property
    def class_names(self) -> list[str]:
        with self._lock:
            return list(self._class_names)

    def get_state(self) -> SchemaRegistryState:
        with self._lock:
            return SchemaRegistryState(
                schema_version=self._schema_version,
                class_names=list(self._class_names),
                num_classes=len(self._class_names),
            )

    def get_class_name(self, class_id: int) -> str:
        with self._lock:
            if 0 <= class_id < len(self._class_names):
                return self._class_names[class_id]
            raise IndexError(f"class_id {class_id} out of range (0..{len(self._class_names)-1})")

    def register_new_class(self, class_name: str) -> tuple[int, bool, SchemaRegistryState]:
        """Register a globally unique class name; returns (class_id, created_new, state)."""
        cleaned = class_name.strip().replace(" ", "_")
        if not cleaned:
            raise ValueError("Class name cannot be empty")
        with self._lock:
            for idx, existing in enumerate(self._class_names):
                if existing.lower() == cleaned.lower():
                    return idx, False, self.get_state()
            new_id = len(self._class_names)
            self._class_names.append(cleaned)
            self._schema_version += 1
            return new_id, True, self.get_state()

    def reset(self) -> SchemaRegistryState:
        with self._lock:
            self._class_names = list(BASE_CLASS_NAMES)
            self._schema_version = 1
            return self.get_state()


class AutoEventGate:
    """Blocks Flower configure_fit until an FL session is triggered, then releases R rounds cleanly."""

    def __init__(
        self,
        schema_registry: GlobalSchemaRegistry | None = None,
        cooldown_sec: float = AUTO_FL_COOLDOWN_SEC,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._trigger_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._on_event = on_event
        self.schema_registry = (
            schema_registry if schema_registry is not None else GlobalSchemaRegistry()
        )

        self.cooldown_sec = cooldown_sec
        self.auto_fl_enabled: bool = True
        self.periodic_fl_interval_sec: float = 0.0
        self.state: str = "WAITING_FOR_TRIGGER"
        self.current_round: int = 0
        self.current_session_id: int = 0
        self.model_version: int = 1
        self.last_trigger_ts: float = 0.0
        self.last_session_completed_ts: float = 0.0

        self._active_session_id: int | None = None
        self._session_cfg: dict[str, Any] = {}
        self._remaining_rounds_in_session: int = 0
        self._total_rounds_in_session: int = 0

        self.round_history: list[dict[str, Any]] = []
        self.fl_timeline: list[dict[str, Any]] = []

    def set_event_callback(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self._on_event = callback

    def emit(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self.fl_timeline.append(payload)
            if len(self.fl_timeline) > 100:
                self.fl_timeline = self.fl_timeline[-100:]
        if self._on_event is not None:
            try:
                self._on_event(payload)
            except Exception:
                pass

    def is_busy(self) -> bool:
        with self._lock:
            return (
                self.state == "ROUND_IN_PROGRESS"
                or self._remaining_rounds_in_session > 0
                or self._trigger_event.is_set()
                or self._active_session_id is not None
            )

    def request_auto_trigger(self, req: AutoFLSignalRequest) -> tuple[bool, str]:
        """Called by an Edge Client after SOC-confirmed local buffer reaches threshold."""
        now = time.time()
        with self._lock:
            if not self.auto_fl_enabled:
                return False, "Auto-FL session trigger is currently paused by SOC operator"
            if self.is_busy():
                return False, "An FL session is already queued or in progress"
            if self.last_session_completed_ts > 0:
                elapsed = now - self.last_session_completed_ts
                if elapsed < self.cooldown_sec:
                    remaining = round(self.cooldown_sec - elapsed, 1)
                    return False, f"FL post-session cooldown active ({remaining}s remaining)"

            rounds = max(1, min(10, int(req.rounds_per_session or DEFAULT_ROUNDS_PER_SESSION)))
            self.last_trigger_ts = now
            self.current_session_id += 1
            self._active_session_id = self.current_session_id
            self.state = "ROUND_IN_PROGRESS"
            self._total_rounds_in_session = rounds
            self._remaining_rounds_in_session = rounds
            self._session_cfg = {
                "session_id": self.current_session_id,
                "trigger_mode": "EVENT_DRIVEN_HITL",
                "triggered_by": req.client_id,
                "reason": req.reason,
                "branch_mode": req.branch_mode,
                "target_class_id": req.target_class_id,
                "target_class_name": req.target_class_name,
                "new_samples_count": req.new_samples_count,
                "local_epochs": DEFAULT_LOCAL_EPOCHS,
                "learning_rate": DEFAULT_LEARNING_RATE,
                "total_rounds_in_session": rounds,
            }
            self._trigger_event.set()

        self.emit(
            {
                "event_type": "fl_lifecycle",
                "stage": "SESSION_QUEUED",
                "timestamp": utc_now_iso(),
                "session_id": self.current_session_id,
                "triggered_by": req.client_id,
                "branch_mode": req.branch_mode,
                "rounds_per_session": rounds,
                "message": (
                    f"[FL Session #{self.current_session_id}] {req.client_id} ({req.domain}) "
                    f"buffered {req.new_samples_count} confirmed '{req.target_class_name}' graphs "
                    f"({req.branch_mode}) -> Starting {rounds}-round FedAvg+FedRS convergence session!"
                ),
            }
        )
        return True, f"FL session #{self.current_session_id} ({rounds} rounds) triggered by {req.client_id}"

    def request_manual_trigger(
        self,
        req: ManualFLTriggerRequest,
        trigger_mode: str = "MANUAL_SOC_TRIGGER",
        triggered_by: str = "soc_operator",
    ) -> tuple[bool, str]:
        """Trigger a multi-round FL session manually from SOC Dashboard or Periodic Scheduler.

        Manual trigger intentionally bypasses the post-session Auto-FL cooldown,
        while strictly rejecting concurrent launches whenever a session is already in progress.
        """
        with self._lock:
            if self.is_busy():
                return False, "An FL session is already queued or in progress"

            rounds = max(1, min(10, int(req.rounds_per_session or DEFAULT_ROUNDS_PER_SESSION)))
            self.last_trigger_ts = time.time()
            self.current_session_id += 1
            self._active_session_id = self.current_session_id
            self.state = "ROUND_IN_PROGRESS"
            self._total_rounds_in_session = rounds
            self._remaining_rounds_in_session = rounds
            branch_mode = (
                "FCIL_NEW_CLASS"
                if self.schema_registry.num_classes > len(BASE_CLASS_NAMES)
                else "DRIFT_EXISTING_CLASS"
            )
            self._session_cfg = {
                "session_id": self.current_session_id,
                "trigger_mode": trigger_mode,
                "triggered_by": triggered_by,
                "reason": req.reason,
                "branch_mode": branch_mode,
                "local_epochs": max(1, int(req.local_epochs)),
                "learning_rate": float(req.learning_rate),
                "total_rounds_in_session": rounds,
            }
            self._trigger_event.set()

        self.emit(
            {
                "event_type": "fl_lifecycle",
                "stage": "SESSION_QUEUED",
                "timestamp": utc_now_iso(),
                "session_id": self.current_session_id,
                "triggered_by": triggered_by,
                "rounds_per_session": rounds,
                "message": (
                    f"[{trigger_mode}] Session #{self.current_session_id}: "
                    f"Starting {rounds} FL rounds ({req.local_epochs} epochs/round)."
                ),
            }
        )
        return True, f"FL session #{self.current_session_id} ({rounds} rounds) triggered"

    def wait_for_trigger(self, poll_sec: float = 0.25) -> dict[str, Any] | None:
        """Called inside Flower strategy.configure_fit; releases each round of an active session."""
        while not self._shutdown_event.is_set():
            with self._lock:
                if self._remaining_rounds_in_session > 0:
                    total = max(1, self._total_rounds_in_session)
                    round_in_session = total - self._remaining_rounds_in_session + 1
                    self._remaining_rounds_in_session -= 1
                    if self._remaining_rounds_in_session == 0:
                        self._trigger_event.clear()
                    self.state = "ROUND_IN_PROGRESS"
                    cfg = dict(self._session_cfg)
                    cfg["round_in_session"] = round_in_session
                    cfg["total_rounds_in_session"] = total
                    return cfg
                if self._active_session_id is None:
                    self.state = "WAITING_FOR_TRIGGER"

            self._trigger_event.wait(timeout=poll_sec)
        return None

    def mark_round_completed(self, update_event: dict[str, Any]) -> None:
        """Record per-round audit event; session lock stays held until complete_session/abort_session."""
        with self._lock:
            self.round_history.append(update_event)
            if len(self.round_history) > 50:
                self.round_history = self.round_history[-50:]

    def complete_session(self, session_id: int | None = None) -> None:
        """Mark active FL session complete, release session lock, and start post-session cooldown."""
        with self._lock:
            if session_id is not None and self._active_session_id not in (None, session_id):
                return
            self._remaining_rounds_in_session = 0
            self._total_rounds_in_session = 0
            self._active_session_id = None
            self._session_cfg = {}
            self._trigger_event.clear()
            self.state = "WAITING_FOR_TRIGGER"
            self.last_session_completed_ts = time.time()

    def abort_session(self, reason: str = "session_aborted", session_id: int | None = None) -> int | None:
        """Unconditionally release active session lock on gRPC error/timeout without bumping version."""
        with self._lock:
            aborted_id = self._active_session_id
            if session_id is not None and aborted_id not in (None, session_id):
                return None
            was_active = self.is_busy()
            self._remaining_rounds_in_session = 0
            self._total_rounds_in_session = 0
            self._active_session_id = None
            self._session_cfg = {}
            self._trigger_event.clear()
            self.state = "WAITING_FOR_TRIGGER"

        if was_active:
            self.emit(
                {
                    "event_type": "fl_lifecycle",
                    "stage": "SESSION_ABORTED",
                    "timestamp": utc_now_iso(),
                    "session_id": aborted_id,
                    "reason": reason,
                    "model_version": self.model_version,
                    "message": (
                        f"[SESSION ABORTED] Session #{aborted_id or '?'} rolled back ({reason}); "
                        f"session lock released, Global Model remains v{self.model_version}."
                    ),
                }
            )
        return aborted_id

    def update_last_round_eval(self, acc_base: float | None, acc_new: float | None) -> None:
        with self._lock:
            if self.round_history:
                if acc_base is not None:
                    self.round_history[-1]["global_eval_acc_base"] = round(acc_base, 2)
                if acc_new is not None:
                    self.round_history[-1]["global_eval_acc_new"] = round(acc_new, 2)

    def shutdown(self) -> None:
        self._shutdown_event.set()
        self._trigger_event.set()

    def reset(self) -> None:
        """Reset FL orchestrator + Global Schema Registry back to Base 4-Class v1."""
        with self._lock:
            self._trigger_event.clear()
            self._remaining_rounds_in_session = 0
            self._total_rounds_in_session = 0
            self._active_session_id = None
            self._session_cfg = {}
            self.state = "WAITING_FOR_TRIGGER"
            self.current_round = 0
            self.current_session_id = 0
            self.model_version = 1
            self.last_trigger_ts = 0.0
            self.last_session_completed_ts = 0.0
            self.round_history.clear()
            self.fl_timeline.clear()
            self.schema_registry.reset()

        self.emit(
            {
                "event_type": "fl_lifecycle",
                "stage": "WAITING_FOR_TRIGGER",
                "timestamp": utc_now_iso(),
                "message": (
                    "[SYSTEM RESET] Global Model & Schema Registry reset to Base 4-Class v1 "
                    "(Normal, DDoS, DoS, Reconnaissance)."
                ),
            }
        )

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self.state,
                "auto_fl_enabled": self.auto_fl_enabled,
                "periodic_fl_interval_sec": self.periodic_fl_interval_sec,
                "current_round": self.current_round,
                "current_session_id": self.current_session_id,
                "active_session_id": self._active_session_id,
                "model_version": self.model_version,
                "schema": self.schema_registry.get_state().model_dump(),
                "cooldown_sec": self.cooldown_sec,
                "last_session_completed_ts": self.last_session_completed_ts,
                "round_history": list(self.round_history),
                "fl_timeline": list(self.fl_timeline[-35:]),
            }
