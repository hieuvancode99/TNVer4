"""Thread-safe Copy-on-Write Model, Schema & Prototype Store for Dual-Mode Edge Client.

Guarantees:
- Thread 1 (Live Defense & XAI) grabs immutable (model, version, schema, prototypes) under <0.1ms lock.
- Thread 2 (Flower fit) builds a clean shadow model (supporting dynamic K->K+1 classes) OFF-LOCK.
- Hot-reload constructs staging model OFF-LOCK and atomically swaps pointer + schema + prototypes (<1ms).
"""

from __future__ import annotations

import threading
import time

import numpy as np

from shared.config import BASE_CLASS_NAMES
from shared.gat_model import (
    BotnetGAT,
    compute_weight_delta_metrics,
    create_botnet_gat,
    expand_classifier_head,
    get_model_ndarrays,
    infer_num_classes_from_ndarrays,
    load_base_4cls_model,
    set_model_ndarrays,
)
from shared.ood_engine import ClassPrototypeBank


class ThreadSafeModelStore:
    def __init__(
        self,
        initial_model: BotnetGAT | None = None,
        initial_prototypes: ClassPrototypeBank | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._active_model: BotnetGAT = (
            initial_model.eval() if initial_model is not None else load_base_4cls_model()
        )
        self._version: int = 1
        self._schema_version: int = 1
        self._class_names: list[str] = list(BASE_CLASS_NAMES)
        self._prototype_bank: ClassPrototypeBank = (
            initial_prototypes.clone() if initial_prototypes is not None else ClassPrototypeBank()
        )
        self._last_updated_ts: float = time.time()
        self._last_swap_ms: float = 0.0

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def schema_version(self) -> int:
        with self._lock:
            return self._schema_version

    @property
    def class_names(self) -> list[str]:
        with self._lock:
            return list(self._class_names)

    @property
    def num_classes(self) -> int:
        with self._lock:
            return self._active_model.num_classes

    @property
    def last_swap_ms(self) -> float:
        with self._lock:
            return self._last_swap_ms

    def get_inference_snapshot(
        self,
    ) -> tuple[BotnetGAT, int, int, list[str], ClassPrototypeBank]:
        """Thread 1: O(1) snapshot grab; never blocks on FL training."""
        with self._lock:
            return (
                self._active_model,
                self._version,
                self._schema_version,
                list(self._class_names),
                self._prototype_bank,
            )

    def get_prototype_bank(self) -> ClassPrototypeBank:
        with self._lock:
            return self._prototype_bank.clone()

    def set_prototype_bank(self, bank: ClassPrototypeBank) -> None:
        with self._lock:
            self._prototype_bank = bank.clone()

    def merge_prototype_bank(self, bank: ClassPrototypeBank) -> ClassPrototypeBank:
        with self._lock:
            self._prototype_bank = ClassPrototypeBank.merge_federated(
                [self._prototype_bank, bank]
            )
            return self._prototype_bank.clone()

    def sync_schema_only(self, class_names: list[str], schema_version: int) -> None:
        """Update schema metadata (and expand active head off-lock if a new class was registered)."""
        target_c = len(class_names)
        with self._lock:
            cur_model = self._active_model
            cur_c = cur_model.num_classes
        if target_c > cur_c:
            expanded = expand_classifier_head(cur_model, new_num_classes=target_c)
            with self._lock:
                self._active_model = expanded
                self._class_names = list(class_names)
                self._schema_version = max(self._schema_version, int(schema_version))
        else:
            with self._lock:
                self._class_names = list(class_names)
                self._schema_version = max(self._schema_version, int(schema_version))

    def clone_for_training(self, target_num_classes: int | None = None) -> tuple[BotnetGAT, int]:
        """Thread 2: build clean fresh BotnetGAT shadow copy off-lock."""
        with self._lock:
            nds = get_model_ndarrays(self._active_model)
            ver = self._version
            cur_c = self._active_model.num_classes
        num_c = target_num_classes if target_num_classes is not None else cur_c
        shadow = create_botnet_gat(num_classes=num_c)
        if num_c == cur_c:
            set_model_ndarrays(shadow, nds)
        shadow.train()
        return shadow, ver

    def get_parameters(self) -> list[np.ndarray]:
        with self._lock:
            return get_model_ndarrays(self._active_model)

    def commit_global_weights(
        self,
        ndarrays: list[np.ndarray],
        new_version: int | None = None,
        class_names: list[str] | None = None,
        schema_version: int | None = None,
        prototype_bank: ClassPrototypeBank | None = None,
    ) -> tuple[int, dict[str, object]]:
        """Thread 2 / Sync: build staging model off-lock, compute delta, atomically swap pointer."""
        num_classes = infer_num_classes_from_ndarrays(ndarrays)
        staging = create_botnet_gat(num_classes=num_classes)
        set_model_ndarrays(staging, ndarrays)
        staging.eval()

        old_params = self.get_parameters()
        delta_info = compute_weight_delta_metrics(old_params, ndarrays)

        # Prepare updated prototype bank off-lock so the critical section is strictly pointer swaps
        updated_bank: ClassPrototypeBank | None = None
        if prototype_bank is not None and prototype_bank.entries:
            updated_bank = self.get_prototype_bank()
            for entry in prototype_bank.entries:
                updated_bank.upsert(entry)

        t0 = time.perf_counter()
        with self._lock:
            # Atomic swap of model weights + version + schema + OOD prototypes/radii in one lock
            self._active_model = staging
            if new_version is not None and int(new_version) > self._version:
                self._version = int(new_version)
            elif new_version is None:
                self._version += 1
            if class_names is not None and len(class_names) == num_classes:
                self._class_names = list(class_names)
            if schema_version is not None:
                self._schema_version = int(schema_version)
            if updated_bank is not None:
                self._prototype_bank = updated_bank
            ver = self._version
            self._last_updated_ts = time.time()
            self._last_swap_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        return ver, delta_info

    def reset_to_base_model(
        self, base_prototypes: ClassPrototypeBank | None = None
    ) -> int:
        """Reset active model, schema, and prototypes back to genuine 4-Class Base v1."""
        fresh = load_base_4cls_model()
        t0 = time.perf_counter()
        with self._lock:
            self._active_model = fresh
            self._version = 1
            self._schema_version = 1
            self._class_names = list(BASE_CLASS_NAMES)
            if base_prototypes is not None:
                self._prototype_bank = base_prototypes.clone()
            else:
                self._prototype_bank = ClassPrototypeBank()
            self._last_updated_ts = time.time()
            self._last_swap_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            return self._version
