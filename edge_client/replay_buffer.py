"""Thread-safe Generalized Experience Replay Buffer supporting BOTH 4-Class Drift & Dynamic FCIL.

Safety guarantees:
1. Sample-ID Frozen Session Snapshots:
   - Each confirmed graph gets a monotonic `sample_id` and `trained: bool`.
   - At FL Session Round 1, `freeze_session_snapshot(session_id)` captures an immutable view of
     unique confirmed graphs + the exact `frozen_sample_ids` of untrained samples.
   - Mid-session arrivals get fresh `sample_id`s outside `frozen_sample_ids` and stay `trained=False`.
   - Only `commit_session_snapshot(session_id)` (called after R3/3 hot-reload succeeds) marks
     `frozen_sample_ids` as `trained=True`; `rollback_session_snapshot` preserves them untrained.
2. Bounded Balanced Training Quota (default 18 samples/confirmed class) vs Original Prototypes:
   - Cyclic oversampling up to `confirmed_cap_per_class` applies STRICTLY inside `build_training_batch`.
   - `get_prototype_buckets` ALWAYS returns unique, un-duplicated original graphs for OOD statistics.
"""

from __future__ import annotations

import copy
import random
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch_geometric.data import Data

from shared.config import REPLAY_CONFIRMED_CAP_PER_CLASS


@dataclass
class ConfirmedGraphRecord:
    """Single unique SOC-confirmed graph tracked by monotonic ID and trained status."""

    sample_id: int
    class_id: int
    class_name: str
    tag: str
    graph: Data
    trained: bool = False


@dataclass
class SessionSnapshot:
    """Immutable per-session training & prototype snapshot frozen at Round 1."""

    session_id: int
    frozen_sample_ids: set[int] = field(default_factory=set)
    confirmed_buckets: dict[tuple[int, str], list[Data]] = field(default_factory=dict)
    untrained_count: int = 0


class ExperienceReplayBuffer:
    """Stores base domain graphs (reservoir) + SOC-confirmed new/variant graphs for ANY class 0..K-1."""

    def __init__(
        self,
        graphs_path: str | Path,
        max_per_bucket: int = 80,
    ) -> None:
        self._lock = threading.RLock()
        self.graphs_path = Path(graphs_path)
        self.max_per_bucket = max_per_bucket

        all_graphs: list[Data] = torch.load(
            str(self.graphs_path), map_location="cpu", weights_only=False
        )
        self._base_train_by_class: dict[int, list[Data]] = defaultdict(list)
        self._test_base: list[Data] = []

        for g in all_graphs:
            split = getattr(g, "split", "train")
            cls_id = int(g.y.item())
            if split == "test":
                self._test_base.append(g)
            else:
                self._base_train_by_class[cls_id].append(g)

        if not self._test_base and len(all_graphs) > 40:
            self._test_base = all_graphs[-60:]

        # Strictly local SOC-confirmed new/variant buffers keyed by (class_id, tag)
        # Never uploaded raw to server or peers!
        self._confirmed_by_key: dict[tuple[int, str], list[ConfirmedGraphRecord]] = defaultdict(list)
        self._next_sample_id: int = 1
        self._total_confirmed_seen: int = 0
        self._last_confirmed_class_id: int | None = None
        self._last_confirmed_class_name: str | None = None
        self._active_snapshot: SessionSnapshot | None = None

    def add_confirmed_graph(
        self,
        graph: Data,
        class_id: int,
        class_name: str,
        tag: str | None = None,
    ) -> int:
        """Clone and store a SOC-confirmed graph locally with a unique sample_id (trained=False)."""
        bucket_tag = tag or f"confirmed:{class_name}"
        g_copy = copy.deepcopy(graph)
        g_copy.y = torch.tensor([int(class_id)], dtype=torch.long)
        g_copy.cat_name = class_name

        with self._lock:
            sid = self._next_sample_id
            self._next_sample_id += 1
            rec = ConfirmedGraphRecord(
                sample_id=sid,
                class_id=int(class_id),
                class_name=class_name,
                tag=bucket_tag,
                graph=g_copy,
                trained=False,
            )
            key = (int(class_id), bucket_tag)
            bucket = self._confirmed_by_key[key]
            bucket.append(rec)

            # Evict oldest trained record outside active snapshot first if over reservoir cap
            if len(bucket) > self.max_per_bucket:
                pinned = (
                    self._active_snapshot.frozen_sample_ids
                    if self._active_snapshot is not None
                    else set()
                )
                evict_idx: int | None = None
                for idx, item in enumerate(bucket):
                    if item.trained and item.sample_id not in pinned:
                        evict_idx = idx
                        break
                if evict_idx is None:
                    for idx, item in enumerate(bucket):
                        if item.sample_id not in pinned:
                            evict_idx = idx
                            break
                if evict_idx is None:
                    evict_idx = 0
                bucket.pop(evict_idx)

            self._total_confirmed_seen += 1
            self._last_confirmed_class_id = int(class_id)
            self._last_confirmed_class_name = class_name
            return self.get_total_confirmed_buffered()

    def get_total_confirmed_buffered(self) -> int:
        with self._lock:
            return sum(len(v) for v in self._confirmed_by_key.values())

    def get_untrained_count(self) -> int:
        with self._lock:
            return sum(
                1
                for recs in self._confirmed_by_key.values()
                for r in recs
                if not r.trained
            )

    def freeze_session_snapshot(self, session_id: int) -> SessionSnapshot:
        """Freeze unique original confirmed buckets + untrained sample IDs for an FL session."""
        with self._lock:
            if self._active_snapshot is not None and self._active_snapshot.session_id == session_id:
                return self._active_snapshot

            frozen_ids: set[int] = set()
            frozen_buckets: dict[tuple[int, str], list[Data]] = {}
            for key, recs in self._confirmed_by_key.items():
                if not recs:
                    continue
                frozen_buckets[key] = [copy.deepcopy(r.graph) for r in recs]
                for r in recs:
                    if not r.trained:
                        frozen_ids.add(r.sample_id)

            self._active_snapshot = SessionSnapshot(
                session_id=session_id,
                frozen_sample_ids=frozen_ids,
                confirmed_buckets=frozen_buckets,
                untrained_count=len(frozen_ids),
            )
            return self._active_snapshot

    def commit_session_snapshot(self, session_id: int | None = None) -> int:
        """Mark ONLY sample IDs belonging to the frozen snapshot as trained after R3/3 succeeds."""
        with self._lock:
            snap = self._active_snapshot
            if snap is None:
                return 0
            if session_id is not None and snap.session_id != session_id:
                return 0
            target_ids = snap.frozen_sample_ids
            marked = 0
            for recs in self._confirmed_by_key.values():
                for r in recs:
                    if r.sample_id in target_ids and not r.trained:
                        r.trained = True
                        marked += 1
            self._active_snapshot = None
            return marked

    def rollback_session_snapshot(self, session_id: int | None = None) -> int:
        """Release frozen snapshot on session failure/timeout, keeping all frozen samples untrained."""
        with self._lock:
            snap = self._active_snapshot
            if snap is None:
                return 0
            if session_id is not None and snap.session_id != session_id:
                return 0
            preserved = len(snap.frozen_sample_ids)
            self._active_snapshot = None
            return preserved

    def mark_new_trained(self) -> None:
        """Commit active snapshot if present; otherwise mark all currently untrained records trained."""
        with self._lock:
            if self._active_snapshot is not None:
                self.commit_session_snapshot()
                return
            for recs in self._confirmed_by_key.values():
                for r in recs:
                    r.trained = True

    def reset_confirmed(self) -> None:
        """Clear all locally confirmed new/variant samples while preserving base domain reservoir."""
        with self._lock:
            self._confirmed_by_key.clear()
            self._total_confirmed_seen = 0
            self._last_confirmed_class_id = None
            self._last_confirmed_class_name = None
            self._active_snapshot = None

    def has_confirmed_new_data(self) -> bool:
        with self._lock:
            return any(len(v) > 0 for v in self._confirmed_by_key.values())

    def get_present_classes(self) -> list[int]:
        with self._lock:
            classes = set(c for c, v in self._base_train_by_class.items() if v)
            for (c, _), v in self._confirmed_by_key.items():
                if v:
                    classes.add(c)
            return sorted(classes)

    def get_prototype_buckets(
        self,
        base_only: bool = False,
        session_id: int | None = None,
    ) -> dict[tuple[int, str], list[Data]]:
        """Return strictly UNIQUE, UN-DUPLICATED original graph buckets for OOD prototype stats."""
        with self._lock:
            buckets: dict[tuple[int, str], list[Data]] = {}
            for cls_id, graphs in self._base_train_by_class.items():
                if graphs:
                    buckets[(cls_id, "base")] = list(graphs)
            if not base_only:
                if (
                    session_id is not None
                    and self._active_snapshot is not None
                    and self._active_snapshot.session_id == session_id
                ):
                    for key, graphs in self._active_snapshot.confirmed_buckets.items():
                        if graphs:
                            buckets[key] = list(graphs)
                else:
                    for key, recs in self._confirmed_by_key.items():
                        if recs:
                            buckets[key] = [r.graph for r in recs]
            return buckets

    def get_counts(self) -> dict[str, int]:
        with self._lock:
            confirmed_buffered = sum(len(v) for v in self._confirmed_by_key.values())
            untrained_cnt = sum(
                1
                for recs in self._confirmed_by_key.values()
                for r in recs
                if not r.trained
            )
            incremental_seen = sum(
                len(v) for (cid, _), v in self._confirmed_by_key.items() if cid >= 4
            )
            return {
                "confirmed_buffer_count": confirmed_buffered,
                "untrained_new_count": untrained_cnt,
                "total_confirmed_seen": self._total_confirmed_seen,
                "incremental_class_buffered": incremental_seen,
                "base_train_count": sum(len(v) for v in self._base_train_by_class.values()),
                "base_test_count": len(self._test_base),
            }

    def build_training_batch(
        self,
        replay_per_class: int = 12,
        confirmed_cap_per_class: int = REPLAY_CONFIRMED_CAP_PER_CLASS,
        seed: int | None = None,
        session_id: int | None = None,
    ) -> tuple[list[Data], int, int, list[int], dict[int, int]]:
        """Create stratified replay + bounded-quota confirmed batch (never mutates prototype buckets).

        Each confirmed class bucket is strictly capped at `confirmed_cap_per_class` (default 18):
        - If unique stored samples m >= cap: random sample WITHOUT replacement (0 duplicates).
        - If 0 < m < cap: cyclic oversampling ONLY up to cap (prevents n_k inflation & forgetting).
        """
        rng = random.Random(seed)
        with self._lock:
            replay_samples: list[Data] = []
            for cls_id, pool in sorted(self._base_train_by_class.items()):
                if not pool:
                    continue
                k = min(replay_per_class, len(pool))
                replay_samples.extend(rng.sample(pool, k))

            if session_id is not None:
                snap = self.freeze_session_snapshot(session_id)
                confirmed_buckets = [
                    (key, list(graphs))
                    for key, graphs in snap.confirmed_buckets.items()
                    if graphs
                ]
            else:
                confirmed_buckets = [
                    (key, [r.graph for r in recs])
                    for key, recs in self._confirmed_by_key.items()
                    if recs
                ]

        replay_count = len(replay_samples)
        combined_raw = list(replay_samples)
        raw_new_count = 0
        cap = max(1, int(confirmed_cap_per_class))

        for (_cls_id, _tag), bucket in confirmed_buckets:
            m = len(bucket)
            raw_new_count += m
            if m >= cap:
                combined_raw.extend(rng.sample(bucket, cap))
            else:
                for i in range(cap):
                    combined_raw.append(bucket[i % m])

        class_counts: dict[int, int] = defaultdict(int)
        combined: list[Data] = []
        for g in combined_raw:
            cid = int(g.y.item())
            class_counts[cid] += 1
            combined.append(
                Data(
                    x=g.x.clone(),
                    edge_index=g.edge_index.clone(),
                    edge_attr=g.edge_attr.clone() if g.edge_attr is not None else None,
                    y=g.y.clone(),
                )
            )
        rng.shuffle(combined)
        present_classes = sorted(class_counts.keys())
        return combined, raw_new_count, replay_count, present_classes, dict(class_counts)

    def get_eval_sets(self, max_base: int = 48) -> tuple[list[Data], list[Data]]:
        with self._lock:
            base_eval = list(self._test_base[:max_base])
            new_eval: list[Data] = []
            for recs in self._confirmed_by_key.values():
                new_eval.extend(r.graph for r in recs)
        return base_eval, new_eval

    def sample_base_graph(self, class_id: int | None = None) -> Data:
        with self._lock:
            pool = self._test_base
            if class_id is not None:
                filtered = [g for g in pool if int(g.y.item()) == class_id]
                if filtered:
                    pool = filtered
            return copy.deepcopy(random.choice(pool))
