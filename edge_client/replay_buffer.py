"""Thread-safe Generalized Experience Replay Buffer supporting BOTH 4-Class Drift & Dynamic FCIL."""

from __future__ import annotations

import copy
import random
import threading
from collections import defaultdict
from pathlib import Path

import torch
from torch_geometric.data import Data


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
        self._confirmed_by_key: dict[tuple[int, str], list[Data]] = defaultdict(list)
        self._total_confirmed_seen: int = 0
        self._untrained_new_count: int = 0
        self._last_confirmed_class_id: int | None = None
        self._last_confirmed_class_name: str | None = None

    def add_confirmed_graph(
        self,
        graph: Data,
        class_id: int,
        class_name: str,
        tag: str | None = None,
    ) -> int:
        """Clone and store a SOC-confirmed graph locally (Branch A existing variant OR Branch B new class)."""
        bucket_tag = tag or f"confirmed:{class_name}"
        g_copy = copy.deepcopy(graph)
        g_copy.y = torch.tensor([int(class_id)], dtype=torch.long)
        g_copy.cat_name = class_name

        with self._lock:
            key = (int(class_id), bucket_tag)
            bucket = self._confirmed_by_key[key]
            bucket.append(g_copy)
            if len(bucket) > self.max_per_bucket:
                self._confirmed_by_key[key] = bucket[-self.max_per_bucket :]
            self._total_confirmed_seen += 1
            self._untrained_new_count += 1
            self._last_confirmed_class_id = int(class_id)
            self._last_confirmed_class_name = class_name
            return self.get_total_confirmed_buffered()

    def get_total_confirmed_buffered(self) -> int:
        with self._lock:
            return sum(len(v) for v in self._confirmed_by_key.values())

    def mark_new_trained(self) -> None:
        with self._lock:
            self._untrained_new_count = 0

    def reset_confirmed(self) -> None:
        """Clear all locally confirmed new/variant samples while preserving base domain reservoir."""
        with self._lock:
            self._confirmed_by_key.clear()
            self._total_confirmed_seen = 0
            self._untrained_new_count = 0
            self._last_confirmed_class_id = None
            self._last_confirmed_class_name = None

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

    def get_prototype_buckets(self, base_only: bool = False) -> dict[tuple[int, str], list[Data]]:
        """Return graph buckets keyed by (class_id, tag) for computing latent prototypes."""
        with self._lock:
            buckets: dict[tuple[int, str], list[Data]] = {}
            for cls_id, graphs in self._base_train_by_class.items():
                if graphs:
                    buckets[(cls_id, "base")] = list(graphs)
            if not base_only:
                for (cls_id, tag), graphs in self._confirmed_by_key.items():
                    if graphs:
                        buckets[(cls_id, tag)] = list(graphs)
            return buckets

    def get_counts(self) -> dict[str, int]:
        with self._lock:
            confirmed_buffered = sum(len(v) for v in self._confirmed_by_key.values())
            incremental_seen = sum(
                len(v) for (cid, _), v in self._confirmed_by_key.items() if cid >= 4
            )
            return {
                "confirmed_buffer_count": confirmed_buffered,
                "untrained_new_count": self._untrained_new_count,
                "total_confirmed_seen": self._total_confirmed_seen,
                "incremental_class_buffered": incremental_seen,
                "base_train_count": sum(len(v) for v in self._base_train_by_class.values()),
                "base_test_count": len(self._test_base),
            }

    def build_training_batch(
        self,
        replay_per_class: int = 12,
        new_oversample: int = 5,
        seed: int | None = None,
    ) -> tuple[list[Data], int, int, list[int], dict[int, int]]:
        """Create stratified replay + confirmed new/variant batch and exact per-class counts."""
        rng = random.Random(seed)
        with self._lock:
            replay_samples: list[Data] = []
            for cls_id, pool in sorted(self._base_train_by_class.items()):
                if not pool:
                    continue
                k = min(replay_per_class, len(pool))
                replay_samples.extend(rng.sample(pool, k))

            confirmed_buckets = [
                (key, list(graphs))
                for key, graphs in self._confirmed_by_key.items()
                if graphs
            ]

        replay_count = len(replay_samples)
        combined_raw = list(replay_samples)
        raw_new_count = 0

        for (_cls_id, _tag), bucket in confirmed_buckets:
            m = len(bucket)
            raw_new_count += m
            target_n = max(m * new_oversample, replay_per_class * 2)
            for i in range(target_n):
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
            for graphs in self._confirmed_by_key.values():
                new_eval.extend(graphs)
        return base_eval, new_eval

    def sample_base_graph(self, class_id: int | None = None) -> Data:
        with self._lock:
            pool = self._test_base
            if class_id is not None:
                filtered = [g for g in pool if int(g.y.item()) == class_id]
                if filtered:
                    pool = filtered
            return copy.deepcopy(random.choice(pool))
