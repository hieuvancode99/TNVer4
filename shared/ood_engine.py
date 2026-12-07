"""Model-Based OOD Detection via Dual-Space Adaptive Prototypes + Energy/Entropy.

Scientific motivation:
- Neural classifiers (including GATs) exhibit both Softmax overconfidence AND representation collapse
  when consecutive unseen attacks arrive (e.g., learning Class 5 'BruteForce' can cause a previously
  unseen Class 6 'Slowloris' to fall near Class 5 in 128-dim GAT space if a single wide threshold
  is shared across all classes).
- Dual-Space Adaptive Prototype OOD tracks two compact, zero-raw-data summary vectors per
  (class_id, tag) cluster:
    1. L2-normalized 128-dim GAT latent embedding centroid + adaptive intra-cluster cosine radius.
    2. 10-dim mean behavioral edge-feature centroid + adaptive intra-cluster L2 radius (immune to
       neural representation collapse across unseen protocols/TCP states).
- Supports BOTH:
  - Branch A (Drift/Variant Adaptation): adding a confirmed variant sub-prototype under an
    existing class (0..3) so all FL clients immediately recognize the variant as in-distribution.
  - Branch B (Dynamic FCIL 4 -> 5 -> 6 -> K): adding tight per-class prototypes for each newly
    registered attack family without collapsing subsequent unseen families into an earlier new class.
- Transmitting prototypes (128 + 10 floats + 2 scalar radii) reveals ZERO raw traffic or IP data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from shared.config import (
    EDGE_DIM,
    OOD_BASE_FEAT_DIST_THRESHOLD,
    OOD_CONFIDENCE_THRESHOLD,
    OOD_COSINE_DIST_THRESHOLD,
    OOD_ENERGY_THRESHOLD,
    OOD_ENTROPY_THRESHOLD,
    OOD_INC_COSINE_DIST_THRESHOLD,
    OOD_INC_FEAT_DIST_THRESHOLD,
)
from shared.gat_model import BotnetGAT


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return arr
    return arr / norm


def extract_graph_feature_summary(graph: Data) -> np.ndarray:
    """Extract compact 10-dim behavioral edge mean vector (0 B raw IPs/packets)."""
    if graph.edge_attr is None or graph.edge_attr.numel() == 0:
        return np.zeros((EDGE_DIM,), dtype=np.float32)
    return graph.edge_attr.detach().cpu().numpy().mean(axis=0).astype(np.float32).reshape(-1)


@dataclass
class PrototypeEntry:
    """Dual-space prototype centroid & adaptive radii for one (class_id, tag) cluster."""

    class_id: int
    centroid: np.ndarray  # shape (128,), L2-normalized GAT latent embedding
    count: int = 1
    tag: str = "base"  # "base", "variant:<label>", or "class:<label>"
    gat_radius: float = OOD_COSINE_DIST_THRESHOLD
    feat_centroid: np.ndarray | None = None  # shape (10,), mean behavioral edge features
    feat_radius: float = OOD_BASE_FEAT_DIST_THRESHOLD
    emb_norm: float = 1.0  # Mean L2 norm of unnormalized 128-dim GAT embedding (for CCVR calibration)
    emb_std: float = 0.10  # Isotropic latent spread in unnormalized space (for CCVR virtual sampling)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "class_id": int(self.class_id),
            "centroid": [round(float(v), 6) for v in self.centroid.tolist()],
            "count": int(self.count),
            "tag": str(self.tag),
            "gat_radius": round(float(self.gat_radius), 6),
            "feat_radius": round(float(self.feat_radius), 6),
            "emb_norm": round(float(self.emb_norm), 5),
            "emb_std": round(float(self.emb_std), 5),
        }
        if self.feat_centroid is not None:
            out["feat_centroid"] = [round(float(v), 6) for v in self.feat_centroid.tolist()]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrototypeEntry":
        tag = str(data.get("tag", "base"))
        default_gat_r = (
            OOD_COSINE_DIST_THRESHOLD if tag == "base" else OOD_INC_COSINE_DIST_THRESHOLD
        )
        default_feat_r = (
            OOD_BASE_FEAT_DIST_THRESHOLD if tag == "base" else OOD_INC_FEAT_DIST_THRESHOLD
        )
        raw_fc = data.get("feat_centroid")
        feat_centroid = (
            np.asarray(raw_fc, dtype=np.float32).reshape(-1) if raw_fc is not None else None
        )
        return cls(
            class_id=int(data["class_id"]),
            centroid=_l2_normalize(np.asarray(data["centroid"], dtype=np.float32)),
            count=max(1, int(data.get("count", 1))),
            tag=tag,
            gat_radius=float(data.get("gat_radius", default_gat_r)),
            feat_centroid=feat_centroid,
            feat_radius=float(data.get("feat_radius", default_feat_r)),
            emb_norm=max(1e-3, float(data.get("emb_norm", 1.0))),
            emb_std=max(1e-3, float(data.get("emb_std", 0.10))),
        )


@dataclass
class OODScoreResult:
    is_ood: bool
    ood_score: float
    min_prototype_dist: float
    nearest_prototype_class: int | None
    energy_score: float
    entropy: float
    confidence: float
    reason: str
    min_feat_dist: float = 0.0


class ClassPrototypeBank:
    """Stores known class & variant dual-space prototypes and performs federated weighted merging."""

    def __init__(self, entries: list[PrototypeEntry] | None = None) -> None:
        self.entries: list[PrototypeEntry] = list(entries) if entries else []

    def clone(self) -> "ClassPrototypeBank":
        return ClassPrototypeBank(
            [
                PrototypeEntry(
                    class_id=e.class_id,
                    centroid=e.centroid.copy(),
                    count=e.count,
                    tag=e.tag,
                    gat_radius=e.gat_radius,
                    feat_centroid=e.feat_centroid.copy() if e.feat_centroid is not None else None,
                    feat_radius=e.feat_radius,
                    emb_norm=e.emb_norm,
                    emb_std=e.emb_std,
                )
                for e in self.entries
            ]
        )

    def upsert(self, entry: PrototypeEntry) -> None:
        """Replace or add prototype with matching (class_id, tag)."""
        normalized_entry = PrototypeEntry(
            class_id=entry.class_id,
            centroid=_l2_normalize(entry.centroid),
            count=entry.count,
            tag=entry.tag,
            gat_radius=float(entry.gat_radius),
            feat_centroid=(
                entry.feat_centroid.astype(np.float32).copy()
                if entry.feat_centroid is not None
                else None
            ),
            feat_radius=float(entry.feat_radius),
            emb_norm=max(1e-3, float(entry.emb_norm)),
            emb_std=max(1e-3, float(entry.emb_std)),
        )
        for idx, existing in enumerate(self.entries):
            if existing.class_id == entry.class_id and existing.tag == entry.tag:
                self.entries[idx] = normalized_entry
                return
        self.entries.append(normalized_entry)

    def min_distance(self, embedding: np.ndarray) -> tuple[float, int | None]:
        """Return smallest GAT cosine distance (1 - cos_sim) across all known prototypes."""
        if not self.entries:
            return 0.0, None
        emb_n = _l2_normalize(embedding)
        best_dist = 2.0
        best_cls: int | None = None
        for entry in self.entries:
            dist = float(1.0 - np.dot(emb_n, entry.centroid))
            if dist < best_dist:
                best_dist = dist
                best_cls = entry.class_id
        return max(0.0, best_dist), best_cls

    def evaluate_match(
        self,
        embedding: np.ndarray,
        feat_vec: np.ndarray | None = None,
        cosine_dist_override: float | None = None,
    ) -> tuple[float, float, float, float, float, PrototypeEntry | None]:
        """Find best-matching prototype under adaptive Dual-Space (GAT + Behavioral Edge) radii.

        Returns:
            (best_gat_dist, best_feat_dist, best_gat_ratio, best_feat_ratio, best_joint_ratio, best_entry)
        """
        if not self.entries:
            return 0.0, 0.0, 0.0, 0.0, 0.0, None

        emb_n = _l2_normalize(embedding)
        f_arr = (
            np.asarray(feat_vec, dtype=np.float32).reshape(-1) if feat_vec is not None else None
        )

        best_tuple: tuple[float, float, float, float, float, PrototypeEntry] | None = None
        for entry in self.entries:
            d_gat = max(0.0, float(1.0 - np.dot(emb_n, entry.centroid)))
            gat_thr = (
                cosine_dist_override
                if (cosine_dist_override is not None and entry.tag == "base")
                else max(entry.gat_radius, 1e-6)
            )
            r_gat = d_gat / max(gat_thr, 1e-6)

            if f_arr is not None and entry.feat_centroid is not None and f_arr.shape == entry.feat_centroid.shape:
                d_feat = float(np.linalg.norm(f_arr - entry.feat_centroid))
                r_feat = d_feat / max(entry.feat_radius, 1e-6)
                joint_ratio = max(r_gat, r_feat)
            else:
                d_feat = 0.0
                r_feat = 0.0
                joint_ratio = r_gat

            if best_tuple is None or joint_ratio < best_tuple[4]:
                best_tuple = (d_gat, d_feat, r_gat, r_feat, joint_ratio, entry)

        assert best_tuple is not None
        return best_tuple

    def to_list(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.entries]

    @classmethod
    def from_list(cls, items: list[dict[str, Any]]) -> "ClassPrototypeBank":
        return cls([PrototypeEntry.from_dict(it) for it in items])

    @classmethod
    def merge_federated(
        cls,
        banks: list["ClassPrototypeBank"],
    ) -> "ClassPrototypeBank":
        """Federated weighted average of dual-space prototypes + triangle-inequality radius merge."""
        grouped: dict[tuple[int, str], list[PrototypeEntry]] = {}
        for bank in banks:
            for e in bank.entries:
                grouped.setdefault((e.class_id, e.tag), []).append(e)

        merged_entries: list[PrototypeEntry] = []
        for (cid, tag), group in sorted(grouped.items()):
            total_n = sum(max(1, e.count) for e in group)
            weighted_gat = np.zeros_like(group[0].centroid, dtype=np.float64)
            for e in group:
                weighted_gat += (max(1, e.count) / float(total_n)) * e.centroid.astype(np.float64)
            merged_gat = _l2_normalize(weighted_gat.astype(np.float32))

            gat_cap = 0.22 if tag == "base" else 0.18
            merged_gat_r = min(
                gat_cap,
                max(
                    float(e.gat_radius) + max(0.0, float(1.0 - np.dot(e.centroid, merged_gat)))
                    for e in group
                ),
            )

            feat_group = [e for e in group if e.feat_centroid is not None]
            if feat_group:
                feat_total_n = sum(max(1, e.count) for e in feat_group)
                weighted_feat = np.zeros_like(feat_group[0].feat_centroid, dtype=np.float64)
                for e in feat_group:
                    assert e.feat_centroid is not None
                    weighted_feat += (max(1, e.count) / float(feat_total_n)) * e.feat_centroid.astype(
                        np.float64
                    )
                merged_feat = weighted_feat.astype(np.float32)
                feat_cap = 1.55 if tag == "base" else 0.88
                merged_feat_r = min(
                    feat_cap,
                    max(
                        float(e.feat_radius)
                        + float(np.linalg.norm(e.feat_centroid - merged_feat))  # type: ignore[operator]
                        for e in feat_group
                    ),
                )
            else:
                merged_feat = None
                merged_feat_r = (
                    OOD_BASE_FEAT_DIST_THRESHOLD if tag == "base" else OOD_INC_FEAT_DIST_THRESHOLD
                )

            merged_emb_norm = sum(
                (max(1, e.count) / float(total_n)) * float(e.emb_norm) for e in group
            )
            merged_emb_std = max(float(e.emb_std) for e in group)

            merged_entries.append(
                PrototypeEntry(
                    class_id=cid,
                    centroid=merged_gat,
                    count=total_n,
                    tag=tag,
                    gat_radius=merged_gat_r,
                    feat_centroid=merged_feat,
                    feat_radius=merged_feat_r,
                    emb_norm=merged_emb_norm,
                    emb_std=merged_emb_std,
                )
            )
        return cls(merged_entries)


@torch.no_grad()
def compute_prototypes_from_graphs(
    model: BotnetGAT,
    graphs_by_key: dict[tuple[int, str], list[Data]],
    max_per_key: int = 120,
) -> ClassPrototypeBank:
    """Compute dual-space centroids + empirical adaptive radii for each (class_id, tag) bucket."""
    model.eval()
    bank = ClassPrototypeBank()
    for (cls_id, tag), graphs in graphs_by_key.items():
        if not graphs:
            continue
        subset = graphs[:max_per_key]
        raw_embs: list[np.ndarray] = []
        embs: list[np.ndarray] = []
        feats: list[np.ndarray] = []
        for g in subset:
            batch_vec = torch.zeros(g.num_nodes, dtype=torch.long)
            _, ge = model(
                g.x, g.edge_index, edge_attr=g.edge_attr, batch=batch_vec, return_embedding=True
            )
            raw_v = ge[0].detach().cpu().numpy().astype(np.float32).reshape(-1)
            raw_embs.append(raw_v)
            embs.append(_l2_normalize(raw_v))
            feats.append(extract_graph_feature_summary(g))

        raw_stack = np.stack(raw_embs, axis=0)
        emb_norm = float(np.mean(np.linalg.norm(raw_stack, axis=1)))
        emb_std = max(0.05, float(np.mean(np.std(raw_stack, axis=0))))

        emb_stack = np.stack(embs, axis=0)
        centroid = _l2_normalize(np.mean(emb_stack, axis=0))
        d_gat = np.array([max(0.0, float(1.0 - np.dot(e, centroid))) for e in embs], dtype=np.float32)

        feat_stack = np.stack(feats, axis=0)
        feat_centroid = np.mean(feat_stack, axis=0).astype(np.float32)
        d_feat = np.array(
            [float(np.linalg.norm(f - feat_centroid)) for f in feats], dtype=np.float32
        )

        if tag == "base":
            gat_radius = min(
                0.22,
                max(
                    OOD_COSINE_DIST_THRESHOLD,
                    float(np.percentile(d_gat, 95) + 2.0 * float(np.std(d_gat))),
                ),
            )
            feat_radius = min(
                1.55,
                max(
                    OOD_BASE_FEAT_DIST_THRESHOLD,
                    float(np.percentile(d_feat, 95) + 2.5 * float(np.std(d_feat))),
                ),
            )
        else:
            # Tight adaptive radius for newly learned incremental/variant clusters
            # while allowing cross-domain & window-size jitter (n=18 vs n=36)
            gat_radius = min(
                0.18,
                max(
                    OOD_INC_COSINE_DIST_THRESHOLD,
                    float(np.max(d_gat)) + 3.0 * float(np.std(d_gat)) + 0.03,
                ),
            )
            feat_radius = min(
                0.88,
                max(
                    OOD_INC_FEAT_DIST_THRESHOLD,
                    float(np.max(d_feat)) + 3.0 * float(np.std(d_feat)) + 0.25,
                ),
            )

        bank.upsert(
            PrototypeEntry(
                class_id=cls_id,
                centroid=centroid,
                count=len(graphs),
                tag=tag,
                gat_radius=gat_radius,
                feat_centroid=feat_centroid,
                feat_radius=feat_radius,
                emb_norm=emb_norm,
                emb_std=emb_std,
            )
        )
    return bank


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = _l2_normalize(vec_a)
    b = _l2_normalize(vec_b)
    return float(np.dot(a, b))


def score_ood(
    logits: torch.Tensor,
    graph_emb: torch.Tensor,
    prototype_bank: ClassPrototypeBank,
    feat_vec: np.ndarray | None = None,
    cosine_dist_threshold: float = OOD_COSINE_DIST_THRESHOLD,
    energy_threshold: float = OOD_ENERGY_THRESHOLD,
    entropy_threshold: float = OOD_ENTROPY_THRESHOLD,
    confidence_threshold: float = OOD_CONFIDENCE_THRESHOLD,
) -> OODScoreResult:
    """Pure model-based Dual-Space OOD detector (GAT Prototype + Behavioral Edge Prototype + Energy/Entropy)."""
    logits_1d = logits.detach().cpu().reshape(-1)
    emb_np = graph_emb.detach().cpu().numpy().reshape(-1)

    probs = F.softmax(logits_1d, dim=-1)
    prob_list = [float(v) for v in probs.tolist()]
    num_c = max(2, len(prob_list))
    confidence = max(prob_list)
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in prob_list) / math.log(num_c)
    # Free energy score E(x) = -logsumexp(logits); higher (less negative) = more OOD
    energy = float(-torch.logsumexp(logits_1d, dim=-1).item())

    cos_override = cosine_dist_threshold if cosine_dist_threshold != OOD_COSINE_DIST_THRESHOLD else None
    min_dist, min_feat_dist, r_gat, r_feat, joint_ratio, best_entry = prototype_bank.evaluate_match(
        emb_np,
        feat_vec=feat_vec,
        cosine_dist_override=cos_override,
    )
    nearest_cls = best_entry.class_id if best_entry is not None else None

    # Normalized composite OOD score in [0, 1+] for UI visualization
    ent_ratio = entropy / max(entropy_threshold, 1e-6)
    ood_score = round(max(joint_ratio * 0.80 + ent_ratio * 0.20, joint_ratio), 4)

    reasons: list[str] = []
    if best_entry is not None and r_gat >= 1.0:
        eff_gat_r = cos_override if (cos_override is not None and best_entry.tag == "base") else best_entry.gat_radius
        reasons.append(f"prototype_dist={min_dist:.3f}>={eff_gat_r:.2f}")
    if best_entry is not None and feat_vec is not None and best_entry.feat_centroid is not None and r_feat >= 1.0:
        reasons.append(f"feat_dist={min_feat_dist:.2f}>={best_entry.feat_radius:.2f}")
    if energy >= energy_threshold and entropy >= entropy_threshold:
        reasons.append(f"energy={energy:.2f},entropy={entropy:.2f}")
    if confidence < confidence_threshold and entropy >= entropy_threshold:
        reasons.append(f"low_conf={confidence:.2f}")

    is_ood = len(reasons) > 0
    return OODScoreResult(
        is_ood=is_ood,
        ood_score=ood_score,
        min_prototype_dist=round(min_dist, 4),
        nearest_prototype_class=nearest_cls,
        energy_score=round(energy, 4),
        entropy=round(entropy, 4),
        confidence=round(confidence, 4),
        reason="; ".join(reasons) if reasons else "in_distribution",
        min_feat_dist=round(min_feat_dist, 4),
    )
