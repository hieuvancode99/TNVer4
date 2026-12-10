"""BotnetGAT architecture matching Doan.ipynb with True 4-Class Base & Dynamic K->K+1 FCIL Expansion."""

from __future__ import annotations

import base64
import io
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_max_pool, global_mean_pool

from shared.config import (
    BASE_MODEL_4CLS_PATH,
    BASE_NUM_CLASSES,
    EDGE_DIM,
    GAT_HEADS,
    HIDDEN_DIM,
    NODE_DIM,
)


class BotnetGAT(nn.Module):
    """Exact BotnetGAT architecture from Doan.ipynb (GATv2Conv + Dual Pooling)."""

    def __init__(
        self,
        node_dim: int = NODE_DIM,
        edge_dim: int = EDGE_DIM,
        hidden_dim: int = HIDDEN_DIM,
        heads: int = GAT_HEADS,
        num_classes: int = BASE_NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.num_classes = num_classes

        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)

        self.gat1 = GATv2Conv(
            hidden_dim * 2, hidden_dim, heads=heads, edge_dim=edge_dim, dropout=0.15
        )
        self.norm1 = nn.LayerNorm(hidden_dim * heads)

        self.gat2 = GATv2Conv(
            hidden_dim * heads,
            hidden_dim,
            heads=1,
            concat=False,
            edge_dim=edge_dim,
            dropout=0.15,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, num_classes),
        )

    def encode_graph(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        return_attention: bool = False,
    ):
        """Extract 128-dim dual-pooled graph embedding (for classification and OOD prototypes)."""
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        node_emb = F.elu(self.node_encoder(x))

        if edge_attr is not None and edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            edge_emb = F.elu(self.edge_encoder(edge_attr))

            node_edge_sum = torch.zeros(
                x.size(0), edge_emb.size(1), device=x.device, dtype=edge_emb.dtype
            )
            deg = torch.zeros(x.size(0), 1, device=x.device, dtype=edge_emb.dtype)
            ones = torch.ones(edge_emb.size(0), 1, device=x.device, dtype=edge_emb.dtype)

            node_edge_sum.index_add_(0, src, edge_emb)
            node_edge_sum.index_add_(0, dst, edge_emb)
            deg.index_add_(0, src, ones)
            deg.index_add_(0, dst, ones)
            node_edge_mean = node_edge_sum / deg.clamp(min=1.0)
        else:
            node_edge_mean = torch.zeros_like(node_emb)

        h = torch.cat([node_emb, node_edge_mean], dim=-1)
        h = F.dropout(h, p=0.1, training=self.training)

        if return_attention:
            h, (ei1, alpha1) = self.gat1(
                h, edge_index, edge_attr=edge_attr, return_attention_weights=True
            )
            h = F.elu(self.norm1(h))
            h, (ei2, alpha2) = self.gat2(
                h, edge_index, edge_attr=edge_attr, return_attention_weights=True
            )
            h = F.elu(self.norm2(h))
            graph_emb = torch.cat(
                [global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1
            )
            return graph_emb, [(ei1, alpha1), (ei2, alpha2)]

        h = F.elu(self.norm1(self.gat1(h, edge_index, edge_attr=edge_attr)))
        h = F.elu(self.norm2(self.gat2(h, edge_index, edge_attr=edge_attr)))
        graph_emb = torch.cat(
            [global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1
        )
        return graph_emb

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        return_attention: bool = False,
        return_embedding: bool = False,
    ):
        if return_attention:
            graph_emb, attn = self.encode_graph(
                x, edge_index, edge_attr=edge_attr, batch=batch, return_attention=True
            )
            out = self.classifier(graph_emb)
            if return_embedding:
                return out, attn, graph_emb
            return out, attn

        graph_emb = self.encode_graph(
            x, edge_index, edge_attr=edge_attr, batch=batch, return_attention=False
        )
        out = self.classifier(graph_emb)
        if return_embedding:
            return out, graph_emb
        return out


def create_botnet_gat(num_classes: int = BASE_NUM_CLASSES) -> BotnetGAT:
    return BotnetGAT(
        node_dim=NODE_DIM,
        edge_dim=EDGE_DIM,
        hidden_dim=HIDDEN_DIM,
        heads=GAT_HEADS,
        num_classes=num_classes,
    )


def load_base_4cls_model(
    checkpoint_path: str | Path = BASE_MODEL_4CLS_PATH,
) -> BotnetGAT:
    """Load the genuine pretrained 4-class BotnetGAT (Normal, DDoS, DoS, Reconnaissance)."""
    model = create_botnet_gat(num_classes=BASE_NUM_CLASSES)
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt, strict=True)
    model.eval()
    return model


def expand_classifier_head(
    model: BotnetGAT,
    new_num_classes: int,
    init_bias: float = -3.0,
    seed: int = 42,
) -> BotnetGAT:
    """Dynamically expand classifier head K -> K' (e.g., 4->5->6) while preserving 0..K-1 exactly."""
    old_c = model.num_classes
    if new_num_classes <= old_c:
        return model

    expanded = create_botnet_gat(num_classes=new_num_classes)
    old_sd = model.state_dict()
    new_sd = expanded.state_dict()

    gen = torch.Generator().manual_seed(seed + new_num_classes)
    for key, val in old_sd.items():
        if new_sd[key].shape == val.shape:
            new_sd[key].copy_(val)
        elif key == "classifier.4.weight":
            new_sd[key][:old_c].copy_(val)
            new_sd[key][old_c:].normal_(mean=0.0, std=0.015, generator=gen)
        elif key == "classifier.4.bias":
            new_sd[key][:old_c].copy_(val)
            new_sd[key][old_c:].fill_(init_bias)

    expanded.load_state_dict(new_sd, strict=True)
    expanded.eval()
    return expanded


def expand_ndarrays_head(
    ndarrays: list[np.ndarray],
    new_num_classes: int,
    state_keys: list[str] | None = None,
    init_bias: float = -3.0,
    seed: int = 42,
) -> list[np.ndarray]:
    """Expand serialized Flower ndarray parameters dynamically from K to new_num_classes."""
    keys = state_keys if state_keys is not None else get_state_dict_keys()
    head_w_idx = keys.index("classifier.4.weight")
    head_b_idx = keys.index("classifier.4.bias")
    old_c = int(ndarrays[head_w_idx].shape[0])
    if new_num_classes <= old_c:
        return [a.copy() for a in ndarrays]

    rng = np.random.default_rng(seed + new_num_classes)
    out = [a.copy() for a in ndarrays]

    old_w = out[head_w_idx]
    extra_rows = new_num_classes - old_c
    new_w_rows = rng.normal(loc=0.0, scale=0.015, size=(extra_rows, old_w.shape[1])).astype(
        old_w.dtype
    )
    out[head_w_idx] = np.concatenate([old_w, new_w_rows], axis=0)

    old_b = out[head_b_idx]
    new_b_rows = np.full((extra_rows,), init_bias, dtype=old_b.dtype)
    out[head_b_idx] = np.concatenate([old_b, new_b_rows], axis=0)
    return out


def infer_num_classes_from_ndarrays(
    ndarrays: list[np.ndarray],
    state_keys: list[str] | None = None,
) -> int:
    keys = state_keys if state_keys is not None else get_state_dict_keys()
    head_b_idx = keys.index("classifier.4.bias")
    return int(ndarrays[head_b_idx].shape[0])


def get_state_dict_keys(model: BotnetGAT | None = None) -> list[str]:
    m = model if model is not None else create_botnet_gat(num_classes=BASE_NUM_CLASSES)
    return list(m.state_dict().keys())


def get_model_ndarrays(model: nn.Module) -> list[np.ndarray]:
    return [val.detach().cpu().numpy().copy() for _, val in model.state_dict().items()]


def set_model_ndarrays(model: nn.Module, parameters: Iterable[np.ndarray]) -> None:
    keys = list(model.state_dict().keys())
    params_list = list(parameters)
    if len(keys) != len(params_list):
        raise ValueError(
            f"Parameter count mismatch: expected {len(keys)}, got {len(params_list)}"
        )
    new_sd = OrderedDict(
        (k, torch.tensor(v, dtype=model.state_dict()[k].dtype))
        for k, v in zip(keys, params_list)
    )
    model.load_state_dict(new_sd, strict=True)


def compute_weight_delta_metrics(
    old_params: list[np.ndarray],
    new_params: list[np.ndarray],
    keys: list[str] | None = None,
) -> dict[str, object]:
    """Compute global L2 delta, per-group layer deltas, and base vs incremental head deltas.

    Handles shape expansion gracefully (e.g., old_params has 4 classes, new_params has 5).
    """
    key_names = keys if keys is not None else get_state_dict_keys()
    total_sq = 0.0
    inc_sq = 0.0
    layer_groups: dict[str, float] = {
        "encoders": 0.0,
        "gat1": 0.0,
        "gat2": 0.0,
        "classifier_hidden": 0.0,
        "classifier_head_base_4cls": 0.0,
        "classifier_head_incremental": 0.0,
    }
    total_bytes = 0

    for k, old_arr, new_arr in zip(key_names, old_params, new_params):
        total_bytes += new_arr.nbytes
        if k in ("classifier.4.weight", "classifier.4.bias"):
            new_f = new_arr.astype(np.float64)
            old_f = old_arr.astype(np.float64)
            common_c = min(old_f.shape[0], new_f.shape[0])
            base_c = min(BASE_NUM_CLASSES, common_c)

            diff_base = new_f[:base_c] - old_f[:base_c]
            old4_sq = float(np.sum(diff_base * diff_base))
            layer_groups["classifier_head_base_4cls"] += old4_sq
            total_sq += old4_sq

            if new_f.shape[0] > BASE_NUM_CLASSES:
                if old_f.shape[0] >= new_f.shape[0]:
                    diff_inc = new_f[BASE_NUM_CLASSES:] - old_f[BASE_NUM_CLASSES:]
                else:
                    # Compare shared incremental rows + magnitude of newly created rows
                    parts = []
                    if old_f.shape[0] > BASE_NUM_CLASSES:
                        parts.append(
                            new_f[BASE_NUM_CLASSES : old_f.shape[0]]
                            - old_f[BASE_NUM_CLASSES:]
                        )
                    parts.append(new_f[old_f.shape[0] :])
                    diff_inc = np.concatenate(parts, axis=0)
                c_inc_sq = float(np.sum(diff_inc * diff_inc))
                layer_groups["classifier_head_incremental"] += c_inc_sq
                inc_sq += c_inc_sq
                total_sq += c_inc_sq
            continue

        diff = new_arr.astype(np.float64) - old_arr.astype(np.float64)
        sq = float(np.sum(diff * diff))
        total_sq += sq

        if k.startswith(("node_encoder", "edge_encoder")):
            layer_groups["encoders"] += sq
        elif k.startswith(("gat1", "norm1")):
            layer_groups["gat1"] += sq
        elif k.startswith(("gat2", "norm2")):
            layer_groups["gat2"] += sq
        elif k.startswith(("classifier.0", "classifier.1")):
            layer_groups["classifier_hidden"] += sq

    return {
        "global_delta_l2": float(np.sqrt(total_sq)),
        "incremental_head_delta_l2": float(np.sqrt(inc_sq)),
        "layer_deltas": {k: round(float(np.sqrt(v)), 5) for k, v in layer_groups.items()},
        "payload_kb": round(total_bytes / 1024.0, 2),
    }


def encode_ndarrays_b64(ndarrays: list[np.ndarray]) -> str:
    """Serialize numpy parameter arrays into a compact base64 .npz payload for late-joiner sync."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **{f"p{i}": a for i, a in enumerate(ndarrays)})
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_ndarrays_b64(payload_b64: str) -> list[np.ndarray]:
    """Deserialize base64 .npz parameter payload back into numpy arrays."""
    raw = base64.b64decode(payload_b64.encode("ascii"))
    with np.load(io.BytesIO(raw)) as data:
        return [data[f"p{i}"].copy() for i in range(len(data.files))]
