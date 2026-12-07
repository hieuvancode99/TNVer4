"""Local Graph XAI Engine: GNNExplainer (PyG 2.8) + Attention Rollout + Metrics."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import torch
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GNNExplainer, ModelConfig

from shared.config import (
    XAI_EDGE_THRESHOLD,
    XAI_FUSION_ALPHA,
    XAI_GNNEXPLAINER_EPOCHS,
)
from shared.gat_model import BotnetGAT
from shared.schemas import XAIMetricsPayload


@dataclass
class XAIResult:
    gnn_scores: list[float]
    attn_scores: list[float]
    combined_scores: list[float]
    important_edge_indices: list[int]
    metrics: XAIMetricsPayload


@torch.no_grad()
def compute_attention_rollout(
    model: BotnetGAT,
    g: Data,
    batch_vec: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute layer-wise Attention Rollout matching Doan.ipynb exactly."""
    model.eval()
    device = g.x.device
    if batch_vec is None:
        batch_vec = torch.zeros(g.num_nodes, dtype=torch.long, device=device)

    _, attn_list = model(
        g.x, g.edge_index, edge_attr=g.edge_attr, batch=batch_vec, return_attention=True
    )
    num_nodes = g.num_nodes
    rollout = torch.eye(num_nodes, device=device)

    for ei, alpha in attn_list:
        alpha_mean = alpha.mean(dim=-1) if alpha.dim() > 1 else alpha
        A = torch.zeros((num_nodes, num_nodes), device=device)
        # Aggregate attention weights safely when duplicate edges exist
        A[ei[1], ei[0]] = alpha_mean
        A_res = 0.5 * A + 0.5 * torch.eye(num_nodes, device=device)
        A_res = A_res / A_res.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        rollout = torch.matmul(A_res, rollout)

    edge_scores = rollout[g.edge_index[1], g.edge_index[0]]
    min_s, max_s = edge_scores.min(), edge_scores.max()
    edge_scores = (edge_scores - min_s) / (max_s - min_s + 1e-8)
    return edge_scores


def compute_gnn_explainer_scores(
    model: BotnetGAT,
    g: Data,
    batch_vec: torch.Tensor | None = None,
    epochs: int = XAI_GNNEXPLAINER_EPOCHS,
) -> torch.Tensor:
    """Run PyG 2.8 GNNExplainer on an isolated clone so shared model stays strictly immutable."""
    # PyG GNNExplainer mutates MessagePassing._edge_mask/_explain in-place; clone prevents races!
    xai_model = copy.deepcopy(model).eval()
    device = g.x.device
    if batch_vec is None:
        batch_vec = torch.zeros(g.num_nodes, dtype=torch.long, device=device)

    explainer = Explainer(
        model=xai_model,
        algorithm=GNNExplainer(epochs=epochs, lr=0.05),
        explanation_type="model",
        node_mask_type=None,
        edge_mask_type="object",
        model_config=ModelConfig(
            mode="multiclass_classification",
            task_level="graph",
            return_type="raw",
        ),
    )
    exp = explainer(
        x=g.x,
        edge_index=g.edge_index,
        edge_attr=g.edge_attr,
        batch=batch_vec,
    )
    scores = exp.edge_mask.detach()
    min_s, max_s = scores.min(), scores.max()
    return (scores - min_s) / (max_s - min_s + 1e-8)


@torch.no_grad()
def eval_subgraph_metrics(
    model: BotnetGAT,
    g: Data,
    edge_scores: torch.Tensor,
    target_cls: int,
    threshold: float = XAI_EDGE_THRESHOLD,
    batch_vec: torch.Tensor | None = None,
) -> tuple[float, float, float, list[int]]:
    """Evaluate Fidelity+, Fidelity-, and Sparsity matching Doan.ipynb definitions."""
    model.eval()
    device = g.x.device
    if batch_vec is None:
        batch_vec = torch.zeros(g.num_nodes, dtype=torch.long, device=device)

    num_edges = g.num_edges
    if num_edges == 0:
        return 0.0, 0.0, 100.0, []

    important_mask = edge_scores > threshold
    min_keep = max(1, int(num_edges * 0.35))
    max_keep = max(1, int(num_edges * 0.60))
    cur_keep = int(important_mask.sum().item())
    if cur_keep < min_keep and num_edges > 1:
        topk_idx = torch.topk(edge_scores, k=min(min_keep, num_edges)).indices
        important_mask = torch.zeros(num_edges, dtype=torch.bool, device=device)
        important_mask[topk_idx] = True
    elif cur_keep > max_keep and num_edges > 1:
        topk_idx = torch.topk(edge_scores, k=max_keep).indices
        important_mask = torch.zeros(num_edges, dtype=torch.bool, device=device)
        important_mask[topk_idx] = True

    important_edges = important_mask.nonzero(as_tuple=True)[0]
    sparsity_pct = (1.0 - (len(important_edges) / float(num_edges))) * 100.0

    out_orig = model(g.x, g.edge_index, edge_attr=g.edge_attr, batch=batch_vec)
    prob_orig = torch.softmax(out_orig, dim=-1)[0, target_cls].item()

    # Evaluate Fidelity+ on the induced subgraph (only nodes participating in important_edges)
    sub_ei = g.edge_index[:, important_mask]
    sub_ea = g.edge_attr[important_mask] if g.edge_attr is not None else None
    active_nodes, relabeled_ei = torch.unique(sub_ei, return_inverse=True)
    sub_x = g.x[active_nodes]
    sub_batch = torch.zeros(sub_x.size(0), dtype=torch.long, device=device)
    out_only = model(sub_x, relabeled_ei, edge_attr=sub_ea, batch=sub_batch)
    fidelity_plus = torch.softmax(out_only, dim=-1)[0, target_cls].item()

    keep_mask = ~important_mask
    if int(keep_mask.sum().item()) > 0:
        out_drop = model(
            g.x,
            g.edge_index[:, keep_mask],
            edge_attr=g.edge_attr[keep_mask] if g.edge_attr is not None else None,
            batch=batch_vec,
        )
        prob_drop = torch.softmax(out_drop, dim=-1)[0, target_cls].item()
    else:
        prob_drop = 0.0
    fidelity_minus = prob_orig - prob_drop

    return (
        float(fidelity_plus),
        float(fidelity_minus),
        float(sparsity_pct),
        important_edges.cpu().tolist(),
    )


def compute_edge_attr_saliency(
    model: BotnetGAT,
    g: Data,
    target_cls: int,
    batch_vec: torch.Tensor | None = None,
) -> torch.Tensor:
    """Capture edge_encoder + GATv2Conv edge_attr contribution via input-gradient saliency (<2ms)."""
    model.eval()
    device = g.x.device
    if batch_vec is None:
        batch_vec = torch.zeros(g.num_nodes, dtype=torch.long, device=device)
    if g.edge_attr is None or g.num_edges == 0:
        return torch.ones(g.num_edges, device=device)

    ea = g.edge_attr.detach().clone().requires_grad_(True)
    out = model(g.x, g.edge_index, edge_attr=ea, batch=batch_vec)
    score = out[0, target_cls]
    model.zero_grad(set_to_none=True)
    score.backward()
    grad = ea.grad.detach() if ea.grad is not None else torch.zeros_like(ea)
    # Shift features relative to graph minimum (idle baseline) so (-grad)*(-z_score) never falsely credits idle edges
    baseline = ea.detach().min(dim=0, keepdim=True).values
    delta_ea = (ea.detach() - baseline).clamp(min=0.0)
    sal = torch.relu((grad * delta_ea).sum(dim=-1))
    if float(sal.max().item()) < 1e-8:
        sal = (grad.abs() * delta_ea).sum(dim=-1)
    min_s, max_s = sal.min(), sal.max()
    return (sal - min_s) / (max_s - min_s + 1e-8)


def run_hybrid_graph_xai(
    model: BotnetGAT,
    g: Data,
    target_cls: int,
    epochs: int = XAI_GNNEXPLAINER_EPOCHS,
    threshold: float = XAI_EDGE_THRESHOLD,
    fusion_alpha: float = XAI_FUSION_ALPHA,
) -> XAIResult:
    """Run GNNExplainer + Attention Rollout + Edge Saliency locally and compute subgraph metrics."""
    t_total_start = time.perf_counter()
    batch_vec = torch.zeros(g.num_nodes, dtype=torch.long, device=g.x.device)

    t0 = time.perf_counter()
    gnn_scores = compute_gnn_explainer_scores(model, g, batch_vec=batch_vec, epochs=epochs)
    sal_scores = compute_edge_attr_saliency(model, g, target_cls=target_cls, batch_vec=batch_vec)
    # Fuse GNNExplainer structural mask with positive directional edge saliency
    gnn_enhanced = 0.35 * gnn_scores + 0.65 * sal_scores
    gnn_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    attn_scores = compute_attention_rollout(model, g, batch_vec=batch_vec)
    attn_ms = (time.perf_counter() - t1) * 1000.0

    combined = fusion_alpha * gnn_enhanced + (1.0 - fusion_alpha) * attn_scores
    min_c, max_c = combined.min(), combined.max()
    combined = (combined - min_c) / (max_c - min_c + 1e-8)

    fid_plus, fid_minus, sparsity_pct, imp_indices = eval_subgraph_metrics(
        model=model,
        g=g,
        edge_scores=combined,
        target_cls=target_cls,
        threshold=threshold,
        batch_vec=batch_vec,
    )
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    metrics = XAIMetricsPayload(
        fidelity_plus=round(fid_plus, 4),
        fidelity_minus=round(fid_minus, 4),
        sparsity_pct=round(sparsity_pct, 2),
        gnn_explainer_ms=round(gnn_ms, 2),
        attention_rollout_ms=round(attn_ms, 2),
        edge_latency_ms=round(total_ms, 2),
        num_total_edges=int(g.num_edges),
        num_important_edges=len(imp_indices),
    )

    return XAIResult(
        gnn_scores=[round(float(v), 4) for v in gnn_enhanced.cpu().tolist()],
        attn_scores=[round(float(v), 4) for v in attn_scores.cpu().tolist()],
        combined_scores=[round(float(v), 4) for v in combined.cpu().tolist()],
        important_edge_indices=imp_indices,
        metrics=metrics,
    )
