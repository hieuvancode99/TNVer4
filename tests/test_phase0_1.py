"""Unit Tests: True 4-Class Base, Dynamic K->K+1 Head Expansion, Model-Based OOD, XAI & Privacy."""

import pytest
import torch

from shared.anonymizer import PrivacyLeakError, SubgraphAnonymizer
from shared.config import BASE_NUM_CLASSES, CLIENT_1_GRAPHS_PATH, CLIENT_2_GRAPHS_PATH
from shared.flow_extractor import (
    build_live_graph_from_packets,
    generate_kali_attack_packets,
)
from shared.gat_model import (
    compute_weight_delta_metrics,
    create_botnet_gat,
    expand_classifier_head,
    get_model_ndarrays,
    load_base_4cls_model,
    set_model_ndarrays,
)
from shared.ood_engine import compute_prototypes_from_graphs, score_ood
from shared.xai_engine import run_hybrid_graph_xai


def test_dynamic_expansion_4_to_5_to_6_preserves_base_predictions():
    m4 = load_base_4cls_model()
    assert m4.num_classes == BASE_NUM_CLASSES == 4

    m5 = expand_classifier_head(m4, new_num_classes=5)
    m6 = expand_classifier_head(m5, new_num_classes=6)
    assert m5.num_classes == 5 and m6.num_classes == 6

    graphs = torch.load(CLIENT_1_GRAPHS_PATH, map_location="cpu", weights_only=False)[:40]
    for g in graphs:
        with torch.no_grad():
            p4 = m4(g.x, g.edge_index, g.edge_attr).argmax(dim=-1).item()
            p5 = m5(g.x, g.edge_index, g.edge_attr).argmax(dim=-1).item()
            p6 = m6(g.x, g.edge_index, g.edge_attr).argmax(dim=-1).item()
        assert p4 == p5 == p6, "Dynamic expansion must preserve base 4-class predictions 100%"
        assert p5 < 4 and p6 < 4, "Unseen expanded classes must not fire before FL training"


def test_model_based_ood_prototype_distance_catches_overconfident_unseen_attacks():
    """Verify OOD catches unseen Kali attacks via latent Prototype Distance even when Softmax is >95%."""
    m4 = load_base_4cls_model()
    c1_graphs = torch.load(CLIENT_1_GRAPHS_PATH, map_location="cpu", weights_only=False)
    buckets: dict[tuple[int, str], list] = {}
    test_graphs = []
    for g in c1_graphs:
        if getattr(g, "split", "train") == "test":
            test_graphs.append(g)
        else:
            buckets.setdefault((int(g.y.item()), "base"), []).append(g)

    proto_bank = compute_prototypes_from_graphs(m4, buckets)
    assert len(proto_bank.entries) >= 3

    # In-distribution test samples should have low OOD false-positive rate
    in_dist_ood = 0
    for g in test_graphs[:60]:
        with torch.no_grad():
            logits, emb = m4(g.x, g.edge_index, g.edge_attr, return_embedding=True)
        res = score_ood(logits[0], emb[0], proto_bank)
        if res.is_ood:
            in_dist_ood += 1
    assert in_dist_ood / 60.0 <= 0.10, f"Too many in-distribution OOD false positives: {in_dist_ood}/60"

    # Unseen Kali attacks (Slowloris, SYN burst, BruteForce) MUST all be flagged as OOD!
    for style in ("slowloris", "syn_burst", "brute_force"):
        pkts = generate_kali_attack_packets(attack_style=style, dst_port=9001, base_ts=1000.0)
        g_kali, _ = build_live_graph_from_packets(pkts, domain="smart_home", seed=42)
        with torch.no_grad():
            logits, emb = m4(g_kali.x, g_kali.edge_index, g_kali.edge_attr, return_embedding=True)
        res = score_ood(logits[0], emb[0], proto_bank)
        assert res.is_ood is True, f"Model-based OOD missed unseen Kali {style}: {res}"
        assert res.min_prototype_dist >= 0.19


def test_ndarray_roundtrip_and_dynamic_weight_delta():
    m4 = load_base_4cls_model()
    w4 = get_model_ndarrays(m4)

    m5 = expand_classifier_head(m4, new_num_classes=5)
    with torch.no_grad():
        m5.classifier[4].weight[4] += 0.25
    w5 = get_model_ndarrays(m5)

    # Delta handles 4->5 expansion cleanly
    delta = compute_weight_delta_metrics(w4, w5)
    assert delta["incremental_head_delta_l2"] > 1.0
    assert delta["layer_deltas"]["classifier_head_base_4cls"] == 0.0
    assert delta["payload_kb"] > 100.0

    m5_copy = create_botnet_gat(num_classes=5)
    set_model_ndarrays(m5_copy, w5)
    assert m5_copy.num_classes == 5


def test_xai_engine_and_anonymizer_zero_leakage():
    model = load_base_4cls_model()
    graphs = torch.load(CLIENT_2_GRAPHS_PATH, map_location="cpu", weights_only=False)
    atk_graph = next(g for g in graphs if g.y.item() in (2, 3))

    xai = run_hybrid_graph_xai(model, atk_graph, target_cls=int(atk_graph.y.item()), epochs=25)
    assert 0.0 <= xai.metrics.sparsity_pct <= 100.0
    assert 0.0 <= xai.metrics.fidelity_plus <= 1.0
    assert xai.metrics.edge_latency_ms > 0.0
    assert len(xai.important_edge_indices) >= 1

    anon = SubgraphAnonymizer(domain="smart_factory")
    subgraph, audit = anon.anonymize_subgraph(atk_graph, xai)
    assert audit.anonymized is True
    assert audit.raw_ip_leaked is False
    assert len(subgraph.nodes) >= 2
    assert len(subgraph.edges) >= 1
    assert all(n.id.startswith("SF_NODE_") for n in subgraph.nodes)

    with pytest.raises(PrivacyLeakError):
        SubgraphAnonymizer.verify_zero_leakage({"leak": "192.168.56.101"})
    with pytest.raises(PrivacyLeakError):
        SubgraphAnonymizer.verify_zero_leakage({"leak_v6": "fe80::250:56ff:febe:89ee"})


def test_single_kali_ip_collapses_to_one_attacker_node_with_normal_context():
    """Verify 1 Kali IP opening many ports renders as 1 Attacker node + 1 Gateway + Normal IoT context."""
    model = load_base_4cls_model()
    pkts = generate_kali_attack_packets(
        attack_style="brute_force",
        src_ip="172.16.1.13",
        dst_ip="172.16.1.1",
        dst_port=9001,
        num_packets=44,
        base_ts=1000.0,
    )
    g, _ = build_live_graph_from_packets(pkts, domain="smart_home", seed=42)
    xai = run_hybrid_graph_xai(model, g, target_cls=1, epochs=25)

    anon = SubgraphAnonymizer(domain="smart_home")
    local_sub, cloud_sub, audit = anon.build_dual_subgraphs(g, xai)

    # Exactly 1 physical attacker node (NOT 10+ port-bucket blobs!)
    attackers_local = [n for n in local_sub.nodes if n.role == "attacker_source"]
    gateways_local = [n for n in local_sub.nodes if n.role == "target_gateway"]
    normals_local = [n for n in local_sub.nodes if n.role == "normal_iot"]

    assert len(attackers_local) == 1, f"1 Kali IP must produce 1 attacker node, got {attackers_local}"
    assert len(gateways_local) == 1
    assert len(normals_local) >= 1
    assert "172.16.1.13" in attackers_local[0].label
    assert "172.16.1.1" in gateways_local[0].label
    assert "172.16.1.13" in local_sub.explanation_text

    # Cloud subgraph MUST NOT contain any raw IP
    assert audit.raw_ip_leaked is False
    assert "172.16.1.13" not in cloud_sub.model_dump_json()
    assert "172.16.1.1" not in cloud_sub.model_dump_json()
    assert len([n for n in cloud_sub.nodes if n.role == "attacker_source"]) == 1


def test_flow_extractor_port_invariance():
    pkts_c1 = generate_kali_attack_packets(
        attack_style="slowloris", dst_ip="192.168.56.1", dst_port=9001, base_ts=100.0
    )
    pkts_c2 = generate_kali_attack_packets(
        attack_style="slowloris", dst_ip="192.168.56.2", dst_port=9002, base_ts=100.0
    )
    g1, stats1 = build_live_graph_from_packets(pkts_c1, domain="smart_home", seed=42)
    g2, stats2 = build_live_graph_from_packets(pkts_c2, domain="smart_factory", seed=42)

    assert g1.x.shape[1] == 4 and g1.edge_attr.shape[1] == 10
    assert g2.x.shape[1] == 4 and g2.edge_attr.shape[1] == 10
    assert torch.allclose(g1.edge_attr, g2.edge_attr, atol=1e-5)
    assert stats1["slow_http_ratio"] == stats2["slow_http_ratio"] == 1.0
