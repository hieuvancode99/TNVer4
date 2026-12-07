"""Dual-Branch FL Verification: Thread-Safety, Branch A (4-Class Drift), Branch B (4->5 FCIL) & Privacy."""

import json
import threading
import time
from unittest.mock import patch

import flwr as fl
import torch
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from edge_client.defense_worker import LiveDefenseWorker
from edge_client.fl_worker import IoTGATFlowerClient
from edge_client.model_store import ThreadSafeModelStore
from edge_client.replay_buffer import ExperienceReplayBuffer
from server.fl_control import AutoEventGate, GlobalSchemaRegistry
from server.strategy import DynamicFedAvgStrategy
from shared.config import CLIENT_1_GRAPHS_PATH, CLIENT_2_GRAPHS_PATH
from shared.flow_extractor import (
    build_live_graph_from_packets,
    generate_kali_attack_packets,
)
from shared.ood_engine import compute_prototypes_from_graphs


def _make_edge_stack(client_id: str, domain: str, graphs_path):
    buf = ExperienceReplayBuffer(graphs_path)
    store = ThreadSafeModelStore()
    m0, _, _, _, _ = store.get_inference_snapshot()
    protos = compute_prototypes_from_graphs(m0, buf.get_prototype_buckets(base_only=True))
    store.set_prototype_bank(protos)

    defense = LiveDefenseWorker(
        client_id=client_id,
        domain=domain,
        server_http_url="http://127.0.0.1:59999",
        model_store=store,
        replay_buffer=buf,
        auto_trigger_threshold=5,
        rounds_per_session=3,
    )
    fl_client = IoTGATFlowerClient(
        client_id=client_id,
        domain=domain,
        model_store=store,
        replay_buffer=buf,
        on_session_completed=defense.on_fl_session_completed,
    )
    return store, buf, defense, fl_client


def _run_multi_round_fl_session(
    strategy: DynamicFedAvgStrategy,
    fl_c1: IoTGATFlowerClient,
    fl_c2: IoTGATFlowerClient,
    num_rounds: int = 3,
    local_epochs: int = 4,
    branch_mode: str = "DRIFT_EXISTING_CLASS",
):
    """Execute R genuine federated communication rounds (fit -> FedAvg/FedRS -> evaluate/hot-reload)."""
    strategy.ensure_head_matches_schema()
    schema = strategy.schema_registry.get_state()
    last_evals = (None, None)

    for r in range(1, num_rounds + 1):
        strategy._active_round_cfg = {
            "session_id": 1,
            "round_in_session": r,
            "total_rounds_in_session": num_rounds,
            "branch_mode": branch_mode,
            "trigger_mode": "EVENT_DRIVEN_HITL",
            "triggered_by": "client1",
        }
        strategy.control_gate.current_round += 1
        cur_nd = strategy.get_latest_global_ndarrays()
        fit_cfg = {
            "server_round": r,
            "session_id": 1,
            "round_in_session": r,
            "total_rounds_in_session": num_rounds,
            "local_epochs": local_epochs,
            "learning_rate": 0.0025,
            "num_classes": schema.num_classes,
            "class_names_json": json.dumps(schema.class_names),
            "prototypes_json": json.dumps(strategy.get_global_prototypes().to_list()),
        }
        w1, n1, m1 = fl_c1.fit(cur_nd, fit_cfg)
        w2, n2, m2 = fl_c2.fit(cur_nd, fit_cfg)

        r1 = fl.common.FitRes(
            status=fl.common.Status(code=fl.common.Code.OK, message="ok"),
            parameters=ndarrays_to_parameters(w1),
            num_examples=n1,
            metrics=m1,
        )
        r2 = fl.common.FitRes(
            status=fl.common.Status(code=fl.common.Code.OK, message="ok"),
            parameters=ndarrays_to_parameters(w2),
            num_examples=n2,
            metrics=m2,
        )
        agg_params, agg_metrics = strategy.aggregate_fit(
            server_round=r,
            results=[(None, r1), (None, r2)],  # type: ignore[list-item]
            failures=[],
        )
        assert agg_params is not None
        global_next = parameters_to_ndarrays(agg_params)

        eval_cfg = {
            "server_round": r,
            "session_id": 1,
            "round_in_session": r,
            "total_rounds_in_session": num_rounds,
            "new_model_version": int(agg_metrics["new_model_version"]),
            "schema_version": schema.schema_version,
            "num_classes": schema.num_classes,
            "class_names_json": json.dumps(schema.class_names),
            "prototypes_json": json.dumps(strategy.get_global_prototypes().to_list()),
        }
        _, _, ev1 = fl_c1.evaluate(global_next, eval_cfg)
        _, _, ev2 = fl_c2.evaluate(global_next, eval_cfg)
        last_evals = (ev1, ev2)
    return last_evals


def test_model_store_concurrency_across_dynamic_4_to_5_hot_reload():
    store = ThreadSafeModelStore()
    graphs = torch.load(CLIENT_1_GRAPHS_PATH, map_location="cpu", weights_only=False)[:15]
    errors: list[Exception] = []
    inferences_done = [0]

    def thread1_inference():
        try:
            for i in range(30):
                model, _, _, _, _ = store.get_inference_snapshot()
                g = graphs[i % len(graphs)]
                with torch.no_grad():
                    _ = model(g.x, g.edge_index, edge_attr=g.edge_attr)
                inferences_done[0] += 1
        except Exception as exc:
            errors.append(exc)

    def thread2_fl_hot_reload():
        try:
            for step in range(4):
                target_c = 5 if step >= 2 else 4
                shadow, _ = store.clone_for_training(target_num_classes=target_c)
                nds = [v.detach().cpu().numpy() for _, v in shadow.state_dict().items()]
                names = ["Normal", "DDoS", "DoS", "Reconnaissance"] + (
                    ["SlowHTTP_Flood"] if target_c == 5 else []
                )
                store.commit_global_weights(nds, class_names=names, schema_version=2 if target_c == 5 else 1)
                time.sleep(0.01)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=thread1_inference)
    t2 = threading.Thread(target=thread2_fl_hot_reload)
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)

    assert not errors, f"Concurrency errors occurred: {errors}"
    assert inferences_done[0] == 30
    assert store.version == 5
    assert store.num_classes == 5
    assert store.last_swap_ms < 5.0


def test_branch_a_4class_drift_adaptation_multi_round_fedavg():
    """SCENARIO A: Keep strictly 4 classes; SOC assigns OOD Kali variant to DoS (2) -> 3-round FedAvg -> Client 2 detects DoS!"""
    store_c1, buf_c1, def_c1, fl_c1 = _make_edge_stack("client1", "smart_home", CLIENT_1_GRAPHS_PATH)
    store_c2, buf_c2, def_c2, fl_c2 = _make_edge_stack("client2", "smart_factory", CLIENT_2_GRAPHS_PATH)

    # Verify strict Zero-Raw-Data on live path: requests.post is NEVER called for Cloud XAI benchmark!
    with patch("edge_client.defense_worker.requests.post") as mock_post:
        # Burst 1 hits Client 1 -> flagged as Unknown_OOD and quarantined (strict HITL: 0 auto-added!)
        pkts0 = generate_kali_attack_packets(attack_style="slowloris", dst_port=9001, base_ts=1000.0)
        g0, st0 = build_live_graph_from_packets(pkts0, domain="smart_home", seed=100)
        r0 = def_c1.process_graph(g0, live_stats=st0, source_mode="live_kali")
        assert r0["prediction"]["is_ood"] is True
        assert len(def_c1.pending_ood) == 1
        assert buf_c1.get_counts()["confirmed_buffer_count"] == 0, "Strict HITL must NOT auto-label before SOC!"
        mock_post.assert_not_called()

        # SOC Analyst chooses Branch A: assign to existing class 2 (DoS)
        triage_res = def_c1.apply_soc_triage(
            branch_mode="DRIFT_EXISTING_CLASS",
            target_class_id=2,
            target_class_name="DoS",
            variant_tag="variant:Slowloris_DoS",
            trigger_fl_if_ready=False,
        )
        assert triage_res["confirmed_count"] == 1
        assert len(def_c1.pending_ood) == 0

        # Next 4 bursts match SOC-approved cluster anchor -> auto-collected into local buffer (5 total)
        for i in range(1, 5):
            pkts = generate_kali_attack_packets(attack_style="slowloris", dst_port=9001, base_ts=1000.0 + i * 2.0)
            g, st = build_live_graph_from_packets(pkts, domain="smart_home", seed=100 + i)
            def_c1.process_graph(g, live_stats=st, source_mode="live_kali")

    assert buf_c1.get_counts()["confirmed_buffer_count"] == 5
    assert buf_c2.get_counts()["confirmed_buffer_count"] == 0

    # Run 3-round pure sample-weighted FedAvg session (model STAYS strictly 4 classes!)
    reg = GlobalSchemaRegistry()
    gate = AutoEventGate(schema_registry=reg, cooldown_sec=0.1)
    strategy = DynamicFedAvgStrategy(control_gate=gate, min_clients=2)
    _, ev2 = _run_multi_round_fl_session(
        strategy, fl_c1, fl_c2, num_rounds=3, local_epochs=4, branch_mode="DRIFT_EXISTING_CLASS"
    )

    assert store_c1.num_classes == 4 and store_c2.num_classes == 4
    assert store_c2.version == 4  # v1 -> v2 -> v3 -> v4 (3 rounds)
    assert ev2["eval_acc_base"] >= 78.0, f"Base 4-class accuracy degraded on Client 2: {ev2}"

    # Attack hits UNSEEN Client 2 (:9002) -> MUST classify as DoS (class 2) and IN-DISTRIBUTION!
    pkts_c2 = generate_kali_attack_packets(attack_style="slowloris", dst_port=9002, base_ts=2000.0)
    g_c2, st_c2 = build_live_graph_from_packets(pkts_c2, domain="smart_factory", seed=999)
    res_c2 = def_c2.process_graph(g_c2, live_stats=st_c2, source_mode="live_kali")

    print(
        f"\n[BRANCH A: 4-CLASS DRIFT RESULT] Client 2 (0 local samples) predicted: "
        f"{res_c2['prediction']['label']} (cls={res_c2['prediction']['class_id']}, "
        f"conf={res_c2['prediction']['confidence']:.3f}, is_ood={res_c2['prediction']['is_ood']}, "
        f"proto_dist={res_c2['prediction']['min_prototype_dist']:.3f}) | Base Acc={ev2['eval_acc_base']}%"
    )
    assert res_c2["prediction"]["class_id"] == 2, f"Expected DoS (2), got {res_c2['prediction']}"
    assert res_c2["prediction"]["is_ood"] is False, f"Variant prototype should make Client 2 In-Distribution! {res_c2['prediction']}"
    assert res_c2["prediction"]["confidence"] >= 0.70
    assert res_c2["privacy_audit"]["raw_ip_leaked"] is False


def test_branch_b_dynamic_fcil_4_to_5_multi_round_fedavg_fedrs():
    """SCENARIO B: Dynamic FCIL 4 -> 5; SOC registers 'BruteForce_Attack' (4) -> 3-round FedAvg+FedRS -> Client 2 detects it!"""
    store_c1, buf_c1, def_c1, fl_c1 = _make_edge_stack("client1", "smart_home", CLIENT_1_GRAPHS_PATH)
    store_c2, buf_c2, def_c2, fl_c2 = _make_edge_stack("client2", "smart_factory", CLIENT_2_GRAPHS_PATH)

    # 5 bursts of a brand-new attack family (brute_force) arrive at Client 1 -> quarantined as OOD
    for i in range(5):
        pkts = generate_kali_attack_packets(attack_style="brute_force", dst_port=9001, base_ts=3000.0 + i * 2.0)
        g, st = build_live_graph_from_packets(pkts, domain="smart_home", seed=200 + i)
        res = def_c1.process_graph(g, live_stats=st, source_mode="live_kali")
        assert res["prediction"]["is_ood"] is True
    assert len(def_c1.pending_ood) == 5

    # SOC Analyst chooses Branch B: Register Class #4 'BruteForce_Attack' in Global Schema Registry
    reg = GlobalSchemaRegistry()
    new_cid, created, schema_state = reg.register_new_class("BruteForce_Attack")
    assert new_cid == 4 and created is True and schema_state.num_classes == 5

    def_c1.apply_soc_triage(
        branch_mode="FCIL_NEW_CLASS",
        target_class_id=new_cid,
        target_class_name="BruteForce_Attack",
        trigger_fl_if_ready=False,
        class_names=schema_state.class_names,
        schema_version=schema_state.schema_version,
    )
    assert buf_c1.get_counts()["confirmed_buffer_count"] == 5
    assert buf_c2.get_counts()["confirmed_buffer_count"] == 0

    # Run 3-round Dynamic FCIL session (True FedAvg n_k/N + FedRS Masked Head + Prototype Sync)
    gate = AutoEventGate(schema_registry=reg, cooldown_sec=0.1)
    strategy = DynamicFedAvgStrategy(control_gate=gate, min_clients=2)
    _, ev2 = _run_multi_round_fl_session(
        strategy, fl_c1, fl_c2, num_rounds=3, local_epochs=4, branch_mode="FCIL_NEW_CLASS"
    )

    assert store_c1.num_classes == 5 and store_c2.num_classes == 5
    assert store_c2.class_names[4] == "BruteForce_Attack"
    assert store_c2.version == 4
    assert ev2["eval_acc_base"] >= 78.0, f"Base 4-class accuracy degraded on Client 2: {ev2}"
    assert buf_c2.get_counts()["confirmed_buffer_count"] == 0, "Client 2 STILL has 0 local samples!"

    # Same BruteForce attack hits UNSEEN Client 2 (:9002) -> MUST classify as BruteForce_Attack (4) & In-Distribution!
    pkts_c2 = generate_kali_attack_packets(attack_style="brute_force", dst_port=9002, base_ts=4000.0)
    g_c2, st_c2 = build_live_graph_from_packets(pkts_c2, domain="smart_factory", seed=888)
    res_c2 = def_c2.process_graph(g_c2, live_stats=st_c2, source_mode="live_kali")

    print(
        f"\n[BRANCH B: DYNAMIC 4->5 FCIL RESULT] Client 2 (0 local samples) predicted: "
        f"{res_c2['prediction']['label']} (cls={res_c2['prediction']['class_id']}, "
        f"conf={res_c2['prediction']['confidence']:.3f}, is_ood={res_c2['prediction']['is_ood']}, "
        f"proto_dist={res_c2['prediction']['min_prototype_dist']:.3f}) | Base Acc={ev2['eval_acc_base']}%"
    )
    assert res_c2["prediction"]["class_id"] == 4, f"Expected BruteForce_Attack (4), got {res_c2['prediction']}"
    assert res_c2["prediction"]["label"] == "BruteForce_Attack"
    assert res_c2["prediction"]["is_ood"] is False
    assert res_c2["prediction"]["confidence"] >= 0.70
    assert res_c2["privacy_audit"]["raw_ip_leaked"] is False
    assert res_c2["xai_metrics"]["cloud_latency_ms"] is None, "Live path must NOT invoke Cloud XAI benchmark!"


def test_sequential_fcil_4_to_5_bruteforce_then_6_slowloris_on_client2():
    """REGRESSION TEST (User's exact scenario):
    1. Client 1 sees BruteForce -> OOD -> Branch B registers Class #4 -> 3-round FL -> Client 2 detects BruteForce.
    2. Client 2 then gets attacked by Slowloris -> MUST trigger OOD (NOT collapse into BruteForce!) ->
       Branch B registers Class #5 -> 3-round FL -> BOTH clients detect BOTH BruteForce (4) & Slowloris (5)
       with zero forgetting of Base 0..3, while a 3rd unseen attack (SYN burst) STILL triggers OOD!
    """
    store_c1, buf_c1, def_c1, fl_c1 = _make_edge_stack("client1", "smart_home", CLIENT_1_GRAPHS_PATH)
    store_c2, buf_c2, def_c2, fl_c2 = _make_edge_stack("client2", "smart_factory", CLIENT_2_GRAPHS_PATH)

    # --- SESSION 1: BruteForce hits Client 1 -> Dynamic 4 -> 5 ---
    for i in range(5):
        pkts = generate_kali_attack_packets(
            attack_style="brute_force", dst_port=9001, num_packets=36, base_ts=3000.0 + i * 2.0
        )
        g, st = build_live_graph_from_packets(pkts, domain="smart_home", seed=300 + i)
        res = def_c1.process_graph(g, live_stats=st, source_mode="live_kali")
        assert res["prediction"]["is_ood"] is True, f"BruteForce burst {i} missed OOD: {res['prediction']}"
    assert len(def_c1.pending_ood) == 5

    reg = GlobalSchemaRegistry()
    cid4, created4, sch4 = reg.register_new_class("BruteForce_Attack")
    assert cid4 == 4 and created4 is True and sch4.num_classes == 5

    def_c1.apply_soc_triage(
        branch_mode="FCIL_NEW_CLASS",
        target_class_id=cid4,
        target_class_name="BruteForce_Attack",
        trigger_fl_if_ready=False,
        class_names=sch4.class_names,
        schema_version=sch4.schema_version,
    )

    gate = AutoEventGate(schema_registry=reg, cooldown_sec=0.1)
    strategy = DynamicFedAvgStrategy(control_gate=gate, min_clients=2)
    _, ev2_s1 = _run_multi_round_fl_session(
        strategy, fl_c1, fl_c2, num_rounds=3, local_epochs=4, branch_mode="FCIL_NEW_CLASS"
    )
    assert store_c2.num_classes == 5 and store_c2.version == 4
    assert ev2_s1["eval_acc_base"] >= 78.0

    # Verify Client 2 recognizes BruteForce (both 36-pkt dry-run AND 18-pkt live window) as In-Distribution!
    for npkt, seed in ((36, 401), (18, 402)):
        pkts_bf_c2 = generate_kali_attack_packets(
            attack_style="brute_force", dst_port=9002, num_packets=npkt, base_ts=4100.0 + npkt
        )
        g_bf_c2, st_bf_c2 = build_live_graph_from_packets(pkts_bf_c2, domain="smart_factory", seed=seed)
        r_bf_c2 = def_c2.process_graph(g_bf_c2, live_stats=st_bf_c2, source_mode="live_kali")
        assert r_bf_c2["prediction"]["class_id"] == 4, f"Client 2 misclassified BruteForce (n={npkt}): {r_bf_c2['prediction']}"
        assert r_bf_c2["prediction"]["is_ood"] is False, f"Client 2 falsely OOD-flagged BruteForce (n={npkt}): {r_bf_c2['prediction']}"

    # --- SESSION 2: Slowloris hits Client 2 -> MUST BE CAUGHT AS OOD & EXPAND 5 -> 6 ---
    assert len(def_c2.pending_ood) == 0
    for i in range(5):
        npkt = 18 if i % 2 == 0 else 36
        pkts_sl = generate_kali_attack_packets(
            attack_style="slowloris", dst_port=9002, num_packets=npkt, base_ts=5000.0 + i * 2.0
        )
        g_sl, st_sl = build_live_graph_from_packets(pkts_sl, domain="smart_factory", seed=500 + i)
        r_sl = def_c2.process_graph(g_sl, live_stats=st_sl, source_mode="live_kali")
        assert r_sl["prediction"]["is_ood"] is True, (
            f"Slowloris burst {i} (n={npkt}) collapsed into BruteForce instead of triggering OOD! "
            f"{r_sl['prediction']}"
        )
    assert len(def_c2.pending_ood) == 5

    # SOC registers Class #5 'Slowloris_Flood' -> Dynamic 5 -> 6!
    cid5, created5, sch5 = reg.register_new_class("Slowloris_Flood")
    assert cid5 == 5 and created5 is True and sch5.num_classes == 6

    def_c2.apply_soc_triage(
        branch_mode="FCIL_NEW_CLASS",
        target_class_id=cid5,
        target_class_name="Slowloris_Flood",
        trigger_fl_if_ready=False,
        class_names=sch5.class_names,
        schema_version=sch5.schema_version,
    )
    assert buf_c2.get_counts()["confirmed_buffer_count"] == 5

    ev1_s2, ev2_s2 = _run_multi_round_fl_session(
        strategy, fl_c1, fl_c2, num_rounds=3, local_epochs=4, branch_mode="FCIL_NEW_CLASS"
    )
    assert store_c1.num_classes == 6 and store_c2.num_classes == 6
    assert store_c1.version == 7 and store_c2.version == 7
    assert ev1_s2["eval_acc_base"] >= 78.0 and ev2_s2["eval_acc_base"] >= 78.0

    # Verify cross-client zero-day transfer BOTH ways without catastrophic forgetting!
    # 1. Client 1 (0 local Slowloris samples) detects Slowloris (cls=5, In-Distribution)
    pkts_sl_c1 = generate_kali_attack_packets("slowloris", dst_port=9001, num_packets=36, base_ts=6100.0)
    g_sl_c1, st_sl_c1 = build_live_graph_from_packets(pkts_sl_c1, domain="smart_home", seed=601)
    r_sl_c1 = def_c1.process_graph(g_sl_c1, live_stats=st_sl_c1, source_mode="live_kali")

    # 2. Client 2 (0 local BruteForce samples) STILL detects BruteForce (cls=4, In-Distribution)
    pkts_bf_c2_post = generate_kali_attack_packets("brute_force", dst_port=9002, num_packets=36, base_ts=6200.0)
    g_bf_c2_post, st_bf_c2_post = build_live_graph_from_packets(pkts_bf_c2_post, domain="smart_factory", seed=602)
    r_bf_c2_post = def_c2.process_graph(g_bf_c2_post, live_stats=st_bf_c2_post, source_mode="live_kali")

    # 3. A 3rd unseen attack (SYN burst) STILL triggers OOD (ready for 6 -> 7!)
    pkts_syn = generate_kali_attack_packets("syn_burst", dst_port=9001, num_packets=36, base_ts=6300.0)
    g_syn, st_syn = build_live_graph_from_packets(pkts_syn, domain="smart_home", seed=603)
    r_syn = def_c1.process_graph(g_syn, live_stats=st_syn, source_mode="live_kali")

    print(
        f"\n[SEQUENTIAL 4->5->6 RESULT]\n"
        f"  C1 (0 Slowloris) -> {r_sl_c1['prediction']['label']} (cls={r_sl_c1['prediction']['class_id']}, "
        f"conf={r_sl_c1['prediction']['confidence']:.3f}, is_ood={r_sl_c1['prediction']['is_ood']})\n"
        f"  C2 (0 BruteForce) -> {r_bf_c2_post['prediction']['label']} (cls={r_bf_c2_post['prediction']['class_id']}, "
        f"conf={r_bf_c2_post['prediction']['confidence']:.3f}, is_ood={r_bf_c2_post['prediction']['is_ood']})\n"
        f"  3rd Unseen SYN Burst -> {r_syn['prediction']['label']} (is_ood={r_syn['prediction']['is_ood']}, "
        f"reason={r_syn['prediction']['ood_reason']})\n"
        f"  Base Acc: C1={ev1_s2['eval_acc_base']}% | C2={ev2_s2['eval_acc_base']}%"
    )

    assert r_sl_c1["prediction"]["class_id"] == 5 and r_sl_c1["prediction"]["label"] == "Slowloris_Flood"
    assert r_sl_c1["prediction"]["is_ood"] is False and r_sl_c1["prediction"]["confidence"] >= 0.70

    assert r_bf_c2_post["prediction"]["class_id"] == 4 and r_bf_c2_post["prediction"]["label"] == "BruteForce_Attack"
    assert r_bf_c2_post["prediction"]["is_ood"] is False and r_bf_c2_post["prediction"]["confidence"] >= 0.70

    assert r_syn["prediction"]["is_ood"] is True, f"3rd unseen attack SYN burst missed OOD: {r_syn['prediction']}"

    # Verify SOC manual override moves recent In-Distribution sample into pending_ood
    before_pend = len(def_c2.pending_ood)
    ov = def_c2.quarantine_recent_as_ood(count=1)
    assert ov["moved_count"] == 1
    assert len(def_c2.pending_ood) == before_pend + 1
