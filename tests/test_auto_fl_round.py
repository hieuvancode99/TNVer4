"""Server FL Tests: GlobalSchemaRegistry, Multi-Round Session Gate, True FedAvg (n_k/N) + FedRS & Sync."""

import json
import threading
import time

import flwr as fl
import numpy as np
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from server.fl_control import AutoEventGate, GlobalSchemaRegistry
from server.strategy import DynamicFedAvgStrategy, decode_ndarrays_b64
from shared.schemas import AutoFLSignalRequest


def test_global_schema_registry_prevents_class_id_collision():
    reg = GlobalSchemaRegistry()
    assert reg.num_classes == 4
    assert reg.class_names == ["Normal", "DDoS", "DoS", "Reconnaissance"]

    cid4, created, state = reg.register_new_class("SlowHTTP Flood")
    assert cid4 == 4 and created is True and state.num_classes == 5
    assert state.class_names[4] == "SlowHTTP_Flood"

    # Case-insensitive duplicate returns existing ID without creating a duplicate class
    cid_dup, created_dup, state2 = reg.register_new_class("slowhttp_flood")
    assert cid_dup == 4 and created_dup is False and state2.num_classes == 5

    cid5, created5, state3 = reg.register_new_class("BruteForce")
    assert cid5 == 5 and created5 is True and state3.num_classes == 6

    reg.reset()
    assert reg.num_classes == 4 and reg.schema_version == 1


def test_multi_round_session_gate_releases_exact_rounds():
    gate = AutoEventGate(cooldown_sec=0.2)
    released = []

    def waiter():
        for _ in range(3):
            cfg = gate.wait_for_trigger(poll_sec=0.05)
            released.append(cfg)

    t = threading.Thread(target=waiter, daemon=True)
    t.start()
    time.sleep(0.1)
    assert len(released) == 0

    ok, _ = gate.request_auto_trigger(
        AutoFLSignalRequest(
            client_id="client1",
            domain="smart_home",
            target_class_id=2,
            target_class_name="DoS",
            branch_mode="DRIFT_EXISTING_CLASS",
            new_samples_count=5,
            model_version=1,
            rounds_per_session=3,
        )
    )
    assert ok is True
    t.join(timeout=2.0)
    assert len(released) == 3
    assert [r["round_in_session"] for r in released] == [1, 2, 3]
    assert all(r["total_rounds_in_session"] == 3 for r in released)


def test_true_sample_weighted_fedavg_and_fedrs_masked_incremental_head():
    """Verify backbone & base 4 classes use EXACT n_k/sum(n_j) while incremental row 4 uses FedRS mask."""
    reg = GlobalSchemaRegistry()
    reg.register_new_class("SlowHTTP_Flood")  # Class 4 -> 5 classes total
    gate = AutoEventGate(schema_registry=reg, cooldown_sec=0.1)
    strategy = DynamicFedAvgStrategy(control_gate=gate, min_clients=2)
    assert strategy.ensure_head_matches_schema() is True

    base_nd = strategy.get_latest_global_ndarrays()
    head_w_idx = strategy._head_w_idx
    head_b_idx = strategy._head_b_idx

    # Client 1 (n=60) has classes [0, 2, 3, 4]; sets backbone layer 0 to +1.0 and row 4 to +2.0
    c1_nd = [a.copy() for a in base_nd]
    c1_nd[0].fill(1.0)
    c1_nd[head_w_idx][:4] = 1.0
    c1_nd[head_w_idx][4] = 2.0
    c1_nd[head_b_idx][4] = 1.5

    # Client 2 (n=40) has ONLY [0, 2, 3]; sets backbone layer 0 to +3.0 and tries to overwrite row 4 to -5.0
    c2_nd = [a.copy() for a in base_nd]
    c2_nd[0].fill(3.0)
    c2_nd[head_w_idx][:4] = 3.0
    c2_nd[head_w_idx][4] = -5.0
    c2_nd[head_b_idx][4] = -5.0

    fit_res_1 = fl.common.FitRes(
        status=fl.common.Status(code=fl.common.Code.OK, message="ok"),
        parameters=ndarrays_to_parameters(c1_nd),
        num_examples=60,
        metrics={
            "client_id": "client1",
            "domain": "smart_home",
            "new_samples": 5,
            "replay_samples": 36,
            "local_loss": 0.15,
            "local_epochs": 3,
            "present_classes_json": json.dumps([0, 2, 3, 4]),
            "class_counts_json": json.dumps({"0": 12, "2": 12, "3": 12, "4": 24}),
            "local_prototypes_json": "[]",
        },
    )
    fit_res_2 = fl.common.FitRes(
        status=fl.common.Status(code=fl.common.Code.OK, message="ok"),
        parameters=ndarrays_to_parameters(c2_nd),
        num_examples=40,
        metrics={
            "client_id": "client2",
            "domain": "smart_factory",
            "new_samples": 0,
            "replay_samples": 40,
            "local_loss": 0.08,
            "local_epochs": 2,
            "present_classes_json": json.dumps([0, 2, 3]),
            "class_counts_json": json.dumps({"0": 16, "2": 12, "3": 12}),
            "local_prototypes_json": "[]",
        },
    )

    agg_params, metrics = strategy.aggregate_fit(
        server_round=1,
        results=[(None, fit_res_1), (None, fit_res_2)],  # type: ignore[list-item]
        failures=[],
    )
    assert agg_params is not None
    agg_nd = parameters_to_ndarrays(agg_params)

    # Backbone & base rows [0..3] MUST follow EXACT sample-weighted FedAvg: 0.6 * 1.0 + 0.4 * 3.0 = 1.8!
    assert np.allclose(agg_nd[0], 1.8, atol=1e-5)
    assert np.allclose(agg_nd[head_w_idx][:4], 1.8, atol=1e-5)

    # Incremental row 4 MUST equal Client 1's weights ONLY (Client 2 had 0 class-4 samples -> masked!)
    assert np.allclose(agg_nd[head_w_idx][4], 2.0, atol=1e-5)
    assert np.isclose(agg_nd[head_b_idx][4], 1.5, atol=1e-5)
    assert metrics["new_model_version"] == 2

    # Late-joiner sync bundle roundtrip verification
    bundle = strategy.get_sync_bundle()
    assert bundle["model_version"] == 2
    assert bundle["num_classes"] == 5
    decoded = decode_ndarrays_b64(bundle["weights_b64"])
    assert len(decoded) == len(agg_nd)
    assert np.allclose(decoded[head_w_idx], agg_nd[head_w_idx], atol=1e-6)


def test_post_session_cooldown_manual_bypass_and_in_progress_lock():
    """Verify Safety Constraint #4:
    - Post-session cooldown starts ONLY when complete_session() is called.
    - Manual trigger bypasses post-session cooldown, but is STRICTLY blocked while in_progress.
    - Aborting a session unconditionally releases the lock.
    """
    from shared.schemas import ManualFLTriggerRequest

    gate = AutoEventGate(cooldown_sec=15.0)
    auto_req = AutoFLSignalRequest(
        client_id="client1",
        domain="smart_home",
        target_class_id=2,
        target_class_name="DoS",
        branch_mode="DRIFT_EXISTING_CLASS",
        new_samples_count=5,
        model_version=1,
        rounds_per_session=3,
    )
    manual_req = ManualFLTriggerRequest(rounds_per_session=3, local_epochs=2)

    ok, _ = gate.request_auto_trigger(auto_req)
    assert ok is True
    assert gate.is_busy() is True

    # While session is in_progress, BOTH auto and manual triggers MUST be rejected
    ok_auto_busy, _ = gate.request_auto_trigger(auto_req)
    ok_man_busy, _ = gate.request_manual_trigger(manual_req)
    assert ok_auto_busy is False
    assert ok_man_busy is False

    # Complete session -> starts 15s post-session cooldown
    gate.complete_session(session_id=1)
    assert gate.is_busy() is False
    assert gate.last_session_completed_ts > 0

    # Immediately after completion, auto-trigger MUST be blocked by post-session cooldown
    ok_auto_cd, msg_cd = gate.request_auto_trigger(auto_req)
    assert ok_auto_cd is False
    assert "cooldown" in msg_cd.lower()

    # Manual trigger MUST bypass post-session cooldown when idle
    ok_man_bypass, _ = gate.request_manual_trigger(manual_req)
    assert ok_man_bypass is True
    assert gate.is_busy() is True

    # Manual trigger again while session #2 is in_progress MUST be rejected
    ok_man_dup, _ = gate.request_manual_trigger(manual_req)
    assert ok_man_dup is False

    # Abort releases lock unconditionally
    aborted_id = gate.abort_session(reason="simulated_grpc_error")
    assert aborted_id == 2
    assert gate.is_busy() is False
    assert gate.state == "WAITING_FOR_TRIGGER"


def test_staging_rounds_do_not_bump_version_and_rollback_clears_staging():
    """Verify 1 Session = +1 Version, staging isolation on R1..R2, and rollback on R2 gRPC failure."""
    reg = GlobalSchemaRegistry()
    gate = AutoEventGate(schema_registry=reg, cooldown_sec=15.0)
    aborted_notifications: list[tuple[int | None, str]] = []
    strategy = DynamicFedAvgStrategy(
        control_gate=gate,
        min_clients=2,
        on_session_aborted=lambda sid, rsn: aborted_notifications.append((sid, rsn)),
    )

    v1_nd = strategy.get_latest_global_ndarrays()
    assert gate.model_version == 1

    # Queue Session #1 (3 rounds)
    ok, _ = gate.request_auto_trigger(
        AutoFLSignalRequest(
            client_id="client1",
            domain="smart_home",
            target_class_id=2,
            target_class_name="DoS",
            branch_mode="DRIFT_EXISTING_CLASS",
            new_samples_count=5,
            model_version=1,
            rounds_per_session=3,
        )
    )
    assert ok is True
    cfg_r1 = gate.wait_for_trigger(poll_sec=0.05)
    assert cfg_r1 is not None and cfg_r1["round_in_session"] == 1
    strategy._active_round_cfg = cfg_r1
    strategy.control_gate.current_round += 1

    # R1/3: clients push modified weights -> MUST stay in staging only; v1 & sync bundle unchanged!
    mod_nd = [a + 0.5 for a in v1_nd]
    fit_res = fl.common.FitRes(
        status=fl.common.Status(code=fl.common.Code.OK, message="ok"),
        parameters=ndarrays_to_parameters(mod_nd),
        num_examples=50,
        metrics={
            "client_id": "client1",
            "domain": "smart_home",
            "new_samples": 5,
            "replay_samples": 36,
            "local_loss": 0.2,
            "local_epochs": 2,
            "present_classes_json": json.dumps([0, 1, 2, 3]),
            "class_counts_json": json.dumps({"0": 12, "1": 12, "2": 12, "3": 14}),
            "local_prototypes_json": "[]",
        },
    )
    agg_p1, m1 = strategy.aggregate_fit(
        server_round=1,
        results=[(None, fit_res), (None, fit_res)],  # type: ignore[list-item]
        failures=[],
    )
    assert agg_p1 is not None
    assert m1["is_published"] is False
    assert m1["new_model_version"] == 1
    assert gate.model_version == 1
    assert strategy._staging_ndarrays is not None
    assert strategy._ready_to_broadcast_eval is False
    # /api/model/sync MUST STILL return committed v1 weights, NOT staging!
    sync_mid = strategy.get_sync_bundle()
    assert sync_mid["model_version"] == 1
    assert np.allclose(decode_ndarrays_b64(sync_mid["weights_b64"])[0], v1_nd[0], atol=1e-6)

    # Simulate gRPC failure on R2/3 (1 client fails, below min_clients=2) -> MUST rollback staging & unlock!
    cfg_r2 = gate.wait_for_trigger(poll_sec=0.05)
    assert cfg_r2 is not None and cfg_r2["round_in_session"] == 2
    strategy._active_round_cfg = cfg_r2
    agg_p2, _ = strategy.aggregate_fit(
        server_round=2,
        results=[(None, fit_res)],  # type: ignore[list-item]
        failures=[RuntimeError("gRPC channel lost")],
    )
    assert agg_p2 is None
    assert strategy._staging_ndarrays is None
    assert strategy._parameters_dirty is True
    assert gate.model_version == 1
    assert gate.is_busy() is False
    assert len(aborted_notifications) == 1
    assert aborted_notifications[0][0] == 1
    # Committed weights untouched!
    assert np.allclose(strategy.get_latest_global_ndarrays()[0], v1_nd[0], atol=1e-6)
