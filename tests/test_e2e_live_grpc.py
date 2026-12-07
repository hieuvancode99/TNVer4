"""Full Live 3-Process E2E Verification over Real gRPC, WebSockets, SOC HITL Triage & Live TCP Sockets.

Spawns:
  1. Cloud Server (HTTP :18000, Flower gRPC :18080) — starts at genuine 4-Class Base v1
  2. Edge Client 1 (UI :18001, Target :19001)
  3. Edge Client 2 (UI :18002, Target :19002)

Verifies end-to-end:
  - Phase 1: Real Slowloris TCP sockets hit Client 1 (:19001) -> Model-Based OOD flags & quarantines (Strict HITL)
  - Phase 2: SOC Analyst invokes POST /api/soc/triage (Branch B: create 'SlowHTTP_Flood' 4->5) ->
             triggers 3-round Multi-Round FedAvg+FedRS Flower gRPC Session (1 session = +1 version: v1 -> v2)!
  - Phase 3: Late-joiner sync endpoint GET /api/model/sync returns v2 + 5-class schema + prototypes.
  - Phase 4: Real Slowloris TCP sockets hit UNSEEN Client 2 (:19002, 0 local samples) ->
             Client 2 classifies as 'SlowHTTP_Flood' (In-Distribution), runs Local XAI (0 B live raw upload),
             streams anonymized Subgraph to Cloud SOC, and explicit Offline XAI Benchmark passes.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent


def _wait_http(url: str, timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=1.5)
            if r.ok:
                return r.json()
        except Exception:
            pass
        time.sleep(0.4)
    raise TimeoutError(f"Service at {url} did not become ready within {timeout}s")


def _send_real_slowloris_burst(host: str, port: int, num_conns: int = 20) -> None:
    sockets_open: list[socket.socket] = []
    for i in range(num_conns):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(1.0)
        try:
            s.connect((host, port))
            s.sendall(f"GET /iot/sensor?k={i} HTTP/1.1\r\nHost: {host}\r\nX-Keep: {i}\r\n".encode())
            sockets_open.append(s)
        except Exception:
            s.close()
        time.sleep(0.02)
    time.sleep(0.3)
    for s in sockets_open:
        try:
            s.close()
        except Exception:
            pass


def run_e2e_verification() -> None:
    env_base = os.environ.copy()
    env_base["PYTHONUNBUFFERED"] = "1"
    env_base["PYTHONPATH"] = str(ROOT)

    srv_env = dict(
        env_base,
        SERVER_HOST="127.0.0.1",
        SERVER_HTTP_PORT="18000",
        SERVER_GRPC_PORT="18080",
        FL_MIN_CLIENTS="2",
        AUTO_FL_COOLDOWN_SEC="2.0",
        DEFAULT_ROUNDS_PER_SESSION="3",
        DEFAULT_LOCAL_EPOCHS="3",
    )
    c1_env = dict(
        env_base,
        CLIENT_ID="client1",
        DOMAIN_NAME="smart_home",
        CLIENT_UI_PORT="18001",
        TARGET_PORT="19001",
        SERVER_HTTP_URL="http://127.0.0.1:18000",
        SERVER_WS_URL="ws://127.0.0.1:18000",
        SERVER_GRPC_ADDR="127.0.0.1:18080",
        AUTO_TRIGGER_THRESHOLD="5",
        DEFAULT_ROUNDS_PER_SESSION="3",
    )
    c2_env = dict(
        env_base,
        CLIENT_ID="client2",
        DOMAIN_NAME="smart_factory",
        CLIENT_UI_PORT="18002",
        TARGET_PORT="19002",
        SERVER_HTTP_URL="http://127.0.0.1:18000",
        SERVER_WS_URL="ws://127.0.0.1:18000",
        SERVER_GRPC_ADDR="127.0.0.1:18080",
        AUTO_TRIGGER_THRESHOLD="5",
        DEFAULT_ROUNDS_PER_SESSION="3",
    )

    procs: list[subprocess.Popen] = []
    try:
        print("1. Starting Cloud Server (4-Class Base v1) & 2 Edge Clients...")
        procs.append(subprocess.Popen([sys.executable, "-m", "server.app"], cwd=str(ROOT), env=srv_env))
        health = _wait_http("http://127.0.0.1:18000/api/health")
        assert health["num_classes"] == 4, f"Must start at genuine 4 classes! Got {health}"

        procs.append(subprocess.Popen([sys.executable, "-m", "edge_client.main"], cwd=str(ROOT), env=c1_env))
        procs.append(subprocess.Popen([sys.executable, "-m", "edge_client.main"], cwd=str(ROOT), env=c2_env))
        _wait_http("http://127.0.0.1:18001/api/state")
        _wait_http("http://127.0.0.1:18002/api/state")
        time.sleep(3.5)

        print("2. [PHASE 1] Launching REAL Slowloris TCP sockets at Client 1 (:19001)...")
        for _ in range(5):
            _send_real_slowloris_burst("127.0.0.1", 19001, num_conns=20)
            time.sleep(0.5)

        time.sleep(1.5)
        s1_pre = requests.get("http://127.0.0.1:18001/api/state").json()
        print(f"   -> Client 1 quarantined pending_ood={s1_pre['pending_ood_count']} (Strict HITL: FL still at v{s1_pre['status']['model_version']})")
        assert s1_pre["pending_ood_count"] >= 5, f"Expected OOD quarantine >= 5, got {s1_pre['pending_ood_count']}"
        assert s1_pre["status"]["model_version"] == 1, "Strict HITL must NOT trigger FL before SOC approval!"

        print("3. [PHASE 2] SOC HITL Triage -> Branch B: Create 'SlowHTTP_Flood' (4->5) & trigger 3-round FL...")
        triage_resp = requests.post(
            "http://127.0.0.1:18000/api/soc/triage",
            json={
                "client_id": "client1",
                "action": "create_new_class",
                "new_class_name": "SlowHTTP_Flood",
                "trigger_fl_if_ready": True,
            },
            timeout=5.0,
        )
        assert triage_resp.ok, triage_resp.text
        triage_data = triage_resp.json()
        assert triage_data["target_class_id"] == 4
        assert triage_data["schema"]["num_classes"] == 5

        # Wait for all 3 rounds of the FL session to finish and publish ONCE (v1 -> v2)
        deadline = time.time() + 60.0
        while time.time() < deadline:
            s2 = requests.get("http://127.0.0.1:18002/api/state", timeout=2.0).json()
            if s2["status"]["model_version"] >= 2:
                break
            time.sleep(1.0)

        s1 = requests.get("http://127.0.0.1:18001/api/state").json()
        s2 = requests.get("http://127.0.0.1:18002/api/state").json()
        srv = requests.get("http://127.0.0.1:18000/api/state").json()
        print(
            f"   -> After 3-Round FL Session: Server=v{srv['fl']['model_version']} ({srv['schema']['num_classes']} cls) | "
            f"C1=v{s1['status']['model_version']} | C2=v{s2['status']['model_version']} "
            f"(C2 local confirmed={s2['status']['confirmed_new_samples_total']})"
        )
        assert srv["fl"]["model_version"] == 2
        assert s1["status"]["model_version"] == 2
        assert s2["status"]["model_version"] == 2
        assert s2["status"]["confirmed_new_samples_total"] == 0
        published_flags = [r.get("is_published") for r in srv["fl"]["round_history"]]
        assert published_flags == [False, False, True], f"Expected staging R1-R2 + publish R3, got {published_flags}"

        # Verify late-joiner sync endpoint returns full 5-class v2 bundle
        sync_bundle = requests.get("http://127.0.0.1:18000/api/model/sync", timeout=5.0).json()
        assert sync_bundle["model_version"] == 2
        assert sync_bundle["num_classes"] == 5
        assert len(sync_bundle["prototypes"]) >= 4

        print("4. [PHASE 3 & 4] Launching REAL Slowloris TCP sockets at UNSEEN Client 2 (:19002)...")
        _send_real_slowloris_burst("127.0.0.1", 19002, num_conns=20)

        deadline = time.time() + 15.0
        sf_alert = None
        while time.time() < deadline:
            srv = requests.get("http://127.0.0.1:18000/api/state").json()
            sf_alert = srv["network"]["domain_latest_xai"].get("smart_factory")
            if sf_alert is not None:
                break
            time.sleep(0.5)

        assert sf_alert is not None, "Server SOC did not receive Smart Factory XAI alert from Client 2!"
        pred = sf_alert["prediction"]
        xai_m = sf_alert["xai_metrics"]
        priv = sf_alert["privacy_audit"]
        print(
            f"   -> Client 2 (0 prior samples) detected: {pred['label']} (cls={pred['class_id']}, "
            f"conf={pred['confidence']:.3f}, is_ood={pred['is_ood']}, proto_dist={pred['min_prototype_dist']:.3f}) | "
            f"EdgeXAI={xai_m['edge_latency_ms']}ms | LiveCloudXAI={xai_m['cloud_latency_ms']} | ZeroLeak={not priv['raw_ip_leaked']}"
        )
        assert pred["class_id"] == 4 and pred["label"] == "SlowHTTP_Flood", f"Unexpected pred: {pred}"
        assert pred["is_ood"] is False
        assert priv["raw_ip_leaked"] is False
        assert xai_m["cloud_latency_ms"] is None, "Live pipeline must NOT upload raw graph for Cloud XAI!"

        # Explicit Offline Baseline XAI Benchmark check
        bench = requests.post("http://127.0.0.1:18000/api/benchmark/offline-xai", json={}, timeout=10.0).json()
        assert bench["cloud_latency_ms"] > bench["edge_baseline_ms"] > 0
        print(
            f"   -> Offline Baseline XAI Benchmark: Edge={bench['edge_baseline_ms']}ms vs "
            f"Cloud={bench['cloud_latency_ms']}ms (-{bench['latency_reduction_pct']}%)"
        )
        print("\n=== ALL PHASES OF LIVE E2E GRPC + HITL + 3-ROUND FEDAVG/FEDRS + ZERO-RAW-DATA PASSED! ===")
    finally:
        for p in procs:
            try:
                p.terminate()
                p.wait(timeout=3)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass


if __name__ == "__main__":
    run_e2e_verification()
