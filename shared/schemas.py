"""Pydantic schemas for REST APIs, WebSocket telemetry, SOC Triage, and Dynamic FL."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SchemaRegistryState(BaseModel):
    schema_version: int = 1
    class_names: list[str] = Field(
        default_factory=lambda: ["Normal", "DDoS", "DoS", "Reconnaissance"]
    )
    num_classes: int = 4


class PredictionPayload(BaseModel):
    label: str
    class_id: int
    confidence: float
    entropy: float
    energy_score: float = 0.0
    min_prototype_dist: float = 0.0
    ood_score: float = 0.0
    ood_reason: str = "in_distribution"
    probabilities: dict[str, float] = Field(default_factory=dict)
    is_attack: bool
    is_ood: bool = False
    source_mode: str = "live"  # "live_kali", "replay", "dry_run"


class XAIMetricsPayload(BaseModel):
    fidelity_plus: float
    fidelity_minus: float
    sparsity_pct: float
    gnn_explainer_ms: float
    attention_rollout_ms: float
    edge_latency_ms: float
    cloud_latency_ms: float | None = None
    latency_reduction_pct: float | None = None
    num_total_edges: int
    num_important_edges: int


class PrivacyAuditPayload(BaseModel):
    anonymized: bool = True
    raw_ip_leaked: bool = False
    hash_scheme: str = "HMAC-SHA256-LOCAL-SALT"
    raw_bytes_uploaded: int = 0


class SubgraphNode(BaseModel):
    id: str
    label: str = ""
    role: str = "iot_device"  # "attacker_source", "target_gateway", "normal_iot"
    importance: float
    flow_count: int = 1
    summary: dict[str, float] = Field(default_factory=dict)


class SubgraphEdge(BaseModel):
    source: str
    target: str
    gnn_score: float
    attn_score: float
    combined_score: float
    flow_count: int = 1
    is_malicious: bool = True
    service_bucket: str = "TCP_FLOW"


class SubgraphPayload(BaseModel):
    nodes: list[SubgraphNode] = Field(default_factory=list)
    edges: list[SubgraphEdge] = Field(default_factory=list)
    explanation_text: str = ""


class XAIAlertEvent(BaseModel):
    event_type: Literal["xai_alert", "inference_event"] = "xai_alert"
    event_id: str
    timestamp: str = Field(default_factory=utc_now_iso)
    client_id: str
    domain: str
    model_version: int
    schema_version: int = 1
    prediction: PredictionPayload
    xai_metrics: XAIMetricsPayload | None = None
    privacy_audit: PrivacyAuditPayload = Field(default_factory=PrivacyAuditPayload)
    subgraph: SubgraphPayload | None = None


class SOCTriageRequest(BaseModel):
    """Human-in-the-Loop SOC decision for quarantined OOD graphs on a target Edge Client.

    - action == "assign_existing": Branch A (Concept/Domain Drift adaptation within existing classes)
    - action == "create_new_class": Branch B (Dynamic Class-Incremental FL: K -> K+1)
    """

    client_id: str
    action: Literal["assign_existing", "create_new_class"]
    target_class_id: int | None = None
    new_class_name: str | None = None
    variant_tag: str | None = None
    trigger_fl_if_ready: bool = True


class AutoFLSignalRequest(BaseModel):
    client_id: str
    domain: str
    reason: str = "confirmed_buffer_threshold_reached"
    target_class_id: int
    target_class_name: str
    branch_mode: Literal["DRIFT_EXISTING_CLASS", "FCIL_NEW_CLASS"] = "DRIFT_EXISTING_CLASS"
    new_samples_count: int
    model_version: int
    schema_version: int = 1
    rounds_per_session: int = 3


class ManualFLTriggerRequest(BaseModel):
    rounds_per_session: int = 3
    local_epochs: int = 3
    learning_rate: float = 0.0025
    reason: str = "manual_soc_trigger"


class ClientFLContribution(BaseModel):
    client_id: str
    domain: str
    present_classes: list[int] = Field(default_factory=list)
    new_samples: int = 0
    replay_samples: int = 0
    total_examples: int = 0
    local_loss: float = 0.0
    local_epochs: int = 1
    weight_delta_l2: float = 0.0
    incremental_delta_l2: float = 0.0
    payload_kb: float = 0.0
    agg_weight_fedavg: float = 0.0  # True sample-weighted n_k / sum(n_j)
    incremental_class_weights: dict[str, float] = Field(default_factory=dict)


class FLWeightUpdateEvent(BaseModel):
    event_type: Literal["fl_weight_update"] = "fl_weight_update"
    timestamp: str = Field(default_factory=utc_now_iso)
    session_id: int = 1
    round_id: int
    round_in_session: int = 1
    total_rounds_in_session: int = 1
    trigger_mode: str = "EVENT_DRIVEN_HITL"
    triggered_by: str
    branch_mode: str = "DRIFT_EXISTING_CLASS"
    new_model_version: int
    is_published: bool = True
    schema_version: int = 1
    class_names: list[str] = Field(default_factory=list)
    strategy: str = "StandardFedAvg+FedRS"
    global_weight_delta_l2: float
    incremental_head_delta_l2: float = 0.0
    layer_deltas: dict[str, float] = Field(default_factory=dict)
    total_weight_payload_kb: float
    raw_data_uploaded_bytes: int = 0
    global_eval_acc_base: float | None = None
    global_eval_acc_new: float | None = None
    clients: list[ClientFLContribution] = Field(default_factory=list)


class ClientStatusTelemetry(BaseModel):
    event_type: Literal["client_status"] = "client_status"
    timestamp: str = Field(default_factory=utc_now_iso)
    client_id: str
    domain: str
    ui_url: str
    target_port: int
    model_version: int
    schema_version: int = 1
    class_names: list[str] = Field(default_factory=list)
    fl_state: str  # IDLE, RECEIVING_GLOBAL, LOCAL_TRAINING, UPLOADING_WEIGHTS, HOT_RELOADED
    triage_mode: str = "STRICT_HITL"
    pending_ood_count: int = 0
    confirmed_new_samples_total: int = 0
    untrained_new_samples: int = 0
    local_buffer_threshold: int = 5
    active_cluster_label: str | None = None
    raw_data_sent_bytes: int = 0
    raw_data_received_from_peers_bytes: int = 0
    packets_captured: int = 0
    graphs_processed: int = 0
    last_prediction: str = "Normal"
    last_confidence: float = 1.0
    last_is_ood: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)


class CloudXAIBenchmarkRequest(BaseModel):
    """Explicit Offline Baseline Benchmark request (never called during live defense)."""

    client_id: str = "offline_benchmark"
    x: list[list[float]]
    edge_index: list[list[int]]
    edge_attr: list[list[float]]
    target_class: int
    simulated_wan_rtt_ms: float = 85.0
    payload_bytes: int = 0


class CloudXAIBenchmarkResponse(BaseModel):
    cloud_compute_ms: float
    network_overhead_ms: float
    cloud_latency_ms: float
    edge_baseline_ms: float | None = None
    latency_reduction_pct: float | None = None
    fidelity_plus: float
    fidelity_minus: float
    sparsity_pct: float
    benchmark_note: str = "OFFLINE_BASELINE_ONLY_ZERO_LIVE_RAW_UPLOAD"
