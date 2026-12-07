"""Centralized configuration for Federated BotnetGAT + Graph XAI (Dynamic 4->K FCIL)."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Existing pre-trained 4-class model & domain graph datasets
BASE_MODEL_4CLS_PATH = Path(
    os.getenv("BASE_MODEL_4CLS_PATH", str(BASE_DIR / "fed_gat_global_model_4cls.pth"))
)
CLIENT_1_GRAPHS_PATH = Path(
    os.getenv("CLIENT_1_GRAPHS_PATH", str(BASE_DIR / "client_1_graphs.pt"))
)
CLIENT_2_GRAPHS_PATH = Path(
    os.getenv("CLIENT_2_GRAPHS_PATH", str(BASE_DIR / "client_2_graphs.pt"))
)

# True 4-class base schema matching fed_gat_global_model_4cls.pth (NO pre-allocated Class 5!)
BASE_CLASS_NAMES: list[str] = [
    "Normal",
    "DDoS",
    "DoS",
    "Reconnaissance",
]
BASE_NUM_CLASSES: int = len(BASE_CLASS_NAMES)
# Alias kept for backward compatibility where initial base schema is referenced
CLASS_NAMES: list[str] = list(BASE_CLASS_NAMES)
NUM_CLASSES: int = BASE_NUM_CLASSES

# Exact feature columns from Doan.ipynb
NODE_DIM: int = 4
EDGE_DIM: int = 10
HIDDEN_DIM: int = 64
GAT_HEADS: int = 4
EMBEDDING_DIM: int = HIDDEN_DIM * 2  # Dual pooling: mean || max = 128-dim

EDGE_FEATURE_COLS: list[str] = [
    "proto",
    "stddev",
    "N_IN_Conn_P_SrcIP",
    "min",
    "state_number",
    "mean",
    "N_IN_Conn_P_DstIP",
    "drate",
    "srate",
    "max",
]

# Network & service defaults
SERVER_HOST: str = os.getenv("SERVER_HOST", "0.0.0.0")
SERVER_HTTP_PORT: int = int(os.getenv("SERVER_HTTP_PORT", "8000"))
SERVER_GRPC_PORT: int = int(os.getenv("SERVER_GRPC_PORT", "8080"))

# Event-Driven Multi-Round FL defaults (FedAvg + FedRS + Experience Replay)
AUTO_TRIGGER_THRESHOLD: int = int(os.getenv("AUTO_TRIGGER_THRESHOLD", "5"))
AUTO_FL_COOLDOWN_SEC: float = float(os.getenv("AUTO_FL_COOLDOWN_SEC", "15.0"))
DEFAULT_ROUNDS_PER_SESSION: int = int(os.getenv("DEFAULT_ROUNDS_PER_SESSION", "3"))
DEFAULT_LOCAL_EPOCHS: int = int(os.getenv("DEFAULT_LOCAL_EPOCHS", "3"))
DEFAULT_LEARNING_RATE: float = float(os.getenv("DEFAULT_LEARNING_RATE", "0.0025"))
REPLAY_CONFIRMED_CAP_PER_CLASS: int = int(os.getenv("REPLAY_CONFIRMED_CAP_PER_CLASS", "18"))
PERIODIC_FL_INTERVAL_SEC: float = float(os.getenv("PERIODIC_FL_INTERVAL_SEC", "0.0"))  # 0 = disabled unless toggled

# XAI defaults (tuned for fast CPU Edge execution & high Fidelity+)
XAI_GNNEXPLAINER_EPOCHS: int = int(os.getenv("XAI_GNNEXPLAINER_EPOCHS", "45"))
XAI_EDGE_THRESHOLD: float = float(os.getenv("XAI_EDGE_THRESHOLD", "0.40"))
XAI_FUSION_ALPHA: float = float(os.getenv("XAI_FUSION_ALPHA", "0.75"))
SIMULATED_CLOUD_WAN_RTT_MS: float = float(os.getenv("SIMULATED_CLOUD_WAN_RTT_MS", "85.0"))

# Model-based OOD detection thresholds (calibrated on Dual-Space: GAT 128-dim + Behavioral Edge 10-dim)
# Empirical calibration on UNSW Bot-IoT test splits:
#   - Base classes: GAT cosine dist p95~0.114 (threshold 0.19), Edge-mean L2 p95~1.24 (threshold 1.65)
#   - Incremental/variant classes: tighter adaptive per-prototype radius (floors 0.085 GAT / 0.72 Edge-mean L2)
#     so consecutive unseen attacks (e.g., BruteForce -> Slowloris -> SYN_Burst) never collapse into one cluster.
OOD_COSINE_DIST_THRESHOLD: float = float(os.getenv("OOD_COSINE_DIST_THRESHOLD", "0.19"))
OOD_INC_COSINE_DIST_THRESHOLD: float = float(os.getenv("OOD_INC_COSINE_DIST_THRESHOLD", "0.15"))
OOD_BASE_FEAT_DIST_THRESHOLD: float = float(os.getenv("OOD_BASE_FEAT_DIST_THRESHOLD", "1.40"))
OOD_INC_FEAT_DIST_THRESHOLD: float = float(os.getenv("OOD_INC_FEAT_DIST_THRESHOLD", "0.72"))
OOD_ENERGY_THRESHOLD: float = float(os.getenv("OOD_ENERGY_THRESHOLD", "-1.6"))
OOD_ENTROPY_THRESHOLD: float = float(os.getenv("OOD_ENTROPY_THRESHOLD", "0.68"))
OOD_CONFIDENCE_THRESHOLD: float = float(os.getenv("OOD_CONFIDENCE_THRESHOLD", "0.52"))

# Thresholds for matching subsequent OOD graphs to a SOC-confirmed cluster anchor
CLUSTER_MATCH_COSINE_THRESHOLD: float = float(
    os.getenv("CLUSTER_MATCH_COSINE_THRESHOLD", "0.88")
)
CLUSTER_MATCH_FEAT_DIST_THRESHOLD: float = float(
    os.getenv("CLUSTER_MATCH_FEAT_DIST_THRESHOLD", "0.72")
)
