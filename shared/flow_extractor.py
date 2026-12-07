"""Domain-Invariant Live Packet/Flow -> PyG Graph Extractor matching Doan.ipynb.

Crucial property for Zero-Day Transfer:
- Both Client 1 (:9001) and Client 2 (:9002) use the EXACT SAME deterministic
  feature normalization and NEVER feed target port or raw IP string into x/edge_attr.
- Therefore, launching the same Kali Linux attack against Client 1 (:9001) and later
  against Client 2 (:9002) produces matching graph feature distributions.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Data

# Deterministic domain-invariant normalization stats aligned with UNSW Bot-IoT scale
# Edge cols: proto, stddev, N_IN_Conn_P_SrcIP, min, state_number, mean, N_IN_Conn_P_DstIP, drate, srate, max
LIVE_EDGE_MEAN = np.array(
    [2.0, 0.45, 18.0, 0.05, 3.0, 0.55, 22.0, 2.5, 4.0, 1.2], dtype=np.float32
)
LIVE_EDGE_STD = np.array(
    [1.2, 0.85, 20.0, 0.25, 2.0, 0.90, 24.0, 6.0, 8.0, 1.8], dtype=np.float32
)


@dataclass
class PacketRecord:
    timestamp: float
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    proto: str  # "TCP", "UDP", "ICMP", "HTTP_SLOW"
    length: int
    tcp_flags: str = ""  # e.g. "S", "SA", "PA", "R", "F"
    is_slow_http: bool = False


def _proto_to_code(proto: str, is_slow_http: bool = False) -> float:
    p = proto.upper()
    if is_slow_http or p == "HTTP_SLOW":
        return 5.5
    if p == "ICMP":
        return 0.0
    if p == "TCP":
        return 2.0
    if p == "UDP":
        return 4.0
    return 1.0


def _flags_to_state_number(flags: str, is_slow_http: bool = False) -> float:
    """Map TCP flags / HTTP state to numeric state_number (distinct for Slowloris/SYN/RST)."""
    if is_slow_http:
        return 9.5  # Half-open persistent HTTP header state
    f = flags.upper()
    if "R" in f:
        return 6.0  # RST (scan / brute-force reject)
    if "S" in f and "A" not in f:
        return 7.5  # Pure SYN half-open
    if "P" in f and "A" in f:
        return 4.0  # PSH-ACK active payload
    if "F" in f:
        return 2.0  # FIN clean close
    if "A" in f:
        return 3.0  # ACK established
    return 1.0


def build_live_graph_from_packets(
    packets: list[PacketRecord],
    domain: str = "smart_home",
    label_id: int = 0,
    cat_name: str = "LiveTraffic",
    add_iot_background: bool = True,
    seed: int | None = None,
) -> tuple[Data, dict[str, float]]:
    """Convert captured real packets into a PyG Data graph matching BotnetGAT schema.

    Returns:
        (Data(x[N,4], edge_index[2,E], edge_attr[E,10], y, ip_list), live_stats_dict)
    """
    rng = random.Random(seed if seed is not None else int(len(packets) * 131 + 7))

    # Group real packets into fine-grained session flows so even 1 Kali VM -> 1 Host IP
    # forms a rich behavioral multi-edge subgraph (distinct ephemeral ports / bursts).
    flow_buckets: dict[tuple[str, str, int, str], list[PacketRecord]] = defaultdict(list)
    total_src_conns: dict[str, int] = defaultdict(int)
    total_dst_conns: dict[str, int] = defaultdict(int)
    for pkt in packets:
        # Bucket ephemeral source ports into up to 16 virtual session endpoints if same IP
        port_bucket = pkt.src_port % 16 if pkt.src_port > 0 else 0
        flow_buckets[(pkt.src_ip, pkt.dst_ip, port_bucket, pkt.proto)].append(pkt)
        total_src_conns[pkt.src_ip] += 1
        total_dst_conns[pkt.dst_ip] += 1

    all_ts = [p.timestamp for p in packets]
    window_span = max((max(all_ts) - min(all_ts)) if len(all_ts) >= 2 else 0.5, 0.1)
    avg_pkt_gap = window_span / max(1, len(packets))

    raw_flows: list[dict] = []

    for (src_ip, dst_ip, port_bucket, _), pkts in flow_buckets.items():
        # Represent distinct attacker session endpoints cleanly while keeping real IP for local anonymizer
        src_node_key = f"{src_ip}#{port_bucket}" if len(flow_buckets) > 1 else src_ip

        pkts_sorted = sorted(pkts, key=lambda p: p.timestamp)
        ts = [p.timestamp for p in pkts_sorted]
        if len(ts) >= 2:
            duration = max(ts[-1] - ts[0], 0.05)
            iats = np.diff(ts)
            iat_min = float(np.min(iats))
            iat_max = float(np.max(iats))
            iat_mean = float(np.mean(iats))
            iat_std = float(np.std(iats))
            srate = float(len(pkts_sorted)) / duration
        else:
            # Avoid artificial 1/0.02=50 pps spike on single-packet buckets in live 18-pkt windows
            iat_min = iat_max = iat_mean = max(avg_pkt_gap * max(1, len(flow_buckets)), 0.05)
            iat_std = 0.0
            srate = float(len(packets)) / (window_span * max(1, len(flow_buckets)))

        avg_len = float(np.mean([p.length for p in pkts_sorted]))
        drate = (avg_len / 256.0) * srate
        any_slow = any(p.is_slow_http for p in pkts_sorted)
        proto_code = _proto_to_code(pkts_sorted[0].proto, is_slow_http=any_slow)
        state_num = float(
            np.mean([_flags_to_state_number(p.tcp_flags, p.is_slow_http) for p in pkts_sorted])
        )

        # Balanced behavioral scale (prevents IAT 'min' from dominating proto/state/rate signatures)
        raw_flows.append(
            {
                "saddr": src_node_key,
                "daddr": dst_ip,
                "proto": proto_code,
                "stddev": math.log1p(iat_std * 8.0),
                "N_IN_Conn_P_SrcIP": min(float(total_src_conns[src_ip]), 120.0),
                "min": math.log1p(iat_min * 8.0),
                "state_number": state_num,
                "mean": math.log1p(iat_mean * 8.0),
                "N_IN_Conn_P_DstIP": min(float(total_dst_conns[dst_ip]), 120.0),
                "drate": math.log1p(drate) * 3.2,
                "srate": math.log1p(srate) * 3.5,
                "max": math.log1p(iat_max * 8.0),
                "is_live": 1,
            }
        )

    # Calculate live traffic intensity stats before mixing calm IoT LAN background
    live_flow_count = len(raw_flows)
    live_pkt_count = len(packets)
    if packets:
        span = max(max(p.timestamp for p in packets) - min(p.timestamp for p in packets), 0.1)
        live_pps = live_pkt_count / span
    else:
        live_pps = 0.0
    slow_ratio = (
        sum(1 for p in packets if p.is_slow_http) / max(1, live_pkt_count)
    )
    syn_only_ratio = (
        sum(1 for p in packets if "S" in p.tcp_flags.upper() and "A" not in p.tcp_flags.upper())
        / max(1, live_pkt_count)
    )

    # Add lightweight calm local IoT LAN background edges so graph topology matches 25-45 edges
    if add_iot_background:
        gw_ip = packets[0].dst_ip if packets else "10.0.0.1"
        subnet = "10.10.1" if domain == "smart_home" else "10.20.2"
        bg_target = max(12, 32 - len(raw_flows))
        for i in range(bg_target):
            dev_ip = f"{subnet}.{10 + (i % 10)}"
            raw_flows.append(
                {
                    "saddr": dev_ip,
                    "daddr": gw_ip,
                    "proto": 2.0,
                    "stddev": rng.uniform(0.1, 0.35),
                    "N_IN_Conn_P_SrcIP": rng.uniform(2.0, 6.0),
                    "min": rng.uniform(0.01, 0.05),
                    "state_number": 3.0,
                    "mean": rng.uniform(0.15, 0.40),
                    "N_IN_Conn_P_DstIP": rng.uniform(4.0, 12.0),
                    "drate": rng.uniform(0.2, 1.2),
                    "srate": rng.uniform(0.3, 1.5),
                    "max": rng.uniform(0.3, 0.8),
                    "is_live": 0,
                }
            )

    # Build node index map
    unique_ips: list[str] = []
    ip_to_id: dict[str, int] = {}
    for f in raw_flows:
        for ip in (f["saddr"], f["daddr"]):
            if ip not in ip_to_id:
                ip_to_id[ip] = len(unique_ips)
                unique_ips.append(ip)

    src_nodes = [ip_to_id[f["saddr"]] for f in raw_flows]
    dst_nodes = [ip_to_id[f["daddr"]] for f in raw_flows]
    edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)

    edge_matrix = np.array(
        [
            [
                f["proto"],
                f["stddev"],
                f["N_IN_Conn_P_SrcIP"],
                f["min"],
                f["state_number"],
                f["mean"],
                f["N_IN_Conn_P_DstIP"],
                f["drate"],
                f["srate"],
                f["max"],
            ]
            for f in raw_flows
        ],
        dtype=np.float32,
    )
    # Shared deterministic normalization (identical across Client 1 and Client 2!)
    edge_norm = (edge_matrix - LIVE_EDGE_MEAN) / LIVE_EDGE_STD
    edge_attr = torch.tensor(edge_norm, dtype=torch.float32)

    num_nodes = len(unique_ips)
    num_edges = float(max(1, len(raw_flows)))
    node_features = np.zeros((num_nodes, 4), dtype=np.float32)

    sent_srates: dict[int, list[float]] = defaultdict(list)
    rcvd_drates: dict[int, list[float]] = defaultdict(list)
    out_cnt: dict[int, int] = defaultdict(int)
    in_cnt: dict[int, int] = defaultdict(int)

    for idx, f in enumerate(raw_flows):
        u = src_nodes[idx]
        v = dst_nodes[idx]
        out_cnt[u] += 1
        in_cnt[v] += 1
        sent_srates[u].append(float(edge_norm[idx, 8]))
        rcvd_drates[v].append(float(edge_norm[idx, 7]))

    for nid in range(num_nodes):
        node_features[nid, 0] = out_cnt[nid] / num_edges
        node_features[nid, 1] = in_cnt[nid] / num_edges
        node_features[nid, 2] = float(np.mean(sent_srates[nid])) if sent_srates[nid] else 0.0
        node_features[nid, 3] = float(np.mean(rcvd_drates[nid])) if rcvd_drates[nid] else 0.0

    x = torch.tensor(node_features, dtype=torch.float32)
    y = torch.tensor([label_id], dtype=torch.long)
    edge_y = torch.tensor([f["is_live"] for f in raw_flows], dtype=torch.long)

    graph = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        edge_y=edge_y,
        cat_name=cat_name,
        ip_list=unique_ips,
    )

    live_stats = {
        "live_packets": float(live_pkt_count),
        "live_flows": float(live_flow_count),
        "live_pps": round(float(live_pps), 2),
        "slow_http_ratio": round(float(slow_ratio), 3),
        "syn_only_ratio": round(float(syn_only_ratio), 3),
    }
    return graph, live_stats


def generate_kali_attack_packets(
    attack_style: str = "slowloris",
    src_ip: str = "192.168.56.101",
    dst_ip: str = "192.168.56.1",
    dst_port: int = 9001,
    num_packets: int = 45,
    base_ts: float = 1000.0,
) -> list[PacketRecord]:
    """Helper to synthesize realistic Kali attack packet bursts for unit tests & offline dry-runs."""
    rng = random.Random(int(base_ts * 100) + num_packets)
    packets: list[PacketRecord] = []
    t = base_ts
    for i in range(num_packets):
        if attack_style == "slowloris":
            t += rng.uniform(0.015, 0.045)
            packets.append(
                PacketRecord(
                    timestamp=t,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    src_port=40000 + (i % 14),
                    dst_port=dst_port,
                    proto="HTTP_SLOW",
                    length=rng.randint(48, 96),
                    tcp_flags="PA",
                    is_slow_http=True,
                )
            )
        elif attack_style == "syn_burst":
            t += rng.uniform(0.004, 0.015)
            packets.append(
                PacketRecord(
                    timestamp=t,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    src_port=30000 + (i % 16),
                    dst_port=dst_port,
                    proto="TCP",
                    length=120,
                    tcp_flags="S",
                    is_slow_http=False,
                )
            )
        else:  # brute_force
            t += rng.uniform(0.01, 0.03)
            packets.append(
                PacketRecord(
                    timestamp=t,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    src_port=50000 + (i % 12),
                    dst_port=dst_port,
                    proto="TCP",
                    length=rng.randint(180, 320),
                    tcp_flags="R" if i % 2 == 1 else "PA",
                    is_slow_http=False,
                )
            )
    return packets
