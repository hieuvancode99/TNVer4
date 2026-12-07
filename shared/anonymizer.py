"""Host-Level XAI Subgraph Builder, Anonymizer & Zero-Data-Leakage Egress Guard.

Key design guarantees:
1. Truthful Host Topology: Strips virtual port buckets ('172.16.1.13#0' -> '172.16.1.13') so
   1 physical Kali attacker opening 12 ephemeral ports renders as ONE single Attacker node with
   flow_count=12 (never 12 fake botnet hosts!). Multiple real attacker IPs render as multiple nodes.
2. Contrastive XAI Explanation: Displays BOTH the top high-score malicious host flows (solid thick
   arrows) AND up to 3 low-score normal IoT background flows (dashed muted lines) so operators
   immediately see what XAI flagged vs. what XAI exonerated.
3. Dual Privacy Views:
   - Local Edge UI view: displays real LAN IPs ('172.16.1.13 -> 172.16.1.1') for local firewall action.
   - Cloud SOC view: scrubs all IPv4/IPv6/MAC identifiers via local HMAC-SHA256 salt and enforces
     strict regex egress verification (0 raw IPs ever leave the Edge).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from collections import defaultdict
from typing import Any

from torch_geometric.data import Data

from shared.schemas import (
    PrivacyAuditPayload,
    SubgraphEdge,
    SubgraphNode,
    SubgraphPayload,
)
from shared.xai_engine import XAIResult

IPV4_REGEX = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
IPV6_REGEX = re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{1,4}\b")
MAC_REGEX = re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")


class PrivacyLeakError(RuntimeError):
    """Raised if raw IPv4, IPv6, or MAC addresses are detected in an outbound Cloud payload."""


class SubgraphAnonymizer:
    """Builds truthful host-level XAI subgraphs (local IP view + zero-leak Cloud pseudonym view)."""

    def __init__(self, domain: str, salt: bytes | None = None) -> None:
        self.domain = domain
        prefix_map = {
            "smart_home": "SH",
            "smart_factory": "SF",
        }
        self.prefix = prefix_map.get(domain.lower(), domain[:2].upper())
        # Salt stays strictly in Edge RAM; never transmitted to Cloud Server
        self._local_salt = salt if salt is not None else secrets.token_bytes(16)

    @staticmethod
    def _clean_host_ip(raw_id: str) -> str:
        """Strip virtual session suffix ('172.16.1.13#4' -> '172.16.1.13') to recover true host IP."""
        return str(raw_id).split("#")[0].strip()

    def pseudonymize_ip(self, raw_id: str) -> str:
        clean_ip = self._clean_host_ip(raw_id)
        digest = hmac.new(
            self._local_salt, clean_ip.encode("utf-8"), hashlib.sha256
        ).hexdigest()[:6]
        return f"{self.prefix}_NODE_{digest}"

    @staticmethod
    def _describe_flow_behavior(
        proto_norm: float, state_norm: float, srate_norm: float, flow_count: int = 1
    ) -> str:
        """Decode normalized edge features into a concise human-readable Vietnamese traffic tag."""
        proto_raw = proto_norm * 1.2 + 2.0
        state_raw = state_norm * 2.0 + 3.0
        if proto_raw > 4.8 or state_raw > 8.5:
            return "SlowHTTP Giữ kết nối"
        if state_raw > 6.5:
            return "TCP SYN Flood"
        if state_raw >= 4.5:
            return "TCP RST / BruteForce"
        if srate_norm > 0.20 or flow_count >= 4:
            return "TCP Dồn dập nhiều luồng"
        if proto_raw < 0.5:
            return "ICMP Control"
        if proto_raw > 3.2:
            return "UDP Flood"
        return "Kết nối bất thường"

    def _aggregate_host_topology(
        self,
        g: Data,
        xai: XAIResult,
        max_attack_links: int = 5,
        max_normal_links: int = 3,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], int]:
        """Collapse port-bucket edges into true host-to-host connections and select attack + normal context."""
        raw_ips: list[str] = list(getattr(g, "ip_list", []))
        if len(raw_ips) < g.num_nodes:
            raw_ips = [f"iot_host_{i}" for i in range(g.num_nodes)]

        edge_index = g.edge_index.cpu().tolist()
        x_vals = g.x.cpu().tolist()
        edge_attrs = g.edge_attr.cpu().tolist() if g.edge_attr is not None else None
        important_set = set(xai.important_edge_indices)

        # Group parallel session edges by true (src_host_ip, dst_host_ip)
        pair_groups: dict[tuple[str, str], dict[str, Any]] = {}
        host_feats_acc: dict[str, list[list[float]]] = defaultdict(list)

        for nid in range(g.num_nodes):
            hip = self._clean_host_ip(raw_ips[nid])
            if nid < len(x_vals):
                host_feats_acc[hip].append(x_vals[nid])

        for idx in range(g.num_edges):
            u = int(edge_index[0][idx])
            v = int(edge_index[1][idx])
            src_ip = self._clean_host_ip(raw_ips[u])
            dst_ip = self._clean_host_ip(raw_ips[v])
            if src_ip == dst_ip:
                continue

            c_score = float(xai.combined_scores[idx])
            g_score = float(xai.gnn_scores[idx])
            a_score = float(xai.attn_scores[idx])
            is_imp = idx in important_set

            proto_n = float(edge_attrs[idx][0]) if edge_attrs is not None else 0.0
            state_n = float(edge_attrs[idx][4]) if edge_attrs is not None else 0.0
            srate_n = float(edge_attrs[idx][8]) if edge_attrs is not None else 0.0

            key = (src_ip, dst_ip)
            if key not in pair_groups:
                pair_groups[key] = {
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                    "flow_count": 1,
                    "imp_flow_count": 1 if is_imp else 0,
                    "max_combined": c_score,
                    "max_gnn": g_score,
                    "max_attn": a_score,
                    "proto_n": proto_n,
                    "state_n": state_n,
                    "srate_n": srate_n,
                }
            else:
                grp = pair_groups[key]
                grp["flow_count"] += 1
                if is_imp:
                    grp["imp_flow_count"] += 1
                if c_score > grp["max_combined"]:
                    grp["max_combined"] = c_score
                    grp["max_gnn"] = g_score
                    grp["max_attn"] = a_score
                    grp["proto_n"] = proto_n
                    grp["state_n"] = state_n
                    grp["srate_n"] = srate_n

        # Identify the primary target gateway (host receiving the most total flows)
        in_flow_totals: dict[str, int] = defaultdict(int)
        for grp in pair_groups.values():
            in_flow_totals[grp["dst_ip"]] += grp["flow_count"]
        primary_gateway = (
            max(in_flow_totals.items(), key=lambda kv: kv[1])[0]
            if in_flow_totals
            else (self._clean_host_ip(raw_ips[0]) if raw_ips else "gateway")
        )

        # Separate suspicious links from calm background IoT links
        # Host impact combines XAI edge attribution with multi-flow burst concentration
        for grp in pair_groups.values():
            is_calm_iot = (
                grp["srate_n"] < 0.0
                and abs(grp["state_n"]) < 0.15
                and grp["flow_count"] <= 3
            )
            grp["is_calm_iot"] = is_calm_iot
            grp["host_impact"] = grp["max_combined"] * (1.0 + 0.15 * min(grp["imp_flow_count"], 10))

        all_links = sorted(pair_groups.values(), key=lambda x: x["host_impact"], reverse=True)
        strong_culprits = [
            lk
            for lk in all_links
            if lk["imp_flow_count"] > 0 and not lk["is_calm_iot"]
        ]
        if not strong_culprits:
            strong_culprits = [lk for lk in all_links if lk["imp_flow_count"] > 0] or all_links[:1]

        attack_links = strong_culprits[:max_attack_links]
        attack_keys = {(lk["src_ip"], lk["dst_ip"]) for lk in attack_links}
        attacker_ips = {lk["src_ip"] for lk in attack_links}

        normal_candidates = [
            lk
            for lk in reversed(all_links)
            if (lk["src_ip"], lk["dst_ip"]) not in attack_keys
            and lk["src_ip"] not in attacker_ips
            and lk["dst_ip"] == primary_gateway
        ]
        normal_links = normal_candidates[:max_normal_links]

        selected_links: list[dict[str, Any]] = []
        for lk in attack_links:
            lk_copy = dict(lk)
            lk_copy["is_malicious"] = True
            lk_copy["behavior"] = self._describe_flow_behavior(
                lk["proto_n"], lk["state_n"], lk["srate_n"], lk["flow_count"]
            )
            selected_links.append(lk_copy)

        for lk in normal_links:
            lk_copy = dict(lk)
            lk_copy["is_malicious"] = False
            lk_copy["behavior"] = "IoT Bình thường"
            # Cap visual score of exonerated normal context links so contrast is unmistakable
            lk_copy["display_score"] = min(round(lk["max_combined"] * 0.25, 3), 0.12)
            selected_links.append(lk_copy)

        # Build host metadata for touched hosts
        host_info: dict[str, dict[str, Any]] = {}
        for lk in selected_links:
            for hip in (lk["src_ip"], lk["dst_ip"]):
                if hip not in host_info:
                    feats_list = host_feats_acc.get(hip, [[0.0, 0.0, 0.0, 0.0]])
                    avg_f = [
                        sum(row[col] for row in feats_list) / len(feats_list)
                        for col in range(4)
                    ]
                    host_info[hip] = {
                        "ip": hip,
                        "role": "normal_iot",
                        "importance": 0.2,
                        "flow_count": 0,
                        "avg_feats": avg_f,
                    }

        for lk in selected_links:
            s_ip, d_ip = lk["src_ip"], lk["dst_ip"]
            host_info[s_ip]["flow_count"] += lk["flow_count"]
            host_info[d_ip]["flow_count"] += lk["flow_count"]
            if lk["is_malicious"]:
                host_info[s_ip]["role"] = "attacker_source"
                host_info[s_ip]["importance"] = max(
                    host_info[s_ip]["importance"], lk["max_combined"]
                )
                host_info[d_ip]["importance"] = max(
                    host_info[d_ip]["importance"], lk["max_combined"]
                )

        if primary_gateway in host_info:
            host_info[primary_gateway]["role"] = "target_gateway"
            host_info[primary_gateway]["importance"] = 1.0

        total_normal_filtered = max(0, len(all_links) - len(attack_links))
        return selected_links, host_info, total_normal_filtered

    def build_dual_subgraphs(
        self,
        g: Data,
        xai: XAIResult,
    ) -> tuple[SubgraphPayload, SubgraphPayload, PrivacyAuditPayload]:
        """Return (local_subgraph_with_real_ips, anonymized_cloud_subgraph, privacy_audit)."""
        selected_links, host_info, filtered_normal_hosts = self._aggregate_host_topology(g, xai)

        # Assign clean human-readable indexes per role
        attacker_idx = 0
        iot_idx = 0
        local_nodes: list[SubgraphNode] = []
        cloud_nodes: list[SubgraphNode] = []
        ip_to_cloud_short: dict[str, str] = {}

        # Deterministic ordering: gateway first, then attackers by score, then normal IoT
        role_rank = {"target_gateway": 0, "attacker_source": 1, "normal_iot": 2}
        sorted_hosts = sorted(
            host_info.values(),
            key=lambda h: (role_rank.get(h["role"], 3), -h["importance"], h["ip"]),
        )

        for h in sorted_hosts:
            hip = h["ip"]
            role = h["role"]
            anon_id = self.pseudonymize_ip(hip)
            short_tag = f"{self.prefix}-{anon_id[-4:]}"
            ip_to_cloud_short[hip] = short_tag

            if role == "target_gateway":
                local_lbl = f"Máy đích (Gateway)\n{hip}"
                cloud_lbl = f"Máy đích (Gateway)\n[{short_tag}]"
            elif role == "attacker_source":
                attacker_idx += 1
                prefix_lbl = "Kẻ tấn công" if attacker_idx == 1 else f"Kẻ tấn công #{attacker_idx}"
                local_lbl = f"{prefix_lbl}\n{hip}\n({h['flow_count']} luồng)"
                cloud_lbl = f"{prefix_lbl}\n[{short_tag}]\n({h['flow_count']} luồng)"
            else:
                iot_idx += 1
                local_lbl = f"Thiết bị IoT #{iot_idx}\n{hip}"
                cloud_lbl = f"Thiết bị IoT #{iot_idx}\n[{short_tag}]"

            summary_dict = {
                "out_ratio": round(float(h["avg_feats"][0]), 3),
                "in_ratio": round(float(h["avg_feats"][1]), 3),
                "srate_norm": round(float(h["avg_feats"][2]), 3),
                "drate_norm": round(float(h["avg_feats"][3]), 3),
            }
            local_nodes.append(
                SubgraphNode(
                    id=f"HOST_{anon_id[-6:]}",
                    label=local_lbl,
                    role=role,
                    importance=round(float(h["importance"]), 4),
                    flow_count=int(h["flow_count"]),
                    summary=summary_dict,
                )
            )
            cloud_nodes.append(
                SubgraphNode(
                    id=anon_id,
                    label=cloud_lbl,
                    role=role,
                    importance=round(float(h["importance"]), 4),
                    flow_count=int(h["flow_count"]),
                    summary=summary_dict,
                )
            )

        ip_to_local_id = {
            h["ip"]: f"HOST_{self.pseudonymize_ip(h['ip'])[-6:]}" for h in sorted_hosts
        }
        ip_to_cloud_id = {h["ip"]: self.pseudonymize_ip(h["ip"]) for h in sorted_hosts}

        local_edges: list[SubgraphEdge] = []
        cloud_edges: list[SubgraphEdge] = []

        for lk in selected_links:
            is_mal = bool(lk["is_malicious"])
            c_score = round(
                float(lk["max_combined"]) if is_mal else float(lk.get("display_score", 0.06)),
                4,
            )
            f_cnt = int(lk["flow_count"])
            bucket = (
                f"{f_cnt} luồng {lk['behavior']}" if is_mal else "Bình thường (AI bỏ qua)"
            )
            local_edges.append(
                SubgraphEdge(
                    source=ip_to_local_id[lk["src_ip"]],
                    target=ip_to_local_id[lk["dst_ip"]],
                    gnn_score=round(float(lk["max_gnn"]), 4),
                    attn_score=round(float(lk["max_attn"]), 4),
                    combined_score=c_score,
                    flow_count=f_cnt,
                    is_malicious=is_mal,
                    service_bucket=bucket,
                )
            )
            cloud_edges.append(
                SubgraphEdge(
                    source=ip_to_cloud_id[lk["src_ip"]],
                    target=ip_to_cloud_id[lk["dst_ip"]],
                    gnn_score=round(float(lk["max_gnn"]), 4),
                    attn_score=round(float(lk["max_attn"]), 4),
                    combined_score=c_score,
                    flow_count=f_cnt,
                    is_malicious=is_mal,
                    service_bucket=bucket,
                )
            )

        # Compose plain-Vietnamese human explanation sentence
        mal_links = [lk for lk in selected_links if lk["is_malicious"]]
        if mal_links:
            top = mal_links[0]
            total_mal_flows = sum(int(lk["flow_count"]) for lk in mal_links)
            num_attackers = len({lk["src_ip"] for lk in mal_links})
            local_src_desc = (
                f"IP {top['src_ip']}"
                if num_attackers == 1
                else f"{num_attackers} IP tấn công (mạnh nhất: {top['src_ip']})"
            )
            cloud_src_desc = (
                f"nguồn [{ip_to_cloud_short[top['src_ip']]}]"
                if num_attackers == 1
                else f"{num_attackers} nguồn tấn công (mạnh nhất: [{ip_to_cloud_short[top['src_ip']]}])"
            )
            local_exp = (
                f"Giải thích AI: Phát hiện {local_src_desc} bắn {total_mal_flows} luồng "
                f"({top['behavior']}, điểm XAI = {top['max_combined']:.2f}) vào đích {top['dst_ip']}; "
                f"đã loại trừ {filtered_normal_hosts} thiết bị IoT bình thường trong mạng."
            )
            cloud_exp = (
                f"Giải thích AI (Ẩn danh): Phát hiện {cloud_src_desc} bắn {total_mal_flows} luồng "
                f"({top['behavior']}, điểm XAI = {top['max_combined']:.2f}) vào Gateway [{ip_to_cloud_short[top['dst_ip']]}]; "
                f"đã loại trừ {filtered_normal_hosts} thiết bị IoT bình thường."
            )
        else:
            local_exp = "Lưu lượng mạng bình thường, không có luồng độc hại nổi bật."
            cloud_exp = "Lưu lượng mạng bình thường (đã ẩn danh IP)."

        local_sub = SubgraphPayload(
            nodes=local_nodes, edges=local_edges, explanation_text=local_exp
        )
        cloud_sub = SubgraphPayload(
            nodes=cloud_nodes, edges=cloud_edges, explanation_text=cloud_exp
        )
        audit = self.verify_zero_leakage(cloud_sub)
        return local_sub, cloud_sub, audit

    def anonymize_subgraph(
        self,
        g: Data,
        xai: XAIResult,
        max_edges: int = 24,
    ) -> tuple[SubgraphPayload, PrivacyAuditPayload]:
        """Backward-compatible helper returning the strict zero-leak Cloud subgraph + audit."""
        _local_sub, cloud_sub, audit = self.build_dual_subgraphs(g, xai)
        return cloud_sub, audit

    @staticmethod
    def verify_zero_leakage(payload: SubgraphPayload | dict) -> PrivacyAuditPayload:
        """Egress Guard: inspect serialized JSON and reject any raw IPv4, IPv6, or MAC."""
        serialized = (
            payload.model_dump_json()
            if isinstance(payload, SubgraphPayload)
            else json.dumps(payload)
        )
        ip4_found = bool(IPV4_REGEX.search(serialized))
        ip6_found = bool(IPV6_REGEX.search(serialized))
        mac_found = bool(MAC_REGEX.search(serialized))
        if ip4_found or ip6_found or mac_found:
            raise PrivacyLeakError(
                "Egress Guard blocked outbound subgraph: raw IP or MAC detected!"
            )
        return PrivacyAuditPayload(
            anonymized=True,
            raw_ip_leaked=False,
            hash_scheme="HMAC-SHA256-LOCAL-SALT",
            raw_bytes_uploaded=0,
        )
