"""Dual-Mode Real Packet Capture for Kali Linux Attacks (Scapy/Npcap + IoT Target Honeypot).

Supports:
1. Live IoT Target Honeypot on `target_port` (TCP/HTTP + UDP):
   - Always works without requiring Administrator elevation.
   - Accepts real `slowhttptest`, `hydra`, `curl`, HTTP floods, TCP/UDP floods from Kali VM.
2. Live Scapy/Npcap Packet Sniffer on host NIC:
   - Captures raw TCP SYN floods (`hping3 -S`), `nmap -sS` stealth scans, and UDP bursts
     directly at packet layer whenever Npcap capture permissions are available.
"""

from __future__ import annotations

import logging
import queue
import socket
import threading
import time
from typing import Callable

from shared.flow_extractor import PacketRecord, build_live_graph_from_packets

logger = logging.getLogger("edge.capture")


class LiveTrafficCapture:
    """Captures real network attacks from Kali VM and builds sliding-window PyG graphs."""

    def __init__(
        self,
        domain: str,
        target_port: int,
        on_graph_ready: Callable,
        on_packet_logged: Callable[[dict], None] | None = None,
        sniff_iface: str | None = None,
        window_packets: int = 18,
        window_seconds: float = 1.8,
    ) -> None:
        self.domain = domain
        self.target_port = target_port
        self.on_graph_ready = on_graph_ready
        self.on_packet_logged = on_packet_logged
        self.sniff_iface = sniff_iface
        self.window_packets = window_packets
        self.window_seconds = window_seconds

        self._pkt_queue: queue.Queue[PacketRecord] = queue.Queue(maxsize=4000)
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._scapy_active: bool = False
        self._honeypot_active: bool = False
        self.total_packets: int = 0
        self.current_window_fill: int = 0
        self._tcp_sock: socket.socket | None = None
        self._udp_sock: socket.socket | None = None

    @property
    def status(self) -> dict[str, object]:
        return {
            "target_port": self.target_port,
            "honeypot_active": self._honeypot_active,
            "scapy_sniffer_active": self._scapy_active,
            "total_packets": self.total_packets,
            "window_fill": self.current_window_fill,
            "window_target": self.window_packets,
        }

    def start(self) -> None:
        self._stop_event.clear()
        workers = [
            threading.Thread(
                target=self._run_tcp_honeypot,
                name=f"TCPHoneypot-{self.target_port}",
                daemon=True,
            ),
            threading.Thread(
                target=self._run_udp_honeypot,
                name=f"UDPHoneypot-{self.target_port}",
                daemon=True,
            ),
            threading.Thread(
                target=self._run_scapy_sniffer,
                name=f"ScapySniffer-{self.target_port}",
                daemon=True,
            ),
            threading.Thread(
                target=self._run_window_aggregator,
                name=f"WindowAgg-{self.target_port}",
                daemon=True,
            ),
        ]
        for t in workers:
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop_event.set()
        for sock in (self._tcp_sock, self._udp_sock):
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass

    def enqueue_packet(self, pkt: PacketRecord) -> None:
        self.total_packets += 1
        try:
            self._pkt_queue.put_nowait(pkt)
        except queue.Full:
            pass
        if self.on_packet_logged is not None:
            try:
                self.on_packet_logged(
                    {
                        "ts": round(pkt.timestamp, 3),
                        "src": f"{pkt.src_ip}:{pkt.src_port}",
                        "dst": f"{pkt.dst_ip}:{pkt.dst_port}",
                        "proto": pkt.proto,
                        "flags": pkt.tcp_flags,
                        "len": pkt.length,
                        "slow_http": pkt.is_slow_http,
                    }
                )
            except Exception:
                pass

    def inject_packets(self, packets: list[PacketRecord], source_mode: str = "dry_run") -> None:
        """Directly construct and dispatch a graph from packet records (for dry-run / tests)."""
        for p in packets:
            self.total_packets += 1
        graph, stats = build_live_graph_from_packets(packets, domain=self.domain)
        self.on_graph_ready(graph, stats, source_mode)

    def _handle_tcp_conn(self, conn: socket.socket, addr: tuple[str, int], local_ip: str) -> None:
        src_ip, src_port = addr[0], addr[1]
        conn.settimeout(1.5)
        try:
            # Record initial TCP connection arrival
            t_conn = time.time()
            data = b""
            try:
                data = conn.recv(2048)
            except socket.timeout:
                # Client opened connection and stalled -> Slowloris signature!
                self.enqueue_packet(
                    PacketRecord(
                        timestamp=time.time(),
                        src_ip=src_ip,
                        dst_ip=local_ip,
                        src_port=src_port,
                        dst_port=self.target_port,
                        proto="HTTP_SLOW",
                        length=64,
                        tcp_flags="PA",
                        is_slow_http=True,
                    )
                )
                return

            if not data:
                self.enqueue_packet(
                    PacketRecord(
                        timestamp=t_conn,
                        src_ip=src_ip,
                        dst_ip=local_ip,
                        src_port=src_port,
                        dst_port=self.target_port,
                        proto="TCP",
                        length=60,
                        tcp_flags="S",
                        is_slow_http=False,
                    )
                )
                return

            # Detect incomplete HTTP headers (Slowloris / slowhttptest)
            is_http = data.startswith((b"GET ", b"POST ", b"HEAD ", b"PUT "))
            is_incomplete_http = is_http and (b"\r\n\r\n" not in data)
            is_login_probe = b"/iot/login" in data or b"Authorization:" in data

            self.enqueue_packet(
                PacketRecord(
                    timestamp=time.time(),
                    src_ip=src_ip,
                    dst_ip=local_ip,
                    src_port=src_port,
                    dst_port=self.target_port,
                    proto="HTTP_SLOW" if is_incomplete_http else "TCP",
                    length=len(data),
                    tcp_flags="R" if is_login_probe else "PA",
                    is_slow_http=is_incomplete_http,
                )
            )

            if is_incomplete_http:
                # Read up to 2 follow-up slow header chunks from slowhttptest
                for _ in range(2):
                    try:
                        chunk = conn.recv(512)
                        if not chunk:
                            break
                        self.enqueue_packet(
                            PacketRecord(
                                timestamp=time.time(),
                                src_ip=src_ip,
                                dst_ip=local_ip,
                                src_port=src_port,
                                dst_port=self.target_port,
                                proto="HTTP_SLOW",
                                length=len(chunk),
                                tcp_flags="PA",
                                is_slow_http=True,
                            )
                        )
                    except socket.timeout:
                        break
            elif is_login_probe:
                resp = (
                    b"HTTP/1.1 401 Unauthorized\r\n"
                    b"WWW-Authenticate: Basic realm=\"IoT-Gateway\"\r\n"
                    b"Content-Length: 12\r\nConnection: close\r\n\r\nUnauthorized"
                )
                conn.sendall(resp)
            elif is_http:
                resp = (
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    b"Content-Length: 27\r\nConnection: close\r\n\r\n"
                    b"{\"iot_gateway\":\"reachable\"}"
                )
                conn.sendall(resp)
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _run_tcp_honeypot(self) -> None:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("0.0.0.0", self.target_port))
            sock.listen(256)
            sock.settimeout(1.0)
            self._tcp_sock = sock
            self._honeypot_active = True
            logger.info(
                "[%s] IoT Target TCP/HTTP Honeypot listening on 0.0.0.0:%d",
                self.domain,
                self.target_port,
            )
            while not self._stop_event.is_set():
                try:
                    conn, addr = sock.accept()
                    local_ip = conn.getsockname()[0]
                    threading.Thread(
                        target=self._handle_tcp_conn,
                        args=(conn, addr, local_ip),
                        daemon=True,
                    ).start()
                except socket.timeout:
                    continue
                except OSError:
                    break
        except Exception as exc:
            logger.warning("TCP Honeypot on port %d failed: %s", self.target_port, exc)
        finally:
            self._honeypot_active = False

    def _run_udp_honeypot(self) -> None:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("0.0.0.0", self.target_port))
            sock.settimeout(1.0)
            self._udp_sock = sock
            while not self._stop_event.is_set():
                try:
                    data, addr = sock.recvfrom(4096)
                    self.enqueue_packet(
                        PacketRecord(
                            timestamp=time.time(),
                            src_ip=addr[0],
                            dst_ip=sock.getsockname()[0],
                            src_port=addr[1],
                            dst_port=self.target_port,
                            proto="UDP",
                            length=len(data),
                            tcp_flags="",
                            is_slow_http=False,
                        )
                    )
                except socket.timeout:
                    continue
                except OSError:
                    break
        except Exception as exc:
            logger.warning("UDP Honeypot on port %d failed: %s", self.target_port, exc)

    def _run_scapy_sniffer(self) -> None:
        """Capture raw L3/L4 attack packets (e.g., hping3 SYN floods) via Scapy + Npcap."""
        try:
            from scapy.all import IP, TCP, UDP, sniff  # type: ignore
        except Exception as exc:
            logger.info("Scapy unavailable (%s); using Honeypot socket capture.", exc)
            return

        def _on_pkt(pkt) -> None:
            if not pkt.haslayer(IP):
                return
            ip_layer = pkt[IP]
            if pkt.haslayer(TCP):
                tcp = pkt[TCP]
                if int(tcp.dport) != self.target_port:
                    return
                flags = str(tcp.flags)
                # Only log pure SYN / RST / FIN here to avoid duplicating Honeypot established payload
                if "S" in flags and "A" not in flags:
                    self.enqueue_packet(
                        PacketRecord(
                            timestamp=float(pkt.time),
                            src_ip=str(ip_layer.src),
                            dst_ip=str(ip_layer.dst),
                            src_port=int(tcp.sport),
                            dst_port=int(tcp.dport),
                            proto="TCP",
                            length=len(pkt),
                            tcp_flags=flags,
                            is_slow_http=False,
                        )
                    )
            elif pkt.haslayer(UDP):
                udp = pkt[UDP]
                if int(udp.dport) != self.target_port:
                    return
                # Handled by UDP honeypot unless raw spoofed
                pass

        try:
            bpf = f"tcp dst port {self.target_port}"
            self._scapy_active = True
            logger.info(
                "[%s] Scapy/Npcap live sniffer active (filter='%s', iface=%s)",
                self.domain,
                bpf,
                self.sniff_iface or "default",
            )
            sniff(
                iface=self.sniff_iface,
                filter=bpf,
                prn=_on_pkt,
                store=False,
                stop_filter=lambda _: self._stop_event.is_set(),
            )
        except Exception as exc:
            self._scapy_active = False
            logger.info(
                "[%s] Scapy sniffer inactive (%s); Target Honeypot on :%d remains active.",
                self.domain,
                exc,
                self.target_port,
            )

    def _run_window_aggregator(self) -> None:
        buf: list[PacketRecord] = []
        window_start = time.time()

        while not self._stop_event.is_set():
            try:
                pkt = self._pkt_queue.get(timeout=0.25)
                if not buf:
                    window_start = time.time()
                buf.append(pkt)
                self.current_window_fill = len(buf)
            except queue.Empty:
                pass

            now = time.time()
            enough_pkts = len(buf) >= self.window_packets
            timed_out = len(buf) >= 4 and (now - window_start) >= self.window_seconds

            if enough_pkts or timed_out:
                batch = buf[: self.window_packets]
                buf = buf[self.window_packets :]
                self.current_window_fill = len(buf)
                window_start = now
                try:
                    graph, stats = build_live_graph_from_packets(
                        batch, domain=self.domain
                    )
                    self.on_graph_ready(graph, stats, "live_kali")
                except Exception as exc:
                    logger.warning("Error building graph from live packets: %s", exc)
