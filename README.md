# Federated BotnetGAT + Dynamic FCIL + Graph XAI (Event-Driven Multi-Round FedAvg & FedRS)

Hệ thống demo thời gian thực cho đồ án: **Federated GAT (`BotnetGAT` dùng `GATv2Conv`) kết hợp Graph XAI (`GNNExplainer + Attention Rollout`)** theo kiến trúc **Federated Learning chuẩn thực tế (khởi đầu đúng 4 lớp gốc, Model-Based OOD, SOC HITL 2 nhánh, Global Schema Registry, Đa vòng FedAvg + FedRS + Đồng bộ Prototype, và Zero-Raw-Data Privacy)**.

## 1. Các Nguyên lý Thiết kế Chuẩn FL Đã Áp dụng
1. **Khởi đầu đúng 4 lớp gốc** (`Normal`, `DDoS`, `DoS`, `Reconnaissance` từ `fed_gat_global_model_4cls.pth`) — không gắn sẵn lớp thứ 5 ảo.
2. **Phát hiện OOD thuần không gian đặc trưng (`shared/ood_engine.py`)**: Kết hợp khoảng cách Cosine tới **Class Prototypes** (vector 128 chiều `graph_emb`) và **Energy / Entropy**, bắt được mẫu ngoài phân phối kể cả khi Softmax tự tin sai (`>95%`), không phụ thuộc điều kiện cứng theo kịch bản.
3. **Bắt buộc SOC duyệt (Strict HITL) & Global Schema Registry (`POST /api/soc/triage`)**: Chống *self-poisoning* và chống xung đột `class_id` giữa các Client. Hỗ trợ linh hoạt 2 nhánh:
   - **Nhánh A — 4-Class Concept/Domain Drift FL:** Gán cụm OOD vào 1 trong 4 lớp gốc (vd: `DoS`) để học biến thể tấn công mới mà giữ nguyên kiến trúc 4 lớp.
   - **Nhánh B — Dynamic Class-Incremental FL (`4 → 5 → K`):** Đăng ký họ tấn công hoàn toàn mới (vd: `SlowHTTP_Flood`, `BruteForce`) trên Server Schema Registry → mở rộng động tầng phân loại `classifier.4` mà bảo toàn 100% độ chính xác 4 lớp gốc.
4. **Cập nhật Client ↔ Server Đa vòng Hội tụ (Flower gRPC):**
   - Mỗi phiên chạy **3 vòng FL liên tiếp (`3 rounds × 3 epochs`)** + hỗ trợ chạy thủ công/định kỳ + **tự đồng bộ (`GET /api/model/sync`)** cho Client kết nối muộn/khởi động lại.
   - **FedAvg chuẩn theo tỷ lệ số mẫu `n_k / Σ n_j`** cho toàn bộ backbone & 4 lớp gốc (bỏ hằng số cứng `0.80/0.20`), kết hợp **Experience Replay** và **FedRS Masked Softmax + Masked Aggregation** chỉ kích hoạt riêng cho dòng trọng số lớp mở rộng `c ≥ 4` mà Client bị khuyết nhãn.
   - Đồng bộ thêm **Class Prototypes** (vector trung bình 128 chiều, `0 B` dữ liệu thô) để Client 2 tự động nhận diện biến thể/lớp mới là *In-Distribution*.
5. **Strict Zero-Raw-Data Privacy trên luồng vận hành thật:** Luồng phòng thủ trực tiếp **tắt hoàn toàn** Cloud XAI Benchmark (`0 B` gói tin/ma trận `x, edge_attr` rời Edge). So sánh độ trễ Edge vs Cloud tách riêng thành nút **Offline XAI Benchmark** (`POST /api/benchmark/offline-xai`) dùng đồ thị giả lập.

## 2. Khởi chạy Hệ thống

### Cách A: Chạy nhanh 1 lệnh PowerShell
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_demo_local.ps1
```

### Cách B: Mở 3 cửa sổ Terminal thủ công
```powershell
# Terminal 1 — Cloud Server + Global Schema Registry + Flower gRPC (:8000 / :8080)
python -m server.app

# Terminal 2 — Edge Client 1: Smart Home (:8001 / Target :9001)
$env:CLIENT_ID="client1"; $env:DOMAIN_NAME="smart_home"; $env:CLIENT_UI_PORT="8001"; $env:TARGET_PORT="9001"; python -m edge_client.main

# Terminal 3 — Edge Client 2: Smart Factory (:8002 / Target :9002)
$env:CLIENT_ID="client2"; $env:DOMAIN_NAME="smart_factory"; $env:CLIENT_UI_PORT="8002"; $env:TARGET_PORT="9002"; python -m edge_client.main
```

## 3. Hai Kịch bản Thuyết trình Song song (Kali Linux / Dry-Run)
Mở 3 tab trình duyệt: Server SOC (`http://localhost:8000`), Client 1 (`http://localhost:8001`), Client 2 (`http://localhost:8002`).

- **Kịch bản A — Học thích nghi biến thể mới giữ nguyên 4 lớp (Drift FL):**
  1. Bắn tấn công `slowhttptest` vào Client 1 (`:9001`) → Cổng OOD phát hiện `Unknown_OOD` và cách ly cục bộ.
  2. Trên Cloud SOC (`:8000`), ở khung **Nhánh A**, chọn `client1` → gán vào lớp `2: DoS` → Client 1 gom đủ `5/5` mẫu cùng cụm embedding → Tự động chạy phiên **FL 3 vòng FedAvg chuẩn (`n_k/N`)**.
  3. Bắn cùng tấn công sang Client 2 (`:9002`, `0` mẫu cục bộ) → Client 2 nhận diện chính xác `DoS` (*In-Distribution*) và đẩy Subgraph XAI ẩn danh lên SOC.
- **Kịch bản B — Mở rộng động `4 → 5 → K` lớp (Dynamic FCIL):**
  1. Bấm **Reset (Base 4-Cls v1)** trên Server (`:8000`).
  2. Bắn tấn công họ mới (vd: `BruteForce` hoặc `SlowHTTP`) vào Client 1 → Cổng OOD cách ly cục bộ.
  3. Trên Cloud SOC (`:8000`), ở khung **Nhánh B**, nhập tên lớp mới (vd: `SlowHTTP_Flood`) → bấm **+ Tạo Lớp Mới (K → K+1)** → Server cấp `class_id = 4`, mở rộng đầu phân loại `4 → 5`, chạy phiên **FL 3 vòng FedAvg + FedRS + Prototype Sync**.
  4. Bắn cùng tấn công sang Client 2 (`:9002`) → Client 2 (`0` mẫu cục bộ) nhận diện ngay `SlowHTTP_Flood` (*In-Distribution*) mà vẫn giữ nguyên độ chính xác 4 lớp gốc.

## 4. Kiểm thử Tự động
```powershell
python -m pytest tests/test_phase0_1.py tests/test_auto_fl_round.py tests/test_phase3_client.py -v -s
python tests/test_e2e_live_grpc.py
```
