# Kiểm tra hệ điện robot thật (urdf/real, 102.6 kg, 29 động cơ) — 2026-11-29

Số liệu đo: `cad/tools/power_budget.py` (chạy bằng `.venv/bin/python`). Datasheet: xem "Nguồn" cuối file.
Những gì chưa có datasheet thì ghi rõ là **giả định** hoặc **phải hỏi hãng**.

**Đã sửa (trừ mục 5): xem `2026-11-29-electrical-architecture.md`.** Mục 4: ước lượng F/T chỉ từ mô-men
khớp không dùng được khi treo tay thẳng, nên dùng gauge trên cổ móc. Mục 3 (cập nhật cùng ngày, theo tài liệu
hãng): AKE90-8 **xác nhận không có encoder đầu ra**, driver của nó chỉ đọc 1 encoder. Bạn yêu cầu mọi động cơ
phải biết vị trí khi bật nguồn như robot thương mại, nên cách "MCU đếm vòng + giá đỡ" bị bỏ; xem mục 4.

## Kết luận nhanh

| # | Vấn đề | Mức | Cách sửa |
|---|---|---|---|
| 1 | Pin 13S sạc đầy 54.6 V **vượt** giới hạn 52 V của driver CubeMars (10 con: 8 AKE90-8 + 2 AK60-39) | **Chặn** — cắm pin đầy là cháy driver | Pin 12S4P (50.4 V đầy) + mạch xả hãm (brake chopper) ~51 V |
| 2 | Năng lượng hãm ngược (regen) khi hạ người / tiếp đất: BMS đầy pin sẽ cắt sạc → bus vọt áp | **Chặn** | Brake chopper + điện trở xả trên bus 48 V, tụ bus |
| 3 | AKE90-8 chỉ có encoder phía motor (tỷ số 8:1): sau khi bật nguồn chỉ biết góc đầu ra modulo 45°; cổ tay cần 50°, cổ chân ~130° | **Chặn** cho khởi động/brownout giữa chừng | Thêm encoder tuyệt đối phía đầu ra (hoặc driver hỗ trợ dual encoder) |
| 4 | Cảm biến lực cổ tay 6 trục (`f`, `t`) và lực đệm móc (`pad`) có trong mô phỏng/quan sát của policy, **không có trong CAD/BOM** | **Chặn** cho chuyển sim→thật | Đệm móc: load cell trong lòng móc (bắt buộc). F/T: ước lượng từ mô-men khớp hoặc mua F/T tải nặng — cần bạn chọn |
| 5 | Không có E-stop/nguồn an toàn phù hợp robot đang treo (cắt điện = rơi) | **Chặn** cho thử thật | Dây bảo hiểm + tai treo trên ngực, E-stop mềm (giữ tư thế) + E-stop cứng chỉ khi có dây |
| 6 | Bo CAN: 29 động cơ, 3 giao thức → cần ≥ 4 kênh CAN | Cần chọn | Adapter CAN-FD 4–6 kênh hoặc module EtherCAT→CAN của ENCOS |
| 7 | 3 lidar Airy (Ethernet) nhưng Jetson + J401 chỉ có 1 cổng LAN; bay không có switch | Thiếu linh kiện | Switch gigabit nhỏ + đồng bộ thời gian (PTP) |
| 8 | Một tay ở tư thế xấu nhất: các khớp tay 2.2–2.7× mô-men định mức | Nhiệt, không phải điện | Giới hạn I²t trong controller, đo thời gian một tay khi có climb thật |
| 9 | Ngón tay (AK60-39) giữ 22–23 N.m = 93 % định mức **liên tục** khi treo hai tay | Nóng dần | Setpoint ngón vừa chạm, không ép qua điểm chạm |
| 10 | ENCOS: định mức 48 V, **áp tối đa vẫn chưa công bố** (bảng thông số đại lý); cả 4 mã đang dùng đều có bản "Double Encoder: Yes" | Phải hỏi hãng | Hỏi ENCOS áp max; đặt bản dual encoder |

Phần còn lại **làm được trong thực tế**: dung lượng pin, dòng pin, nguồn cho máy tính và cảm biến, encoder tuyệt đối trên 19/29 khớp.

## 1. Điện áp bus

| Driver | Áp cho phép | 13S (39.0–54.6 V) | 12S (36.0–50.4 V) |
|---|---|---|---|
| CubeMars AK V3 (AK60-39) | 18–52 V | **vượt 2.6 V** | OK, còn 1.6 V |
| CubeMars DRV80-4830-1C-A4 (driver của AKE90-8, tài liệu V1.0.0 2025-06) | 18–52 V, định mức 48 V | **vượt** | OK, còn 1.0 V trên đỉnh 51 V |
| MyActuator RMD-X15-450 (loại 72 V) | chịu tới 90 V | OK | OK |
| MyActuator loại 48 V (để tham khảo) | chịu tới 55 V | sát giới hạn | OK |
| ENCOS EC-A (A13720, A10020, A8112: định mức 48 V) | **chưa công bố** (dòng "H" của họ định mức 72 V) | hỏi hãng | hỏi hãng |

Đề xuất: **12S4P** 21700 5 Ah (864 Wh, ~3.8 kg), không phải 13S4P. Hệ quả:
- Tốc độ không tải giảm theo áp: X15 khuỷu 8.3 rad/s ở 48 V → 7.5 ở 43 V danh định, 6.2 ở 36 V cạn pin; cần 5.2 → vẫn đủ.
  Hông pitch (ENCOS) 14.6 → ~11 rad/s khi cạn pin, dưới mức 12 rad/s chạy bộ cần (chạy bộ đã nằm ngoài phạm vi xác minh).
- Mô-men không đổi (do dòng quyết định).

Giữ 13S nhưng giới hạn sạc 4.0 V/cell (52.0 V) là không được: không còn biên cho regen.

## 2. Regen, precharge, bảo vệ

- **Brake chopper** trên bus: ngưỡng ~51 V (12S), điện trở ~2–4 Ω, 200–300 W liên tục. Robot hạ người xuống bằng tay hoặc bật nhảy/tiếp đất trả năng lượng về bus; BMS đầy pin thường cắt dòng sạc → không có nó áp sẽ vọt qua 52 V.
- **Precharge**: 29 driver có tụ đầu vào → dòng xung khi cắm. Công tắc chính có điện trở precharge (hoặc XT90-S chống tia lửa + contactor).
- **Cầu chì**: tổng 150–200 A; mỗi chi (tay trái, tay phải, chân trái, chân phải) 60–80 A.
- Dây: trục chính 8–10 AWG silicone, mỗi chi 10–12 AWG, mỗi động cơ theo connector của hãng (XT30/XT60).

## 3. Công suất và pin (`power_budget.py`)

Mô-men giữ đo trên `urdf/real/scene.xml` tại keyframe `hang_on_rung` (đã ổn định 2 s). Tổn hao đồng
= (τ/Km)²; Km của AKE90-8 lấy từ datasheet (0.674 × 8 N.m/√W), các động cơ khác **giả định** tổn hao
50–110 W ở mô-men định mức (thay khi ENCOS/MyActuator gửi R và Kt).

| Trường hợp | Kết quả |
|---|---|
| Treo hai móc (tư thế stowed) | động cơ 108 W + điện tử ~132 W = **~240 W, 5 A** → ~3 giờ trên 750 Wh dùng được (13S) / ~2.9 giờ (12S) |
| Một tay ở tư thế xấu nhất của envelope (cận trên: mọi khớp ở max riêng của nó) | đồng ~4.4 kW → **~110 A** ở 39 V |
| Pin 4P cell xả cao (Molicel P50B, 60 A/cell) | 240 A liên tục → đủ |
| Pin 4P cell Samsung 50S (25 A/cell) | 100 A → **không đủ** cho tư thế một tay xấu nhất |

→ Cell phải là loại ≥ 45–60 A (P50B-class); BMS ≥ 150 A liên tục, 300 A xung.

Hai móc thì tay gần như thẳng, lực đi qua kết cấu (các khớp tay < 20 N.m). Tốn điện là lúc **một tay**:
2.2–2.7× định mức trên mọi khớp tay → tổn hao 5–7× định mức → chỉ được vài giây đến vài chục giây.
Đây là giới hạn nhiệt: controller cần mô hình I²t + đọc nhiệt độ driver. Cần đo thời gian pha một tay
dài nhất khi đã có reference climb của robot thật (Task 6).

## 4. Định vị vị trí ban đầu (homing / zero)

| Động cơ | Encoder | Dải khớp | Cần homing khi bật nguồn? |
|---|---|---|---|
| ENCOS EC-A (13 con, bản dual encoder) | 2 encoder, đầu ra tuyệt đối 1 vòng | 65–230° (< 360°) | **Không** — đặt đúng SKU "dual encoder" |
| MyActuator X15-450 (2 khuỷu) | dual ABS 17 bit vào / 17 bit ra | 110° | **Không** |
| CubeMars AK60-39 V3 (2 ngón) | dual encoder, nhớ vị trí đầu ra | 110° | **Không** |
| CubeMars AKE90-8 (4 cổ tay + 4 cổ chân) | **xác nhận**: AKE90-8 chỉ là động cơ + hộp số (3 dây pha, nam châm Ø6 sau trục động cơ). Driver DRV80-4830-1C-A4 gắn sau lưng đọc **một** encoder 21 bit tuyệt đối 1 vòng ở trục động cơ, không có cổng encoder thứ hai. 8:1 → chỉ biết góc ra modulo 45° | cổ tay 50°, cổ chân ~90° khớp × 1.44 ≈ 130° ở trục động cơ | **Có** — chưa giải quyết |

Khớp qua cơ cấu (hông roll 1.4, gối 1.04–2.2, cổ chân 2 thanh): encoder ở trục động cơ, góc khớp
tính qua động học cơ cấu; bảng tra phải hiệu chuẩn một lần trên đồ gá.

AKE90-8: yêu cầu (của bạn) là mọi động cơ biết vị trí khi bật nguồn, kể cả khi mất điện thoáng qua lúc
đang treo. Giá đỡ / dò chặn cơ khí bị loại. CubeMars không bán bản nào có encoder đầu ra. **Đã chọn cách 1**
(vẽ trong `cad/src/real/encoders.py`, xem bản kiến trúc mục 4):
1. **(Đề xuất) Giữ AKE90-8, thêm encoder tuyệt đối phía đầu ra**: vòng nam châm trên moay-ơ đầu ra (moay-ơ
   gimbal / tay quay cổ chân), đầu đọc trên tấm gá đứng yên (RLS AksIM-2 off-axis hoặc MagnTek MT6835 +
   vòng nhiều cực). Chỉ cần chọn đúng 1 trong 8 vòng (±22.5°), nên 12–14 bit là thừa. Đọc qua một nút nhỏ
   (cổ tay: trên wrist link; cổ chân: trên bắp chân) lên CAN. Khi bật nguồn MCU tính số vòng k rồi cộng
   offset k·45° cho driver. Cơ khí không đổi, thêm 8 đầu đọc + 4 nút + dây.
2. Thay AKE90-8 bằng module có sẵn 2 encoder (mọi mã ENCOS A-series đều "Double Encoder: Yes"; gần cỡ nhất
   là EC-A9020-P2-23.625H: 280 N.m đỉnh, 1.74 kg, định mức 72 V). Phải vẽ lại cổ tay và cổ chân,
   nặng thêm ~0.3 kg mỗi con.

Hiệu chuẩn zero một lần sau lắp ráp (mọi khớp): đồ gá chốt định vị theo tư thế 0 của CAD, lưu offset
trong cấu hình controller (không chỉ trong flash driver). Mô phỏng giả định sai lệch zero σ = 0.003 rad
(0.17°, `SEN_BIAS['q']`); đồ gá phải đạt mức đó, nếu không thì tăng giá trị này và train lại.

## 5. Giao tiếp

- 29 động cơ: tay trái 8, tay phải 8, eo 1, mỗi chân 6 (hông 3, gối 1, 2 AKE cổ chân).
- CAN cổ điển 1 Mbit/s: lệnh + phản hồi 8 byte ≈ 250 µs/động cơ. Driver tự chạy vòng PD (MIT mode),
  máy chủ gửi setpoint 250 Hz (policy 25 Hz, nội suy) → 4 bus ≈ 50 % tải: [tay T], [tay P + eo], [chân T], [chân P].
  Muốn 500 Hz: 6–8 bus hoặc CAN-FD.
- 3 giao thức (ENCOS, MyActuator RMD, CubeMars) có thể chung bus nếu cùng bitrate và **ID gửi lẫn ID
  phản hồi không trùng** (RMD phản hồi 0x240+id; CubeMars/ENCOS có quy tắc riêng) → lập bảng ID trước khi đi dây.
- "CAN board" trong bay (40 × 60 mm) phải là loại ≥ 4 kênh: adapter USB/PCIe CAN-FD 4–6 kênh,
  hoặc module EtherCAT→CAN của ENCOS.
- Mô phỏng đã randomize trễ setpoint 0–20 ms (`DR_LAG`), khớp với bus thật.

## 6. Cảm biến: mô phỏng đọc gì, robot thật có gì

| Quan sát của policy | Trong mô phỏng | Trên robot thật (CAD) | Việc cần làm |
|---|---|---|---|
| `q`, `dq` | encoder | encoder động cơ | OK (trừ AKE90-8, mục 4) |
| `tau` (σ 0.3 N.m) | mô-men actuator | ước lượng từ dòng | Sai số thật do ma sát hộp số cỡ vài % đỉnh (5–20 N.m) — đo trên bàn thử, rồi tăng σ và train lại hoặc bỏ khỏi quan sát |
| `acc`, `gyro`, `mag` | IMU | MTi-630 | OK; từ kế cạnh 29 động cơ hàng chục ampe sẽ nhiễu theo tải — cân nhắc bỏ `mag` |
| `f`, `t` (F/T 6 trục mỗi cổ tay, σ 0.5 N) | site `s_ft_L/R` tại gốc móc | **không có** | (a) ước lượng từ mô-men khớp qua Jacobian (không thêm phần cứng, nhiễu lớn hơn → train lại), hoặc (b) F/T tải nặng (treo một tay ~1 kN tĩnh, va đập 3 g ~3 kN): đắt, nặng 0.3–0.5 kg mỗi cái |
| `pad` (lực đệm móc; `_holding` cần > 20 N) | touch `s_grip_L/R` | **không có** | Load cell / strain gauge trong lòng móc + ADC lên CAN. Rẻ, nhẹ, bắt buộc |
| bản đồ lidar | 3 Airy | 3 Airy | Thêm switch Ethernet; nguồn lidar từ DC-DC; PTP đồng bộ thời gian |

## 7. Máy tính và nguồn phụ

- DC-DC: đầu vào **18–75 V** (bao 12S cạn 36 V và xung regen), ra 12 V ~100 W (Jetson qua carrier,
  3 Airy, switch, IMU). Khớp lại dải đầu vào của carrier J401 và của Airy với datasheet.
- Nguồn điện tử phải cấp từ trước công tắc động cơ: tắt động cơ (E-stop) mà Jetson vẫn chạy để ghi log
  và giữ trạng thái.

Đối chiếu điện áp (2026-11-29, theo datasheet; nguồn ở cuối file):

| Thiết bị | Nhận | Cấp từ | Kết luận |
|---|---|---|---|
| Driver CubeMars DRV80-4830 (AKE90-8), AK60-39 | 18–52 V | bus 36.0–51.0 V | OK, đỉnh còn 1.0 V |
| ENCOS EC-A (13 con) | định mức 48 V, max chưa công bố | bus | **hỏi hãng** |
| MyActuator X15-450 (bản 72 V) | tới 90 V | bus | OK; hỏi áp tối thiểu (pin cạn 36 V) |
| DC-DC 1/4 brick CQB100W-48S12 | 18–75 V vào, 12 V 8.3 A ra | bus, trước contactor | OK |
| Jetson Orin NX + reComputer J401 | 9–19 V | 12 V | OK (bản Robotics J401 nhận 19–54 V, cắm thẳng bus được nhưng bỏ DC-DC thì mất cách ly) |
| 3 × RoboSense Airy | 9–32 V, < 8 W mỗi con | 12 V | OK |
| IMU MTi-630 | 4.5–24 V, ~0.5 W | 12 V (hoặc 5 V USB từ Jetson) | OK |
| Switch Ethernet 8 cổng | chưa chọn mã | 12 V | **chọn loại nhận 9–36 V** (switch nhúng công nghiệp) |
| 2 × MCU STM32H723 (bo tự làm) | 12 V → buck 5 V / LDO 3.3 V | 12 V | OK |
| Nút gauge ở bàn tay (STM32G0 + ADS1220) | 3.3 V | **chưa có nguồn**: trước giờ chỉ đi CAN tới đó | lấy 48 V từ dây nhánh ngón tay, buck chịu ≥ 60 V vào (loại LMR36006) xuống 3.3 V |

Tải 12 V: Jetson + carrier ≤ 40 W (MAXN 25 W + ngoại vi), 3 Airy 24 W, switch ~5 W, MCU + IMU ~3 W
→ ~72 W trên 100 W của DC-DC (72 %).

## 8. An toàn khi treo

- Không có phanh trên động cơ nào: mất điện = tay xụi → robot rơi. Khi thử: **luôn có dây bảo hiểm**
  từ giàn treo xuống **tai treo trên khung ngực** (chưa có trong CAD — cần thêm, chịu ≥ 3 × 1 kN).
- E-stop 2 tầng: mềm = giữ tư thế hiện tại, giảm tốc (có điện); cứng = cắt 48 V động cơ, chỉ an toàn khi
  dây bảo hiểm đang đỡ.
- Watchdog trong driver: mất lệnh CAN quá ~50 ms → giữ vị trí/đệm, không thả lỏng.

## Hỏi hãng (trước khi mua)

- **ENCOS**: điện áp tối đa/cho phép, R pha và Kt, xác nhận đầu ra tuyệt đối và đúng SKU dual encoder,
  cách đặt zero, phạm vi ID CAN, giao thức.
- **CubeMars**: ~~driver nào cho AKE90-8~~ (đã có: DRV80-4830-1C-A4, 1 encoder); có bản driver 2 encoder
  cho AKE90-8 không (các mã "2D" của họ chỉ có cho cỡ AK48–AK70); R/Kt AK60-39.
- **MyActuator**: X15-450 chạy 36–50 V có ổn không (áp tối thiểu của driver), R pha, dòng bus.

## Nguồn

- CubeMars AK series module manual V3.0 (18–52 V): https://img.cubemars.com/products/cubemars-product-parameter/AK-Series-Module-Product-Manual-v3.0.0-Download.pdf
- CubeMars AK60-4820 driver instructions: https://www.cubemars.com/data/cms/202602/big-size-driver-board-ak60-4820-1c-a2-driver-installation-instructions.pdf
- AKE90-8 KV35 thông số (Kt 0.272, Km 0.674, R 164 mΩ, 21/72 A): https://wiki.openelab.io/cubemars/cubemars-ake90-8-actuator-motor-compact-high-torque-power-module
- AK60-39 V3 dual encoder / nhớ vị trí: https://www.cubemars.com/product/ak60-39-v3-0-kv80-robotic-actuator.html
- MyActuator X series manual (48 V chịu 55 V, 72 V chịu 90 V): https://files.seeedstudio.com/products/Myactuator/User_Manual_X_Series_Products_V1.1.pdf
- RMD-X15-450 (72 V, dual ABS 17 bit): https://myactuator.pages.dev/products/rmd-x-series/rmd-x15-p20-450
- CubeMars DRV80-4830-1C-A4 (driver AKE90-8: 18–52 V, 30 A RMS / 90 A, CAN 1 Mbps, 21 bit 1 vòng, XT60PW + GH1.25 ở mép bo, bo gắn nắp sau): https://www.cubemars.com/data/cms/202607/ak80-4830-1c-a4-driver-installation-instructions.pdf
- AKE90-8 bản vẽ + thông số (48 V, 3 dây pha U/V/W, "Induced Magnet Ø6" sau trục): https://img.cubemars.com/products/cubemars-product-parameter/AKE90-8-KV35.pdf
- ENCOS bảng thông số + bản vẽ lắp đặt (đầu cắm "电源和CAN接口" trên mép nắp sau): https://aifitlab.com/products/encos-ec-a13720-p1-11-4-motor , https://aifitlab.com/products/encos-ec-a10020-p2-24-motor , https://aifitlab.com/products/encos-ec-a10020-p1-12-motor , https://aifitlab.com/products/encos-ec-a8112-p1-18-motor
- Jetson carrier reComputer J401: 9–19 V (bản Robotics J401: 19–54 V XT30): https://wiki.seeedstudio.com/J401_carrierboard_Hardware_Interfaces_Usage/
- RoboSense Airy: 9–32 V, < 8 W: https://wiki.openelab.io/robosense/robosense-airy
- Xsens MTi-630: 4.5–24 V, ~0.3–0.5 W: https://mtidocs.xsens.com/electrical-specifications
- DC-DC 1/4 brick 18–75 V → 12 V 100 W (Cincon CQB100W-48S12 hoặc XP QSB10048S12): https://www.mouser.com/datasheet/2/75/CQB100W_V13-2526070.pdf
- ENCOS dual encoder, CAN 2000 Hz (đại lý): https://store.foxtech.com/pytcher-a10020-p2-24-bionic-robot-joint-motor/ , https://aifitlab.com/products/encos-ec-a10020-p1-12-motor
