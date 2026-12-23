# Kiến trúc điện và điều khiển của robot thật — 2026-11-29

**Cập nhật 06/12/2026, bố trí nguồn gọn:** bỏ kệ điện sau lưng (contactor GX12BA, cầu chì Class T + đế, shunt 8255, 4 cầu chì MIDI + 2 đế USCC1I trên ray DIN, rơ-le an toàn Pilz trong hộp kín, nút E-stop/reset XB5). Thay bằng linh kiện tích hợp: BMS trong pin là công tắc chính (MOSFET xả, precharge, ngắt quá dòng/ngắn mạch, cầu chì bắt bu-lông 58 V trong vỏ pin); một **bo chia nguồn** 120 × 85 × 25 mm trong ngực (công tắc MOSFET cho bus động cơ có precharge, 6 cầu chì hàn trên bo, cảm biến dòng Hall, brake chopper); một nút E-stop đỏ 16 mm cạnh nút nguồn trên tấm lưng. Sau lưng chỉ còn balo pin. Các mục bên dưới đã sửa theo; báo cáo 03–04/12 trong `docs/design_review` là lịch sử của phương án cũ.

**Cập nhật 23/12/2026, soát mạch:** bo nguồn P3 sửa 7 lỗi ([interfaces.md](../../../electrical/onboard/power/interfaces.md)); 4 bo nhỏ đi dây lại với hai lớp đất liền (bản cũ không có lớp đất nào); bo MCU có thêm ổ nối J5 sang bo nguồn và 3 trở cuối CAN. Tối cùng ngày: xếp lại linh kiện cả 5 bo vì nhiều tụ lọc nằm xa chân IC 5–36 mm (DRC không báo lỗi này, nay có `place.py check`); bo MCU P3 thu còn 40 × 32 mm, có 3 lỗ vít; thêm [bo 12 V](../../../electrical/onboard/aux12/interfaces.md). Còn thiếu: dây 12 V giữ nguồn tới hai bo móc, cầu chì trên dây 48 V của các nút.

Cập nhật ngày 03/12/2026. Kết quả mới cho cấu hình 113,75 kg, dòng AK80-64, vùng lắp GX12BA và BOM mua thử ở [báo cáo điện và khoang nguồn](../../design_review/2026-12-03-dong-dien-va-khoang-nguon.md). Các số liệu khối lượng và dòng điện dưới đây thuộc cấu hình trước.

Sửa các điểm của `2026-11-29-electrical-audit.md` (trừ mục 5, an toàn/phanh, để sau). Nơi đã làm:

| Điểm audit | Đã làm | Ở đâu |
|---|---|---|
| 1 Pin vượt 52 V | Pin 12S4P (36.0–50.4 V), 3.8 kg | `cad/src/real/torso.py` (PACK), `urdf/real` tạo lại |
| 2 Regen | BMS trong pin là công tắc chính; bo chia nguồn: công tắc MOSFET bus động cơ + precharge, brake chopper 51 V + điện trở 50 W bắt lên khung, cảm biến dòng, cầu chì từng chi; nút nguồn nhấn-giữ, nút E-stop 16 mm | bay trong `torso.py`; mục 2 dưới đây |
| 3 AKE90-8 không encoder đầu ra | Encoder tuyệt đối đầu ra lắp thêm (vòng + đầu đọc) + 4 nút đọc, vẽ trong CAD | mục 4 |
| 4 Không có F/T, pad | Strain gauge trên cổ móc (lực trong mặt phẳng móc + `pad`), phần còn lại từ mô-men khớp | `rl/climb_task.py` (`FT_FUSED`, `fuse_wrench`), `rl/mjx_task.py` |
| 6 Bo CAN | 2 × STM32H723, 6 bus CAN | bay trong `torso.py`; mục 3 |
| 7 Thiếu switch | Switch Ethernet 8 cổng trên Jetson | bay trong `torso.py` |
| 8 Nhiệt một tay | Mô hình I²t trong MCU | mục 3 |
| 9 Ngón ép 22 N.m | MCU giới hạn dòng liên tục của ngón ở mức định mức | mục 3 |
| 10 ENCOS | Câu hỏi cho hãng | cuối file |

Robot tạo lại từ CAD: **102.73 kg** (+0.14 kg: pin nhẹ hơn 0.3 kg, thêm 0.44 kg linh kiện).
Biên mô-men tay đo lại (`check_full.py real_arms`) gần như không đổi: thấp nhất 1.17x (cổ tay).

## 1. Sơ đồ khối

```
                        12S4P 21700 (36.0-50.4 V, 20 Ah, BMS >= 200 A)
                                      |
        (BMS: MOSFET main switch, precharge, OCP/SCP, 58 V fuse)
             +------------ power distribution board -----------+
             | MOSFET motor-bus switch + precharge (E-stop) ->   |
             | Hall current sense -> brake chopper               |
             | fuses: arm L 125 A, arm R 125 A, leg L 60 A,     |
             |        leg R 60 A, waist 20 A, electronics 10 A  |
             +----+-------+-------+-------+-------+--------+----+
                  |       |       |       |       |        |
               arm L   arm R   leg L   leg R   waist   DC-DC 18-75 V -> 12 V 100 W
                                                           |
                       Jetson Orin NX (policy 25 Hz, estimator, SLAM)
                             |  USB/UART: MTi-630 IMU
                             |  Ethernet
                        8-port GbE switch ---- 3 x RoboSense Airy
                         |            |
                 MCU L (H723)      MCU R (H723)        UDP, PTP time
                 3 x FDCAN         3 x FDCAN
                 L1 L2 L3          R1 R2 R3
```

Robot thương mại đều tách hai tầng như vậy: máy tính tầng cao chạy chính sách và ước lượng, tầng thời gian
thực (MCU hoặc master EtherCAT) chạy bus khớp ở 0.5–1 kHz. Jetson không chạm vào CAN. Nó gửi setpoint
25 Hz và nhận trạng thái qua UDP. MCU lo đúng giờ: bus, an toàn, nhiệt. Driver của từng động cơ tự chạy
vòng dòng (chục kHz) và vòng PD (MIT mode: p, v, kp, kd, τff).

## 2. Nguồn

- **Pin**: 12S4P, cell xả cao ≥ 45 A (loại Molicel P50B), BMS ≥ 200 A liên tục / 300 A trong 10 s (sửa 2026-11-30, xem Dây).
  Cell Samsung 50S (25 A) không đủ: một tay ở tư thế xấu nhất kéo ~120 A ở 36 V.
- **Đỉnh bus 51.0 V** (brake chopper), driver CubeMars chịu 52 V: còn 1.0 V. Mỏng. Muốn thêm biên thì
  sạc tới 4.15 V/cell (49.8 V) và hạ ngưỡng chopper xuống 50.5 V.
- **Brake chopper**: MOSFET + điện trở 2.2 Ω 50 W vỏ nhôm (loại HS50), bật ở 51.0 V, tắt ở 50.6 V. Dòng
  tối đa 23 A (~1.2 kW trong xung). Điện trở **bắt phẳng lên tấm đáy ngực**, khung nhôm là tản nhiệt. Hạ
  người 103 kg xuống 0.3 m là ~300 J: điện trở nóng thêm ~17 K; nó chịu quá tải 5 lần trong 5 s.
- **Nút nguồn**: nút nhấn-giữ 16 mm xuyên tấm lưng, trên balo pin. Nhấn: BMS bật (nó tự precharge), bo chia
  nguồn precharge tụ của 29 driver rồi đóng công tắc MOSFET bus động cơ. Giữ 2 s: tắt. BMS nằm trong pin; sạc
  ngoài robot (tháo pin).
- **Dừng khẩn**: nút nấm đỏ 16 mm (thường đóng, tự giữ) dưới nút nguồn 40 mm. Nhấn: mở công tắc MOSFET bus động
  cơ và chân enable của các driver; máy tính vẫn sống để ghi trạng thái. Mất điện thì cuộn nhả cóc ngón, cóc tự
  khóa: robot vẫn treo. Xoay nhả nút rồi nhấn nút nguồn để chạy lại.
- **Precharge**: trên bo chia nguồn, nạp tụ 29 driver qua điện trở rồi mới đóng MOSFET; quyết định đóng theo chênh
  áp pin–bus, không theo bộ đếm thời gian.
- **Cảm biến Hall** (ACS772, trên bo nguồn) đo dòng bus, về MCU R (chụp lại theo I²t và để ghi log).
- **DC-DC**: đầu vào 18–75 V (bao pin cạn 36 V và xung regen), ra 12 V 100 W: Jetson qua carrier, 3 Airy,
  switch, 2 MCU (tự hạ 5/3.3 V). Lấy điện **trước** công tắc bus động cơ: cắt động cơ thì máy tính vẫn sống.
- **Dây**: trục chính 6 AWG; mỗi tay 8 AWG, mỗi chân 10 AWG silicone; mỗi động cơ theo connector của hãng.
- **Sửa 2026-11-30 (robot 112.6 kg)**: một tay ở tư thế xấu nhất kéo ~145 A ở 36 V (`power_budget.py`), một lần treo
  một tay kéo dài tới 8–36 s. Cầu chì tay 80 A (chậm) có thể đứt sau vài giây ở 1.8 lần dòng, mà đứt khi đang treo
  là rơi. Cầu chì tay lên **125 A** loại chậm (MIDI/AMI), dây tay 8 AWG, BMS **≥ 200 A liên tục** / 300 A trong 10 s
  (một tay 145 A + tay kia di chuyển + điện tử). Cell 60 A × 4P = 240 A vẫn đủ.

`python cad/tools/power_budget.py` kiểm tra đỉnh bus với giới hạn từng driver (assert), dòng và thời lượng:
treo hai móc ~244 W (5.6 A) → ~2 h 50 trên 691 Wh dùng được.

## 3. Hai MCU và 6 bus CAN

**MCU**: STM32H723 (Cortex-M7 550 MHz, 3 FDCAN, Ethernet MAC). Bo tự làm 40 × 32 mm: 3 transceiver
CAN-FD, PHY Ethernet, nguồn từ 12 V. Làm thử trên NUCLEO-H723ZG trước (133 × 70 mm, không vừa bay).

**Thời gian bus**: CAN 1 Mbit/s, khung 8 byte ≈ 135 µs kể cả bit stuffing; lệnh + phản hồi ≈ 0.27 ms
mỗi động cơ. Chân để gập khi leo nên chạy 250 Hz là đủ; tay 500 Hz.

| Bus | Thiết bị | Tần số | Tải bus |
|---|---|---|---|
| L1 | vai trái gập, dạng, xoay, khuỷu (4) | 500 Hz | 54 % |
| L2 | cẳng tay xoay, cổ tay gập, cổ tay nghiêng, ngón trái (4) + nút gauge móc trái | 500 Hz | 61 % |
| L3 | chân trái: hông yaw, roll, pitch, gối, 2 AKE cổ chân (6) | 250 Hz | 41 % |
| R1, R2, R3 | như trên, bên phải; R3 thêm eo (7) | 500/500/250 Hz | 54/61/47 % |

Mỗi MCU giữ một bên tay và chân, dây đi theo chi, không bus nào vắt qua ngực. Ba giao thức (ENCOS,
MyActuator RMD, CubeMars) có thể chung bus nếu cùng bitrate và **ID lệnh lẫn ID phản hồi không trùng**
(RMD phản hồi 0x240 + id). Lập bảng ID trước khi đi dây. Nếu hãng hỗ trợ CAN-FD pha dữ liệu 5 Mbit/s
thì tải giảm ~3 lần và chân cũng chạy được 500 Hz.

**MCU làm gì mỗi chu kỳ**
1. Gửi lệnh MIT cho mọi động cơ: p = setpoint giữ nguyên trong 40 ms (giữ bậc zero-order như mô phỏng:
   `FRAME_SKIP`; nội suy chỉ khi mô phỏng cũng nội suy), kp/kd quy từ `kp`/`dampratio` của
   `urdf/real/scene.xml`. Khớp qua cơ cấu: hông roll, gối, cổ chân 2 thanh quy góc khớp ↔ góc động cơ theo
   động học trong `cad/src/real` (`calf.py` cho cổ chân).
2. Đọc q, dq, dòng → τ, nhiệt độ, cờ lỗi; đọc gauge móc (500 Hz).
3. An toàn: giới hạn mềm = `ctrlrange` của scene; trần mô-men; **I²t** mỗi động cơ (mức định mức liên tục,
   thời gian chịu đỉnh theo datasheet); dòng liên tục của **ngón** chặn ở mức định mức (24 N.m), vì treo
   hai tay nó đã ở 93 % định mức; watchdog: 100 ms không có gói từ Jetson thì giữ setpoint cuối
   (không thả lỏng, robot đang treo); đếm lỗi CAN; theo dõi áp bus.
4. Gửi trạng thái về Jetson (UDP, 250 Hz, có dấu thời gian PTP).

## 4. Vị trí ban đầu (homing)

| Động cơ | Cách biết góc khi bật nguồn |
|---|---|
| ENCOS (13), X15-450 (2), AK60-39 (2) | Encoder tuyệt đối phía đầu ra, dải khớp < 360°: biết ngay, không homing |
| AKE90-8 (4 cổ tay, 4 cổ chân) | Encoder phía động cơ (1 vòng), hộp số 8:1: góc ra biết theo modulo 45° |

AKE90-8: tài liệu hãng (bản vẽ AKE90-8, hướng dẫn driver DRV80-4830-1C-A4 V1.0.0) xác nhận chỉ có **một**
encoder 21 bit tuyệt đối 1 vòng, đọc nam châm sau trục động cơ; driver không có cổng encoder thứ hai.
Cách cũ (MCU đếm vòng, khởi động trên giá) **bị bỏ**: bạn yêu cầu mọi động cơ biết vị trí khi bật nguồn như
robot thương mại. Hai cách còn lại, chưa chọn:
CubeMars không bán bản AKE90-8 nào có encoder đầu ra: bảng sản phẩm ghi "Driver Board: No", cột Encoder để
trống; cửa hàng có một bản động cơ và một bản driver.

**Đã chọn và vẽ** (`cad/src/real/encoders.py`): giữ AKE90-8, thêm encoder tuyệt đối đầu ra RLS AksIM-2
(https://www.rls.si/eng/aksim-2-off-axis-rotary-absolute-encoder, datasheet MBD01). Vòng của nó từ hóa theo
trục, đầu đọc nhìn **mặt phẳng** của vòng qua khe ~0.3 mm (chỉnh bằng shim theo datasheet):
- Mỗi bộ đặt ở chỗ mặt một chi tiết quay đối diện mặt tấm gá đứng yên, cách nhau ~2 mm. Vòng nam châm (r 26–31,
  cổ chân r 27–32, dày 3 mm) chìm phẳng trong mặt chi tiết quay; đầu đọc 9 × 15 × 6 mm nằm trong hốc trên tấm gá,
  nhô ra 1.7 mm tới sát vòng, đặt giữa hai bulông vành động cơ.
  - Gập cổ tay: vòng trong tấm bên các-đăng, đầu đọc trong tấm wrist link.
  - Nghiêng cổ tay: vòng trong tấm tay, đầu đọc trong mặt bích các-đăng.
  - Cổ chân: vòng trong cánh tay quay (moay-ơ tay quay nới từ r 24 lên r 33 để mang vòng), đầu đọc trong tấm
    bắp chân.
- Nút đọc 30 × 6 × 20 (cổ tay, mặt ngoài tấm wrist link phía trên động cơ gập) và 22 × 6 × 20 (bắp chân, mặt
  ngoài tấm ngoài cạnh gối): STM32G0 + CAN, lấy 48 V từ dây nhánh gần nhất, qua cầu chì 1 A ngay chỗ rẽ.
- Dây đầu đọc đi trong **rãnh phay Ø5 trên tấm gá** từ đầu đọc ra mép tấm (`encoders.CABLE_*`, cắt bằng
  `encoders.groove` trong `arm.wrist_link`, `arm.gimbal`, `calf.calf`). Nút cổ chân dời ra trước, ngoài tầm tay quay.
- Dây Ø4: đầu đọc → nút (dây của khớp nghiêng vòng qua mép ngoài tấm wrist link, có vòng dư qua khớp gập
  ±25°; dây cổ chân dưới đi ra trước giữa hai động cơ, vòng qua mép trước tấm ngoài, ngoài tầm 50 mm của tay
  quay), nút → dây nhánh động cơ. 
- Khi bật nguồn: MCU đọc góc đầu ra, chọn k sao cho (θ_động cơ + 2πk)/8 khớp với nó (chỉ cần ±22.5°), cài
  offset vào driver. Driver reset giữa chừng: làm lại y như vậy.
Chưa chạy kiểm tra va chạm cho phần này; chưa đưa khối lượng (~20 g mỗi bộ) vào URDF.

**Hiệu chuẩn zero** (một lần sau lắp, mọi khớp): đồ gá chốt theo tư thế 0 của CAD, lưu offset trong cấu
hình MCU. Mô phỏng giả định sai lệch zero σ = 0.003 rad (0.17°, `SEN_BIAS['q']`).

## 5. Cảm biến tay: đo gì, mô phỏng đọc gì

Phát hiện khi làm: khi treo tay thẳng, lực treo chạy dọc tay, và mô-men khớp **không thấy** nó. Jacobian
8 khớp tới móc có giá trị suy biến 0.004 theo hướng đó (hướng kế tiếp 0.35), nằm trong mặt phẳng x-z
của móc. Vì vậy "ước lượng F/T chỉ từ mô-men khớp" không dùng được. Giải pháp:

- **Cổ móc là load cell**: 2 cầu strain gauge đầy đủ trên tấm web 12 mm của móc (ứng suất ~45 MPa ở tải
  đỉnh, `real_fea`). Chúng đo lực trong mặt phẳng móc (site x, z). ADC 24 bit (ADS1220 hoặc tương tự) trên
  một nút nhỏ ở bàn tay (STM32G0 + transceiver CAN, ~20 × 25 mm) trên bus L2/R2. Dây qua khớp ngón có
  vòng dư theo dải 110°. Hiệu chuẩn bằng quả cân treo vào họng móc theo x và z, có bù nhiệt.
- **Phần còn lại** của wrench (f y, cả t) giải bình phương tối thiểu từ mô-men 8 khớp tay:
  F = (J Jᵀ + λI)⁻¹ J (bias − τ). Trên robot: bias là trọng lực/Coriolis tính từ mô hình với q và tư thế IMU.
- **`pad`** = độ lớn lực trong mặt phẳng từ gauge. Ngưỡng "chạm" lên 8 N (gauge mang cả 2.7 N của móc và
  quán tính khi vung), v2 giữ 2 N.

Trong mô phỏng (`ROBOT=real`): `rl/climb_task.py` (`FT_FUSED`, `fuse_wrench`, `ClimbTask._fused`) và
`rl/mjx_task.py` (`MjxClimb._fused`) tính đúng như trên ở cả hai backend. Nhiễu: τ white 1 % đỉnh và lệch
mỗi episode 2 % đỉnh (ma sát hộp số, **giả định**, đo trên bàn thử rồi thay); gauge 1 N white, 3 N drift.
Kiểm tra: `ft_check` (gauge khớp tuyệt đối, phần từ mô-men lệch 15 N / 1.9 N.m khi treo, do động lực học);
`rl.mjx_check task` khớp CPU tới 1.6e-15. v2 không đổi.

Chưa làm: chính sách cho robot thật chưa train, nên đổi quan sát lúc này không làm hỏng gì. Còn mở: từ kế
của MTi-630 cạnh 29 động cơ chạy chục ampe, cần thử trên bàn có tải; nếu nhiễu thì bỏ `mag`.

## 6. Bay trong ngực (`cad/src/real/torso.py`, bay())

| Linh kiện | Vị trí (x, y, z mm, khung pelvis) | Kích thước | kg |
|---|---|---|---|
| Jetson Orin NX + carrier | (-30, -45, 280) | 100 × 80 × 40 | 0.35 |
| Ethernet switch 8 cổng | (-30, -45, 313), trên trụ đỡ trên Jetson | 80 × 60 × 15 | 0.08 |
| IMU MTi-630 | (0, 25, 272) | 57 × 42 × 24 | 0.06 |
| MCU L | (58, 20, 293) | 32 × 40 × 8 | 0.02 |
| MCU R | (58, -20, 293) | 32 × 40 × 8 | 0.02 |
| DC-DC CQB100W-48S12-C | (50, 0, 267), đế nhôm áp sàn | 37 × 58 × 13 | 0.066 |
| Bo 12 V | (58, 0, 280), trên DC-DC | 56 × 80 × 14 | 0.04 |
| Bo nguồn | (-60, 61, 275), cạnh cửa connector pin | 56 × 52 × 30 | 0.30 |
| Điện trở hãm | (-2, 68, 268), bắt lên tấm đáy | 52 × 30 × 16 | 0.05 |
| Nút nguồn | (-81, 0, 450), xuyên tấm lưng | Ø16, sâu 20 | 0.01 |
| Pin 12S4P (balo) | sau tấm lưng | 86 × 184 × 141 | 3.80 |

`python cad/src/real/torso.py`: không chồng lấn với khung, động cơ vai, lidar, eo; xoay eo ±45° không chạm.

## Hỏi hãng

- **ENCOS**: áp tối đa và dải cho phép (nếu < 51 V thì phải hạ ngưỡng chopper), R pha và Kt, xác nhận
  encoder đầu ra tuyệt đối và SKU dual encoder, lệnh đặt zero, ID CAN, có CAN-FD không.
- **CubeMars**: driver AKE90-8 là DRV80-4830-1C-A4 (18–52 V, 1 encoder, CAN 1 Mbps). Còn hỏi: có bản 2 encoder
  cho AKE không; R/Kt của AK60-39.
- **MyActuator**: X15-450 ở 36–50 V có ổn không (áp tối thiểu của driver), R pha, dòng bus.

## Còn thiếu trên robot (rà soát 2026-11-29, chỉ phần nằm trên robot)

Đã có trong thiết kế: pin có BMS (sạc ngoài), nút nguồn, bo nguồn, điện trở xả bắt lên khung, đường dây qua
các khớp (lỗ rỗng động cơ, lỗ trục hông 18 mm, vòng qua eo, rãnh ở sàn ngực), Wi-Fi của Jetson, tản nhiệt
qua khung.

**Đã vẽ vào CAD (2026-11-29)**: 8 miếng strain gauge trên web móc (2 mặt cắt × 2 mép × 2 mặt,
`arm.gauges()`), nút gauge 6 × 25 × 20 mm trên mặt ngoài tấm tay (`arm.gauge_node()`, 12 g, vào mô phỏng),
2 anten Wi-Fi phẳng cạnh Jetson nhìn ra cửa sổ tấm hông, điện trở xả bắt lên tấm đáy, nút nguồn xuyên tấm
lưng. Quét khớp cổ tay nghiêng -30..20° và ngón -90..20°: không va chạm. Robot 102.77 kg.

**Cuộn hút nhả cóc ngón (2026-11-30)**: nút gauge ở bàn tay thêm một MOSFET kênh N phía thấp + diode
dập, PWM từ 48 V của chính nhánh tay (sau công tắc bus, qua cầu chì 1 A trên dây), duty ≤ 50 % vì cuộn là loại 24 V, hút mạnh rồi giữ nhẹ, lệnh qua CAN. Mất điện thì cuộn nhả, con cóc
tự ăn vào răng: an toàn khi đang treo.

**Phần cứng trên robot còn mở**
1. Ngưỡng ngắt quá dòng của BMS trong pin ≥ 300 A / 10 s: ghi vào yêu cầu khi đặt pin.
2. Điện trở đầu cuối 120 Ω: nằm trên bo MCU (đầu bus, R13–R15) và trên linh kiện cuối mỗi chuỗi (nút gauge ở L2/R2;
   đầu nối chặn ở khuỷu cho L1/R1, ở cổ chân cho L3/R3).
3. Dây điện: đã vẽ (mục 7).
4. Dừng khẩn: nút 16 mm trên tấm lưng, mở công tắc bus động cơ trên bo chia nguồn (06/12).

**Logic điều khiển (giai đoạn sau, chưa viết)**: firmware MCU; phần mềm Jetson dùng chung bộ ước lượng
với mô phỏng; bản đồ thanh từ 3 Airy; tầng chọn thanh đích; máy trạng thái; hiệu chuẩn; policy cho robot thật.

## 7. Bó dây (`cad/src/real/harness.py`)

Vẽ cả hai tay, eo, hai chân (bên phải là ảnh gương). Bó trục Ø12 (48 V + CAN), Ø10 sau khuỷu và ở cẳng chân,
dây nhánh Ø8 tới từng động cơ, dây gauge Ø4.

**Đầu cắm trên động cơ** (theo bản vẽ hãng, 2026-11-29): mọi động cơ nhận 48 V + CAN ở **mép nắp sau, cắm từ
bên cạnh** (hướng tâm). ENCOS: "电源和CAN接口" trên mặt vát/hốc của nắp sau (A13720 Ø130 × 14, A10020 Ø100 × 15,
A10020-P1-12 Ø100 × 9.5, A8112 Ø85 × 11). AKE90-8: XT60PW + GH1.25 ở mép bo driver gắn nắp sau. X15: trụ
connector Ø124 sau thân. AK60-39: nắp sau Ø57 × 6. CAD vẽ lại phần nắp sau này cho đúng (`encos.SPEC` stub,
`arm.finger_actuator`). Mỗi dây nhánh kết thúc bằng thân phích (màu sáng) cắm vào nắp sau, trước đó là đoạn
thẳng 16 mm; mặt có đầu cắm được xoay về phía dây tới (xoay động cơ theo lỗ bulông khi lắp,
`harness.DRIVES`, `harness.socket`). Quy tắc (bạn chọn): dây tới từ trên thì đầu cắm quay **lên**: vai dạng,
cổ tay gập, hông roll, gối, cổ chân trên (nghiêng 15° ra trước vì cổ gối) và dưới (30° ra trước vì động cơ trên
chỉ cách 4.5 mm); hông pitch lên-sau 15°, khuỷu và cổ tay nghiêng chéo lên (chỗ thẳng lên bị tấm che). Các
động cơ trục đứng (vai xoay, xoay cẳng tay, hông yaw, eo) cắm ngang về phía dây tới; vai gập cắm xuống vì dây
đến từ bo nguồn bên dưới; ngón tay giữ hướng cũ (nắp sau nằm trong ống bọc của tay). Mặt vát/hốc thật nằm sâu hơn bán kính đã vẽ 3–18 mm. Ba chỗ phải sửa khung: váy ổ của
động cơ yaw hông che kín nắp sau, nên khoét cửa sổ 22 × 17 mm ở phía trước-trong; ống ổ bi eo khoét cửa sổ sau
xuống tới chân ống (`pelvis.py`); đầu cắm X15 đặt ở 9 mm trụ connector thò ra ngoài tấm humerus, quay ra trước-lên.
URDF chưa sinh lại theo nắp sau và hai cửa sổ mới (chỉ bớt vật liệu: vài gam ở pelvis, khối lượng động cơ cố định).

| Khớp | Cách qua |
|---|---|
| Vai gập, dạng | Ngoài: vòng dư từ cửa sổ sau tấm hông tới tấm lưng cánh tay trên, đúng trên trục dạng |
| Vai xoay | Vòng chùng phía sau-ngoài động cơ, **không quấn** (quấn thì xoay một chiều sẽ siết) |
| Khuỷu | **Trong**: xuyên lỗ 21.5 của X15 |
| Xoay cẳng tay, cổ tay, ngón | Vòng dư ngắn; qua các-đăng bám tấm tay cạnh trục nghiêng |
| Eo | Ra ngực ở cửa sổ dưới tấm hông; vòng trong khe z 200..246 giữa váy ngực và gân trước pelvis |
| Hông yaw + roll | Trước gân và sàn pelvis, xuống giữa hai chân (y ±12), vào **dọc trục tấm yoke** tới lỗ 30 mm |
| Dây động cơ roll hông | Vòng ở góc trước-ngoài của hông (nơi động cơ roll và động cơ gối đều không quét tới) lên vách ngoài của yaw link |
| Hông pitch | **Trong**: lỗ rỗng 29 của động cơ pitch và lỗ 29 giữa đùi |
| Gối | Vòng phía ngoài gối, từ sau đùi vòng dưới gối ra trước cẳng chân: gập gối làm hai đầu xích lại |
| Cổ chân | Không qua (bàn chân không có cảm biến); dây xuống mặt trước cẳng chân tới 2 bo AKE |
| Động cơ eo | Từ dây chân phải, vòng quanh ống ổ bi dưới váy tới cửa sổ sau của ống |

Dây pin (Ø14, qua cửa sổ tấm lưng tới bo nguồn) và dây 3 lidar (Ø7, từ khối gá vào ngực tới switch) đã vẽ.

**Độ chùng** (`python cad/src/real/harness.py slack`): mỗi vòng qua khớp có hai đầu đặt sao cho ở giữa dải khớp
chúng thẳng hàng, nên khớp quay hai chiều tốn dây như nhau. Đường căng nhất (vòng quanh vật cản theo đúng chiều
dây nằm) ≤ 0.80 chiều dài dây ở mọi tư thế. Hai chỗ xuyên trục rỗng (khuỷu 110°, hông pitch 155°) bị xoắn: kẹp
dây cách lỗ 100 / 150 mm mỗi bên để độ xoắn ≤ 360°/m, dùng dây chịu xoắn loại robot (igus chainflex CF ROBOT).

Kiểm tra va chạm (`python cad/src/real/harness.py` cho tay, `... legs` cho chân và eo): không chạm kim loại ở 18 tư
thế tay và 19 tư thế chân/eo (mỗi khớp hai đầu dải, tư thế treo, chân gập, các tổ hợp yaw/roll, hông + gối,
gối + cổ chân). Tay buông thẳng xuống thì chính tay đã va đùi và hông, nên tư thế đó không xét.
Chưa xét: dây với dây; nhiều khớp cùng ở góc cực hạn ngoài các tổ hợp trên.

**Đã cân nhắc thay AKE90-8 bằng module có sẵn 2 encoder** (2026-11-29): mẫu ENCOS gần nhất cùng 48 V là
EC-A10020-P1-12 (150/50 N.m, 1.37 kg, 2 encoder) nhưng to hơn (Ø124 × 60 so với Ø107.5 × 43.5 + bo 11), chậm hơn
(140 so với 210 v/ph) và yếu hơn 12 %; ở cổ chân hai động cơ chỉ cách nhau 4.5 mm và động cơ gối lướt qua cách 5
mm, ở cổ tay thân nghiêng nằm sát dưới cẳng tay, nên phải vẽ lại cả hai chỗ và sinh lại mô hình. Giữ AKE90-8 +
encoder lắp thêm.

**Vành đệm quanh nắp sau** (2026-11-29, `harness.rear_boss`): ENCOS bắt bulông vào mặt sau của **thân**, nắp
sau thò ra 11–15 mm sau mặt đó. Sáu chỗ tựa vào mặt sau (sàn pelvis trên 2 động cơ yaw hông, bệ động cơ eo, tấm
yoke hông pitch, đùi trên động cơ gối, nắp cánh tay trên động cơ xoay vai) có thêm vành đệm đúc liền: thành
mỏng 3 mm ôm quanh nắp sau (hở ≥ 1.5 mm), mỗi bulông sau một trụ đệm r 4.5 có lỗ xuyên, một cửa sổ 24 mm ở chỗ
đầu cắm và phích đi ra. Thêm ~0.57 kg cả robot (A8112 31 g, A13720 80 g mỗi chỗ). URDF chưa sinh lại.

### Chốt giao tiếp encoder ngày 03/12/2026

Trên mỗi tay, MB080SPL20BDNT00 dùng SPI AksIM-2 và MC115SPM20BDNP00 dùng SPI EncoLink AksIM-4. Mỗi chân có hai MB022DCC17BGNL00, giao tiếp BiSS-C vi sai RS-422. Phương án SPI nối thẳng ở nút cổ chân trong mô tả trước đã được thay thế. Cần xác nhận sơ đồ thu/phát vi sai và đầu cắm trước khi đặt bo. Mã vòng và mặt gá theo BOM và báo cáo cơ khí cùng ngày.
