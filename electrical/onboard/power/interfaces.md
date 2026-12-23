# Bo chia nguồn (power distribution board)

**Bản P3, 23/12/2026.** ERC và DRC 0 lỗi chỉ nói bo khớp với sơ đồ, không nói sơ đồ chạy đúng. Bản P2 đạt 0 lỗi nhưng có 7 lỗi thật, đã sửa:

| Lỗi của P2 | Sửa ở P3 |
|---|---|
| R25 10 kΩ kéo cổng mạnh hơn bơm nạp của LTC7001 (15–30 µA): công tắc bus tự tắt sau ~31 ms | R25 = 2,2 MΩ |
| Nạp trước 47 Ω không bao giờ xong khi 29 driver đã ăn dòng chờ | R43 ∥ R51, 22 Ω mỗi con = 11 Ω |
| Mạch hãm đóng cắt ~800 kHz | Thêm C33–C35 (100 µF 63 V) trên bus và C36 trên cầu chia: còn 1,6–6 kHz |
| J7, J8 ngược cực so với vỏ XT đúc sẵn | Chân 1 = −, chân 2 = + (xem bảng) |
| F6 0451010 không cắt được dòng ngắn mạch của pin | Schurter UMT-H 10 A: 125 VDC, cắt 1500 A |
| Vòng E-stop 12 V không có cầu chì | F7, PTC 0,1 A 60 V |
| Phía pin của công tắc bus không có tụ nào sát bên | C37 4,7 µF 100 V trên PACK_SENSED |

`check_power.py` tính lại ba mạch này (giữ cổng, nạp trước, mạch hãm) và cực XT từ trị số trong `make_power.py`; chạy lại mỗi khi đổi trị số. Bo chưa được thử trên phần cứng thật.

Cập nhật 07/12/2026 theo bố trí nguồn gọn ngày 06/12. Bỏ hẳn rơ-le an toàn Pilz PNOZ X5, contactor GX12BA (cuộn hút, PERMIT12, W7/W8), nút E-stop XB5AS542 + ZBE102 và nút reset XB5AA31. Không còn ray DIN hay linh kiện tủ điện.

Bo này là `POWER_LAYOUT[PDB]` trong `cad/src/real/torso.py`: 120 × 85 mm, cao 25 mm, tâm ở (-10, 17.5, 324) trong khung ngực, đặt trên trụ M3 phía trên các bo khác. Bo 4 lớp. Mọi thứ trên bo do `make_power.py` sinh ra: sơ đồ, bảng chân trong `../connections.csv` và `../parts.csv`, và mạch in.

## Dòng điện đi thế nào

```
pin (BMS) --T1--> cảm biến Hall U11 --> PACK_SENSED --+--> F6 10 A --> J7 (DC-DC 12 V, điện tử)
                                                       |
                                                       +--> công tắc 6 MOSFET Q5..Q10 --> MBUS
                                                       +--> nhánh nạp trước Q2 + R43 ∥ R51 (11 Ω) --> MBUS
MBUS --> F1 tay trái 125 A, F2 tay phải 125 A, F3 chân trái 60 A, F4 chân phải 60 A, F5 hông 20 A
MBUS --> J9 --> cầu chì trên dây --> điện trở 2,2 Ω trên khung --> J9 --> brake chopper Q11 --> GND
```

Nhánh điện tử (F6) lấy điện **trước** công tắc MOSFET. Cắt bus động cơ thì máy tính và hai MCU vẫn sống.

## Các điểm nối trên bo

| Trên bo | Nối với | Ghi chú |
|---|---|---|
| T1 (trụ M6) | Cực + của pin, sau BMS | Đầu cốt dây 6 AWG |
| T2 (trụ M6) | Cực − của pin | Đầu cốt dây 6 AWG |
| F1, F2 (cầu chì bắt bu-lông BF1 125 A, 58 V) | Dây + của tay trái, tay phải | Đầu cốt M5 dây 8 AWG đặt chồng lên bu-lông ra của cầu chì (P1, P2) |
| F3, F4 (BF1 60 A, 58 V) | Dây + của chân trái, chân phải | Đầu cốt M5 dây 10 AWG (P3, P4) |
| T3 (trụ M5) | Dây − của hai tay | |
| T4 (trụ M5) | Dây − của hai chân | |
| J8 (XT60) | Hông (khớp eo), qua F5 20 A | Chân 1 −, chân 2 +. Dấu + − đúc trên vỏ XT là chuẩn: đo trên linh kiện thật trước khi cấp điện lần đầu |
| J7 (XT30) | Đầu vào bộ DC-DC 12 V, qua F6 10 A | Chân 1 −, chân 2 +. Đo như J8 |
| W1, W2 (dây hàn 0,25 mm²) | Ra 12 V của DC-DC và GND | Nuôi mạch logic của bo và vòng E-stop |
| J9 (XT30) | Điện trở hãm 2,2 Ω bắt trên tấm đáy ngực, **qua cầu chì chậm trên dây** | Chân 1 MBUS, chân 2 cực máng của Q11; không phân cực. Cầu chì cắt khi Q11 chập |
| J3 (JST SH 2 chân) | Nhiệt điện trở NTC 10 k dán trên điện trở hãm | |
| J5 (JST SH 2 chân) | Nút E-stop đỏ 16 mm, tiếp điểm **thường đóng** | Chân 1 ra 12 V qua F7, chân 2 về ESTOP_OK. Dòng ~3 mA, chọn tiếp điểm chịu dòng nhỏ |
| J4 (JST SH 4 chân) | Nút nguồn nhấn-giữ 16 mm, loại 2 tiếp điểm thường mở | Chân 1–2: tiếp điểm thứ nhất, đi thẳng tới BMS. Chân 3–4: tiếp điểm thứ hai, báo MCU (START_REQ) |
| J6 (JST SH 2 chân) | Dây đánh thức (wake) của BMS | Nối thẳng với J4 chân 1–2, bo không can thiệp |
| J1 (JST SH 5 chân) | J5 của bo MCU R, cáp 5 dây thẳng 1–1 | 1 UART TX, 2 UART RX, 3 dòng bus (analog), 4 DRIVE_EN_R, 5 GND |
| J2 (JST SH 2 chân) | J5 của bo MCU L | 1 DRIVE_EN_L → J5 chân 4, 2 GND → J5 chân 5 |

Thứ tự từng chân xem `../connections.csv` (các dòng `power`).

Sáu đầu JST (J1–J6) xếp thành một dãy dọc ở mép phải của mặt trên, miệng quay ra ngoài, ngay dưới J9. J7 và J8 ở mép trái, J9 ở mép phải, như trong `../edge-lands.csv`.

## Bật, tắt, dừng khẩn

1. **Bật**: nhấn nút nguồn. Tiếp điểm thứ nhất đánh thức BMS. BMS tự nạp trước phía nó rồi đóng MOSFET xả. Bo có điện qua F6, DC-DC lên 12 V, MCU trên bo (U3) chạy.
2. **Nạp trước bus động cơ**: U3 mở Q2. Tụ của 29 driver nạp qua R43 ∥ R51 (11 Ω, mỗi con chịu xung 112 W). U3 đọc hai điện áp: phía pin (PACK_ADC) và phía bus (BUS_ADC).
3. **Đóng công tắc**: U3 chỉ đóng 6 MOSFET khi đủ ba điều kiện:
   - đã có ESTOP_OK ít nhất **3 s** (tụ C30 của mạch lái nạp xong);
   - chênh áp pin − bus **dưới 10 V**. Driver ăn dòng chờ nên chênh áp không về 0: tính ra 0,8 / 4,4 / 8,4 V khi bus ăn 0 / 15 / 29 W;
   - bus đã đứng yên (đổi dưới 1 V trong 20 ms).

   Sau 100 ms mà bus chưa tới 10 V thì coi là chập: tắt Q2 ngay, báo lỗi. Đóng xong thì tắt Q2.
4. **Dừng khẩn**: nhấn nút đỏ, tiếp điểm thường đóng mở ra, mất ESTOP_OK. Ba việc xảy ra bằng phần cứng, không chờ phần mềm:
   - mạch lái U10 (LTC7001) mất nguồn, U10 kéo cổng 6 MOSFET về MBUS (R25 2,2 MΩ chỉ giữ cổng khi U10 không có điện), công tắc mở;
   - Q4 mất dòng nền, nhánh nạp trước không thể mở;
   - DRIVE_EN_L và DRIVE_EN_R xuống 0, hai MCU ngừng ra lệnh cho driver.

   Nhánh điện tử vẫn có điện. Cóc ngón tự khóa khi mất điện nên robot vẫn treo. U3 thấy HARD_STOP_STATUS xuống 0 và ghi lại. Đứt dây nút E-stop cũng gây dừng y như nhấn nút.
5. **Chạy lại**: xoay nhả nút đỏ, rồi nhấn ngắn nút nguồn. Tiếp điểm thứ hai báo U3 (START_REQ), U3 làm lại bước 2 và 3.
6. **Tắt**: giữ nút nguồn 2 s. BMS tự tắt. Nếu kịp, U3 mở công tắc bus trước.

## Mạch lái công tắc (LTC7001)

Đã đối chiếu với datasheet gốc của LTC7001 (MSOP-10): sơ đồ chân đúng. Cách nối:

- **VCC** (chân 1) lấy từ ESTOP_OK (12 V). Mất ESTOP_OK là mất nguồn mạch lái.
- **VCCUV** (chân 2) có R49 130 kΩ xuống GND. Dòng 70 µA của chân này cho ngưỡng thấp áp khoảng 9,1 V khi VCC lên. Dưới ngưỡng đó mạch lái giữ cổng ở mức tắt.
- **OVLO** (chân 5) nối GND: không dùng chức năng ngắt quá áp.
- **TGUP** (chân 7) qua R24 22 Ω tới MAIN_G: mở chậm hơn một chút. **TGDN** (chân 6) nối thẳng MAIN_G: tắt nhanh.
- **TS** (chân 8) nối MBUS, là cực nguồn của 6 MOSFET.
- **BST** (chân 9): tụ C30 2,2 µF giữa BST và TS. Datasheet đòi tụ lớn hơn tổng điện tích cổng chia 1 V. Sáu MOSFET khoảng 6 × 160 nC ≈ 1 µC, nên cần ≥ 1 µF; 2,2 µF có dư.
- **D5** (B5100, Schottky 100 V) từ GND lên MBUS: giữ TS không bị kéo xuống dưới GND khi công tắc tắt lúc tải còn dòng (theo hình ứng dụng trong datasheet).
- R25 2,2 MΩ và zener D4 15 V giữa cổng và MBUS: bơm nạp trong LTC7001 chỉ cho 15–30 µA nên không được dùng điện trở nhỏ hơn ~1 MΩ ở đây.

## Brake chopper

Mạch so sánh U8 lấy điện áp bus qua cầu chia 42,7 k + 42,7 k / 4,42 k, so với chuẩn 2,5 V (U7), có điện trở trễ 1,07 M. Ngưỡng danh nghĩa: **bật ở 51,00 V, tắt ở 50,60 V**. Khi bật, U9 kéo cổng Q11 lên, dòng hãm chạy MBUS → J9 → điện trở 2,2 Ω → Q11 → GND. Tối đa khoảng 23 A. Mạch so sánh lấy nguồn từ chính bus (U5, U6), nên vẫn hãm được khi bus bị kéo lên lúc công tắc đang mở. C33–C35 giữ bus đủ chậm để Q11 đóng cắt dưới 6 kHz; đỉnh bus mô phỏng 51,5 V.

Q11 chập thì điện trở ăn 23 A liên tục (1,2 kW). Hai lớp chặn: cầu chì chậm trên dây điện trở, và firmware mở công tắc bus khi TEMP_ADC báo nóng.

## Đo dòng

U11 (ACS772ECB-400B) đo toàn bộ dòng từ pin, kể cả nhánh điện tử. Nuôi 5 V, đo ±400 A, 5 mV/A, 2,5 V ở 0 A. Cầu chia 10 k / 20 k đưa về mức 3,3 V: **I_ADC = 1,667 V + 3,33 mV/A**, tức 0,33 V ở −400 A và 3,0 V ở +400 A. I_ADC đi tới U3 và tới MCU R qua J1 chân 3. MCU R dùng nó cho mô hình I²t và để ghi log.

## Mạch in

- 4 lớp: F.Cu (trên), In1 (GND liền), In2 (bus và pin), B.Cu (dưới). Linh kiện công suất ở mặt trên. Linh kiện nhỏ đặt sát IC mà chúng phục vụ: mạch lái LTC7001 dưới hàng MOSFET, mạch nạp trước dưới R43/Q2, brake chopper dưới Q8–Q10, nguồn logic và MCU ở mặt trên phía trái.
- Đường dòng lớn là mảng đồng, không phải dây:
  - PACK_P, PACK_SENSED, MBUS trên F.Cu và In2.
  - ELEC_OUT (10 A): một dải 5 mm trên F.Cu từ F6 tới J7.
  - WAIST_OUT (20 A): từ chân F5, qua 16 via 0,8/0,4 mm, chạy trên B.Cu và In2 (rộng 6 mm) tới J8.
  - BRAKE_LOW (23 A): một mảng trên F.Cu nối cực máng Q11, J9 chân 2 và D3.
  - Cực nguồn của Q11 xuống GND bằng 12 via 0,8/0,4 mm ngay trong pad.
  - Mỗi MOSFET Q5–Q10: 12 via 0,6/0,3 mm trong pad nguồn (xuống MBUS ở In2) và 18 via trong tab máng (xuống PACK_SENSED ở In2). Nên đặt nhà mạch lấp và phủ các via trong pad (via-in-pad, filled and capped).
  - Via khâu (stitching) 0,6/0,3 mm: lưới 2 mm cho MBUS và PACK_SENSED, nơi F.Cu và In2 cùng mang lưới đó, để hai lớp chia dòng; lưới 3 mm cho GND. Tổng cộng 923 via trên bo.
- Tín hiệu do `../route.py` (bộ đi dây của dự án, `../router.cpp`) đi trên F.Cu và B.Cu. Vùng cấm dây trên F.Cu giữ cho dây tín hiệu không cắt ngang dòng lớn. Lớp dây: mặc định 0,2 mm; nguồn nhỏ, GND và cổng MOSFET 0,3 mm; khoảng hở 0,17 mm, riêng nhánh nạp trước 0,2 mm.
- R43 và R51 nằm ở **mặt dưới**, cao 4,6 mm: trụ đỡ bo phải cao ít nhất 6 mm.
- Tên linh kiện nằm trên lớp Fab (bản vẽ lắp ráp), không in lên silkscreen.
- Chạy lại, trong thư mục `power/` với python của KiCad (`$PY`):
  1. `$PY make_power.py`: sơ đồ, bảng, đặt linh kiện;
  2. `$PY make_power.py route`: đi dây;
  3. `python3 check_power.py`: ba mạch trên còn chạy đúng không;
  4. `$PY ../route.py fab power`: file sản xuất.

## File sản xuất (`fab/`)

- `gerber/`: Gerber các lớp đồng, mặt nạ hàn, kem hàn, silkscreen, viền bo; file khoan Excellon (lỗ mạ và không mạ riêng) và bản đồ khoan PDF.
- `power-bom.csv`: danh sách linh kiện gộp theo giá trị và chân.
- `power-pos.csv`: tọa độ gắp-đặt cả hai mặt.
- `power-assembly-top.pdf`, `power-assembly-bottom.pdf`: bản vẽ lắp ráp có tên linh kiện.
- Ghi chú cho nhà sản xuất: bo 4 lớp 1,6 mm, đồng ≥ 2 oz (70 µm) ở cả bốn lớp, lỗ via nhỏ nhất 0,25 mm, dây nhỏ nhất 0,2 mm, khoảng hở nhỏ nhất 0,17 mm, via trong pad của MOSFET lấp và phủ.
- Kiểm tra lúc xuất (23/12/2026): ERC 0, DRC 0 lỗi, 0 kết nối chưa nối, sơ đồ và mạch in khớp (parity 0).

## Còn phải làm và phải kiểm

- **Cầu chì BF1**: khoảng cách hai lỗ 30 mm lấy theo bản vẽ BF1 58V, cần đo lại trước khi đặt bo. Mã 60 A (142.5631.5602) suy theo quy luật mã, cần xác nhận.
- **BMS phải cắt ngắn mạch trong < 1 ms, ở ≤ 900 A.** Dòng sự cố tính ra 1,1–1,3 kA, cao hơn mức cắt 1000 A của BF1.
- **Bo 12 V**: đã vẽ (P1), xem [../aux12/interfaces.md](../aux12/interfaces.md). W1, W2 của bo này nối tới cổng PDB ở đó.
- **Mức áp tối đa của driver ENCOS** chưa biết; CubeMars ghi 52 V, mạch hãm bật ở 51 V.
- Điện trở kéo xuống cho DRIVE_EN: bật pull-down trong MCU (chân PB2), vì rút cáp thì chân này thả nổi.
- Ngưỡng chopper và ngưỡng đóng công tắc cần thử trên cụm nguồn thật, đo cả dung sai linh kiện.
- Bo có dòng rất lớn (tới vài trăm ampe qua cảm biến Hall và hàng MOSFET). Mảng đồng trên bo chỉ đủ cho dòng trung bình; với dòng đỉnh kéo dài nên thêm thanh đồng (busbar) hàn lên dải PACK_SENSED và MBUS. Cần tính nhiệt lại khi biết dòng thật của tay và chân.
- Mạch in chưa được kỹ sư điện soát lại. Kiểm riêng: vòng lái cổng MOSFET, vị trí tụ C31/C32 sát Q11, khoảng hở 0,6 mm cho các lưới 50 V nếu bo không phủ mặt nạ hàn.

[Bảng chân của các bo](../connections.csv) · [Danh sách linh kiện](../parts.csv)
