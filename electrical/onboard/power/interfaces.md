# Bo chia nguồn (power distribution board)

Cập nhật 07/12/2026 theo bố trí nguồn gọn ngày 06/12. Bỏ hẳn rơ-le an toàn Pilz PNOZ X5, contactor GX12BA (cuộn hút, PERMIT12, W7/W8), nút E-stop XB5AS542 + ZBE102 và nút reset XB5AA31. Không còn ray DIN hay linh kiện tủ điện.

Bo này là `POWER_LAYOUT[PDB]` trong `cad/src/real/torso.py`: 120 × 85 mm, cao 25 mm, tâm ở (-10, 17.5, 324) trong khung ngực, đặt trên trụ M3 phía trên các bo khác. Bo 4 lớp. Mọi thứ trên bo do `make_power.py` sinh ra: sơ đồ, bảng chân trong `../connections.csv` và `../parts.csv`, và mạch in.

## Dòng điện đi thế nào

```
pin (BMS) --T1--> cảm biến Hall U11 --> PACK_SENSED --+--> F6 10 A --> J7 (DC-DC 12 V, điện tử)
                                                       |
                                                       +--> công tắc 6 MOSFET Q5..Q10 --> MBUS
                                                       +--> nhánh nạp trước Q2 + R43 47 Ω --> MBUS
MBUS --> F1 tay trái 125 A, F2 tay phải 125 A, F3 chân trái 60 A, F4 chân phải 60 A, F5 hông 20 A
MBUS --> brake chopper Q11 --> J9 --> điện trở 2,2 Ω trên khung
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
| J8 (XT60) | Hông (khớp eo), qua F5 20 A | Chân 1 +, chân 2 − |
| J7 (XT30) | Đầu vào bộ DC-DC 12 V, qua F6 10 A | Chân 1 +, chân 2 − |
| W1, W2 (dây hàn 0,25 mm²) | Ra 12 V của DC-DC và GND | Nuôi mạch logic của bo và vòng E-stop |
| J9 (XT30) | Điện trở hãm 2,2 Ω 50 W bắt trên tấm đáy ngực | Chân 1 MBUS, chân 2 cực máng của Q11 |
| J3 (JST SH 2 chân) | Nhiệt điện trở NTC 10 k dán trên điện trở hãm | |
| J5 (JST SH 2 chân) | Nút E-stop đỏ 16 mm, tiếp điểm **thường đóng** | Chân 1 ra 12 V, chân 2 về ESTOP_OK |
| J4 (JST SH 4 chân) | Nút nguồn nhấn-giữ 16 mm, loại 2 tiếp điểm thường mở | Chân 1–2: tiếp điểm thứ nhất, đi thẳng tới BMS. Chân 3–4: tiếp điểm thứ hai, báo MCU (START_REQ) |
| J6 (JST SH 2 chân) | Dây đánh thức (wake) của BMS | Nối thẳng với J4 chân 1–2, bo không can thiệp |
| J1 (JST SH 5 chân) | MCU R | 1 UART TX, 2 UART RX, 3 dòng bus (analog), 4 DRIVE_EN_R, 5 GND |
| J2 (JST SH 2 chân) | MCU L | 1 DRIVE_EN_L, 2 GND |

Thứ tự từng chân xem `../connections.csv` (các dòng `power`).

Sáu đầu JST (J1–J6) xếp thành một dãy dọc ở mép phải của mặt trên, miệng quay ra ngoài, ngay dưới J9. J7 và J8 ở mép trái, J9 ở mép phải, như trong `../edge-lands.csv`.

## Bật, tắt, dừng khẩn

1. **Bật**: nhấn nút nguồn. Tiếp điểm thứ nhất đánh thức BMS. BMS tự nạp trước phía nó rồi đóng MOSFET xả. Bo có điện qua F6, DC-DC lên 12 V, MCU trên bo (U3) chạy.
2. **Nạp trước bus động cơ**: U3 mở Q2. Tụ của 29 driver nạp qua R43 47 Ω. U3 đọc hai điện áp: phía pin (PACK_ADC) và phía bus (BUS_ADC).
3. **Đóng công tắc**: U3 chỉ đóng 6 MOSFET khi **chênh áp pin − bus nhỏ hơn 1 V**. Không dùng bộ đếm thời gian để đóng. Sau 5 s mà chênh áp chưa xuống thì U3 dừng nạp và báo lỗi (bus có thể bị chạm chập). Đóng xong thì tắt Q2.
4. **Dừng khẩn**: nhấn nút đỏ, tiếp điểm thường đóng mở ra, mất ESTOP_OK. Ba việc xảy ra bằng phần cứng, không chờ phần mềm:
   - mạch lái U10 (LTC7001) mất nguồn, cực cổng của 6 MOSFET xả qua R25 về MBUS, công tắc mở;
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
- R25 10 kΩ và zener D4 15 V giữa cổng và MBUS vẫn giữ: cổng luôn có đường xả, và không bao giờ vượt 15 V so với nguồn.

## Brake chopper

Mạch so sánh U8 lấy điện áp bus qua cầu chia 42,7 k + 42,7 k / 4,42 k, so với chuẩn 2,5 V (U7), có điện trở trễ 1,07 M. Ngưỡng danh nghĩa: **bật ở 51,00 V, tắt ở 50,60 V**. Khi bật, U9 kéo cổng Q11 lên, dòng hãm chạy MBUS → J9 → điện trở 2,2 Ω → Q11 → GND. Tối đa khoảng 23 A. Mạch so sánh lấy nguồn từ chính bus (U5, U6), nên vẫn hãm được khi bus bị kéo lên lúc công tắc đang mở.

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
  - Via khâu (stitching) 0,6/0,3 mm: lưới 2 mm cho MBUS và PACK_SENSED, nơi F.Cu và In2 cùng mang lưới đó, để hai lớp chia dòng; lưới 3 mm cho GND. Tổng cộng 854 via trên bo.
- Tín hiệu do Freerouting đi trên F.Cu và B.Cu (980 đoạn, khoảng 2,9 m). Vùng cấm dây (keep-out) trên F.Cu giữ cho dây tín hiệu không cắt ngang dòng lớn: dải ngay dưới chân nguồn MOSFET (chừa cửa sổ cho chân cổng), cột PACK_SENSED từ cảm biến Hall lên hàng máng, dải MBUS tới các cầu chì, và các mảng ELEC_OUT, WAIST_OUT, BRAKE_LOW. Lớp dây: mặc định 0,15 mm; nguồn nhỏ, GND và cổng MOSFET 0,3 mm; nạp trước và PACK_SENSED 0,6 mm.
- Tên linh kiện nằm trên lớp Fab (bản vẽ lắp ráp), không in lên silkscreen.
- Chạy lại: `make_power.py` (sơ đồ, bảng, đặt linh kiện), rồi `make_power.py route <thư mục tạm>` (đi dây), rồi `make_power.py fab` (file sản xuất).

## File sản xuất (`fab/`)

- `gerber/`: Gerber các lớp đồng, mặt nạ hàn, kem hàn, silkscreen, viền bo; file khoan Excellon (lỗ mạ và không mạ riêng) và bản đồ khoan PDF.
- `power-bom.csv`: danh sách linh kiện gộp theo giá trị và chân.
- `power-pos.csv`: tọa độ gắp-đặt cả hai mặt.
- `power-assembly-top.pdf`, `power-assembly-bottom.pdf`: bản vẽ lắp ráp có tên linh kiện.
- Ghi chú cho nhà sản xuất: bo 4 lớp 1,6 mm, đồng ≥ 2 oz (70 µm) ở cả bốn lớp, lỗ via nhỏ nhất 0,2 mm, dây và khoảng hở nhỏ nhất 0,15 mm, via trong pad của MOSFET lấp và phủ.
- Kiểm tra lúc xuất (07/12/2026): ERC 0, DRC 0 lỗi, 0 kết nối chưa nối, sơ đồ và mạch in khớp (parity 0).

## Còn phải làm và phải kiểm

- **Cầu chì BF1**: khoảng cách hai lỗ 30 mm lấy theo bản vẽ BF1 58V, cần đo lại trước khi đặt bo. Mã 60 A (142.5631.5602) suy theo quy luật mã, cần xác nhận.
- **F6 0451010.MRL**: kiểm định mức điện áp DC ở 10 A phải ≥ 58 V. F5 0456020.ER đã kiểm: 72 V DC, cắt 500 A.
- **R43 (D2TO35)**: kiểm hai cực của điện trở ở chân 1 và 3, tấm tản nhiệt để trống.
- Ngưỡng chopper và ngưỡng đóng công tắc cần thử trên cụm nguồn thật, đo cả dung sai linh kiện.
- Bo có dòng rất lớn (tới vài trăm ampe qua cảm biến Hall và hàng MOSFET). Mảng đồng trên bo chỉ đủ cho dòng trung bình; với dòng đỉnh kéo dài nên thêm thanh đồng (busbar) hàn lên dải PACK_SENSED và MBUS. Cần tính nhiệt lại khi biết dòng thật của tay và chân.
- Mạch in chưa được người kiểm bằng mắt trong KiCad. Kiểm riêng: vòng lái cổng MOSFET, vị trí tụ C31/C32 sát Q11, khoảng hở 0,6 mm cho các lưới 50 V nếu bo không phủ mặt nạ hàn.

[Bảng chân của các bo](../connections.csv) · [Danh sách linh kiện](../parts.csv)
