# Bo 12 V (P1, 23/12/2026)

Bo 56 × 80 mm, 4 lớp, nằm trên DC-DC Cincon CQB100W-48S12-C ở sàn ngực. Hai bo MCU đứng trên nó, trụ cao 18 mm.

```
bo nguồn J7 --XT30--> J1 --> DC-DC (hàn mặt dưới) --> lớp 12 V --> 10 cầu chì điện tử --> 10 cổng
```

| Cổng | Đi tới | Dòng cắt | Loại cổng |
|---|---|---|---|
| J1 | Vào từ bo nguồn J7, qua F6 10 A | | XT30, chân 1 −, chân 2 + |
| J2 JET | Jetson | 4,15 A | Micro-Fit 3.0, chân 1 +12 V, chân 2 GND |
| J3, J4, J5 AIRY1–3 | 3 lidar Airy | 1,81 A | như trên |
| J6 SW | 2 switch Ethernet | 0,49 A | như trên |
| J7 HANDL, J8 HANDR | 2 bo móc | 0,49 A | như trên |
| J9 MCUL, J10 MCUR | 2 bo MCU | 0,49 A | JST SH, chân 1 +12 V, chân 2 GND |
| J11 PDB | Bo nguồn W1, W2 | 0,49 A | như trên |

**Vì sao không dùng cầu chì thường.** DC-DC tự giới hạn dòng ở 110–160 %. Một nhánh chập thì cầu chì thường chưa kịp đứt, 12 V đã sụt và Jetson khởi động lại. TPS259541 tự giới hạn dòng của nhánh chập, ngắt khi nóng, rồi tự thử đóng lại. Một nhánh chập thì DC-DC phải cấp nhiều nhất 7,4 A, còn dưới mức 9,2 A mà nó bắt đầu giới hạn.

**Lắp.** Tấm dẫn nhiệt 0,5 mm, DC-DC úp đế nhôm xuống sàn, 4 vít M3 × 20 xuyên bo và DC-DC vào ren M3 ở sàn. Hai trụ M3 × 13 đỡ mép trước. DC-DC phải là đuôi **-C** (lỗ suốt 3,2 mm). Quanh đầu vít không có đồng, để âm pin không chạm khung.

**Kiểm tra.** `check_aux12.py` tính lại dòng cắt, điện áp bật, tụ vào, nhiệt và đo khoảng cách tụ tới chân. ERC 0, DRC 0, sơ đồ khớp mạch in.

## Còn phải kiểm trên bo thật

- Chập từng nhánh khi Jetson đang chạy: Jetson không được khởi động lại.
- Dòng lúc bật của Jetson và Airy. Nhánh Jetson khởi động được tối đa khoảng 990 µF, mỗi Airy khoảng 430 µF.
- Nhiệt độ vỏ DC-DC khi tải 76 W (tỏa khoảng 10 W xuống sàn), giới hạn 100 °C.
- Đo cực của XT30 và Micro-Fit trước khi cắm.
