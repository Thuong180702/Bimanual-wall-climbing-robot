# Kiểm tra cơ khí trước khi xuất bản vẽ • 03/12/2026

**Bản rà soát ban đầu.** Kết quả sau khi sửa CAD, đối chiếu linh kiện và tính lại ca tải nằm trong [báo cáo xác minh sau sửa](2026-12-03-xac-minh-va-sua.md).

**Quyết định: giữ phát hành gia công.** Kiểm tra trên bản làm việc của robot thật, gồm CAD tham số trong `cad/src/real`, bộ STEP báo giá ngày 03/12, mô hình `urdf/real` và BOM hiện có. Có thể dùng bản vẽ nháp để trao đổi với xưởng.

## Các cụm và liên kết

| Cụm | Liên kết theo thiết kế | Kết quả và việc cần đóng |
|---|---|---|
| Eo | Sàn chậu bắt vít vào bệ. Bệ và đai ốc giữ vòng trong RB12016, ngực và vòng kẹp giữ vòng ngoài. Hai chốt vai trên vỏ động cơ truyền phản mômen qua rãnh hướng kính. | Kiểu lắp nổi là có chủ ý. Ghi dung sai rãnh, chốt, vai, độ đồng tâm và chuỗi kích thước dọc trục trước khi siết lắp. |
| Hông và gối | Hông có ba trục quay. Cụm RB7013 và moay-ơ dùng ở hông roll, hông pitch và gối. Tấm ra và moay-ơ nối bằng vít và chốt định vị. | Đã thử riêng đùi trái với yaw link và chậu ở yaw 0°, các cặp (roll,pitch) (0,0), (15,−110), (45,−110), (0,−110), (45,30) độ, không thấy thể tích giao. Cần quét cả hai chân, các chi tiết liền kề và giới hạn phối hợp. |
| Cổ chân | Hai vỏ động cơ gắn với bắp chân. Hai tay quay và hai thanh truyền dẫn động bàn chân qua khớp chữ thập. | **38/690 tư thế trên lưới 2° không khép kín.** Với từng đầu nối trên bàn chân, tính khoảng cách nhỏ nhất và lớn nhất tới đường tròn của chốt tay quay. Ở pitch +40°, roll +14°, giới hạn của nhánh trên là 155,34–229,31 mm trong khi thanh cần 243,14 mm tâm–tâm. Hàm giải trong calf.py chặn căn âm về 0 và vẫn xuất tọa độ. Mô hình gen_real.py gộp tay quay và thanh truyền vào thân bắp chân, dùng hai khớp quay độc lập cho bàn chân. Phải xác lập lại miền khả thi hoặc đổi hình học, kiểm tra thêm góc lắc rod end, điểm chết, va chạm và hành trình encoder. |
| Vai, khuỷu, cẳng tay và cổ tay | Chuỗi mỗi bên gồm ba trục vai, khuỷu, xoay cẳng tay, hai trục cổ tay. Móc quay thêm một trục. | Thử ba chi tiết ở vai trái với ngực và ống bảo vệ tại bốn cặp (flexion,abduction) (−170,−12), (−170,10), (−90,−12), (0,0) độ. Không thấy giao trên ngưỡng 0,5 mm³. Chưa kiểm đủ tay–tay, tay–thân hoặc tất cả đầu vít và đầu nối. Kích thước dọc trục của encoder cẳng tay Ø115 đang mượn từ mẫu Ø80. |
| Móc và lẫy | Vành răng bắt cứng lên móc. Chốt tựa và vỏ cuộn hút gắn vào bàn tay. Con cóc phải xoay trên chốt, lõi đẩy tịnh tiến và lò xo nén. | CAD cụm đặt cả lẫy ở tư thế ăn khớp. Phép quét ngón loại con cóc khỏi kiểm tra. Cần xác định dải góc ăn răng thực, hành trình nhả và lực nhả ứng với điều kiện vận hành, rồi thử cụm thật với tải được giữ độc lập. |
| Ngực, đầu, điện và dây | Khung và tấm ngực, kẹp ống, bệ đầu bắt cố định. Tuyến dây đi qua các trục chuyển động. | Một số thiết bị là hình bao. Đường dây phiên bản hiện tại có đoạn minh họa. Cần kiểm chân gá và đầu cắm theo đúng mã mua, khe hở, bán kính uốn và độ chùng ở các tư thế biên. |
| Tay/chân phải | Mô hình lắp phản chiếu các cụm bên trái. | BOM có nhiều dòng dùng một file với số lượng 2 cho cả hai bên. Cần chứng minh chi tiết có thể lật dùng chung hoặc phát hành mã trái/phải riêng. Kiểm hướng lỗ chìm, đầu đọc, ren và đầu cắm của linh kiện thật. |

## Tải và thử treo

Mô phỏng robot 109,27 kg với đệm tiếp xúc theo bài thử, 29 truyền động. Treo hai tay 2 s: trôi 0,08 mm, hai cảm biến 718 và 722 N. Phép tính tĩnh 25.000 tư thế mỗi miền cho tỷ số mômen đỉnh động cơ / mômen cần nhỏ nhất ở tay bằng 1,42 trong miền leo. Trong hộp giới hạn góc, vai dạng trái còn 1,02. Các tỷ số này chưa xác nhận tải liên tục, tuổi mỏi, giữ tải khi mất điện hay độ bền vít và lẫy.

Ca lực đứng của chân trong real_stress.py dùng 3.000 N. Theo cùng giả thiết ba lần trọng lượng và khối lượng mô hình hiện tại, giá trị tương ứng là 3.216 N. Cần cập nhật ca tải và tính lại các tiết diện, mối ghép chịu tải sau những lần chỉnh CAD.

## Bộ STEP báo giá

55/55 file đọc được, mỗi file có một solid hợp lệ. Độ dày bên dưới là đường xuyên vật liệu ngắn nhất tìm được bằng tia lấy mẫu. Một tia sát mép vát có thể cho kết quả rất nhỏ. Cột góc là số vị trí công cụ sàng lọc không tìm được hướng vào dao theo hai hướng thử. Cột lỗ là số mặt trụ bị gắn cờ sâu/nhỏ, có thể có nhiều mặt trên một lỗ. Cần đối chiếu mặt cắt, hướng gá và dao thật trước khi kết luận. Ngưỡng sàng lọc chiều dày của dự án là 1,5 mm.

| File STEP | Chiều dày lấy mẫu (mm) | Góc cần xem | Mặt lỗ sâu | Điểm mỏng nhất được gắn cờ (x, y, z mm trong file) | SHA-256 (12 ký tự đầu) |
|---|---:|---:|---:|---|---|
| ankle_crank_L | 2.77 | 6 | 0 | — | cb267338d813 |
| ankle_crank_U | 2.66 | 6 | 0 | — | a11cf1ebfaf2 |
| ankle_support_L | 2.61 | 6 | 0 | — | c10dc9f69908 |
| ankle_support_U | 2.81 | 3 | 0 | — | d0db61bc9a06 |
| back_plate | 2.75 | 0 | 0 | — | c5853bd20d8b |
| bottom_plate | 3.27 | 0 | 0 | — | e741b0ff7ccd |
| calf_inner | 1.92 | 3 | 0 | — | f8c6bdff162c |
| calf_outboard_plate | 0.45 | 3 | 0 | 48.3, 34.9, -245.4 | 0caecd40a439 |
| calf_rear_tie_1 | 2.80 | 0 | 0 | — | c069266660c9 |
| calf_rear_tie_2 | 2.80 | 0 | 0 | — | 5b2e0b50d544 |
| calf_rear_tie_3 | 2.80 | 0 | 0 | — | 14c2aa0b75bf |
| cartridge_hub | 1.50 | 0 | 0 | — | 94ae8d9ee836 |
| cross | 8.00 | 0 | 0 | — | 8cc2e35df919 |
| deck | 0.49 | 0 | 0 | -33.2, 85.5, 179.8 | c95bc1133ba8 |
| encoder_cap | 0.30 | 6 | 0 | -2.5, -16.8, 8.1 | 355772a386c9 |
| finger_pawl | 1.77 | 0 | 0 | — | c08a90f1a299 |
| finger_ratchet | 0.43 | 10 | 0 | 5.7, 217.4, -63.5 | f70ebd1154ce |
| foot | 1.24 | 0 | 2 | -57.5, -56.1, -356.9 | 25cd51552e9b |
| forearm | 0.61 | 16 | 0 | 15.7, 168.5, 81.8 | 9775c372c263 |
| forearm_bearing_nut | 1.79 | 0 | 0 | — | 7a02785fa010 |
| front_plate | 2.75 | 0 | 0 | — | 5f72da95688e |
| gimbal | 1.00 | 5 | 0 | 32.6, 170.2, -46.5 | 8bba104dfcfd |
| guard_clamp_1 | 2.25 | 2 | 0 | — | ec9b60febdcf |
| guard_clamp_2 | 0.30 | 1 | 0 | 43.0, 95.9, 540.8 | e533a3ace708 |
| guard_clamp_3 | 0.37 | 0 | 0 | -5.7, 65.2, 534.9 | 3e3ca497cb9f |
| guard_tube | 1.50 | 0 | 0 | 4.1, -59.2, 534.9 | ac8d9b4a3707 |
| hand | 1.41 | 1 | 0 | 25.1, 232.9, -25.2 | 5c88ebd615b1 |
| head_pedestal | 0.62 | 0 | 0 | -59.9, 5.1, 596.6 | 1f686ed5d862 |
| hook | 8.00 | 0 | 0 | — | 80c5dcfdbed7 |
| humerus | 1.45 | 4 | 0 | 0.1, 247.7, 246.4 | eb4e72209293 |
| lidar_block_front-down | 0.17 | 13 | 3 | 125.9, 9.1, 309.3 | 20d4afa62796 |
| lidar_block_front-up | 0.16 | 12 | 2 | 116.5, -17.2, 333.7 | 39b33d40e6ee |
| roll_yoke | 1.76 | 0 | 0 | — | d474691928b9 |
| shoulder_bracket | 0.38 | 0 | 0 | -38.4, 115.1, 407.2 | feaa8b4c028e |
| side_frame_L | 0.23 | 0 | 0 | -55.4, 75.8, 372.9 | 52ad3ddb7392 |
| side_frame_R | 0.23 | 0 | 0 | -55.4, -82.2, 372.9 | 86f3743549ef |
| thigh | 2.02 | 1 | 16 | — | 2cb88bc6414c |
| top_plate | 4.35 | 0 | 0 | — | b96006ca246b |
| upper_arm | 1.77 | 0 | 0 | — | c7630e716f56 |
| waist_bearing_nut | 0.37 | 0 | 0 | -67.0, -2.5, 248.9 | a10e56868dc7 |
| waist_clamp_ring | 2.30 | 0 | 0 | — | 7714c0479b8d |
| waist_pedestal | 0.11 | 0 | 0 | 13.0, -58.6, 220.5 | df04c9720d49 |
| waist_ring | 2.75 | 0 | 0 | — | 4b2663fe391f |
| waist_torque_pins_1 | 3.00 | 0 | 0 | — | 610a928d1dd5 |
| waist_torque_pins_2 | 3.00 | 0 | 0 | — | 41af676cf945 |
| wrist_link | 1.00 | 7 | 0 | 17.6, 283.0, 7.0 | f886a313cd9a |
| yaw_bearing_nut_L | 0.37 | 0 | 0 | -84.9, 58.7, 112.0 | cc670028f77b |
| yaw_bearing_nut_R | 0.37 | 0 | 0 | -84.9, -141.3, 112.0 | 2e14041b6927 |
| yaw_link | 0.25 | 11 | 4 | -105.8, -68.9, -16.8 | 496dce172fbc |
| yaw_socket_L | 1.76 | 3 | 0 | — | 21b4f80d34ae |
| yaw_socket_R | 0.45 | 3 | 0 | 9.4, -67.9, 147.6 | a348be042e0b |
| yaw_torque_pins_1 | 3.00 | 0 | 0 | — | d70f08117848 |
| yaw_torque_pins_2 | 3.00 | 0 | 0 | — | 8b9e6e65992e |
| yaw_torque_pins_3 | 3.00 | 0 | 0 | — | 2cbd004f4349 |
| yaw_torque_pins_4 | 3.00 | 0 | 0 | — | a4fcd6b042d4 |

## Trước khi phát hành

1. Đóng lỗi khép kín cổ chân và xác nhận khóa móc. Chốt các tổ hợp góc thực hiện được trên cơ khí và thể hiện chúng trong mô hình điều khiển.
2. Chốt mã, bản vẽ giao diện encoder, chiều trái/phải, các thanh tiện ren trái/phải và bộ vít theo từng vị trí. Phân biệt các STEP cũ ngoài thư mục quote với bộ đang duyệt.
3. Trên bản vẽ chi tiết và bản vẽ lắp, ghi vật liệu, nhiệt luyện, chuẩn đo, dung sai lắp, độ đảo/đồng trục, ren và chiều sâu ren, nhám bề mặt làm việc, phương pháp khóa và thứ tự lắp. Xác nhận đường vào dao và đường đưa dụng cụ siết cho các vùng bị gắn cờ.
4. Tính lại tải theo cấu hình cuối và kiểm cụm thử có giá đỡ độc lập. Hồ sơ này chưa xác nhận khe hở theo dung sai xấu nhất, toàn bộ tổ hợp chuyển động, độ bền mỏi hoặc khả năng giữ tải vật lý.
