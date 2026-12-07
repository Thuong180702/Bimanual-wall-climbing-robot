# Xác minh cơ khí robot leo tường trước khi phát hành 2D

**Cập nhật sau gia cường.** Kết quả mới và kích thước CAD hiện hành của sáu chi tiết nằm trong [báo cáo hội tụ và gia cường](2026-12-03-gia-cuong-6-chi-tiet.md). Các số dưới đây ghi lại bản trước gia cường.

**Ngày 03/12/2026 · Giữ phát hành gia công.** Sáu chi tiết vượt tiêu chí ứng suất của dự án trong mô hình tải đã hiệu chỉnh. Có thể xuất mặt cắt và bản vẽ nháp để duyệt phương án. Hai bộ lắp STEP thể hiện tư thế đứng và treo. Đã nhập lại cả hai tệp, mỗi bộ có 303 mục lắp cấp đầu và 338 khối đặc. Cả hai thể hiện hình học ở tư thế cố định. Quan hệ lắp và hành trình vận hành phải đọc cùng mô hình tham số và các phép kiểm dưới đây.

## 1. Cổ chân và liên kết chuyển động

Hai thân động cơ cố định với bắp chân. Hai tay quay dẫn hai thanh có chiều dài cố định, tác động lên bàn chân qua khớp chữ thập. Miền cũ có 38/690 điểm không khép kín trên lưới 2°. Ở pitch +40°, roll +14°, khoảng cách lớn nhất của nhánh trên chỉ 229,31 mm trong khi thanh dài 243,14 mm. Đã sửa bộ giải để từ chối tư thế vô nghiệm và giữ đúng nhánh lắp. Chọn miền pitch −50° đến +22°, roll ±14°. Quét va chạm CAD ở 15 tư thế đại diện. Mô hình động lực học dùng hai trục tương đương. Các thanh và chốt thật còn cần kiểm góc lắc cho phép và khe hở khi lắp đủ đầu nối.

Quét góc bước 0,125° cho góc tay quay–thanh nhỏ nhất 29,67°. Với giới hạn mômen dưới đây, lực thanh lớn nhất trên lưới là 4.137 N. Sau khi tính cả khoảng giữa các điểm lưới, cận trên là 4.473 N và mômen tay quay tối đa 165,5 N·m.

Đã giới hạn mômen tại khớp trong mô phỏng ở ±75 N·m pitch và ±40 N·m roll, xét đồng thời hai trục. Mức 170 N·m trên từng tay quay riêng có thể đẩy lực dọc thanh tới khoảng 9,30 hoặc 6,62 kN tùy nhánh. Mức tính kết cấu hiện dùng 4,60 kN mỗi thanh. Bộ điều khiển máy thật cần thực hiện giới hạn phù hợp với vị trí và truyền lực, kể cả chuyển tiếp khi chạm bề mặt.

## 2. Móc, vành răng và lẫy nhả

Vành răng bắt cứng vào móc bằng hai vít M4×14 và một chốt định vị Ø4×12. Mặt tỳ danh nghĩa đạt 248,5 mm². Con cóc quay trên chốt Ø8 có chốt chẻ Ø1,6 giữ dọc trục. Lõi đẩy tịnh tiến. Phép kiểm trên cụm CAD xác nhận 12 vị trí khóa từ −50° đến +5°, cách nhau 5°. Tại từng vị trí, mặt răng bắt trong vòng 0,5° theo chiều mở. Với hành trình lõi 2,50 mm, con cóc quay 21,16° và vượt đỉnh răng 1,61 mm. Quỹ đạo nhả đã kiểm yêu cầu móc khép thêm 7,06° khi đã dỡ tải. Trong phép quét góc móc −90° đến +20°, vành răng cách thân bàn tay tối thiểu 1,00 mm.

Lực đẩy lớn nhất tính riêng cho lò xo là 1,82 N. Trước khi treo robot, cần thử cụm thật trên gá có bộ giữ tải độc lập, đo lực nhả khi đã dỡ tải, xác nhận đủ hành trình với dung sai, kiểm giữ tải khi mất điện. Ca tính thân móc chưa xác nhận độ bền răng, chốt, vít M4 hay cuộn hút. Không dùng toàn bộ hành trình ngón làm miền khóa.

## 3. Encoder, mã trái/phải và BOM

| Trục | Đầu đọc + vòng từ đã chọn | Thay đổi và kiểm chứng |
|---|---|---|
| Xoay cẳng tay | MC115SPM20BDNP00 + MRA115BC090BSH00, SPI EncoLink | Kích thước lắp 2,85 ±0,10 mm ban đầu phù hợp. Lỗi nằm ở vòng chia và lỗ lắp. Sửa 8 lỗ tarô M2,5 khoan Ø2,05 trên PCD 97, chuẩn định tâm Ø90g6, 4 vít M2 đầu đọc trên PCD 120. Đã khoét lại hốc. Đối chiếu hình học nhà sản xuất ở −85°, −40°, 0°, +40°, +85° cho khe đầu đọc–vòng 0,20 mm. |
| Hai trục cổ tay | MB080SPL20BDNT00 + MRA080BC055DSE00 | Sửa lỗ mồi M2,5 thành Ø2,05, hoàn thiện hốc và vị trí 4 vít M2. Đối chiếu đầu đọc nhà sản xuất tại tư thế gốc ở bốn vị trí trên hai tay, không có thể tích giao với vỏ và khe đầu đọc–vòng 0,20 mm. |
| Cổ chân | MB022DCC17BGNL00 + MRA022HP008DMN00, BiSS-C/RS-422 | Trục Ø8r6 lắp vòng Ø8H6, kích thước lắp 6,30 ±0,15 mm, khe đọc 0,25 ±0,20 mm. Ba vít M1,6 cho mỗi đầu đọc. Đã mở đường cắm giắc và đường thao tác phía sau. Nắp bàn chân Ø44 dùng ba M2 tại R19,5. Nắp tay quay Ø53 dùng ba M2 tại R24 để tránh ổ 6004. Đã kiểm chỗ bắt vít và đường dụng cụ trên hai loại nắp. Kiểm theo đỉnh của mô hình nhà cung cấp MB022 dạng mặt hở còn giới hạn ở các điểm đã lấy mẫu. |

Mã mua và giao diện đã cập nhật trong [BOM](../bom/real_robot_bom.xlsx). Hai dòng mới chưa có đơn giá nên tổng tiền hiện có còn thiếu phần này. [Danh mục STEP](quote-parts.csv) ánh xạ mã, số lượng, bên và SHA-256 cho 81 tệp, gồm 57 mẫu chính và 24 phiên bản phải. Sáu mẫu trong bộ chính dùng để tham chiếu. Vành răng có lỗ chìm phải gia công đúng bên. Đối chiếu chuẩn định vị và hướng giắc của linh kiện mua trước khi lắp hai bên. Tài liệu kích thước và mã đặt hàng của nhà sản xuất: [RLS MCD01](https://cdn.rls.si/documents/datasheets/MCD01.pdf) và [RLS MBD01](https://cdn.rls.si/documents/datasheets/MBD01.pdf).

## 4. Mặt cắt, dung sai và đường siết

Đã quét lại 57 mẫu chính. Các vùng dưới ngưỡng 1,5 mm được liệt kê ở cuối báo cáo để mở mặt cắt đúng vị trí. Bệ eo có đường đo 0,11 mm sát mép giao, trong khi thành lân cận dày 5,5 mm. Tấm ngoài bắp chân có kết quả tương tự ở khoảng 0,45 mm sát mép so với tấm dày 6 mm. Hai gá lidar có vệt mỏng cục bộ khoảng 0,16–0,17 mm. Các vệt này cần quyết định phá mép, đổi hình hoặc giữ mép khi duyệt bản vẽ. Chỉ số lấy mẫu tự nó chưa chứng minh một thành chịu tải thiếu chiều dày.

Đường siết tay quay cổ chân đã kiểm ở 12/12 vị trí. Gối đỡ đã lắp che đường vào ở cả 12 vị trí. Trình tự khả thi là đặt tay quay, siết vít, lắp gối đỡ rồi lắp nắp. Ở cụm cốc cổ tay, đường vào trên cốc trần đạt 16/16 vị trí đã thử. Cần duyệt lại chiều cao đầu vít đúng mã mua, đầu dụng cụ, thứ tự ráp và khả năng tháo bảo trì khi đủ các lớp lắp.

Khi lập 2D phải chốt chuẩn đo, độ đảo, độ đồng tâm vòng từ, chuỗi khe đọc sau lắp, vai chặn và khe dọc trục ổ lăn, độ sâu ren hữu ích, chiều dài ăn ren và mômen siết theo vít/vật liệu thực. Khối điện và một số tuyến dây còn ở mức hình bao hoặc minh họa. Chưa kiểm đủ độ chùng dây, bán kính uốn, tải đầu cắm hay va chạm mọi tổ hợp hai tay–thân và hai chân. [Rà soát liên kết ban đầu](2026-12-03-kiem-tra-co-khi.md) liệt kê cụm eo, hông, gối, vai và ngực.

## 5. Tải trọng và kết quả kết cấu

Mô hình cuối nặng 109,5679 kg, gồm 3,5 kg dự trù dây. Mô hình có 30 khâu, 29 truyền động. Thử treo mô phỏng hai tay 2 giây cho độ trôi 0,06 mm, hai đệm báo 717 và 731 N. Quét tĩnh 25.000 tư thế mỗi miền cho tỷ số mômen đỉnh trên mômen yêu cầu thấp nhất của tay là 1,41 trong miền leo. Khi xét cả hộp góc khớp, vai dạng trái chỉ còn 1,02 (441 N·m cần so với 450 N·m đỉnh). Các tỷ số này chưa xác nhận khả năng giữ tải liên tục. Đã kiểm giới hạn cổ chân trong cả 18 bài mô phỏng và biên dịch lại mô hình MJX. Khối lượng dùng cho ca tính được làm tròn lên 110 kg. Ca một chân chịu ba lần trọng lượng có thành phần lực đứng 3.237,3 N, hai thành phần ngang khoảng 971 và 691 N. Ca hai tay treo giữ mức tối thiểu 1.080 N mỗi vai. Có ca riêng một móc hứng ba lần trọng lượng. Đã sửa cách phân bố mômen lên nhóm nút bất đối xứng và kiểm tổng lực, tổng mômen. Mẫu dầm tham chiếu cho chuyển vị 4,352 mm so với nghiệm dầm 4,463 mm.

| Chi tiết vượt giới hạn | Ứng suất đánh giá (MPa) | Chuyển vị lớn nhất (mm) |
|---|---:|---:|
| Xương cánh tay (humerus) | 382 | 17,15 |
| Đùi (thigh) | 349 | 19,02 |
| Tay trên (upper_arm) | 303 | 3,28 |
| Giá vai (shoulder_bracket) | 294 | 3,19 |
| Chậu (pelvis) | 290 | 4,75 |
| Khâu xoay hông (yaw_link) | 276 | 2,64 |

Tiêu chí sàng lọc dự án là 260 MPa, dùng ứng suất von Mises phân vị 99,5% ngoài vùng nút đặt tải và ngàm, nhân 1,4 theo phương pháp của dự án. Tính lại với bước lưới 1,75 mm ở xương cánh tay cho 364 MPa và 15,35 mm. Ở đùi, bước 2,25 mm cho 411 MPa và 26,67 mm. Cả hai vẫn vượt giới hạn. Độ chênh giữa hai lưới, đặc biệt ở đùi, cho thấy cần đánh giá hội tụ trước khi định kích thước sửa.

Mười ca còn lại, cùng đơn vị MPa: móc hứng 3g 252, gimbal 213, cẳng tay 180, khâu cổ tay 164, bắp chân 163, gông hông roll 155, bàn tay 155, bàn chân 107, móc ở ca cơ sở 84, ngực 47. Móc 3g chỉ còn 8 MPa tới ngưỡng, chưa kể liên kết khóa. Các kết quả sàng lọc chưa xác nhận độ bền mỏi, mối ghép thật hay khả năng chịu rơi ngoài ca tải đã nêu. Trước phát hành phải giải quyết sáu chi tiết vượt giới hạn và kiểm lại cả chuỗi truyền tải cùng các mối ghép.

## Phụ lục mặt cắt cần xem trên STEP cuối

27/57 mẫu chính có đường đo lấy mẫu dưới 1,5 mm. Tọa độ theo hệ của file STEP tương ứng, đơn vị mm. Các mẫu phản chiếu truy theo mã trong danh mục STEP.

| Mẫu | Đường đo ngắn nhất (mm) | Vị trí được gắn cờ (x, y, z) |
|---|---:|---|
| ankle_support_U | 1.12 | [22.6, 80.5, -98.5] |
| calf_outboard_plate | 0.45 | [48.3, 34.9, -245.4] |
| deck | 0.49 | [-33.2, 85.5, 179.8] |
| encoder_cap | 0.44 | [8.0, -8.1, 3.6] |
| encoder_cap_crank | 0.43 | [7.7, 7.8, 2.0] |
| finger_pawl_pin | 0.16 | [-26.1, 227.9, -53.3] |
| finger_ratchet | 0.08 | [7.7, 220.0, -73.1] |
| foot | 1.24 | [-57.5, -56.1, -356.9] |
| forearm | 0.59 | [35.3, 274.7, 110.9] |
| gimbal | 0.65 | [33.6, 225.6, 7.0] |
| guard_clamp_2 | 0.30 | [43.0, 95.9, 540.8] |
| guard_clamp_3 | 0.37 | [-5.7, 65.2, 534.9] |
| hand | 1.41 | [25.1, 232.9, -25.2] |
| head_pedestal | 0.62 | [-59.9, 5.1, 596.6] |
| humerus | 1.45 | [0.1, 247.7, 246.4] |
| lidar_block_front-down | 0.17 | [125.9, 9.1, 309.3] |
| lidar_block_front-up | 0.16 | [116.5, -17.2, 333.7] |
| shoulder_bracket | 0.38 | [-38.4, 115.1, 407.2] |
| side_frame_L | 0.23 | [-55.4, 75.8, 372.9] |
| side_frame_R | 0.23 | [-55.4, -82.2, 372.9] |
| waist_bearing_nut | 0.37 | [-67.0, -2.5, 248.9] |
| waist_pedestal | 0.11 | [13.0, -58.6, 220.5] |
| wrist_link | 0.65 | [13.1, 283.3, 9.0] |
| yaw_bearing_nut_L | 0.37 | [-84.9, 58.7, 112.0] |
| yaw_bearing_nut_R | 0.37 | [-84.9, -141.3, 112.0] |
| yaw_link | 0.25 | [-105.8, -68.9, -16.8] |
| yaw_socket_R | 0.45 | [9.4, -67.9, 147.6] |
