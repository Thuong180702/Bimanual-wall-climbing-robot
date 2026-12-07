# Khóa móc và các mối ghép tay

**05/12/2026.** Tải tính 120 kg × 3 × 9,81 m/s² dồn lên một móc, tương đương 3.531,6 N. Tâm vệt tỳ nông nhất cách trục ngón 43,4 mm theo phương vuông góc với lực, tương ứng 153,27 N·m mở. Mô hình dùng một răng chịu toàn bộ mômen. [Cụm khóa STEP](../../cad/STEP/real/finger_latch.step)

## Cấu hình gia công

| Chi tiết | Kích thước và lắp đặt mỗi tay |
|---|---|
| Vành răng | 12 nấc cách nhau 5°, bề rộng 24 mm, R0,30 đáy răng. Hai then liền rộng 4 mm, sâu 7,50 mm. Hai rãnh trên móc rộng 4,10 mm, sâu 7,70 mm. Hai vít đầu chìm M4×30 cấp 10.9, ăn vào lỗ tarô danh nghĩa 6 mm. Chốt Ø4×30 đi qua lỗ Ø4,40 trên sector, vào móc 6 mm. Then chịu lực ngang. |
| Cóc và chốt | Cóc dày 24 mm, chồng mặt với răng 23 mm. Mặt tỳ phẳng theo sườn răng. Khe góc danh nghĩa 0,25°. Chốt Ø12 qua hai má dày 8 và 9 mm, đầu Ø18, lỗ Ø1,8 cho chốt chẻ Ø1,6. Gót cóc tựa vào vách ngang trên tay khi khóa. |
| Vật liệu | Móc và thân tay bằng 7075. Vành, cóc, chốt trục chỉ định thép 300M VAR đã nhiệt luyện, yêu cầu chứng chỉ lô và mẫu nhiệt luyện có Rp0,2 ≥1.500 MPa. Kiểm tra lại độ phẳng, R chân răng, nứt sau nhiệt luyện và sự tiếp xúc theo bề rộng. [Dữ liệu 300M](https://www.carpentertechnology.com/alloy-finder/300m) |
| Khuỷu X15 | 12 vít đầu trụ M5×22 qua tấm 16 mm, không đệm. Cả 12 lỗ Ø4,20 trong STEP nhà sản xuất sâu 8,738 mm phần trụ. Độ vào danh nghĩa 6 mm, hở đáy khoan 2,738 mm. Hai lỗ xuyên gờ phía trên mở cho đầu vít. Kiểm bằng bao Ø9,5 dài 50 mm từ ngoài. Đo phần ren đủ hình trên động cơ thực trước lắp. |
| Encoder tay | Vòng MRA115 dùng 8 lỗ mồi Ø2,05 trên PCD 97; hai vòng MRA080 dùng 8 lỗ mồi Ø2,05 trên PCD 61,5. Khe đọc CAD danh nghĩa 0,20 mm ở cả ba trục. Đo độ đảo và khe thực trong suốt vòng quay khi lắp. |

## Bắt tải và nhả tải

- Đủ 12 vị trí từ −50° đến +5° chặn trước khi mở thêm 0,5°. Khoảng hở vành–tay tối thiểu 1,00 mm trên phép quét từng độ từ −90° đến +20°. Sau khi dỡ tải, đường nhả lấy mẫu cần khép ngón thêm 8,73°, cuộn đẩy đi 2,50 mm, cóc nâng 21,16° và vượt đỉnh răng 1,43 mm. Nhu cầu lực riêng để thắng lò xo đạt 1,82 N. Cần đo lực nhả với cuộn nóng, ma sát, dây và dung sai lắp.
- Tại 15 tổ hợp gập cổ tay −25/0/+25° và nghiêng −30/−15/0/+10/+20°, kiểm bốn vị trí ngón −90/−50/0/+20° với vành mới, cóc ở trạng thái ngậm và phần tay quanh lẫy. Phép giao khối với gimbal, cụm gập và cẳng tay không phát hiện lấn quá 0,01 mm³. Kiểm riêng đường nâng cóc với thân tay. Các mẫu này giới hạn kết luận hình học.
- Vệt tỳ nông dài 30 hoặc 60 mm, rộng 1 hoặc 4 mm; mô hình móc giữ cứng vùng bích dẫn động theo phương pháp của dự án. Với rãnh then mới, trường hợp vệt 1 mm nặng nhất cho 253,22/255,14 MPa trên hai lưới 1,9/1,5 mm; vệt 4 mm cho 247,03/247,02 MPa. Dự trữ so với ngưỡng 260 MPa còn 4,86 MPa trên lưới cuối. Thành phần chuyển vị tối đa 1,054 mm. Chạm đúng góc bo hoặc chỉ một điểm chưa thuộc các vệt tính. [36 ca móc](2026-12-05-khoa-moc-bat-nong.csv)

## Đường truyền lực khóa

Lực pháp tuyến trên một sườn khoảng 4,66 kN. Mô hình ứng suất phẳng theo biên dạng CAD, cố định vùng dưới R27,5 và chia tải đều theo 23 mm mặt ăn. Áp suất danh nghĩa khoảng 96 MPa. Trên 12 răng, ứng suất von Mises lớn nhất tại tâm phần tử gần chân răng lần lượt 688, 735, 766 và 799 MPa khi giảm kích thước lưới 0,15 → 0,10 → 0,07 → 0,05 mm. Giá trị cuối cao hơn 4,3% so với lưới trước; đỉnh thật vẫn phụ thuộc độ mịn và sai lệch đường tiếp xúc. Tỷ số 1.500/799 = 1,88 chỉ áp dụng khi chia tải đều theo chiều rộng. [48 ca chân răng](2026-12-05-khoa-moc-chan-rang.csv)

Mô hình 3D của cóc dùng tiếp xúc chỉ chịu nén tại chốt và gót, trục chốt cứng, không ma sát. Tải mặt răng đặt vào đúng khoảng chồng 23 mm. Trên các lưới 2,0/1,4/1,0 mm, phản lực gót lần lượt 6,80/6,71/6,71 kN; ứng suất lớn nhất tại tâm phần tử 357/400/422 MPa. Chuyển lực qua chốt bằng cân bằng tĩnh cho cận sàng lọc 12,49 kN khi ép phản lực gót về mép gần trục nhất. Mô hình dầm chốt Ø12 tựa đơn cách 35 mm, gom tải vào giữa, cho 644 MPa uốn; tổ hợp với ứng suất cắt cho 657 MPa. Lỗ chốt chẻ nằm ngoài đoạn tựa. Ở vị trí bắt, phản lực hướng kính trên đầu ra AK60-39 có thể tới khoảng 6,2 kN trong ca đặt tải phẳng xét ở đây; cần đối chiếu giới hạn tải hướng kính và mômen lật của **cụm đầu ra**.

Hai then cách nhau 31° ở bán kính 24,25 mm. Phân lực phẳng lên hai then có cùng độ cứng nhận cả lực và mômen của sườn răng. Ca nặng nhất ở đầu cung cho lực dọc rãnh khoảng 5,07 kN, áp suất chiếu ở đầu then khoảng 169 MPa (4 × 7,5 mm); thành bên tối đa khoảng 83 MPa (5,5 × 7,5 mm). Mô hình bỏ qua ma sát và giả định hai then đã tỳ. Sai số khe, ứng suất đỉnh ở đầu rãnh, tải bẩy hai vít đầu chìm do tâm răng cách mặt móc 12,5 mm, mỏi và mài mòn cần được kiểm trên mối ghép thật. Ren danh nghĩa và đường kính lỗ khoan không xác nhận lực siết, lực nhổ hoặc độ bền mỏi.
