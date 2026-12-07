# Gia cường sáu chi tiết chịu tải của robot leo tường

**Bản CAD ngày 03/12/2026.** Đã giữ nguyên vị trí tâm khớp, trục truyền động và các vòng chia lỗ lắp. Sáu ca tính chi tiết dùng khối lượng thiết kế **118 kg** để kiểm cả phần tăng trọng lượng do gia cường. Đây là mức dùng để tính sáu chi tiết. Giới hạn của toàn robot còn phụ thuộc móc, truyền động và các mối ghép.

## Kích thước đã đưa vào CAD

| Cụm và mã gia công | Sửa đổi |
|---|---|
| Xương cánh tay M54-L/R | Tấm ngoài mang khuỷu dày 16 mm, thêm 7 mm dưới bích xoay, giữ vật liệu ở hai cửa khoét cũ và bố trí hai gân rộng 10 mm. Gân phía trước được cắt ngắn ở vùng quét của cẳng tay. Mặt dưới chừa bao quay R86 của động cơ khuỷu. |
| Đùi M55-L/R | Má ngoài dày 11,5 mm, hai thành hộp trước/sau dày 5 mm. Gốc gần trục hông giữ đủ tiết diện. Hốc giảm khối lượng sâu 5 mm chỉ nằm ở đoạn dưới, hai đầu R21. Mặt tựa đầu vít của moay-ơ giữ nguyên vị trí lắp cũ. |
| Tay trên M53-L/R | Giữ bản lưng 12 mm và gân bên 8 mm. Lấp cửa khoét ngang làm gián đoạn đường truyền lực từ moay-ơ đến hai gân. |
| Giá vai M52-L/R | Bán kính ngoài vành lắp 89,5 mm, thành cốc 10 mm. Vành R94 thử ban đầu chạm cụm tay trên, đã loại. |
| Chậu M70 | Giữ thành liên tục ở hai nhóm hốc mặt dưới của sàn chậu. Hai hốc tròn mặt trên sâu 4 mm thay cho 9 mm. Giữ nguyên chỗ lắp giắc, vít và rãnh chốt chịu mômen. |
| Khâu xoay hông M56-L/R | Ống bao động cơ có bán kính trong/ngoài 64,5/75 mm. Rãnh kết cấu rộng 70 mm, hai thành bên dày 10 mm. Khoét R91 cho gông roll và thêm gân trên nối với cốc. Kiểm tra tự giao của từng phương án bo giúp loại mặt bo lỗi khi trao đổi STEP. |

## Kiểm tra hội tụ và giới hạn 260 MPa

Hai phép tính dùng cùng hình học, vật liệu đàn hồi tuyến tính 7075-T6 và cùng tổng lực, tổng mômen tại từng vùng gá. Phương pháp dự án dùng phần tử khối sáu mặt tuyến tính HEX8. Phép đối chiếu độc lập dùng phần tử tứ diện bậc hai bám bề mặt STEP, lực phân bố trên bề mặt lắp. Phép tính kiểm lại cả lực và mômen của phân bố này. Ở mô hình chậu, sàn và các phần bắt vít được xem là liên kết cứng. Sáu chốt nằm tự do trong rãnh đã được tách khỏi ca tính sàn vì ca này không đặt tải hoặc ngàm lên chốt.

Ứng suất đánh giá là 1,4 lần phân vị 99,5% của ứng suất von Mises tại tâm phần tử ngoài vùng cách nút gá hoặc đặt tải 4 mm. Lưới tứ diện dùng trọng số thể tích. Chuyển vị trong bảng là thành phần chuyển vị lớn nhất theo trục. Tiêu chí hội tụ sử dụng trong lần duyệt này là biến thiên tối đa 5% cho cả ứng suất và chuyển vị giữa hai lưới tứ diện cuối. Cột lớn nhất lấy trên mọi lưới của cả hai phương pháp ở đúng bản CAD cuối. CSV đi kèm ghi kích thước lưới, số phần tử và kết quả từng lần chạy.

| Chi tiết | Bản cũ, MPa | Lớn nhất sau sửa, MPa | Lưới tứ diện cuối, MPa | Chuyển vị, mm | Hai cỡ lưới cuối, mm | Biến thiên ứng suất / chuyển vị |
|---|---:|---:|---:|---:|---|---|
| Xương cánh tay | 382 | 231,2 | 198,5 | 4,30 | 4,0 → 3,0 | 1,08% / 0,39% |
| Đùi | 349 | 199,4 | 170,0 | 6,28 | 3,0 → 2,5 | 1,39% / 0,49% |
| Tay trên | 303 | 178,0 | 169,6 | 1,85 | 4,0 → 3,0 | 3,86% / 1,13% |
| Giá vai | 294 | 209,9 | 191,2 | 1,38 | 6,0 → 4,0 | 2,80% / 1,81% |
| Chậu | 290 | 236,6 | 211,8 | 3,31 | 3,2 → 2,6 | 4,83% / 2,93% |
| Khâu xoay hông | 276 | 237,2 | 226,6 | 1,90 | 6,0 → 4,0 | 1,70% / 0,79% |

Ở 118 kg, ca một chân dùng lực đứng 3.472,74 N, lực ngang 1.041,82 và 740,85 N. Ca treo tay dùng 1.157,58 N mỗi vai cùng mômen thiết kế từng khớp. Môđun đàn hồi dùng trong cả hai bộ giải là 71,7 GPa và hệ số Poisson 0,33.

Bản cũ dùng khối lượng thiết kế 110 kg, bản gia cường được tính ở 118 kg. Cổ chân vẫn giữ giới hạn mômen đã xác nhận. Với cơ cấu móc, ca một tay hứng ba lần trọng lượng của toàn robot được tính lại riêng theo khối lượng cấu hình cuối.

**Các phương án đã loại trước khi chốt.** Xương cánh tay với tấm ngoài 16 mm nhưng chưa có lớp dưới bích từng đạt 239 MPa ở lưới khối 2 mm và lên 267 MPa ở 1,35 mm. Gân còn chạm cẳng tay khoảng 110 mm³ ở −100°. Ở đùi, làm má ngoài 17 mm cho ứng suất thấp nhưng làm tăng khoảng 0,91 kg mỗi chân so với bản cũ. Việc giữ tiết diện ngay gốc và giảm vật liệu ở phần dưới cho phép dùng má 11,5 mm. Bản lưng tay trên cũng đã thử tăng dày trước khi chọn cách lấp cửa khoét.

## Kiểm tra toàn robot sau khi cập nhật CAD

Phần vai và móc đã được [xác minh lại với điểm tựa và vùng tiếp xúc trên CAD](2026-12-03-xac-minh-vai-va-moc.md). Các trị số dưới đây ghi lại lần sàng lọc trước đó.


Mô hình cuối nặng **112,9001 kg**, gồm 3,5 kg dự trù dây và phụ kiện, tăng 3,3322 kg so với bản 109,5679 kg. Hai tay treo trong mô phỏng 2 giây, thân trôi 0,05 mm, đệm trái/phải báo 721/770 N và chân cách tường, thanh bám ít nhất 93 mm trong bài thử. Đã tạo lại tư thế treo, kiểm 29 truyền động và đồng bộ cả 18 bài mô phỏng. Cận tính lực thanh cổ chân vẫn là 4.473 N với giới hạn mômen đồng thời 75/40 N·m.

**Trục dạng vai.** Quét tĩnh 25.000 tư thế trong miền leo cho tỷ số mômen đỉnh động cơ trên mômen cần thấp nhất của các khớp tay là 1,37. Riêng vai dạng trái/phải cần 309,5/302,8 N·m trong miền này. Quét 25.000 tư thế trong toàn hộp góc khi treo cân bằng cho **453,1/451,2 N·m**, vượt đỉnh 450 N·m ở cả hai bên. Các giá trị là cực đại lấy mẫu. Khi phát hành giới hạn vận hành phải xử lý các tổ hợp góc quá tải và kiểm mômen liên tục, tải động. [Kết quả toàn hộp góc](../../urdf/real/t_box.json) · [Kết quả miền leo](../../urdf/real/t_env.json).

**Thân móc khi một tay hứng tải 3g.** Với khối lượng tính làm tròn 113 kg, lực đứng trên một móc là 3.325,59 N. Trên lưới HEX8 bước 2,00 / 1,75 / 1,35 / 1,20 / 1,10 mm, ứng suất đánh giá lần lượt là **259 / 262 / 267 / 235 / 235 MPa**. Ở bước 1,50 mm, bộ chọn vùng tiếp xúc không bắt được nút đặt lực nên ca đó không có nghiệm sử dụng. Hai lưới mịn nhất cùng cho chuyển vị 1,28 mm. Do tải được phân lên các nút ở mép tiếp xúc, các kết quả đổi phía quanh ngưỡng 260 MPa và một lưới bỏ lọt mặt tải. Cần xác nhận lại bằng mặt tiếp xúc móc–thanh bám và kiểm lẫy, chốt, vít trước khi duyệt cụm thật.

## Lắp ráp và phạm vi sử dụng

Đã rà phần giao của cẳng tay với xương cánh tay theo hành trình khuỷu −100° đến 0° và rà các cụm xoay cánh tay, dạng vai và gập vai. Ở hông phát hiện gông roll va vào khâu yaw ngay trên bản cũ tại +45°. Sau sửa đã quét 90 tổ hợp góc yaw, roll và pitch của một chân, gồm hai đầu hành trình mỗi trục. Mô hình bên phải dùng hình học phản chiếu của bên trái. Phép quét rời rạc chưa bao phủ mọi tư thế phối hợp và mọi dây, vít hoặc dụng cụ.

Đã nhập lại hai bộ lắp [đứng](../../cad/STEP/real/robot_stand.step) và [treo](../../cad/STEP/real/robot_hang.step). Mỗi bộ có 303 mục cấp đầu và 338 khối đặc. Thể tích từng mẫu mới khớp với hai chi tiết lắp trái/phải và một sàn chậu ở cả hai tư thế. Bộ STEP gia công cập nhật 11 tệp trong danh mục. Đã kiểm lại SHA-256 của toàn bộ 81 tệp. BOM giữ giá ước tính trước gia cường cho sáu dòng đã sửa.

Khi làm 2D cần hoàn tất chuỗi chiều dài vít khuỷu qua tấm ngoài tăng 4 mm, các vít dưới bích xoay, độ ăn ren, chỗ đặt đầu siết và dung sai sau lắp. Kết quả cho sàn chậu dùng giả thiết các mối ghép bắt cứng. Ca tính chưa định lượng tải từng vít, mỏi, trượt mặt ghép hoặc độ bền thực của khóa móc. Giữ phát hành gia công toàn bộ ở trạng thái chờ.

[Chuỗi kết quả từng lưới](2026-12-03-hoi-tu-luoi.csv) · [Danh mục mã STEP và SHA-256](quote-parts.csv) · [Báo cáo trước gia cường](2026-12-03-xac-minh-va-sua.md) · [Công cụ kiểm tra hội tụ trên STEP](../../cad/tools/real_convergence.py).
