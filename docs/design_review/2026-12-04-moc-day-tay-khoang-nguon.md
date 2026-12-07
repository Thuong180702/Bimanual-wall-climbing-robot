# Kiểm tra móc, dây tay, khoang nguồn và tai neo trên robot
Ngày 04/12/2026. Khối lượng mô hình hoàn chỉnh 117,22 kg. Ca tính kết cấu dùng 120 kg, gia tốc tương đương 3g và lực 3.531,6 N. Các kết quả dưới đây áp dụng cho cấu hình CAD trong [bản đứng](../../cad/STEP/real/robot_stand.step) và [bản treo](../../cad/STEP/real/robot_hang.step).

## Móc bắt nông

Thân và môi chịu lực bằng nhôm 7075, tăng chiều dày từ 8 lên 14 mm, bo R2, giữ mặt tỳ và hành trình ngón. Bản trái và phải đã cập nhật. Cả tải đặt lên một móc. Khảo sát các dải tiếp xúc rộng 1 hoặc 4 mm theo chiều sâu, dài 60 mm toàn mặt hoặc 30 mm lệch về mỗi bên. Tâm dải 1 mm nông nhất cách đầu mút 2,6 mm. Lực đặt vuông góc lên phần mặt phẳng. Mô hình đàn hồi tuyến tính giữ cứng vùng bích dẫn động.

| Kích thước lưới (mm) | Dải 1 mm, ca lớn nhất (MPa) | Dải 4 mm, ca lớn nhất (MPa) |
|---:|---:|---:|
| 2,4 | 254,22 | 248,05 |
| 1,9 | 254,25 | 246,66 |
| 1,5 | 252,89 | 248,80 |

Chỉ tiêu của dự án bằng 1,4 lần phân vị 99,5% ứng suất von Mises theo thể tích, có loại vùng sát tải và ngàm. Giữa hai lưới cuối, kết quả đổi 0,54% và 0,87%. Cả hai đều dưới 260 MPa. Dư địa trên lưới cuối ở ca nặng nhất là 7,11 MPa (2,7%). Chuyển vị thành phần lớn nhất 1,054 mm. Chạm riêng góc bo, tiếp xúc dài dưới 30 mm, ép dập cục bộ và va đập thực nằm ngoài các ca đã tính. [54 kết quả theo vị trí, tải và lưới](2026-12-04-moc-3g-hoi-tu.csv)

Kiểm tra động học khóa cho thấy cả 12 vị trí răng đều bắt trong 0,5° mở, khoảng hở vành răng với tay tối thiểu 1,00 mm. Sức chịu tải của toàn bộ cóc, chốt và vít khóa khi nhận xung lực vẫn cần được xác nhận riêng.

## Năm đoạn dây tay và các kẹp

Đã dời điểm vào/ra, dựng bảy kẹp trên mỗi tay và thêm đoạn dẫn cố định ở đầu cảm biến. Kẹp gắn với chi tiết tương ứng và di chuyển cùng chi tiết đó. Bảng là chiều dài tự do của một bên, dùng cho cả hai tay. Chừa thêm phần bấm đầu khi xác định chiều dài cắt.

| Đoạn | Chiều dài tự do (mm) | Bán kính uốn nhỏ nhất theo CAD (mm) |
|---|---:|---:|
| Nhánh dạng vai | 285 | 50,36 |
| Xoay cẳng tay | 180 | 35,68 |
| Gập cổ tay | 170 | 41,69 |
| Nghiêng cổ tay | 170 | 35,49 |
| Dây cảm biến móc | 170 | 36,12 |

221 tư thế lấy mẫu, có các tổ hợp cổ tay và ngón. Cả năm đường giữ chiều dài theo mô hình. Quét 41 điểm mỗi đường với bán kính bó dây không phát hiện lấn ngoài đầu nối chủ định quá 0,5 mm trên các vật cản đã lấy mẫu. Đã quét riêng hình kẹp với các chi tiết ở các tư thế mẫu, cùng ngưỡng 0,5 mm. Hai phép quét dùng lưới bề mặt, chưa chứng minh khoảng hở liên tục ở tất cả tổ hợp. Đầu nối gọn ở khớp nghiêng hiện dự kiến nhô 8 mm; cần đối chiếu mẫu đầu nối, bán kính uốn động của bó thật và độ bám của chân kẹp trước khi chốt chiều dài cắt. [Kết quả từng đường dây](../../electrical/arm-cable-motion.csv) · [BOM và bảng dây](../bom/real_robot_bom.xlsx)

Hai vòng dây trục chính liền kề đã tăng chiều dài dự kiến từ 195 lên 280 mm ở vai và từ 190 lên 205 mm ở trục xoay cánh tay để tránh kéo căng. Phép giao khối đặc trên CAD xác nhận hai va chạm. Khi vai gập −170° đồng thời dạng +180°, vòng vai lấn xương cánh tay 432,6 mm³ và động cơ xoay 14.694,9 mm³. Ở góc xoay +90°, vòng xoay giao khung bên trái 30,35 mm³. Giữ nguyên giới hạn khớp và để mở đường đi của hai vòng này.

## Khoang nguồn

Bản lắp phân tầng contactor GX12BA, shunt Blue Sea 8255, bốn đế MIDI 04980900S và ba đế USCC1I. Đế Class T và một USCC1I di chuyển cùng pin. Đã dời USCC1I trên pin về giữa sau khi phát hiện va cẳng tay phải. Đối chiếu vị trí mới ở 118 mẫu, khe nhỏ nhất tới các chi tiết tay đã kiểm là 32,53 mm.

Đường tháo pin gồm nâng 30 mm rồi kéo ra sau 150 mm. Bao quét chừa 4 mm với khay, 6 mm với nắp bảo vệ, 8 mm với contactor/shunt và 100 mm với dầm neo. Tiếp xúc dẫn hướng khi tháo là chủ định. Thiết bị mua đang được biểu diễn bằng bao kích thước. Lỗ bắt thực tế, ray DIN, lối đưa dụng cụ siết đầu cốt M10 và khoảng uốn cáp công suất còn phải chốt trước khi phát bản gia công khay. [Bản lắp riêng khoang nguồn](../../cad/STEP/real/power_bay_review.step)

## Tai neo trên thân

Dầm ngang tiết diện 30 × 38 mm có lỗ giữa Ø17 mm, truyền tải qua hai tai liền khung bên và hai vít vai M16. Tải xét theo phương đứng và hai phương lệch 30° về sau hoặc sang bên. Khi kéo ngang, ca tính dồn toàn bộ thành phần lực ngang lên một khung bên.

Trên lưới 3 mm, chỉ tiêu theo thể tích lớn nhất trên dầm là 17,53 MPa và trên khung bên là 187,63 MPa. Riêng đỉnh ứng suất cục bộ của khung khi kéo lệch ngang đạt 496,47 MPa (lưới 4 mm cho 497,04 MPa). Điều kiện giữ các liên kết trên, sau và chân khung ảnh hưởng mạnh đến kết quả. Khi chỉ giữ chân khung, chỉ tiêu theo thể tích tăng lên 979,66 MPa. Mô hình hiện lý tưởng hóa liên kết bulông. Chưa phê duyệt tai neo cho tải hãm rơi. Cần kiểm tra vùng đỉnh cùng độ cứng thực của cụm khung–bulông và thử tải cụm lắp. Phạm vi dừng ở điểm neo trên robot.

## Mô phỏng sau khi cập nhật CAD

Mô hình có 29 truyền động. Đã đối chiếu giới hạn khớp hai bên và tách tư thế treo cân bằng của bề mặt móc trần với bản mô phỏng có đệm. Ở cấu hình treo thu chân, thân trôi 0,10 mm trong 2 s và chân cách tường/thanh 92 mm. Cả 18 cảnh leo và cảnh đối xứng đạt điều kiện kiểm tra riêng của từng cảnh.

Khi giữ tĩnh trong miền tư thế leo đã lấy mẫu, ngón có tỷ số mômen đỉnh trên mômen cần thấp nhất, 1,06 lần (72/68 Nm). Xét toàn dải phối hợp khớp, vai dạng trái và phải lần lượt cần tới 456,0 và 462,7 Nm so với mômen đỉnh 450 Nm. Trong miền leo đã lấy mẫu, các giá trị tương ứng là 325,6 và 321,8 Nm. Hành trình hình học giữ nguyên; khả năng giữ đầy tải phụ thuộc tư thế.
