# Dòng điện, khoang nguồn và BOM điện của robot

Tiến độ 04/12 và các lỗi dây tay mới xác minh nằm trong [bản rà soát điện–cơ khí](2026-12-04-dien-va-quyet-dinh-co-khi.md).

Cấu hình mô phỏng sau khi tách contactor GX12BA và cụm phân phối có khối lượng **113,7501 kg**, tăng 0,85 kg. Khối lượng cụm phân phối 0,35 kg vẫn là dự trù. Đã cập nhật hai tư thế STEP đứng/treo, khối lượng, quán tính, hình va chạm ngoài thân và tư thế treo ban đầu. Hồ sơ này dùng để mua linh kiện thử và xin báo giá. Báo giá trọn bộ, gia công khay và sản xuất bo còn phụ thuộc các điều kiện dưới đây. [BOM điện và cơ khí](../bom/real_robot_bom.xlsx) · [STEP khoang nguồn](../../cad/STEP/real/power_bay_review.step)

## Dòng ở bus pin

| Ca kiểm | Kết quả | Cách sử dụng |
|---|---:|---|
| Treo hai tay, 43,2 V | 7,7 A, 332 W | 153 W tổn hao đồng theo mô hình và 179 W tải phụ quy về pin. Khoảng 125 phút với giả định dùng được 691 Wh. |
| Một tay trái/phải, toàn bộ khớp cùng một tư thế, bus đã chịu tải 36 V | Cực đại mẫu 74,9 / 75,8 A | 25.000 tư thế cho mỗi tay, lấy mẫu miền leo; lần lượt 19.620 / 19.721 tư thế thỏa mô-men đỉnh mô hình ở mọi khớp. Chưa lọc va chạm mọi tư thế, chưa khảo sát toàn miền liên tục. |
| Cộng cực đại tĩnh riêng của từng khớp trên một tay, bus 36 V | Tương đương 92,4 A riêng tổn hao đồng; 97,4 A khi cộng tải phụ | Minh họa ảnh hưởng các cực đại xảy ra khác tư thế; loại các khớp ngoài tay đang xét. Hai dòng này không phải định mức dây nhánh tay. |
| Tải 12 V | 83,2 W / 6,93 A dự toán | Gồm Jetson/carrier 40 W, ba lidar mỗi chiếc 9 W, hai switch tổng 2,2 W, IMU 2 W, hai bo chính tổng 4 W và cuộn GX12 8 W. DC-DC 12 V/8,3 A còn khoảng 1,37 A theo định mức danh nghĩa; phải đo lúc khởi động và khi khoang nóng. |

Mô hình dùng lực khớp RMS trong 0,5 s cuối của ca treo hai tay dài 2 s, với đệm móc của mô hình huấn luyện. Phép tính một tay lấy lực trọng trường theo đường từ tâm khối tới điểm tựa ở lòng móc; tính công ảo qua Jacobian của toàn thân và điểm tựa, trên cùng một tư thế cho mọi khớp. Chân thu, khớp ngón giữ ở −30°. Khi kiểm tư thế treo hai tay ổn định, thân dịch 0,03 mm sau 2 s, lực đệm 664/809 N và chân cách vật cản 93 mm. Ở bài treo tự do số 4, góc khởi tạo cũ −11,1° làm thân trôi 61 mm trong giây đầu. Đã cân lại tư thế lúc bắt đầu quanh thanh tới −12,85°, còn 0,52 mm ở cùng phép thử. Cả 18 bài gốc và đối xứng qua kiểm tra hiện hành. Đây là số mô phỏng. [Công cụ tính lại](../../cad/tools/power_budget.py)

CubeMars công bố AK80-64 có Km = 0,29 Nm/√W và tỷ số truyền 64:1. Hệ số truyền mô-men hiệu dụng giả định là 0,75, cho Km quy ra đầu khớp 13,92 Nm/√W. Ở khoảng 78–82 Nm, kết quả là 32–34 W đồng tại hai trường hợp biên của cẳng tay. Nếu hệ số thực là 0,65–0,85 thì riêng ở 82 Nm kết quả dao động khoảng 27–46 W. Với các họ động cơ khác, bảng tính vẫn có giả định về tổn hao ở mô-men định mức. Số 19 A peak trên bảng AK80-64 không được cộng trực tiếp vào dòng pin. [CubeMars AK80-64](https://www.cubemars.com/goods.php?id=1143)

**Định mức pack, BMS và cầu chì còn mở.** Các ca trên chưa gồm công tăng tốc, tổn hao nghịch lưu theo tải, toàn bộ pha chuyển tay hay xung khi dừng. Ví dụ thêm 1 kW công cơ ở 36 V với giả định hiệu suất truyền 85% sẽ tăng khoảng 32,7 A trong pha đó. 36 V trong bảng là điện áp đầu cực đang mang tải. Với DCIR điển hình 12,8 mΩ/cell tại 50% SOC, phép ghép lý tưởng 12S4P cho 38,4 mΩ của cell; riêng 100 A đã sụt khoảng 3,84 V, chưa kể BMS, dây và giắc. Không dùng DCIR điển hình này để chốt dòng ngắn mạch lớn nhất. [Molicel P50B](https://www.molicel.com/wp-content/uploads/4.TR%E7%B0%A1%E6%98%93%E8%A6%8F%E6%A0%BC_INR21700P50B_1.1_Product-Data-Sheet-of-INR-21700-P50B-80122.pdf)

## Phân phối và bảo vệ

| Đường điện | Điểm đấu hoặc điều kiện thiết kế |
|---|---|
| Pack → cầu chì chính → điểm chia | Nhánh điện tử lấy nguồn qua bảo vệ riêng ở trước contactor. Cổng sạc qua BMS và cầu chì sạc. Chọn BMS và cách đấu theo đúng bản common port hoặc separate port do hãng xác nhận. |
| Điểm chia → GX12BA → bus động cơ | Đường nạp trước mắc song song tiếp điểm chính; đo Vpack và Vbus trước khi đóng. Shunt Kelvin trên đường chung của dòng cần đo. Chopper và điện trở nằm phía driver để vẫn hấp thụ regen sau khi contactor ngắt. |
| Nạp trước | Với R = 47 Ω, 50,4 V: I ban đầu 1,07 A và công suất ban đầu 54 W. Đến 95% trong 0,5 s chỉ đúng khi tổng C ≤3,55 mF và tải tĩnh không đáng kể. Đo C thực 29 driver, kiểm năng lượng xung và quyết định đóng theo chênh áp, không dùng một bộ đếm thời gian cố định. |
| Hãm | 51 V/2,2 Ω tương ứng 23,2 A, 1,18 kW tức thời. Hạ cả robot 0,3 m cho 335 J thế năng, phần về bus tùy động tác. Nếu toàn bộ về điện trở và công suất trung bình được phép chỉ 50 W, thời gian giữa hai ca như vậy phải ít nhất 6,7 s ngay cả trong mô hình lý tưởng. Chọn KABR600 2R2 J cho bàn thử có tản nhiệt; HS50 trên robot vẫn treo mua lô. Khi pin đầy, phải đo cả đỉnh xung tại driver xa nhất. [Ohmite](https://www.ohmite.com/catalog/kabr/KABR600-2R2-J/) |
| Bảo vệ | Ứng viên chính Class T 200 A có AIC 20 kA ở 125 VDC. Hai nhánh tay và hai nhánh chân dùng BF1 58 V 125/60 A, AIC 1 kA. Chỉ chốt khi dòng sự cố khả dụng và phối hợp bảo vệ đáp ứng từng điểm. Không giả định một cầu chì tổng dòng cắt cao tự nâng dòng cắt cho từng cầu chì nhánh. [Blue Sea](https://www.bluesea.com/products/5116/) |
| Dừng khẩn | Giữ nguồn điều khiển để ghi trạng thái khi ngắt công suất động cơ. GX12BA không có tiếp điểm phụ; phương án phát hiện dính tiếp điểm, dừng khi treo và phòng tự khởi động lại chưa được kiểm chứng. Nút XB5AS542 đưa vào BOM cho mẫu thử. [Sensata](https://www.sensata.com/sites/default/files/a/sensata-gigavac-gx12-series-open-contactors-datasheet.pdf) |

## Bố trí khoang nguồn

Bo điều khiển nguồn giữ trong ngực. Contactor và vùng phân phối chuyển ra hai phía trên pack ở lưng. Vùng GX12BA 136 × 88 × 108 mm, vùng phân phối/shunt 126 × 78 × 92 mm. Khoảng cách tới thể tích quét khi nhấc pin 30 mm và kéo ra sau 150 mm lần lượt là 5 và 6 mm. Đã kiểm giao thể tích với các chi tiết khung, hai động cơ vai, cage, lidar và thiết bị trong ngực. Không thấy giao ở 18 mẫu tay từ 0 đến −170° gập vai (bước 10°, khuỷu −20°, các khớp khác theo mẫu). Chưa kiểm mọi tổ hợp góc tay, khả năng với tới nút nguồn bằng tay đeo găng, dung sai lắp, độ bền gá và khả năng siết cos M10. [Kiểm tra CAD](../../cad/tools/check_real_power_bay.py)

Hai vùng ngoài là thể tích giữ chỗ. Shunt ứng viên riêng đã 0,32 kg. Đế cầu chì tổng ứng viên 0,50 kg và cầu chì 0,14 kg cần bố trí tại pin; ngân sách khối lượng hiện tại chưa bao hết cụm đã lắp. Bao gá, ray, nắp chống chạm, cos và đường ra dây phải chốt theo đúng bộ linh kiện. Với khối lượng mô hình hiện tại, ca tĩnh tương đương một móc 3g đã lên 3.348 N; ở mức làm tròn 114 kg là 3.355 N. Ca bắt nông quá giới hạn trong báo cáo cơ khí trước vẫn chưa được xử lý. [Shunt 8255](https://www.bluesea.com/products/8255/DC_Digital_Current_Shunt_-_500A)

## Excel và phần cần xác nhận

BOM chính bổ sung 27 dòng mua hoặc thử, có số lượng, vị trí, liên kết nhà cung cấp và ghi chú. STT 41–42 đã chuyển số lượng về 0 sau khi tách thành các mã cụ thể. STT 19 chuyển sang gauge bù nhiệt nhôm mã MMF404326. Kit MTI-630-DK thay dòng mua IMU rời để có giao diện thử. Quạt J401 có dòng riêng. Tab tuyến dây liệt kê 50 đoạn đường tâm CAD, số bản trái/phải và đường kính mô hình; tab điều kiện đặt mua ghi trạng thái 11 nhóm. Tổng Excel cộng các dòng có giá, còn thiếu báo giá và chưa phải tổng chi cuối.

Cần bản trả lời nhà cung cấp đúng revision cho các driver và BMS, số đo chu kỳ chuyển tay/hạ người (áp, dòng, nhiệt, thời gian), và mẫu cơ khí để kiểm khóa, điểm tựa, vùng lắp cũng như chiều dài dây chuyển động. Chưa có schematics, PCB, BOM theo ký hiệu và dữ liệu đặt lắp cho chín bo riêng. Chưa phát hành bộ dây từ chân đến chân hoặc hồ sơ nghiệm thu dừng khẩn. Số lượng IC/linh kiện thử trong BOM chưa đủ để lắp chín bo thành phẩm.
