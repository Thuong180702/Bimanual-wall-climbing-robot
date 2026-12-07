# Xác minh mômen vai và tải một móc 3g

Robot CAD 112,9001 kg, 03/12/2026. Hai nghi vấn có nguyên nhân khác nhau. Ở vai, phép quét cũ tính đúng mômen với giả thiết điểm treo của nó, nhưng có tính cả những tư thế ngoài miền leo. Ở móc, chuyển vị trí thanh bám về đầu môi móc làm đổi kết quả đạt thành vượt giới hạn ngay cả khi giữ nguyên lực và kích thước lưới.

## Vai dạng

Đỉnh mômen dùng trong dự án là 450 N·m và mômen định mức trong cấu hình là 145 N·m. Nhà sản xuất xác định số 450 trong mã động cơ là mômen đỉnh. [Thông tin RMD-X15-P20-450](https://www.myactuator.com/x15-450-details)

Tái lập hai lượt 25.000 tư thế, cùng hạt giống 0, hai chân gập theo cấu hình dự án. Với một tay treo, tính mômen trọng lực của phần cơ thể phía đối diện khớp đang xét. Tại từng tư thế cho cực đại lấy mẫu, kiểm lại bằng đạo hàm thế năng khi quay khớp ±0,00001 rad và tịnh tiến đế để điểm tựa đứng yên. Hai phép tính khớp trong 0,0001 N·m.

| Điểm tựa và miền khảo sát | Vai trái (N·m) | Vai phải (N·m) |
|---|---:|---:|
| Trọng tâm cụm móc như phép tính cũ, toàn hộp góc | 453,14 | 451,16 |
| Điểm trên môi móc ứng với thanh tựa sát lòng, cùng các mẫu toàn hộp góc | 443,28 | 454,88 |
| Trọng tâm cụm móc, các mẫu trong miền leo | 309,51 | 302,78 |
| Điểm trên môi móc, cùng các mẫu trong miền leo | 325,97 | 329,38 |

Tư thế tạo ra hai số cũ có góc gập vai bên chịu tải lần lượt +8,6° và +26,2°. Miền leo quy định góc này từ −170° đến −70°. Hai số cũ do đó không đại diện cho chế độ leo đã định. Việc chỉ đổi điểm tựa làm đổi cả cực đại và tư thế tạo ra nó.

Đã kiểm thêm trường hợp thanh Ø30 tựa cả vào lưng và môi móc, hai mặt chịu nén, trục thanh nằm ngang và ngón tay ở nấc khóa −30°. Đường tác dụng của hợp lực pháp tuyến đi qua tâm thanh. Tối ưu cục bộ từ nhiều tư thế đầu cho tới 468,47 N·m trên vai phải ở toàn hộp góc và 333,91 N·m khi giới hạn các góc ở miền leo. Khi đặt các nghiệm toàn hộp góc trên 450 N·m tìm được bằng phép tối ưu này lên thanh trước ở cao độ 1,45 m, mô hình phát hiện va tường ở cả hai chiều đặt trục thanh. Các nghiệm đó không phải bằng chứng robot thực hiện được một ca leo quá tải. Phép tìm kiếm hữu hạn cũng chưa chứng minh một cận trên cho tất cả quỹ đạo.

**Kết luận về vai.** Có tổ hợp góc đòi mômen vượt đỉnh trong bài toán động học. Chưa xác nhận một lỗi quá mômen đỉnh ở tư thế leo hợp lệ về góc, tiếp xúc và va chạm. Nếu yêu cầu giữ tải liên tục thì cần thời gian treo, dòng và nhiệt thực tế để đối chiếu định mức. [Các tư thế và kết quả số](2026-12-03-tu-the-vai.json)

## Thân móc hứng tải

Dùng đúng STEP móc M77-L trong danh mục, trục thanh song song trục y và đường kính 30 mm. Đã kiểm trực tiếp khối trụ thanh ở hai vị trí trên STEP, đều có khe nhỏ nhất bằng 0 và thể tích giao bằng 0. Vị trí sát lòng có tâm thanh x = −21 mm, z = −180 mm, tiếp xúc với môi ở z = −195 mm. Vị trí gần đầu môi dịch ra ngoài 14 mm, x = −35 mm. Mặt tựa được chia vùng trước khi tạo lưới để lực luôn đặt đúng mặt ngoài.

Ca tải tương đương tĩnh dùng 113 × 9,81 × 3 = 3.325,59 N theo pháp tuyến nén của môi. Giữ cùng vùng gá moay-ơ như ca dự án. Tính đàn hồi tuyến tính trên STEP với tứ diện bậc hai ở bước tối đa 5, 3, 2 và 1,5 mm. Dải áp lực đều rộng 4 mm giả định đại diện tiếp xúc. Lặp lại với dải 1 mm ở hai lưới cuối để kiểm độ nhạy. Đây là phép kiểm uốn thân móc. Quy luật áp suất thực, va đập theo thời gian, tải chia qua lẫy và độ bền tiếp xúc cục bộ cần dữ liệu lắp hoặc thử thật.

| Cách tựa của thanh | Bề rộng chịu tải theo trục thanh | Ứng suất đánh giá ở lưới 1,5 mm, dải 4 mm | Cùng lưới, dải 1 mm |
|---|---:|---:|---:|
| Sát lòng | 60 mm | 184,8 MPa | 184,3 MPa |
| Sát lòng, lệch về một trong hai nửa | 30 mm | 209,4–224,7 MPa | 207,2–224,5 MPa |
| Gần đầu môi | 60 mm | 314,8 MPa | 314,3 MPa |
| Gần đầu môi, lệch về một trong hai nửa | 30 mm | 329,3–338,6 MPa | 327,4–339,1 MPa |

Dùng cùng tiêu chí ứng suất 260 MPa của dự án, hệ số 1,4, phân vị von Mises 99,5% có trọng số thể tích sau khi loại vùng 4 mm quanh ngàm và dải lực. Mỗi trường hợp ở lưới cuối đều đạt cùng kết luận với lưới 2 mm. Với dải 4 mm, chênh lệch ứng suất giữa hai lưới này dưới 1,4% ở cả sáu trường hợp. Các giá trị cũ 235–267 MPa bị ảnh hưởng bởi việc chọn nút và không chỉ ra thanh đang tựa ở đâu.

**Kết luận về móc.** Thân móc đạt ở trường hợp bắt sát lòng đã kiểm. Nếu có thể nhận đủ tải 3g khi còn bắt nông gần đầu môi, đó là một ca không đạt của thiết kế hiện tại. Khoảng dịch 14 mm là hai vị trí kiểm chứng, không phải giới hạn hành trình cho phép. Cần bảo đảm điều kiện ngồi hết lòng trước khi nhận tải hoặc xử lý ca bắt nông trước khi phát hành cụm. Phép tính này chưa xác nhận toàn bộ lẫy, chốt và vít chịu được 3g. [Số liệu đủ 36 phép tính](2026-12-03-moc-tiep-xuc.csv)
