# Bốn phần điện và quyết định cơ khí trước gia công

**04/12/2026 · Chưa phát hành toàn robot.** Đã tái kiểm mô hình 113,7501 kg, cổ chân, lẫy, chiều dài các vòng dây tay và danh mục 81 STEP; cả 81 mã băm khớp bản dùng để báo giá. Khối lượng hoàn thiện phụ thuộc pack, bảo vệ, gá và dây thực tế.

## 1. Bo điều khiển và cảm biến

Có 5 loại bo cho 9 vị trí (điều khiển trái/phải, gauge trái/phải, encoder cổ tay trái/phải, encoder cổ chân trái/phải, phân phối nguồn). Đã tạo [sơ đồ](../../electrical/ankle-biss/ankle_biss.pdf), [PCB KiCad](../../electrical/ankle-biss/ankle_biss.kicad_pcb), [Gerber và lỗ khoan](../../electrical/ankle-biss/ankle_biss_bench_fab.zip) và [BOM linh kiện](../../electrical/ankle-biss/bench-bom.csv) cho mạch thử hai kênh cổ chân. Mỗi bo thử dùng 2 THVD1451DR và 2 trở kết thúc 120 Ω phía nhận dữ liệu. Clock có kết thúc trong đầu đọc RLS. Hai cổng 8 chân là header 2,54 mm dùng đầu dây rời ACC015; kiểm đúng chân số 1, thứ tự dây và cực nguồn trước khi gắn đầu đọc. MB022 dùng 5 V; THVD và tín hiệu host dùng 3,3 V. Hai chân nhiệt bỏ trống và cách điện riêng. [TI THVD1451, mục 6](https://www.ti.com/lit/ds/symlink/thvd1451.pdf) · [RLS MBD01, mục Electrical connections và Cable specifications](https://cdn.rls.si/documents/datasheets/MBD01.pdf)

KiCad 10.0.6 kiểm ERC, DRC, nối đủ pad và so PCB với sơ đồ đều 0 lỗi/cảnh báo được báo. Đã so số chân IC và giắc trong netlist xuất từ KiCad với bảng giao diện. Bản hai lớp 48 × 54 mm dùng trên bàn, cần host và nguồn ổn áp ngoài; chưa tích hợp MCU, CAN, nguồn từ pin hay lỗ gá cổ chân. Đo clock/data ngay tại giắc, đọc CRC và các bit báo lỗi với từng chiều dài cáp, sau đó thử lúc động cơ chuyển mạch. Bốn loại bo còn lại và hai bo cổ chân lắp trên robot vẫn chưa có hồ sơ sản xuất hoàn chỉnh.

## 2. Bộ dây

[Bảng đấu chân bo thử](../../electrical/ankle-biss/wirelist.csv) có 23 vị trí chân trên 3 giắc. Cổng host xác định theo tín hiệu; số chân MCU/host vật lý chốt theo bo thử thực dùng. Cần xác nhận giắc đối tiếp và pinout theo phiên bản động cơ mua trước khi đóng bộ dây động cơ.

Kiểm 23 tư thế trong giới hạn từng khớp của mô hình. Tại mỗi tư thế, biến đổi hai điểm kẹp theo đúng hai khâu và so khoảng cách thẳng với chiều dài đường tâm dây ở vị trí 0. [Kết quả từng đoạn và tư thế](../../electrical/arm-cable-check.csv)

| Đoạn dây tay | Dài đã vẽ | Khoảng cách thẳng lớn nhất trong mẫu | Thiếu ít nhất |
|---|---:|---:|---:|
| Nhánh vai dạng | 125,0 mm | 150,7 mm | 25,7 mm |
| Vòng xoay cẳng tay | 70,0 mm | 118,8 mm | 48,8 mm |
| Vòng cổ tay | 120,0 mm | 124,9 mm | 4,9 mm |
| Nhánh nghiêng cổ tay | 95,3 mm | 115,8 mm | 20,5 mm |
| Dây gauge qua ngón | 72,9 mm | 74,5 mm | 1,6 mm |

Năm mức thiếu là cận dưới với điểm kẹp như CAD. Chưa cộng chiều dài tránh vật cản, bán kính uốn, dung sai và bấm đầu. Ở bộ kiểm quấn dây hiện hữu, vòng vai và vòng xoay vai còn thiếu độ dư theo tiêu chí của dự án. Công cụ cũ dùng một số góc khác cấu hình hiện hành; bảng trên đã lọc giới hạn hiện hành. Cần chọn đổi điểm kẹp/tách đường công suất và tín hiệu, hoặc giảm miền vận hành rồi kiểm lại. Phương án bố trí mới phải quét cả chuyển động và kiểm tuyến có thể siết, tháo, lắp. Chưa chuyển các số ở bảng thành chiều dài cắt.

### Tải truyền thông cần đo trên hai tay

Đề xuất gói thử cho L2/R2: 4 động cơ × 2 khung × 500 Hz, 2 khung cho 3 góc encoder mỗi 2 ms, 1 khung cho hai cầu gauge và trạng thái khóa mỗi 2 ms, 1 khung điều khiển trạng thái mỗi 40 ms. Tổng 5.525 khung/s trên mỗi bus. Với giả định 135 µs/khung là 74,6%, cao hơn mức 61% cũ; nếu thời gian trung bình là 160 µs thì 88,4%. Đây là dự toán cho cách đóng gói trên. Chốt bằng bản ghi đúng loại ID, độ dài và phản hồi của cả ba hãng, kể cả retry và chậm nhất khi yêu cầu dừng. Đường cắt công suất khẩn không được phụ thuộc băng thông CAN.

## 3. Pin, cầu chì và hãm

Đã bổ sung [công cụ đọc bản ghi đồng bộ](../../electrical/power_capture.py). Dùng cột time_s, pack_v, pack_a, driver_v tại driver xa, brake_v và brake_a trên điện trở, aux12_v. Quy ước pack_a dương khi xả. Kết quả gồm dòng đỉnh hai chiều, RMS, tích phân I²t, đỉnh áp, năng lượng thực vào điện trở và khoảng cách mẫu lớn nhất. Đã thử bằng tín hiệu hằng có nghiệm giải tích, cùng trường hợp thời gian trùng và mẫu NaN. Công cụ chưa nhận bản ghi robot thật. Dòng shunt tổng không thay được phép đo dòng từng nhánh khi phối hợp cầu chì.

Giới hạn tính được nếu BMS ngừng nhận sạc: R = 2,2 Ω và 51 V cho dòng xả 23,2 A tức thời. Nếu dòng trả về là 30 A, còn 6,8 A nạp tụ ngay cả khi chopper mở liên tục. Với giả định minh họa C = 3 mF, khoảng 0,44 ms đã tăng xấp xỉ 1 V (C·ΔV/I, bỏ qua thay đổi nhỏ của dòng xả theo áp). Trễ đóng mạch, cảm kháng dây và sai số ngưỡng còn làm thay đổi kết quả. Cần đo C thực, điện áp đồng thời ở pack/bus/driver xa, dòng từng nhánh và nhiệt. Chưa duyệt HS50, BF1 dòng cắt 1 kA hoặc BMS cho lô. Bốn ca cần phân biệt là nạp trước pin đầy, đổi tay, hạ tải có BMS nhận sạc, và hãm với đường sạc bị chặn. Ca chặn sạc thử bằng nguồn/tải giả và bộ hứng độc lập trước khi dùng pack thật.

## 4. Dừng khẩn và mất nguồn

Đã tách trong thiết kế chức năng ba đường: nguồn duy trì đo/ghi nằm trước contactor có bảo vệ riêng; bus động cơ và nguồn cuộn nhả nằm sau contactor; mạch hãm đặt phía bus động cơ. Nếu cần biết vị trí lẫy sau khi cắt động cơ, phương án lấy nguồn bo gauge từ dây ngón sẽ mất tín hiệu đúng lúc cần đọc. Cấp khối đo từ nhánh duy trì có bảo vệ dây riêng; thiết kế dây phải bổ sung đường này. Cấm cấp ngược cuộn nhả từ GPIO, USB hoặc nguồn logic. Ghi số chân và mã bảo vệ vào sơ đồ nguồn sau khi chọn tiết diện dây và bo. Mất cả pin vẫn cần bộ chống rơi cơ khí độc lập.

| Tình huống thử trên giá giữ độc lập | Kết quả bắt buộc để chuyển bước |
|---|---|
| Nhấn dừng trong lúc đang nhả hoặc chuyển tay | Khóa yêu cầu nhả mới, hủy điều khiển leo, xác nhận trạng thái thực của các móc và phản ứng của bộ giữ tải. Dừng cứng có đường tác động độc lập với Jetson/CAN. |
| CPU treo, mất CAN, mất 12 V hoặc mất cả pin | Cuộn nhả mất năng lượng, bộ hứng tải độc lập giữ được robot; không coi lệnh đóng cóc là bằng chứng cóc đã vào răng. |
| Một tiếp điểm chính dính hoặc còn điện tái sinh | Phát hiện bus còn sống; ngăn tái khởi động. Phép đo điện áp cần phân biệt điện còn trên tụ với tiếp điểm dính; GX12BA hiện không có tiếp điểm phụ. |
| Nhả nút dừng, CAN hoặc điện tự trở lại | Vẫn khóa chuyển động. Chỉ cho khởi động sau reset chủ ý, lệnh chạy riêng và kiểm lại điều kiện ban đầu. |

Ở tầng nhả, CSD19534Q5A trong BOM cần kiểm mức áp cổng thực khi MCU reset và khi kích. Không dựa vào thông số điện áp ngưỡng để kết luận GPIO 3,3 V đã mở đủ MOSFET. Chốt driver cổng hoặc chọn MOSFET có đặc tính dẫn bảo đảm ở mức áp sử dụng. [TI CSD19534Q5A](https://www.ti.com/lit/ds/symlink/csd19534q5a.pdf)

Bảng trên là tiêu chí thử. Nút 1NC hiện có chưa tạo thành chuỗi an toàn đã thẩm định. Kiến trúc dừng khi treo phụ thuộc cơ cấu chống rơi do chủ thiết kế chốt. [Thông số GX12](https://www.sensata.com/sites/default/files/a/sensata-gigavac-gx12-series-open-contactors-datasheet.pdf) · [Pilz về reset dừng khẩn](https://www.pilz.com/en-GB/support/faq/standards/articles/180045)

## Phần cơ khí cần quyết định

1. **Móc.** Ca bắt nông đã hội tụ vượt 260 MPa. Quy đổi tuyến tính cùng hình học, điều kiện gá và diện tích đặt tải từ 113 lên 114 kg cho khoảng 317–342 MPa bắt nông và tối đa khoảng 227 MPa bắt sâu (lưới 1,5 mm). Đây là quy đổi từ lời giải đàn hồi đã có. Chọn sửa hình học để chịu được bắt nông, hoặc thiết kế dẫn hướng/chặn cơ khí để thanh chỉ có thể nhận toàn tải khi vào sâu. Cảm biến chỉ xác nhận trạng thái, không ngăn cú hứng thụ động. [Kết quả móc](2026-12-03-xac-minh-vai-va-moc.md)
2. **Khóa móc.** Tái lập đủ 12 vị trí ăn răng và đường nhả dỡ tải. Đã sửa nhãn lực lò xo trong phép kiểm: 0,39 N tại vị trí khóa, 1,26 N ở vị trí nhả. Lực đẩy cần lớn nhất riêng để thắng lò xo là 1,82 N tại 2,43–2,49 mm hành trình đẩy. Chỉ so với lực solenoid tại đúng vị trí lõi, điện áp và nhiệt độ. Còn thiếu thử giữ và nhả trên gá, tải từng răng, chốt và vít M4.
3. **Dây qua khớp.** Năm đoạn thiếu nêu trên. Ưu tiên đường xoay cẳng tay và vai trước khi chốt lỗ xuyên, kẹp dây hay mặt bích.
4. **Lưng, pin và chống rơi.** Chọn vị trí pack, đế cầu chì chính, gá/nắp cos và điểm neo chịu lực. Mô hình dự trù 0,35 kg cho phân phối trong khi riêng shunt ứng viên là 0,32 kg. Khoảng hở tháo pin 5–6 mm đo tới hình bao. Chưa duyệt chỗ đặt đầu siết, nắp, dây và tải điểm neo khi hứng.
5. **Dung sai khi chịu tải.** Sáu chi tiết gia cường đạt tiêu chí ứng suất ở 118 kg trong ca đã tính. Thành phần chuyển vị lớn nhất của xương cánh tay là 4,30 mm và đùi 6,28 mm. Cần đối chiếu biến dạng tương đối tại ổ, bích và vùng sát nhau; các số này không tự chứng minh xảy ra va chạm. Trước phát hành 2D còn chiều dài ăn ren vít khuỷu qua tấm dày thêm 4 mm, đường siết dưới bích, khe đọc encoder và mép mỏng hai gá lidar. [Báo cáo hội tụ](2026-12-03-gia-cuong-6-chi-tiet.md)
6. **Cổ chân và vai.** Kiểm lại cổ chân cho cận lực thanh 4.473 N và mômen tay quay 165,5 N·m khi giới hạn pitch/roll ở ±75/40 N·m đồng thời. Treo hai tay mô phỏng 2 s trôi 0,03 mm, chân hở 93 mm. Các kết quả đã có chưa xác nhận lỗi vai trong miền leo; hồ sơ nhiệt giữ một tay, dung sai đầu thanh và tải động còn mở.
