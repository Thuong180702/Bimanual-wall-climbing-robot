# Gá khoang nguồn và dầm neo trên thân

Cập nhật 05/12/2026.

## Giữ và tháo pin

Khay dưới chịu trọng lượng, thành bên giữ ngang, gờ sau cao 12 mm chặn tuột và thanh ngang có hai vít M4 giữ pin khi robot đảo tư thế. Khay bắt chung bốn lỗ M4 trên hai gân sau ở cao độ 300 và 350 mm. Đấu/cắt điện theo quy trình cô lập năng lượng của hệ thống trước khi tháo. Sau khi ngắt các đầu nối, tháo hai vít giữ thanh ngang, kéo thanh về sau, nâng pin **20 mm**, rồi kéo ra sau **150 mm**. Đã nâng cả khay lẫn pin 10 mm để tránh cánh tay ở góc gập vai −170° đồng thời dạng +180°. Khay và ray lưng là mặt dẫn hướng, cho phép tiếp xúc.

Mặt gá ngoài trên vỏ pin là tấm nhôm EN AW-6061 dày 8 mm, hàn với **vỏ rỗng trước khi lắp cell**. Bốn lỗ ren M6 sâu 6 mm cho đế Class T có bước 158,8 × 33,5 mm. Chiều ăn ren cho phép của vít là 5 mm. Cặp vít của ray pin cũng chỉ đi vào tấm ngoài. Bích vỏ nhận mối hàn cùng hệ hợp kim hàn được. Kiểm độ kín, biến dạng sau hàn và dung sai vỏ thực. [Bản vẽ Blue Sea 5007100](https://d2pyqm2yd3fw2i.cloudfront.net/files/resources/dimensioned_drawing/5007100.pdf)

## Khay dưới, tầng cầu chì và khoảng đưa dụng cụ

| Thiết bị | Giao diện trong CAD |
|---|---|
| GX12BA | Hai lỗ M5 chéo, bước 44,5 × 44,5 mm. Khoảng cách hai cực M10 là 84,6 mm. [Bản vẽ Sensata, trang 3](https://www.sensata.com/sites/default/files/a/sensata-gigavac-gx12-series-open-contactors-datasheet.pdf) |
| Shunt 8255 | Hai lỗ gá theo chiều ngang, bước 32 mm. Hai cực M10 cách nhau 38 mm. Bản vẽ không ghi đường kính lỗ gá, kiểm vít M4 trên mẫu mua. [Bản vẽ Blue Sea](https://d2pyqm2yd3fw2i.cloudfront.net/files/resources/dimensioned_drawing/8255.jpg) |
| Bốn đế 04980900S | Mỗi đế bắt hai vít M3, tâm danh nghĩa chéo 40,89 × 15,24 mm. Hãng xác nhận kiểu đế S dùng M3; kích thước tâm lấy từ bản vẽ đế cùng dòng 04980900ZXT, cần đối chiếu mẫu S trước gia công hàng loạt. [Thông số Littelfuse](https://www.littelfuse.com/assetdocs/midi-498-datasheet?assetguid=5a3ddf39-419e-44c6-91bf-270e6a6d560b) · [Bản vẽ đế ZXT](https://www.aeroelectric.com/Mfgr_Data/Fuses_and_Current_Limiters/Littlefuse/0498-MIDIFuseholder.pdf) |
| Ba đế USCC1I | Hai đế trên ray TH35-7,5 dài 66 mm, một đế trên ray 48 mm ngoài vỏ pin. Mỗi nhóm có hai chặn Phoenix Contact 3022276. [Mersen](https://www.mersen.com/en/products/ultrasafe-uscc-class-cc-fuse-holders/uscc1i) · [Phoenix Contact](https://www.phoenixcontact.com/en-pc/products/end-clamp-clipfix-35-5-3022276) |

Nắp có bốn vít bên. Tầng MIDI có bốn trụ liền với tầng, bắt từ mặt dưới bằng vít chìm M4. Để tiếp cận shunt, cần tháo nắp, ngắt dây của tầng MIDI và tháo tầng này. Với đường lấy pin đã nêu, khoảng hở danh nghĩa tới khay nguồn là 3 mm, tới nắp 6,3 mm, tới shunt/contactor 8 mm. Hình các thiết bị mua trong STEP là bao lắp đặt. Đường cáp công suất, vòng uốn, gá chống kéo và đầu nối pack còn cần bản vẽ bó dây theo mã cáp/cos thực. Bảng phần cứng ghi chiều sâu ren cho các vị trí chọn chiều dài vít theo chi tiết mua. [Bảng phần cứng](2026-12-04-power-bay-hardware.csv) · [Bản lắp STEP](../../cad/STEP/real/power_bay_review.step)

## Dầm neo

Hai tai khung có thêm gân ngoài dày 5 mm xuống gốc tai. Mỗi bên giữ dầm bằng một vít vai M16×2 với đoạn trơn Ø16 dài 11 mm và một chốt định hướng Ø5×18. Tâm chốt cách trục vít 13 mm; đầu vít che một phần đầu chốt. Ren vít được biểu diễn bằng trụ theo đường kính chân ren. Chốt trơn, lắp ép vào dầm và trượt trong tai. Chưa xác lập lực siết/khóa ren bằng thử nghiệm cụm lắp.

Phân tích đàn hồi dùng tải 3.531,6 N, biểu diễn 120 kg ở 3g. Ca nặng nhất của khung có thành phần ngang bằng nửa tải tác dụng trọn lên một khung và một nửa thành phần đứng. Chỉ tiêu là 1,4 × phân vị 99,5% ứng suất von Mises theo thể tích, có loại vùng hạn chế sát tải/ngàm, cùng định nghĩa của lần kiểm trước. Đỉnh cục bộ trong miền đánh giá được báo riêng.

| Đối tượng và giả thiết | Chỉ tiêu lưới 4 / 3 mm (MPa) | Đỉnh cục bộ lưới 4 / 3 mm (MPa) |
|---|---:|---:|
| Dầm, trường hợp nghiêng về sau lớn nhất | 16,44 / 17,44 | 18,54 / 19,58 |
| Khung, chân và mặt lỗ vít trên/sau giữ cứng, nghiêng ngang | 80,30 / 81,73 | 249,46 / 244,43 |
| Khung, chân giữ cứng, lò xo tuyến tính đẳng hướng 10 kN/mm trên mỗi mặt lỗ vít trên/sau | 83,91 / 86,82 | 229,92 / 206,79 |
| Khung, chỉ chân giữ cứng, nghiêng ngang | 965,84 / 974,73 | 1.522,34 / 1.372,51 |

Độ cứng 10 kN/mm là giả thiết khảo sát. Sự khác nhau giữa các điều kiện gá cho thấy khung cần đủ liên kết trên/sau để nhận tải ngang. Còn phải xác nhận độ cứng lắp thực, chịu tải của ren/chốt, dung sai và thử tải robot trên gá độc lập trước khi công nhận khả năng hãm rơi. [Công cụ FEM](../../cad/tools/check_real_anchor.py)

## Rơ-le và các cơ cấu điều khiển

Pilz PNOZ X5 774326, 12 VDC, 210 g, dùng bao lắp 121 × 87 × 22,5 mm. Rơ-le kẹp trên ray TH35-7,5 dài 34,5 mm theo phương đứng. Hai chặn 3022276 giữ hai đầu. Hộp riêng 154 × 112 × 39 mm bắt lưng bằng bốn vít M4; chuyển cặp switch Ethernet 23 mm theo phương ngang để nhường chỗ. Vỏ có lỗ riêng cho hai đầu siết cáp M16, nắp bốn vít kèm vòng đệm kín và rãnh gioăng vòng EPDM Ø1,5 mm. Hướng dẫn Pilz yêu cầu tủ ít nhất IP54. Thiết kế vỏ, đầu siết và gioăng cần kiểm độ kín sau lắp, kiểm nhiệt, tháo đầu dây và thử rung trước vận hành. [Pilz 774326](https://www.pilz.com/en-INT/eshop/product/774326) · [Hướng dẫn lắp PNOZ X5](https://cdn.logic-control.com/docs/pilz-safety/Manuals/PNOZ_X5_Operat_Manual_19486-EN-10.pdf)

Mặt sau nắp nguồn lùi 30 mm và có hai lỗ Ø22,5 mm, cách nhau 58 mm. Nút đỏ trên là XB5AS542 kèm khối NC thứ hai ZBE102, nút dưới XB5AA31 dùng reset thủ công. Nút khởi động nguồn cũ giữ ở lưng thân. Để tháo nắp, cô lập điện và tách đầu nối dây nút trước khi kéo nắp về sau. Bao tiếp điểm nút dừng dành 65 mm sau mặt trong, 43 × 43 mm theo hai phương còn lại. Cần đối chiếu vật tư nhận thực tế, tuyến dây đầu nối tháo được và khả năng nhấn nút trong tư thế làm việc trên giá. [Schneider XB5AS542](https://www.se.com/ww/en/product/XB5AS542/) · [Schneider XB5AA31](https://www.se.com/ww/en/product/XB5AA31/)

Kiểm tra dịch vụ trên hình lắp đã xuất gồm kéo nắp ra sau 250 mm (bước 5 mm); nâng tầng MIDI 12 mm (bước 2 mm), sau đó kéo ra sau 235 mm (bước 5 mm); kéo thanh giữ pin ra sau 120 mm (bước 2 mm). Không có giao thể tích trên 0,1 mm³ ở các mẫu này. Khi đã tháo nắp và tầng, một hình trụ dụng cụ Ø26 × 120 mm có đường tiếp cận thẳng đứng cả bốn cực M10 của shunt và contactor. Phép kiểm này bao gồm các thiết bị còn lắp. Khả năng quay cần siết với dây cos thật còn cần thử mẫu. Bản STEP khoang có 67 chi tiết/bao lắp. [Công cụ kiểm khoang](../../cad/tools/check_real_power_bay.py)
