# Hướng dẫn chấm lời giải thích (mục 8.4 của đề xuất)

Cần **hai người chấm độc lập**. Người thứ nhất chấm `cham_giai_thich_A.xlsx`, người thứ hai chấm `cham_giai_thich_B.xlsx`. Hai file có cùng 30 dòng theo cùng thứ tự. Mỗi người mất khoảng 20–30 phút.

## Mỗi dòng là gì

Mỗi dòng là một sản phẩm hệ thống E gợi ý cho một người dùng, kèm lời giải thích. Cột cần đọc:

| Cột | Nội dung |
| --- | --- |
| `khia_canh` | Khía cạnh hệ thống dùng để giải thích (fit, battery, protection…) |
| `cau_cua_nguoi_dung` | Một câu người dùng này từng viết, mà hệ thống cho là nói về khía cạnh đó |
| `cau_bang_chung_san_pham` | Câu trích từ review của người mua khác về sản phẩm được gợi ý |
| `loi_giai_thich` | Lời giải thích hiển thị cho người dùng (chỉ để tham khảo, câu trích ở đây có thể bị cắt ngắn) |

Bảng nghĩa của khía cạnh:

| Mã | Nghĩa |
| --- | --- |
| battery | Pin, sạc |
| camera | Camera, ảnh, ống kính |
| display | Màn hình |
| performance | Tốc độ, hiệu năng |
| price | Giá, đáng tiền |
| design | Thiết kế, màu, kích thước, cầm nắm |
| durability | Độ bền, chất lượng làm |
| fit | Vừa vặn, tương thích |
| install | Lắp đặt, dán, bọt khí |
| protection | Bảo vệ khi rơi, va chạm, trầy |
| grip | Độ bám, nam châm, giữ chặt |

## Hai cột cần điền

Bấm vào ô, chọn **1** hoặc **0** trong danh sách thả xuống.

**`bang_chung_dung`**: câu bằng chứng của sản phẩm có thật sự **khen đúng khía cạnh đó** không?
- 1: câu khen đúng khía cạnh. Ví dụ, khía cạnh `battery` với câu "Charges my phone twice on a single charge".
- 0 trong bốn trường hợp:
  - câu nói về khía cạnh khác. Ví dụ `display` với câu "The screen protector was easy to apply": câu này nói về việc dán, tức `install`.
  - câu chê. Ví dụ `fit` với câu "Doesn't fit my S22 at all".
  - câu trung tính, chỉ mô tả mà không khen. Ví dụ `battery` với câu "This charger supports 15W charging".
  - câu không nói gì về sản phẩm.

**`dung_so_thich`**: câu của người dùng có cho thấy họ **thật sự quan tâm tới khía cạnh đó** không?
- 1: câu nói về khía cạnh đó, **khen hay chê đều được**. Người hay chê pin vẫn là người quan tâm pin. Ví dụ, `fit` với câu "It fits perfectly even with a pop socket".
- 0: hệ thống hiểu sai, tức câu không thật sự nói về khía cạnh đó. Ví dụ, `fit` với câu "There are 3 ports at the top": chữ "port" làm hệ thống nghĩ tới tương thích, nhưng câu chỉ đang mô tả sản phẩm.

Hai tiêu chí chấm riêng nhau. Một dòng có thể đúng tiêu chí này mà sai tiêu chí kia.

## Quy tắc

1. **Chấm độc lập.** Không bàn với người kia và không xem file của người kia cho đến khi cả hai chấm xong.
2. **Chấm đủ 30 dòng, cả hai cột.** Không chắc thì vẫn chọn 0 hoặc 1, rồi ghi lý do vào cột `ghi_chu`.
3. **Chỉ dựa vào câu được trích.** Không đoán thêm từ ngữ cảnh ngoài câu.
4. **Không sửa file.** Không sửa cột khác, không sắp xếp lại dòng, không đổi tên file.
5. **Lưu đúng định dạng.** Lưu lại bằng định dạng `.xlsx`. Nếu chấm trên Google Sheets thì tải về bằng *File → Download → Microsoft Excel (.xlsx)* và giữ nguyên tên file.

## Sau khi chấm

Chép hai file đã chấm đè vào thư mục `gold/giai_thich/`, rồi chạy:

```
python scripts/13_explanations.py score gold/giai_thich
```

Lệnh này in ra tỷ lệ đúng theo từng tiêu chí, tỷ lệ đúng cả hai tiêu chí và kappa giữa hai người. Mục tiêu trong đề xuất là ≥ 70% lời giải thích đúng cả hai tiêu chí.

## Tập test 2 (R09)

Bộ 60 lời giải thích của E-new trên test 2 nằm ở `gold/giai_thich/test2/`: `cham_giai_thich_A.xlsx` (giao cho Linh, Claude chấm thay ngày 25/12/2026) và `cham_giai_thich_B.xlsx` (Dương). Hai file tạo bằng:

```
python scripts/13_explanations.py make results/thi_nghiem_2/tn2_test/cham_loi_giai_thich_test2.csv gold/giai_thich/test2
```

Quy tắc chấm như trên (60 dòng thay vì 30). Chấm xong, chép hai file đã chấm đè vào `gold/giai_thich/test2/` rồi chạy:

```
python scripts/13_explanations.py score gold/giai_thich/test2
```

Kết quả ghi vào mục 5.8.7 của báo cáo.
