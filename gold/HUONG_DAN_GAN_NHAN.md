# Hướng dẫn gán nhãn tập gold Opinion Mining

Tập gold dùng để chấm bộ trích khía cạnh (mục 4.4 của đề xuất). Nhãn sai thì con số báo cáo sai, nên đọc hết trang này trước khi gán.

## 1. Ai gán gì

| File | Người gán | Số review | Thời gian ước tính |
| --- | --- | --- | --- |
| `nhan_A.xlsx` | Người A | 100 (dev 30 + test 70) | khoảng 75 phút |
| `nhan_B.xlsx` | Người B | 50 review gán chung với A | khoảng 40 phút |

- Hai người **gán độc lập**, không bàn nhau cho tới khi cả hai xong. Phần trùng giữa hai file dùng để tính Cohen's kappa.
- **Không mở `gold_reviews.csv`**, vì file đó có số sao. Cảm xúc phải dựa trên nội dung, không dựa trên số sao.
- **Không xem kết quả của máy trước khi gán.** Tập dev (30) dùng để sửa luật; tập test (70) chỉ chấm một lần sau khi chốt luật.
- Sau khi tính kappa, hai người cùng xem các ô lệch và thống nhất một nhãn cuối. Nhãn cuối ghi vào `nhan_A.xlsx`; điền cột `ghi_chu` cho ô đã sửa.

## 2. Giá trị của mỗi ô

| Ô | Nghĩa | Ví dụ cho Pin |
| --- | --- | --- |
| `+` | Khen khía cạnh này | "Battery lasts all day" |
| `-` | Chê | "Dies by noon" |
| `0` | Có nhắc nhưng không khen, không chê | "It has a 5000 mAh battery" |
| để trống | Không nhắc | |

**Không nhắc khác với trung tính.** Chỉ điền `0` khi review thật sự nói tới khía cạnh đó.

## 3. Mười một khía cạnh

| Cột | Gồm | Không gồm |
| --- | --- | --- |
| **battery** (Pin) | Thời lượng pin, tốc độ sạc, dung lượng sạc dự phòng, sạc vào hay không, nóng khi sạc | Cổng/cáp không vừa (đó là `fit`) |
| **camera** | Chất lượng ảnh, video, ống kính của chính sản phẩm (điện thoại, đèn, gimbal) | Phần khoét cho camera trên ốp (`fit`), bảo vệ camera (`protection`) |
| **display** (Màn hình) | Độ nét, độ sáng, màu màn hình, cảm ứng nhạy hay không. Với miếng dán: có làm mờ hay giảm cảm ứng không | Lắp miếng dán bị lệch, bị bọt (`install`) |
| **performance** (Hiệu năng) | Tốc độ, giật lag, ứng dụng, kết nối Bluetooth/Wi-Fi ổn định | Tốc độ sạc (`battery`) |
| **price** (Giá / Giá trị) | Giá, đáng tiền hay không, rẻ hay đắt | "Trông rẻ tiền" nói về chất lượng (`durability`) |
| **design** (Thiết kế) | Kiểu dáng, màu sắc, kích thước, trọng lượng, cảm giác cầm, đẹp hay xấu | Chắc chắn hay ọp ẹp (`durability`) |
| **durability** (Độ bền) | Chất lượng vật liệu và gia công, chắc chắn, bản thân sản phẩm có hỏng, nứt, gãy, bong không | Sản phẩm bảo vệ điện thoại tốt hay không (`protection`) |
| **fit** (Tương thích / Vừa vặn) | Vừa máy, phần khoét đúng chỗ, tương thích thiết bị, cổng, cáp, đầu nối | Giữ chặt hay tuột (`grip`) |
| **install** (Lắp đặt) | Dễ hay khó lắp, căn chỉnh, bọt khí, hướng dẫn, khay hỗ trợ dán | |
| **protection** (Bảo vệ) | Bảo vệ điện thoại hoặc màn hình khi rơi, va đập, trầy | Bản thân ốp bị nứt (`durability`) |
| **grip** (Độ bám / Giữ chắc) | Nam châm mạnh hay yếu, hút chân không, keo dính, giá giữ chắc điện thoại không, chống trơn | |

Khi phân vân giữa hai cột, đối chiếu cột "Không gồm" ở bảng trên. Ví dụ "ốp bị nứt sau một tuần" là `durability -`; "rơi mà điện thoại không sao" là `protection +`.

## 4. Quy tắc chung

1. **Chỉ gán khía cạnh của sản phẩm đang được review.**
   - "My old case was terrible" là nói về sản phẩm khác: không gán.
   - "Fits my iPhone 14 perfectly" là nói về sản phẩm này: `fit +`.
2. **Tên sản phẩm không phải khía cạnh.** "Good case", "great screen protector", "nice car mount" chỉ là khen chung: không gán gì.
3. **Khen chê chung chung thì không gán:** "Love it", "great product", "works as described", "would buy again".
4. **Không gán chuyện giao hàng, người bán, đóng gói, đổi trả.**
5. **Khía cạnh ẩn vẫn gán**, dù không có từ khóa. Ví dụ "dies by noon" là `battery -`, "my phone slid off on the first turn" là `grip -`. Đây là chỗ máy hay bỏ sót, nên đừng bỏ qua.
6. **Một khía cạnh có cả khen lẫn chê trong cùng review:** chọn ý được nhấn mạnh hơn, thường là ý sau "but". Nếu ngang nhau thật thì điền `0` và ghi chú "trái chiều".
7. **Mong muốn, so sánh với kỳ vọng:** "wish it were cheaper", "expected faster charging" tính là chê (`-`).
8. **Mỉa mai:** gán theo ý thật ("Great, broke in two days" là `durability -`).
9. **Âm thanh, độ thoải mái khi đeo, dịch vụ:** không có cột cho các nội dung này. Không gán, nhưng ghi vào cột `ghi_chu` (ví dụ "âm thanh -") để nhóm biết các khía cạnh còn thiếu.
10. **Không chắc:** chọn nhãn hợp lý nhất và ghi lý do vào `ghi_chu`.

## 5. Ví dụ đã gán

| Review | battery | design | durability | fit | install | protection | grip | Ghi chú |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| "Fits my S23 perfectly and the magnet holds well on my car vent. Looks a bit cheap though." | | | - | + | | | + | "looks cheap" là chất lượng |
| "Easy to install with the tray, no bubbles. Dropped my phone twice and the screen is fine." | | | | | + | + | | |
| "Charges fast but the cable frayed after a month. Nice color." | + | + | - | | | | | Cáp sờn là độ bền |
| "Great case! Arrived a day early." | | | | | | | | Chỉ khen chung và giao hàng |

## 6. Sau khi gán

```bash
python scripts/09_eval_gold.py gold --split dev     # chấm trên dev, dùng để sửa luật (chạy nhiều lần cũng được)
python scripts/09_eval_gold.py gold --split test    # chỉ chạy MỘT lần, sau khi chốt luật
```

Script in kappa (nếu có `nhan_B.xlsx` đã gán), P/R/F1 và ghi danh sách lỗi ra `gold/loi_<split>.csv` để phân tích lỗi.
