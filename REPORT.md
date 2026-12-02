# Day 18 · Report

Mã số: 2A202603198
Link repo: https://github.com/phonghoang30082004/K5-L2L3-Lab-Day18-TranPhamHoangPhong-2A202603198-DomainGap-Augmentation
Nơi train (GPU): Google Colab (T4 GPU)

## 1. Dữ liệu và rà nhãn

Kết quả kiểm tra nhãn bằng lệnh `python scripts/lab.py labels`:

- `test: 104 car, 27 person · so với gán sẵn: giữ nguyên 125, chỉnh 0, thêm 6, xóa 18`
- `train: 142 car, 19 person · so với gán sẵn: giữ nguyên 148, chỉnh 0, thêm 13, xóa 29`

Nhận xét về lỗi của model gán sẵn (YOLO26x) và quá trình rà nhãn:

- **Lỗi gán thừa / sai quy tắc:** Model gán sẵn hay nhận nhầm người đang đi xe đạp hoặc xe máy thành `person`, giữ lại xe buýt hoặc các vật thể quá nhỏ/mờ ở xa (< ~12×12 px). Ví dụ trong ảnh `r014.jpg` đã xóa 1 box `person` thực chất là người đi xe đạp gần bụi cây, và trong `r029.jpg` đã xóa 3 box không hợp lệ/thừa.
- **Lỗi bỏ sót:** Model gán sẵn thường bỏ sót xe đậu ở xa hoặc người/xe bị che khuất một phần phía sau vật khác. Ví dụ ở tập test đã bổ sung thêm 3 box bị sót trong `r027.jpg`, thêm 1 box trong `r021.jpg`; ở tập train đã thêm 2 box trong `r057.jpg` và thêm box trong `r058.jpg`, `r059.jpg`.
- **Trường hợp khó quyết định:** Các vật thể bị cắt ở mép khung hình hoặc nằm sát ngưỡng kích thước `12×12 px` ở phía xa. Chẳng hạn trong `r014.jpg`, phần đuôi xe trắng ở mép trái `(0, 168)–(10, 205)` px có chiều rộng 10 px nhưng chiều cao tới 37 px (diện tích 370 px², nhìn rõ bánh và thân xe) nên vẫn giữ nhãn `car`; ngược lại các đối tượng quá nhỏ hoặc khuất sâu chỉ thấy lờ mờ được loại bỏ để tránh nhiễu nhãn.
- **Mất cân bằng lớp trên tập train thật:** Sau khi rà, `real_train` có `142 car` nhưng chỉ có `19 person`, khiến lớp `person` rất dễ yếu nếu không bổ sung dữ liệu và augmentation phù hợp.

## 2. Baseline và domain gap

| Baseline | AP50 test thật | car | person | AP50 test synth |
|---|---:|---:|---:|---:|
| real_only | 52.4 | 65.3 | 39.5 | 83.2 |
| synth_only | 41.7 | 52.4 | 31.0 | 100.0 |

- **Đo domain gap:** `synth_only` đạt **100.0 AP50** trên `test_synth` nhưng tụt xuống **41.7 AP50** trên `test_real`, tương ứng **domain gap = 58.3 điểm AP50**. Đáng chú ý, `Precision` trên ảnh thật của `synth_only` khá cao (`85.5%`) nhưng `Recall` chỉ đạt `35.9%` (so với `52.7%` của `real_only`), cho thấy model bị quá khớp với ảnh simulator nên bỏ sót phần lớn vật thể thật.
- **Phân tích lỗi bỏ sót qua `results/synth_only_misses.jpg`:**
  - Trong `r028.jpg`, model nhận được chiếc bán tải trắng lớn ở gần (màu xanh lá) nhưng bỏ sót hàng loạt (màu đỏ) các xe đậu phía sau bị che khuất một phần, xe ở xa và người đi bộ ở khu vực giữa ảnh.
  - Trong `r020.jpg`, model bắt được 2 ô tô chạy gần ở trung tâm và 1 người đứng bên phải, nhưng bỏ sót dãy xe đậu nhỏ hai bên đường ở phía xa. Ngoài ra ở một số khung hình khác, model còn dự đoán nhầm vào phần nắp capo xe gắn camera ở mép dưới ảnh.
- **Khác biệt giữa ảnh thật và ảnh simulator:**
  1. *Ánh sáng, màu sắc và độ nét:* Ảnh camera hành trình thật có tương phản gắt, bóng râm tối, phản xạ kính lái và nhòe chuyển động; trong khi ảnh CARLA sắc nét, bề mặt sạch và ánh sáng đồng đều.
  2. *Mật độ và che khuất:* Ảnh thật có nhiều xe đậu san sát, chồng lấp lên nhau và các vật thể nhỏ ở xa nhiều hơn.
  3. *Bối cảnh và phân bố lớp:* `real_train` thiếu nghiêm trọng mẫu `person` (`19` mẫu), còn ảnh simulator chứa nhiều bối cảnh thời tiết (đêm, mưa, sương mù) khác với tập `test_real` chủ yếu là ban ngày.

## 3. Quá trình thử nghiệm

Các thử nghiệm được chạy tuần tự từ đơn giản đến nâng cao, thay đổi có kiểm soát để đánh giá tác động của từng yếu tố:

1. **`thu1` — Trộn ảnh thật (`real: 3` = 90 lượt) với `200` ảnh synthetic và augmentation đơn giản (`fliplr: 0.5`, `hsv_v: 0.4`, `iterations: 400`, `imgsz: 480`, `freeze: 10`):**
   - *Giả thuyết:* Lặp lại ảnh thật 3 lần kết hợp thêm 200 ảnh synthetic và lật ngang/biến thiên độ sáng sẽ tăng dữ liệu học mà vẫn giữ trọng số về phía miền thật.
   - *Kết quả:* `AP50 thật` tăng từ `52.4` lên **`54.5`** (`+2.1`), `Recall` tăng từ `52.7%` lên `58.0%`, `car` tăng lên `68.9` nhưng `person` mới nhích nhẹ lên `40.1`.
   - *Quyết định tiếp theo:* Việc lấy ngẫu nhiên 200 ảnh synthetic vẫn bao gồm ảnh ban đêm, mưa, sương mù không khớp với `test_real`, cần lọc điều kiện và thử số lượng synthetic gọn hơn.

2. **`thu2` — Chọn lọc synthetic ban ngày quang đãng (`synth.count: 100`, `night: 0`, `rain: 0`, `fog: 0`), giữ nguyên cấu hình train và augmentation đơn giản của `thu1`:**
   - *Giả thuyết:* Giảm số lượng synthetic xuống `100` nhưng loại bỏ hoàn toàn ảnh đêm, mưa, sương mù sẽ giảm nhiễu domain và nâng độ chính xác trên ảnh thật ban ngày.
   - *Kết quả:* `AP50 thật` tăng tiếp lên **`56.2`** (`+3.8` so với `real_only`, `+1.7` so với `thu1`), `car` đạt `71.0`, `Precision` đạt `77.8%`. Điều này chứng minh `100` ảnh synthetic chọn lọc sạch tốt hơn `200` ảnh không lọc. Tuy nhiên `person` vẫn thấp (`41.5`) do mất cân bằng số lượng nhãn người.
   - *Quyết định tiếp theo:* Cần bổ sung trực tiếp mẫu `person` nhỏ và kéo tông màu ảnh synthetic về gần ảnh thật bằng augmentation nâng cao offline.

3. **`thu3` — Augmentation nâng cao offline (`copies: 1`, `apply_to: "synth"`, `style: "fda"`, `paste_person: 3`), giữ các tham số còn lại như `thu2`:**
   - *Giả thuyết:* Dùng `FDA` chuyển phổ màu từ `real_train` sang ảnh synthetic và dán thêm 3 `person` cỡ nhỏ vào mỗi bản sao sẽ thu hẹp khoảng cách màu sắc và bù đắp sự thiếu hụt lớp `person`.
   - *Soi ảnh `results/thu3_augmented.jpg`:* Các người đi bộ nhỏ được dán thêm hiện rõ nét, tỷ lệ hợp lý trên mặt đường/lề đường giúp tăng đáng kể mật độ `person`. Tuy nhiên phép biến đổi `FDA` tạo ra hiện tượng quầng loang màu xanh–vàng khá rõ trên vùng trời sáng và mặt đường phẳng ở một số ảnh.
   - *Kết quả:* Mặc dù có hiện tượng loang màu nhẹ từ `FDA`, `AP50 thật` vẫn tăng lên **`57.9`** (`+5.5` so với `real_only`), trong đó riêng lớp **`person` tăng mạnh từ `41.5` lên `46.3`** (`+4.8` điểm).
   - *Quyết định tiếp theo:* Mở khóa backbone (`freeze: 0`), tăng độ phân giải để nhận diện vật nhỏ (`imgsz: 640`), tăng `iterations: 800` và bổ sung augmentation ghép ảnh trực tuyến (`mosaic`, `mixup`, `scale`).

4. **`thu4` — Kết hợp augmentation nâng cao lúc train (`mosaic: 1.0`, `mixup: 0.1`, `scale: 0.5`, giữ `fliplr: 0.5`, `hsv_v: 0.4`) cùng `imgsz: 640`, `iterations: 800`, `freeze: 0` trên bộ dữ liệu của `thu3`:**
   - *Giả thuyết:* `mosaic` và `scale` tạo nhiều bối cảnh vật nhỏ ở vị trí đa dạng, kết hợp `imgsz: 640` giúp giữ chi tiết đối tượng xa và `freeze: 0` cho phép toàn bộ backbone thích nghi với đặc trưng camera thật.
   - *Soi ảnh `results/thu4_batch.jpg` và `results/thu4_misses.jpg`:* Trong `thu4_batch.jpg`, sau khi ghép `mosaic` và `mixup`, các xe và người vẫn rõ hình dạng, bounding box ôm sát đúng vị trí đối tượng. So với `real_only_misses.jpg`, ảnh `thu4_misses.jpg` cho thấy model đã bắt được 2 người đi bộ qua đường và các xe ở xa trong `r020.jpg`, đồng thời nhận ra tốt hơn các xe sát mép ảnh; phần bỏ sót còn lại chủ yếu là các xe bị che khuất nặng phía sau xe khác trong `r028.jpg` và người quá nhỏ ở rìa xa.
   - *Kết quả:* `AP50 thật` tăng vọt lên **`68.8`** (`+16.4` so với `real_only`), `car` đạt **`76.5`** và `person` nhảy vọt lên **`61.2`** (`Recall: 67.2%`, `Precision: 76.5%`), trong khi `AP50 synth` vẫn đạt `99.8`.

## 4. Kết quả và kết luận

Bảng tổng hợp từ lệnh `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 52.4 | 65.3 | 39.5 | 52.7 | 69.0 | 83.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 41.7 | 52.4 | 31.0 | 35.9 | 85.5 | 100.0 |
| thu4 | 90+100+100 | 800 | 640 | 0 | 68.8 | 76.5 | 61.2 | 67.2 | 76.5 | 99.8 |
| thu3 | 90+100+100 | 400 | 480 | 10 | 57.9 | 69.5 | 46.3 | 57.3 | 71.4 | 100.0 |
| thu2 | 90+100+0 | 400 | 480 | 10 | 56.2 | 71.0 | 41.5 | 58.8 | 77.8 | 100.0 |
| thu1 | 90+200+0 | 400 | 480 | 10 | 54.5 | 68.9 | 40.1 | 58.0 | 72.4 | 100.0 |

- **Tổng kết hiệu quả từng phương pháp:**
  - *Cách giúp cải thiện rõ rệt:* Lặp lại ảnh thật kết hợp lọc synthetic theo điều kiện ban ngày quang (`thu2`: `+3.8`), dán thêm `person` kết hợp chuyển tông màu (`thu3`: `+5.5`, đặc biệt cải thiện `person`), và mạnh nhất là kết hợp `mosaic`/`mixup`/`scale` với `imgsz: 640`, `iterations: 800`, `freeze: 0` (`thu4`: **`+16.4`**).
  - *Cách kém hiệu quả hoặc có tác dụng phụ:* Lấy `200` ảnh synthetic không lọc gồm cả đêm/mưa/sương (`thu1`) kém hơn `100` ảnh lọc sạch (`thu2`). Phép `FDA` tạo nhiễu loang màu trên vùng sáng nếu dùng mặc định, dù tổng thể vẫn giúp thu hẹp domain gap khi đi cùng `paste_person`.
  - *Cấu hình tốt nhất:* **`thu4`** đạt **68.8 AP50** trên `test_real` (hơn `real_only` **+16.4 điểm AP50**; `car` `+11.2`, `person` `+21.7`, `Recall` `+14.5%`).
- **Giới hạn của bằng chứng:**
  1. Tập `test_real` chỉ gồm 24 ảnh (`104 car`, `27 person`), nên biến động vài điểm AP50 có thể chịu ảnh hưởng từ hạt giống ngẫu nhiên (`seed: 0`) và hiện chưa chạy kiểm chứng lại với `--seed 1`.
  2. Ở bước `thu4`, cả augmentation trực tuyến (`mosaic`, `mixup`, `scale`) và siêu tham số huấn luyện (`imgsz`, `iterations`, `freeze`) đều được thay đổi cùng lúc, nên chưa tách riêng được mức đóng góp độc lập của từng thành phần trong bước nhảy `+10.9` điểm từ `thu3` lên `thu4`.
- **Hướng làm tiếp theo:** Chạy thực nghiệm tách biến (ablation) riêng giữa `mosaic`/`mixup` với `imgsz: 640` và `freeze: 0`; kiểm tra độ ổn định của `thu4` với `--seed 1`; thử thay `style: "fda"` bằng `"hist"` để tránh quầng màu; và dùng `offline/synth.html` để loại thủ công các ảnh simulator có góc nhìn hoặc tỷ lệ xe buýt/bối cảnh quá khác ảnh thật.
