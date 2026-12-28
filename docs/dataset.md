# Dataset

Project dùng ba dataset. Chỉ WiderPerson tham gia train; Market-1501 và MOT17 chỉ dùng để đánh giá.

| Dataset | Bài toán | Vai trò | Phần được dùng |
|---|---|---|---|
| WiderPerson | <abbr title="Phát hiện đối tượng: xác định vị trí từng đối tượng trong image bằng bounding box.">Detection</abbr>, đếm người | Train và đánh giá | 9000 image có annotation |
| Market-1501 | <abbr title="Person Re-Identification: nhận ra cùng một người ở thời điểm hoặc camera khác dựa trên ngoại hình.">Re-ID</abbr> | Chỉ đánh giá | 3368 query, 15913 gallery |
| MOT17 | <abbr title="Theo dõi đối tượng qua các frame liên tiếp, gán cho mỗi đối tượng một ID không đổi.">Tracking</abbr> | Chỉ đánh giá | 2 video, 1425 frame |

Mục 1 đến 7 mô tả WiderPerson. Mục 8 trình bày license của cả ba dataset. Mục 9 mô tả Market-1501 và MOT17.

Trong code và config, WiderPerson được ghi là "WIDER Person" hoặc `widerperson`.

## 1. Nguồn gốc và bối cảnh

### Nguồn gốc

WiderPerson là <abbr title="Bộ dữ liệu và cách chấm điểm chung, dùng để so sánh các phương pháp với nhau.">benchmark</abbr> phát hiện người đi bộ ngoài thực tế, công bố trong bài báo [WiderPerson: A Diverse Dataset for Dense Pedestrian Detection in the Wild](https://arxiv.org/pdf/1909.12118) (Zhang, Xie, Wan, Xia, Li, Guo; IEEE Transactions on Multimedia). [Trang chính thức](http://www.cbsr.ia.ac.cn/users/sfzhang/WiderPerson) cung cấp link tải và mô tả format annotation. Các dataset người đi bộ trước đó chủ yếu được quay từ xe trong giao thông; WiderPerson mở rộng sang nhiều loại cảnh, ưu tiên image đông người và nhiều che khuất.

Tác giả tìm image trên Google, Bing và Baidu với hơn 50 từ khóa, thu khoảng 50000 image, loại image trùng bằng <abbr title="Mã ngắn tính từ nội dung image; hai image nhìn giống nhau có mã gần giống nhau.">perceptual hash</abbr>, rồi loại image ít người, còn lại 13382. Vì vậy, dataset gồm ảnh chụp rời rạc do nhiều người đăng lên web, không phải frame cắt từ camera cố định.

### Không gian trong ảnh

Nội dung ảnh trong mục này được ghi nhận bằng cách xem trực tiếp 100 image chọn ngẫu nhiên trong 9000 image có annotation, cùng 24 image khó được chọn riêng. Các tỉ lệ dưới đây tính trên 100 image ngẫu nhiên, phân loại thủ công một lượt, nên là ước lượng với sai số tối đa khoảng 10 điểm phần trăm. Số trong ngoặc là ID của image ví dụ.

| Không gian | Tỉ lệ | Đặc điểm |
|---|---|---|
| Quảng trường, công viên, sân rộng | 31% | Nền thoáng, người đứng thành nhiều lớp từ gần đến xa (004930, 015735) |
| Sân vận động, sân trường, đường chạy | 23% | Đội hình trên sân, khán đài hoặc hàng người xem phía sau (005587, 018411) |
| Đường phố, vỉa hè | 18% | Người qua đường, xe cộ, cửa hàng, đoàn chạy bộ (005266, 012802) |
| Trong nhà: nhà thi đấu, sân khấu, sảnh | 11% | Ánh sáng đèn, nền nhiều màn hình và phông chữ (010906, 004450) |
| Sân khấu ngoài trời | 8% | Phông nền lớn phía sau người (009435, 016875) |
| Khác: mặt nước, bể bơi, công trường, ảnh ghép | 9% | (001634, 016866, 011667) |

Khoảng 6% image được chụp ban đêm ngoài trời; phần lớn còn lại là ban ngày. Theo biển hiệu và phông chữ, đa số image có vẻ được chụp ở Trung Quốc; một phần nhỏ ở nơi khác (012802, 017268, 020522).

### Người trong ảnh

| Hoạt động | Tỉ lệ |
|---|---|
| Biểu diễn, nhảy, diễu hành | 37% |
| Đi lại, đứng, tụ tập thường ngày | 20% |
| Chạy, thi đấu, trò chơi vận động | 18% |
| Đứng chụp ảnh tập thể hoặc chân dung | 14% |
| Sự kiện, xem trình diễn, xếp hàng | 11% |

- **Cách sắp xếp.** Người thường xuất hiện theo nhóm: hàng ngang, nhiều hàng chồng nhau hoặc đám đông kéo dài về phía xa. Trong cùng một image, người ở gần có thể cao gần hết khung hình còn người ở xa chỉ cao vài chục pixel (004930, 016160).
- **Tư thế.** Đa số đứng, đi hoặc chạy. Ngoài ra có người ngồi, ngồi xổm, cúi, nhảy, bò và ngồi xe lăn (016892, 009102, 018342, 006332).
- **Trang phục.** Khoảng 40% image có một nhóm mặc đồng phục hoặc trang phục biểu diễn giống nhau.
- **Góc chụp.** Chủ yếu ngang tầm mắt. Một số ít được chụp từ trên cao, khi đó thân người ngắn lại và phần đầu nổi bật hơn (004558, 005629, 013676).

### Yếu tố gây khó cho việc xác định người

| Yếu tố | Biểu hiện | Hậu quả với detector |
|---|---|---|
| Người che người | Hàng sau chỉ lộ đầu hoặc vai (004778, 011030). 76.2% image có ít nhất một người bị che nhiều | Bỏ sót người phía sau, hoặc gộp hai người vào một box |
| Đám đông ở xa | Khán đài, hàng người xem (008666, 001453). 33.6% image có vùng crowd | Mỗi người rất nhỏ và chồng lên nhau, khó tách riêng |
| Người rất nhỏ | Bãi biển, quảng trường nhìn từ xa (008572, 013013) | Mất chi tiết tay chân, dễ lẫn với nền |
| Vật che người | Ô, quạt, cờ, băng rôn, hàng rào, bàn (004558, 016875, 017177, 012802) | Mất phần thân hoặc chân, hình dáng không còn giống người đứng |
| Vật giống người | Tượng, robot, linh vật, gấu bông, người in trên phông hoặc màn hình (011897, 018879, 003378, 013224). 9.0% image có vùng ignore | Báo nhầm thành người |
| Thiếu sáng | Quảng trường ban đêm, sân khấu tối (000310, 019199, 005358) | Quần áo tối lẫn vào nền, ảnh nhiễu |
| Ánh sáng màu, ngược sáng | Đèn sân khấu, bóng đổ dài (015850, 016767) | Biên của người bị sai lệch hoặc chìm vào bóng |
| Nhòe, sương mù | Người đang chạy hoặc xoay, trời mù (018898, 011897, 010377) | Biên của người không rõ |
| Đồng phục giống nhau | Đoàn diễu hành, đội múa (010815, 005587) | Người đứng sát nhau khó phân tách |
| Nền phức tạp | Phông chữ lớn, cửa sổ, lan can, cây (017293, 015935) | Nhiều cạnh dọc giống thân người, ảnh hưởng nhất đến HOG |

Ba tỉ lệ 76.2%, 33.6% và 9.0% được đếm từ annotation của toàn bộ 9000 image. Phần lớn vùng crowd và ignore (định nghĩa ở mục 4) đã được tô xám trước khi train (mục 5), nên hai khó khăn này xuất hiện trong ảnh gốc nhiều hơn trong dữ liệu mà model nhìn thấy. Số liệu về kích thước, độ sáng và chồng lấn nằm ở mục 3 và mục 4.

### Mức độ thực tế khi dùng để train

**Dataset đủ thực tế để train detector người tổng quát, nhưng lệch về ảnh sự kiện đông người.**

Điểm phù hợp:

- Gần như toàn bộ là ảnh chụp thật, với nhiều loại máy, thời tiết, khoảng cách và chất lượng ảnh khác nhau.
- Các khó khăn thường gặp ngoài thực tế như che khuất, người nhỏ, thiếu sáng và nền phức tạp đều có mặt, không bị lọc bỏ.
- Mật độ cao, trung bình 28.91 người mỗi image, phù hợp với bài toán đếm người.

Điểm chưa phù hợp:

- **Thiên về sự kiện.** Biểu diễn, thể thao và chụp ảnh tập thể chiếm khoảng 69%, còn sinh hoạt thường ngày khoảng 20%. Người trong các ảnh này thường đứng thành hàng và hướng về máy ảnh, khác với người đi lại tự nhiên.
- **Ít góc camera giám sát.** Ảnh chụp từ trên cao chỉ chiếm vài phần trăm. Kết quả trên camera gắn cao có thể kém hơn điểm test.
- **Ít cảnh trong nhà và ban đêm.** Cảnh trong nhà chủ yếu là nhà thi đấu và sân khấu; phòng học, văn phòng hay nhà ở hầu như không có trong mẫu. Webcam trong phòng, thường chỉ có một vài người ở gần, vì vậy khác với phần lớn dữ liệu train.
- **Lệch về địa lý.** Cảnh ở Trung Quốc chiếm đa số, nên trang phục, biển hiệu và kiến trúc kém đa dạng hơn ảnh từ nhiều quốc gia.
- **Có dấu vết chỉnh sửa.** Khoảng 40% image có logo hoặc chữ của trang web, khoảng 5% là nhiều ảnh ghép thành một (018382, 020070). Có 1 trong 100 image là phối cảnh kiến trúc, không phải ảnh chụp (000970).

Kết quả trên MOT17 cho thấy kiến thức học được dùng được ngoài WiderPerson: khi chạy tracking trên hai video chưa từng dùng để train, HOTA của M3 tăng từ 0.424 (trọng số COCO) lên 0.492 (sau fine-tune). Hai lần chạy dùng `imgsz` khác nhau (640 và 960), nên mức tăng không hoàn toàn do dataset.

## 2. Số lượng và cách chia tập

### Dataset gốc

| Split gốc | Image | Annotation được công bố | Project sử dụng |
|---|---|---|---|
| train | 8000 | Có | Có |
| val | 1000 | Có | Có |
| test | 4382 | Không | Không |
| Tổng | 13382 | 9000 | 9000 |

Split test gốc không kèm annotation vì tác giả giữ lại để chấm qua server, nên không dùng được để tự đánh giá.

### Cách chia của project

```
train gốc (8000) ──┬──> train (7000)
                   └──> val   (1000)
val gốc   (1000) ─────> test  (1000)
test gốc  (4382) ─────> không dùng
```

Split val gốc được giữ nguyên làm test. Split val mới được tách từ train gốc: danh sách ID được sắp xếp, xáo trộn với <abbr title="Số khởi tạo bộ sinh ngẫu nhiên; cùng seed cho cùng một kết quả.">seed</abbr> 0, rồi lấy 1000 image đầu tiên. Cách này cho phép chọn epoch và threshold trên val mà không dùng đến test. Hai tham số `seed` và `val_size` nằm trong `configs/layer1_prepare_widerperson.yaml`.

| | train | val | test | Tổng |
|---|---|---|---|---|
| Image | 7000 | 1000 | 1000 | 9000 |
| Tỉ lệ image | 77.8% | 11.1% | 11.1% | 100% |
| Box người | 203137 | 29686 | 27353 | 260176 |

### Cấu trúc thư mục sau khi chia

```
dataset/widerperson/
├── images/{train,val,test}/<id>.jpg
├── labels/{train,val,test}/<id>.txt
├── data.yaml
└── index.csv
```

`data.yaml` khai báo ba split và một class `person` cho Ultralytics. `index.csv` ghi cho từng image: split, split gốc, kích thước, số box theo từng class gốc, số box bị bỏ và có vùng xám hay không. Thư mục có dung lượng khoảng 0.9 GB và không được đẩy lên GitHub.

## 3. Đặc điểm ảnh

### Định dạng

Toàn bộ 9000 image là JPEG, 3 kênh màu RGB, 8 bit mỗi kênh; không image nào cần xoay theo EXIF. Khoảng 90 image (train 70, val 9, test 11) có nội dung đen trắng nhưng vẫn được lưu ở 3 kênh. Dung lượng trung vị của image gốc là 49 KB.

### Kích thước

| | train | val | test | Tổng |
|---|---|---|---|---|
| Rộng: min / trung vị / max (px) | 148 / 600 / 6016 | 240 / 600 / 5184 | 200 / 600 / 4896 | 148 / 600 / 6016 |
| Cao: min / trung vị / max (px) | 120 / 400 / 4524 | 136 / 399 / 3456 | 156 / 399 / 3672 | 120 / 400 / 4524 |
| Cạnh dài ≤ 640 px | 4374 | 643 | 661 | 5678 |
| Cạnh dài 641-1024 px | 2145 | 293 | 283 | 2721 |
| Cạnh dài 1025-2048 px | 358 | 49 | 42 | 449 |
| Cạnh dài > 2048 px | 123 | 15 | 14 | 152 |

Kích thước không đồng nhất vì image được lấy từ web. 96.0% image nằm ngang, 3.6% nằm dọc, 0.4% vuông; tỉ lệ rộng/cao trung vị là 1.5. 89.8% image có cạnh dài không quá 960 px, nên khi đưa vào M3 ở `imgsz` 960, phần lớn image được phóng to chứ không bị thu nhỏ.

### Độ sáng

Độ sáng của một image là trung bình kênh L trong không gian màu <abbr title="Không gian màu tách độ sáng (kênh L) khỏi màu sắc (kênh A và B).">LAB</abbr>, thang 0-255, đo trên image đã qua bước chuẩn bị ở mục 5.

| | train | val | test |
|---|---|---|---|
| Min | 19.3 | 34.6 | 24.1 |
| Percentile 5 | 84.3 | 88.0 | 79.8 |
| Percentile 12 | 100.4 | 100.6 | 100.0 |
| Trung vị | 130.8 | 130.6 | 131.3 |
| Max | 217.8 | 215.8 | 224.6 |
| Số image tối | 840 | 119 | 122 |

Image được coi là tối khi độ sáng thấp hơn 100.434, tức percentile 12 của split train. Ngưỡng chỉ tính từ train rồi áp dụng cho val và test, để thông tin của test không ảnh hưởng đến bước tiền xử lý. Đây là ngưỡng tương đối: image tối nghĩa là tối hơn phần lớn image trong train, không nhất thiết là cảnh ban đêm.

## 4. Nhãn và phân bố đối tượng

### Cách gán nhãn

Với người đi bộ và người đi xe, người gán nhãn vẽ một đoạn thẳng từ đỉnh đầu đến điểm giữa hai bàn chân; <abbr title="Hình chữ nhật bao quanh đối tượng, xác định bằng tọa độ hai góc hoặc tâm và kích thước.">bounding box</abbr> được sinh từ đoạn thẳng đó với tỉ lệ rộng/cao cố định 0.41. Box vì vậy bao toàn thân người, kể cả phần bị che. Với người bị che nhiều hoặc có tư thế bất thường, box không bị ràng buộc tỉ lệ. Mỗi image được ba người kiểm tra.

### Class trong dataset gốc

| ID | Class | Ý nghĩa | train | val | test | Tổng |
|---|---|---|---|---|---|---|
| 1 | pedestrian | Người đi bộ | 140819 | 19941 | 17833 | 178593 |
| 2 | rider | Người đi xe | 1272 | 202 | 185 | 1659 |
| 3 | partially-visible | Người bị che nhiều hoặc tư thế bất thường | 61055 | 9544 | 9335 | 79934 |
| 4 | ignore | Hình giống người nhưng không phải người thật: poster, tượng, ma-nơ-canh, ảnh phản chiếu | 2879 | 361 | 409 | 3649 |
| 5 | crowd | Nhóm người khó tách, gộp trong một box | 8018 | 961 | 661 | 9640 |

Project gộp class 1, 2 và 3 thành một class `person`, vì mục tiêu là phát hiện và đếm người, không phân loại người. Class 4 và 5 không trở thành nhãn; cách xử lý nằm ở mục 5.

Trong số box người (class 1-3), pedestrian chiếm 68.6%, partially-visible 30.7% và rider 0.6%. Số người bị che nhiều do đó chiếm gần một phần ba.

**Cách gán class 4 và 5 không hoàn toàn nhất quán.** Tượng trong 011897 và robot trong 018879 không có nhãn ignore, nên vẫn còn nguyên trong ảnh train như một phần của nền. Khán đài trong 001453 được gán box cho từng người (288 người) thay vì vùng crowd.

**Số liệu trong bài báo không thống nhất.** Bảng thống kê của bài báo ghi 27762 người và 661 vùng ignore ở split val gốc (test của project), trong khi file annotation có 27353 người (class 1-3), 409 ignore và 661 crowd. Số 27762 bằng 27353 + 409, tức có vẻ bài báo đã tính class 4 vào số người. Split train gốc có cùng quy luật. Tài liệu này dùng số đếm trực tiếp từ file annotation.

### Format annotation

File gốc `Annotations/<id>.jpg.txt` có dòng đầu là số box, mỗi dòng sau là một box với tọa độ pixel của hai góc:

```
<class> <x1> <y1> <x2> <y2>
```

Sau chuyển đổi, mỗi dòng trong `labels/<split>/<id>.txt` theo format YOLO, gồm tâm và kích thước box, chia cho kích thước image, 6 chữ số thập phân:

```
0 <cx> <cy> <w> <h>
```

Ví dụ, box (100, 50, 140, 150) trong image 600×400 trở thành `0 0.200000 0.250000 0.066667 0.250000`.

### Mật độ người

| Số người mỗi image | train | val | test | Tổng |
|---|---|---|---|---|
| Trung bình | 29.02 | 29.69 | 27.35 | 28.91 |
| Trung vị | 23 | 22 | 22 | 23 |
| Min / max | 1 / 660 | 7 / 370 | 1 / 256 | 1 / 660 |

| Khoảng số người | train | val | test | Tổng |
|---|---|---|---|---|
| 1-10 | 195 | 28 | 34 | 257 |
| 11-20 | 2668 | 389 | 426 | 3483 |
| 21-30 | 2085 | 294 | 257 | 2636 |
| 31-50 | 1378 | 186 | 203 | 1767 |
| 51-100 | 558 | 81 | 66 | 705 |
| 101-300 | 115 | 20 | 14 | 149 |
| > 300 | 1 | 2 | 0 | 3 |

Mọi image đều có ít nhất một người, tức dataset không có image nền hoàn toàn trống.

### Kích thước người

Phân nhóm theo diện tích box, quy ước COCO: nhỏ dưới 32×32 px, vừa dưới 96×96 px, lớn từ 96×96 px trở lên. Kích thước đo trên image gốc.

| | train | val | test | Tổng |
|---|---|---|---|---|
| Nhỏ | 37.4% | 37.0% | 36.4% | 37.3% |
| Vừa | 47.5% | 48.7% | 46.8% | 47.6% |
| Lớn | 15.1% | 14.3% | 16.8% | 15.2% |
| Chiều cao: percentile 10 / 50 / 90 (px) | 20 / 64 / 181 | 19 / 63 / 177 | 18 / 68 / 187 | 19 / 64 / 181 |
| Chiều rộng trung vị (px) | 28 | 28 | 30 | 29 |
| Chiều cao < 32 px | 22.7% | 23.0% | 23.2% | 22.8% |
| Chiều cao < 96 px | 67.8% | 68.7% | 64.4% | 67.5% |

Phân bố của ba split gần nhau, nên val đại diện được cho test khi chọn epoch và threshold.

Kích thước này ảnh hưởng trực tiếp đến M1 và M2. Cửa sổ HOG cao 128 px, trong đó người chiếm khoảng 96 px, và image không được phóng to trước khi quét. Người thấp hơn 96 px, chiếm 64.4% số người trong test, vì vậy nhỏ hơn kích thước mà hai model này được thiết kế để nhận ra.

### Mức độ chồng lấn

24.6% box người có <abbr title="Intersection over Union: diện tích phần giao chia cho diện tích phần hợp của hai box, từ 0 đến 1.">IoU</abbr> trên 0.3 với ít nhất một box người khác trong cùng image, và 4.8% có IoU trên 0.5. Các detector dùng <abbr title="Non-Maximum Suppression: trong các box chồng lấn lên cùng một đối tượng, chỉ giữ box có score cao nhất.">NMS</abbr> có thể xóa nhầm những người đứng sát nhau này, ví dụ M1 và M2 với `nms_iou` 0.45. M3 (RT-DETR) không dùng NMS.

## 5. Tiền xử lý

### Chuẩn bị dữ liệu

Bước này chạy một lần, giống nhau cho cả ba split:

```
python scripts/layer1_prepare_widerperson.py configs/layer1_prepare_widerperson.yaml --src "<thư mục WiderPerson gốc>"
```

Thứ tự xử lý từng image:

1. Loại box trùng hoàn toàn (cùng class, cùng tọa độ).
2. Giới hạn tọa độ box trong phạm vi image.
3. Loại box có chiều rộng hoặc chiều cao không quá 1 px.
4. Tô xám (giá trị 114) vùng class 4 và 5, trừ phần nằm trong box người.
5. Gộp class 1, 2, 3 thành `person` và ghi nhãn theo format YOLO.

| Kết quả | train | val | test | Tổng |
|---|---|---|---|---|
| Box trùng bị loại | 0 | 0 | 0 | 0 |
| Box phải giới hạn lại tọa độ | 0 | 0 | 0 | 0 |
| Box quá nhỏ bị loại | 9 | 1 | 0 | 10 |
| Box class 4-5 được tô xám | 10897 | 1322 | 1070 | 13289 |
| Image có vùng xám | 2856 | 360 | 270 | 3486 |
| Diện tích xám trung bình trong các image đó | 5.49% | 5.97% | 2.87% | 5.33% |

**Lý do tô xám.** Vùng crowd chứa người thật nhưng không có box từng người. Nếu giữ nguyên, detector bị phạt khi phát hiện đúng người trong vùng đó. Vùng ignore chứa hình giống người và cũng không có nhãn. Tô xám loại cả hai trường hợp khỏi train và đánh giá.

**Lý do chừa box người.** 8147 người có hơn 50% diện tích nằm trong vùng class 4-5. Phần pixel của họ được giữ nguyên để nhãn vẫn ứng với nội dung nhìn thấy được (`mask_mode: keep_persons`).

Image có vùng xám được nén lại JPEG với chất lượng 95; 5514 image còn lại là bản sao nguyên vẹn của file gốc.

### Tăng tương phản image tối

`scripts/layer2_enhance_dataset.py` tạo bản sao `dataset/widerperson_enhanced/`, trong đó các image tối (mục 3) được áp dụng <abbr title="Contrast Limited Adaptive Histogram Equalization: tăng tương phản theo từng vùng nhỏ của image, có giới hạn để không khuếch đại nhiễu.">CLAHE</abbr> trên kênh L, với clip limit 2.0 và lưới 8×8. Các image khác không đổi. Công tắc `enhance` trong config chọn bản dữ liệu; train và đánh giá phải dùng cùng một bản.

### Đưa image vào model

- **M1, M2:** quét trên image ở kích thước gốc.
- **M3:** image được co giãn về hình vuông `imgsz` × `imgsz`, không giữ tỉ lệ rộng/cao. Ví dụ, image 600×400 thành 960×960, nên người trong image bị kéo cao gấp 1.5 lần so với chiều rộng. Phép biến đổi này giống nhau khi train và khi inference.

## 6. Sử dụng trong train và đánh giá

| Split | M1 (HOG có sẵn của OpenCV) | M2 (HOG + SVM) | M3 (RT-DETR-l) |
|---|---|---|---|
| train | Không dùng | Trích mẫu để train SVM | <abbr title="Train tiếp một model đã được train sẵn trên dữ liệu mới.">Fine-tune</abbr> từ trọng số COCO |
| val | Chọn threshold | Chọn threshold | Chọn epoch tốt nhất, chọn threshold |
| test | Chấm điểm | Chấm điểm | Chấm điểm |

### M2

- **Mẫu dương:** tối đa 6000 box người từ train, cao từ 48 px và rộng không quá cao, kèm bản lật ngang. 126348 trong 203137 box của train thỏa điều kiện này.
- **Mẫu âm:** 18000 cửa sổ ngẫu nhiên có IoU với mọi box người dưới 0.1.
- **<abbr title="Mẫu nền mà model nhầm là người; thêm chúng vào dữ liệu train để model bớt nhầm.">Hard negative</abbr>:** một vòng trên 500 image train, thêm tối đa 12000 mẫu.

M2 như vậy chỉ dùng một phần nhỏ của split train, còn M3 dùng toàn bộ 7000 image.

### M3

| Tham số | Config chính | Config ablation |
|---|---|---|
| `imgsz` | 960 | 640 |
| `epochs` tối đa | 72 | 30 |
| `patience` | 20 | 30 |
| `batch` | 8 | 4 |
| `seed` | 0 | 0 |

<abbr title="Tạo thêm dữ liệu train bằng cách biến đổi ngẫu nhiên image có sẵn (lật, đổi màu, co giãn...).">Augmentation</abbr> được áp dụng ngẫu nhiên trong lúc train, không ghi ra file và không áp dụng cho val, test. Các giá trị dưới đây dùng khi config có `augment: true`; với `augment: false`, tất cả đều tắt:

| Phép biến đổi | Giá trị |
|---|---|
| Mosaic (ghép 4 image) | 1.0, tắt ở 10 epoch cuối |
| Lật ngang | Xác suất 0.5 |
| Đổi màu HSV | 0.015 / 0.7 / 0.4 |
| Dịch chuyển | 0.1 |
| Co giãn | 0.5 |

`args.yaml` của Ultralytics còn liệt kê `erasing` và `auto_augment`, nhưng hai tham số này chỉ có tác dụng với bài toán classification.

M3 xuất tối đa 300 box mỗi image. Giới hạn này không ảnh hưởng đến điểm test, vì image đông nhất trong test có 256 người.

### Các nhóm trong split test

Ngoài toàn bộ test, điểm được tính riêng cho các nhóm sau:

| Nhóm | Định nghĩa | Image | Người |
|---|---|---|---|
| occluded | Image có ít nhất một box partially-visible | 754 | 23288 |
| dark | Image tối theo ngưỡng ở mục 3 | 122 | 2942 |
| small | Người có box nhỏ | - | 9955 |
| medium | Người có box vừa | - | 12802 |
| large | Người có box lớn | - | 4596 |

Nhóm occluded gồm mọi người trong image được chọn, không chỉ người bị che. Điểm của nhóm này phản ánh chất lượng trên image có che khuất, không phải chất lượng trên riêng người bị che.

## 7. Giới hạn

**Có image gần trùng giữa các split.** Kiểm tra bằng perceptual hash và so khớp đặc trưng tìm thấy 45 cặp image gần như giống nhau, ví dụ cùng một image ở hai độ phân giải. Trong đó 17 cặp nằm ở hai split khác nhau:

| Cặp split | Số cặp |
|---|---|
| train - test | 11 |
| train - val | 3 |
| val - test | 3 |

13 image test (1.3%) có bản gần trùng trong train hoặc val. Điểm test có thể cao hơn thực tế một chút do <abbr title="Thông tin của dữ liệu đánh giá lọt vào quá trình train hoặc chọn model, làm điểm cao hơn thực tế.">data leakage</abbr>, nhưng mức ảnh hưởng chưa được đo. 45 cặp là mức tối thiểu, vì phương pháp này có thể bỏ sót image bị cắt hoặc chỉnh sửa nhiều. Trong đó, 11 cặp train - test và 3 cặp val - test có sẵn từ cách chia gốc của dataset, vì test chính là val gốc.

**Điểm không so sánh trực tiếp được với bài báo.** Bài báo bỏ qua rider, partially-visible, ignore và crowd khi chấm, đồng thời chia mức độ khó theo chiều cao người. Project tính cả rider và partially-visible là người cần phát hiện. Hai giao thức khác nhau nên các chỉ số không tương đương.

**Test đã được tô xám.** Detector không gặp vùng ignore và crowd khi chấm. Lỗi nhận nhầm poster hoặc tượng thành người vì vậy ít xuất hiện trong kết quả hơn so với thực tế.

**Số người đếm được thấp hơn thực tế ở image có crowd.** Người trong vùng crowd không có box riêng và không được tính vào số người đúng.

**Không có image trống.** Khả năng không báo nhầm trên cảnh không có người chưa được đánh giá bằng dataset này.

**Box bao cả phần bị che.** Với pedestrian và rider, box được suy ra từ chiều cao với tỉ lệ cố định, nên có thể không khớp sát phần cơ thể nhìn thấy. Điều này ảnh hưởng nhiều nhất đến chỉ số yêu cầu IoU cao như AP50_95.

## 8. License

| Dataset | Điều khoản tìm thấy | Nguồn |
|---|---|---|
| WiderPerson | Cung cấp miễn phí cho tổ chức học thuật và phi lợi nhuận, cho mục đích khoa học, phi thương mại. Không nêu tên license cụ thể | [Bài báo](https://arxiv.org/pdf/1909.12118), mục III-E |
| Market-1501 | Không tìm thấy license. Tác giả yêu cầu trích dẫn bài báo khi sử dụng | [Trang của tác giả](https://zheng-lab-anu.github.io/Project/project_reid.html) |
| MOT17 | Creative Commons Attribution-NonCommercial-ShareAlike 3.0 (CC BY-NC-SA 3.0) | [motchallenge.net](https://motchallenge.net) |

File `ReadMe.txt` kèm theo WiderPerson không có điều khoản sử dụng.

CC BY-NC-SA 3.0 yêu cầu ghi nguồn, không dùng cho mục đích thương mại, và chia sẻ bản phái sinh theo cùng license.

Cách áp dụng trong project:

- Dataset chỉ được dùng cho mục đích học tập, phi thương mại.
- Repo là public nên không chứa image, annotation, checkpoint hay hình minh họa lấy từ dataset. `.gitignore` chặn nội dung của `dataset/`, `checkpoints/`, `logs/` và `reports/`.
- Người chạy lại project cần tự tải dataset từ nguồn chính thức.

Không tìm thấy license nghĩa là quyền sử dụng chưa rõ, không có nghĩa là được dùng tự do. Mọi mục đích ngoài học tập cần được tác giả dataset cho phép.

Trích dẫn:

- S. Zhang, Y. Xie, J. Wan, H. Xia, S. Z. Li, G. Guo. "WiderPerson: A Diverse Dataset for Dense Pedestrian Detection in the Wild". IEEE Transactions on Multimedia. arXiv:1909.12118, 2019.
- L. Zheng, L. Shen, L. Tian, S. Wang, J. Wang, Q. Tian. "Scalable Person Re-identification: A Benchmark". ICCV, 2015.
- A. Milan, L. Leal-Taixé, I. Reid, S. Roth, K. Schindler. "MOT16: A Benchmark for Multi-Object Tracking". arXiv:1603.00831, 2016. MOT17 dùng cùng các video với MOT16, có annotation chính xác hơn.

## 9. Dataset chỉ dùng để đánh giá

Không model nào trong project được train trên hai dataset này. Các model đã train sẵn được áp dụng trực tiếp, sau đó kết quả được so với <abbr title="Kết quả đúng do con người gán nhãn, dùng làm chuẩn để so sánh với prediction của model.">ground truth</abbr>.

### Market-1501

Dataset gồm image người đã được cắt sẵn, chụp bởi 6 camera (5 camera độ phân giải cao, 1 camera độ phân giải thấp) trước một siêu thị trong khuôn viên Đại học Thanh Hoa. Tổng cộng có 32668 box của 1501 người, mỗi người xuất hiện ở ít nhất 2 camera. Mỗi image có kích thước 64×128 px (rộng × cao).

| Thư mục | Image | Sử dụng |
|---|---|---|
| `bounding_box_train` | 12936 | Không dùng |
| `query` | 3368 | <abbr title="Image của người cần tìm.">Query</abbr> |
| `bounding_box_test` | 19732 | <abbr title="Tập image để tìm kiếm người trong query.">Gallery</abbr>, sau khi bỏ 3819 image có ID -1 còn 15913 |

ID -1 là các image cắt hỏng, được loại theo giao thức chuẩn. Image có ID 0000 là image gây nhiễu và được giữ lại trong gallery.

Với mỗi query, toàn bộ gallery được xếp hạng theo độ giống nhau của <abbr title="Vector số biểu diễn đặc trưng của đối tượng; hai đối tượng giống nhau có embedding gần nhau.">embedding</abbr>. Image cùng người và cùng camera với query được bỏ qua, nên kết quả chỉ tính việc nhận ra người ở camera khác. Chỉ số là Rank-1, Rank-5, Rank-10 và mAP.

Ba bộ trọng số được đánh giá:

| Embedder | Trọng số train trên | Quan hệ với Market-1501 |
|---|---|---|
| MobileNetV2 (mặc định của DeepSORT) | ImageNet | Chưa train cho Re-ID |
| OSNet `market` | Market-1501 | Cùng miền dữ liệu |
| OSNet `msmt17` | MSMT17 | Khác miền dữ liệu |

Trọng số OSNet là bản có sẵn của thư viện torchreid. Bản `market` đã học từ phần train của Market-1501, nên điểm của bản này phản ánh điều kiện thuận lợi; bản `msmt17` sát hơn với tình huống gặp camera mới.

### MOT17

Dataset gồm 7 video train và 7 video test cho bài toán theo dõi nhiều người. Ground truth chỉ được công bố cho phần train, nên project chọn hai video trong phần này. "Train" ở đây là tên split của MOT17; project không train trên các video đó.

| | MOT17-09 | MOT17-11 |
|---|---|---|
| Độ phân giải | 1920×1080 | 1920×1080 |
| FPS | 30 | 30 |
| Số frame | 525 | 900 |
| Số người (track) | 26 | 75 |
| Số box | 5325 | 9436 |
| Người trung bình mỗi frame | 10.1 | 10.5 |
| Bối cảnh | Lối đi bộ đông người | Trung tâm thương mại |
| Góc máy | Thấp | Trung bình |
| Camera | Đứng yên | Di chuyển về phía trước |

Số liệu lấy từ [trang MOT17](https://motchallenge.net/data/MOT17); loại camera và góc máy lấy từ [bài báo MOT16](https://arxiv.org/pdf/1603.00831). Hai nguồn mô tả bối cảnh của MOT17-09 khác nhau: trang web ghi là đường phố, bài báo ghi là trong nhà.

Hai video được chọn để bao gồm cả camera đứng yên và camera di chuyển.

Mỗi video được MOT17 phát hành thành ba bản, tương ứng với ba detector công khai (DPM, FRCNN, SDP). Ba bản có cùng image và ground truth. Project ưu tiên bản FRCNN nhưng không dùng detection đi kèm; box đầu vào của tracking đến từ M1, M2 hoặc M3. Kết quả tracking vì vậy phụ thuộc vào cả detector lẫn <abbr title="Thuật toán liên kết các detection qua nhiều frame để giữ ID cho từng đối tượng.">tracker</abbr>.

Kết quả được chấm bằng TrackEval với class pedestrian, gồm các chỉ số HOTA, MOTA, IDF1 và số lần đổi nhầm ID. Project chỉ dùng 2 trong 7 video có ground truth, nên kết quả không so sánh trực tiếp được với bảng xếp hạng MOT17.
