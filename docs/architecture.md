# Kiến trúc tổng quát 6 tầng

```
             │  dataset gốc
             ▼
┌────────────────────────┐
│     TẦNG 1 - DATA      │
└────────────────────────┘
             │  ảnh .jpg + nhãn YOLO
             ▼
┌────────────────────────┐
│  TẦNG 2 - PREPROCESS   │
└────────────────────────┘
             │  ảnh đã tiền xử lý
             ▼
┌────────────────────────┐
│   TẦNG 3 - DETECTORS   │
└────────────────────────┘
             │  detections Nx6
             ▼
┌────────────────────────┐
│  TẦNG 4 - POSTPROCESS  │
└────────────────────────┘
             │  count, tracks, embedding
             ▼
┌────────────────────────┐
│  TẦNG 5 - EVALUATION   │
└────────────────────────┘

             │  ảnh/video/webcam, checkpoint
             ▼
┌────────────────────────┐
│      TẦNG 6 - APP      │
└────────────────────────┘
             │  box, ID, count, FPS
             ▼
```

## Tầng 1. Data

Tầng Data cung cấp dữ liệu cho toàn bộ <abbr title="Chuỗi các bước xử lý nối tiếp nhau, output của bước trước là input của bước sau.">pipeline</abbr>. Tầng này đọc dữ liệu thô, kiểm tra và làm sạch <abbr title="Nhãn gắn kèm image, ví dụ tọa độ bounding box và class của từng đối tượng.">annotation</abbr>, rồi chuyển mọi annotation về một format thống nhất. Dữ liệu được chia thành các <abbr title="Phần dữ liệu được tách riêng cho một mục đích: train để học, validation để theo dõi và chọn model, test để đánh giá cuối cùng.">split</abbr> train, validation và test tách biệt nhau. Output của tầng là dữ liệu train cho tầng Detectors và <abbr title="Kết quả đúng do con người gán nhãn, dùng làm chuẩn để so sánh với prediction của model.">ground truth</abbr> cho tầng Evaluation.

## Tầng 2. Preprocess

Tầng Preprocess biến đổi image trước khi đưa vào <abbr title="Thành phần nhận image và trả về vị trí các đối tượng cần tìm dưới dạng bounding box.">detector</abbr>, gồm hai nhóm kỹ thuật. <abbr title="Các kỹ thuật xử lý ảnh làm image rõ hơn, ví dụ khử nhiễu, tăng độ sáng hoặc độ tương phản.">Enhancement</abbr> cải thiện chất lượng image (khử nhiễu, điều chỉnh độ sáng và độ tương phản) và phải được áp dụng nhất quán giữa lúc <abbr title="Quá trình model học từ dữ liệu có nhãn bằng cách điều chỉnh tham số để giảm sai số.">train</abbr> và lúc <abbr title="Quá trình dùng model đã train để dự đoán trên dữ liệu mới.">inference</abbr>. <abbr title="Tạo thêm dữ liệu train bằng cách biến đổi ngẫu nhiên image có sẵn (lật, xoay, đổi màu...) để model học được nhiều trường hợp hơn.">Augmentation</abbr> tạo biến thể ngẫu nhiên của image để tăng độ đa dạng dữ liệu, chỉ dùng khi train; nếu phép biến đổi làm thay đổi hình học, annotation được biến đổi tương ứng. Output là image cùng định dạng với input.

## Tầng 3. Detectors

Tầng Detectors xác định vị trí đối tượng trong image dưới dạng <abbr title="Hình chữ nhật bao quanh đối tượng, xác định bằng tọa độ hai góc hoặc tâm và kích thước.">bounding box</abbr> kèm <abbr title="Số trong khoảng 0 đến 1 thể hiện mức độ model tin rằng bounding box chứa đối tượng.">confidence score</abbr>. Detector có thể là phương pháp cổ điển hoặc model <abbr title="Nhánh machine learning dùng mạng neural nhiều lớp, tự học đặc trưng trực tiếp từ dữ liệu.">deep learning</abbr>, và được bọc sau một <abbr title="Quy ước chung về tên hàm, input và output mà mọi cài đặt phải tuân theo, nhờ đó các cài đặt thay thế được cho nhau.">interface</abbr> chung; nhờ đó có thể thay detector này bằng detector khác mà không sửa các tầng còn lại, mỗi lần chạy pipeline dùng một detector. Quá trình inference gồm tiền xử lý theo yêu cầu của model, <abbr title="Lượt đưa input đi qua toàn bộ các lớp của model để tính ra output.">forward pass</abbr>, lọc theo <abbr title="Ngưỡng confidence score; box có score thấp hơn ngưỡng bị loại.">confidence threshold</abbr> và <abbr title="Non-Maximum Suppression: trong các box chồng lấn lên cùng một đối tượng, chỉ giữ box có score cao nhất.">NMS</abbr>. Với detector học từ dữ liệu, tầng này đảm nhận cả việc train và lưu <abbr title="File lưu tham số (weights) của model tại một thời điểm train, dùng để nạp lại model sau này.">checkpoint</abbr>.

## Tầng 4. Postprocess

Tầng Postprocess chuyển kết quả <abbr title="Một kết quả phát hiện: bounding box kèm confidence score và class.">detection</abbr> thành thông tin ở mức cao hơn. <abbr title="Đếm số đối tượng xuất hiện trong mỗi image hoặc frame.">Counting</abbr> xác định số đối tượng trong mỗi image hoặc <abbr title="Một image đơn lẻ trong chuỗi image tạo thành video.">frame</abbr>. <abbr title="Theo dõi đối tượng qua các frame liên tiếp, gán cho mỗi đối tượng một ID không đổi.">Tracking</abbr> liên kết các detection của cùng một đối tượng qua các frame liên tiếp và gán cho đối tượng một <abbr title="Số định danh gán cho một đối tượng, giữ nguyên trong suốt quá trình theo dõi.">ID</abbr> cố định, dựa trên dự đoán chuyển động và đặc trưng ngoại hình. <abbr title="Person Re-Identification: nhận ra cùng một người ở thời điểm hoặc camera khác dựa trên ngoại hình.">Re-ID</abbr> biểu diễn mỗi đối tượng bằng một <abbr title="Vector số biểu diễn đặc trưng của đối tượng; hai đối tượng giống nhau có embedding gần nhau.">embedding</abbr> và so khớp các embedding để nhận ra cùng một đối tượng ở thời điểm hoặc camera khác.

## Tầng 5. Evaluation

Tầng Evaluation đo chất lượng và hiệu năng của pipeline bằng cách so sánh <abbr title="Kết quả model dự đoán, được so với ground truth khi đánh giá.">prediction</abbr> với ground truth trên split test. Mỗi bài toán dùng <abbr title="Đại lượng đo chất lượng hoặc hiệu năng của model, ví dụ precision, mAP, FPS.">metric</abbr> riêng: detection dùng <abbr title="Tỉ lệ detection đúng trong tổng số detection model đưa ra: TP / (TP + FP).">precision</abbr>, <abbr title="Tỉ lệ đối tượng thật được model phát hiện: TP / (TP + FN).">recall</abbr>, <abbr title="mean Average Precision: với detection là trung bình diện tích dưới đường precision-recall; với Re-ID là độ chính xác trung bình trên toàn bộ danh sách xếp hạng.">mAP</abbr>; counting dùng sai số đếm; tracking dùng <abbr title="Multiple Object Tracking Accuracy: gộp ba loại lỗi bỏ sót, phát hiện thừa và đổi nhầm ID thành một chỉ số.">MOTA</abbr>, <abbr title="Chỉ số tracking đo mức độ giữ đúng ID của mỗi đối tượng trong suốt video.">IDF1</abbr>; Re-ID dùng <abbr title="Tỉ lệ truy vấn Re-ID có kết quả xếp hạng đầu tiên là đúng người.">Rank-1</abbr>, mAP. Tầng này cũng đo tốc độ xử lý (<abbr title="Frames per second: số frame xử lý được trong một giây.">FPS</abbr>, <abbr title="Thời gian xử lý một frame hoặc một bước, thường tính bằng mili giây.">latency</abbr> từng bước) và đánh giá <abbr title="Robustness: khả năng model giữ chất lượng khi dữ liệu bị nhiễu, mờ, thiếu sáng hoặc giảm độ phân giải.">độ bền vững</abbr> trên dữ liệu bị biến đổi. Giao thức đánh giá cố định cho phép so sánh công bằng giữa các cấu hình khác nhau.

## Tầng 6. App

Tầng App là giao diện để chạy pipeline trên dữ liệu đầu vào thực tế như image, video hoặc camera. App không chứa logic xử lý riêng mà gọi tuần tự các tầng Preprocess, Detectors và Postprocess. Kết quả được trực quan hóa bằng bounding box, ID, số đối tượng và tốc độ xử lý. App cũng hiển thị image trung gian của từng bước để quan sát hoạt động của pipeline.
