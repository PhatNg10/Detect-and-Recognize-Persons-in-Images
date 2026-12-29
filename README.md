# Detect and Recognize Persons in Images

Phát hiện, đếm, theo dõi và tìm lại người trong ảnh, video. App demo cho phép thử và so sánh các mô hình:

| Mô hình | Mô tả |
|---|---|
| M1 | HOG + SVM có sẵn của OpenCV |
| M3 | RT-DETR-L, bản gốc COCO và bản fine-tune trên WiderPerson |
| M4 | YOLO26m, bản gốc COCO và bản fine-tune trên WiderPerson |

M2 (HOG + SVM train lại) có code trong repo nhưng chưa phát hành file mô hình.

## Chạy app trên Windows (không cần cài Python)

1. Bấm **Code > Download ZIP** ở đầu trang này và giải nén vào thư mục có đường dẫn ngắn, ví dụ `D:\PersonLab`. Đường dẫn quá dài có thể làm bước cài thư viện bị lỗi.
2. Bấm đúp `PersonLab.exe`. Phải để file này nằm trong thư mục dự án.
3. Lần đầu, chương trình tự cài Python, thư viện (vài GB nếu máy có card NVIDIA) và tải mô hình. Các lần sau mở thẳng app.
4. Trình duyệt tự mở `http://127.0.0.1:7860`. Đóng cửa sổ đen để tắt app.

File exe không có chữ ký số nên Windows có thể hiện cảnh báo SmartScreen: chọn **More info > Run anyway**. Mã nguồn của file exe nằm ở `scripts/launcher/main.go`.

Có card NVIDIA thì app dùng GPU, không có thì chạy bằng CPU, chậm hơn.

## Chạy bằng lệnh (Windows, Linux)

Cần Python 3.12. Trên Windows có card NVIDIA, cài `torch` bản CUDA theo [pytorch.org](https://pytorch.org/get-started/locally/) trước.

```
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install -r requirements-app.txt
python scripts/layer6_app.py configs/app.yaml
```

## Các trang của app

- **Phân tích ảnh**: đếm người, chỉnh ngưỡng điểm, đổi mô hình.
- **Từng bước xử lý**: ảnh trung gian của 5 bước.
- **Video / Webcam**: tracking bằng DeepSORT, đếm người, FPS.
- **Re-ID**: chọn một người ở ảnh A, tìm người đó ở ảnh B.
- **So sánh mô hình**: chạy tối đa 4 mô hình trên cùng một ảnh.
- **Kết quả benchmark**: điểm của các mô hình trên tập test.

Tùy chỉnh nằm ở `configs/app.yaml`, ví dụ `server_port` khi cổng 7860 đã có chương trình khác dùng, `camera_index` khi máy có nhiều webcam.

## Train và đánh giá

Cài `requirements.txt`. Dataset không nằm trong repo, xem `docs/dataset.md`. Mỗi bước là một file trong `scripts/`, nhận một file config trong `configs/`.
