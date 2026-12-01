# CLAUDE.md

Quy tắc cấu trúc thư mục và cấu hình của dự án, chốt với người dùng ngày 01/12/2026. Mọi phiên làm việc phải tuân theo; muốn đổi phải hỏi người dùng trước.

## Cấu trúc thư mục

```
Detect-and-Recognize-Persons-in-Images/
├── dataset/              (không đẩy) để trống; cấu trúc bên trong quyết định sau khi tải dataset về
├── configs/              mọi file config: config từng lần chạy + config riêng từng mô hình, để chung một chỗ
├── src/                  mã nguồn, mỗi thư mục là một tầng
│   ├── layer1_data/          đọc và chia dữ liệu
│   ├── layer2_preprocess/    làm rõ ảnh (enhance), tăng cường ảnh khi train (augmentation)
│   ├── layer3_detectors/     3 mô hình phát hiện người, cùng hàm predict()
│   │   ├── m1_hog_opencv/        HOG pretrained của OpenCV (bản gốc)
│   │   ├── m2_hog_svm/           HOG + SVM train lại trên dataset
│   │   └── m3_yolo/              YOLO fine-tune (bản cải tiến)
│   ├── layer4_postprocess/   đếm người, tracking (DeepSORT), Re-ID
│   ├── layer5_evaluation/    tính điểm các mô hình
│   ├── layer6_app/           giao diện demo
│   └── utils/                hàm dùng chung; có MỘT file khai báo mọi đường dẫn
├── scripts/              file bấm chạy: chuẩn bị dữ liệu, train, đánh giá, mở app
├── notebooks/            notebook Kaggle (gồm bước tạo symlink dataset)
├── checkpoints/          (không đẩy) mô hình đã train, mỗi lần train một thư mục kèm config.yaml của nó
├── logs/                 (không đẩy) log chi tiết từng lần chạy: từng khung hình, thời gian từng bước
├── benchmarks/           kết quả tổng hợp từng lần chạy (mAP, Rank-1, FPS...), có đẩy lên GitHub
├── reports/              (không đẩy) hình cho báo cáo
├── docs/                 để trống; CHỈ viết khi người dùng yêu cầu
├── .gitignore
├── requirements.txt
└── README.md
```

- Tên thư mục bằng tiếng Anh. Thư mục trong `src/` giữ tiền tố tầng `layerN_`.
- "(không đẩy)": nội dung bị chặn bởi `.gitignore`, chỉ giữ `.gitkeep`. Repo là public: không đẩy dataset, checkpoint, log, hình báo cáo.
- Phạm vi: đã bỏ phần optional E (nhận diện khuôn mặt bản thân) và F (cử chỉ tay). Không thêm thư mục hay code cho hai phần này.

## Quy tắc config

- File config (YAML) CHỈ chứa giá trị tham số và công tắc bật/tắt, ví dụ `enhance: true`, `imgsz: 640`, `reid_embedder: default`.
- File config KHÔNG chứa đường dẫn nào, kể cả đường dẫn tới dataset.
- File config KHÔNG chứa code hay biểu thức (sai: `imgsz: 640 if model == 'm3' else 320`). Code liên quan tự đọc giá trị và tự quyết định có thực hiện hay không.

## Quy tắc code (áp cho cả `scripts/` và `src/`)

- Không viết cứng giá trị tham số hay công tắc trong code; mọi giá trị chỉnh được đều đọc từ config. Code chỉ giữ hằng số không bao giờ đổi (ví dụ số kênh màu RGB là 3).
- File config cần đọc được truyền khi chạy lệnh, ví dụ: `python scripts/train.py configs/run_m3_enhance.yaml`.
- Mọi đường dẫn (`dataset/`, `checkpoints/`, `logs/`, `benchmarks/`, `reports/`) khai báo MỘT lần trong một file ở `src/utils/`; các tầng và script gọi tới file đó, không tự viết lại đường dẫn.
- Đường dẫn tính từ vị trí của repo, không viết cứng từ ổ đĩa (kiểu `C:\Users\...`), để chạy được cả trên Windows và Kaggle.

## Chạy trên Kaggle

- Dataset trên Kaggle nằm ở `/kaggle/input/<tên_dataset>/` (chỉ đọc). Notebook trong `notebooks/` tạo symlink từ `dataset/` của repo sang thư mục đó TRƯỚC khi train; code không đổi gì.
