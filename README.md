\# Badminton Singles Movement Heatmap (PyTorch + Torchvision + OpenCV)



Hệ thống thị giác máy tính tạo bản đồ nhiệt (heatmap) vùng di chuyển 2D của 2 VĐV đánh đơn cầu lông từ video truyền hình góc máy cố định sau sân.



\## Đặc điểm \& Ràng buộc kỹ thuật

\- \*\*Không dùng YOLO/Ultralytics, MediaPipe hay mô hình pose có sẵn.\*\*

\- \*\*Mô hình phát hiện VĐV tự fine-tune:\*\* `fasterrcnn\_mobilenet\_v3\_large\_fpn` (`torchvision`) với 3 lớp (`0: nền`, `1: vdv\_gan`, `2: vdv\_xa`), huấn luyện từ nhãn định dạng COCO, chia `train/val/test` \*\*theo trận đấu\*\*, lưu thuần `state\_dict`.

\- \*\*Chạy tốt trên Google Colab GPU T4\*\* (hỗ trợ Mixed Precision FP16 AMP).

\- \*\*Hiệu chuẩn sân \& chiếu 2D:\*\* Homography 4 góc sân ngoài chuẩn BWF (`6.1 x 13.4 m`), lọc góc máy chính bằng cách chiếu ngược vạch sân trắng, trích xuất điểm chân (giữa cạnh đáy bbox), loại ngoại lai ngoài sân `> 1.0 m`, lọc trung vị (median filter).

\- \*\*Heatmap \& Đánh giá:\*\* Histogram 2D ô `10 cm`, làm mượt Gaussian, `COLORMAP\_JET` vẽ đè lên sân đủ vạch đúng tỉ lệ (hỗ trợ đổi sân theo thời điểm), so sánh định lượng (`mAP@0.5` và sai số vị trí chân theo `cm`) với baseline trừ nền \*\*MOG2\*\*.



\---



\## Cấu trúc thư mục



```text

badminton\_heatmap/

├── data/

│   ├── raw\_videos/          # Video các trận đấu (.mp4, .mkv, ...)

│   ├── frames/              # Ảnh trích xuất theo từng trận

│   └── annotations/         # File nhãn COCO (.json)

├── outputs/

│   ├── model/               # best\_model.pth, last\_model.pth, splits.json, test\_coco.json

│   ├── court.json           # Ma trận Homography 2 chiều \& tọa độ 4 góc sân

│   ├── court\_verify.jpg     # Ảnh kiểm chứng chiếu ngược \& top-down

│   ├── positions.csv        # Quỹ đạo chân theo thời gian (time,player,x,y)

│   ├── heatmaps/            # Ảnh heatmap từng VĐV \& ảnh ghép

│   ├── foot\_gt.json         # Điểm chân gán tay trên tập test

│   ├── eval\_results.json    # Báo cáo mAP@0.5 \& sai số chân (Faster R-CNN vs MOG2)

│   ├── eval\_vis/            # Ảnh đối chứng trực quan Faster R-CNN vs MOG2

│   └── demo\_60s.mp4         # Video demo ghép trái-phải

├── extract\_frames.py

├── train.py

├── calibrate.py

├── process\_video.py

├── heatmap.py

├── evaluate.py

├── demo.py

├── requirements.txt

└── README.md

