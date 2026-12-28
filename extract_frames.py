"""
Trích xuất ngẫu nhiên ~250 khung hình cho mỗi trận đấu từ video truyền hình.
Tên file đầu ra luôn gắn tiền tố <ten_tran> để bước train.py tách train/val/test theo trận.
"""

import argparse
import random
import re
from pathlib import Path
import cv2

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm"}


def sanitize_name(name: str) -> str:
    """Chuẩn hóa tên trận (bỏ khoảng trắng/ký tự đặc biệt) để làm tiền tố file."""
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")


def get_video_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in VIDEO_EXTS:
            raise ValueError(f"Định dạng video không được hỗ trợ: {input_path.suffix}")
        return [input_path]
    if input_path.is_dir():
        videos = sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        )
        if not videos:
            raise FileNotFoundError(f"Không tìm thấy video nào trong: {input_path}")
        return videos
    raise FileNotFoundError(f"Đường dẫn không tồn tại: {input_path}")


def extract_from_video(
    video_path: Path,
    output_dir: Path,
    num_frames: int,
    seed: int,
    min_gap_sec: float,
    skip_start_sec: float,
    skip_end_sec: float,
    flat: bool,
    jpeg_quality: int,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[LỖI] Không mở được video: {video_path}")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        print(f"[CẢNH BÁO] Không đọc được tổng số frame của {video_path.name}, bỏ qua.")
        cap.release()
        return 0

    start_frame = min(int(skip_start_sec * fps), total_frames - 1)
    end_frame = max(start_frame + 1, total_frames - int(skip_end_sec * fps))

    # Tạo danh sách ứng viên cách nhau ít nhất min_gap_sec để tránh lấy 2 ảnh gần giống hệt nhau
    step = max(1, int(round(min_gap_sec * fps)))
    candidates = list(range(start_frame, end_frame, step))
    if len(candidates) < num_frames:
        candidates = list(range(start_frame, end_frame))

    k = min(num_frames, len(candidates))
    rng = random.Random(seed)
    # Sắp xếp tăng dần chỉ số frame để seek nhanh và ổn định hơn
    selected_indices = sorted(rng.sample(candidates, k))

    match_id = sanitize_name(video_path.stem)
    save_dir = output_dir if flat else (output_dir / match_id)
    save_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for idx in selected_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        filename = f"{match_id}__frame_{idx:06d}.jpg"
        out_path = save_dir / filename
        ok = cv2.imwrite(
            str(out_path),
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
        )
        if ok:
            saved += 1

    cap.release()
    duration_min = (total_frames / fps) / 60.0
    print(
        f"[OK] {video_path.name} ({duration_min:.1f} phút, {fps:.1f} FPS, {total_frames} frames) "
        f"-> Đã lưu {saved}/{k} ảnh vào {save_dir}"
    )
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trích xuất ngẫu nhiên ảnh từ video các trận cầu lông."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Đường dẫn tới 1 file video hoặc thư mục chứa nhiều video trận đấu.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/frames"),
        help="Thư mục lưu ảnh đầu ra (mặc định: data/frames).",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=250,
        help="Số lượng ảnh trích xuất cho mỗi trận (mặc định: 250).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed ngẫu nhiên để tái lập kết quả (mặc định: 42).",
    )
    parser.add_argument(
        "--min_gap_sec",
        type=float,
        default=1.0,
        help="Khoảng cách tối thiểu (giây) giữa 2 frame ứng viên (mặc định: 1.0).",
    )
    parser.add_argument(
        "--skip_start_sec",
        type=float,
        default=10.0,
        help="Bỏ qua bao nhiêu giây đầu video (intro/logo) (mặc định: 10.0).",
    )
    parser.add_argument(
        "--skip_end_sec",
        type=float,
        default=10.0,
        help="Bỏ qua bao nhiêu giây cuối video (outro) (mặc định: 10.0).",
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Lưu tất cả ảnh vào chung 1 thư mục (tiện upload lên CVAT/Roboflow).",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=95,
        help="Chất lượng ảnh JPEG 1-100 (mặc định: 95).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    videos = get_video_files(args.input)
    print(f"Tìm thấy {len(videos)} video. Bắt đầu trích xuất...")

    total_saved = 0
    for i, video_path in enumerate(videos):
        # Dịch seed theo từng trận nhưng vẫn tái lập hoàn toàn
        total_saved += extract_from_video(
            video_path=video_path,
            output_dir=args.output,
            num_frames=args.num_frames,
            seed=args.seed + i,
            min_gap_sec=args.min_gap_sec,
            skip_start_sec=args.skip_start_sec,
            skip_end_sec=args.skip_end_sec,
            flat=args.flat,
            jpeg_quality=args.quality,
        )

    print(f"Hoàn tất! Tổng số ảnh đã trích xuất: {total_saved}")


if __name__ == "__main__":
    main()