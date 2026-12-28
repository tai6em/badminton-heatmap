"""
Xử lý video trận cầu lông để trích xuất quỹ đạo vị trí 2 VĐV (m) theo thời gian:
1. Đọc video ở tốc độ lấy mẫu 10 khung/giây (mặc định).
2. Lọc bỏ khung hình không phải góc máy chính (replay, cận cảnh, chuyển cảnh):
   chiếu ngược các vạch sân trắng từ court.json về ảnh và kiểm tra tỉ lệ màu trắng
   dọc vạch kết hợp kiểm tra nền sân bên trong không bị trắng xóa.
3. Chạy model Faster R-CNN MobileNetV3-Large-FPN đã fine-tune; mỗi lớp (vdv_gan, vdv_xa)
   chỉ lấy 1 bounding box có điểm tin cậy cao nhất (>= score_thresh).
4. Tính điểm chân = trung điểm cạnh đáy bbox -> biến đổi Homography sang mét.
5. Loại các điểm nằm ngoài sân 6.1 x 13.4 m quá 1.0 m.
6. Lọc nhiễu bằng bộ lọc trung vị (median filter) theo từng đoạn liên tục của mỗi VĐV.
7. Lưu kết quả vào positions.csv với các cột: time,player,x,y.
"""

import argparse
import contextlib
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from calibrate import COURT_L, COURT_W, get_bwf_court_segments
from train import build_model

PLAYER_CLASSES = {1: "vdv_gan", 2: "vdv_xa"}


def load_court_calibration(court_json: Path, frame_w: int, frame_h: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Đọc court.json và tự điều chỉnh ma trận Homography nếu độ phân giải video khác lúc hiệu chuẩn."""
    with open(court_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    court_w = float(data.get("court_width_m", COURT_W))
    court_l = float(data.get("court_length_m", COURT_L))
    H_i2c = np.array(data["H_img_to_court"], dtype=np.float64)
    H_c2i = np.array(data["H_court_to_img"], dtype=np.float64)

    cal_w = int(data.get("image_width", frame_w))
    cal_h = int(data.get("image_height", frame_h))
    if cal_w != frame_w or cal_h != frame_h:
        sx = frame_w / float(cal_w)
        sy = frame_h / float(cal_h)
        S = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_c2i = S @ H_c2i
        H_i2c = H_i2c @ np.linalg.inv(S)
        print(
            f"[THÔNG TIN] Đã tự co giãn Homography từ {cal_w}x{cal_h} sang {frame_w}x{frame_h}."
        )

    return H_i2c, H_c2i, court_w, court_l


def point_to_segment_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    seg_len2 = dx * dx + dy * dy
    if seg_len2 <= 1e-12:
        return float(np.hypot(px - x1, py - y1))
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg_len2))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return float(np.hypot(px - proj_x, py - proj_y))


class MainCameraFilter:
    """
    Kiểm tra khung hình có phải góc máy chính hay không bằng cách:
    - Chiếu ngược các vạch sân trắng (trừ đường lưới) sang tọa độ pixel trên ảnh.
    - Kiểm tra tỉ lệ màu trắng thực (S thấp, V cao) trên cả nửa sân xa và nửa sân gần.
    - Kiểm tra mặt sân bên trong không bị trắng xóa và có độ tương phản rõ so với vạch sân.
    """

    def __init__(
        self,
        H_court_to_img: np.ndarray,
        frame_w: int,
        frame_h: int,
        line_white_thresh: float = 0.45,
        max_interior_white: float = 0.25,
        white_v_min: int = 175,
        white_s_max: int = 55,
        line_tol_px: int = 4,
    ):
        self.H_c2i = H_court_to_img
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.line_white_thresh = line_white_thresh
        self.max_interior_white = max_interior_white
        self.white_v_min = white_v_min
        self.white_s_max = white_s_max
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * line_tol_px + 1, 2 * line_tol_px + 1)
        )

        # 1) Lấy mẫu dày dọc các vạch sân sơn trắng (bỏ đường lưới)
        painted_segments = [
            (p1, p2) for p1, p2, kind in get_bwf_court_segments() if kind != "net"
        ]
        line_pts_m = []
        step_m = 0.15
        for p1, p2 in painted_segments:
            length = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            n_pts = max(2, int(round(length / step_m)) + 1)
            xs = np.linspace(p1[0], p2[0], n_pts)
            ys = np.linspace(p1[1], p2[1], n_pts)
            line_pts_m.append(np.stack([xs, ys], axis=1))
        line_pts_m = np.vstack(line_pts_m).astype(np.float32)

        # 2) Lấy mẫu các điểm nền sân nằm cách mọi vạch trắng ít nhất 0.30 m
        interior_pts_m = []
        for x in np.linspace(0.7, COURT_W - 0.7, 10):
            for y in np.linspace(1.1, COURT_L - 1.1, 18):
                min_d = min(
                    point_to_segment_dist(x, y, p1[0], p1[1], p2[0], p2[1])
                    for p1, p2 in painted_segments
                )
                if min_d >= 0.30:
                    interior_pts_m.append([x, y])
        interior_pts_m = np.array(interior_pts_m, dtype=np.float32)

        # Chiếu ngược sang tọa độ pixel 1 lần duy nhất
        line_px = cv2.perspectiveTransform(line_pts_m.reshape(-1, 1, 2), self.H_c2i).reshape(-1, 2)
        int_px = cv2.perspectiveTransform(interior_pts_m.reshape(-1, 1, 2), self.H_c2i).reshape(-1, 2)

        line_px = np.round(line_px).astype(np.int32)
        int_px = np.round(int_px).astype(np.int32)

        valid_line = (
            (line_px[:, 0] >= 0)
            & (line_px[:, 0] < frame_w)
            & (line_px[:, 1] >= 0)
            & (line_px[:, 1] < frame_h)
        )
        valid_int = (
            (int_px[:, 0] >= 0)
            & (int_px[:, 0] < frame_w)
            & (int_px[:, 1] >= 0)
            & (int_px[:, 1] < frame_h)
        )
        line_px = line_px[valid_line]
        line_y_m = line_pts_m[valid_line, 1]
        int_px = int_px[valid_int]

        # Tách mặt nạ nửa sân xa / nửa sân gần để chặn cảnh cận cảnh chỉ dính 1 góc trắng
        self.far_line_mask = line_y_m < (COURT_L / 2.0)
        self.near_line_mask = line_y_m >= (COURT_L / 2.0)

        # Cắt sẵn ROI bao quanh sân để chuyển đổi HSV nhanh hơn
        all_px = np.vstack([line_px, int_px])
        pad = line_tol_px + 2
        self.x1 = max(0, int(all_px[:, 0].min()) - pad)
        self.y1 = max(0, int(all_px[:, 1].min()) - pad)
        self.x2 = min(frame_w, int(all_px[:, 0].max()) + pad + 1)
        self.y2 = min(frame_h, int(all_px[:, 1].max()) + pad + 1)

        self.line_rx = line_px[:, 0] - self.x1
        self.line_ry = line_px[:, 1] - self.y1
        self.int_rx = int_px[:, 0] - self.x1
        self.int_ry = int_px[:, 1] - self.y1

    def check(self, frame_bgr: np.ndarray) -> tuple[bool, float, float]:
        roi = frame_bgr[self.y1 : self.y2, self.x1 : self.x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white_mask = (
            (hsv[:, :, 1] <= self.white_s_max) & (hsv[:, :, 2] >= self.white_v_min)
        ).astype(np.uint8)

        dilated = cv2.dilate(white_mask, self.kernel, iterations=1)

        line_hits = dilated[self.line_ry, self.line_rx]
        line_ratio = float(line_hits.mean()) if len(line_hits) else 0.0
        far_ratio = float(line_hits[self.far_line_mask].mean()) if np.any(self.far_line_mask) else line_ratio
        near_ratio = float(line_hits[self.near_line_mask].mean()) if np.any(self.near_line_mask) else line_ratio
        interior_ratio = float(white_mask[self.int_ry, self.int_rx].mean()) if len(self.int_rx) else 0.0

        is_main = (
            (line_ratio >= self.line_white_thresh)
            and (far_ratio >= 0.25)
            and (near_ratio >= 0.25)
            and (interior_ratio <= self.max_interior_white)
            and ((line_ratio - interior_ratio) >= 0.25)
        )
        return is_main, line_ratio, interior_ratio

    def draw_debug(self, frame_bgr: np.ndarray, is_main: bool, line_ratio: float, int_ratio: float) -> np.ndarray:
        vis = frame_bgr.copy()
        for p1, p2, kind in get_bwf_court_segments():
            if kind == "net":
                continue
            pts = cv2.perspectiveTransform(
                np.array([[p1], [p2]], dtype=np.float32), self.H_c2i
            ).reshape(2, 2)
            color = (0, 255, 0) if is_main else (0, 0, 255)
            cv2.line(
                vis,
                tuple(np.round(pts[0]).astype(int)),
                tuple(np.round(pts[1]).astype(int)),
                color,
                2,
                cv2.LINE_AA,
            )
        label = (
            f"{'MAIN CAM' if is_main else 'DROPPED'} | "
            f"line_white={line_ratio:.2f} | interior_white={int_ratio:.2f}"
        )
        cv2.rectangle(vis, (0, 0), (620, 38), (20, 20, 20), -1)
        cv2.putText(
            vis,
            label,
            (10, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0) if is_main else (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        return vis


def pixel_to_court(u: float, v: float, H_img_to_court: np.ndarray) -> tuple[float, float]:
    pt = np.array([[[u, v]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H_img_to_court)[0, 0]
    return float(out[0]), float(out[1])


def rolling_median_1d(arr: np.ndarray, window: int) -> np.ndarray:
    """Lọc trung vị 1D với đệm biên (edge padding), đảm bảo window lẻ."""
    if window <= 1 or len(arr) < 3:
        return arr.copy()
    if window % 2 == 0:
        window += 1
    half = window // 2
    padded = np.pad(arr, (half, half), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.median(windows, axis=1)


def apply_median_filter_by_player(
    rows: list[dict],
    window: int,
    max_gap_sec: float = 0.55,
) -> list[dict]:
    """
    Lọc median riêng cho từng VĐV trên các đoạn thời gian liên tục
    (không lọc bắc cầu qua các khoảng nhảy cảnh/replay > max_gap_sec).
    """
    if window <= 1 or not rows:
        return rows

    filtered_all: list[dict] = []
    for player in ("vdv_gan", "vdv_xa"):
        p_rows = sorted((r for r in rows if r["player"] == player), key=lambda r: r["time"])
        if not p_rows:
            continue

        # Tách thành các đoạn liên tục theo thời gian
        segments: list[list[dict]] = [[p_rows[0]]]
        for r in p_rows[1:]:
            if (r["time"] - segments[-1][-1]["time"]) <= max_gap_sec:
                segments[-1].append(r)
            else:
                segments.append([r])

        for seg in segments:
            xs = np.array([r["x"] for r in seg], dtype=np.float64)
            ys = np.array([r["y"] for r in seg], dtype=np.float64)
            xs_med = rolling_median_1d(xs, window)
            ys_med = rolling_median_1d(ys, window)
            for r, xm, ym in zip(seg, xs_med, ys_med):
                filtered_all.append(
                    {
                        "time": r["time"],
                        "player": player,
                        "x": float(xm),
                        "y": float(ym),
                    }
                )

    filtered_all.sort(key=lambda r: (r["time"], r["player"]))
    return filtered_all


@torch.no_grad()
def run_detector_batch(
    model: torch.nn.Module,
    frames_bgr: list[np.ndarray],
    device: torch.device,
    use_amp: bool,
) -> list[dict[str, np.ndarray]]:
    tensors = []
    for bgr in frames_bgr:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(device, non_blocking=True)
        tensors.append(t)

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if use_amp
        else contextlib.nullcontext()
    )
    with amp_ctx:
        outputs = model(tensors)

    results = []
    for out in outputs:
        results.append(
            {
                "boxes": out["boxes"].detach().cpu().numpy(),
                "scores": out["scores"].detach().cpu().numpy(),
                "labels": out["labels"].detach().cpu().numpy(),
            }
        )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Xử lý video cầu lông (10 FPS), lọc góc máy chính và xuất positions.csv."
    )
    parser.add_argument("--video", type=Path, required=True, help="Đường dẫn file video trận đấu.")
    parser.add_argument("--model", type=Path, required=True, help="Đường dẫn file state_dict (best_model.pth).")
    parser.add_argument("--court", type=Path, required=True, help="Đường dẫn file court.json.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/positions.csv"),
        help="Đường dẫn file positions.csv đầu ra (mặc định: outputs/positions.csv).",
    )
    parser.add_argument("--sample_fps", type=float, default=10.0, help="Tốc độ xử lý khung/giây (mặc định: 10.0).")
    parser.add_argument("--score_thresh", type=float, default=0.5, help="Ngưỡng điểm tin cậy box (mặc định: 0.5).")
    parser.add_argument("--margin_m", type=float, default=1.0, help="Loại điểm ngoài sân quá margin_m mét (mặc định: 1.0).")
    parser.add_argument("--median_window", type=int, default=5, help="Kích thước cửa sổ lọc median (số lẻ, mặc định: 5).")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size khi suy luận (mặc định: 4).")
    parser.add_argument("--line_white_thresh", type=float, default=0.45, help="Ngưỡng tỉ lệ trắng trên vạch sân (mặc định: 0.45).")
    parser.add_argument("--max_interior_white", type=float, default=0.25, help="Ngưỡng tối đa tỉ lệ trắng mặt sân (mặc định: 0.25).")
    parser.add_argument("--white_v_min", type=int, default=175, help="Ngưỡng V tối thiểu của màu trắng (HSV, mặc định: 175).")
    parser.add_argument("--white_s_max", type=int, default=55, help="Ngưỡng S tối đa của màu trắng (HSV, mặc định: 55).")
    parser.add_argument("--line_tol_px", type=int, default=4, help="Bán kính dung sai vạch trắng tính theo pixel (mặc định: 4).")
    parser.add_argument("--start_sec", type=float, default=0.0, help="Thời điểm bắt đầu xử lý (giây, mặc định: 0).")
    parser.add_argument("--max_seconds", type=float, default=None, help="Giới hạn số giây xử lý (dùng khi muốn test nhanh).")
    parser.add_argument("--no_amp", action="store_true", help="Tắt FP16 AMP khi suy luận trên GPU.")
    parser.add_argument(
        "--debug_dir",
        type=Path,
        default=None,
        help="Tùy chọn thư mục lưu tối đa 10 ảnh mẫu kiểm tra lọc góc máy (kept/dropped).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.video.is_file():
        raise FileNotFoundError(f"Không tìm thấy video: {args.video}")
    if not args.model.is_file():
        raise FileNotFoundError(f"Không tìm thấy model: {args.model}")
    if not args.court.is_file():
        raise FileNotFoundError(f"Không tìm thấy court.json: {args.court}")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {args.video}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    if orig_fps <= 0:
        orig_fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    H_i2c, H_c2i, court_w, court_l = load_court_calibration(args.court, frame_w, frame_h)
    cam_filter = MainCameraFilter(
        H_court_to_img=H_c2i,
        frame_w=frame_w,
        frame_h=frame_h,
        line_white_thresh=args.line_white_thresh,
        max_interior_white=args.max_interior_white,
        white_v_min=args.white_v_min,
        white_s_max=args.white_s_max,
        line_tol_px=args.line_tol_px,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    model = build_model(num_classes=3, pretrained=False)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    print(f"Video: {args.video.name} ({frame_w}x{frame_h}, {orig_fps:.2f} FPS, {total_frames} frames)")
    print(f"Thiết bị: {device} | AMP: {use_amp} | Lấy mẫu: {args.sample_fps} FPS")

    start_frame = max(0, int(round(args.start_sec * orig_fps)))
    if args.max_seconds is not None:
        end_frame = min(total_frames, start_frame + int(round(args.max_seconds * orig_fps)))
    else:
        end_frame = total_frames

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    if args.debug_dir is not None:
        args.debug_dir.mkdir(parents=True, exist_ok=True)
    debug_kept = 0
    debug_dropped = 0

    step = max(1.0, orig_fps / args.sample_fps)
    next_sample_f = float(start_frame)
    frame_idx = start_frame

    sampled_count = 0
    main_cam_count = 0
    dropped_cam_count = 0
    kept_scores = []
    dropped_scores = []

    raw_rows: list[dict] = []
    out_of_bounds_count = 0
    batch_frames: list[np.ndarray] = []
    batch_times: list[float] = []

    t_start = time.time()
    est_total_samples = max(1, int((end_frame - start_frame) / step))

    def flush_batch() -> None:
        nonlocal out_of_bounds_count
        if not batch_frames:
            return
        preds = run_detector_batch(model, batch_frames, device, use_amp)
        for timestamp, pred in zip(batch_times, preds):
            boxes = pred["boxes"]
            scores = pred["scores"]
            labels = pred["labels"]

            for cls_id, player_name in PLAYER_CLASSES.items():
                mask = (labels == cls_id) & (scores >= args.score_thresh)
                if not np.any(mask):
                    continue
                cls_boxes = boxes[mask]
                cls_scores = scores[mask]
                best_idx = int(np.argmax(cls_scores))
                x1, y1, x2, y2 = cls_boxes[best_idx]

                # Điểm chân = trung điểm cạnh đáy bbox
                foot_u = 0.5 * (float(x1) + float(x2))
                foot_v = float(y2)
                x_m, y_m = pixel_to_court(foot_u, foot_v, H_i2c)

                # Loại điểm nằm ngoài sân quá margin_m (mặc định 1.0 m)
                if (
                    -args.margin_m <= x_m <= court_w + args.margin_m
                    and -args.margin_m <= y_m <= court_l + args.margin_m
                ):
                    raw_rows.append(
                        {
                            "time": timestamp,
                            "player": player_name,
                            "x": x_m,
                            "y": y_m,
                        }
                    )
                else:
                    out_of_bounds_count += 1

        batch_frames.clear()
        batch_times.clear()

    while frame_idx < end_frame:
        target_idx = int(round(next_sample_f))
        if frame_idx < target_idx:
            if not cap.grab():
                break
            frame_idx += 1
            continue

        ret, frame = cap.read()
        if not ret or frame is None:
            break

        sampled_count += 1
        timestamp = frame_idx / orig_fps
        is_main, line_ratio, int_ratio = cam_filter.check(frame)

        if is_main:
            main_cam_count += 1
            kept_scores.append(line_ratio)
            if args.debug_dir is not None and debug_kept < 5 and main_cam_count % 25 == 1:
                dbg = cam_filter.draw_debug(frame, True, line_ratio, int_ratio)
                cv2.imwrite(str(args.debug_dir / f"kept_{frame_idx:06d}.jpg"), dbg)
                debug_kept += 1

            batch_frames.append(frame)
            batch_times.append(timestamp)
            if len(batch_frames) >= args.batch_size:
                flush_batch()
        else:
            dropped_cam_count += 1
            dropped_scores.append(line_ratio)
            if args.debug_dir is not None and debug_dropped < 5 and dropped_cam_count % 15 == 1:
                dbg = cam_filter.draw_debug(frame, False, line_ratio, int_ratio)
                cv2.imwrite(str(args.debug_dir / f"dropped_{frame_idx:06d}.jpg"), dbg)
                debug_dropped += 1

        if sampled_count % 200 == 0:
            elapsed = time.time() - t_start
            pct = min(100.0, 100.0 * sampled_count / est_total_samples)
            print(
                f"  Tiến độ: {sampled_count}/{est_total_samples} ({pct:5.1f}%) | "
                f"góc chính={main_cam_count} | bỏ={dropped_cam_count} | {elapsed:.1f}s"
            )

        frame_idx += 1
        next_sample_f += step

    flush_batch()
    cap.release()

    # Lọc median theo từng VĐV (tự tách đoạn nếu có khoảng ngắt cảnh > 5.5 / sample_fps)
    max_gap_sec = max(0.5, 5.5 / args.sample_fps)
    final_rows = apply_median_filter_by_player(
        raw_rows, window=args.median_window, max_gap_sec=max_gap_sec
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "player", "x", "y"])
        for r in final_rows:
            writer.writerow([f"{r['time']:.3f}", r["player"], f"{r['x']:.4f}", f"{r['y']:.4f}"])

    total_time = time.time() - t_start
    n_gan = sum(1 for r in final_rows if r["player"] == "vdv_gan")
    n_xa = sum(1 for r in final_rows if r["player"] == "vdv_xa")

    print("\n=== TỔNG KẾT XỬ LÝ VIDEO ===")
    print(f"Tổng khung lấy mẫu (~{args.sample_fps} FPS): {sampled_count}")
    print(f"  - Góc máy chính giữ lại : {main_cam_count} ({100.0 * main_cam_count / max(1, sampled_count):.1f}%)")
    print(f"  - Góc máy khác bị loại  : {dropped_cam_count} ({100.0 * dropped_cam_count / max(1, sampled_count):.1f}%)")
    if kept_scores:
        print(f"  - Tỉ lệ trắng vạch (giữ): min={min(kept_scores):.2f}, median={np.median(kept_scores):.2f}, max={max(kept_scores):.2f}")
    if dropped_scores:
        print(f"  - Tỉ lệ trắng vạch (bỏ) : min={min(dropped_scores):.2f}, median={np.median(dropped_scores):.2f}, max={max(dropped_scores):.2f}")
    print(f"Số vị trí hợp lệ ghi ra CSV: {len(final_rows)} (vdv_gan={n_gan}, vdv_xa={n_xa})")
    print(f"Số điểm bị loại do ngoài sân > {args.margin_m} m: {out_of_bounds_count}")
    print(f"Thời gian xử lý: {total_time:.1f}s ({sampled_count / max(total_time, 1e-6):.1f} mẫu/giây)")
    print(f"Đã lưu kết quả tại: {args.output}")


if __name__ == "__main__":
    main()