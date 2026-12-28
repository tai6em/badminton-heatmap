"""
Tạo video demo ghép 2 khung hình song song:
- Bên trái: khung hình video gốc kèm bounding box, độ tin cậy, điểm chân dự đoán
  và thanh trạng thái góc máy.
- Bên phải: sân cầu lông 2D chuẩn BWF đúng tỉ lệ với heatmap (ô 10 cm, Gaussian, JET)
  cộng dồn theo thời gian thực, kèm chấm vị trí hiện tại và vệt di chuyển gần nhất.
"""

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from calibrate import COURT_L, COURT_W, get_bwf_court_segments
from heatmap import (
    CourtCanvasConfig,
    create_court_background,
    render_heatmap_on_court,
)
from process_video import (
    MainCameraFilter,
    PLAYER_CLASSES,
    load_court_calibration,
    pixel_to_court,
    run_detector_batch,
)
from train import build_model

PLAYER_COLORS = {
    "vdv_gan": (0, 255, 80),    # Xanh lá sáng (BGR)
    "vdv_xa": (255, 220, 0),    # Xanh lơ / cyan sáng (BGR)
}


def draw_court_outline_on_frame(frame: np.ndarray, H_court_to_img: np.ndarray) -> None:
    """Vẽ mảnh 4 đường biên ngoài sân lên khung hình trái để dễ đối chiếu vùng hiệu chuẩn."""
    for p1, p2, kind in get_bwf_court_segments():
        if kind != "outer":
            continue
        pts = cv2.perspectiveTransform(
            np.array([[p1], [p2]], dtype=np.float32), H_court_to_img
        ).reshape(2, 2)
        cv2.line(
            frame,
            tuple(np.round(pts[0]).astype(int)),
            tuple(np.round(pts[1]).astype(int)),
            (80, 200, 80),
            1,
            cv2.LINE_AA,
        )


def draw_left_panel(
    frame_bgr: np.ndarray,
    is_main: bool,
    detections: dict[str, dict],
    timestamp: float,
    total_samples: int,
    target_h: int,
    H_court_to_img: np.ndarray | None = None,
) -> np.ndarray:
    """Vẽ bounding box, điểm chân và thanh trạng thái lên khung hình bên trái."""
    vis = frame_bgr.copy()
    if is_main and H_court_to_img is not None:
        draw_court_outline_on_frame(vis, H_court_to_img)

    for player, det in detections.items():
        color = PLAYER_COLORS[player]
        x1, y1, x2, y2 = map(int, np.round(det["box"]))
        score = det["score"]
        fu, fv = int(round(det["foot_px"][0])), int(round(det["foot_px"][1]))
        xm, ym = det["pos_m"]

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        cv2.circle(vis, (fu, fv), 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (fu, fv), 7, color, 2, cv2.LINE_AA)

        lbl = f"{player} {score:.2f} ({xm:.1f}m, {ym:.1f}m)"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ty = max(th + 8, y1 - 6)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), (20, 20, 20), -1)
        cv2.putText(
            vis, lbl, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA
        )

    # Co giãn đúng chiều cao target_h, giữ nguyên tỉ lệ khung hình gốc
    oh, ow = vis.shape[:2]
    scale = target_h / float(oh)
    target_w = int(round(ow * scale))
    if target_w % 2 != 0:
        target_w += 1
    if oh != target_h:
        vis = cv2.resize(vis, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Thanh HUD trên cùng (tạo nền bán trong suốt)
    hud_h = 44
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (vis.shape[1], hud_h), (18, 22, 20), -1)
    vis = cv2.addWeighted(overlay, 0.72, vis, 0.28, 0.0)

    mm = int(timestamp // 60)
    ss = timestamp - mm * 60
    status_txt = "MAIN CAM" if is_main else "NON-MAIN CAM (HEATMAP PAUSED)"
    status_col = (0, 255, 100) if is_main else (0, 140, 255)
    cv2.putText(
        vis,
        f"Time: {mm:02d}:{ss:05.2f}  |  {status_txt}",
        (14, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_col,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Samples: {total_samples}",
        (vis.shape[1] - 185, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return vis


def build_right_panel(
    hist_total: np.ndarray,
    cfg: CourtCanvasConfig,
    base_court: np.ndarray,
    trails: dict[str, deque],
    current_pos: dict[str, tuple[float, float]],
    target_h: int,
    sigma_m: float,
    alpha_max: float,
    n_gan: int,
    n_xa: int,
) -> np.ndarray:
    """Vẽ sân 2D kèm heatmap cộng dồn, vệt di chuyển gần nhất và thanh màu JET."""
    court_img = render_heatmap_on_court(
        hist=hist_total,
        cfg=cfg,
        sigma_m=sigma_m,
        clip_percentile=99.5,
        alpha_max=alpha_max,
        base_court=base_court,
    )

    # Vẽ vệt di chuyển ngắn (trail) và vị trí tức thời trên mặt sân 2D
    for player in ("vdv_gan", "vdv_xa"):
        color = PLAYER_COLORS[player]
        pts = list(trails[player])
        if len(pts) >= 2:
            for i in range(1, len(pts)):
                p0 = cfg.m_to_px(pts[i - 1][0], pts[i - 1][1])
                p1 = cfg.m_to_px(pts[i][0], pts[i][1])
                thickness = 2 if i < len(pts) - 4 else 3
                cv2.line(court_img, p0, p1, color, thickness, cv2.LINE_AA)

        if player in current_pos:
            cx, cy = cfg.m_to_px(current_pos[player][0], current_pos[player][1])
            cv2.circle(court_img, (cx, cy), 9, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(court_img, (cx, cy), 6, color, -1, cv2.LINE_AA)
            cv2.circle(court_img, (cx, cy), 10, (20, 20, 20), 1, cv2.LINE_AA)

    # Bố cục khung phải khớp đúng chiều cao target_h, bảo toàn tỉ lệ sân 6.1 x 13.4
    header_h = 56
    footer_h = 34
    cb_w = 56
    pad = 8
    avail_h = target_h - header_h - footer_h - 2 * pad
    scale = avail_h / float(court_img.shape[0])
    disp_w = int(round(court_img.shape[1] * scale))
    disp_h = avail_h

    court_disp = cv2.resize(court_img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    panel_w = disp_w + cb_w + 2 * pad
    if panel_w % 2 != 0:
        panel_w += 1

    panel = np.full((target_h, panel_w, 3), (24, 28, 26), dtype=np.uint8)
    panel[header_h + pad : header_h + pad + disp_h, pad : pad + disp_w] = court_disp

    # Tiêu đề khung phải
    cv2.putText(
        panel,
        "2D Court Heatmap (Live)",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Bin: 10cm | Gan: {n_gan} | Xa: {n_xa}",
        (12, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (185, 205, 190),
        1,
        cv2.LINE_AA,
    )

    # Thanh màu JET gọn bên phải sân
    bx = pad + disp_w + 14
    bw = 16
    by1 = header_h + pad + 26
    by2 = header_h + pad + disp_h - 26
    bh = max(30, by2 - by1)
    grad = np.repeat(np.linspace(255, 0, bh, dtype=np.uint8).reshape(bh, 1), bw, axis=1)
    panel[by1 : by1 + bh, bx : bx + bw] = cv2.applyColorMap(grad, cv2.COLORMAP_JET)
    cv2.rectangle(panel, (bx, by1), (bx + bw, by1 + bh), (210, 210, 210), 1)
    cv2.putText(panel, "Hi", (bx, by1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(panel, "Lo", (bx, by1 + bh + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)

    # Chú thích màu 2 VĐV dưới cùng
    fy = target_h - 12
    cv2.circle(panel, (18, fy - 4), 5, PLAYER_COLORS["vdv_gan"], -1, cv2.LINE_AA)
    cv2.putText(panel, "vdv_gan", (30, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.circle(panel, (125, fy - 4), 5, PLAYER_COLORS["vdv_xa"], -1, cv2.LINE_AA)
    cv2.putText(panel, "vdv_xa", (137, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA)

    return panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tạo video demo ghép: trái là khung hình có bbox, phải là sân 2D heatmap cộng dồn."
    )
    parser.add_argument("--video", type=Path, required=True, help="Đường dẫn video trận đấu đầu vào.")
    parser.add_argument("--model", type=Path, required=True, help="Đường dẫn state_dict best_model.pth.")
    parser.add_argument("--court", type=Path, required=True, help="Đường dẫn file court.json.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/demo.mp4"),
        help="Đường dẫn video MP4 đầu ra (mặc định: outputs/demo.mp4).",
    )
    parser.add_argument("--out_fps", type=float, default=10.0, help="Tốc độ khung hình xử lý & xuất video (mặc định: 10.0).")
    parser.add_argument("--out_height", type=int, default=720, help="Chiều cao video ghép đầu ra tính bằng pixel (mặc định: 720).")
    parser.add_argument("--start_sec", type=float, default=0.0, help="Thời điểm bắt đầu cắt demo tính bằng giây (mặc định: 0).")
    parser.add_argument("--max_seconds", type=float, default=60.0, help="Độ dài tối đa của video demo (giây, mặc định: 60; nhập 0 để chạy hết video).")
    parser.add_argument("--score_thresh", type=float, default=0.5, help="Ngưỡng điểm bbox (mặc định: 0.5).")
    parser.add_argument("--margin_m", type=float, default=1.0, help="Loại điểm ngoài sân quá margin_m mét (mặc định: 1.0).")
    parser.add_argument("--median_window", type=int, default=5, help="Cửa sổ lọc median trực tuyến (mặc định: 5).")
    parser.add_argument("--sigma_m", type=float, default=0.35, help="Độ lệch chuẩn Gaussian cho heatmap (mặc định: 0.35 m).")
    parser.add_argument("--trail_len", type=int, default=15, help="Số bước lưu vệt di chuyển gần nhất (mặc định: 15).")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size suy luận GPU (mặc định: 4).")
    parser.add_argument("--line_white_thresh", type=float, default=0.45, help="Ngưỡng trắng vạch sân cho bộ lọc góc máy.")
    parser.add_argument(
        "--skip_non_main",
        action="store_true",
        help="Bỏ hẳn các khung hình không phải góc máy chính khỏi video demo (mặc định giữ lại và tạm dừng cộng dồn).",
    )
    parser.add_argument("--no_amp", action="store_true", help="Tắt FP16 AMP trên GPU.")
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

    target_h = args.out_height if args.out_height % 2 == 0 else args.out_height + 1

    H_i2c, H_c2i, court_w, court_l = load_court_calibration(args.court, frame_w, frame_h)
    cam_filter = MainCameraFilter(
        H_court_to_img=H_c2i,
        frame_w=frame_w,
        frame_h=frame_h,
        line_white_thresh=args.line_white_thresh,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    model = build_model(num_classes=3, pretrained=False)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    cfg = CourtCanvasConfig(
        court_w=court_w,
        court_l=court_l,
        margin_m=args.margin_m,
        bin_size_m=0.10,
        px_per_m=60,
    )
    base_court = create_court_background(cfg)
    hist_total = np.zeros((cfg.n_bins_y, cfg.n_bins_x), dtype=np.float32)

    med_buffers = {
        "vdv_gan": deque(maxlen=max(1, args.median_window)),
        "vdv_xa": deque(maxlen=max(1, args.median_window)),
    }
    trails = {
        "vdv_gan": deque(maxlen=max(1, args.trail_len)),
        "vdv_xa": deque(maxlen=max(1, args.trail_len)),
    }
    last_valid_time = {"vdv_gan": -1e9, "vdv_xa": -1e9}
    counts = {"vdv_gan": 0, "vdv_xa": 0}
    max_gap_sec = max(0.6, 6.0 / args.out_fps)

    start_frame = max(0, int(round(args.start_sec * orig_fps)))
    if args.max_seconds is not None and args.max_seconds > 0:
        end_frame = min(total_frames, start_frame + int(round(args.max_seconds * orig_fps)))
    else:
        end_frame = total_frames

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    step = max(1.0, orig_fps / args.out_fps)
    est_frames = max(1, int((end_frame - start_frame) / step))
    print(
        f"Tạo video demo từ {args.start_sec:.1f}s -> {end_frame / orig_fps:.1f}s "
        f"(~{est_frames} khung ở {args.out_fps:.1f} FPS, thiết bị: {device})..."
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer: cv2.VideoWriter | None = None

    chunk_items: list[dict] = []
    written = 0
    sampled = 0
    frame_idx = start_frame
    next_sample_f = float(start_frame)
    t0 = time.time()

    def process_chunk() -> None:
        nonlocal writer, written
        if not chunk_items:
            return

        # Gom các khung góc máy chính trong chunk để chạy suy luận theo batch
        main_indices = [i for i, item in enumerate(chunk_items) if item["is_main"]]
        preds_map: dict[int, dict[str, np.ndarray]] = {}
        if main_indices:
            main_frames = [chunk_items[i]["frame"] for i in main_indices]
            preds_list = run_detector_batch(model, main_frames, device, use_amp)
            for idx_in_chunk, pred in zip(main_indices, preds_list):
                preds_map[idx_in_chunk] = pred

        # Vẽ và ghi video theo đúng thứ tự thời gian
        for i, item in enumerate(chunk_items):
            frame = item["frame"]
            ts = item["time"]
            is_main = item["is_main"]

            detections: dict[str, dict] = {}
            current_pos: dict[str, tuple[float, float]] = {}

            if is_main and i in preds_map:
                pred = preds_map[i]
                boxes, scores, labels = pred["boxes"], pred["scores"], pred["labels"]

                for cls_id, player in PLAYER_CLASSES.items():
                    mask = (labels == cls_id) & (scores >= args.score_thresh)
                    if not np.any(mask):
                        continue
                    c_boxes = boxes[mask]
                    c_scores = scores[mask]
                    best = int(np.argmax(c_scores))
                    box = c_boxes[best]
                    score = float(c_scores[best])

                    fu = 0.5 * (float(box[0]) + float(box[2]))
                    fv = float(box[3])
                    xm, ym = pixel_to_court(fu, fv, H_i2c)

                    if (
                        -args.margin_m <= xm <= court_w + args.margin_m
                        and -args.margin_m <= ym <= court_l + args.margin_m
                    ):
                        # Ngắt bộ đệm nếu vừa qua đoạn replay/chuyển cảnh
                        if ts - last_valid_time[player] > max_gap_sec:
                            med_buffers[player].clear()
                            trails[player].clear()

                        med_buffers[player].append((xm, ym))
                        last_valid_time[player] = ts

                        arr = np.array(med_buffers[player], dtype=np.float64)
                        sx, sy = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))

                        # Cộng dồn vào lưới histogram 2D (ô 10 cm)
                        bx = int(np.floor((sx - cfg.x_min) / cfg.bin_size_m))
                        by = int(np.floor((sy - cfg.y_min) / cfg.bin_size_m))
                        bx = max(0, min(cfg.n_bins_x - 1, bx))
                        by = max(0, min(cfg.n_bins_y - 1, by))
                        hist_total[by, bx] += 1.0
                        counts[player] += 1

                        trails[player].append((sx, sy))
                        current_pos[player] = (sx, sy)
                        detections[player] = {
                            "box": box,
                            "score": score,
                            "foot_px": (fu, fv),
                            "pos_m": (sx, sy),
                        }

            left_panel = draw_left_panel(
                frame_bgr=frame,
                is_main=is_main,
                detections=detections,
                timestamp=ts,
                total_samples=counts["vdv_gan"] + counts["vdv_xa"],
                target_h=target_h,
                H_court_to_img=H_c2i,
            )
            right_panel = build_right_panel(
                hist_total=hist_total,
                cfg=cfg,
                base_court=base_court,
                trails=trails,
                current_pos=current_pos,
                target_h=target_h,
                sigma_m=args.sigma_m,
                alpha_max=0.78,
                n_gan=counts["vdv_gan"],
                n_xa=counts["vdv_xa"],
            )

            divider = np.full((target_h, 4, 3), (60, 70, 65), dtype=np.uint8)
            combined = np.hstack([left_panel, divider, right_panel])

            if writer is None:
                out_h, out_w = combined.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(args.output), fourcc, args.out_fps, (out_w, out_h))
                if not writer.isOpened():
                    raise RuntimeError(f"Không khởi tạo được VideoWriter cho: {args.output}")
                print(f"Kích thước video đầu ra: {out_w}x{out_h} @ {args.out_fps:.1f} FPS")

            writer.write(combined)
            written += 1

        chunk_items.clear()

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

        sampled += 1
        ts = frame_idx / orig_fps
        is_main, _, _ = cam_filter.check(frame)

        if not (args.skip_non_main and not is_main):
            chunk_items.append({"frame": frame, "time": ts, "is_main": is_main})

        # Đủ batch khung góc máy chính (hoặc chunk đủ lớn) thì suy luận và ghi ra video
        n_main_in_chunk = sum(1 for it in chunk_items if it["is_main"])
        if n_main_in_chunk >= args.batch_size or len(chunk_items) >= args.batch_size * 3:
            process_chunk()

        if sampled % 100 == 0:
            elapsed = time.time() - t0
            pct = min(100.0, 100.0 * sampled / est_frames)
            print(
                f"  Tiến độ: {sampled}/{est_frames} ({pct:5.1f}%) | "
                f"đã ghi={written} khung | mẫu={counts['vdv_gan'] + counts['vdv_xa']} | {elapsed:.1f}s"
            )

        frame_idx += 1
        next_sample_f += step

    process_chunk()
    cap.release()
    if writer is not None:
        writer.release()

    elapsed = time.time() - t0
    print("\n=== HOÀN TẤT VIDEO DEMO ===")
    print(f"Đã ghi: {written} khung ({written / args.out_fps:.1f} giây video) trong {elapsed:.1f}s")
    print(f"Điểm cộng dồn: vdv_gan={counts['vdv_gan']}, vdv_xa={counts['vdv_xa']}")
    print(f"File đầu ra: {args.output}")


if __name__ == "__main__":
    main()