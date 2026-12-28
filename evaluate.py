"""
Đánh giá định lượng mô hình Faster R-CNN đã fine-tune và so sánh với baseline trừ nền MOG2:
1. Chỉ số phát hiện: mAP@0.5 (tổng thể, vdv_gan, vdv_xa).
2. Chỉ số định vị: sai số vị trí chân trên mặt sân thực (cm) — Mean, Median, P90, RMSE
   và tỉ lệ phát hiện thành công (Detection Rate %) so với điểm chân gán tay trên tập test
   (mặc định tối đa 100 ảnh test).
3. Tích hợp sẵn công cụ gán điểm chân thủ công (--annotate_feet) có kính lúp 4x để tạo
   file foot_gt.json trực tiếp trên các ảnh test.
4. Xuất báo cáo JSON (eval_results.json) và ảnh trực quan so sánh Faster R-CNN vs MOG2.
"""

import argparse
import contextlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from calibrate import COURT_L, COURT_W, draw_magnifier
from process_video import MainCameraFilter, load_court_calibration, pixel_to_court
from train import (
    build_model,
    compute_ap,
    compute_iou_matrix,
    parse_coco_annotations,
)

PLAYER_NAMES = {1: "vdv_gan", 2: "vdv_xa"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def select_test_records(
    records: list[dict],
    max_images: int,
    seed: int,
    only_with_objects: bool = True,
) -> list[dict]:
    """Chọn tối đa max_images ảnh test (mặc định 100 ảnh) một cách tái lập."""
    pool = [r for r in records if (len(r["objects"]) > 0 or not only_with_objects)]
    if not pool:
        pool = records
    if len(pool) <= max_images:
        return sorted(pool, key=lambda r: (r["match_id"], r["file_name"]))

    rng = random.Random(seed)
    chosen = rng.sample(pool, max_images)
    return sorted(chosen, key=lambda r: (r["match_id"], r["file_name"]))


def annotate_foot_points_interactive(
    records: list[dict],
    out_path: Path,
    max_display_w: int = 1280,
) -> None:
    """
    Công cụ click gán tay tọa độ điểm chân thật (ground truth) cho 2 VĐV trên tập test.
    - Hỗ trợ lưu tự động sau mỗi ảnh và tiếp tục (resume) nếu thoát giữa chừng.
    - Thứ tự click trên mỗi ảnh:
        1) Click chuột trái điểm chân VĐV gần (vdv_gan) -> điểm giữa 2 bàn chân tiếp sân.
        2) Click chuột trái điểm chân VĐV xa (vdv_xa).
    - Phím tắt:
        's' : đánh dấu VĐV hiện tại bị khuất / không có mặt (None)
        'z' hoặc chuột phải : hoàn tác 1 điểm
        'r' : làm lại ảnh hiện tại
        Enter / Space : lưu ảnh hiện tại và sang ảnh kế tiếp
        'q' / Esc : lưu tiến độ và thoát
    """
    existing: dict[str, dict] = {}
    if out_path.is_file():
        with open(out_path, "r", encoding="utf-8") as f:
            old = json.load(f)
        for item in old.get("annotations", []):
            existing[item["file_name"]] = item
        print(f"[RESUME] Đã nạp {len(existing)} ảnh gán điểm chân từ {out_path}.")

    def save_progress() -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "description": "Manual foot-point ground truth (pixel coordinates) on test images",
            "total_annotated": len(existing),
            "annotations": [existing[k] for k in sorted(existing.keys())],
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    todo = [r for r in records if r["file_name"] not in existing]
    if not todo:
        print(f"[OK] Tất cả {len(records)} ảnh test đã được gán điểm chân trong {out_path}.")
        return

    print(f"Bắt đầu gán điểm chân thủ công: còn {len(todo)}/{len(records)} ảnh.")
    print("  - Click 1: điểm chân vdv_gan | Click 2: điểm chân vdv_xa")
    print("  - Phím 's': bỏ qua VĐV hiện tại | 'z'/R-Click: hoàn tác | Enter/Space: ảnh kế | 'q': lưu & thoát")

    win_name = "Annotate Foot Points (1: vdv_gan -> 2: vdv_xa)"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    stop_all = False
    for idx, rec in enumerate(todo, start=1):
        frame = cv2.imread(rec["image_path"])
        if frame is None:
            print(f"[CẢNH BÁO] Không đọc được ảnh: {rec['image_path']}")
            continue

        oh, ow = frame.shape[:2]
        disp_scale = min(1.0, max_display_w / float(ow))
        # Lưu 2 slot lần lượt cho [vdv_gan, vdv_xa]; mỗi phần tử là (u, v) hoặc None nếu skip
        slots: list[tuple[float, float] | None] = []
        cursor_orig = (ow // 2, oh // 2)

        def on_mouse(event, x, y, flags, param):
            nonlocal cursor_orig
            ox = max(0.0, min(ow - 1.0, x / disp_scale))
            oy = max(0.0, min(oh - 1.0, y / disp_scale))
            cursor_orig = (int(round(ox)), int(round(oy)))
            if event == cv2.EVENT_LBUTTONDOWN and len(slots) < 2:
                slots.append((ox, oy))
            elif event == cv2.EVENT_RBUTTONDOWN and slots:
                slots.pop()

        cv2.setMouseCallback(win_name, on_mouse)

        while True:
            vis = frame.copy()
            # Vẽ nhẹ bbox GT làm gợi ý trực quan (nét mảnh)
            for obj in rec["objects"]:
                x1, y1, x2, y2 = map(int, obj["bbox_xyxy"])
                c = (0, 220, 0) if obj["label"] == 1 else (255, 200, 0)
                cv2.rectangle(vis, (x1, y1), (x2, y2), c, 1)

            # Vẽ các điểm chân đã click
            for s_idx, pt in enumerate(slots):
                if pt is None:
                    continue
                ipt = (int(round(pt[0])), int(round(pt[1])))
                color = (0, 255, 0) if s_idx == 0 else (255, 180, 0)
                lbl = "vdv_gan" if s_idx == 0 else "vdv_xa"
                cv2.circle(vis, ipt, 5, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(vis, ipt, 8, color, 2, cv2.LINE_AA)
                cv2.putText(
                    vis, lbl, (ipt[0] + 10, ipt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA
                )

            disp = (
                cv2.resize(vis, (int(round(ow * disp_scale)), int(round(oh * disp_scale))))
                if disp_scale < 1.0
                else vis
            )

            cv2.rectangle(disp, (0, 0), (disp.shape[1] - 180, 62), (20, 20, 20), -1)
            done_total = len(existing)
            if len(slots) == 0:
                msg = f"[{done_total + 1}/{len(records)}] Click chan VDV_GAN (hoac nhan 's' de bo qua)"
                col = (0, 255, 255)
            elif len(slots) == 1:
                msg = f"[{done_total + 1}/{len(records)}] Click chan VDV_XA (hoac nhan 's' de bo qua)"
                col = (255, 200, 0)
            else:
                msg = f"[{done_total + 1}/{len(records)}] Du 2 diem! Nhan Enter/Space de luu & tiep tuc"
                col = (0, 255, 0)

            cv2.putText(disp, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
            cv2.putText(
                disp,
                "L-Click: Chon | R-Click/z: Undo | s: Skip VDV | r: Reset | q: Save & Quit",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            draw_magnifier(disp, frame, cursor_orig, zoom=4, box_size=160)
            cv2.imshow(win_name, disp)

            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                stop_all = True
                break
            elif key == ord("z") and slots:
                slots.pop()
            elif key == ord("r"):
                slots.clear()
            elif key == ord("s") and len(slots) < 2:
                slots.append(None)
            elif key in (13, 10, 32):  # Enter hoặc Space
                if len(slots) < 2:
                    continue
                existing[rec["file_name"]] = {
                    "image_id": rec["image_id"],
                    "file_name": rec["file_name"],
                    "vdv_gan": [round(slots[0][0], 2), round(slots[0][1], 2)] if slots[0] is not None else None,
                    "vdv_xa": [round(slots[1][0], 2), round(slots[1][1], 2)] if slots[1] is not None else None,
                }
                save_progress()
                break

        if stop_all:
            break

    cv2.destroyAllWindows()
    save_progress()
    print(f"[OK] Đã lưu {len(existing)} ảnh gán điểm chân tại: {out_path}")


def build_mog2_court_roi_mask(
    frame_w: int,
    frame_h: int,
    H_court_to_img: np.ndarray,
    margin_m: float = 1.1,
) -> np.ndarray:
    """
    Tạo mặt nạ vùng sân hợp lệ cho MOG2 để loại bỏ chuyển động ngoài sân
    (khán giả, biển quảng cáo LED, trọng tài), đồng thời mở rộng lên phía trên
    để không cắt phần thân trên của vdv_xa.
    """
    corners_m = np.array(
        [
            [-margin_m, -margin_m],
            [COURT_W + margin_m, -margin_m],
            [COURT_W + margin_m, COURT_L + margin_m],
            [-margin_m, COURT_L + margin_m],
        ],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    poly = cv2.perspectiveTransform(corners_m, H_court_to_img).reshape(-1, 2)

    # Nâng 2 đỉnh phía xa lên thêm ~22% chiều cao ảnh để bao trọn thân người vdv_xa
    head_lift_px = 0.22 * frame_h
    poly[0, 1] = max(0.0, poly[0, 1] - head_lift_px)
    poly[1, 1] = max(0.0, poly[1, 1] - head_lift_px)
    poly[:, 0] = np.clip(poly[:, 0], 0, frame_w - 1)
    poly[:, 1] = np.clip(poly[:, 1], 0, frame_h - 1)

    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(poly).astype(np.int32), 255)
    return mask


class MOG2PlayerBaseline:
    """
    Baseline truyền thống không dùng Deep Learning:
    - Trừ nền bằng OpenCV MOG2 (BackgroundSubtractorMOG2) học nền tĩnh từ các khung góc máy chính.
    - Loại bỏ bóng đổ (shadow=127), lọc theo ROI mặt sân, xử lý hình thái học (open + close).
    - Tách contour -> bbox -> chiếu điểm chân sang mét để phân loại vdv_gan (y >= 6.7m)
      hay vdv_xa (y < 6.7m).
    """

    def __init__(
        self,
        H_img_to_court: np.ndarray,
        H_court_to_img: np.ndarray,
        frame_w: int,
        frame_h: int,
        var_threshold: float = 36.0,
        margin_m: float = 1.0,
    ):
        self.H_i2c = H_img_to_court
        self.H_c2i = H_court_to_img
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.margin_m = margin_m
        self.roi_mask = build_mog2_court_roi_mask(frame_w, frame_h, H_court_to_img, margin_m=margin_m + 0.1)

        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=250, varThreshold=var_threshold, detectShadows=True
        )
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 17))

    def warmup_from_video(
        self,
        video_path: Path,
        cam_filter: MainCameraFilter,
        max_bg_frames: int = 150,
    ) -> int:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được video để khởi tạo nền MOG2: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total // (max_bg_frames * 2))

        used = 0
        idx = 0
        while idx < total and used < max_bg_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if frame.shape[1] != self.frame_w or frame.shape[0] != self.frame_h:
                frame = cv2.resize(frame, (self.frame_w, self.frame_h))
            is_main, _, _ = cam_filter.check(frame)
            if is_main:
                self.subtractor.apply(frame, learningRate=-1)
                used += 1
            idx += step

        cap.release()
        return used

    def warmup_from_images(
        self,
        images_dir: Path,
        exclude_paths: set[Path],
        cam_filter: MainCameraFilter,
        max_bg_frames: int = 150,
    ) -> int:
        candidates = sorted(
            p
            for p in images_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.resolve() not in exclude_paths
        )
        if not candidates:
            return 0
        step = max(1, len(candidates) // max_bg_frames)
        used = 0
        for p in candidates[::step]:
            frame = cv2.imread(str(p))
            if frame is None:
                continue
            if frame.shape[1] != self.frame_w or frame.shape[0] != self.frame_h:
                frame = cv2.resize(frame, (self.frame_w, self.frame_h))
            is_main, _, _ = cam_filter.check(frame)
            if is_main:
                self.subtractor.apply(frame, learningRate=-1)
                used += 1
                if used >= max_bg_frames:
                    break
        return used

    def predict(self, frame_bgr: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        if frame_bgr.shape[1] != self.frame_w or frame_bgr.shape[0] != self.frame_h:
            frame_bgr = cv2.resize(frame_bgr, (self.frame_w, self.frame_h))

        raw_fg = self.subtractor.apply(frame_bgr, learningRate=0)
        # Chỉ giữ pixel chuyển động thực (255), bỏ bóng đổ (127)
        fg = np.where(raw_fg == 255, 255, 0).astype(np.uint8)
        fg = cv2.bitwise_and(fg, self.roi_mask)

        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel_open, iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.kernel_close, iterations=2)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        img_area = float(self.frame_w * self.frame_h)

        boxes = []
        scores = []
        labels = []

        for cnt in contours:
            c_area = cv2.contourArea(cnt)
            if c_area < 0.00035 * img_area or c_area > 0.15 * img_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bh < 22 or bw < 10:
                continue
            aspect = bh / float(bw)
            if aspect < 0.55 or aspect > 5.5:
                continue

            foot_u = x + 0.5 * bw
            foot_v = float(y + bh)
            xm, ym = pixel_to_court(foot_u, foot_v, self.H_i2c)

            if not (
                -self.margin_m <= xm <= COURT_W + self.margin_m
                and -self.margin_m <= ym <= COURT_L + self.margin_m
            ):
                continue

            label = 1 if ym >= (COURT_L / 2.0) else 2

            # Điểm xếp hạng heuristic (tỉ lệ khung hình người đứng + mật độ pixel chuyển động + kích thước)
            aspect_score = max(0.1, 1.0 - abs(aspect - 2.1) / 3.5)
            fill_score = min(1.0, c_area / max(1.0, float(bw * bh)))
            area_norm = min(1.0, c_area / (0.015 * img_area))
            score = float(np.clip(0.45 * area_norm + 0.35 * aspect_score + 0.20 * fill_score, 0.05, 0.99))

            boxes.append([float(x), float(y), float(x + bw), float(y + bh)])
            scores.append(score)
            labels.append(label)

        if boxes:
            pred = {
                "boxes": np.array(boxes, dtype=np.float32),
                "scores": np.array(scores, dtype=np.float32),
                "labels": np.array(labels, dtype=np.int64),
            }
        else:
            pred = {
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
                "labels": np.zeros((0,), dtype=np.int64),
            }
        return pred, fg


def compute_map50_from_predictions(
    records: list[dict],
    predictions_by_img: dict[int, dict[str, np.ndarray]],
    iou_thresh: float = 0.5,
    score_thresh: float = 0.05,
) -> dict[str, float]:
    """Tính mAP@0.5 chuẩn trên danh sách dự đoán đã suy luận sẵn (dùng chung cho mọi model)."""
    gt_by_cls: dict[int, dict[int, dict]] = {1: {}, 2: {}}
    preds_by_cls: dict[int, list[tuple[int, float, np.ndarray]]] = {1: [], 2: []}
    gt_counts = {1: 0, 2: 0}

    for rec in records:
        img_id = rec["image_id"]
        for c in (1, 2):
            c_boxes = np.array(
                [o["bbox_xyxy"] for o in rec["objects"] if o["label"] == c], dtype=np.float32
            ).reshape(-1, 4)
            gt_by_cls[c][img_id] = {
                "boxes": c_boxes,
                "matched": np.zeros(len(c_boxes), dtype=bool),
            }
            gt_counts[c] += len(c_boxes)

        pred = predictions_by_img.get(img_id)
        if pred is None or len(pred["boxes"]) == 0:
            continue

        keep = pred["scores"] >= score_thresh
        for box, score, label in zip(pred["boxes"][keep], pred["scores"][keep], pred["labels"][keep]):
            lbl = int(label)
            if lbl in preds_by_cls:
                preds_by_cls[lbl].append((img_id, float(score), box))

    aps = {}
    for c in (1, 2):
        n_gt = gt_counts[c]
        preds = sorted(preds_by_cls[c], key=lambda x: x[1], reverse=True)
        if n_gt == 0 or not preds:
            aps[c] = 0.0
            continue

        tp = np.zeros(len(preds), dtype=np.float32)
        fp = np.zeros(len(preds), dtype=np.float32)
        for i, (img_id, _, p_box) in enumerate(preds):
            gt_entry = gt_by_cls[c].get(img_id)
            if gt_entry is None or len(gt_entry["boxes"]) == 0:
                fp[i] = 1.0
                continue
            ious = compute_iou_matrix(p_box[None, :], gt_entry["boxes"])[0]
            best_idx = int(np.argmax(ious))
            if ious[best_idx] >= iou_thresh and not gt_entry["matched"][best_idx]:
                tp[i] = 1.0
                gt_entry["matched"][best_idx] = True
            else:
                fp[i] = 1.0

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / n_gt
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
        aps[c] = compute_ap(recalls, precisions)

    return {
        "mAP50": 0.5 * (aps[1] + aps[2]),
        "AP50_vdv_gan": aps[1],
        "AP50_vdv_xa": aps[2],
    }


def extract_top1_foot_per_class(
    pred: dict[str, np.ndarray], score_thresh: float
) -> dict[int, tuple[float, float, np.ndarray, float]]:
    """Mỗi lớp lấy đúng 1 box điểm cao nhất (>= score_thresh) và trả về điểm chân (u, v)."""
    out: dict[int, tuple[float, float, np.ndarray, float]] = {}
    boxes, scores, labels = pred["boxes"], pred["scores"], pred["labels"]
    for c in (1, 2):
        mask = (labels == c) & (scores >= score_thresh)
        if not np.any(mask):
            continue
        c_boxes = boxes[mask]
        c_scores = scores[mask]
        best = int(np.argmax(c_scores))
        b = c_boxes[best]
        u = 0.5 * (float(b[0]) + float(b[2]))
        v = float(b[3])
        out[c] = (u, v, b, float(c_scores[best]))
    return out


def compute_foot_error_metrics(
    records: list[dict],
    predictions_by_img: dict[int, dict[str, np.ndarray]],
    foot_gt_by_name: dict[str, dict[int, tuple[float, float]]],
    H_img_to_court: np.ndarray,
    score_thresh: float,
) -> dict:
    """Tính sai số vị trí chân (cm) trên mặt sân thực (6.1 x 13.4 m) cho tổng thể và từng VĐV."""
    errs_by_cls: dict[int, list[float]] = {1: [], 2: []}
    total_gt_by_cls: dict[int, int] = {1: 0, 2: 0}
    matched_by_cls: dict[int, int] = {1: 0, 2: 0}

    for rec in records:
        gt_feet = foot_gt_by_name.get(rec["file_name"], {})
        if not gt_feet:
            continue
        pred = predictions_by_img.get(rec["image_id"])
        top1 = extract_top1_foot_per_class(pred, score_thresh) if pred is not None else {}

        for c, (gt_u, gt_v) in gt_feet.items():
            total_gt_by_cls[c] += 1
            if c not in top1:
                continue
            pred_u, pred_v, _, _ = top1[c]
            gx, gy = pixel_to_court(gt_u, gt_v, H_img_to_court)
            px, py = pixel_to_court(pred_u, pred_v, H_img_to_court)
            err_cm = float(np.hypot(px - gx, py - gy) * 100.0)
            errs_by_cls[c].append(err_cm)
            matched_by_cls[c] += 1

    def summarize(vals: list[float], n_matched: int, n_total: int) -> dict[str, float | int]:
        det_rate = (100.0 * n_matched / n_total) if n_total > 0 else 0.0
        if not vals:
            return {
                "n_gt": n_total,
                "n_detected": n_matched,
                "det_rate_pct": round(det_rate, 2),
                "mean_cm": float("nan"),
                "median_cm": float("nan"),
                "p90_cm": float("nan"),
                "rmse_cm": float("nan"),
            }
        arr = np.array(vals, dtype=np.float64)
        return {
            "n_gt": n_total,
            "n_detected": n_matched,
            "det_rate_pct": round(det_rate, 2),
            "mean_cm": round(float(np.mean(arr)), 2),
            "median_cm": round(float(np.median(arr)), 2),
            "p90_cm": round(float(np.percentile(arr, 90)), 2),
            "rmse_cm": round(float(np.sqrt(np.mean(arr ** 2))), 2),
        }

    all_errs = errs_by_cls[1] + errs_by_cls[2]
    all_matched = matched_by_cls[1] + matched_by_cls[2]
    all_total = total_gt_by_cls[1] + total_gt_by_cls[2]

    return {
        "overall": summarize(all_errs, all_matched, all_total),
        "vdv_gan": summarize(errs_by_cls[1], matched_by_cls[1], total_gt_by_cls[1]),
        "vdv_xa": summarize(errs_by_cls[2], matched_by_cls[2], total_gt_by_cls[2]),
    }


def load_foot_ground_truth(
    records: list[dict], foot_gt_path: Path | None
) -> tuple[dict[str, dict[int, tuple[float, float]]], str]:
    """
    Nạp tọa độ điểm chân GT:
    - Ưu tiên file foot_gt.json gán tay.
    - Nếu chưa truyền --foot_gt, tạm lấy trung điểm cạnh đáy bbox GT trong COCO làm xấp xỉ.
    """
    gt_map: dict[str, dict[int, tuple[float, float]]] = {}

    if foot_gt_path is not None and foot_gt_path.is_file():
        with open(foot_gt_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data.get("annotations", []):
            fname = item["file_name"]
            entry: dict[int, tuple[float, float]] = {}
            if item.get("vdv_gan") is not None:
                entry[1] = (float(item["vdv_gan"][0]), float(item["vdv_gan"][1]))
            if item.get("vdv_xa") is not None:
                entry[2] = (float(item["vdv_xa"][0]), float(item["vdv_xa"][1]))
            if entry:
                gt_map[fname] = entry
        return gt_map, f"manual_foot_gt ({foot_gt_path})"

    # Fallback: lấy trung điểm cạnh đáy bbox GT từ COCO
    for rec in records:
        entry = {}
        for c in (1, 2):
            c_objs = [o for o in rec["objects"] if o["label"] == c]
            if c_objs:
                # Nếu có >1 box cùng lớp, chọn box lớn nhất
                best_obj = max(
                    c_objs,
                    key=lambda o: (o["bbox_xyxy"][2] - o["bbox_xyxy"][0])
                    * (o["bbox_xyxy"][3] - o["bbox_xyxy"][1]),
                )
                x1, y1, x2, y2 = best_obj["bbox_xyxy"]
                entry[c] = (0.5 * (x1 + x2), y2)
        if entry:
            gt_map[rec["file_name"]] = entry
    return gt_map, "coco_bbox_bottom_center_proxy (chua co foot_gt.json gan tay)"


def draw_comparison_panel(
    frame_bgr: np.ndarray,
    gt_feet: dict[int, tuple[float, float]],
    frcnn_pred: dict[str, np.ndarray],
    mog2_pred: dict[str, np.ndarray],
    H_i2c: np.ndarray,
    frcnn_thresh: float,
    mog2_thresh: float,
) -> np.ndarray:
    """Vẽ ảnh ghép so sánh trực quan Faster R-CNN (trái) và MOG2 (phải) cùng sai số chân (cm)."""

    def draw_one(title: str, pred: dict[str, np.ndarray], thresh: float) -> np.ndarray:
        vis = frame_bgr.copy()
        top1 = extract_top1_foot_per_class(pred, thresh)

        # Vẽ điểm chân GT (dấu X màu trắng viền đỏ)
        for c, (gu, gv) in gt_feet.items():
            gi = (int(round(gu)), int(round(gv)))
            cv2.drawMarker(vis, gi, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 3, cv2.LINE_AA)
            cv2.drawMarker(vis, gi, (255, 255, 255), cv2.MARKER_TILTED_CROSS, 12, 1, cv2.LINE_AA)

        err_texts = []
        for c, (pu, pv, box, score) in top1.items():
            color = (0, 255, 0) if c == 1 else (255, 200, 0)
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.circle(vis, (int(round(pu)), int(round(pv))), 6, color, -1, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"{PLAYER_NAMES[c]} {score:.2f}",
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
            if c in gt_feet:
                gu, gv = gt_feet[c]
                gx, gy = pixel_to_court(gu, gv, H_i2c)
                px, py = pixel_to_court(pu, pv, H_i2c)
                err_cm = float(np.hypot(px - gx, py - gy) * 100.0)
                cv2.line(
                    vis,
                    (int(round(gu)), int(round(gv))),
                    (int(round(pu)), int(round(pv))),
                    (0, 140, 255),
                    2,
                    cv2.LINE_AA,
                )
                err_texts.append(f"{PLAYER_NAMES[c]}: {err_cm:.1f}cm")

        cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (20, 20, 20), -1)
        header = f"{title} | " + (", ".join(err_texts) if err_texts else "No match")
        cv2.putText(vis, header, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2, cv2.LINE_AA)
        return vis

    left = draw_one("Faster R-CNN (Fine-tuned)", frcnn_pred, frcnn_thresh)
    right = draw_one("Baseline MOG2", mog2_pred, mog2_thresh)
    return np.hstack([left, right])


def format_cm(val: float) -> str:
    return "N/A" if np.isnan(val) else f"{val:.1f} cm"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Đánh giá mAP@0.5 và sai số vị trí chân (cm) của Faster R-CNN so với baseline MOG2."
    )
    parser.add_argument(
        "--test_coco",
        type=Path,
        required=True,
        help="File COCO JSON của tập test (vd: outputs/model/test_coco.json).",
    )
    parser.add_argument(
        "--images_dir",
        type=Path,
        required=True,
        help="Thư mục gốc chứa ảnh (vd: data/frames).",
    )
    parser.add_argument(
        "--court",
        type=Path,
        default=None,
        help="Đường dẫn file court.json (bắt buộc khi chạy đánh giá).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Đường dẫn state_dict best_model.pth (bắt buộc khi chạy đánh giá).",
    )
    parser.add_argument(
        "--foot_gt",
        type=Path,
        default=Path("outputs/foot_gt.json"),
        help="File JSON chứa tọa độ điểm chân gán tay (mặc định: outputs/foot_gt.json).",
    )
    parser.add_argument(
        "--annotate_feet",
        action="store_true",
        help="Mở giao diện click gán tay điểm chân trên tập ảnh test và lưu vào --foot_gt.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Video gốc của trận test để khởi tạo nền MOG2 (nếu không truyền sẽ tự học từ --images_dir).",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=100,
        help="Số lượng ảnh test tối đa để đánh giá / gán điểm chân (mặc định: 100).",
    )
    parser.add_argument("--score_thresh", type=float, default=0.5, help="Ngưỡng điểm Faster R-CNN khi tính sai số chân.")
    parser.add_argument("--mog2_thresh", type=float, default=0.15, help="Ngưỡng điểm MOG2 khi tính sai số chân.")
    parser.add_argument("--mog2_var_thresh", type=float, default=36.0, help="Tham số varThreshold của MOG2 (mặc định: 36).")
    parser.add_argument(
        "--output_json",
        type=Path,
        default=Path("outputs/eval_results.json"),
        help="File lưu kết quả đánh giá chi tiết (mặc định: outputs/eval_results.json).",
    )
    parser.add_argument(
        "--vis_dir",
        type=Path,
        default=Path("outputs/eval_vis"),
        help="Thư mục lưu ảnh so sánh trực quan Faster R-CNN vs MOG2 (tối đa 15 ảnh).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed chọn mẫu cố định.")
    parser.add_argument("--no_amp", action="store_true", help="Tắt FP16 AMP khi suy luận GPU.")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    records_all, _ = parse_coco_annotations(args.test_coco, args.images_dir)
    test_records = select_test_records(records_all, max_images=args.max_images, seed=args.seed)

    print(f"Tập test đã chọn: {len(test_records)} ảnh (yêu cầu tối đa: {args.max_images}).")
    if len(test_records) < args.max_images:
        print(
            f"[LƯU Ý] File {args.test_coco} hiện có {len(test_records)} ảnh (< {args.max_images}). "
            f"Khi bổ sung đủ nhiều trận đấu, tập test sẽ tự chọn đủ {args.max_images} ảnh."
        )

    # Chế độ 1: Gán điểm chân thủ công
    if args.annotate_feet:
        annotate_foot_points_interactive(test_records, args.foot_gt)
        return

    # Chế độ 2: Đánh giá định lượng Faster R-CNN vs MOG2
    if args.model is None or not args.model.is_file():
        raise FileNotFoundError("Cần truyền --model <best_model.pth> hợp lệ để chạy đánh giá.")
    if args.court is None or not args.court.is_file():
        raise FileNotFoundError("Cần truyền --court <court.json> hợp lệ để đổi sai số chân sang cm.")

    # Đọc kích thước ảnh test đầu tiên để chuẩn hóa Homography
    sample_img = cv2.imread(test_records[0]["image_path"])
    if sample_img is None:
        raise RuntimeError(f"Không đọc được ảnh mẫu: {test_records[0]['image_path']}")
    frame_h, frame_w = sample_img.shape[:2]

    H_i2c, H_c2i, _, _ = load_court_calibration(args.court, frame_w, frame_h)
    cam_filter = MainCameraFilter(H_court_to_img=H_c2i, frame_w=frame_w, frame_h=frame_h)

    # Nạp điểm chân GT (ưu tiên file gán tay)
    foot_gt_path = args.foot_gt if (args.foot_gt is not None and args.foot_gt.is_file()) else None
    foot_gt_map, foot_gt_source = load_foot_ground_truth(test_records, foot_gt_path)
    print(f"Nguồn điểm chân GT: {foot_gt_source} ({len(foot_gt_map)} ảnh có điểm chân)")
    if foot_gt_path is None:
        print(
            "  [GỢI Ý] Để đo đúng sai số so với điểm chân gán tay, hãy chạy trước:\n"
            f"          python evaluate.py --test_coco {args.test_coco} --images_dir {args.images_dir} "
            f"--foot_gt {args.foot_gt} --annotate_feet"
        )

    # 1) Nạp và chạy Faster R-CNN
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    model = build_model(num_classes=3, pretrained=False)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    print(f"\n[1/2] Đang đánh giá Faster R-CNN trên {len(test_records)} ảnh ({device})...")
    frcnn_preds: dict[int, dict[str, np.ndarray]] = {}
    loaded_frames: dict[int, np.ndarray] = {}

    t0 = time.time()
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if use_amp
        else contextlib.nullcontext()
    )
    for rec in test_records:
        bgr = cv2.imread(rec["image_path"])
        if bgr is None:
            continue
        loaded_frames[rec["image_id"]] = bgr
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(device)
        with amp_ctx:
            out = model([tensor])[0]
        frcnn_preds[rec["image_id"]] = {
            "boxes": out["boxes"].detach().cpu().numpy(),
            "scores": out["scores"].detach().cpu().numpy(),
            "labels": out["labels"].detach().cpu().numpy(),
        }
    frcnn_sec = time.time() - t0
    frcnn_fps = len(loaded_frames) / max(frcnn_sec, 1e-6)

    # 2) Khởi tạo nền và chạy Baseline MOG2
    print(f"\n[2/2] Đang khởi tạo nền và đánh giá Baseline MOG2...")
    mog2 = MOG2PlayerBaseline(
        H_img_to_court=H_i2c,
        H_court_to_img=H_c2i,
        frame_w=frame_w,
        frame_h=frame_h,
        var_threshold=args.mog2_var_thresh,
    )
    if args.video is not None and args.video.is_file():
        n_bg = mog2.warmup_from_video(args.video, cam_filter, max_bg_frames=150)
        print(f"  - MOG2 đã học nền tĩnh từ {n_bg} khung góc máy chính trong video {args.video.name}.")
    else:
        exclude = {Path(r["image_path"]).resolve() for r in test_records}
        n_bg = mog2.warmup_from_images(args.images_dir, exclude, cam_filter, max_bg_frames=150)
        print(f"  - MOG2 đã học nền tĩnh từ {n_bg} ảnh góc máy chính (ngoài tập test) trong {args.images_dir}.")
        if n_bg < 15:
            print("  [CẢNH BÁO] Ít ảnh khởi tạo nền cho MOG2; nên truyền thêm --video để nền MOG2 ổn định nhất.")

    mog2_preds: dict[int, dict[str, np.ndarray]] = {}
    t1 = time.time()
    for rec in test_records:
        bgr = loaded_frames.get(rec["image_id"])
        if bgr is None:
            continue
        pred, _ = mog2.predict(bgr)
        mog2_preds[rec["image_id"]] = pred
    mog2_sec = time.time() - t1
    mog2_fps = len(loaded_frames) / max(mog2_sec, 1e-6)

    # 3) Tính các chỉ số đánh giá
    frcnn_map = compute_map50_from_predictions(test_records, frcnn_preds, iou_thresh=0.5, score_thresh=0.05)
    mog2_map = compute_map50_from_predictions(test_records, mog2_preds, iou_thresh=0.5, score_thresh=0.05)

    frcnn_foot = compute_foot_error_metrics(
        test_records, frcnn_preds, foot_gt_map, H_i2c, score_thresh=args.score_thresh
    )
    mog2_foot = compute_foot_error_metrics(
        test_records, mog2_preds, foot_gt_map, H_i2c, score_thresh=args.mog2_thresh
    )

    # 4) In bảng so sánh
    print("\n" + "=" * 86)
    print(f"KẾT QUẢ ĐÁNH GIÁ TRÊN {len(test_records)} ẢNH TEST (GT chân: {foot_gt_source})")
    print("=" * 86)
    header = f"{'Chỉ số':<32} | {'Faster R-CNN (Fine-tune)':>24} | {'Baseline MOG2':>22}"
    print(header)
    print("-" * 86)
    rows_print = [
        ("mAP@0.5 (Tổng thể)", f"{frcnn_map['mAP50']:.4f}", f"{mog2_map['mAP50']:.4f}"),
        ("  - AP@0.5 vdv_gan", f"{frcnn_map['AP50_vdv_gan']:.4f}", f"{mog2_map['AP50_vdv_gan']:.4f}"),
        ("  - AP@0.5 vdv_xa", f"{frcnn_map['AP50_vdv_xa']:.4f}", f"{mog2_map['AP50_vdv_xa']:.4f}"),
        (
            "Tỉ lệ phát hiện chân (Tổng)",
            f"{frcnn_foot['overall']['det_rate_pct']:.1f}% ({frcnn_foot['overall']['n_detected']}/{frcnn_foot['overall']['n_gt']})",
            f"{mog2_foot['overall']['det_rate_pct']:.1f}% ({mog2_foot['overall']['n_detected']}/{mog2_foot['overall']['n_gt']})",
        ),
        (
            "Sai số chân Mean (Tổng)",
            format_cm(frcnn_foot["overall"]["mean_cm"]),
            format_cm(mog2_foot["overall"]["mean_cm"]),
        ),
        (
            "Sai số chân Median (Tổng)",
            format_cm(frcnn_foot["overall"]["median_cm"]),
            format_cm(mog2_foot["overall"]["median_cm"]),
        ),
        (
            "Sai số chân P90 (Tổng)",
            format_cm(frcnn_foot["overall"]["p90_cm"]),
            format_cm(mog2_foot["overall"]["p90_cm"]),
        ),
        (
            "Sai số chân RMSE (Tổng)",
            format_cm(frcnn_foot["overall"]["rmse_cm"]),
            format_cm(mog2_foot["overall"]["rmse_cm"]),
        ),
        (
            "  - Mean / Median vdv_gan",
            f"{format_cm(frcnn_foot['vdv_gan']['mean_cm'])} / {format_cm(frcnn_foot['vdv_gan']['median_cm'])}",
            f"{format_cm(mog2_foot['vdv_gan']['mean_cm'])} / {format_cm(mog2_foot['vdv_gan']['median_cm'])}",
        ),
        (
            "  - Mean / Median vdv_xa",
            f"{format_cm(frcnn_foot['vdv_xa']['mean_cm'])} / {format_cm(frcnn_foot['vdv_xa']['median_cm'])}",
            f"{format_cm(mog2_foot['vdv_xa']['mean_cm'])} / {format_cm(mog2_foot['vdv_xa']['median_cm'])}",
        ),
        ("Tốc độ xử lý (FPS)", f"{frcnn_fps:.1f} FPS", f"{mog2_fps:.1f} FPS"),
    ]
    for name, v1, v2 in rows_print:
        print(f"{name:<32} | {v1:>24} | {v2:>22}")
    print("=" * 86)

    # 5) Lưu ảnh so sánh trực quan (tối đa 15 ảnh rải đều)
    if args.vis_dir is not None:
        args.vis_dir.mkdir(parents=True, exist_ok=True)
        step_vis = max(1, len(test_records) // 15)
        saved_vis = 0
        for rec in test_records[::step_vis][:15]:
            img_id = rec["image_id"]
            if img_id not in loaded_frames:
                continue
            panel = draw_comparison_panel(
                frame_bgr=loaded_frames[img_id],
                gt_feet=foot_gt_map.get(rec["file_name"], {}),
                frcnn_pred=frcnn_preds[img_id],
                mog2_pred=mog2_preds[img_id],
                H_i2c=H_i2c,
                frcnn_thresh=args.score_thresh,
                mog2_thresh=args.mog2_thresh,
            )
            out_vis = args.vis_dir / f"compare_{Path(rec['file_name']).stem}.jpg"
            cv2.imwrite(str(out_vis), panel)
            saved_vis += 1
        print(f"[OK] Đã lưu {saved_vis} ảnh so sánh trực quan tại: {args.vis_dir}")

    # 6) Lưu JSON kết quả chi tiết
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "num_test_images": len(test_records),
        "foot_gt_source": foot_gt_source,
        "faster_rcnn": {
            "detection": frcnn_map,
            "foot_error": frcnn_foot,
            "fps": round(frcnn_fps, 2),
        },
        "mog2_baseline": {
            "detection": mog2_map,
            "foot_error": mog2_foot,
            "fps": round(mog2_fps, 2),
        },
    }
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[OK] Đã lưu báo cáo đánh giá tại: {args.output_json}")


if __name__ == "__main__":
    main()