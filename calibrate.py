"""
Hiệu chuẩn sân cầu lông (camera calibration bằng Homography):
- Click 4 góc sân ngoài theo đúng thứ tự:
    1. xa-trai  -> (0.0,  0.0) m
    2. xa-phai  -> (6.1,  0.0) m
    3. gan-phai -> (6.1, 13.4) m
    4. gan-trai -> (0.0, 13.4) m
- Tính ma trận Homography 2 chiều (ảnh <-> sân 6.1 x 13.4 m).
- Chiếu ngược toàn bộ vạch sân chuẩn BWF lên ảnh để kiểm tra trực quan ngay khi click xong.
- Lưu kết quả vào court.json và ảnh kiểm chứng court_verify.jpg.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COURT_W = 6.1
COURT_L = 13.4
CORNER_ORDER = ["xa_trai", "xa_phai", "gan_phai", "gan_trai"]
CORNER_LABELS = [
    "1: Xa-Trai (0.0, 0.0)",
    "2: Xa-Phai (6.1, 0.0)",
    "3: Gan-Phai (6.1, 13.4)",
    "4: Gan-Trai (0.0, 13.4)",
]
COURT_POINTS_M = np.array(
    [
        [0.0, 0.0],
        [COURT_W, 0.0],
        [COURT_W, COURT_L],
        [0.0, COURT_L],
    ],
    dtype=np.float32,
)
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm"}


def get_bwf_court_segments() -> list[tuple[tuple[float, float], tuple[float, float], str]]:
    """
    Trả về danh sách các đoạn thẳng vạch sân cầu lông chuẩn BWF (đơn vị: mét).
    Gốc (0, 0) ở góc xa-trái; X: 0 -> 6.1 m; Y: 0 -> 13.4 m.
    """
    half_x = COURT_W / 2.0  # 3.05 m
    net_y = COURT_L / 2.0   # 6.70 m
    singles_inset = 0.46    # vạch biên đơn cách biên đôi 0.46 m
    short_srv = 1.98        # vạch giao cầu ngắn cách lưới 1.98 m
    doubles_back = 0.76     # vạch giao cầu dài (đôi) cách biên cuối 0.76 m

    return [
        # 4 đường biên ngoài (sân đôi)
        ((0.0, 0.0), (COURT_W, 0.0), "outer"),
        ((COURT_W, 0.0), (COURT_W, COURT_L), "outer"),
        ((COURT_W, COURT_L), (0.0, COURT_L), "outer"),
        ((0.0, COURT_L), (0.0, 0.0), "outer"),
        # 2 đường biên dọc đánh đơn
        ((singles_inset, 0.0), (singles_inset, COURT_L), "inner"),
        ((COURT_W - singles_inset, 0.0), (COURT_W - singles_inset, COURT_L), "inner"),
        # 2 đường giao cầu dài (đôi)
        ((0.0, doubles_back), (COURT_W, doubles_back), "inner"),
        ((0.0, COURT_L - doubles_back), (COURT_W, COURT_L - doubles_back), "inner"),
        # 2 đường giao cầu ngắn
        ((0.0, net_y - short_srv), (COURT_W, net_y - short_srv), "inner"),
        ((0.0, net_y + short_srv), (COURT_W, net_y + short_srv), "inner"),
        # Đường chia ô giao cầu giữa sân (không đi qua khu vực giữa 2 vạch giao cầu ngắn)
        ((half_x, 0.0), (half_x, net_y - short_srv), "inner"),
        ((half_x, net_y + short_srv), (half_x, COURT_L), "inner"),
        # Đường chiếu chân lưới trên mặt sân
        ((0.0, net_y), (COURT_W, net_y), "net"),
    ]


def compute_homography(img_points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Tính H_img_to_court (pixel -> m) và H_court_to_img (m -> pixel)."""
    pts_src = np.asarray(img_points, dtype=np.float32).reshape(4, 2)
    pts_dst = COURT_POINTS_M.reshape(4, 2)

    H_img_to_court = cv2.getPerspectiveTransform(pts_src, pts_dst)
    H_court_to_img = np.linalg.inv(H_img_to_court)
    H_court_to_img = H_court_to_img / H_court_to_img[2, 2]

    # Kiểm tra sai số chiếu ngược 4 góc (gần như 0 với 4 điểm chính xác)
    proj = cv2.perspectiveTransform(pts_dst.reshape(-1, 1, 2), H_court_to_img).reshape(-1, 2)
    reproj_err = float(np.mean(np.linalg.norm(proj - pts_src, axis=1)))
    return H_img_to_court, H_court_to_img, reproj_err


def is_convex_quad(pts: list[tuple[float, float]]) -> bool:
    """Kiểm tra 4 điểm có tạo thành tứ giác lồi (không bị click chéo thứ tự) hay không."""
    if len(pts) != 4:
        return False
    arr = np.array(pts, dtype=np.float32)
    crosses = []
    for i in range(4):
        p0 = arr[i]
        p1 = arr[(i + 1) % 4]
        p2 = arr[(i + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        crosses.append(float(v1[0] * v2[1] - v1[1] * v2[0]))
    return all(c > 0 for c in crosses) or all(c < 0 for c in crosses)


def draw_projected_court(frame: np.ndarray, H_court_to_img: np.ndarray) -> np.ndarray:
    """Chiếu ngược toàn bộ vạch sân chuẩn lên ảnh gốc để kiểm chứng trực quan."""
    vis = frame.copy()
    for p1, p2, kind in get_bwf_court_segments():
        pts_m = np.array([[p1], [p2]], dtype=np.float32)
        pts_px = cv2.perspectiveTransform(pts_m, H_court_to_img).reshape(2, 2)
        pt1 = tuple(np.round(pts_px[0]).astype(int))
        pt2 = tuple(np.round(pts_px[1]).astype(int))
        if kind == "outer":
            color, thickness = (0, 255, 0), 2
        elif kind == "net":
            color, thickness = (0, 165, 255), 2
        else:
            color, thickness = (255, 255, 0), 1
        cv2.line(vis, pt1, pt2, color, thickness, cv2.LINE_AA)
    return vis


def create_verify_image(frame: np.ndarray, H_img_to_court: np.ndarray, H_court_to_img: np.ndarray) -> np.ndarray:
    """Tạo ảnh ghép kiểm chứng: bên trái là vạch chiếu ngược, bên phải là ảnh sân warp góc nhìn từ trên xuống."""
    left = draw_projected_court(frame, H_court_to_img)
    h, w = left.shape[:2]

    # Warp sân sang ảnh top-down (thêm lề 1 m mỗi phía để nhìn rõ vùng biên)
    margin_m = 1.0
    total_w_m = COURT_W + 2 * margin_m
    total_l_m = COURT_L + 2 * margin_m
    scale = h / total_l_m  # pixel trên mỗi mét sao cho chiều cao khớp ảnh trái
    top_w = int(round(total_w_m * scale))
    top_h = h

    # Ma trận đổi mét -> pixel trên ảnh top-down
    M_m_to_top = np.array(
        [
            [scale, 0.0, margin_m * scale],
            [0.0, scale, margin_m * scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H_img_to_top = M_m_to_top @ H_img_to_court
    right = cv2.warpPerspective(frame, H_img_to_top, (top_w, top_h))

    # Vẽ vạch lý thuyết đè lên ảnh top-down để kiểm tra độ vuông góc
    for p1, p2, kind in get_bwf_court_segments():
        pt1 = (int(round((p1[0] + margin_m) * scale)), int(round((p1[1] + margin_m) * scale)))
        pt2 = (int(round((p2[0] + margin_m) * scale)), int(round((p2[1] + margin_m) * scale)))
        color = (0, 255, 0) if kind == "outer" else ((0, 165, 255) if kind == "net" else (255, 255, 0))
        cv2.line(right, pt1, pt2, color, 1, cv2.LINE_AA)

    return np.hstack([left, right])


def draw_magnifier(canvas: np.ndarray, orig_frame: np.ndarray, cursor_orig: tuple[int, int], zoom: int = 4, box_size: int = 160) -> None:
    """Vẽ kính lúp phóng đại quanh con trỏ chuột để click góc vạch sân chính xác từng pixel."""
    oh, ow = orig_frame.shape[:2]
    cx, cy = cursor_orig
    half_crop = max(8, box_size // (2 * zoom))

    x1, y1 = cx - half_crop, cy - half_crop
    x2, y2 = cx + half_crop, cy + half_crop

    # Tạo patch có đệm viền nếu con trỏ sát mép ảnh
    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - ow)
    pad_b = max(0, y2 - oh)

    crop = orig_frame[max(0, y1):min(oh, y2), max(0, x1):min(ow, x2)]
    if crop.size == 0:
        return
    if any(p > 0 for p in (pad_l, pad_t, pad_r, pad_b)):
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))

    zoomed = cv2.resize(crop, (box_size, box_size), interpolation=cv2.INTER_NEAREST)
    mid = box_size // 2
    cv2.line(zoomed, (mid, 0), (mid, box_size), (0, 0, 255), 1)
    cv2.line(zoomed, (0, mid), (box_size, mid), (0, 0, 255), 1)
    cv2.rectangle(zoomed, (0, 0), (box_size - 1, box_size - 1), (255, 255, 255), 2)

    ch, cw = canvas.shape[:2]
    x_off = cw - box_size - 12
    y_off = 12
    if x_off >= 0 and y_off + box_size <= ch:
        canvas[y_off : y_off + box_size, x_off : x_off + box_size] = zoomed


def load_frame(input_path: Path, frame_idx: int) -> tuple[np.ndarray, cv2.VideoCapture | None, int, int]:
    """Đọc ảnh hoặc mở video tại frame_idx."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file đầu vào: {input_path}")

    if input_path.suffix.lower() in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được video: {input_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = max(0, min(frame_idx, max(0, total - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.release()
            raise RuntimeError(f"Không đọc được frame {idx} từ video {input_path}")
        return frame, cap, idx, total

    frame = cv2.imread(str(input_path))
    if frame is None:
        raise RuntimeError(f"Không đọc được ảnh: {input_path}")
    return frame, None, 0, 1


def save_court_json(
    out_path: Path,
    img_points: list[tuple[float, float]],
    H_img_to_court: np.ndarray,
    H_court_to_img: np.ndarray,
    reproj_err: float,
    frame_shape: tuple[int, int, int],
    source_path: Path,
    frame_idx: int,
) -> None:
    h, w = frame_shape[:2]
    data = {
        "court_width_m": COURT_W,
        "court_length_m": COURT_L,
        "image_width": int(w),
        "image_height": int(h),
        "corner_order": CORNER_ORDER,
        "image_points": [[round(float(x), 2), round(float(y), 2)] for x, y in img_points],
        "court_points_m": COURT_POINTS_M.tolist(),
        "H_img_to_court": H_img_to_court.tolist(),
        "H_court_to_img": H_court_to_img.tolist(),
        "reprojection_error_px": round(reproj_err, 6),
        "source": str(source_path),
        "frame_idx": int(frame_idx),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hiệu chuẩn 4 góc sân cầu lông ngoài (6.1 x 13.4 m) và lưu court.json."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Đường dẫn tới 1 ảnh góc máy chính hoặc 1 file video trận đấu.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/court.json"),
        help="Đường dẫn file court.json đầu ra (mặc định: outputs/court.json).",
    )
    parser.add_argument(
        "--frame_idx",
        type=int,
        default=300,
        help="Chỉ số frame ban đầu nếu đầu vào là video (mặc định: 300).",
    )
    parser.add_argument(
        "--max_display_w",
        type=int,
        default=1280,
        help="Chiều rộng tối đa cửa sổ hiển thị (mặc định: 1280).",
    )
    parser.add_argument(
        "--points",
        type=float,
        nargs=8,
        default=None,
        metavar=("X1", "Y1", "X2", "Y2", "X3", "Y3", "X4", "Y4"),
        help="Tùy chọn nhập trực tiếp 4 cặp tọa độ pixel (dùng khi chạy không có GUI như Colab).",
    )
    parser.add_argument(
        "--verify_img",
        type=Path,
        default=None,
        help="Đường dẫn lưu ảnh kiểm chứng (mặc định: cùng thư mục court.json, tên court_verify.jpg).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame, cap, cur_idx, total_frames = load_frame(args.input, args.frame_idx)
    verify_path = args.verify_img or (args.output.parent / "court_verify.jpg")

    # Chế độ không cần GUI (ví dụ chạy trên Colab với tọa độ đã biết)
    if args.points is not None:
        pts = [(args.points[i], args.points[i + 1]) for i in range(0, 8, 2)]
        if not is_convex_quad(pts):
            print("[CẢNH BÁO] 4 điểm không tạo thành tứ giác lồi. Hãy kiểm tra lại thứ tự click!")
        H_i2c, H_c2i, err = compute_homography(np.array(pts, dtype=np.float32))
        save_court_json(args.output, pts, H_i2c, H_c2i, err, frame.shape, args.input, cur_idx)
        verify_img = create_verify_image(frame, H_i2c, H_c2i)
        cv2.imwrite(str(verify_path), verify_img)
        if cap is not None:
            cap.release()
        print(f"[OK] Đã lưu {args.output} và ảnh kiểm chứng {verify_path}")
        return

    # Chế độ GUI tương tác
    oh, ow = frame.shape[:2]
    disp_scale = min(1.0, args.max_display_w / float(ow))
    points: list[tuple[float, float]] = []
    cursor_orig = (ow // 2, oh // 2)
    win_name = "Calibrate Court (Click 4 corners: Xa-Trai -> Xa-Phai -> Gan-Phai -> Gan-Trai)"

    def on_mouse(event, x, y, flags, param):
        nonlocal cursor_orig
        ox = max(0.0, min(ow - 1.0, x / disp_scale))
        oy = max(0.0, min(oh - 1.0, y / disp_scale))
        cursor_orig = (int(round(ox)), int(round(oy)))

        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) < 4:
                points.append((ox, oy))
                print(f"  + {CORNER_LABELS[len(points) - 1]}: ({ox:.1f}, {oy:.1f})")
        elif event == cv2.EVENT_RBUTTONDOWN:
            if points:
                removed = points.pop()
                print(f"  - Hoàn tác điểm: ({removed[0]:.1f}, {removed[1]:.1f})")

    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, on_mouse)

    print("Hướng dẫn thao tác:")
    print("  - Click chuột trái 4 góc sân ngoài theo thứ tự: Xa-Trái -> Xa-Phải -> Gần-Phải -> Gần-Trái")
    print("  - Chuột phải hoặc phím 'z': hoàn tác 1 điểm | Phím 'r': xóa chọn lại")
    if cap is not None:
        print("  - Phím 'n'/'p': tiến/lùi 30 frame | Phím 'm'/'b': tiến/lùi 300 frame")
    print("  - Sau khi đủ 4 điểm, kiểm tra vạch xanh khớp sân rồi nhấn 's' (hoặc Enter) để lưu; 'q' để thoát.")

    saved = False
    while True:
        vis_orig = frame.copy()
        H_i2c, H_c2i, err = None, None, 0.0
        quad_ok = False

        if len(points) == 4:
            quad_ok = is_convex_quad(points)
            if quad_ok:
                H_i2c, H_c2i, err = compute_homography(np.array(points, dtype=np.float32))
                vis_orig = draw_projected_court(vis_orig, H_c2i)

        # Vẽ các điểm đã chọn và đường nối
        for i, (px, py) in enumerate(points):
            ipt = (int(round(px)), int(round(py)))
            cv2.circle(vis_orig, ipt, 6, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(vis_orig, ipt, 8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(
                vis_orig,
                f"{i + 1}:{CORNER_ORDER[i]}",
                (ipt[0] + 10, ipt[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if i > 0:
                prev = (int(round(points[i - 1][0])), int(round(points[i - 1][1])))
                cv2.line(vis_orig, prev, ipt, (0, 255, 255), 2, cv2.LINE_AA)

        disp = (
            cv2.resize(vis_orig, (int(round(ow * disp_scale)), int(round(oh * disp_scale))))
            if disp_scale < 1.0
            else vis_orig
        )

        # Thanh hướng dẫn trên cùng (dùng ASCII không dấu để OpenCV hiển thị sắc nét)
        cv2.rectangle(disp, (0, 0), (disp.shape[1] - 180, 62), (20, 20, 20), -1)
        if len(points) < 4:
            line1 = f"Click diem {CORNER_LABELS[len(points)]}"
            color1 = (0, 255, 255)
        elif not quad_ok:
            line1 = "LOI THU TU 4 GOC! Nhan 'r' de chon lai."
            color1 = (0, 0, 255)
        else:
            line1 = "Da du 4 goc! Kiem tra vach xanh roi nhan 's' hoac Enter de luu."
            color1 = (0, 255, 0)

        line2 = "R-Click/z: Undo | r: Reset | q: Quit"
        if cap is not None:
            line2 += f" | Frame {cur_idx}/{total_frames - 1} (n/p: +-30, m/b: +-300)"

        cv2.putText(disp, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color1, 2, cv2.LINE_AA)
        cv2.putText(disp, line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)

        draw_magnifier(disp, frame, cursor_orig, zoom=4, box_size=160)
        cv2.imshow(win_name, disp)

        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27):  # q hoặc Esc
            break
        elif key == ord("z") and points:
            points.pop()
        elif key == ord("r"):
            points.clear()
        elif key in (ord("s"), 13, 10):  # s hoặc Enter
            if len(points) != 4 or not quad_ok or H_i2c is None or H_c2i is None:
                print("[CẢNH BÁO] Cần chọn đủ 4 góc hợp lệ trước khi lưu!")
                continue
            save_court_json(args.output, points, H_i2c, H_c2i, err, frame.shape, args.input, cur_idx)
            verify_img = create_verify_image(frame, H_i2c, H_c2i)
            cv2.imwrite(str(verify_path), verify_img)
            saved = True
            print(f"[OK] Đã lưu thông số sân tại: {args.output}")
            print(f"[OK] Đã lưu ảnh kiểm chứng tại: {verify_path}")
            break
        elif cap is not None and key in (ord("n"), ord("p"), ord("m"), ord("b")):
            delta = {"n": 30, "p": -30, "m": 300, "b": -300}[chr(key)]
            new_idx = max(0, min(total_frames - 1, cur_idx + delta))
            cap.set(cv2.CAP_PROP_POS_FRAMES, new_idx)
            ret, new_frame = cap.read()
            if ret and new_frame is not None:
                frame = new_frame
                cur_idx = new_idx

    cv2.destroyAllWindows()
    if cap is not None:
        cap.release()
    if not saved:
        print("Đã thoát mà chưa lưu court.json.")


if __name__ == "__main__":
    main()