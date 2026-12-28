"""
Tạo bản đồ nhiệt (heatmap) vùng di chuyển 2D của từng VĐV từ positions.csv:
- Lưới histogram 2D kích thước ô 10 cm (0.1 m) trên miền sân 6.1 x 13.4 m + lề 1.0 m.
- Làm mượt bằng bộ lọc Gaussian.
- Ánh xạ màu chuẩn OpenCV COLORMAP_JET và vẽ đè lên mặt sân đủ vạch BWF, đúng tỉ lệ.
- Xuất ảnh riêng cho từng VĐV và ảnh ghép song song 2 VĐV.
- Hỗ trợ tham số --swap_times (các mốc giây đổi sân giữa các set hoặc giữa set 3)
  và tùy chọn --fold_on_swap (xoay 180 độ về nửa sân xuất phát để phân tích chiến thuật).
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from calibrate import COURT_L, COURT_W, get_bwf_court_segments


@dataclass
class CourtCanvasConfig:
    court_w: float = COURT_W
    court_l: float = COURT_L
    margin_m: float = 1.0
    bin_size_m: float = 0.10  # Ô 10 cm
    px_per_m: int = 60        # 60 px/m -> đúng tỉ lệ hình học 1:1 theo X và Y

    @property
    def x_min(self) -> float:
        return -self.margin_m

    @property
    def x_max(self) -> float:
        return self.court_w + self.margin_m

    @property
    def y_min(self) -> float:
        return -self.margin_m

    @property
    def y_max(self) -> float:
        return self.court_l + self.margin_m

    @property
    def total_w_m(self) -> float:
        return self.x_max - self.x_min

    @property
    def total_l_m(self) -> float:
        return self.y_max - self.y_min

    @property
    def canvas_w(self) -> int:
        return int(round(self.total_w_m * self.px_per_m))

    @property
    def canvas_h(self) -> int:
        return int(round(self.total_l_m * self.px_per_m))

    @property
    def n_bins_x(self) -> int:
        return int(round(self.total_w_m / self.bin_size_m))

    @property
    def n_bins_y(self) -> int:
        return int(round(self.total_l_m / self.bin_size_m))

    def m_to_px(self, x_m: float, y_m: float) -> tuple[int, int]:
        px = int(round((x_m - self.x_min) * self.px_per_m))
        py = int(round((y_m - self.y_min) * self.px_per_m))
        return px, py


def draw_court_lines(img: np.ndarray, cfg: CourtCanvasConfig, line_alpha: float = 1.0) -> np.ndarray:
    """Vẽ đầy đủ hệ thống vạch sân cầu lông chuẩn BWF đúng tỉ lệ lên ảnh canvas."""
    overlay = img.copy()
    line_thickness = max(2, int(round(0.04 * cfg.px_per_m)))  # Vạch chuẩn rộng 4 cm

    for p1, p2, kind in get_bwf_court_segments():
        pt1 = cfg.m_to_px(p1[0], p1[1])
        pt2 = cfg.m_to_px(p2[0], p2[1])
        if kind == "net":
            # Vẽ đường lưới nét đứt màu vàng cam + 2 cọc lưới ở hai biên ngoài
            n_dash = 24
            for i in range(0, n_dash, 2):
                t0 = i / n_dash
                t1 = min(1.0, (i + 1) / n_dash)
                a = (
                    int(round(pt1[0] + (pt2[0] - pt1[0]) * t0)),
                    int(round(pt1[1] + (pt2[1] - pt1[1]) * t0)),
                )
                b = (
                    int(round(pt1[0] + (pt2[0] - pt1[0]) * t1)),
                    int(round(pt1[1] + (pt2[1] - pt1[1]) * t1)),
                )
                cv2.line(overlay, a, b, (0, 200, 255), max(2, line_thickness), cv2.LINE_AA)
            cv2.circle(overlay, pt1, 5, (0, 200, 255), -1, cv2.LINE_AA)
            cv2.circle(overlay, pt2, 5, (0, 200, 255), -1, cv2.LINE_AA)
        else:
            cv2.line(overlay, pt1, pt2, (245, 245, 245), line_thickness, cv2.LINE_AA)

    if line_alpha < 1.0:
        return cv2.addWeighted(overlay, line_alpha, img, 1.0 - line_alpha, 0.0)
    return overlay


def create_court_background(cfg: CourtCanvasConfig) -> np.ndarray:
    """Tạo nền sân 2D: khu vực ngoài sân màu xanh đậm, mặt sân trong 6.1 x 13.4 m màu xanh lá chuẩn."""
    canvas = np.full((cfg.canvas_h, cfg.canvas_w, 3), (48, 72, 46), dtype=np.uint8)
    tl = cfg.m_to_px(0.0, 0.0)
    br = cfg.m_to_px(cfg.court_w, cfg.court_l)
    cv2.rectangle(canvas, tl, br, (64, 128, 52), -1)
    return draw_court_lines(canvas, cfg, line_alpha=1.0)


def compute_histogram_2d(xs: np.ndarray, ys: np.ndarray, cfg: CourtCanvasConfig) -> np.ndarray:
    """Tính histogram 2D theo lưới ô bin_size_m (mặc định 10 cm)."""
    if len(xs) == 0:
        return np.zeros((cfg.n_bins_y, cfg.n_bins_x), dtype=np.float32)

    x_edges = np.linspace(cfg.x_min, cfg.x_max, cfg.n_bins_x + 1)
    y_edges = np.linspace(cfg.y_min, cfg.y_max, cfg.n_bins_y + 1)
    hist, _, _ = np.histogram2d(ys, xs, bins=[y_edges, x_edges])
    return hist.astype(np.float32)


def smooth_and_normalize(
    hist: np.ndarray,
    cfg: CourtCanvasConfig,
    sigma_m: float = 0.35,
    clip_percentile: float = 99.5,
) -> np.ndarray:
    """Làm mượt histogram 2D bằng Gaussian và chuẩn hóa về [0, 1]."""
    if float(hist.max()) <= 0.0:
        return np.zeros_like(hist, dtype=np.float32)

    if sigma_m > 0.0:
        sigma_cells = sigma_m / cfg.bin_size_m
        smoothed = cv2.GaussianBlur(
            hist, ksize=(0, 0), sigmaX=sigma_cells, sigmaY=sigma_cells, borderType=cv2.BORDER_CONSTANT
        )
    else:
        smoothed = hist.copy()

    pos = smoothed[smoothed > 0]
    if pos.size == 0:
        return np.zeros_like(smoothed, dtype=np.float32)

    vmax = float(np.percentile(pos, clip_percentile)) if clip_percentile < 100.0 else float(pos.max())
    if vmax <= 1e-12:
        vmax = float(pos.max())

    norm = np.clip(smoothed / vmax, 0.0, 1.0)
    return norm.astype(np.float32)


def render_heatmap_on_court(
    hist: np.ndarray,
    cfg: CourtCanvasConfig,
    sigma_m: float = 0.35,
    clip_percentile: float = 99.5,
    alpha_max: float = 0.78,
    min_vis_thresh: float = 0.03,
    base_court: np.ndarray | None = None,
) -> np.ndarray:
    """Vẽ heatmap (Gaussian + COLORMAP_JET) đè lên sân 2D và kẻ lại vạch sân rõ nét phía trên."""
    court_bg = base_court.copy() if base_court is not None else create_court_background(cfg)
    norm = smooth_and_normalize(hist, cfg, sigma_m=sigma_m, clip_percentile=clip_percentile)
    if float(norm.max()) <= 0.0:
        return court_bg

    # Phóng lưới mật độ mượt khớp đúng kích thước pixel của sân 2D
    norm_full = cv2.resize(norm, (cfg.canvas_w, cfg.canvas_h), interpolation=cv2.INTER_CUBIC)
    norm_full = np.clip(norm_full, 0.0, 1.0)

    heat_u8 = np.round(norm_full * 255.0).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    # Trộn mượt theo cường độ: vùng mật độ gần 0 giữ nguyên màu nền sân xanh (không bị phủ xanh dương JET)
    alpha = np.zeros_like(norm_full, dtype=np.float32)
    mask = norm_full > min_vis_thresh
    if np.any(mask):
        scaled = (norm_full[mask] - min_vis_thresh) / max(1e-6, 1.0 - min_vis_thresh)
        # Tăng nhẹ độ đậm ở vùng mật độ thấp-trung bình để màu xanh dương/lục hiện rõ
        alpha[mask] = alpha_max * np.power(scaled, 0.65)

    alpha_3 = alpha[:, :, None]
    blended = (
        heat_bgr.astype(np.float32) * alpha_3 + court_bg.astype(np.float32) * (1.0 - alpha_3)
    )
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    # Kẻ lại vạch sân độ mờ 0.85 lên trên để luôn nhìn rõ vị trí VĐV so với vạch đơn/đôi/giao cầu
    return draw_court_lines(blended, cfg, line_alpha=0.85)


def decorate_heatmap_figure(
    court_img: np.ndarray,
    title: str,
    subtitle: str,
) -> np.ndarray:
    """Thêm thanh tiêu đề trên cùng và thanh chú thích màu JET (colorbar) bên phải."""
    h, w = court_img.shape[:2]
    header_h = 68
    cb_panel_w = 88

    fig = np.full((h + header_h, w + cb_panel_w, 3), (28, 32, 30), dtype=np.uint8)
    fig[header_h : header_h + h, 0:w] = court_img

    # Thanh tiêu đề
    cv2.putText(
        fig, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA
    )
    cv2.putText(
        fig, subtitle, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 200, 190), 1, cv2.LINE_AA
    )

    # Thanh colorbar JET bên phải
    bar_x1 = w + 18
    bar_w = 22
    bar_y1 = header_h + 60
    bar_y2 = header_h + h - 60
    bar_h = max(40, bar_y2 - bar_y1)

    grad = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(bar_h, 1)
    grad_img = np.repeat(grad, bar_w, axis=1)
    cb_bgr = cv2.applyColorMap(grad_img, cv2.COLORMAP_JET)
    fig[bar_y1 : bar_y1 + bar_h, bar_x1 : bar_x1 + bar_w] = cb_bgr
    cv2.rectangle(fig, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + bar_h), (220, 220, 220), 1)

    cv2.putText(
        fig, "High", (bar_x1 - 4, bar_y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA
    )
    cv2.putText(
        fig, "Low", (bar_x1 - 2, bar_y1 + bar_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA
    )
    cv2.putText(
        fig, "Far", (w + 16, header_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 210, 180), 1, cv2.LINE_AA
    )
    cv2.putText(
        fig, "Near", (w + 12, header_h + h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 210, 180), 1, cv2.LINE_AA
    )
    return fig


def load_positions_csv(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "time": float(r["time"]),
                    "player": r["player"].strip(),
                    "x": float(r["x"]),
                    "y": float(r["y"]),
                }
            )
    return rows


def assign_players_with_swaps(
    rows: list[dict],
    swap_times: list[float],
    fold_on_swap: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Ánh xạ vị trí từ lớp (vdv_gan, vdv_xa) sang danh tính từng VĐV theo các mốc thời điểm đổi sân:
    - Khi không có swap_times: giữ nguyên tên 'vdv_gan' và 'vdv_xa'.
    - Khi có swap_times (ví dụ [420.0] hoặc [420.0, 910.0]):
        + player_1: VĐV khởi đầu ở nửa sân gần (vdv_gan lúc t < swap_times[0])
        + player_2: VĐV khởi đầu ở nửa sân xa (vdv_xa lúc t < swap_times[0])
      Cứ qua mỗi mốc thời gian trong swap_times, 2 VĐV hoán đổi nửa sân.
    - Nếu fold_on_swap=True: xoay tọa độ 180 độ quanh tâm sân (3.05, 6.7) trong các đoạn đã đổi sân
      để gộp toàn bộ di chuyển của mỗi VĐV về cùng một nửa sân xuất phát.
    """
    swaps = sorted(swap_times)

    if not swaps:
        grouped = {"vdv_gan": ([], []), "vdv_xa": ([], [])}
        for r in rows:
            p = r["player"]
            if p in grouped:
                grouped[p][0].append(r["x"])
                grouped[p][1].append(r["y"])
        return {
            k: (np.array(v[0], dtype=np.float32), np.array(v[1], dtype=np.float32))
            for k, v in grouped.items()
        }

    grouped = {"player_1": ([], []), "player_2": ([], [])}
    for r in rows:
        t = r["time"]
        p = r["player"]
        x, y = r["x"], r["y"]
        if p not in ("vdv_gan", "vdv_xa"):
            continue

        # Số lần đổi sân đã diễn ra tính tới thời điểm t
        n_swaps = sum(1 for s in swaps if t >= s)
        swapped = (n_swaps % 2) == 1

        if not swapped:
            identity = "player_1" if p == "vdv_gan" else "player_2"
        else:
            identity = "player_2" if p == "vdv_gan" else "player_1"
            if fold_on_swap:
                # Đổi sân trong cầu lông tương đương phép xoay 180 độ quanh tâm sân
                x = COURT_W - x
                y = COURT_L - y

        grouped[identity][0].append(x)
        grouped[identity][1].append(y)

    return {
        k: (np.array(v[0], dtype=np.float32), np.array(v[1], dtype=np.float32))
        for k, v in grouped.items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tạo heatmap vùng di chuyển 2D (ô 10 cm, Gaussian, JET) cho 2 VĐV cầu lông."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("outputs/positions.csv"),
        help="File positions.csv từ bước process_video.py (mặc định: outputs/positions.csv).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/heatmaps"),
        help="Thư mục lưu ảnh heatmap đầu ra (mặc định: outputs/heatmaps).",
    )
    parser.add_argument(
        "--bin_size",
        type=float,
        default=0.10,
        help="Kích thước ô lưới histogram tính bằng mét (mặc định: 0.10 = 10 cm).",
    )
    parser.add_argument(
        "--sigma_m",
        type=float,
        default=0.35,
        help="Độ lệch chuẩn Gaussian làm mượt tính bằng mét (mặc định: 0.35 m = 3.5 ô).",
    )
    parser.add_argument(
        "--margin_m",
        type=float,
        default=1.0,
        help="Lề ngoài sân mỗi phía tính bằng mét (mặc định: 1.0 m).",
    )
    parser.add_argument(
        "--px_per_m",
        type=int,
        default=60,
        help="Tỉ lệ pixel trên 1 mét của ảnh sân 2D (mặc định: 60 px/m).",
    )
    parser.add_argument(
        "--clip_percentile",
        type=float,
        default=99.5,
        help="Phân vị cắt đỉnh mật độ khi chuẩn hóa màu (mặc định: 99.5; dùng 100 để chuẩn hóa theo max).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.78,
        help="Độ đậm tối đa của lớp heatmap đè lên sân (0-1, mặc định: 0.78).",
    )
    parser.add_argument(
        "--swap_times",
        type=float,
        nargs="*",
        default=[],
        help="Các mốc thời gian đổi sân (giây), ví dụ: --swap_times 420 900.",
    )
    parser.add_argument(
        "--fold_on_swap",
        action="store_true",
        help="Khi có --swap_times, xoay 180 độ tọa độ sau khi đổi sân để gộp về cùng nửa sân xuất phát.",
    )
    parser.add_argument(
        "--name_near",
        type=str,
        default="VDV 1 (Start Near)",
        help="Tên hiển thị cho VĐV bắt đầu ở sân gần (mặc định: 'VDV 1 (Start Near)').",
    )
    parser.add_argument(
        "--name_far",
        type=str,
        default="VDV 2 (Start Far)",
        help="Tên hiển thị cho VĐV bắt đầu ở sân xa (mặc định: 'VDV 2 (Start Far)').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.csv.is_file():
        raise FileNotFoundError(f"Không tìm thấy file CSV: {args.csv}")

    rows = load_positions_csv(args.csv)
    if not rows:
        raise RuntimeError(f"File {args.csv} không có dữ liệu vị trí nào.")

    cfg = CourtCanvasConfig(
        court_w=COURT_W,
        court_l=COURT_L,
        margin_m=args.margin_m,
        bin_size_m=args.bin_size,
        px_per_m=args.px_per_m,
    )
    base_court = create_court_background(cfg)
    player_coords = assign_players_with_swaps(
        rows=rows, swap_times=args.swap_times, fold_on_swap=args.fold_on_swap
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    swap_note = (
        f"Swaps: {sorted(args.swap_times)}s" + (" (folded)" if args.fold_on_swap else "")
        if args.swap_times
        else "No court swap"
    )

    label_map = {
        "vdv_gan": args.name_near if args.name_near != "VDV 1 (Start Near)" else "VDV Gan (Near)",
        "vdv_xa": args.name_far if args.name_far != "VDV 2 (Start Far)" else "VDV Xa (Far)",
        "player_1": args.name_near,
        "player_2": args.name_far,
    }

    rendered_figures = []
    for key, (xs, ys) in player_coords.items():
        hist = compute_histogram_2d(xs, ys, cfg)
        court_heat = render_heatmap_on_court(
            hist=hist,
            cfg=cfg,
            sigma_m=args.sigma_m,
            clip_percentile=args.clip_percentile,
            alpha_max=args.alpha,
            base_court=base_court,
        )
        title = f"Heatmap: {label_map[key]}"
        subtitle = (
            f"Samples: {len(xs)} | Bin: {int(round(cfg.bin_size_m * 100))}cm | "
            f"Sigma: {args.sigma_m:.2f}m | {swap_note}"
        )
        fig = decorate_heatmap_figure(court_heat, title=title, subtitle=subtitle)
        out_path = args.output_dir / f"heatmap_{key}.png"
        cv2.imwrite(str(out_path), fig)
        rendered_figures.append(fig)

        if len(xs) > 0:
            print(
                f"[OK] {key} ({len(xs)} điểm) | trung bình=({xs.mean():.2f} m, {ys.mean():.2f} m) "
                f"-> {out_path}"
            )
        else:
            print(f"[CẢNH BÁO] {key} có 0 điểm -> {out_path}")

    # Xuất thêm ảnh ghép 2 VĐV cạnh nhau để tiện so sánh trong báo cáo
    if len(rendered_figures) == 2:
        gap = np.full((rendered_figures[0].shape[0], 16, 3), (28, 32, 30), dtype=np.uint8)
        combined = np.hstack([rendered_figures[0], gap, rendered_figures[1]])
        combined_path = args.output_dir / "heatmap_combined.png"
        cv2.imwrite(str(combined_path), combined)
        print(f"[OK] Ảnh ghép 2 VĐV -> {combined_path}")


if __name__ == "__main__":
    main()