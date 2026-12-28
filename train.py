"""
Fine-tune fasterrcnn_mobilenet_v3_large_fpn phát hiện 2 VĐV cầu lông đánh đơn:
  - Lớp 0: __background__ (nền)
  - Lớp 1: vdv_gan
  - Lớp 2: vdv_xa

Đặc điểm chính:
- Đọc nhãn định dạng COCO (.json).
- Chia train / val / test THEO TRẬN (dựa trên tiền tố <match_id>__ trong tên ảnh)
  để tránh rò rỉ dữ liệu cùng sân/ánh sáng giữa các tập.
- Xuất kèm test_coco.json và splits.json để evaluate.py đánh giá đúng tập test.
- Hỗ trợ Mixed Precision (AMP) tối ưu cho Google Colab GPU T4.
- Lưu thuần state_dict (best_model.pth, last_model.pth).
"""

import argparse
import contextlib
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

CLASS_NAMES = ["__background__", "vdv_gan", "vdv_xa"]
CLASS_TO_ID = {"vdv_gan": 1, "vdv_xa": 2}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_match_id(file_name: str) -> str:
    """
    Lấy mã trận từ file_name trong COCO JSON:
    1) Ưu tiên tiền tố trước '__' (đúng chuẩn extract_frames.py).
    2) Nếu không có '__' nhưng có thư mục cha (vd: match01/img01.jpg), lấy tên thư mục cha.
    3) Fallback: tách trước '_frame_' hoặc trả về 'default_match'.
    """
    p = Path(file_name)
    if "__" in p.name:
        return p.name.split("__", 1)[0]
    if p.parent.name and p.parent.name not in {".", ".."}:
        return p.parent.name
    stem = p.stem
    parts = re.split(r"_frame_", stem, maxsplit=1)
    if len(parts) > 1 and parts[0]:
        return parts[0]
    return "default_match"


def build_image_index(images_dir: Path) -> dict[str, Path]:
    """Quét đệ quy thư mục ảnh để ánh xạ cả đường dẫn tương đối lẫn tên file."""
    index: dict[str, Path] = {}
    for p in images_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            rel = p.relative_to(images_dir).as_posix()
            index[rel] = p
            # Nếu tên file duy nhất (nhờ tiền tố <match_id>__), cho phép tra theo basename
            index.setdefault(p.name, p)
    return index


def resolve_image_path(file_name: str, images_dir: Path, image_index: dict[str, Path]) -> Path | None:
    norm = Path(file_name).as_posix().lstrip("./")
    direct = images_dir / norm
    if direct.is_file():
        return direct
    if norm in image_index:
        return image_index[norm]
    base = Path(norm).name
    if base in image_index:
        return image_index[base]
    return None


def parse_coco_annotations(coco_path: Path, images_dir: Path) -> tuple[list[dict], dict]:
    """Đọc COCO JSON và chuẩn hóa category id về 1 (vdv_gan), 2 (vdv_xa)."""
    with open(coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # Ánh xạ category_id gốc trong file COCO -> {1: vdv_gan, 2: vdv_xa}
    cat_id_map: dict[int, int] = {}
    found_names: list[str] = []
    for cat in coco.get("categories", []):
        raw_name = str(cat.get("name", "")).strip().lower()
        found_names.append(raw_name)
        if raw_name in CLASS_TO_ID:
            cat_id_map[int(cat["id"])] = CLASS_TO_ID[raw_name]

    missing_classes = [c for c in CLASS_TO_ID if c not in found_names]
    if missing_classes:
        raise ValueError(
            f"COCO JSON thiếu lớp {missing_classes}. "
            f"Các lớp tìm thấy trong file: {found_names}. "
            f"Cần đặt tên lớp chính xác là 'vdv_gan' và 'vdv_xa'."
        )

    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0) == 1:
            continue
        cid = int(ann["category_id"])
        if cid not in cat_id_map:
            continue
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            continue
        x, y, w, h = map(float, bbox)
        if w <= 1.0 or h <= 1.0:
            continue
        anns_by_img[int(ann["image_id"])].append(
            {
                "bbox_xyxy": [x, y, x + w, y + h],
                "label": cat_id_map[cid],
                "raw_ann": ann,
            }
        )

    image_index = build_image_index(images_dir)
    records: list[dict] = []
    missing_files = 0

    for img_info in coco.get("images", []):
        img_id = int(img_info["id"])
        file_name = str(img_info["file_name"])
        img_path = resolve_image_path(file_name, images_dir, image_index)
        if img_path is None:
            missing_files += 1
            continue

        records.append(
            {
                "image_id": img_id,
                "file_name": file_name,
                "image_path": str(img_path),
                "match_id": extract_match_id(file_name),
                "width": int(img_info.get("width", 0)),
                "height": int(img_info.get("height", 0)),
                "objects": anns_by_img.get(img_id, []),
                "raw_img": img_info,
            }
        )

    if missing_files > 0:
        print(f"[CẢNH BÁO] Có {missing_files} ảnh trong COCO JSON không tìm thấy trong {images_dir}.")
    if not records:
        raise RuntimeError("Không tìm thấy ảnh hợp lệ nào khớp giữa COCO JSON và thư mục ảnh.")

    return records, coco


def split_records_by_match(
    records: list[dict],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    val_matches: list[str] | None = None,
    test_matches: list[str] | None = None,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Chia train/val/test theo từng trận đấu."""
    by_match: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_match[r["match_id"]].append(r)

    all_matches = sorted(by_match.keys())
    num_matches = len(all_matches)
    print(f"Phát hiện {num_matches} trận đấu trong dataset: {all_matches}")

    # Trường hợp người dùng chỉ định trực tiếp tên trận cho val/test
    if val_matches or test_matches:
        val_set = set(val_matches or [])
        test_set = set(test_matches or [])
        unknown = (val_set | test_set) - set(all_matches)
        if unknown:
            raise ValueError(f"Tên trận không tồn tại trong dataset: {sorted(unknown)}")
        if val_set & test_set:
            raise ValueError(f"Trận bị trùng giữa val và test: {sorted(val_set & test_set)}")
        train_set = set(all_matches) - val_set - test_set
        if not train_set:
            raise ValueError("Tập train không còn trận nào sau khi tách val/test.")

        train_recs = [r for m in sorted(train_set) for r in by_match[m]]
        val_recs = [r for m in sorted(val_set) for r in by_match[m]]
        test_recs = [r for m in sorted(test_set) for r in by_match[m]]
        info = {
            "mode": "manual_by_match",
            "train_matches": sorted(train_set),
            "val_matches": sorted(val_set),
            "test_matches": sorted(test_set),
        }
        return train_recs, val_recs, test_recs, info

    # Chia tự động theo trận khi có >= 3 trận
    if num_matches >= 3:
        rng = random.Random(seed)
        shuffled = all_matches.copy()
        rng.shuffle(shuffled)

        n_test = max(1, int(round(num_matches * test_ratio)))
        n_val = max(1, int(round(num_matches * val_ratio)))
        while n_test + n_val >= num_matches:
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                break

        test_m = sorted(shuffled[:n_test])
        val_m = sorted(shuffled[n_test : n_test + n_val])
        train_m = sorted(shuffled[n_test + n_val :])

        train_recs = [r for m in train_m for r in by_match[m]]
        val_recs = [r for m in val_m for r in by_match[m]]
        test_recs = [r for m in test_m for r in by_match[m]]
        info = {
            "mode": "auto_by_match",
            "train_matches": train_m,
            "val_matches": val_m,
            "test_matches": test_m,
        }
        return train_recs, val_recs, test_recs, info

    # Fallback khi mới có 1-2 trận (chỉ dùng để test code sớm)
    print(
        "[CẢNH BÁO] Dataset hiện có ít hơn 3 trận nên không thể tách đủ 3 tập theo trận.\n"
        "           Tạm thời chia theo đoạn thời gian liên tiếp trong trận để chạy thử.\n"
        "           Khi huấn luyện thật, cần gán nhãn tối thiểu 3 trận khác nhau!"
    )
    ordered = sorted(records, key=lambda r: (r["match_id"], r["file_name"]))
    n = len(ordered)
    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    n_train = max(1, n - n_val - n_test)

    train_recs = ordered[:n_train]
    val_recs = ordered[n_train : n_train + n_val]
    test_recs = ordered[n_train + n_val :]
    info = {
        "mode": "fallback_temporal_block_lt3_matches",
        "train_matches": sorted({r["match_id"] for r in train_recs}),
        "val_matches": sorted({r["match_id"] for r in val_recs}),
        "test_matches": sorted({r["match_id"] for r in test_recs}),
    }
    return train_recs, val_recs, test_recs, info


def export_subset_coco(records: list[dict], out_path: Path) -> None:
    """Xuất file COCO JSON con (dùng cho tập test ở evaluate.py)."""
    images = []
    annotations = []
    ann_id = 1
    for r in records:
        images.append(
            {
                "id": r["image_id"],
                "file_name": r["file_name"],
                "width": r["width"],
                "height": r["height"],
            }
        )
        for obj in r["objects"]:
            x1, y1, x2, y2 = obj["bbox_xyxy"]
            w, h = x2 - x1, y2 - y1
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": r["image_id"],
                    "category_id": obj["label"],
                    "bbox": [x1, y1, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    subset = {
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": "vdv_gan"},
            {"id": 2, "name": "vdv_xa"},
        ],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(subset, f, indent=2, ensure_ascii=False)


class BadmintonPlayerDataset(Dataset):
    def __init__(self, records: list[dict], is_train: bool = False):
        self.records = records
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.records)

    def _augment(
        self, img: torch.Tensor, boxes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, h, w = img.shape

        # 1) Lật ngang (hợp lệ vì sân đối xứng trái-phải; không lật dọc!)
        if random.random() < 0.5:
            img = torch.flip(img, dims=[2])
            if boxes.numel() > 0:
                x1 = w - boxes[:, 2]
                x2 = w - boxes[:, 0]
                boxes = torch.stack([x1, boxes[:, 1], x2, boxes[:, 3]], dim=1)

        # 2) Biến đổi độ sáng & tương phản nhẹ để tổng quát hóa giữa các nhà thi đấu
        if random.random() < 0.6:
            brightness = random.uniform(0.85, 1.15)
            contrast = random.uniform(0.85, 1.15)
            mean = img.mean(dim=(1, 2), keepdim=True)
            img = (img - mean) * contrast + mean
            img = img * brightness
            img = img.clamp(0.0, 1.0)

        return img, boxes

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        bgr = cv2.imread(rec["image_path"])
        if bgr is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {rec['image_path']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        img = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

        box_list = []
        label_list = []
        for obj in rec["objects"]:
            x1, y1, x2, y2 = obj["bbox_xyxy"]
            x1 = max(0.0, min(x1, w - 1.0))
            y1 = max(0.0, min(y1, h - 1.0))
            x2 = max(0.0, min(x2, float(w)))
            y2 = max(0.0, min(y2, float(h)))
            if x2 - x1 > 1.0 and y2 - y1 > 1.0:
                box_list.append([x1, y1, x2, y2])
                label_list.append(obj["label"])

        if box_list:
            boxes = torch.tensor(box_list, dtype=torch.float32)
            labels = torch.tensor(label_list, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        if self.is_train:
            img, boxes = self._augment(img, boxes)

        areas = (
            (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            if boxes.numel() > 0
            else torch.zeros((0,), dtype=torch.float32)
        )
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([rec["image_id"]], dtype=torch.int64),
            "area": areas,
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }
        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(num_classes: int = 3, pretrained: bool = True) -> torch.nn.Module:
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def compute_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Tính ma trận IoU giữa boxes1 (N,4) và boxes2 (M,4) theo định dạng xyxy."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Tính Average Precision nội suy toàn điểm (chuẩn VOC 2010+ / COCO)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def evaluate_map50(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    iou_thresh: float = 0.5,
    score_thresh: float = 0.05,
) -> dict[str, float]:
    """Đánh giá mAP@0.5 trực tiếp không cần cài pycocotools."""
    model.eval()
    gt_by_cls: dict[int, dict[int, dict]] = {1: {}, 2: {}}
    preds_by_cls: dict[int, list[tuple[int, float, np.ndarray]]] = {1: [], 2: []}
    gt_counts = {1: 0, 2: 0}

    for images, targets in dataloader:
        images_dev = [img.to(device) for img in images]
        outputs = model(images_dev)

        for target, output in zip(targets, outputs):
            img_id = int(target["image_id"].item())
            gt_boxes = target["boxes"].cpu().numpy()
            gt_labels = target["labels"].cpu().numpy()

            for c in (1, 2):
                mask = gt_labels == c
                c_boxes = gt_boxes[mask]
                gt_by_cls[c][img_id] = {
                    "boxes": c_boxes,
                    "matched": np.zeros(len(c_boxes), dtype=bool),
                }
                gt_counts[c] += len(c_boxes)

            p_boxes = output["boxes"].cpu().numpy()
            p_scores = output["scores"].cpu().numpy()
            p_labels = output["labels"].cpu().numpy()

            keep = p_scores >= score_thresh
            for box, score, label in zip(p_boxes[keep], p_scores[keep], p_labels[keep]):
                lbl = int(label)
                if lbl in preds_by_cls:
                    preds_by_cls[lbl].append((img_id, float(score), box))

    aps = {}
    for c in (1, 2):
        n_gt = gt_counts[c]
        preds = sorted(preds_by_cls[c], key=lambda x: x[1], reverse=True)
        if n_gt == 0:
            aps[c] = 0.0
            continue
        if not preds:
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


def create_smoke_test_records(images_dir: Path, max_images: int = 12) -> list[dict]:
    """Tạo nhãn giả tạm thời trên tối đa 12 ảnh thật để kiểm tra pipeline chạy thông suốt."""
    img_paths = sorted(
        p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )[:max_images]
    if len(img_paths) < 3:
        raise FileNotFoundError(
            f"Cần ít nhất 3 ảnh trong {images_dir} để chạy --smoke_test."
        )

    records = []
    for idx, p in enumerate(img_paths, start=1):
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        # Tạo 2 box giả định ở nửa dưới (vdv_gan) và nửa trên (vdv_xa)
        objects = [
            {
                "bbox_xyxy": [w * 0.42, h * 0.55, w * 0.54, h * 0.88],
                "label": 1,
            },
            {
                "bbox_xyxy": [w * 0.45, h * 0.25, w * 0.53, h * 0.46],
                "label": 2,
            },
        ]
        # Gán giả 3 trận để test luôn logic chia theo trận
        fake_match = f"smoke_match_{(idx - 1) % 3 + 1}"
        records.append(
            {
                "image_id": idx,
                "file_name": p.relative_to(images_dir).as_posix(),
                "image_path": str(p),
                "match_id": fake_match,
                "width": w,
                "height": h,
                "objects": objects,
            }
        )
    return records


def train_one_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader: DataLoader,
    device: torch.device,
    epoch: int,
    use_amp: bool,
    scaler,
    grad_clip: float = 5.0,
) -> float:
    model.train()
    total_loss = 0.0
    valid_batches = 0

    # Linear warmup trong epoch đầu để tránh bùng nổ gradient khi fine-tune
    warmup_scheduler = None
    if epoch == 0 and len(dataloader) > 1:
        warmup_iters = min(100, len(dataloader) - 1)
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=warmup_iters
        )

    for images, targets in dataloader:
        images_dev = [img.to(device, non_blocking=True) for img in images]
        targets_dev = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            loss_dict = model(images_dev, targets_dev)
            losses = sum(loss for loss in loss_dict.values())

        loss_val = float(losses.item())
        if not math.isfinite(loss_val):
            print(f"[CẢNH BÁO] Bỏ qua batch có loss không hữu hạn: {loss_val}")
            continue

        if use_amp:
            scaler.scale(losses).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if warmup_scheduler is not None:
            warmup_scheduler.step()

        total_loss += loss_val
        valid_batches += 1

    return total_loss / max(1, valid_batches)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Faster R-CNN MobileNetV3-Large-FPN cho 2 VĐV cầu lông."
    )
    parser.add_argument(
        "--coco_json",
        type=Path,
        default=None,
        help="Đường dẫn tới file nhãn COCO (.json). Không cần nếu dùng --smoke_test.",
    )
    parser.add_argument(
        "--images_dir",
        type=Path,
        required=True,
        help="Thư mục gốc chứa ảnh (vd: data/frames).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/model"),
        help="Thư mục lưu state_dict và log (mặc định: outputs/model).",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Số epoch huấn luyện (mặc định: 20).")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size (mặc định: 4, T4 chạy tốt 4-8).")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate AdamW (mặc định: 1e-4).")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay (mặc định: 1e-4).")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Tỉ lệ số trận cho tập val.")
    parser.add_argument("--test_ratio", type=float, default=0.15, help="Tỉ lệ số trận cho tập test.")
    parser.add_argument(
        "--val_matches",
        nargs="*",
        default=None,
        help="Chỉ định thủ công tên các trận dùng làm val (tùy chọn).",
    )
    parser.add_argument(
        "--test_matches",
        nargs="*",
        default=None,
        help="Chỉ định thủ công tên các trận dùng làm test (tùy chọn).",
    )
    parser.add_argument(
        "--freeze_backbone_epochs",
        type=int,
        default=0,
        help="Số epoch đầu đóng băng backbone để warm-up phần head (mặc định: 0).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0 if os.name == "nt" else 2,
        help="Số worker DataLoader (mặc định: 0 trên Windows, 2 trên Linux/Colab).",
    )
    parser.add_argument("--no_amp", action="store_true", help="Tắt Mixed Precision (AMP).")
    parser.add_argument("--no_pretrained", action="store_true", help="Không tải trọng số COCO gốc.")
    parser.add_argument("--seed", type=int, default=42, help="Seed ngẫu nhiên.")
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Chạy thử nhanh trên tối đa 12 ảnh với nhãn giả để kiểm tra môi trường trước khi gán nhãn.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    print(f"Thiết bị: {device} | AMP (FP16): {use_amp}")

    if args.smoke_test:
        print("[SMOKE TEST] Dùng tối đa 12 ảnh với nhãn giả định để kiểm tra pipeline...")
        records = create_smoke_test_records(args.images_dir, max_images=12)
    else:
        if args.coco_json is None or not args.coco_json.is_file():
            raise FileNotFoundError(
                "Cần truyền --coco_json <file.json> hợp lệ (hoặc thêm --smoke_test để chạy thử)."
            )
        records, _ = parse_coco_annotations(args.coco_json, args.images_dir)

    train_recs, val_recs, test_recs, split_info = split_records_by_match(
        records=records,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        val_matches=args.val_matches,
        test_matches=args.test_matches,
    )
    print(
        f"Chia dữ liệu ({split_info['mode']}): "
        f"train={len(train_recs)} ảnh | val={len(val_recs)} ảnh | test={len(test_recs)} ảnh"
    )
    print(f"  - Train matches: {split_info['train_matches']}")
    print(f"  - Val matches  : {split_info['val_matches']}")
    print(f"  - Test matches : {split_info['test_matches']}")

    # Lưu thông tin chia tập và file test_coco.json để evaluate.py tái sử dụng
    with open(args.output_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                **split_info,
                "num_train": len(train_recs),
                "num_val": len(val_recs),
                "num_test": len(test_recs),
                "classes": CLASS_NAMES,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    export_subset_coco(test_recs, args.output_dir / "test_coco.json")

    train_ds = BadmintonPlayerDataset(train_recs, is_train=True)
    val_ds = BadmintonPlayerDataset(val_recs, is_train=False)
    test_ds = BadmintonPlayerDataset(test_recs, is_train=False)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_mem,
    )

    model = build_model(num_classes=len(CLASS_NAMES), pretrained=not args.no_pretrained)
    model.to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05
    )

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_map = -1.0
    history = []

    for epoch in range(args.epochs):
        t0 = time.time()

        # Tùy chọn đóng băng backbone ở các epoch đầu
        freeze = epoch < args.freeze_backbone_epochs
        for p in model.backbone.parameters():
            p.requires_grad = not freeze

        train_loss = train_one_epoch(
            model=model,
            optimizer=optimizer,
            dataloader=train_loader,
            device=device,
            epoch=epoch,
            use_amp=use_amp,
            scaler=scaler,
        )
        lr_scheduler.step()

        val_metrics = evaluate_map50(model, val_loader, device)
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        log_row = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "val_mAP50": round(val_metrics["mAP50"], 4),
            "val_AP50_vdv_gan": round(val_metrics["AP50_vdv_gan"], 4),
            "val_AP50_vdv_xa": round(val_metrics["AP50_vdv_xa"], 4),
            "lr": round(cur_lr, 7),
            "time_sec": round(elapsed, 1),
        }
        history.append(log_row)

        print(
            f"Epoch [{epoch + 1:02d}/{args.epochs:02d}] "
            f"loss={train_loss:.4f} | "
            f"val_mAP@0.5={val_metrics['mAP50']:.4f} "
            f"(gan={val_metrics['AP50_vdv_gan']:.4f}, xa={val_metrics['AP50_vdv_xa']:.4f}) | "
            f"lr={cur_lr:.2e} | {elapsed:.1f}s"
        )

        # Lưu thuần state_dict khi val_mAP50 tốt hơn
        if val_metrics["mAP50"] > best_map:
            best_map = val_metrics["mAP50"]
            torch.save(model.state_dict(), args.output_dir / "best_model.pth")
            print(f"  -> Đã lưu best_model.pth (val_mAP@0.5 = {best_map:.4f})")

    torch.save(model.state_dict(), args.output_dir / "last_model.pth")

    # Đánh giá nhanh trên tập test bằng best_model.pth
    model.load_state_dict(
        torch.load(args.output_dir / "best_model.pth", map_location=device, weights_only=True)
    )
    test_metrics = evaluate_map50(model, test_loader, device)
    print(
        f"\n[TEST] Kết quả best_model.pth trên tập test ({len(test_recs)} ảnh): "
        f"mAP@0.5={test_metrics['mAP50']:.4f} "
        f"(vdv_gan={test_metrics['AP50_vdv_gan']:.4f}, vdv_xa={test_metrics['AP50_vdv_xa']:.4f})"
    )

    with open(args.output_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(
            {"history": history, "best_val_mAP50": best_map, "test_metrics": test_metrics},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Hoàn tất! Trọng số đã lưu tại: {args.output_dir / 'best_model.pth'}")


if __name__ == "__main__":
    main()