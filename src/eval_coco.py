"""COCO evaluation and per-class/operating-point metrics for WebGUI detectors.

Reads a single canonical COCO ground-truth file (`instances_test.json`) and any model's
standard COCO-format prediction list JSON, computing:
- COCO mAP@0.50:0.95, mAP@0.50, mAP@0.75
- Scale-stratified AP_small (<32^2 px^2), AP_medium (32^2..96^2 px^2), AP_large (>96^2 px^2)
- Per-class AP@0.50 and AP@0.50:0.95 across all 6 classes
- Exact operating-point Precision, Recall, F1, TP, FP, FN, GT at IoU=0.50 (with strict TP + FN == GT)
- Separate Desktop vs Mobile mAP breakdown
- Multi-class confusion matrix on matched detections (to isolate classification vs localization errors)
"""

from __future__ import annotations

import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CLASS_NAMES = ["button", "input", "link", "icon_button", "toggle", "select"]


def xywh_to_xyxy(b: List[float]) -> Tuple[float, float, float, float]:
    return b[0], b[1], b[0] + b[2], b[1] + b[3]


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def eval_operating_point(
    gt_json: Dict[str, Any],
    preds: List[Dict[str, Any]],
    iou_thresh: float = 0.50,
    conf_thresh: float = 0.25,
) -> Dict[str, Any]:
    """Compute exact TP, FP, FN, GT (guaranteeing TP + FN == GT) and class confusion matrix."""
    gt_by_img: Dict[int, List[Tuple[int, Tuple[float, float, float, float]]]] = {}
    for img in gt_json["images"]:
        gt_by_img[img["id"]] = []
    for ann in gt_json["annotations"]:
        gt_by_img[ann["image_id"]].append((int(ann["category_id"]), xywh_to_xyxy(ann["bbox"])))

    pred_by_img: Dict[int, List[Tuple[float, int, Tuple[float, float, float, float]]]] = {}
    for p in preds:
        if float(p["score"]) < conf_thresh:
            continue
        pred_by_img.setdefault(int(p["image_id"]), []).append(
            (float(p["score"]), int(p["category_id"]), xywh_to_xyxy(p["bbox"]))
        )

    n_cls = len(CLASS_NAMES)
    tp_cls = np.zeros(n_cls, dtype=np.int64)
    fp_cls = np.zeros(n_cls, dtype=np.int64)
    fn_cls = np.zeros(n_cls, dtype=np.int64)
    gt_cls = np.zeros(n_cls, dtype=np.int64)
    # Confusion matrix: rows = GT class, cols = Pred class (for localized IoU >= iou_thresh matches)
    conf_mat = np.zeros((n_cls, n_cls), dtype=np.int64)

    for img_id, gts in gt_by_img.items():
        for c, _ in gts:
            gt_cls[c] += 1
        img_preds = sorted(pred_by_img.get(img_id, []), key=lambda x: -x[0])

        if not gts:
            for _, pc, _ in img_preds:
                fp_cls[pc] += 1
            continue
        if not img_preds:
            for c, _ in gts:
                fn_cls[c] += 1
            continue

        gt_boxes = np.array([b for _, b in gts], dtype=np.float32)
        gt_cats = np.array([c for c, _ in gts], dtype=np.int64)
        pr_boxes = np.array([b for _, _, b in img_preds], dtype=np.float32)
        pr_cats = np.array([c for _, c, _ in img_preds], dtype=np.int64)

        iou_mat = compute_iou_matrix(pr_boxes, gt_boxes)

        # Class-aware greedy matching (standard detection TP/FP/FN)
        matched_gt = np.zeros(len(gts), dtype=bool)
        for pi in range(len(img_preds)):
            pc = pr_cats[pi]
            same_cls_mask = (gt_cats == pc) & (~matched_gt)
            if not np.any(same_cls_mask):
                fp_cls[pc] += 1
                continue
            cand_ious = np.where(same_cls_mask, iou_mat[pi], -1.0)
            best_gi = int(np.argmax(cand_ious))
            if cand_ious[best_gi] >= iou_thresh:
                matched_gt[best_gi] = True
                tp_cls[pc] += 1
            else:
                fp_cls[pc] += 1
        for gi in range(len(gts)):
            if not matched_gt[gi]:
                fn_cls[gt_cats[gi]] += 1

        # Class-agnostic matching for pure classification confusion matrix on localized boxes
        matched_gt_agn = np.zeros(len(gts), dtype=bool)
        for pi in range(len(img_preds)):
            avail = ~matched_gt_agn
            if not np.any(avail):
                break
            cand_ious = np.where(avail, iou_mat[pi], -1.0)
            best_gi = int(np.argmax(cand_ious))
            if cand_ious[best_gi] >= iou_thresh:
                matched_gt_agn[best_gi] = True
                conf_mat[gt_cats[best_gi], pr_cats[pi]] += 1

    # Verify exact accounting identity
    assert np.all(tp_cls + fn_cls == gt_cls), "Accounting mismatch: TP + FN != GT!"

    tp = int(tp_cls.sum())
    fp = int(fp_cls.sum())
    fn = int(fn_cls.sum())
    gt = int(gt_cls.sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)

    per_class = {}
    for ci, cname in enumerate(CLASS_NAMES):
        p_c = tp_cls[ci] / max(1, tp_cls[ci] + fp_cls[ci])
        r_c = tp_cls[ci] / max(1, tp_cls[ci] + fn_cls[ci])
        f_c = 2 * p_c * r_c / max(1e-12, p_c + r_c)
        per_class[cname] = {
            "GT": int(gt_cls[ci]),
            "TP": int(tp_cls[ci]),
            "FP": int(fp_cls[ci]),
            "FN": int(fn_cls[ci]),
            "Precision": round(float(p_c), 4),
            "Recall": round(float(r_c), 4),
            "F1": round(float(f_c), 4),
        }

    return {
        "iou_thresh": iou_thresh,
        "conf_thresh": conf_thresh,
        "GT": gt,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": round(float(prec), 4),
        "Recall": round(float(rec), 4),
        "F1": round(float(f1), 4),
        "per_class": per_class,
        "localized_confusion_matrix": conf_mat.tolist(),
    }


def run_coco_eval(gt_path: Path, pred_path: Path, img_ids: List[int] | None = None) -> Dict[str, Any]:
    with redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))
        preds = json.loads(pred_path.read_text(encoding="utf-8"))
        if not preds:
            return {"mAP_50_95": 0.0, "mAP_50": 0.0, "mAP_75": 0.0, "AP_small": 0.0, "AP_medium": 0.0, "AP_large": 0.0}
        coco_dt = coco_gt.loadRes(preds)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        if img_ids is not None:
            ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    stats = ev.stats
    # Per-class AP@0.50 and AP@0.50:0.95 from precision tensor [T, R, K, A, M]
    prec = ev.eval["precision"]  # shape: (10, 101, K, 4, 3)
    per_class_ap = {}
    for ki, cname in enumerate(CLASS_NAMES):
        p_all = prec[:, :, ki, 0, 2]
        p_50 = prec[0, :, ki, 0, 2]
        ap_all = float(np.mean(p_all[p_all > -1])) if np.any(p_all > -1) else 0.0
        ap_50 = float(np.mean(p_50[p_50 > -1])) if np.any(p_50 > -1) else 0.0
        per_class_ap[cname] = {
            "AP_50_95": round(ap_all, 4),
            "AP_50": round(ap_50, 4),
        }

    return {
        "mAP_50_95": round(float(stats[0]), 4),
        "mAP_50": round(float(stats[1]), 4),
        "mAP_75": round(float(stats[2]), 4),
        "AP_small": round(float(stats[3]), 4),
        "AP_medium": round(float(stats[4]), 4),
        "AP_large": round(float(stats[5]), 4),
        "AR_100": round(float(stats[8]), 4),
        "per_class_ap": per_class_ap,
    }


def evaluate_predictions(gt_path: Path, pred_path: Path, latency_ms: float | None = None) -> Dict[str, Any]:
    gt_json = json.loads(gt_path.read_text(encoding="utf-8"))
    preds = json.loads(pred_path.read_text(encoding="utf-8"))

    overall = run_coco_eval(gt_path, pred_path)
    desktop_ids = [im["id"] for im in gt_json["images"] if im.get("viewport") == "desktop"]
    mobile_ids = [im["id"] for im in gt_json["images"] if im.get("viewport") == "mobile"]

    by_viewport = {}
    if desktop_ids:
        by_viewport["desktop"] = run_coco_eval(gt_path, pred_path, img_ids=desktop_ids)
    if mobile_ids:
        by_viewport["mobile"] = run_coco_eval(gt_path, pred_path, img_ids=mobile_ids)

    op_25 = eval_operating_point(gt_json, preds, iou_thresh=0.50, conf_thresh=0.25)
    op_50 = eval_operating_point(gt_json, preds, iou_thresh=0.50, conf_thresh=0.50)

    out = {
        "num_test_images": len(gt_json["images"]),
        "num_test_objects": len(gt_json["annotations"]),
        "coco": overall,
        "by_viewport": by_viewport,
        "op_conf_0.25_iou_0.50": op_25,
        "op_conf_0.50_iou_0.50": op_50,
    }
    if latency_ms is not None:
        out["latency_ms_per_image"] = round(float(latency_ms), 2)
        out["fps"] = round(1000.0 / max(1e-6, float(latency_ms)), 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--latency-ms", type=float, default=None)
    args = parser.parse_args()

    res = evaluate_predictions(args.gt, args.pred, latency_ms=args.latency_ms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res["coco"], indent=2))
    print("Op@0.25:", {k: res["op_conf_0.25_iou_0.50"][k] for k in ("GT", "TP", "FP", "FN", "Precision", "Recall", "F1")})


if __name__ == "__main__":
    main()
