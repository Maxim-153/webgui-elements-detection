"""Export Hugging Face dataset `kairo153/webgui-elements-detect` to canonical YOLO and COCO formats.

Ensures 100% identical train/val/test image sets, class IDs (0..5), and bounding boxes
across Ultralytics (YOLO11, RT-DETR), RF-DETR, SAHI, and pycocotools evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_dataset, load_from_disk
from tqdm import tqdm

CLASS_NAMES = ["button", "input", "link", "icon_button", "toggle", "select"]


def export_dataset(source: str, out_dir: Path, is_local_disk: bool = False) -> None:
    ds_dict = load_from_disk(source) if is_local_disk else load_dataset(source)
    yolo_dir = out_dir / "yolo_data"
    coco_dir = out_dir / "coco_data"

    categories = [
        {"id": i, "name": name, "supercategory": "gui_element"}
        for i, name in enumerate(CLASS_NAMES)
    ]

    split_map = {"train": "train", "val": "valid", "test": "test"}

    for hf_split, coco_split in split_map.items():
        if hf_split not in ds_dict:
            continue
        ds = ds_dict[hf_split]

        y_img_dir = yolo_dir / "images" / hf_split
        y_lbl_dir = yolo_dir / "labels" / hf_split
        c_split_dir = coco_dir / coco_split
        y_img_dir.mkdir(parents=True, exist_ok=True)
        y_lbl_dir.mkdir(parents=True, exist_ok=True)
        c_split_dir.mkdir(parents=True, exist_ok=True)

        coco_images: List[Dict[str, Any]] = []
        coco_anns: List[Dict[str, Any]] = []
        ann_id = 1

        for idx, row in enumerate(tqdm(ds, desc=f"Export {hf_split}")):
            img_id_int = idx + 1
            file_name = f"{row['image_id']}.jpg"
            w = int(row["width"])
            h = int(row["height"])

            img = row["image"].convert("RGB")
            y_path = y_img_dir / file_name
            c_path = c_split_dir / file_name
            img.save(y_path, format="JPEG", quality=95)
            img.save(c_path, format="JPEG", quality=95)

            coco_images.append(
                {
                    "id": img_id_int,
                    "file_name": file_name,
                    "image_id_str": row["image_id"],
                    "width": w,
                    "height": h,
                    "root_domain": row["root_domain"],
                    "viewport": row["viewport"],
                    "lang": row["lang"],
                    "category": row["category"],
                }
            )

            objs = row["objects"]
            bboxes = objs["bbox"]
            cats = objs["category"]

            yolo_lines: List[str] = []
            for bbox, cid in zip(bboxes, cats):
                x1, y1, x2, y2 = [float(v) for v in bbox]
                x1 = max(0.0, min(float(w - 1), x1))
                y1 = max(0.0, min(float(h - 1), y1))
                x2 = max(x1 + 1.0, min(float(w), x2))
                y2 = max(y1 + 1.0, min(float(h), y2))
                bw = x2 - x1
                bh = y2 - y1
                cx = (x1 + x2) / 2.0 / w
                cy = (y1 + y2) / 2.0 / h
                nw = bw / w
                nh = bh / h
                yolo_lines.append(f"{int(cid)} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

                coco_anns.append(
                    {
                        "id": ann_id,
                        "image_id": img_id_int,
                        "category_id": int(cid),
                        "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

            (y_lbl_dir / f"{row['image_id']}.txt").write_text(
                "\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8"
            )

        coco_json = {
            "info": {"description": "WebGUI-Elements-Detect", "version": "1.0"},
            "licenses": [{"id": 1, "name": "MIT"}],
            "images": coco_images,
            "annotations": coco_anns,
            "categories": categories,
        }
        (c_split_dir / "_annotations.coco.json").write_text(
            json.dumps(coco_json, ensure_ascii=False), encoding="utf-8"
        )

    # Write Ultralytics data.yaml
    names_block = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    yaml_text = (
        f"path: {yolo_dir.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"names:\n{names_block}\n"
    )
    (yolo_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"Exported YOLO data to {yolo_dir} and COCO data to {coco_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="kairo153/webgui-elements-detect")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--local-disk", action="store_true")
    args = parser.parse_args()
    export_dataset(args.source, args.out_dir, is_local_disk=args.local_disk)


if __name__ == "__main__":
    main()
