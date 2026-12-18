"""Annotation overlay renderer for visual inspection."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

from PIL import Image, ImageDraw, ImageFont

CLASS_COLORS: Dict[str, tuple[int, int, int]] = {
    "button": (220, 38, 38),       # red
    "input": (37, 99, 235),        # blue
    "link": (22, 163, 74),         # green
    "icon_button": (217, 119, 6),  # amber
    "toggle": (147, 51, 234),      # purple
    "select": (8, 145, 178),       # cyan
}


def draw_annotations(img: Image.Image, objects: List[Dict], line_width: int = 2) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font = ImageFont.load_default()

    for obj in objects:
        lbl = obj["label"]
        x1, y1, x2, y2 = obj["bbox"]
        color = CLASS_COLORS.get(lbl, (255, 0, 255))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        tag = lbl[:3] if lbl != "icon_button" else "ico"
        tx, ty = x1, max(0, y1 - 13)
        tw = len(tag) * 7 + 4
        draw.rectangle([tx, ty, tx + tw, ty + 13], fill=color)
        draw.text((tx + 2, ty + 1), tag, fill=(255, 255, 255), font=font)
    return out


def make_qa_grid(data_dir: Path, out_path: Path, n_samples: int = 8, seed: int = 42) -> None:
    meta_path = data_dir / "metadata.jsonl"
    records = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not records:
        print("No records found.")
        return

    # Prefer desktop records that contain rich classes (toggle/select/input) + some mobile
    desktop = [r for r in records if r["viewport"] == "desktop"]
    mobile = [r for r in records if r["viewport"] == "mobile"]
    rng = random.Random(seed)
    desktop_rich = sorted(
        desktop,
        key=lambda r: (
            -(r["class_counts"].get("toggle", 0) > 0)
            - (r["class_counts"].get("select", 0) > 0)
            - (r["class_counts"].get("input", 0) > 0),
            rng.random(),
        ),
    )
    chosen = desktop_rich[: min(6, len(desktop_rich))] + mobile[: min(2, len(mobile))]
    chosen = chosen[:n_samples]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save individual annotated PNGs for crystal-clear inspection + a 2x3 desktop grid
    qa_dir = out_path.parent / "qa_samples"
    qa_dir.mkdir(parents=True, exist_ok=True)
    annotated_desktop = []

    for i, rec in enumerate(chosen):
        im = Image.open(data_dir / "images" / rec["file_name"]).convert("RGB")
        ann = draw_annotations(im, rec["objects"], line_width=2)
        ann.save(qa_dir / f"{i:02d}_{rec['image_id']}.png")
        if rec["viewport"] == "desktop":
            annotated_desktop.append((rec, ann))

    if annotated_desktop:
        cell_w, cell_h = 640, 400
        cols = 2
        rows = (len(annotated_desktop) + 1) // 2
        legend_h = 36
        canvas = Image.new("RGB", (cols * cell_w, rows * cell_h + legend_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except Exception:
            font = ImageFont.load_default()
        x = 12
        for cls_name, col in CLASS_COLORS.items():
            draw.rectangle([x, 10, x + 16, 26], fill=col)
            draw.text((x + 22, 10), cls_name, fill=(20, 20, 20), font=font)
            x += 130
        for idx, (rec, ann) in enumerate(annotated_desktop):
            r_idx, c_idx = divmod(idx, cols)
            thumb = ann.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (c_idx * cell_w, legend_h + r_idx * cell_h))
        canvas.save(out_path)
        print(f"Saved QA grid to {out_path} and {len(chosen)} individual samples to {qa_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    make_qa_grid(args.data_dir, args.out)


if __name__ == "__main__":
    main()
