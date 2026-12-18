"""Build domain-grouped train/val/test splits, compute dataset statistics, and export to Hugging Face format.

Guarantees:
- Strict root-domain isolation between train, val, and test (zero domain leakage).
- Greedy multi-class stratified domain assignment so rare classes (toggle, select) are balanced
  across all splits.
- Exports Hugging Face DatasetDict (parquet with embedded PIL images + bounding boxes) and
  comprehensive statistics JSON for the scientific article.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from datasets import Dataset, DatasetDict, Features, Image as HFImage, Sequence, Value
from PIL import Image

CLASS_NAMES = ["button", "input", "link", "icon_button", "toggle", "select"]
SPLIT_TARGETS = {"train": 0.70, "val": 0.15, "test": 0.15}


def coco_size_bucket(bbox: List[float]) -> str:
    area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def deduplicate_images(records: List[Dict[str, Any]], img_dir: Path) -> List[Dict[str, Any]]:
    seen_hashes = set()
    clean = []
    for rec in records:
        p = img_dir / rec["file_name"]
        if not p.exists():
            continue
        if rec.get("num_objects", 0) < 3:
            continue
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        clean.append(rec)
    return clean


def stratified_domain_split(
    records: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Assign entire root domains to train/val/test while balancing both image counts and all 6 classes."""
    by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_domain[r["root_domain"]].append(r)

    total_imgs = len(records)
    total_cls = Counter()
    dom_cls: Dict[str, Counter] = {}
    for dom, recs in by_domain.items():
        c = Counter()
        for r in recs:
            for obj in r["objects"]:
                c[obj["label"]] += 1
                total_cls[obj["label"]] += 1
        dom_cls[dom] = c

    # Sort domains so domains containing rare classes (toggle, select) and larger domains are placed first
    def dom_sort_key(dom: str) -> Tuple[int, int, int, str]:
        c = dom_cls[dom]
        rare = c["toggle"] + c["select"]
        return (-rare, -len(by_domain[dom]), -sum(c.values()), dom)

    domains_sorted = sorted(by_domain.keys(), key=dom_sort_key)

    split_imgs = {s: 0 for s in SPLIT_TARGETS}
    split_cls = {s: Counter() for s in SPLIT_TARGETS}
    split_domains: Dict[str, List[str]] = {s: [] for s in SPLIT_TARGETS}

    # Weights emphasize minority classes + overall image balance
    cls_weights = {
        c: (1.0 / max(1, total_cls[c])) * (total_imgs / len(CLASS_NAMES))
        for c in CLASS_NAMES
    }

    for dom in domains_sorted:
        n_d = len(by_domain[dom])
        c_d = dom_cls[dom]

        best_split = "train"
        best_cost = float("inf")

        for cand_split, target_ratio in SPLIT_TARGETS.items():
            # Chi-square divergence sum((obs - exp)^2 / exp) balances 70/15/15 accurately
            # across images, domains, and all 6 object classes simultaneously.
            cost = 0.0
            for s, tr in SPLIT_TARGETS.items():
                add_n = n_d if s == cand_split else 0
                add_dom = 1 if s == cand_split else 0
                exp_img = max(1.0, total_imgs * tr)
                exp_dom = max(1.0, len(domains_sorted) * tr)
                cost += 3.0 * (((split_imgs[s] + add_n) - exp_img) ** 2) / exp_img
                cost += 2.0 * (((len(split_domains[s]) + add_dom) - exp_dom) ** 2) / exp_dom
                for cls_name in CLASS_NAMES:
                    if total_cls[cls_name] == 0:
                        continue
                    add_c = c_d[cls_name] if s == cand_split else 0
                    exp_c = max(1.0, total_cls[cls_name] * tr)
                    w = 2.0 if cls_name in ("toggle", "select", "input") else 1.0
                    cost += w * (((split_cls[s][cls_name] + add_c) - exp_c) ** 2) / exp_c
            if cost < best_cost:
                best_cost = cost
                best_split = cand_split

        split_domains[best_split].append(dom)
        split_imgs[best_split] += n_d
        split_cls[best_split].update(c_d)

    # Hard verification: zero domain overlap!
    sets = {s: set(ds) for s, ds in split_domains.items()}
    assert not (sets["train"] & sets["val"]), "Domain leakage between train and val!"
    assert not (sets["train"] & sets["test"]), "Domain leakage between train and test!"
    assert not (sets["val"] & sets["test"]), "Domain leakage between val and test!"

    splits: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLIT_TARGETS}
    for s, doms in split_domains.items():
        for d in sorted(doms):
            splits[s].extend(by_domain[d])
    return splits


def compute_stats(splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    all_recs = [r for recs in splits.values() for r in recs]
    pipe_totals = Counter()
    size_overall = Counter()
    size_by_class: Dict[str, Counter] = defaultdict(Counter)
    cat_counts = Counter()
    lang_counts = Counter()
    vp_counts = Counter()

    for r in all_recs:
        cat_counts[r["category"]] += 1
        lang_counts[r["lang"]] += 1
        vp_counts[r["viewport"]] += 1
        for k, v in r.get("pipeline_stats", {}).items():
            pipe_totals[k] += v
        for o in r["objects"]:
            sb = coco_size_bucket(o["bbox"])
            size_overall[sb] += 1
            size_by_class[o["label"]][sb] += 1

    split_summary = {}
    for s, recs in splits.items():
        cls_c = Counter()
        doms = set()
        for r in recs:
            doms.add(r["root_domain"])
            for o in r["objects"]:
                cls_c[o["label"]] += 1
        split_summary[s] = {
            "images": len(recs),
            "domains": len(doms),
            "objects": sum(cls_c.values()),
            "class_counts": {c: cls_c[c] for c in CLASS_NAMES},
        }

    return {
        "total_images": len(all_recs),
        "total_domains": len({r["root_domain"] for r in all_recs}),
        "total_objects": sum(split_summary[s]["objects"] for s in split_summary),
        "classes": CLASS_NAMES,
        "splits": split_summary,
        "viewport_counts": dict(vp_counts),
        "lang_counts": dict(lang_counts),
        "category_counts": dict(cat_counts),
        "pipeline_ablation": dict(pipe_totals),
        "coco_scale_overall": dict(size_overall),
        "coco_scale_by_class": {c: dict(size_by_class[c]) for c in CLASS_NAMES},
    }


def to_hf_dataset_dict(splits: Dict[str, List[Dict[str, Any]]], img_dir: Path) -> DatasetDict:
    features = Features(
        {
            "image_id": Value("string"),
            "image": HFImage(),
            "width": Value("int32"),
            "height": Value("int32"),
            "url": Value("string"),
            "root_domain": Value("string"),
            "category": Value("string"),
            "lang": Value("string"),
            "viewport": Value("string"),
            "scroll_y": Value("int32"),
            "objects": {
                "bbox": Sequence(Sequence(Value("float32"), length=4)),
                "category": Sequence(Value("int32")),
                "label": Sequence(Value("string")),
                "area": Sequence(Value("float32")),
            },
        }
    )

    ds_dict = {}
    for split_name, recs in splits.items():
        rows = []
        for r in recs:
            img_path = str(img_dir / r["file_name"])
            bboxes = [o["bbox"] for o in r["objects"]]
            cats = [int(o["class_id"]) for o in r["objects"]]
            lbls = [o["label"] for o in r["objects"]]
            areas = [
                float(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))
                for b in bboxes
            ]
            rows.append(
                {
                    "image_id": r["image_id"],
                    "image": img_path,
                    "width": int(r["width"]),
                    "height": int(r["height"]),
                    "url": r["url"],
                    "root_domain": r["root_domain"],
                    "category": r["category"],
                    "lang": r["lang"],
                    "viewport": r["viewport"],
                    "scroll_y": int(r["scroll_y"]),
                    "objects": {
                        "bbox": bboxes,
                        "category": cats,
                        "label": lbls,
                        "area": areas,
                    },
                }
            )
        ds_dict[split_name] = Dataset.from_list(rows, features=features)
    return DatasetDict(ds_dict)


def build_readme(stats: Dict[str, Any], repo_id: str) -> str:
    s = stats["splits"]
    rows = []
    for sp in ("train", "val", "test"):
        cc = s[sp]["class_counts"]
        rows.append(
            f"| `{sp}` | {s[sp]['images']} | {s[sp]['domains']} | {s[sp]['objects']} | "
            + " | ".join(str(cc[c]) for c in CLASS_NAMES)
            + " |"
        )
    table_md = "\n".join(rows)
    return f"""---
license: mit
task_categories:
- object-detection
language:
- en
- ru
pretty_name: WebGUI-Elements-Detect
size_categories:
- 1K<n<10K
tags:
- computer-vision
- gui-grounding
- object-detection
- web-ui
- small-object-detection
---

# WebGUI-Elements-Detect

A domain-grouped 2D object detection dataset of real-world desktop (`1280x800`) and mobile (`390x844`) web interface screenshots with pixel-aligned DOM ground truth filtered by multi-stage visibility and 5-point `elementFromPoint` occlusion verification.

## Summary Statistics

- **Total screenshots:** {stats['total_images']}
- **Total annotated interactive GUI instances:** {stats['total_objects']}
- **Independent root domains:** {stats['total_domains']} (strictly disjoint across `train`, `val`, and `test`)
- **Viewports:** Desktop (`1280x800`): {stats['viewport_counts'].get('desktop', 0)}, Mobile (`390x844`): {stats['viewport_counts'].get('mobile', 0)}
- **Languages:** EN: {stats['lang_counts'].get('en', 0)}, RU: {stats['lang_counts'].get('ru', 0)}
- **Bounding box format:** `[x1, y1, x2, y2]` in pixel coordinates (`float32`).

## Classes (`objects.category`)

0. `button` — text or text+icon action buttons
1. `input` — text / search / form input fields and textareas
2. `link` — inline textual navigation links
3. `icon_button` — compact icon-only clickable controls
4. `toggle` — checkboxes, switches, and radio controls
5. `select` — dropdown lists and combobox selectors

## Split Breakdown (Strict Root-Domain Isolation)

| Split | Images | Domains | Objects | button | input | link | icon_button | toggle | select |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table_md}

## Usage

```python
from datasets import load_dataset

ds = load_dataset("{repo_id}")
print(ds)
```

## License

MIT License (code and annotations). Screenshots were captured from publicly accessible web pages for academic computer vision research (NUST MISIS).
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repo-id", type=str, default="kairo153/webgui-elements-detect")
    parser.add_argument("--push", action="store_true", help="Push built dataset to Hugging Face Hub.")
    args = parser.parse_args()

    meta_path = args.raw_dir / "metadata.jsonl"
    raw_records = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    clean_records = deduplicate_images(raw_records, args.raw_dir / "images")
    print(f"Loaded {len(raw_records)} raw records -> {len(clean_records)} deduplicated valid records.")

    splits = stratified_domain_split(clean_records)
    stats = compute_stats(splits)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "splits_manifest.json").write_text(
        json.dumps(
            {s: [r["image_id"] for r in recs] for s, recs in splits.items()},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Save enriched split metadata for local verification / sampling
    for s, recs in splits.items():
        p = args.out_dir / f"{s}_metadata.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")

    ds_dict = to_hf_dataset_dict(splits, args.raw_dir / "images")
    hf_local_dir = args.out_dir / "hf_dataset"
    ds_dict.save_to_disk(str(hf_local_dir))
    readme_text = build_readme(stats, args.repo_id)
    (args.out_dir / "README.md").write_text(readme_text, encoding="utf-8")

    print("\n=== FINAL DATASET STATS ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    if args.push:
        from huggingface_hub import HfApi

        print(f"\nPushing dataset to Hugging Face Hub: {args.repo_id} ...")
        ds_dict.push_to_hub(args.repo_id, private=False)
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(args.out_dir / "README.md"),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="dataset",
        )
        print(f"Successfully published: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
