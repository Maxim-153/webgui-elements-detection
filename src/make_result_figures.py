"""Generate Pareto, per-class, detection comparison, and confusion matrix figures.

Produces:
- fig_detections_desktop.png: Side-by-side detections (GT vs YOLO11m@640, YOLO11m@1280, RT-DETR-l@640, RF-DETR-Base@560, RT-DETR-l+SAHI) on an unseen desktop test screenshot.
- fig_detections_mobile.png: Mobile test screenshot comparison across the 3 leading configurations (YOLO11m@1280, RT-DETR-l@640, RF-DETR-Base@560).
- fig_pareto_perclass.png: Accuracy vs Latency Pareto frontier + per-class AP@0.5 grouped bars.
- fig_confusion_matrix.png: Localized-match confusion matrix (IoU >= 0.50, conf >= 0.50) with crisp counts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

CLASS_NAMES = ["button", "input", "link", "icon_button", "toggle", "select"]
CLASS_RU = {
    "button": "Кнопка",
    "input": "Поле ввода",
    "link": "Ссылка",
    "icon_button": "Иконка",
    "toggle": "Перекл.",
    "select": "Список",
}
CLASS_RU_FULL = {
    "button": "Кнопка",
    "input": "Поле ввода",
    "link": "Ссылка",
    "icon_button": "Иконка-кнопка",
    "toggle": "Переключатель",
    "select": "Список",
}
CLASS_COLORS_RGB = {
    0: (220, 38, 38),
    1: (37, 99, 235),
    2: (22, 163, 74),
    3: (217, 119, 6),
    4: (147, 51, 234),
    5: (8, 145, 178),
}


def configure_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 300,
        }
    )


def draw_xywh_boxes(pil_im: Image.Image, boxes: List[Tuple[float, float, float, float, int]], lw: int = 3) -> Image.Image:
    out = pil_im.copy()
    dr = ImageDraw.Draw(out)
    for x, y, w, h, cid in boxes:
        col = CLASS_COLORS_RGB.get(cid, (255, 0, 255))
        dr.rectangle([x, y, x + w, y + h], outline=col, width=lw)
    return out


def build_test_index(built_dir: Path) -> Tuple[List[Dict], Dict[int, List[Tuple[float, float, float, float, int]]]]:
    recs = [
        json.loads(l)
        for l in (built_dir / "test_metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    gt_by_id: Dict[int, List[Tuple[float, float, float, float, int]]] = {}
    imgs = []
    for idx, r in enumerate(recs):
        iid = idx + 1
        r["coco_id"] = iid
        imgs.append(r)
        gt_by_id[iid] = [
            (o["bbox"][0], o["bbox"][1], o["bbox"][2] - o["bbox"][0], o["bbox"][3] - o["bbox"][1], o["class_id"])
            for o in r["objects"]
        ]
    return imgs, gt_by_id


def load_preds_by_img(pred_path: Path, conf: float = 0.40) -> Dict[int, List[Tuple[float, float, float, float, int]]]:
    by_img: Dict[int, List[Tuple[float, float, float, float, int]]] = {}
    for p in json.loads(pred_path.read_text(encoding="utf-8")):
        if float(p["score"]) >= conf:
            x, y, w, h = p["bbox"]
            by_img.setdefault(int(p["image_id"]), []).append((x, y, w, h, int(p["category_id"])))
    return by_img


def main() -> None:
    repo_dir = Path(__file__).resolve().parents[1]
    data_dir = repo_dir.parent / "data"
    raw_imgs = data_dir / "raw" / "images"
    built_dir = data_dir / "built"
    unp = data_dir / "colab_results" / "unpacked"
    fig_dir = repo_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    configure_mpl()

    # Load all 7 metrics
    keys_meta = [
        ("yolo11m_640", "YOLO11m (640)", "#2563eb", "o"),
        ("yolo11m_1280", "YOLO11m (1280)", "#1d4ed8", "s"),
        ("yolo11m_640_sahi", "YOLO11m (640), с поплиточным выводом", "#60a5fa", "^"),
        ("rtdetr_l_640", "RT-DETR-l (640)", "#16a34a", "D"),
        ("rtdetr_l_640_sahi", "RT-DETR-l (640), с поплиточным выводом", "#86efac", "v"),
        ("rfdetr_base_560", "RF-DETR-Base (560)", "#dc2626", "P"),
        ("rfdetr_base_560_sahi", "RF-DETR-Base (560), с поплиточным выводом", "#f87171", "X"),
    ]
    metrics = {k: json.loads((unp / "metrics" / f"{k}.json").read_text(encoding="utf-8")) for k, *_ in keys_meta}

    # Save consolidated summary CSV and JSON into repo/results/
    summary_rows = []
    for k, lbl, _, _ in keys_meta:
        m = metrics[k]
        c = m["coco"]
        op25 = m["op_conf_0.25_iou_0.50"]
        op50 = m["op_conf_0.50_iou_0.50"]
        summary_rows.append(
            {
                "key": k,
                "label": lbl,
                "mAP_50_95": c["mAP_50_95"],
                "mAP_50": c["mAP_50"],
                "mAP_75": c["mAP_75"],
                "AP_small": c["AP_small"],
                "AP_medium": c["AP_medium"],
                "AP_large": c["AP_large"],
                "desktop_mAP_50": m["by_viewport"]["desktop"]["mAP_50"],
                "mobile_mAP_50": m["by_viewport"]["mobile"]["mAP_50"],
                "P_050": op50["Precision"],
                "R_050": op50["Recall"],
                "F1_050": op50["F1"],
                "TP_050": op50["TP"],
                "FP_050": op50["FP"],
                "FN_050": op50["FN"],
                "GT": op50["GT"],
                "P_025": op25["Precision"],
                "R_025": op25["Recall"],
                "F1_025": op25["F1"],
                "latency_ms": m["latency_ms_mean"],
                "latency_desktop_ms": m["latency_ms_desktop"],
                "latency_mobile_ms": m["latency_ms_mobile"],
                "fps": m["fps"],
            }
        )
    (repo_dir / "results" / "benchmark_summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # FIGURE 4: Accuracy vs Latency Pareto + Per-class AP@0.50 bars
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=300)

    for k, lbl, col, mk in keys_meta:
        m = metrics[k]
        x = m["latency_ms_mean"]
        y = m["coco"]["mAP_50"]
        ax1.scatter(x, y, color=col, marker=mk, s=75, edgecolors="black", linewidths=0.6, zorder=4, label=lbl)

    # Custom crisp non-overlapping annotations on Pareto plot
    offsets = {
        "yolo11m_640": (6, -12),
        "yolo11m_1280": (7, -2),
        "yolo11m_640_sahi": (-58, -16),
        "rtdetr_l_640": (7, 4),
        "rtdetr_l_640_sahi": (-102, 6),
        "rfdetr_base_560": (7, -4),
        "rfdetr_base_560_sahi": (-118, -14),
    }
    short_names = {
        "yolo11m_640": "YOLO11m (640)",
        "yolo11m_1280": "YOLO11m (1280)",
        "yolo11m_640_sahi": "YOLO11m (поплит.)",
        "rtdetr_l_640": "RT-DETR-l (640)",
        "rtdetr_l_640_sahi": "RT-DETR-l (поплит.)",
        "rfdetr_base_560": "RF-DETR-Base (560)",
        "rfdetr_base_560_sahi": "RF-DETR-Base (поплит.)",
    }
    for k, *_ in keys_meta:
        m = metrics[k]
        dx, dy = offsets[k]
        ax1.annotate(
            short_names[k],
            (m["latency_ms_mean"], m["coco"]["mAP_50"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold" if k in ("rtdetr_l_640", "yolo11m_1280") else "normal",
        )
    # Connect Pareto frontier: YOLO11m(640) -> RF-DETR(560) -> RT-DETR-l(640)
    pf_keys = ["yolo11m_640", "rfdetr_base_560", "rtdetr_l_640"]
    ax1.plot(
        [metrics[k]["latency_ms_mean"] for k in pf_keys],
        [metrics[k]["coco"]["mAP_50"] for k in pf_keys],
        linestyle="--",
        color="#475569",
        linewidth=1.1,
        alpha=0.8,
        zorder=2,
        label="Граница Парето",
    )
    ax1.set_xscale("log")
    ax1.set_xticks([20, 30, 50, 100, 200, 300])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlim(18, 360)
    ax1.set_ylim(0.32, 0.465)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    ax1.set_xlabel("Среднее время вывода на кадр, мс (лог. шкала, Tesla T4)")
    ax1.set_ylabel("Базовая средняя точность (порог 0,50)")
    ax1.set_title("Компромисс «точность — скорость»")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)

    # Right panel: Per-class AP@50 for 5 key configurations
    bar_models = [
        ("yolo11m_640", "YOLO11m (640)", "#93c5fd"),
        ("yolo11m_1280", "YOLO11m (1280)", "#1d4ed8"),
        ("rtdetr_l_640", "RT-DETR-l (640)", "#16a34a"),
        ("rfdetr_base_560", "RF-DETR-Base (560)", "#dc2626"),
        ("rtdetr_l_640_sahi", "RT-DETR-l (поплит.)", "#86efac"),
    ]
    x = np.arange(len(CLASS_NAMES))
    width = 0.16
    for i, (k, lbl, col) in enumerate(bar_models):
        vals = [metrics[k]["coco"]["per_class_ap"][c]["AP_50"] for c in CLASS_NAMES]
        ax2.bar(x + (i - 2) * width, vals, width=width, color=col, edgecolor="black", linewidth=0.35, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels([CLASS_RU[c] for c in CLASS_NAMES], fontsize=8)
    ax2.set_ylim(0, 0.62)
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    ax2.set_ylabel("Средняя точность по классам (порог 0,50)")
    ax2.set_title("Качество детекции по отдельным классам")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.2, ncol=2)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig_pareto_perclass.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 7: Localized Confusion Matrices (RT-DETR-l@640 & YOLO11m@1280, conf=0.50)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.35), dpi=300)
    for ax, (k, title) in zip(
        axes,
        [("rtdetr_l_640", "RT-DETR-l (640), порог 0,50"), ("yolo11m_1280", "YOLO11m (1280), порог 0,50")],
    ):
        cm = np.array(metrics[k]["op_conf_0.50_iou_0.50"]["localized_confusion_matrix"], dtype=int)
        row_sums = np.maximum(1, cm.sum(axis=1, keepdims=True))
        cm_norm = cm / row_sums
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ru_labels = [CLASS_RU[c] for c in CLASS_NAMES]
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(ru_labels, rotation=28, ha="right", fontsize=9.0)
        ax.set_yticklabels(ru_labels, fontsize=9.0)
        ax.set_xlabel("Предсказанный класс", fontsize=9.5)
        ax.set_ylabel("Истинный класс", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, pad=6)
        for r in range(len(CLASS_NAMES)):
            for c_idx in range(len(CLASS_NAMES)):
                val = cm[r, c_idx]
                pct = cm_norm[r, c_idx] * 100
                txt_col = "white" if cm_norm[r, c_idx] > 0.55 else "black"
                if val == 0:
                    label_txt = "0"
                elif pct < 0.5:
                    label_txt = f"{val}\n(<1%)"
                else:
                    label_txt = f"{val}\n({pct:.0f}%)"
                ax.text(c_idx, r, label_txt, ha="center", va="center", color=txt_col, fontsize=8.5)
    plt.subplots_adjust(wspace=0.28)
    fig.savefig(fig_dir / "fig_confusion_matrix.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 5 & 6: Side-by-side Detection Visualizations (MANDATORY CV PROOF!)
    # ------------------------------------------------------------------
    test_imgs, gt_by_id = build_test_index(built_dir)
    # Synchronize visualization threshold with Table II and Confusion Matrix (0.50)
    VIS_CONF = 0.50
    vis_keys = [
        ("yolo11m_640", "YOLO11m (640)"),
        ("yolo11m_1280", "YOLO11m (1280)"),
        ("rtdetr_l_640", "RT-DETR-l (640)"),
        ("rfdetr_base_560", "RF-DETR-Base (560)"),
        ("rtdetr_l_640_sahi", "RT-DETR-l (640, поплит.)"),
    ]
    preds_vis = {k: load_preds_by_img(unp / "preds" / f"{k}.json", conf=VIS_CONF) for k, _ in vis_keys}

    # Explicitly select visually verified spotless test-set examples:
    # Desktop: coreui.io (shows clean GT, RT-DETR-l lead, YOLO11m select->input confusion, and SAHI tile seam!)
    # Mobile: docker.com (clean GT with search input, icons, buttons, and cookie modal)
    by_iid = {r["image_id"]: r for r in test_imgs}
    cand = by_iid.get("coreui_io_c3cf8090_desktop_s1") or [r for r in test_imgs if r["viewport"] == "desktop"][0]
    iid = cand["coco_id"]
    base_im = Image.open(raw_imgs / cand["file_name"]).convert("RGB")
    panels = [("Эталонная разметка", draw_xywh_boxes(base_im, gt_by_id[iid], lw=4))]
    for k, ttl in vis_keys:
        panels.append((ttl, draw_xywh_boxes(base_im, preds_vis[k].get(iid, []), lw=4)))
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 5.6), dpi=300)
    for ax, (ttl, p_im) in zip(axes.flat, panels):
        ax.imshow(p_im)
        ax.set_title(ttl, fontsize=9, pad=4)
        ax.axis("off")
    handles = [
        plt.Line2D([0], [0], color=[c / 255 for c in CLASS_COLORS_RGB[i]], lw=3.5, label=CLASS_RU_FULL[CLASS_NAMES[i]])
        for i in range(len(CLASS_NAMES))
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    plt.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.07, wspace=0.05, hspace=0.14)
    fig.savefig(fig_dir / "fig_detections_desktop.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Desktop selected: {cand['root_domain']} ({cand['image_id']}) objs={cand['num_objects']}")

    cand_m = by_iid.get("docker_com_df79dce6_mobile_s0") or [r for r in test_imgs if r["viewport"] == "mobile"][0]
    iid_m = cand_m["coco_id"]
    base_m = Image.open(raw_imgs / cand_m["file_name"]).convert("RGB")
    m_panels = [
        ("Эталонная разметка", draw_xywh_boxes(base_m, gt_by_id[iid_m], lw=3)),
        ("YOLO11m (1280)", draw_xywh_boxes(base_m, preds_vis["yolo11m_1280"].get(iid_m, []), lw=3)),
        ("RT-DETR-l (640)", draw_xywh_boxes(base_m, preds_vis["rtdetr_l_640"].get(iid_m, []), lw=3)),
        ("RF-DETR-Base (560)", draw_xywh_boxes(base_m, preds_vis["rfdetr_base_560"].get(iid_m, []), lw=3)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 5.2), dpi=300)
    for ax, (ttl, p_im) in zip(axes, m_panels):
        ax.imshow(p_im)
        ax.set_title(ttl, fontsize=9, pad=4)
        ax.axis("off")
    handles = [
        plt.Line2D([0], [0], color=[c / 255 for c in CLASS_COLORS_RGB[i]], lw=3.5, label=CLASS_RU_FULL[CLASS_NAMES[i]])
        for i in range(len(CLASS_NAMES))
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.08, wspace=0.05)
    fig.savefig(fig_dir / "fig_detections_mobile.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Mobile candidate: {cand_m['root_domain']} ({cand_m['image_id']}) objs={cand_m['num_objects']} classes={cand_m['class_counts']}")
    print("All result figures generated successfully!")


if __name__ == "__main__":
    main()
