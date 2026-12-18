"""Generate dataset samples, scale distribution, and filtering stage figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLASS_NAMES = ["button", "input", "link", "icon_button", "toggle", "select"]
CLASS_RU = {
    "button": "Кнопка",
    "input": "Поле ввода",
    "link": "Ссылка",
    "icon_button": "Иконка-кнопка",
    "toggle": "Переключатель",
    "select": "Список",
}
CLASS_COLORS_RGB = {
    "button": (220, 38, 38),
    "input": (37, 99, 235),
    "link": (22, 163, 74),
    "icon_button": (217, 119, 6),
    "toggle": (147, 51, 234),
    "select": (8, 145, 178),
}


def configure_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 300,
        }
    )


def draw_boxes(img: Image.Image, objects: List[Dict], lw: int = 3) -> Image.Image:
    out = img.copy()
    dr = ImageDraw.Draw(out)
    for o in objects:
        x1, y1, x2, y2 = o["bbox"]
        col = CLASS_COLORS_RGB.get(o["label"], (255, 0, 255))
        dr.rectangle([x1, y1, x2, y2], outline=col, width=lw)
    return out


def make_dataset_samples_figure(raw_dir: Path, built_dir: Path, out_path: Path) -> None:
    """Create Figure 1: Raw dataset screenshots (top) and verified DOM annotations (bottom)."""
    all_recs = []
    for sp in ("train", "val", "test"):
        p = built_dir / f"{sp}_metadata.jsonl"
        if p.exists():
            all_recs.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())

    # Select 3 diverse desktop screenshots: (1) form/design-system EN with toggles+selects, (2) RU portal, (3) dense web tool/search
    desktop = [r for r in all_recs if r["viewport"] == "desktop"]
    mobile = [r for r in all_recs if r["viewport"] == "mobile"]

    def pick_best(cands, score_fn, used_doms):
        ranked = sorted(
            [c for c in cands if c["root_domain"] not in used_doms],
            key=score_fn,
            reverse=True,
        )
        return ranked[0] if ranked else cands[0]

    by_id = {r["image_id"]: r for r in all_recs}
    # Explicitly curated visually verified examples spanning form/selectors, NUST MISIS RU portal, and occlusion-filtered catalog
    p1 = by_id.get("arxiv_org_807cbcf3_desktop_s0") or desktop[0]
    p2 = by_id.get("misis_ru_6a0e99fb_desktop_s0") or [r for r in desktop if r["lang"] == "ru"][0]
    p3 = by_id.get("pypi_org_6ce7a3aa_desktop_s0") or desktop[1]
    p4 = by_id.get("nplus1_ru_08ae50ca_mobile_s0") or mobile[0]

    configure_mpl()
    # Figure 1a: 2x3 desktop showcase (row 1: raw images, row 2: DOM-annotated images)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.5), dpi=300)
    titles = [
        f"Форма и селекторы ({p1['root_domain']})",
        f"Университетский портал ({p2['root_domain']})",
        f"Каталог с перекрытием ({p3['root_domain']})",
    ]
    for col_i, (rec, ttl) in enumerate(zip([p1, p2, p3], titles)):
        raw_im = Image.open(raw_dir / "images" / rec["file_name"]).convert("RGB")
        ann_im = draw_boxes(raw_im, rec["objects"], lw=4)
        axes[0, col_i].imshow(raw_im)
        axes[0, col_i].set_title(ttl, fontsize=9, pad=5)
        axes[0, col_i].axis("off")
        axes[1, col_i].imshow(ann_im)
        axes[1, col_i].set_title(f"Разметка ({rec['num_objects']} элем.)", fontsize=8.5, pad=5)
        axes[1, col_i].axis("off")

    # Legend bar at bottom
    handles = [
        plt.Line2D([0], [0], color=[c / 255 for c in CLASS_COLORS_RGB[k]], lw=3.5, label=CLASS_RU[k])
        for k in CLASS_NAMES
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    plt.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.07, wspace=0.06, hspace=0.16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Also save mobile pair separately if needed
    m_raw = Image.open(raw_dir / "images" / p4["file_name"]).convert("RGB")
    m_ann = draw_boxes(m_raw, p4["objects"], lw=3)
    fig_m, ax_m = plt.subplots(1, 2, figsize=(5.2, 4.6), dpi=300)
    ax_m[0].imshow(m_raw); ax_m[0].set_title(f"Исходный кадр ({p4['root_domain']})", fontsize=8.5); ax_m[0].axis("off")
    ax_m[1].imshow(m_ann); ax_m[1].set_title(f"Верифицированная разметка ({p4['num_objects']} элем.)", fontsize=8.5); ax_m[1].axis("off")
    plt.tight_layout()
    fig_m.savefig(out_path.with_name("fig_mobile_sample.png"), bbox_inches="tight", dpi=300)
    plt.close(fig_m)
    print(f"Saved dataset sample figures to {out_path}")


def make_scale_and_pipeline_figure(stats_path: Path, out_path: Path) -> None:
    """Create Figure 2: Class & COCO scale breakdown + 4-stage DOM filtering funnel."""
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    configure_mpl()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=300)

    # Left: Stacked bar of COCO scales per class (in %)
    labels_ru = [CLASS_RU[c] for c in CLASS_NAMES]
    s_pct, m_pct, l_pct = [], [], []
    for c in CLASS_NAMES:
        d = stats["coco_scale_by_class"].get(c, {})
        tot = max(1, d.get("small", 0) + d.get("medium", 0) + d.get("large", 0))
        s_pct.append(100.0 * d.get("small", 0) / tot)
        m_pct.append(100.0 * d.get("medium", 0) / tot)
        l_pct.append(100.0 * d.get("large", 0) / tot)

    y = np.arange(len(CLASS_NAMES))
    ax1.barh(y, s_pct, color="#d97706", label="Малые (< 32×32 пкс)")
    ax1.barh(y, m_pct, left=s_pct, color="#2563eb", label="Средние (32×32–96×96 пкс)")
    ax1.barh(y, l_pct, left=np.array(s_pct) + np.array(m_pct), color="#16a34a", label="Крупные (> 96×96 пкс)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_ru)
    ax1.invert_yaxis()
    ax1.set_xlabel("Доля экземпляров класса, %")
    ax1.set_title("Распределение классов по масштабам")
    ax1.set_xlim(0, 100)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=7.5)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    # Right: 4-stage DOM filtering pipeline funnel
    pa = stats["pipeline_ablation"]
    stages = [
        "1. Исходные узлы\nв области просмотра",
        "2. После стилевой и\nгеом. фильтрации",
        "3. После 5-точечного\nтеста перекрытий",
        "4. После дедупликации\nи проверки контраста",
    ]
    vals = [
        pa.get("raw_dom_candidates", 0),
        pa.get("after_css_filter", 0),
        pa.get("after_occlusion_filter", 0),
        pa.get("after_dedup_and_pixel_filter", 0),
    ]
    base = max(1, vals[0])
    colors = ["#64748b", "#3b82f6", "#8b5cf6", "#16a34a"]
    x = np.arange(len(stages))
    bars = ax2.bar(x, vals, color=colors, width=0.58)
    for bar, v in zip(bars, vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + base * 0.02,
            f"{v:,}\n({100.0 * v / base:.1f}%)".replace(",", " ").replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontsize=7.5)
    ax2.set_ylabel("Число кандидатов / рамок")
    ax2.set_title("Этапы верификации разметки")
    ax2.set_ylim(0, base * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved scale & pipeline figure to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--built-dir", type=Path, required=True)
    parser.add_argument("--fig-dir", type=Path, required=True)
    args = parser.parse_args()
    make_dataset_samples_figure(args.raw_dir, args.built_dir, args.fig_dir / "fig_dataset_samples.png")
    make_scale_and_pipeline_figure(args.built_dir / "dataset_stats.json", args.fig_dir / "fig_scale_pipeline.png")


if __name__ == "__main__":
    main()
