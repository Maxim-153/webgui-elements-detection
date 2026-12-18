"""Multi-viewport web GUI screenshot collector with DOM visibility and occlusion filtering.

Collects real-world web page screenshots (Desktop 1280x800 + Mobile 390x844) and extracts
pixel-aligned bounding boxes for 6 interactive GUI classes:
  0: button
  1: input
  2: link
  3: icon_button
  4: toggle
  5: select

Key methodological features:
- Isolated ephemeral Chrome context (never touches the user's personal Chrome profile).
- Strict anti-bot/challenge guard: immediately skips any page with HTTP >= 400 or
  CAPTCHA / Cloudflare / Access Denied interstitials (never bypasses or retries).
- 4-stage DOM ground-truth filtering pipeline:
  (1) Viewport intersection & size constraints
  (2) CSS visibility & ancestor overflow clipping check
  (3) 5-point elementFromPoint occlusion test
  (4) Hierarchy/IoU deduplication + screenshot pixel-variance check
- Logs exact candidate counts at every stage for quantitative pipeline ablation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np
import tldextract
from PIL import Image
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright
from tqdm import tqdm

from url_sources import CURATED_URLS, UrlEntry, get_pilot_urls

CLASS_NAMES = ["button", "input", "link", "icon_button", "toggle", "select"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
CLASS_PRIORITY = {
    "toggle": 6,
    "select": 5,
    "input": 4,
    "button": 3,
    "icon_button": 2,
    "link": 1,
}

ANTIBOT_PATTERNS = re.compile(
    r"(just a moment|attention required|verify you are human|are you a robot|"
    r"captcha|cloudflare|ddos-guard|access denied|403 forbidden|bot protection|"
    r"checking your browser|enable javascript and cookies|please stand by|"
    r"pardon our interruption|unusual traffic|smartcaptcha)",
    re.IGNORECASE,
)

# JavaScript executed inside the live browser page to extract and verify interactive GUI elements.
DOM_EXTRACTOR_JS = r"""
() => {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const maxArea = vw * vh * 0.30;

  const stats = {
    raw_dom_candidates: 0,
    after_css_filter: 0,
    after_occlusion_filter: 0,
  };

  function isVisibleStyle(style) {
    if (!style) return false;
    if (style.display === 'none') return false;
    if (style.visibility === 'hidden' || style.visibility === 'collapse') return false;
    const op = parseFloat(style.opacity || '1');
    if (isNaN(op) || op < 0.18) return false;
    return true;
  }

  function getClippedRect(el) {
    const r = el.getBoundingClientRect();
    if (!r || r.width <= 0 || r.height <= 0) return null;
    let left = Math.max(0, r.left);
    let top = Math.max(0, r.top);
    let right = Math.min(vw, r.right);
    let bottom = Math.min(vh, r.bottom);

    // Walk ancestors for visibility & overflow clipping
    let cur = el.parentElement;
    let depth = 0;
    while (cur && cur !== document.documentElement && depth < 30) {
      const st = window.getComputedStyle(cur);
      if (!isVisibleStyle(st)) return null;
      if (cur.getAttribute('aria-hidden') === 'true') return null;
      const ovX = st.overflowX || st.overflow;
      const ovY = st.overflowY || st.overflow;
      if (/(hidden|clip|scroll|auto)/.test(ovX) || /(hidden|clip|scroll|auto)/.test(ovY)) {
        const pr = cur.getBoundingClientRect();
        if (/(hidden|clip|scroll|auto)/.test(ovX)) {
          left = Math.max(left, pr.left);
          right = Math.min(right, pr.right);
        }
        if (/(hidden|clip|scroll|auto)/.test(ovY)) {
          top = Math.max(top, pr.top);
          bottom = Math.min(bottom, pr.bottom);
        }
      }
      cur = cur.parentElement;
      depth++;
    }

    const w = right - left;
    const h = bottom - top;
    if (w <= 0 || h <= 0) return null;

    const origArea = r.width * r.height;
    const visArea = w * h;
    const visFrac = origArea > 0 ? visArea / origArea : 0;

    return { left, top, right, bottom, width: w, height: h, visFrac, origW: r.width, origH: r.height };
  }

  function hasNonTransparentBgOrBorder(st) {
    const bg = st.backgroundColor || '';
    const hasBg = bg && bg !== 'transparent' && bg !== 'rgba(0, 0, 0, 0)';
    const bw = Math.max(
      parseFloat(st.borderTopWidth || '0'),
      parseFloat(st.borderRightWidth || '0'),
      parseFloat(st.borderBottomWidth || '0'),
      parseFloat(st.borderLeftWidth || '0')
    );
    const bc = st.borderTopColor || '';
    const hasBorder = bw >= 0.8 && bc !== 'transparent' && bc !== 'rgba(0, 0, 0, 0)';
    const hasShadow = st.boxShadow && st.boxShadow !== 'none';
    return hasBg || hasBorder || hasShadow;
  }

  function getVisibleText(el) {
    const tag = el.tagName.toLowerCase();
    if (tag === 'input') {
      const tp = (el.getAttribute('type') || '').toLowerCase();
      if (tp === 'submit' || tp === 'button' || tp === 'reset') {
        return (el.value || '').replace(/\s+/g, ' ').trim();
      }
      return '';
    }
    const elRect = el.getBoundingClientRect();
    let out = '';
    try {
      const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT, null);
      let node;
      while ((node = walker.nextNode())) {
        const raw = (node.nodeValue || '').replace(/\s+/g, ' ').trim();
        if (!raw) continue;
        const p = node.parentElement;
        if (!p) continue;
        const ps = window.getComputedStyle(p);
        if (!isVisibleStyle(ps)) continue;
        if (parseFloat(ps.fontSize || '12') < 4) continue;
        if (ps.clip === 'rect(0px, 0px, 0px, 0px)' || ps.clipPath === 'inset(50%)') continue;
        const ti = parseFloat(ps.textIndent || '0');
        if (!isNaN(ti) && ti < -100) continue;
        const pr = p.getBoundingClientRect();
        if (pr.width <= 2 || pr.height <= 2) continue;
        // Check actual rendered text glyph range lies within element box (filters sr-only / off-screen text)
        const range = document.createRange();
        range.selectNodeContents(node);
        const rr = range.getBoundingClientRect();
        if (rr.width <= 2 || rr.height <= 2) continue;
        if (rr.right < elRect.left - 4 || rr.left > elRect.right + 4 || rr.bottom < elRect.top - 4 || rr.top > elRect.bottom + 4) {
          continue;
        }
        out += ' ' + raw;
      }
    } catch (e) {
      out = (el.innerText || '').replace(/\s+/g, ' ').trim();
    }
    return out.trim();
  }

  function hasIconChild(el) {
    if (el.querySelector('svg, i, span[class*="icon"], span[class*="mw-ui-icon"], span[class*="cdx-icon"], img')) {
      return true;
    }
    const cls = (typeof el.className === 'string' ? el.className : '').toLowerCase();
    if (/(icon|glyph|fa-|bi-|octicon|symbol)/.test(cls)) return true;
    return false;
  }

  function hasLargeMediaChild(el) {
    const imgs = el.querySelectorAll('img, video, picture, canvas, iframe');
    for (const m of imgs) {
      const mr = m.getBoundingClientRect();
      if (mr.width >= 56 || mr.height >= 56) return true;
    }
    return false;
  }

  function elementFromPointDeep(x, y) {
    let topEl = document.elementFromPoint(x, y);
    let guard = 0;
    while (topEl && topEl.shadowRoot && guard < 6) {
      const deeper = topEl.shadowRoot.elementFromPoint(x, y);
      if (!deeper || deeper === topEl) break;
      topEl = deeper;
      guard++;
    }
    return topEl;
  }

  function querySelectorAllDeep(root, sel) {
    const found = [];
    const stack = [root];
    const visitedRoots = new Set();
    while (stack.length) {
      const cur = stack.pop();
      if (!cur || visitedRoots.has(cur)) continue;
      visitedRoots.add(cur);
      try {
        for (const el of cur.querySelectorAll(sel)) {
          found.push(el);
        }
        for (const el of cur.querySelectorAll('*')) {
          if (el.shadowRoot && !visitedRoots.has(el.shadowRoot)) {
            stack.push(el.shadowRoot);
          }
        }
      } catch (e) {}
    }
    return found;
  }

  function checkOcclusion(el, rect, extraTargets) {
    const pts = [
      [rect.left + rect.width * 0.50, rect.top + rect.height * 0.50],
      [rect.left + rect.width * 0.25, rect.top + rect.height * 0.25],
      [rect.left + rect.width * 0.75, rect.top + rect.height * 0.25],
      [rect.left + rect.width * 0.25, rect.top + rect.height * 0.75],
      [rect.left + rect.width * 0.75, rect.top + rect.height * 0.75],
    ];
    let hits = 0;
    for (const [x, y] of pts) {
      if (x < 0 || y < 0 || x >= vw || y >= vh) continue;
      const topEl = elementFromPointDeep(x, y);
      if (!topEl) continue;
      let ok = (topEl === el || el.contains(topEl) || topEl.contains(el));
      if (!ok && extraTargets && extraTargets.length) {
        for (const t of extraTargets) {
          if (topEl === t || t.contains(topEl) || topEl.contains(t)) {
            ok = true;
            break;
          }
        }
      }
      if (ok) hits++;
    }
    return hits;
  }

  function getTightTextRect(el, fallbackRect) {
    try {
      const range = document.createRange();
      range.selectNodeContents(el);
      const rects = Array.from(range.getClientRects()).filter(r => r.width >= 4 && r.height >= 6);
      if (rects.length === 0) return fallbackRect;
      // Only tighten single-line or compact 2-line text links
      let minL = Infinity, minT = Infinity, maxR = -Infinity, maxB = -Infinity;
      for (const r of rects) {
        minL = Math.min(minL, r.left);
        minT = Math.min(minT, r.top);
        maxR = Math.max(maxR, r.right);
        maxB = Math.max(maxB, r.bottom);
      }
      const l = Math.max(fallbackRect.left, minL - 2);
      const t = Math.max(fallbackRect.top, minT - 2);
      const ri = Math.min(fallbackRect.right, maxR + 2);
      const b = Math.min(fallbackRect.bottom, maxB + 2);
      if (ri - l >= 8 && b - t >= 8) {
        return {
          ...fallbackRect,
          left: l, top: t, right: ri, bottom: b,
          width: ri - l, height: b - t
        };
      }
    } catch (e) {}
    return fallbackRect;
  }

  function classifyElement(el) {
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    const role = (el.getAttribute('role') || '').toLowerCase();
    const cls = (typeof el.className === 'string' ? el.className : '').toLowerCase();
    const ariaHaspopup = (el.getAttribute('aria-haspopup') || '').toLowerCase();

    // 1. Toggle (checkbox, radio, switch)
    if (
      (tag === 'input' && (type === 'checkbox' || type === 'radio')) ||
      role === 'checkbox' || role === 'radio' || role === 'switch'
    ) {
      return 'toggle';
    }

    // 2. Select (dropdown / combobox / listbox)
    if (
      tag === 'select' ||
      role === 'combobox' ||
      role === 'listbox' ||
      (tag === 'button' && (ariaHaspopup === 'listbox' || cls.includes('select-trigger')))
    ) {
      return 'select';
    }

    // 3. Input (text, search, email, textarea, etc.)
    const textInputTypes = new Set([
      '', 'text', 'search', 'email', 'password', 'url', 'tel', 'number', 'date', 'datetime-local', 'time', 'month', 'week'
    ]);
    if (
      (tag === 'input' && textInputTypes.has(type)) ||
      tag === 'textarea' ||
      role === 'textbox' ||
      role === 'searchbox'
    ) {
      return 'input';
    }

    // 4. Button / Icon button / Link
    const text = getVisibleText(el);
    const alnumLen = (text.match(/[a-zA-Zа-яА-ЯёЁ0-9]/g) || []).length;
    const st = window.getComputedStyle(el);

    const isNativeBtn = (
      tag === 'button' ||
      (tag === 'input' && (type === 'submit' || type === 'button' || type === 'reset')) ||
      role === 'button'
    );

    if (isNativeBtn) {
      // Distinguish icon_button vs text button using visibly rendered text only
      if (alnumLen <= 1 && (hasIconChild(el) || text.length <= 2)) {
        return 'icon_button';
      }
      return 'button';
    }

    if (tag === 'a' && el.hasAttribute('href')) {
      const href = (el.getAttribute('href') || '').trim();
      if (!href || href === 'javascript:void(0)') {
        // Might still act as button if styled
        if (alnumLen <= 1 && hasIconChild(el)) return 'icon_button';
        if (hasNonTransparentBgOrBorder(st)) return 'button';
        return null;
      }
      // Icon-only anchor (e.g., social icon, home logo icon, search icon)
      if (alnumLen <= 1 && hasIconChild(el) && !hasLargeMediaChild(el)) {
        return 'icon_button';
      }
      // Button-styled anchor (CTA button)
      const isBtnClass = /\b(btn|button|cta|nav-cta|action-btn)\b/.test(cls);
      const padX = parseFloat(st.paddingLeft || '0') + parseFloat(st.paddingRight || '0');
      const padY = parseFloat(st.paddingTop || '0') + parseFloat(st.paddingBottom || '0');
      const looksLikeBtn = (
        hasNonTransparentBgOrBorder(st) &&
        (padX >= 12 || padY >= 6) &&
        !hasLargeMediaChild(el) &&
        text.length >= 2 && text.length <= 48
      );
      if ((isBtnClass && hasNonTransparentBgOrBorder(st) && !hasLargeMediaChild(el)) || looksLikeBtn) {
        return 'button';
      }
      // Skip large article/product cards wrapped in <a>
      if (hasLargeMediaChild(el)) return null;
      if (el.querySelector('h1, h2, h3, h4, p, article, section, ul, ol, table')) return null;
      if (alnumLen < 2) return null;
      return 'link';
    }

    return null;
  }

  const selector = [
    'button',
    'a[href]',
    'input',
    'textarea',
    'select',
    '[role="button"]',
    '[role="link"]',
    '[role="checkbox"]',
    '[role="radio"]',
    '[role="switch"]',
    '[role="combobox"]',
    '[role="listbox"]',
    '[role="textbox"]',
    '[role="searchbox"]',
  ].join(',');

  const nodes = querySelectorAllDeep(document, selector);
  const results = [];
  const seenElements = new Set();

  for (const el of nodes) {
    if (seenElements.has(el)) continue;
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    if (tag === 'input' && type === 'hidden') continue;

    const label = classifyElement(el);
    if (!label) continue;

    // Special handling for visually-hidden native checkbox/radio wrapped or paired with styled visual control
    let targetEl = el;
    let extraHitTargets = [];
    const selfStyle = window.getComputedStyle(el);
    const rawR = el.getBoundingClientRect();

    if (label === 'toggle' && tag === 'input' && (type === 'checkbox' || type === 'radio')) {
      const visuallyHidden = (
        !isVisibleStyle(selfStyle) ||
        rawR.width < 8 ||
        rawR.height < 8 ||
        selfStyle.clip === 'rect(0px, 0px, 0px, 0px)' ||
        selfStyle.clipPath === 'inset(50%)'
      );
      if (visuallyHidden) {
        // Look for an explicit visual switch/checkbox indicator or compact label
        let lbl = el.closest('label');
        if (!lbl && el.id) {
          try {
            lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
          } catch (e) {}
        }
        if (lbl) {
          // Prefer a small visual indicator span/div inside label if present
          const indicator = lbl.querySelector('span[class*="check"], span[class*="switch"], span[class*="toggle"], span[class*="indicator"], div[class*="switch"], div[class*="check"]');
          if (indicator) {
            const ir = indicator.getBoundingClientRect();
            if (ir.width >= 10 && ir.height >= 10 && ir.width <= 72 && ir.height <= 44) {
              targetEl = indicator;
              extraHitTargets = [el, lbl];
            } else {
              continue;
            }
          } else {
            const lr = lbl.getBoundingClientRect();
            // Only use label if compact toggle pill/box (not a 400px text sentence)
            if (lr.width >= 12 && lr.height >= 12 && lr.width <= 90 && lr.height <= 48) {
              targetEl = lbl;
              extraHitTargets = [el];
            } else {
              continue;
            }
          }
        } else {
          continue;
        }
      } else {
        const lbl = el.closest('label');
        if (lbl) extraHitTargets = [lbl];
      }
    }

    const tRaw = targetEl.getBoundingClientRect();
    if (!tRaw || tRaw.width <= 0 || tRaw.height <= 0) continue;
    // Check if intersects viewport at all -> counts as raw_dom_candidate
    if (tRaw.right <= 0 || tRaw.bottom <= 0 || tRaw.left >= vw || tRaw.top >= vh) continue;
    stats.raw_dom_candidates++;

    const tStyle = window.getComputedStyle(targetEl);
    if (!isVisibleStyle(tStyle)) continue;
    if (targetEl.getAttribute('aria-hidden') === 'true') continue;

    let rect = getClippedRect(targetEl);
    if (!rect) continue;
    if (rect.visFrac < 0.65) continue;

    // Tighten inline text links so boxes hug text cleanly
    if (label === 'link') {
      rect = getTightTextRect(targetEl, rect);
    }

    const w = rect.width;
    const h = rect.height;
    const area = w * h;

    // Class-specific geometric sanity bounds
    if (area > maxArea) continue;
    if (label === 'toggle') {
      if (w < 10 || h < 10 || w > 96 || h > 56) continue;
    } else if (label === 'icon_button') {
      const ar = w / h;
      if (w < 12 || h < 12 || w > 72 || h > 72 || ar < 0.38 || ar > 2.6) continue;
    } else if (label === 'input') {
      if (w < 36 || h < 16 || h > 260) continue;
    } else if (label === 'select') {
      if (w < 36 || h < 16 || h > 84) continue;
    } else if (label === 'button') {
      if (w < 20 || h < 16 || h > 96 || w > 520) continue;
    } else if (label === 'link') {
      if (w < 16 || h < 10 || h > 64 || w > 540) continue;
    }

    stats.after_css_filter++;

    // Stage 3: 5-point occlusion check via elementFromPoint
    const hits = checkOcclusion(targetEl, rect, extraHitTargets);
    if (hits < 3) continue;

    stats.after_occlusion_filter++;
    seenElements.add(el);
    seenElements.add(targetEl);

    results.push({
      label,
      x1: Math.round(rect.left * 10) / 10,
      y1: Math.round(rect.top * 10) / 10,
      x2: Math.round(rect.right * 10) / 10,
      y2: Math.round(rect.bottom * 10) / 10,
      hits,
      tag,
    });
  }

  return { stats, boxes: results };
}
"""


def get_root_domain(url: str) -> str:
    ext = tldextract.extract(url)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return urlparse(url).netloc.lower()


def box_iou(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def box_containment(inner: Dict[str, Any], outer: Dict[str, Any]) -> float:
    ix1 = max(inner["x1"], outer["x1"])
    iy1 = max(inner["y1"], outer["y1"])
    ix2 = min(inner["x2"], outer["x2"])
    iy2 = min(inner["y2"], outer["y2"])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_in = max(0.0, inner["x2"] - inner["x1"]) * max(0.0, inner["y2"] - inner["y1"])
    return inter / area_in if area_in > 0.0 else 0.0


def deduplicate_boxes(boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Resolve overlapping/nested DOM elements keeping the higher-priority, tighter control."""
    # Sort by priority descending, then smaller area first (tighter control)
    sorted_boxes = sorted(
        boxes,
        key=lambda b: (
            -CLASS_PRIORITY.get(b["label"], 0),
            (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]),
        ),
    )
    kept: List[Dict[str, Any]] = []
    for cand in sorted_boxes:
        duplicate = False
        for k in kept:
            iou = box_iou(cand, k)
            if iou >= 0.65:
                duplicate = True
                break
            # If cand wraps an already-kept higher-priority element with nearly same size
            c_in_k = box_containment(cand, k)
            k_in_c = box_containment(k, cand)
            area_c = (cand["x2"] - cand["x1"]) * (cand["y2"] - cand["y1"])
            area_k = (k["x2"] - k["x1"]) * (k["y2"] - k["y1"])
            if (c_in_k >= 0.85 or k_in_c >= 0.85) and max(area_c, area_k) <= 2.2 * min(area_c, area_k):
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def filter_by_pixel_contrast(
    img_arr: np.ndarray, boxes: List[Dict[str, Any]], min_std: float = 3.0
) -> List[Dict[str, Any]]:
    """Reject completely uniform / invisible boxes that have zero visual contrast in pixels."""
    h, w = img_arr.shape[:2]
    kept: List[Dict[str, Any]] = []
    for b in boxes:
        x1 = max(0, min(w - 1, int(round(b["x1"]))))
        y1 = max(0, min(h - 1, int(round(b["y1"]))))
        x2 = max(x1 + 1, min(w, int(round(b["x2"]))))
        y2 = max(y1 + 1, min(h, int(round(b["y2"]))))
        crop = img_arr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        # Compare interior + slight 2px border so solid-colored buttons with sharp edges pass!
        bx1 = max(0, x1 - 2)
        by1 = max(0, y1 - 2)
        bx2 = min(w, x2 + 2)
        by2 = min(h, y2 + 2)
        crop_pad = img_arr[by1:by2, bx1:bx2]
        if float(np.std(crop_pad)) < min_std:
            continue
        kept.append(
            {
                "class_id": CLASS_TO_ID[b["label"]],
                "label": b["label"],
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
            }
        )
    return kept


def is_antibot_or_error_page(page: Page, status: Optional[int]) -> Optional[str]:
    if status is not None and status >= 400:
        return f"http_{status}"
    try:
        title = page.title() or ""
        if ANTIBOT_PATTERNS.search(title):
            return f"antibot_title:{title[:60]}"
        body_head = page.evaluate(
            "() => (document.body ? (document.body.innerText || '').slice(0, 600) : '')"
        )
        if len(body_head.strip()) < 20:
            return "empty_body"
        if ANTIBOT_PATTERNS.search(body_head) and len(body_head.strip()) < 450:
            return "antibot_body"
    except Exception as exc:
        return f"inspect_err:{type(exc).__name__}"
    return None


def capture_views_on_page(
    page: Page,
    entry: UrlEntry,
    root_domain: str,
    viewport_name: str,
    width: int,
    height: int,
    out_img_dir: Path,
    max_scroll_views: int,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    scroll_height = int(page.evaluate("() => Math.max(document.body.scrollHeight, document.documentElement.scrollHeight)"))

    # Compute non-overlapping scroll positions (0 extra HTTP requests!)
    scroll_positions = [0]
    if max_scroll_views >= 2 and scroll_height >= int(height * 1.85):
        scroll_positions.append(min(int(height * 1.05), scroll_height - height))
    if max_scroll_views >= 3 and scroll_height >= int(height * 2.95):
        scroll_positions.append(min(int(height * 2.15), scroll_height - height))

    url_hash = hashlib.md5(entry.url.encode("utf-8")).hexdigest()[:8]
    safe_dom = re.sub(r"[^a-z0-9]+", "_", root_domain)[:24].strip("_")

    for view_idx, sy in enumerate(scroll_positions):
        if sy > 0:
            page.evaluate("(y) => window.scrollTo(0, y)", sy)
            page.wait_for_timeout(450)

        try:
            extracted = page.evaluate(DOM_EXTRACTOR_JS)
        except Exception:
            continue

        raw_boxes = extracted.get("boxes", [])
        stats = extracted.get("stats", {})
        if len(raw_boxes) < 3:
            continue

        img_id = f"{safe_dom}_{url_hash}_{viewport_name}_s{view_idx}"
        img_path = out_img_dir / f"{img_id}.png"
        try:
            page.screenshot(path=str(img_path), full_page=False)
        except Exception:
            continue

        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            img_arr = np.asarray(im_rgb)

        # Reject blank/uniform screenshots
        if float(np.std(img_arr)) < 8.0:
            img_path.unlink(missing_ok=True)
            continue

        deduped = deduplicate_boxes(raw_boxes)
        final_boxes = filter_by_pixel_contrast(img_arr, deduped, min_std=3.0)

        # Cap overly dense link-only spam pages? Keep real pages, just ensure >= 3 boxes
        if len(final_boxes) < 3:
            img_path.unlink(missing_ok=True)
            continue

        # Save compressed JPEG (quality 92) to keep dataset crisp & fast on Hugging Face
        jpg_path = out_img_dir / f"{img_id}.jpg"
        im_rgb.save(jpg_path, format="JPEG", quality=92, optimize=True)
        img_path.unlink(missing_ok=True)

        class_counts: Dict[str, int] = {}
        for b in final_boxes:
            class_counts[b["label"]] = class_counts.get(b["label"], 0) + 1

        records.append(
            {
                "image_id": img_id,
                "file_name": jpg_path.name,
                "url": entry.url,
                "root_domain": root_domain,
                "category": entry.category,
                "lang": entry.lang,
                "viewport": viewport_name,
                "scroll_y": sy,
                "width": width,
                "height": height,
                "num_objects": len(final_boxes),
                "class_counts": class_counts,
                "pipeline_stats": {
                    "raw_dom_candidates": int(stats.get("raw_dom_candidates", 0)),
                    "after_css_filter": int(stats.get("after_css_filter", 0)),
                    "after_occlusion_filter": int(stats.get("after_occlusion_filter", 0)),
                    "after_dedup_and_pixel_filter": len(final_boxes),
                },
                "objects": final_boxes,
            }
        )
    return records


def process_domain_group(
    domain: str,
    entries: List[UrlEntry],
    out_img_dir: Path,
    timeout_ms: int,
    max_desktop_scrolls: int,
    max_mobile_scrolls: int,
    delay_range: Tuple[float, float],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Visit 1-3 URLs of a single domain politely in a fresh ephemeral Chrome context."""
    records: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome",
            headless=True,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
                "--disable-dev-shm-usage",
            ],
        )
        try:
            for idx, entry in enumerate(entries):
                if idx > 0:
                    time.sleep(random.uniform(*delay_range))

                # Desktop capture
                d_ctx = browser.new_context(
                    viewport={"width": 1280, "height": 800},
                    device_scale_factor=1,
                    locale="ru-RU" if entry.lang == "ru" else "en-US",
                    user_agent=(
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/131.0.0.0 Safari/537.36"
                    ),
                )
                d_page = d_ctx.new_page()
                d_page.set_default_timeout(timeout_ms)
                status = None
                try:
                    resp = d_page.goto(entry.url, wait_until="domcontentloaded", timeout=timeout_ms)
                    status = resp.status if resp else None
                    # Give client-side JS frameworks a short polite settle window
                    try:
                        d_page.wait_for_load_state("networkidle", timeout=4500)
                    except Exception:
                        pass
                    d_page.wait_for_timeout(900)

                    reason = is_antibot_or_error_page(d_page, status)
                    if reason:
                        skipped.append({"url": entry.url, "domain": domain, "reason": reason})
                        d_ctx.close()
                        # If a domain returns antibot/403, immediately stop touching this domain!
                        if reason.startswith("antibot") or reason in ("http_403", "http_429"):
                            break
                        continue

                    desktop_scrolls = (
                        max_desktop_scrolls + 1
                        if entry.category == "design_systems"
                        else max_desktop_scrolls
                    )
                    recs = capture_views_on_page(
                        d_page,
                        entry,
                        domain,
                        "desktop",
                        1280,
                        800,
                        out_img_dir,
                        max_scroll_views=min(3, desktop_scrolls),
                    )
                    records.extend(recs)
                except Exception as exc:
                    skipped.append(
                        {"url": entry.url, "domain": domain, "reason": f"desktop_err:{type(exc).__name__}"}
                    )
                    d_ctx.close()
                    continue
                finally:
                    try:
                        d_ctx.close()
                    except Exception:
                        pass

                # Mobile capture (only if desktop succeeded cleanly!)
                time.sleep(random.uniform(0.8, 1.4))
                m_ctx = browser.new_context(
                    viewport={"width": 390, "height": 844},
                    device_scale_factor=1,
                    is_mobile=True,
                    has_touch=True,
                    locale="ru-RU" if entry.lang == "ru" else "en-US",
                    user_agent=(
                        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) "
                        "AppleWebKit/605.1.15 (KHTML, like Gecko) "
                        "Version/17.5 Mobile/15E148 Safari/604.1"
                    ),
                )
                m_page = m_ctx.new_page()
                m_page.set_default_timeout(timeout_ms)
                try:
                    resp = m_page.goto(entry.url, wait_until="domcontentloaded", timeout=timeout_ms)
                    m_status = resp.status if resp else None
                    try:
                        m_page.wait_for_load_state("networkidle", timeout=4000)
                    except Exception:
                        pass
                    m_page.wait_for_timeout(800)

                    m_reason = is_antibot_or_error_page(m_page, m_status)
                    if not m_reason:
                        m_recs = capture_views_on_page(
                            m_page,
                            entry,
                            domain,
                            "mobile",
                            390,
                            844,
                            out_img_dir,
                            max_scroll_views=max_mobile_scrolls,
                        )
                        records.extend(m_recs)
                except Exception:
                    pass
                finally:
                    try:
                        m_ctx.close()
                    except Exception:
                        pass
        finally:
            browser.close()

    return records, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect polite WebGUI dataset with DOM verification.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for images and metadata.")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent distinct domains (keep low: 2-3).")
    parser.add_argument("--timeout-ms", type=int, default=18000)
    parser.add_argument("--desktop-scrolls", type=int, default=2)
    parser.add_argument("--mobile-scrolls", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Skip domains already present in metadata.jsonl.")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_img_dir = out_dir / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.jsonl"
    skip_path = out_dir / "skipped.jsonl"

    urls = get_pilot_urls() if args.mode == "pilot" else CURATED_URLS

    # Group URLs by root domain so one worker visits a domain sequentially and politely
    domain_groups: Dict[str, List[UrlEntry]] = {}
    for u in urls:
        dom = get_root_domain(u.url)
        domain_groups.setdefault(dom, []).append(u)

    done_domains = set()
    if args.resume and meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_domains.add(rec["root_domain"])
        if skip_path.exists():
            with skip_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        done_domains.add(rec["domain"])

    todo = [(d, es) for d, es in domain_groups.items() if d not in done_domains]
    random.Random(42).shuffle(todo)
    print(f"Mode={args.mode} | Total domains={len(domain_groups)} | Remaining={len(todo)} | Workers={args.workers}")

    mode_open = "a" if args.resume else "w"
    total_imgs = 0
    total_objs = 0
    class_totals = {c: 0 for c in CLASS_NAMES}

    with meta_path.open(mode_open, encoding="utf-8") as f_meta, skip_path.open(mode_open, encoding="utf-8") as f_skip:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    process_domain_group,
                    dom,
                    es,
                    out_img_dir,
                    args.timeout_ms,
                    args.desktop_scrolls,
                    args.mobile_scrolls,
                    (1.2, 2.2),
                ): dom
                for dom, es in todo
            }
            pbar = tqdm(as_completed(futures), total=len(futures), desc="Domains")
            for fut in pbar:
                dom = futures[fut]
                try:
                    recs, skips = fut.result()
                except Exception as exc:
                    skips = [{"url": dom, "domain": dom, "reason": f"worker_err:{type(exc).__name__}"}]
                    recs = []

                for r in recs:
                    f_meta.write(json.dumps(r, ensure_ascii=False) + "\n")
                    total_imgs += 1
                    total_objs += r["num_objects"]
                    for k, v in r["class_counts"].items():
                        class_totals[k] = class_totals.get(k, 0) + v
                for s in skips:
                    f_skip.write(json.dumps(s, ensure_ascii=False) + "\n")
                f_meta.flush()
                f_skip.flush()
                pbar.set_postfix(imgs=total_imgs, objs=total_objs, tog=class_totals["toggle"], sel=class_totals["select"])

    print("\n=== COLLECTION SUMMARY ===")
    print(f"Images collected this run: {total_imgs}")
    print(f"Objects collected this run: {total_objs}")
    print("Class counts:", json.dumps(class_totals, indent=2))


if __name__ == "__main__":
    main()
