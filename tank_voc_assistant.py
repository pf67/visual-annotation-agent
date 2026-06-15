#!/usr/bin/env python
"""Draft Pascal VOC annotations for tiny tank targets.

The tool is intentionally conservative: it preserves hand-written XML files,
learns layout anchors from existing annotations, writes a CSV audit trail, and
renders review contact sheets so that low-confidence draft boxes are easy to
check in labelImg.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
NAME_INDEX_RE = re.compile(r"^[A-Za-z](\d{3})_")
LABEL_RE = re.compile(r"^t_(\d{1,2})_(\d{1,3})$")
DEFAULT_VERTICAL_ANGLE = 60


@dataclass(frozen=True)
class Box:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def width(self) -> int:
        return self.xmax - self.xmin

    @property
    def height(self) -> int:
        return self.ymax - self.ymin

    @property
    def center(self) -> tuple[float, float]:
        return ((self.xmin + self.xmax) / 2.0, (self.ymin + self.ymax) / 2.0)

    def clamp(self, width: int, height: int) -> "Box":
        return Box(
            max(0, min(self.xmin, width - 1)),
            max(0, min(self.ymin, height - 1)),
            max(1, min(self.xmax, width)),
            max(1, min(self.ymax, height)),
        )

    def scaled(self, sx: float, sy: float) -> "Box":
        return Box(
            int(round(self.xmin * sx)),
            int(round(self.ymin * sy)),
            int(round(self.xmax * sx)),
            int(round(self.ymax * sy)),
        )


@dataclass
class ObjectAnn:
    label: str
    box: Box
    source: str = "existing"
    score: float = 1.0
    note: str = ""
    vlm_present: bool | None = None
    vlm_confidence: float | None = None
    vlm_reason: str = ""
    vlm_angle: int | None = None


@dataclass
class Anchor:
    label: str
    box: Box
    source_image: str
    source: str
    radius: float


@dataclass
class Candidate:
    label: str
    box: Box
    score: float
    source: str


@dataclass
class Template:
    label: str
    image: np.ndarray
    size: tuple[int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create draft VOC XML annotations for tiny tank images."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--image-dir",
        type=Path,
        required=True,
        help="Directory containing images and existing VOC XML files.",
    )
    common.add_argument(
        "--prompts",
        type=Path,
        default=None,
        help="Optional round_prompts.json path. Defaults to parent/round_prompts.json.",
    )

    sub.add_parser("analyze", parents=[common], help="Inspect image/XML coverage.")

    draft = sub.add_parser("draft", parents=[common], help="Write missing draft XML files.")
    draft.add_argument(
        "--xml-dir",
        type=Path,
        default=None,
        help="Where XML files are written. Defaults to image-dir.",
    )
    draft.add_argument(
        "--review-dir",
        type=Path,
        default=Path("annotation_review"),
        help="Directory for review CSV/contact sheets.",
    )
    draft.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite XML files in xml-dir. Existing source XML is never deleted.",
    )
    draft.add_argument(
        "--copy-existing",
        action="store_true",
        help="Copy existing XML files when xml-dir differs from image-dir.",
    )
    draft.add_argument(
        "--extra-candidates",
        type=int,
        default=0,
        help="Add this many high-scoring unanchored candidates for seeded modes.",
    )
    draft.add_argument(
        "--generic-candidates",
        type=int,
        default=2,
        help="Number of candidates for modes without seed annotations.",
    )
    draft.add_argument(
        "--min-generic-score",
        type=float,
        default=82.0,
        help="Minimum combined score for unseeded generic candidates.",
    )
    draft.add_argument(
        "--no-default-anchors",
        action="store_true",
        help="Disable built-in fallback anchors for A-series mode 5.",
    )
    draft.add_argument(
        "--dry-run",
        action="store_true",
        help="Do all analysis and review rendering without writing XML.",
    )
    draft.add_argument(
        "--auto",
        action="store_true",
        help="Automation preset: VLM selects anchor candidates and filters confident false positives.",
    )
    draft.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N sorted images. Useful for VLM smoke tests.",
    )
    draft.add_argument(
        "--vlm-check",
        action="store_true",
        help="Ask a local multimodal model to check each generated candidate crop.",
    )
    draft.add_argument(
        "--vlm-check-existing",
        action="store_true",
        help="Also run VLM checks on existing XML boxes when --vlm-check is enabled.",
    )
    draft.add_argument(
        "--vlm-endpoint",
        default="http://127.0.0.1:28081/v1/chat/completions",
        help="OpenAI-compatible chat completions endpoint for VLM checks.",
    )
    draft.add_argument(
        "--vlm-model",
        default="Qwen3.6-35B-A3B-APEX-I-Compact.gguf",
        help="Model id exposed by the VLM endpoint.",
    )
    draft.add_argument(
        "--vlm-filter",
        action="store_true",
        help="Drop generated boxes only when VLM confidently says target_present=false.",
    )
    draft.add_argument(
        "--vlm-filter-confidence",
        type=float,
        default=0.90,
        help="Confidence threshold used by --vlm-filter.",
    )
    draft.add_argument(
        "--vlm-select",
        action="store_true",
        help="Use VLM to pick the first true target from several candidates around each seeded anchor.",
    )
    draft.add_argument(
        "--vlm-top-k",
        type=int,
        default=4,
        help="Maximum candidates checked per anchor when --vlm-select is enabled.",
    )
    draft.add_argument(
        "--vlm-accept-confidence",
        type=float,
        default=0.60,
        help="Minimum confidence for accepting a VLM target_present=true answer.",
    )
    draft.add_argument(
        "--vlm-timeout",
        type=int,
        default=60,
        help="Per-candidate VLM request timeout in seconds.",
    )
    draft.add_argument(
        "--keep-rejected-anchors",
        action="store_true",
        help="When all VLM-selected anchor candidates are rejected, keep the best one as a red review box.",
    )

    sheet = sub.add_parser("review-sheet", parents=[common], help="Render XML overlay sheets.")
    sheet.add_argument(
        "--xml-dir",
        type=Path,
        default=None,
        help="XML directory to render. Defaults to image-dir.",
    )
    sheet.add_argument(
        "--review-dir",
        type=Path,
        default=Path("annotation_review"),
        help="Directory for review sheets.",
    )

    repair = sub.add_parser("repair", parents=[common], help="VLM-repair every image and rewrite XML.")
    repair.add_argument(
        "--xml-dir",
        type=Path,
        default=None,
        help="XML directory to rewrite. Defaults to image-dir.",
    )
    repair.add_argument(
        "--review-dir",
        type=Path,
        default=Path("repair_review"),
        help="Directory for repair CSV/contact sheet.",
    )
    repair.add_argument("--limit", type=int, default=0, help="Process only the first N selected images.")
    repair.add_argument("--start-index", type=int, default=1, help="1-based selected image index to start from.")
    repair.add_argument("--dry-run", action="store_true", help="Do not write XML files.")
    repair.add_argument(
        "--empty-only",
        action="store_true",
        help="Only repair images whose current XML has no objects.",
    )
    repair.add_argument(
        "--keep-best-when-empty",
        action="store_true",
        help="If every VLM candidate is rejected, keep the best candidates as reviewable fallback XML boxes.",
    )
    repair.add_argument("--max-candidates", type=int, default=18, help="VLM checks per image.")
    repair.add_argument("--max-objects", type=int, default=2, help="Maximum objects to keep per image.")
    repair.add_argument(
        "--min-vlm-confidence",
        type=float,
        default=0.60,
        help="Minimum confidence for accepting target_present=true.",
    )
    repair.add_argument(
        "--vlm-endpoint",
        default="http://127.0.0.1:28081/v1/chat/completions",
        help="OpenAI-compatible chat completions endpoint for VLM checks.",
    )
    repair.add_argument(
        "--vlm-model",
        default="Qwen3.6-35B-A3B-APEX-I-Compact.gguf",
        help="Model id exposed by the VLM endpoint.",
    )
    repair.add_argument(
        "--vlm-timeout",
        type=int,
        default=60,
        help="Per-candidate VLM request timeout in seconds.",
    )
    return parser.parse_args()


def layout_mode_from_name(name: str) -> int | None:
    match = NAME_INDEX_RE.match(name)
    if not match:
        return None
    index = int(match.group(1))
    return ((index - 1) % 5) + 1


def image_index_from_name(name: str) -> int | None:
    match = NAME_INDEX_RE.match(name)
    return int(match.group(1)) if match else None


def valid_label(label: str) -> bool:
    match = LABEL_RE.match(label)
    if not match:
        return False
    vertical = int(match.group(1))
    horizontal = int(match.group(2))
    return 0 <= vertical <= 90 and 0 <= horizontal < 360


def load_prompt_modes(image_dir: Path, prompts: Path | None) -> dict[str, str]:
    prompt_path = prompts or (image_dir.parent / "round_prompts.json")
    if not prompt_path.exists():
        return {}
    try:
        data = json.loads(prompt_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    modes: dict[str, str] = {}
    for row in data:
        output = str(row.get("output", ""))
        filename = Path(output).name
        if not filename:
            continue
        text = ""
        for line in str(row.get("positive_prompt", "")).splitlines():
            if line.startswith("Object count and placement variation:"):
                text = line.split(":", 1)[1].strip()
                break
        if text:
            modes[filename] = text
    return modes


def list_images(image_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def parse_voc(xml_path: Path) -> tuple[str | None, list[ObjectAnn]]:
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return None, []
    filename = root.findtext("filename")
    objects: list[ObjectAnn] = []
    for node in root.findall("object"):
        label = (node.findtext("name") or "").strip()
        box_node = node.find("bndbox")
        if box_node is None:
            continue
        try:
            box = Box(
                int(float(box_node.findtext("xmin", "0"))),
                int(float(box_node.findtext("ymin", "0"))),
                int(float(box_node.findtext("xmax", "0"))),
                int(float(box_node.findtext("ymax", "0"))),
            )
        except ValueError:
            continue
        objects.append(ObjectAnn(label=label, box=box, source="existing", score=1.0))
    return filename, objects


def load_existing_annotations(xml_dir: Path) -> dict[str, list[ObjectAnn]]:
    by_image: dict[str, list[ObjectAnn]] = {}
    for xml_path in sorted(xml_dir.glob("*.xml")):
        filename, objects = parse_voc(xml_path)
        if filename:
            by_image[filename] = objects
    return by_image


def build_anchors(existing: dict[str, list[ObjectAnn]]) -> dict[int, list[Anchor]]:
    anchors: dict[int, list[Anchor]] = {}
    seen_mode: set[int] = set()
    for filename in sorted(existing):
        mode = layout_mode_from_name(filename)
        if mode is None or mode in seen_mode:
            continue
        valid_objects = [obj for obj in existing[filename] if valid_label(obj.label)]
        if not valid_objects:
            continue
        seen_mode.add(mode)
        anchors[mode] = []
        for obj in valid_objects:
            radius = max(80.0, math.hypot(obj.box.width, obj.box.height) * 3.0)
            anchors[mode].append(
                Anchor(
                    label=obj.label,
                    box=obj.box,
                    source_image=filename,
                    source="seed_xml",
                    radius=radius,
                )
            )
    return anchors


def add_default_anchors(anchors: dict[int, list[Anchor]], image_size: tuple[int, int]) -> None:
    if 5 in anchors:
        return
    width, height = image_size
    if width != 1344 or height != 768:
        return
    # A-series fallback only. These are intentionally broad and flagged as
    # defaults in the CSV, because mode 5 has no hand-labeled seed in the
    # current folder.
    anchors[5] = [
        Anchor("t_60_270", Box(785, 184, 842, 232), "builtin", "default_mode5", 120.0),
        Anchor("t_60_90", Box(570, 612, 625, 654), "builtin", "default_mode5", 135.0),
    ]


def load_templates(image_dir: Path, existing: dict[str, list[ObjectAnn]]) -> list[Template]:
    templates: list[Template] = []
    for filename, objects in existing.items():
        image_path = image_dir / filename
        if not image_path.exists():
            continue
        gray = cv2_read_image(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        for obj in objects:
            if not valid_label(obj.label):
                continue
            pad = 4
            box = Box(
                obj.box.xmin - pad,
                obj.box.ymin - pad,
                obj.box.xmax + pad,
                obj.box.ymax + pad,
            ).clamp(gray.shape[1], gray.shape[0])
            crop = gray[box.ymin : box.ymax, box.xmin : box.xmax]
            if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
                continue
            blur = cv2.GaussianBlur(crop, (0, 0), 3)
            highpass = cv2.absdiff(crop, blur)
            templates.append(Template(obj.label, highpass, (box.width, box.height)))
    return templates


def cv2_read_image(path: Path, flags: int) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def iou(a: Box, b: Box) -> float:
    ix = max(0, min(a.xmax, b.xmax) - max(a.xmin, b.xmin))
    iy = max(0, min(a.ymax, b.ymax) - max(a.ymin, b.ymin))
    inter = ix * iy
    if inter == 0:
        return 0.0
    area_a = max(1, a.width * a.height)
    area_b = max(1, b.width * b.height)
    return inter / float(area_a + area_b - inter)


def center_distance(a: Box, b: Box) -> float:
    ax, ay = a.center
    bx, by = b.center
    return math.hypot(ax - bx, ay - by)


def normalize_tank_box(
    box: Box,
    width: int,
    height: int,
    min_width: int = 28,
    min_height: int = 20,
    scale: float = 1.15,
) -> Box:
    cx, cy = box.center
    target_w = max(float(box.width) * scale, float(min_width))
    target_h = max(float(box.height) * scale, float(min_height))
    return Box(
        int(round(cx - target_w / 2.0)),
        int(round(cy - target_h / 2.0)),
        int(round(cx + target_w / 2.0)),
        int(round(cy + target_h / 2.0)),
    ).clamp(width, height)


def nms(candidates: Iterable[Candidate], overlap: float = 0.25) -> list[Candidate]:
    ordered = sorted(candidates, key=lambda c: c.score, reverse=True)
    keep: list[Candidate] = []
    for candidate in ordered:
        if all(iou(candidate.box, existing.box) < overlap for existing in keep):
            keep.append(candidate)
    return keep


def dense_candidates(
    image_path: Path,
    percentile: float = 99.72,
    max_keep: int = 80,
) -> list[Candidate]:
    image = cv2_read_image(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return []
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 9)
    diff = cv2.absdiff(gray, blur).astype(np.float32)
    dark = cv2.subtract(blur, gray).astype(np.float32)
    edge = cv2.Canny(gray, 35, 95).astype(np.float32)
    score_img = np.clip(diff * 0.75 + dark * 0.65 + edge * 0.20, 0, 255).astype(np.uint8)

    mask = np.zeros_like(gray, np.uint8)
    mask[int(height * 0.16) : int(height * 0.94), int(width * 0.02) : int(width * 0.98)] = 255
    vals = score_img[mask > 0]
    if vals.size == 0:
        return []
    threshold = max(12, int(np.percentile(vals, percentile)))
    binary = np.where((score_img >= threshold) & (mask > 0), 255, 0).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8), iterations=1)

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    candidates: list[Candidate] = []
    for idx in range(1, component_count):
        x, y, w, h, area = [int(v) for v in stats[idx]]
        if area < 14 or area > 900:
            continue
        if w < 8 or h < 5 or w > 70 or h > 55:
            continue
        aspect = w / max(h, 1)
        if aspect < 0.6 or aspect > 5.5:
            continue
        pad_x = max(4, int(w * 0.45))
        pad_y = max(4, int(h * 0.65))
        box = Box(x - pad_x, y - pad_y, x + w + pad_x, y + h + pad_y).clamp(width, height)
        patch = gray[box.ymin : box.ymax, box.xmin : box.xmax]
        local = score_img[box.ymin : box.ymax, box.xmin : box.xmax]
        fill = area / float(max(1, w * h))
        contrast = float(np.percentile(patch, 90) - np.percentile(patch, 10))
        mean_score = float(local.mean())
        elong = max(aspect, 1 / max(aspect, 0.01))
        size_prior = math.exp(-((max(w, h) - 26) / 22) ** 2)
        score = mean_score + 0.9 * contrast + 4.0 * elong + 18 * size_prior
        score -= 18 * abs(fill - 0.35)
        candidates.append(Candidate(label="", box=box, score=score, source="local_contrast"))
    return nms(candidates)[:max_keep]


def template_candidates(image_path: Path, templates: list[Template]) -> list[Candidate]:
    if not templates:
        return []
    gray = cv2_read_image(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return []
    height, width = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    highpass = cv2.absdiff(gray, blur)
    candidates: list[Candidate] = []
    for template in templates:
        for scale in (0.8, 0.9, 1.0, 1.1, 1.25):
            tw = max(6, int(round(template.image.shape[1] * scale)))
            th = max(5, int(round(template.image.shape[0] * scale)))
            if tw >= width or th >= height:
                continue
            resized = cv2.resize(template.image, (tw, th))
            result = cv2.matchTemplate(highpass, resized, cv2.TM_CCOEFF_NORMED)
            if result.size == 0:
                continue
            flat = result.ravel()
            top_n = min(24, flat.size)
            indexes = np.argpartition(flat, -top_n)[-top_n:]
            for flat_index in indexes:
                y, x = np.unravel_index(flat_index, result.shape)
                raw_score = float(result[y, x])
                if raw_score < 0.38:
                    continue
                box = Box(int(x), int(y), int(x + tw), int(y + th)).clamp(width, height)
                cx, cy = box.center
                if cy < height * 0.17 or cy > height * 0.94 or cx < width * 0.02 or cx > width * 0.98:
                    continue
                score = 100.0 * raw_score
                candidates.append(Candidate(template.label, box, score, "template"))
    return nms(candidates)[:100]


def merged_candidates(
    image_path: Path,
    templates: list[Template],
    percentiles: tuple[float, ...] = (99.72,),
) -> list[Candidate]:
    dense: list[Candidate] = []
    for percentile in percentiles:
        dense.extend(dense_candidates(image_path, percentile=percentile, max_keep=100))
    dense = nms(dense)[:180]
    templated = template_candidates(image_path, templates)
    combined: list[Candidate] = []
    for candidate in dense:
        label_scores: dict[str, float] = {}
        bonus = 0.0
        for other in templated:
            overlap = iou(candidate.box, other.box)
            if overlap > 0.05 or center_distance(candidate.box, other.box) < 35:
                bonus = max(bonus, min(40.0, other.score * 0.35))
                if other.label:
                    label_scores[other.label] = max(label_scores.get(other.label, 0.0), other.score)
        label = max(label_scores, key=label_scores.get) if label_scores else ""
        combined.append(
            Candidate(label=label, box=candidate.box, score=candidate.score + bonus, source="merged")
        )
    for candidate in templated:
        combined.append(candidate)
    return nms(combined)[:120]


def choose_for_anchor(anchor: Anchor, candidates: list[Candidate], width: int, height: int) -> ObjectAnn:
    ranked = rank_anchor_candidates(anchor, candidates, width, height, limit=1)
    if ranked:
        return ranked[0]
    return ObjectAnn(
        label=anchor.label,
        box=anchor.box.clamp(width, height),
        source=anchor.source,
        score=0.0,
        note=f"fallback_from_{anchor.source_image}",
    )


def rank_anchor_candidates(
    anchor: Anchor,
    candidates: list[Candidate],
    width: int,
    height: int,
    limit: int,
) -> list[ObjectAnn]:
    scored: list[tuple[float, Candidate]] = []
    for candidate in candidates:
        dist = center_distance(anchor.box, candidate.box)
        if dist > anchor.radius:
            continue
        size_ratio = max(candidate.box.width / max(anchor.box.width, 1), anchor.box.width / max(candidate.box.width, 1))
        size_ratio = max(size_ratio, candidate.box.height / max(anchor.box.height, 1), anchor.box.height / max(candidate.box.height, 1))
        if size_ratio > 3.0:
            continue
        proximity = max(0.0, 1.0 - dist / anchor.radius) * 55.0
        label_bonus = 12.0 if candidate.label == anchor.label else 0.0
        score = candidate.score + proximity + label_bonus
        scored.append((score, candidate))
    objects: list[ObjectAnn] = []
    for score, chosen in sorted(scored, key=lambda item: item[0], reverse=True)[:limit]:
        label = anchor.label if valid_label(anchor.label) else chosen.label
        objects.append(
            ObjectAnn(
                label=label or f"t_{DEFAULT_VERTICAL_ANGLE}_0",
                box=normalize_tank_box(chosen.box, width, height),
                source=chosen.source,
                score=score,
                note=f"anchor_{anchor.source}_{anchor.source_image}",
            )
        )
    return objects


def choose_generic(
    candidates: list[Candidate],
    count: int,
    min_score: float,
    width: int,
    height: int,
) -> list[ObjectAnn]:
    objects: list[ObjectAnn] = []
    for candidate in sorted(candidates, key=lambda c: c.score, reverse=True):
        if candidate.score < min_score:
            continue
        if any(iou(candidate.box, obj.box) > 0.15 for obj in objects):
            continue
        label = candidate.label if valid_label(candidate.label) else f"t_{DEFAULT_VERTICAL_ANGLE}_0"
        objects.append(
            ObjectAnn(
                label=label,
                box=normalize_tank_box(candidate.box, width, height),
                source=f"generic_{candidate.source}",
                score=candidate.score,
                note="unseeded_mode",
            )
        )
        if len(objects) >= count:
            break
    return objects


def parse_json_object(text: str) -> dict[str, object]:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return {"raw": text}
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"raw": text}
    return payload if isinstance(payload, dict) else {"raw": text}


def crop_for_vlm(image_path: Path, box: Box) -> bytes:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        pad = max(48, int(max(box.width, box.height) * 3.2))
        cx, cy = box.center
        crop_rect = (
            max(0, int(round(cx - pad))),
            max(0, int(round(cy - pad))),
            min(image.width, int(round(cx + pad))),
            min(image.height, int(round(cy + pad))),
        )
        crop = image.crop(crop_rect)
    draw = ImageDraw.Draw(crop)
    draw.rectangle(
        (
            box.xmin - crop_rect[0],
            box.ymin - crop_rect[1],
            box.xmax - crop_rect[0],
            box.ymax - crop_rect[1],
        ),
        outline=(0, 255, 0),
        width=3,
    )
    scale = max(1, 384 // max(crop.width, crop.height))
    if scale > 1:
        crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.BICUBIC)
    handle = io.BytesIO()
    crop.save(handle, format="JPEG", quality=92, optimize=True)
    return handle.getvalue()


def run_vlm_check(
    image_path: Path,
    obj: ObjectAnn,
    endpoint: str,
    model: str,
    timeout_s: int = 120,
) -> ObjectAnn:
    import requests

    image_b64 = base64.b64encode(crop_for_vlm(image_path, obj.box)).decode("ascii")
    prompt = (
        "The green rectangle marks one candidate object in a UAV reconnaissance crop. "
        "Return ONLY compact JSON with keys: target_present (boolean), confidence (0-1), "
        "horizontal_angle_deg (integer 0-359 or null), reason (short string). "
        "target_present is true only if the marked rectangle contains a tank or armored tracked vehicle; "
        "it is still true when the rectangle covers only the hull, turret, or tracks of a tiny blurred tank. "
        "false for roads, tree lines, shadows, smoke, terrain, sensor artifacts, or unidentifiable blobs. "
        "Angle is optional and approximate; do not guess it when uncertain."
    )
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 160,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + image_b64},
                    },
                ],
            }
        ],
    }
    try:
        response = requests.post(endpoint, json=payload, timeout=timeout_s)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        parsed = parse_json_object(content)
    except Exception as exc:
        obj.vlm_present = None
        obj.vlm_confidence = None
        obj.vlm_reason = f"vlm_error: {exc}"
        return obj

    present = parsed.get("target_present")
    confidence = parsed.get("confidence")
    angle = parsed.get("horizontal_angle_deg")
    obj.vlm_present = present if isinstance(present, bool) else None
    try:
        obj.vlm_confidence = float(confidence) if confidence is not None else None
    except (TypeError, ValueError):
        obj.vlm_confidence = None
    try:
        angle_int = int(angle) if angle is not None else None
    except (TypeError, ValueError):
        angle_int = None
    obj.vlm_angle = angle_int if angle_int is not None and 0 <= angle_int < 360 else None
    obj.vlm_reason = str(parsed.get("reason", parsed.get("raw", "")))[:500]
    return obj


def maybe_vlm_check_objects(image_path: Path, objects: list[ObjectAnn], args: argparse.Namespace) -> list[ObjectAnn]:
    if not getattr(args, "vlm_check", False):
        return objects
    checked = [
        obj
        if obj.vlm_present is not None or obj.vlm_reason
        else run_vlm_check(
            image_path,
            obj,
            args.vlm_endpoint,
            args.vlm_model,
            timeout_s=getattr(args, "vlm_timeout", 120),
        )
        for obj in objects
    ]
    if not getattr(args, "vlm_filter", False):
        return checked
    kept: list[ObjectAnn] = []
    for obj in checked:
        confident_reject = (
            obj.vlm_present is False
            and obj.vlm_confidence is not None
            and obj.vlm_confidence >= args.vlm_filter_confidence
        )
        keep_rejected_anchor = (
            getattr(args, "keep_rejected_anchors", False)
            and "vlm_false_kept" in obj.note
        )
        if not confident_reject or keep_rejected_anchor:
            kept.append(obj)
    return kept


def choose_for_anchor_with_vlm(
    anchor: Anchor,
    candidates: list[Candidate],
    width: int,
    height: int,
    image_path: Path,
    args: argparse.Namespace,
) -> ObjectAnn | None:
    limit = max(1, int(getattr(args, "vlm_top_k", 4)))
    ranked = rank_anchor_candidates(anchor, candidates, width, height, limit=limit)
    if not ranked:
        ranked = [
            ObjectAnn(
                label=anchor.label,
                box=anchor.box.clamp(width, height),
                source=anchor.source,
                score=0.0,
                note=f"fallback_from_{anchor.source_image}",
            )
        ]

    uncertain: ObjectAnn | None = None
    best_rejected: ObjectAnn | None = None
    for obj in ranked:
        obj = run_vlm_check(
            image_path,
            obj,
            args.vlm_endpoint,
            args.vlm_model,
            timeout_s=getattr(args, "vlm_timeout", 120),
        )
        if obj.vlm_present is True:
            if obj.vlm_confidence is None or obj.vlm_confidence >= args.vlm_accept_confidence:
                obj.note = f"{obj.note};vlm_selected"
                return obj
            if uncertain is None:
                obj.note = f"{obj.note};vlm_true_low_conf"
                uncertain = obj
            continue
        if obj.vlm_present is False:
            confident_reject = (
                obj.vlm_confidence is not None
                and obj.vlm_confidence >= args.vlm_filter_confidence
            )
            if best_rejected is None:
                best_rejected = obj
            if not confident_reject and uncertain is None:
                obj.note = f"{obj.note};vlm_false_low_conf"
                uncertain = obj
            continue
        if uncertain is None:
            obj.note = f"{obj.note};vlm_unknown"
            uncertain = obj

    if uncertain is not None:
        return uncertain
    if getattr(args, "keep_rejected_anchors", False) and best_rejected is not None:
        best_rejected.note = f"{best_rejected.note};vlm_false_kept"
        return best_rejected
    return None


def write_voc_xml(image_path: Path, xml_path: Path, objects: list[ObjectAnn]) -> None:
    with Image.open(image_path) as image:
        width, height = image.size
        depth = len(image.getbands())
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = image_path.parent.name
    ET.SubElement(root, "filename").text = image_path.name
    ET.SubElement(root, "path").text = str(image_path.resolve())
    source = ET.SubElement(root, "source")
    ET.SubElement(source, "database").text = "Unknown"
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = str(depth)
    ET.SubElement(root, "segmented").text = "0"
    for obj in objects:
        node = ET.SubElement(root, "object")
        ET.SubElement(node, "name").text = obj.label
        ET.SubElement(node, "pose").text = "Unspecified"
        ET.SubElement(node, "truncated").text = "0"
        ET.SubElement(node, "difficult").text = "0"
        box = ET.SubElement(node, "bndbox")
        ET.SubElement(box, "xmin").text = str(obj.box.xmin)
        ET.SubElement(box, "ymin").text = str(obj.box.ymin)
        ET.SubElement(box, "xmax").text = str(obj.box.xmax)
        ET.SubElement(box, "ymax").text = str(obj.box.ymax)
    ET.indent(root, space="\t")
    tree = ET.ElementTree(root)
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(xml_path, encoding="utf-8", xml_declaration=False)


def render_review_sheet(
    image_dir: Path,
    annotations: dict[str, list[ObjectAnn]],
    review_dir: Path,
    prefix: str,
    prompt_modes: dict[str, str],
    image_paths: list[Path] | None = None,
) -> Path:
    review_dir.mkdir(parents=True, exist_ok=True)
    images = image_paths if image_paths is not None else list_images(image_dir)
    thumb_w, thumb_h = 672, 384
    label_h = 26
    cols = 2
    rows = math.ceil(len(images) / cols) if images else 1
    canvas = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), (24, 24, 24))
    for idx, image_path in enumerate(images):
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            scale_x = thumb_w / image.width
            scale_y = thumb_h / image.height
            thumb = image.resize((thumb_w, thumb_h))
        draw = ImageDraw.Draw(thumb)
        for obj in annotations.get(image_path.name, []):
            color = (60, 255, 60) if obj.source == "existing" else (255, 214, 48)
            if obj.source.startswith("generic") or obj.source.startswith("default"):
                color = (255, 170, 45)
            if obj.vlm_present is False:
                color = (255, 70, 70)
            box = obj.box.scaled(scale_x, scale_y)
            draw.rectangle((box.xmin, box.ymin, box.xmax, box.ymax), outline=color, width=2)
            label = obj.label
            if obj.vlm_present is not None:
                flag = "T" if obj.vlm_present else "F"
                conf = "" if obj.vlm_confidence is None else f"{obj.vlm_confidence:.2f}"
                label = f"{label} V{flag}{conf}"
            draw.text((box.xmin, max(0, box.ymin - 12)), label, fill=color)
        x = (idx % cols) * thumb_w
        y = (idx // cols) * (thumb_h + label_h)
        canvas.paste(thumb, (x, y))
        bar = ImageDraw.Draw(canvas)
        bar.rectangle((x, y + thumb_h, x + thumb_w, y + thumb_h + label_h), fill=(18, 18, 18))
        mode = layout_mode_from_name(image_path.name)
        text = f"{image_path.name}  mode={mode or '-'}  objects={len(annotations.get(image_path.name, []))}"
        if prompt_modes.get(image_path.name):
            text += f"  {prompt_modes[image_path.name][:46]}"
        bar.text((x + 4, y + thumb_h + 6), text, fill=(230, 230, 230))
    out = review_dir / f"{prefix}_contact_sheet.jpg"
    canvas.save(out, quality=92)
    return out


def write_review_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "image",
        "mode",
        "placement",
        "status",
        "label",
        "xmin",
        "ymin",
        "xmax",
        "ymax",
        "source",
        "score",
        "note",
        "vlm_present",
        "vlm_confidence",
        "vlm_angle",
        "vlm_reason",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def analyze(args: argparse.Namespace) -> int:
    image_dir = args.image_dir.resolve()
    images = list_images(image_dir)
    existing = load_existing_annotations(image_dir)
    prompt_modes = load_prompt_modes(image_dir, args.prompts)
    anchors = build_anchors(existing)
    print(f"image_dir: {image_dir}")
    print(f"images: {len(images)}")
    print(f"xml: {len(existing)}")
    print(f"missing_xml: {sum(1 for image in images if image.name not in existing)}")
    print(f"prompt_rows: {len(prompt_modes)}")
    print("seeded_modes:")
    for mode in range(1, 6):
        mode_anchors = anchors.get(mode, [])
        labels = ", ".join(f"{a.label}@{a.box.xmin},{a.box.ymin},{a.box.xmax},{a.box.ymax}" for a in mode_anchors)
        print(f"  mode {mode}: {len(mode_anchors)} anchors {labels}")
    invalid = [
        (name, obj.label)
        for name, objects in existing.items()
        for obj in objects
        if not valid_label(obj.label)
    ]
    if invalid:
        print("invalid_labels:")
        for filename, label in invalid:
            print(f"  {filename}: {label}")
    return 0


def draft(args: argparse.Namespace) -> int:
    if args.auto:
        args.vlm_check = True
        args.vlm_select = True
        args.vlm_filter = True

    image_dir = args.image_dir.resolve()
    xml_dir = (args.xml_dir or image_dir).resolve()
    review_dir = args.review_dir.resolve()
    images = list_images(image_dir)
    if args.start_index > 1:
        images = images[args.start_index - 1 :]
    if args.limit and args.limit > 0:
        images = images[: args.limit]
    existing_source = load_existing_annotations(image_dir)
    existing_output = load_existing_annotations(xml_dir) if xml_dir.exists() else {}
    prompt_modes = load_prompt_modes(image_dir, args.prompts)
    anchors = build_anchors(existing_source)

    if images and not args.no_default_anchors:
        with Image.open(images[0]) as first:
            add_default_anchors(anchors, first.size)

    templates = load_templates(image_dir, existing_source)
    rows: list[dict[str, object]] = []
    final_annotations: dict[str, list[ObjectAnn]] = dict(existing_source)
    written = 0
    skipped = 0

    if args.copy_existing and xml_dir != image_dir:
        xml_dir.mkdir(parents=True, exist_ok=True)
        for src in image_dir.glob("*.xml"):
            dest = xml_dir / src.name
            if not dest.exists() or args.overwrite:
                if not args.dry_run:
                    shutil.copy2(src, dest)

    for image_path in images:
        mode = layout_mode_from_name(image_path.name)
        xml_path = xml_dir / f"{image_path.stem}.xml"
        if not args.overwrite and (image_path.name in existing_output or xml_path.exists()):
            skipped += 1
            objects = existing_output.get(image_path.name) or existing_source.get(image_path.name, [])
            if args.vlm_check and args.vlm_check_existing:
                objects = maybe_vlm_check_objects(image_path, objects, args)
            final_annotations[image_path.name] = objects
            for obj in objects:
                rows.append(csv_row(image_path.name, mode, prompt_modes, "existing", obj))
            continue

        with Image.open(image_path) as image:
            width, height = image.size
        candidates = merged_candidates(image_path, templates)
        objects: list[ObjectAnn] = []
        used_boxes: list[Box] = []

        for anchor in anchors.get(mode or -1, []):
            if args.vlm_select:
                obj = choose_for_anchor_with_vlm(anchor, candidates, width, height, image_path, args)
                if obj is None:
                    continue
            else:
                obj = choose_for_anchor(anchor, candidates, width, height)
            if all(iou(obj.box, box) < 0.25 for box in used_boxes):
                objects.append(obj)
                used_boxes.append(obj.box)

        if objects and args.extra_candidates > 0:
            extras = [
                obj
                for obj in choose_generic(candidates, args.extra_candidates, args.min_generic_score, width, height)
                if all(iou(obj.box, used) < 0.2 for used in used_boxes)
            ]
            objects.extend(extras[: args.extra_candidates])

        if not objects and args.generic_candidates > 0:
            objects = choose_generic(candidates, args.generic_candidates, args.min_generic_score, width, height)

        objects = maybe_vlm_check_objects(image_path, objects, args)

        if not args.dry_run:
            write_voc_xml(image_path, xml_path, objects)
        written += 1
        final_annotations[image_path.name] = objects
        status = "draft" if objects else "empty_draft"
        if not objects:
            rows.append(
                {
                    "image": image_path.name,
                    "mode": mode or "",
                    "placement": prompt_modes.get(image_path.name, ""),
                    "status": status,
                    "label": "",
                    "xmin": "",
                    "ymin": "",
                    "xmax": "",
                    "ymax": "",
                    "source": "",
                    "score": "",
                    "note": "no_candidate",
                }
            )
        for obj in objects:
            rows.append(csv_row(image_path.name, mode, prompt_modes, status, obj))

    review_csv = review_dir / "review.csv"
    write_review_csv(review_csv, rows)
    sheet_path = render_review_sheet(image_dir, final_annotations, review_dir, "draft", prompt_modes, images)

    print(f"image_dir: {image_dir}")
    print(f"xml_dir: {xml_dir}")
    print(f"review_csv: {review_csv}")
    print(f"review_sheet: {sheet_path}")
    print(f"templates: {len(templates)}")
    print(f"written_xml: {written if not args.dry_run else 0}")
    print(f"would_write_xml: {written if args.dry_run else 0}")
    print(f"skipped_existing: {skipped}")
    return 0


def csv_row(
    image_name: str,
    mode: int | None,
    prompt_modes: dict[str, str],
    status: str,
    obj: ObjectAnn,
) -> dict[str, object]:
    return {
        "image": image_name,
        "mode": mode or "",
        "placement": prompt_modes.get(image_name, ""),
        "status": status,
        "label": obj.label,
        "xmin": obj.box.xmin,
        "ymin": obj.box.ymin,
        "xmax": obj.box.xmax,
        "ymax": obj.box.ymax,
        "source": obj.source,
        "score": f"{obj.score:.2f}",
        "note": obj.note,
        "vlm_present": "" if obj.vlm_present is None else str(obj.vlm_present).lower(),
        "vlm_confidence": "" if obj.vlm_confidence is None else f"{obj.vlm_confidence:.2f}",
        "vlm_angle": "" if obj.vlm_angle is None else obj.vlm_angle,
        "vlm_reason": obj.vlm_reason,
    }


def source_priority(obj: ObjectAnn) -> float:
    if obj.source == "current_xml":
        return 80.0
    if obj.note.startswith("anchor_") or "anchor_" in obj.note:
        return 45.0
    if obj.source.startswith("generic") or obj.source.startswith("global"):
        return 5.0
    return 20.0


def repair_rank(obj: ObjectAnn) -> float:
    confidence = obj.vlm_confidence if obj.vlm_confidence is not None else 0.0
    return obj.score + source_priority(obj) + confidence * 180.0


def maybe_apply_vlm_angle(obj: ObjectAnn) -> None:
    if obj.vlm_angle is None:
        return
    if valid_label(obj.label) and not obj.source.startswith(("global", "generic")):
        return
    snapped = int(round(obj.vlm_angle / 10.0) * 10) % 360
    obj.label = f"t_{DEFAULT_VERTICAL_ANGLE}_{snapped}"


def dedupe_object_candidates(objects: list[ObjectAnn], limit: int) -> list[ObjectAnn]:
    ordered = sorted(objects, key=lambda obj: obj.score + source_priority(obj), reverse=True)
    keep: list[ObjectAnn] = []
    for obj in ordered:
        if obj.box.width < 5 or obj.box.height < 5:
            continue
        if all(iou(obj.box, kept.box) < 0.35 and center_distance(obj.box, kept.box) > 18 for kept in keep):
            keep.append(obj)
        if len(keep) >= limit:
            break
    return keep


def repair_one_image(
    image_path: Path,
    current_objects: list[ObjectAnn],
    anchors: dict[int, list[Anchor]],
    templates: list[Template],
    args: argparse.Namespace,
) -> tuple[list[ObjectAnn], list[ObjectAnn]]:
    with Image.open(image_path) as image:
        width, height = image.size
    mode = layout_mode_from_name(image_path.name)
    candidates = merged_candidates(image_path, templates, percentiles=(99.80, 99.72, 99.55, 99.35))

    object_candidates: list[ObjectAnn] = []
    for obj in current_objects:
        object_candidates.append(
            ObjectAnn(
                label=obj.label,
                box=obj.box.clamp(width, height),
                source="current_xml",
                score=180.0,
                note="from_current_xml",
            )
        )

    for anchor in anchors.get(mode or -1, []):
        object_candidates.extend(rank_anchor_candidates(anchor, candidates, width, height, limit=8))
        object_candidates.append(
            ObjectAnn(
                label=anchor.label,
                box=anchor.box.clamp(width, height),
                source=anchor.source,
                score=20.0,
                note=f"anchor_fallback_{anchor.source_image}",
            )
        )

    for candidate in sorted(candidates, key=lambda c: c.score, reverse=True)[: max(args.max_candidates, 24)]:
        label = candidate.label if valid_label(candidate.label) else f"t_{DEFAULT_VERTICAL_ANGLE}_0"
        object_candidates.append(
            ObjectAnn(
                label=label,
                box=normalize_tank_box(candidate.box, width, height),
                source=f"global_{candidate.source}",
                score=candidate.score,
                note="global_candidate",
            )
        )

    checks = dedupe_object_candidates(object_candidates, limit=max(args.max_candidates, 1))
    checked: list[ObjectAnn] = []
    accepted: list[ObjectAnn] = []
    low_conf_true: list[ObjectAnn] = []
    for obj in checks:
        checked_obj = run_vlm_check(
            image_path,
            obj,
            args.vlm_endpoint,
            args.vlm_model,
            timeout_s=getattr(args, "vlm_timeout", 120),
        )
        maybe_apply_vlm_angle(checked_obj)
        checked.append(checked_obj)
        if checked_obj.vlm_present is True:
            if checked_obj.vlm_confidence is None or checked_obj.vlm_confidence >= args.min_vlm_confidence:
                checked_obj.note = f"{checked_obj.note};repair_vlm_true"
                accepted.append(checked_obj)
            else:
                checked_obj.note = f"{checked_obj.note};repair_vlm_true_low_conf"
                low_conf_true.append(checked_obj)

    if not accepted and low_conf_true:
        accepted = low_conf_true

    fallback_used = False
    final_pool = accepted
    if not final_pool and getattr(args, "keep_best_when_empty", False):
        fallback_used = True
        final_pool = sorted(checked, key=lambda obj: obj.score + source_priority(obj), reverse=True)

    final: list[ObjectAnn] = []
    rank_key = (lambda obj: obj.score + source_priority(obj)) if fallback_used else repair_rank
    for obj in sorted(final_pool, key=rank_key, reverse=True):
        if fallback_used:
            obj.note = f"{obj.note};kept_best_when_empty"
        if all(iou(obj.box, kept.box) < 0.2 and center_distance(obj.box, kept.box) > 24 for kept in final):
            final.append(obj)
        if len(final) >= args.max_objects:
            break
    return final, checked


def repair(args: argparse.Namespace) -> int:
    image_dir = args.image_dir.resolve()
    xml_dir = (args.xml_dir or image_dir).resolve()
    review_dir = args.review_dir.resolve()
    current = load_existing_annotations(xml_dir) if xml_dir.exists() else {}
    images = list_images(image_dir)
    if args.empty_only:
        before = len(images)
        images = [image for image in images if not current.get(image.name, [])]
        print(f"empty_only: selected {len(images)}/{before} images with empty XML", flush=True)
    if args.start_index > 1:
        images = images[args.start_index - 1 :]
    if args.limit and args.limit > 0:
        images = images[: args.limit]
    prompt_modes = load_prompt_modes(image_dir, args.prompts)
    anchors = build_anchors(current)
    if images:
        with Image.open(images[0]) as first:
            add_default_anchors(anchors, first.size)
    templates = load_templates(image_dir, current)

    rows: list[dict[str, object]] = []
    final_annotations: dict[str, list[ObjectAnn]] = {}
    review_csv = review_dir / "repair.csv"
    checked_total = 0
    written = 0
    for index, image_path in enumerate(images, 1):
        mode = layout_mode_from_name(image_path.name)
        current_objects = current.get(image_path.name, [])
        final, checked = repair_one_image(image_path, current_objects, anchors, templates, args)
        checked_total += len(checked)
        final_annotations[image_path.name] = final
        status = "repair" if final else "empty_repair"
        if not args.dry_run:
            write_voc_xml(image_path, xml_dir / f"{image_path.stem}.xml", final)
        written += 1
        if not final:
            rows.append(
                {
                    "image": image_path.name,
                    "mode": mode or "",
                    "placement": prompt_modes.get(image_path.name, ""),
                    "status": status,
                    "label": "",
                    "xmin": "",
                    "ymin": "",
                    "xmax": "",
                    "ymax": "",
                    "source": "",
                    "score": "",
                    "note": f"checked_candidates={len(checked)}",
                    "vlm_present": "",
                    "vlm_confidence": "",
                    "vlm_angle": "",
                    "vlm_reason": "",
                }
            )
        for obj in final:
            rows.append(csv_row(image_path.name, mode, prompt_modes, status, obj))
        write_review_csv(review_csv, rows)
        print(
            f"repaired {index}/{len(images)} {image_path.name}; "
            f"status={status}; objects={len(final)}; "
            f"checked_this={len(checked)}; checked_total={checked_total}",
            flush=True,
        )

    write_review_csv(review_csv, rows)
    sheet_path = render_review_sheet(image_dir, final_annotations, review_dir, "repair", prompt_modes, images)
    print(f"image_dir: {image_dir}")
    print(f"xml_dir: {xml_dir}")
    print(f"review_csv: {review_csv}")
    print(f"review_sheet: {sheet_path}")
    print(f"templates: {len(templates)}")
    print(f"processed_images: {written}")
    print(f"checked_candidates: {checked_total}")
    print(f"written_xml: {0 if args.dry_run else written}")
    return 0


def review_sheet(args: argparse.Namespace) -> int:
    image_dir = args.image_dir.resolve()
    xml_dir = (args.xml_dir or image_dir).resolve()
    review_dir = args.review_dir.resolve()
    annotations = load_existing_annotations(xml_dir)
    prompt_modes = load_prompt_modes(image_dir, args.prompts)
    sheet_path = render_review_sheet(image_dir, annotations, review_dir, "xml", prompt_modes)
    print(f"review_sheet: {sheet_path}")
    return 0


def main() -> int:
    args = parse_args()
    if not args.image_dir.exists():
        print(f"missing image-dir: {args.image_dir}", file=sys.stderr)
        return 2
    if args.command == "analyze":
        return analyze(args)
    if args.command == "draft":
        return draft(args)
    if args.command == "repair":
        return repair(args)
    if args.command == "review-sheet":
        return review_sheet(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
