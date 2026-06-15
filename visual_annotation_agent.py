#!/usr/bin/env python
"""Portable VLM-assisted visual annotation agent for Pascal VOC boxes.

The agent packages the workflow that proved useful in Codex:

1. Generate high-recall local visual candidates.
2. Ask an OpenAI-compatible vision model to judge each marked crop.
3. Keep only model-positive candidates, merge nearby duplicate hits, and write
   an auditable decision CSV plus Pascal VOC XML.
4. Render candidate and after-apply review sheets and write an acceptance
   report that can be used to compare other VLMs.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from tank_voc_assistant import (
    IMAGE_EXTS,
    Box,
    Candidate,
    ObjectAnn,
    center_distance,
    cv2_read_image,
    iou,
    list_images,
    load_existing_annotations,
    load_templates,
    merged_candidates,
    normalize_tank_box,
    parse_json_object,
    parse_voc,
    write_voc_xml,
)


DEFAULT_ENDPOINT = "http://127.0.0.1:28081/v1/chat/completions"
DEFAULT_MODEL = "Qwen3.6-35B-A3B-APEX-I-Compact.gguf"


@dataclass
class AgentCandidate:
    cid: str
    label: str
    box: Box
    source: str
    score: float


@dataclass
class CandidateCheck:
    candidate: AgentCandidate
    target_present: bool | None = None
    confidence: float | None = None
    reason: str = ""
    raw_response: str = ""
    latency_s: float = 0.0
    error: str = ""
    final_keep: bool = False
    cluster_id: str = ""


@dataclass
class FinalCluster:
    cluster_id: str
    label: str
    box: Box
    members: list[CandidateCheck] = field(default_factory=list)

    @property
    def confidence(self) -> float:
        values = [m.confidence for m in self.members if m.confidence is not None]
        return max(values) if values else 0.0

    @property
    def score(self) -> float:
        return max((m.candidate.score for m in self.members), default=0.0) + self.confidence * 100.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a portable VLM visual annotation agent and write VOC XML."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Annotate one image or a directory.")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Single image to annotate.")
    source.add_argument("--image-dir", type=Path, help="Directory of images to annotate.")
    source.add_argument("--image-list", type=Path, help="Text file with one image path per line.")
    run.add_argument("--out-dir", type=Path, required=True, help="Review artifact directory.")
    run.add_argument("--xml-dir", type=Path, default=None, help="Where VOC XML is written.")
    run.add_argument("--reference-xml-dir", type=Path, default=None, help="Optional template seed XML directory.")
    run.add_argument(
        "--reference-image",
        type=Path,
        action="append",
        default=[],
        help="Reference image shown to the VLM as a visual target example. Can be repeated.",
    )
    run.add_argument("--reference-image-dir", type=Path, default=None, help="Directory of reference images shown to the VLM.")
    run.add_argument("--max-reference-images", type=int, default=6, help="Maximum reference images included per VLM call.")
    run.add_argument("--gold-xml", type=Path, default=None, help="Optional gold VOC XML for acceptance comparison.")
    run.add_argument("--start-index", type=int, default=1, help="1-based start index for --image-dir.")
    run.add_argument("--limit", type=int, default=0, help="Max images for --image-dir.")
    run.add_argument("--label", default="tank", help="Final class label to write.")
    run.add_argument(
        "--target-description",
        default="tank or armored tracked vehicle on land",
        help="What the VLM should accept as a positive target.",
    )
    run.add_argument(
        "--negative-description",
        default="roads, road intersections, beach marks, waves, tree lines, shadows, smoke, terrain texture, sensor artifacts, or unidentifiable blobs",
        help="What the VLM should reject.",
    )
    run.add_argument("--scene-hint", default="", help="Optional scene hint included in VLM prompts.")
    run.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="OpenAI-compatible chat completions endpoint or /v1 base.")
    run.add_argument("--model", default=DEFAULT_MODEL, help="Model id.")
    run.add_argument("--timeout", type=int, default=75, help="Per-candidate VLM timeout seconds.")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--max-tokens", type=int, default=180)
    run.add_argument("--max-candidates", type=int, default=16, help="Candidate crops checked per image.")
    run.add_argument(
        "--candidate-pool",
        type=int,
        default=0,
        help="Pre-rerank candidate pool size. Defaults to max-candidates, or 4x max-candidates with coastal prior.",
    )
    run.add_argument(
        "--coastal-land-prior",
        action="store_true",
        help="Softly down-rank sea/surf candidates and up-rank small dark land candidates.",
    )
    run.add_argument(
        "--dark-land-candidates",
        action="store_true",
        help="Add a high-recall small dark-object candidate source over the land band.",
    )
    run.add_argument(
        "--vlm-tile-proposals",
        action="store_true",
        help="Ask the VLM to propose rough boxes from overlapping land tiles, then snap them to local dark blobs.",
    )
    run.add_argument("--tile-width", type=int, default=560, help="Tile proposal crop width.")
    run.add_argument("--tile-height", type=int, default=340, help="Tile proposal crop height.")
    run.add_argument("--tile-step-x", type=int, default=280, help="Tile proposal horizontal stride.")
    run.add_argument("--tile-step-y", type=int, default=170, help="Tile proposal vertical stride.")
    run.add_argument("--tile-y-min-frac", type=float, default=0.14, help="Top fraction for tile proposal scan.")
    run.add_argument("--tile-y-max-frac", type=float, default=0.74, help="Bottom fraction for tile proposal scan.")
    run.add_argument("--max-tile-calls", type=int, default=12, help="Maximum VLM tile proposal calls per image.")
    run.add_argument("--max-tile-proposals", type=int, default=16, help="Maximum tile-derived candidates kept before final rerank.")
    run.add_argument("--tile-proposal-confidence", type=float, default=0.62, help="Minimum confidence for tile proposal boxes.")
    run.add_argument("--min-objects", type=int, default=0, help="Minimum final object count for acceptance.")
    run.add_argument("--max-objects", type=int, default=2, help="Maximum final objects per image.")
    run.add_argument("--min-confidence", type=float, default=0.55, help="Minimum confidence for VLM-positive candidates.")
    run.add_argument("--candidate-scale", type=float, default=1.15, help="Scale applied to raw CV candidates.")
    run.add_argument("--min-box-width", type=int, default=28)
    run.add_argument("--min-box-height", type=int, default=20)
    run.add_argument("--final-pad", type=int, default=4, help="Pixels added around merged final clusters.")
    run.add_argument("--cluster-distance", type=float, default=48.0, help="Merge positive hits with nearby centers.")
    run.add_argument("--cluster-iou", type=float, default=0.04, help="Merge positive hits when boxes overlap.")
    run.add_argument("--nms-iou", type=float, default=0.22, help="Suppress duplicate final clusters above this IoU.")
    run.add_argument("--gold-iou-threshold", type=float, default=0.30, help="Gold acceptance IoU threshold.")
    run.add_argument("--expected-objects", type=int, default=None, help="Expected final object count for acceptance.")
    run.add_argument("--dry-run", action="store_true", help="Do not write XML.")
    run.add_argument("--skip-health", action="store_true", help="Skip /models endpoint probe.")

    sub.add_parser("probe", help="Probe the default local Qwen-compatible endpoint.")
    return parser.parse_args()


def normalize_endpoint(endpoint: str) -> str:
    cleaned = endpoint.rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned + "/chat/completions"
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return cleaned


def models_endpoint(chat_endpoint: str) -> str:
    return re.sub(r"/chat/completions$", "/models", normalize_endpoint(chat_endpoint))


def probe_endpoint(endpoint: str, timeout_s: int = 5) -> dict[str, object]:
    import requests

    url = models_endpoint(endpoint)
    started = time.time()
    response = requests.get(url, timeout=timeout_s)
    latency = time.time() - started
    response.raise_for_status()
    payload = response.json()
    return {"url": url, "latency_s": latency, "payload": payload}


def target_images(args: argparse.Namespace) -> list[Path]:
    if args.image is not None:
        return [args.image.resolve()]
    if args.image_list is not None:
        base = args.image_list.resolve().parent
        images: list[Path] = []
        for raw_line in args.image_list.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            path = Path(line)
            if not path.is_absolute():
                path = base / path
            images.append(path.resolve())
        return images
    images = list_images(args.image_dir.resolve())
    if args.start_index > 1:
        images = images[args.start_index - 1 :]
    if args.limit > 0:
        images = images[: args.limit]
    return images


def reference_image_paths(args: argparse.Namespace) -> list[Path]:
    paths: list[Path] = []
    for path in getattr(args, "reference_image", []) or []:
        resolved = path.resolve()
        if resolved.exists() and resolved.is_file() and resolved.suffix.lower() in IMAGE_EXTS:
            paths.append(resolved)
    ref_dir = getattr(args, "reference_image_dir", None)
    if ref_dir is not None and ref_dir.exists():
        paths.extend(list_images(ref_dir.resolve()))
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
        if len(unique) >= max(0, getattr(args, "max_reference_images", 6)):
            break
    return unique


def reference_image_content(args: argparse.Namespace) -> list[dict[str, object]]:
    cached = getattr(args, "_reference_image_content", None)
    if cached is not None:
        return cached
    content: list[dict[str, object]] = []
    for index, path in enumerate(reference_image_paths(args), 1):
        try:
            with Image.open(path) as src:
                image = src.convert("RGB")
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            content.append({"type": "text", "text": f"Reference image {index}: target appearance hint only."})
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_jpeg_b64(image)}})
        except Exception:
            continue
    setattr(args, "_reference_image_content", content)
    return content


def renumber_candidates(candidates: list[AgentCandidate]) -> list[AgentCandidate]:
    for index, cand in enumerate(candidates, 1):
        cand.cid = f"C{index:02d}"
    return candidates


def dedupe_candidates(candidates: Iterable[AgentCandidate], limit: int) -> list[AgentCandidate]:
    kept: list[AgentCandidate] = []
    for cand in sorted(candidates, key=lambda c: c.score, reverse=True):
        if cand.box.width < 6 or cand.box.height < 5:
            continue
        duplicate = False
        for existing in kept:
            if iou(cand.box, existing.box) > 0.55 or center_distance(cand.box, existing.box) < 8:
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(cand)
        if len(kept) >= limit:
            break
    return renumber_candidates(kept)


def crop_rgb_metrics(image: Image.Image, box: Box) -> dict[str, float]:
    width, height = image.size
    pad_x = max(2, int(round(box.width * 0.25)))
    pad_y = max(2, int(round(box.height * 0.35)))
    rect = (
        max(0, box.xmin - pad_x),
        max(0, box.ymin - pad_y),
        min(width, box.xmax + pad_x),
        min(height, box.ymax + pad_y),
    )
    crop = image.crop(rect).convert("RGB")
    if crop.width > 48 or crop.height > 48:
        crop.thumbnail((48, 48), Image.Resampling.BILINEAR)
    pixels = list(crop.getdata())
    if not pixels:
        return {"r": 0.0, "g": 0.0, "b": 0.0, "brightness": 0.0, "dark_fraction": 0.0}
    total = float(len(pixels))
    r = sum(pixel[0] for pixel in pixels) / total
    g = sum(pixel[1] for pixel in pixels) / total
    b = sum(pixel[2] for pixel in pixels) / total
    brightness_values = [(pixel[0] + pixel[1] + pixel[2]) / 3.0 for pixel in pixels]
    brightness = sum(brightness_values) / total
    dark_fraction = sum(1 for value in brightness_values if value < 78.0) / total
    return {"r": r, "g": g, "b": b, "brightness": brightness, "dark_fraction": dark_fraction}


def coastal_land_adjustment(image: Image.Image, cand: AgentCandidate) -> float:
    _, cy = cand.box.center
    height = image.height
    yn = cy / max(1, height)
    metrics = crop_rgb_metrics(image, cand.box)
    r = metrics["r"]
    g = metrics["g"]
    b = metrics["b"]
    brightness = metrics["brightness"]
    dark_fraction = metrics["dark_fraction"]

    adjustment = 0.0
    if 0.24 <= yn <= 0.58:
        adjustment += 18.0
    elif 0.18 <= yn < 0.24:
        adjustment += 4.0
    elif 0.58 < yn <= 0.64:
        adjustment -= 8.0
    elif 0.64 < yn <= 0.72:
        adjustment -= 28.0
    elif yn > 0.72:
        adjustment -= 48.0
    else:
        adjustment -= 14.0

    blue_green_bias = (b - r) + 0.5 * (g - r)
    water_like = yn > 0.52 and blue_green_bias > 8.0 and dark_fraction < 0.20
    if water_like:
        adjustment -= 22.0
    if yn > 0.56 and brightness > 128.0 and dark_fraction < 0.08:
        adjustment -= 16.0
    if 0.24 <= yn <= 0.60 and dark_fraction >= 0.035:
        adjustment += min(20.0, dark_fraction * 140.0)
    if 0.28 <= yn <= 0.58 and cand.box.width >= cand.box.height:
        adjustment += 4.0
    return adjustment


def rerank_coastal_candidates(image_path: Path, candidates: list[AgentCandidate]) -> list[AgentCandidate]:
    with Image.open(image_path) as src:
        image = src.convert("RGB")
    adjusted: list[AgentCandidate] = []
    for cand in candidates:
        delta = coastal_land_adjustment(image, cand)
        cand.score += delta
        cand.source = f"{cand.source};coastal_prior={delta:+.1f}"
        adjusted.append(cand)
    adjusted.sort(key=lambda c: c.score, reverse=True)
    return renumber_candidates(adjusted)


def image_jpeg_b64(image: Image.Image, quality: int = 92) -> str:
    handle = io.BytesIO()
    image.convert("RGB").save(handle, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(handle.getvalue()).decode("ascii")


def candidate_scan_positions(length: int, window: int, step: int, start: int = 0, stop: int | None = None) -> list[int]:
    stop = length if stop is None else min(length, stop)
    window = min(window, length)
    step = max(1, step)
    first = max(0, min(start, length - window))
    last = max(first, stop - window)
    positions = list(range(first, last + 1, step))
    if positions[-1] != last:
        positions.append(last)
    return sorted(set(positions))


def tile_rects(width: int, height: int, args: argparse.Namespace) -> list[tuple[int, int, int, int]]:
    y_min = int(round(height * args.tile_y_min_frac))
    y_max = int(round(height * args.tile_y_max_frac))
    xs = candidate_scan_positions(width, args.tile_width, args.tile_step_x)
    ys = candidate_scan_positions(height, args.tile_height, args.tile_step_y, y_min, y_max)
    rects: list[tuple[int, int, int, int]] = []
    for y in ys:
        for x in xs:
            rects.append((x, y, min(width, x + args.tile_width), min(height, y + args.tile_height)))
    return rects[: max(1, args.max_tile_calls)]


def append_jsonl(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def tile_prompt(tile_id: str, rect: tuple[int, int, int, int], displayed_size: tuple[int, int], args: argparse.Namespace) -> str:
    return (
        f"This is tile {tile_id} cropped from a 1344x768 coastal UAV reconnaissance image. "
        f"Original tile rectangle is {rect}. The displayed tile pixel size is {displayed_size[0]}x{displayed_size[1]}. "
        f"Find only visible {args.target_description} bodies on land inside this tile. "
        'Return ONLY compact JSON: {"objects":[{"box":[xmin,ymin,xmax,ymax],"confidence":0.0,"reason":"short"}]}. '
        f"Box coordinates must be inside the displayed tile size: 0<=xmin<xmax<={displayed_size[0]} and 0<=ymin<ymax<={displayed_size[1]}. "
        "Reject terrain texture, roads, tracks, surf, water, smoke, shadows, and objects outside the tile. "
        "If uncertain or no vehicle body is visible, return {\"objects\":[]}."
    )


def call_vlm_tile(image_path: Path, image: Image.Image, rect: tuple[int, int, int, int], tile_index: int, args: argparse.Namespace) -> dict[str, object]:
    import requests

    x1, y1, x2, y2 = rect
    crop = image.crop(rect).convert("RGB")
    scale = 2
    displayed = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.BICUBIC)
    tile_id = f"T{tile_index:02d}"
    payload = {
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": max(args.max_tokens, 360),
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": tile_prompt(tile_id, rect, displayed.size, args)},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + image_jpeg_b64(displayed)},
                    },
                ],
            }
        ],
    }
    started = time.time()
    row: dict[str, object] = {
        "image": image_path.name,
        "tile_id": tile_id,
        "rect": [x1, y1, x2, y2],
        "displayed_size": [displayed.width, displayed.height],
        "scale": scale,
        "objects": [],
        "raw_response": "",
        "latency_s": 0.0,
        "error": "",
    }
    try:
        response = requests.post(normalize_endpoint(args.endpoint), json=payload, timeout=args.timeout)
        row["latency_s"] = time.time() - started
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        row["raw_response"] = str(content)
        parsed = parse_json_object(str(content))
        objects = parsed.get("objects")
        row["objects"] = objects if isinstance(objects, list) else []
    except Exception as exc:
        row["latency_s"] = time.time() - started
        row["error"] = str(exc)
    return row


def box_from_tile_object(
    obj: object,
    rect: tuple[int, int, int, int],
    displayed_size: tuple[int, int],
    full_size: tuple[int, int],
) -> tuple[Box | None, float]:
    if not isinstance(obj, dict):
        return None, 0.0
    raw_box = obj.get("box")
    if not isinstance(raw_box, list) or len(raw_box) != 4:
        return None, 0.0
    try:
        x1, y1, x2, y2 = [float(value) for value in raw_box]
    except (TypeError, ValueError):
        return None, 0.0
    if x2 <= x1 or y2 <= y1:
        return None, 0.0
    try:
        confidence = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    rx1, ry1, rx2, ry2 = rect
    tile_w = rx2 - rx1
    tile_h = ry2 - ry1
    shown_w, shown_h = displayed_size
    full_w, full_h = full_size

    def fits(width: int, height: int, slack: float = 0.10) -> bool:
        return x1 >= -width * slack and y1 >= -height * slack and x2 <= width * (1 + slack) and y2 <= height * (1 + slack)

    if fits(shown_w, shown_h):
        scale_x = tile_w / float(shown_w)
        scale_y = tile_h / float(shown_h)
        mapped = Box(
            int(round(rx1 + x1 * scale_x)),
            int(round(ry1 + y1 * scale_y)),
            int(round(rx1 + x2 * scale_x)),
            int(round(ry1 + y2 * scale_y)),
        )
    elif fits(tile_w, tile_h):
        mapped = Box(
            int(round(rx1 + x1)),
            int(round(ry1 + y1)),
            int(round(rx1 + x2)),
            int(round(ry1 + y2)),
        )
    elif 0 <= x1 < x2 <= full_w and 0 <= y1 < y2 <= full_h:
        mapped = Box(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
    else:
        return None, confidence
    return mapped.clamp(full_w, full_h), confidence


def snap_to_dark_blob(
    image_bgr: np.ndarray,
    rough_box: Box,
    args: argparse.Namespace,
    confidence: float,
) -> list[AgentCandidate]:
    height, width = image_bgr.shape[:2]
    cx, cy = rough_box.center
    radius_x = int(max(42, rough_box.width * 2.4, args.min_box_width * 2.2))
    radius_y = int(max(34, rough_box.height * 2.6, args.min_box_height * 2.4))
    x1 = max(0, int(round(cx - radius_x)))
    y1 = max(0, int(round(cy - radius_y)))
    x2 = min(width, int(round(cx + radius_x)))
    y2 = min(height, int(round(cy + radius_y)))
    if x2 <= x1 or y2 <= y1:
        return []

    crop = image_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 5)
    dark = cv2.subtract(blur, gray).astype(np.float32)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8)).astype(np.float32)
    edge = cv2.Canny(gray, 25, 85).astype(np.float32)
    score_img = np.clip(blackhat * 1.15 + dark * 0.90 + edge * 0.10, 0, 255).astype(np.uint8)
    vals = score_img.ravel()
    if vals.size == 0:
        return []

    candidates: list[AgentCandidate] = []
    thresholds = sorted({max(8, int(np.percentile(vals, p))) for p in (99.4, 98.8, 98.1, 97.2)}, reverse=True)
    for threshold in thresholds:
        binary = np.where(score_img >= threshold, 255, 0).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((2, 4), np.uint8), iterations=1)
        component_count, _, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
        for idx in range(1, component_count):
            lx, ly, w, h, area = [int(v) for v in stats[idx]]
            if area < 4 or area > 620:
                continue
            if w < 3 or h < 2 or w > 64 or h > 48:
                continue
            aspect = w / max(1, h)
            if aspect < 0.35 or aspect > 8.0:
                continue
            ccx, ccy = centroids[idx]
            full_cx = x1 + float(ccx)
            full_cy = y1 + float(ccy)
            distance = ((full_cx - cx) ** 2 + (full_cy - cy) ** 2) ** 0.5
            if distance > max(radius_x, radius_y) * 0.92:
                continue
            pad_x = max(4, int(round(w * 0.85)))
            pad_y = max(4, int(round(h * 1.05)))
            raw = Box(x1 + lx - pad_x, y1 + ly - pad_y, x1 + lx + w + pad_x, y1 + ly + h + pad_y).clamp(width, height)
            box = normalize_tank_box(
                raw,
                width,
                height,
                min_width=max(16, args.min_box_width),
                min_height=max(12, args.min_box_height),
                scale=max(1.0, min(args.candidate_scale, 1.18)),
            )
            patch = gray[max(0, ly - 2) : min(gray.shape[0], ly + h + 2), max(0, lx - 2) : min(gray.shape[1], lx + w + 2)]
            contrast = float(np.percentile(patch, 92) - np.percentile(patch, 8)) if patch.size else 0.0
            local_peak = float(score_img[max(0, ly - 2) : min(gray.shape[0], ly + h + 2), max(0, lx - 2) : min(gray.shape[1], lx + w + 2)].max())
            size_prior = np.exp(-((max(w, h) - 18.0) / 22.0) ** 2)
            score = 78.0 + confidence * 42.0 + local_peak * 0.18 + contrast * 0.35 + float(size_prior) * 12.0
            score -= distance * 0.10
            candidates.append(AgentCandidate("", args.label, box, "vlm_tile_snap", float(score)))

    rough = normalize_tank_box(
        rough_box,
        width,
        height,
        min_width=max(18, args.min_box_width),
        min_height=max(12, args.min_box_height),
        scale=max(1.0, min(args.candidate_scale, 1.15)),
    )
    candidates.append(AgentCandidate("", args.label, rough, "vlm_tile_rough", 88.0 + confidence * 34.0))
    return dedupe_candidates(candidates, 3)


def vlm_tile_candidates(image_path: Path, args: argparse.Namespace, width: int, height: int) -> list[AgentCandidate]:
    image_bgr = cv2_read_image(image_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        return []
    with Image.open(image_path) as src:
        image = src.convert("RGB")
    proposals: list[AgentCandidate] = []
    debug_path = args.out_dir.resolve() / "tile_proposals.jsonl"
    for tile_index, rect in enumerate(tile_rects(width, height, args), 1):
        row = call_vlm_tile(image_path, image, rect, tile_index, args)
        append_jsonl(debug_path, row)
        objects = row.get("objects", [])
        if not isinstance(objects, list):
            continue
        displayed = row.get("displayed_size", [rect[2] - rect[0], rect[3] - rect[1]])
        displayed_size = (int(displayed[0]), int(displayed[1])) if isinstance(displayed, list) and len(displayed) == 2 else (rect[2] - rect[0], rect[3] - rect[1])
        for obj in objects:
            rough, confidence = box_from_tile_object(obj, rect, displayed_size, (width, height))
            if rough is None or confidence < args.tile_proposal_confidence:
                continue
            proposals.extend(snap_to_dark_blob(image_bgr, rough, args, confidence))
    return dedupe_candidates(proposals, args.max_tile_proposals)


def dark_land_candidates(image_path: Path, args: argparse.Namespace, width: int, height: int) -> list[AgentCandidate]:
    image = cv2_read_image(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 7)
    dark = cv2.subtract(blur, gray).astype(np.float32)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((13, 13), np.uint8)).astype(np.float32)
    edge = cv2.Canny(gray, 30, 90).astype(np.float32)
    score_img = np.clip(blackhat * 1.05 + dark * 0.80 + edge * 0.12, 0, 255).astype(np.uint8)

    mask = np.zeros_like(gray, np.uint8)
    mask[int(height * 0.18) : int(height * 0.66), int(width * 0.02) : int(width * 0.98)] = 255
    vals = score_img[mask > 0]
    if vals.size == 0:
        return []

    candidates: list[AgentCandidate] = []
    thresholds = sorted({max(10, int(np.percentile(vals, p))) for p in (99.78, 99.55, 99.30, 99.05, 98.70)}, reverse=True)
    for threshold in thresholds:
        binary = np.where((score_img >= threshold) & (mask > 0), 255, 0).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((2, 4), np.uint8), iterations=1)
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        for idx in range(1, component_count):
            x, y, w, h, area = [int(v) for v in stats[idx]]
            if area < 5 or area > 520:
                continue
            if w < 4 or h < 3 or w > 58 or h > 42:
                continue
            aspect = w / max(1, h)
            if aspect < 0.45 or aspect > 7.0:
                continue
            raw_box = Box(x, y, x + w, y + h).clamp(width, height)
            cx, cy = raw_box.center
            if cy < height * 0.18 or cy > height * 0.66:
                continue
            pad_x = max(4, int(round(w * 0.75)))
            pad_y = max(4, int(round(h * 0.90)))
            box = Box(x - pad_x, y - pad_y, x + w + pad_x, y + h + pad_y).clamp(width, height)
            box = normalize_tank_box(
                box,
                width,
                height,
                min_width=max(16, args.min_box_width),
                min_height=max(12, args.min_box_height),
                scale=max(1.0, min(args.candidate_scale, 1.18)),
            )
            patch = gray[box.ymin : box.ymax, box.xmin : box.xmax]
            local = score_img[box.ymin : box.ymax, box.xmin : box.xmax]
            if patch.size == 0 or local.size == 0:
                continue
            contrast = float(np.percentile(patch, 92) - np.percentile(patch, 8))
            local_peak = float(local.max())
            local_mean = float(local.mean())
            size_prior = np.exp(-((max(w, h) - 18.0) / 22.0) ** 2)
            y_bonus = 12.0 if 0.24 <= (cy / max(1, height)) <= 0.58 else 0.0
            score = local_peak * 0.38 + local_mean * 0.42 + contrast * 0.70 + 18.0 * float(size_prior) + y_bonus
            candidates.append(AgentCandidate("", args.label, box, "dark_land", float(score)))
    return candidates


def generate_candidates(image_path: Path, args: argparse.Namespace) -> list[AgentCandidate]:
    with Image.open(image_path) as image:
        width, height = image.size
    templates = []
    image_dir = image_path.parent
    if args.reference_xml_dir is not None:
        reference = load_existing_annotations(args.reference_xml_dir.resolve())
        templates = load_templates(image_dir, reference)
    raw: list[Candidate] = merged_candidates(
        image_path,
        templates,
        percentiles=(99.85, 99.72, 99.55, 99.35, 99.15, 98.90),
    )
    agent_candidates: list[AgentCandidate] = []
    for raw_cand in raw:
        box = normalize_tank_box(
            raw_cand.box,
            width,
            height,
            min_width=args.min_box_width,
            min_height=args.min_box_height,
            scale=args.candidate_scale,
        )
        agent_candidates.append(
            AgentCandidate(
                cid="",
                label=args.label,
                box=box,
                source=raw_cand.source,
                score=raw_cand.score,
            )
        )
    if args.dark_land_candidates or args.coastal_land_prior:
        agent_candidates.extend(dark_land_candidates(image_path, args, width, height))
    if args.vlm_tile_proposals:
        agent_candidates.extend(vlm_tile_candidates(image_path, args, width, height))
    if args.candidate_pool > 0:
        pool_limit = max(args.max_candidates, args.candidate_pool)
    elif args.coastal_land_prior:
        pool_limit = max(args.max_candidates, args.max_candidates * 4)
    else:
        pool_limit = args.max_candidates
    pooled = dedupe_candidates(agent_candidates, pool_limit)
    if args.coastal_land_prior:
        pooled = rerank_coastal_candidates(image_path, pooled)
    return renumber_candidates(pooled[: args.max_candidates])


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, color: tuple[int, int, int]) -> None:
    bbox = draw.textbbox(xy, text)
    draw.rectangle((bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1), fill=(0, 0, 0))
    draw.text(xy, text, fill=color)


def render_candidate_sheet(image_path: Path, candidates: list[AgentCandidate], out_path: Path) -> None:
    with Image.open(image_path) as src:
        image = src.convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    colors = [
        (0, 230, 118),
        (255, 202, 40),
        (64, 196, 255),
        (255, 82, 82),
        (179, 136, 255),
        (255, 152, 0),
    ]
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    full_w = 760
    scale = full_w / image.width
    full = image.resize((full_w, int(image.height * scale)), Image.Resampling.LANCZOS)
    fd = ImageDraw.Draw(full)
    fd.text((8, 8), image_path.name, fill="white", font=font, stroke_width=2, stroke_fill="black")
    for idx, cand in enumerate(candidates):
        color = colors[idx % len(colors)]
        b = cand.box.scaled(scale, scale)
        fd.rectangle((b.xmin, b.ymin, b.xmax, b.ymax), outline=color, width=3)
        draw_label(fd, (b.xmin, max(0, b.ymin - 16)), cand.cid, color)

    crop_w, crop_h = 280, 210
    cols = 3
    rows = max(1, (len(candidates) + cols - 1) // cols)
    gap = 12
    right_w = cols * crop_w + (cols - 1) * gap
    canvas_w = full_w + gap + right_w
    canvas_h = max(full.height, rows * crop_h + (rows - 1) * gap)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 240))
    canvas.paste(full, (0, 0))

    for idx, cand in enumerate(candidates):
        color = colors[idx % len(colors)]
        crop = crop_for_model(image, cand.box, mark_color=color)
        crop = crop.resize((crop_w, crop_h), Image.Resampling.LANCZOS)
        cd = ImageDraw.Draw(crop)
        draw_label(cd, (4, 4), f"{cand.cid} score={cand.score:.1f}", color)
        x = full_w + gap + (idx % cols) * (crop_w + gap)
        y = (idx // cols) * (crop_h + gap)
        canvas.paste(crop, (x, y))
    canvas.save(out_path, quality=94)


def crop_for_model(image: Image.Image, box: Box, mark_color: tuple[int, int, int] = (0, 255, 0)) -> Image.Image:
    pad = max(54, int(max(box.width, box.height) * 3.0))
    cx, cy = box.center
    rect = (
        max(0, int(round(cx - pad))),
        max(0, int(round(cy - pad))),
        min(image.width, int(round(cx + pad))),
        min(image.height, int(round(cy + pad))),
    )
    crop = image.crop(rect).convert("RGB")
    draw = ImageDraw.Draw(crop)
    draw.rectangle(
        (
            box.xmin - rect[0],
            box.ymin - rect[1],
            box.xmax - rect[0],
            box.ymax - rect[1],
        ),
        outline=mark_color,
        width=3,
    )
    return crop


def crop_jpeg_b64(image_path: Path, box: Box) -> str:
    with Image.open(image_path) as src:
        crop = crop_for_model(src.convert("RGB"), box)
    scale = max(1, 448 // max(crop.width, crop.height))
    if scale > 1:
        crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.BICUBIC)
    handle = io.BytesIO()
    crop.save(handle, format="JPEG", quality=92, optimize=True)
    return base64.b64encode(handle.getvalue()).decode("ascii")


def vlm_prompt(args: argparse.Namespace, cid: str) -> str:
    scene = f" Scene hint: {args.scene_hint}" if args.scene_hint else ""
    references = (
        " Reference images, if present, are appearance hints only; do not answer about them."
        if reference_image_paths(args)
        else ""
    )
    return (
        f"The green rectangle marks candidate {cid} in a UAV reconnaissance crop.{scene}{references} "
        f"Return ONLY compact JSON with keys target_present, confidence, reason. "
        f"target_present must be true only when the green rectangle directly covers or intersects the visible body of a {args.target_description}. "
        "Return false if a vehicle is merely nearby, outside the rectangle, or only suggested by roads/tracks. "
        f"Return false for {args.negative_description}. "
        "Use confidence from 0 to 1. Keep reason under 20 words."
    )


def call_vlm(image_path: Path, cand: AgentCandidate, args: argparse.Namespace) -> CandidateCheck:
    import requests

    endpoint = normalize_endpoint(args.endpoint)
    message_content: list[dict[str, object]] = [{"type": "text", "text": vlm_prompt(args, cand.cid)}]
    message_content.extend(reference_image_content(args))
    if message_content[-1]["type"] != "text":
        message_content.append({"type": "text", "text": "Candidate crop to judge:"})
    message_content.append(
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + crop_jpeg_b64(image_path, cand.box)},
        }
    )
    payload = {
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "messages": [
            {
                "role": "user",
                "content": message_content,
            }
        ],
    }
    check = CandidateCheck(candidate=cand)
    started = time.time()
    try:
        response = requests.post(endpoint, json=payload, timeout=args.timeout)
        check.latency_s = time.time() - started
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        check.raw_response = str(content)
        parsed = parse_json_object(str(content))
    except Exception as exc:
        check.latency_s = time.time() - started
        check.error = str(exc)
        check.reason = f"vlm_error: {exc}"
        return check

    present = parsed.get("target_present")
    confidence = parsed.get("confidence")
    check.target_present = present if isinstance(present, bool) else None
    try:
        check.confidence = float(confidence) if confidence is not None else None
    except (TypeError, ValueError):
        check.confidence = None
    check.reason = str(parsed.get("reason", parsed.get("raw", "")))[:500]
    return check


def run_vlm_checks(image_path: Path, candidates: list[AgentCandidate], args: argparse.Namespace) -> list[CandidateCheck]:
    checks: list[CandidateCheck] = []
    for index, cand in enumerate(candidates, 1):
        check = call_vlm(image_path, cand, args)
        checks.append(check)
        present = "" if check.target_present is None else str(check.target_present).lower()
        conf = "" if check.confidence is None else f"{check.confidence:.2f}"
        print(
            f"{image_path.name} {index}/{len(candidates)} {cand.cid} "
            f"present={present} conf={conf} score={cand.score:.1f} reason={check.reason[:80]}",
            flush=True,
        )
    return checks


def accepted_checks(checks: list[CandidateCheck], min_confidence: float) -> list[CandidateCheck]:
    return [
        check
        for check in checks
        if check.target_present is True
        and (check.confidence is None or check.confidence >= min_confidence)
    ]


def merge_boxes(boxes: Iterable[Box], pad: int, width: int, height: int) -> Box:
    boxes = list(boxes)
    x1 = min(box.xmin for box in boxes) - pad
    y1 = min(box.ymin for box in boxes) - pad
    x2 = max(box.xmax for box in boxes) + pad
    y2 = max(box.ymax for box in boxes) + pad
    return Box(x1, y1, x2, y2).clamp(width, height)


def cluster_checks(
    image_path: Path,
    checks: list[CandidateCheck],
    args: argparse.Namespace,
) -> list[FinalCluster]:
    with Image.open(image_path) as image:
        width, height = image.size
    positives = sorted(accepted_checks(checks, args.min_confidence), key=lambda c: c.candidate.score, reverse=True)
    clusters: list[FinalCluster] = []
    for check in positives:
        target: FinalCluster | None = None
        for cluster in clusters:
            close = center_distance(check.candidate.box, cluster.box) <= args.cluster_distance
            overlaps = iou(check.candidate.box, cluster.box) >= args.cluster_iou
            if close or overlaps:
                target = cluster
                break
        if target is None:
            target = FinalCluster(cluster_id=f"K{len(clusters) + 1:02d}", label=args.label, box=check.candidate.box)
            clusters.append(target)
        target.members.append(check)
        target.box = merge_boxes((m.candidate.box for m in target.members), args.final_pad, width, height)

    kept: list[FinalCluster] = []
    for cluster in sorted(clusters, key=lambda c: c.score, reverse=True):
        if any(iou(cluster.box, existing.box) > args.nms_iou for existing in kept):
            continue
        kept.append(cluster)
        if len(kept) >= args.max_objects:
            break
    for index, cluster in enumerate(kept, 1):
        cluster.cluster_id = f"K{index:02d}"
        for member in cluster.members:
            member.final_keep = True
            member.cluster_id = cluster.cluster_id
    return kept


def final_objects(clusters: list[FinalCluster]) -> list[ObjectAnn]:
    objects: list[ObjectAnn] = []
    for cluster in clusters:
        member_ids = ",".join(member.candidate.cid for member in cluster.members)
        objects.append(
            ObjectAnn(
                label=cluster.label,
                box=cluster.box,
                source="vlm_annotation_agent",
                score=cluster.score,
                note=f"{cluster.cluster_id};members={member_ids};confidence={cluster.confidence:.2f}",
            )
        )
    return objects


def write_candidate_csv(path: Path, checks: list[CandidateCheck]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "image",
        "cid",
        "label",
        "xmin",
        "ymin",
        "xmax",
        "ymax",
        "source",
        "score",
        "vlm_present",
        "vlm_confidence",
        "vlm_latency_s",
        "final_keep",
        "cluster_id",
        "reason",
        "error",
        "raw_response",
    ]
    write_header = not path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        for check in checks:
            box = check.candidate.box
            writer.writerow(
                {
                    "image": getattr(check, "image_name", ""),
                    "cid": check.candidate.cid,
                    "label": check.candidate.label,
                    "xmin": box.xmin,
                    "ymin": box.ymin,
                    "xmax": box.xmax,
                    "ymax": box.ymax,
                    "source": check.candidate.source,
                    "score": f"{check.candidate.score:.2f}",
                    "vlm_present": "" if check.target_present is None else str(check.target_present).lower(),
                    "vlm_confidence": "" if check.confidence is None else f"{check.confidence:.3f}",
                    "vlm_latency_s": f"{check.latency_s:.3f}",
                    "final_keep": str(check.final_keep).lower(),
                    "cluster_id": check.cluster_id,
                    "reason": check.reason,
                    "error": check.error,
                    "raw_response": check.raw_response,
                }
            )


def write_decision_csv(path: Path, image_name: str, objects: list[ObjectAnn]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image", "keep", "label", "xmin", "ymin", "xmax", "ymax", "note"]
    write_header = not path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        for obj in objects:
            writer.writerow(
                {
                    "image": image_name,
                    "keep": "true",
                    "label": obj.label,
                    "xmin": obj.box.xmin,
                    "ymin": obj.box.ymin,
                    "xmax": obj.box.xmax,
                    "ymax": obj.box.ymax,
                    "note": obj.note,
                }
            )


def write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_xml(xml_path: Path) -> dict[str, object]:
    filename, objects = parse_voc(xml_path)
    bad: list[dict[str, object]] = []
    try:
        root = ET.parse(xml_path).getroot()
        size = root.find("size")
        width = int(size.findtext("width")) if size is not None else 0
        height = int(size.findtext("height")) if size is not None else 0
    except Exception as exc:
        return {"xml": str(xml_path), "parse_error": str(exc), "object_count": 0, "bad_count": 1}
    for obj in objects:
        b = obj.box
        if b.xmin < 0 or b.ymin < 0 or b.xmax <= b.xmin or b.ymax <= b.ymin or b.xmax > width or b.ymax > height:
            bad.append({"label": obj.label, "box": [b.xmin, b.ymin, b.xmax, b.ymax]})
    return {
        "xml": str(xml_path),
        "filename": filename,
        "image_size": [width, height],
        "object_count": len(objects),
        "bad_count": len(bad),
        "bad": bad,
    }


def gold_acceptance(xml_path: Path, gold_xml: Path | None, threshold: float) -> dict[str, object]:
    if gold_xml is None:
        return {"available": False}
    _, final = parse_voc(xml_path)
    _, gold = parse_voc(gold_xml)
    matches = []
    for gold_obj in gold:
        best = 0.0
        best_box = None
        for final_obj in final:
            score = iou(gold_obj.box, final_obj.box)
            if score > best:
                best = score
                best_box = final_obj.box
        matches.append(
            {
                "gold_label": gold_obj.label,
                "gold_box": [gold_obj.box.xmin, gold_obj.box.ymin, gold_obj.box.xmax, gold_obj.box.ymax],
                "best_iou": best,
                "best_box": None
                if best_box is None
                else [best_box.xmin, best_box.ymin, best_box.xmax, best_box.ymax],
                "passed": best >= threshold,
            }
        )
    return {
        "available": True,
        "gold_xml": str(gold_xml),
        "threshold": threshold,
        "gold_count": len(gold),
        "final_count": len(final),
        "matched_count": sum(1 for item in matches if item["passed"]),
        "passed": len(gold) == 0 or all(item["passed"] for item in matches),
        "matches": matches,
    }


def render_after_sheet(image_path: Path, xml_path: Path, out_path: Path) -> None:
    _, objects = parse_voc(xml_path)
    with Image.open(image_path) as src:
        image = src.convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    colors = [(0, 230, 118), (255, 202, 40), (64, 196, 255), (255, 82, 82)]
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    full_w = 760
    scale = full_w / image.width
    full = image.resize((full_w, int(image.height * scale)), Image.Resampling.LANCZOS)
    fd = ImageDraw.Draw(full)
    fd.text((8, 8), image_path.name, fill="white", font=font, stroke_width=2, stroke_fill="black")
    for idx, obj in enumerate(objects):
        color = colors[idx % len(colors)]
        b = obj.box.scaled(scale, scale)
        fd.rectangle((b.xmin, b.ymin, b.xmax, b.ymax), outline=color, width=3)
        draw_label(fd, (b.xmin, max(0, b.ymin - 16)), f"{idx + 1}:{obj.label}", color)

    panels = []
    for idx, obj in enumerate(objects):
        color = colors[idx % len(colors)]
        crop = crop_for_model(image, obj.box, mark_color=color)
        crop = crop.resize((520, 390), Image.Resampling.LANCZOS)
        cd = ImageDraw.Draw(crop)
        draw_label(cd, (4, 4), f"{idx + 1}:{obj.label}", color)
        panels.append(crop)
    right_w = max((p.width for p in panels), default=1)
    gap = 16
    right_h = sum(p.height for p in panels) + gap * max(0, len(panels) - 1)
    canvas = Image.new("RGB", (full.width + right_w + gap * 3, max(full.height, right_h) + gap * 2), "white")
    canvas.paste(full, (gap, gap))
    y = gap
    for panel in panels:
        canvas.paste(panel, (full.width + gap * 2, y))
        y += panel.height + gap
    canvas.save(out_path, quality=94)


def write_acceptance_report(
    path: Path,
    endpoint_info: dict[str, object] | None,
    image_results: list[dict[str, object]],
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Visual Annotation Agent Acceptance Report",
        "",
        f"- model: `{args.model}`",
        f"- endpoint: `{normalize_endpoint(args.endpoint)}`",
        f"- target: {args.target_description}",
        f"- max_candidates: {args.max_candidates}",
        f"- candidate_pool: {args.candidate_pool}",
        f"- coastal_land_prior: {args.coastal_land_prior}",
        f"- dark_land_candidates: {args.dark_land_candidates or args.coastal_land_prior}",
        f"- vlm_tile_proposals: {args.vlm_tile_proposals}",
        f"- max_tile_calls: {args.max_tile_calls}",
        f"- max_tile_proposals: {args.max_tile_proposals}",
        f"- min_objects: {args.min_objects}",
        f"- max_objects: {args.max_objects}",
        f"- min_confidence: {args.min_confidence}",
    ]
    if endpoint_info is not None:
        lines.append(f"- health_probe: PASS `{endpoint_info.get('url')}` latency={endpoint_info.get('latency_s'):.3f}s")
    else:
        lines.append("- health_probe: skipped")
    lines.append("")
    overall_pass = True
    for result in image_results:
        validation = result["validation"]
        gold = result["gold"]
        expected_ok = validation["object_count"] >= args.min_objects
        if args.expected_objects is not None:
            expected_ok = expected_ok and validation["object_count"] == args.expected_objects
        image_pass = validation["bad_count"] == 0 and expected_ok and (not gold.get("available") or gold.get("passed"))
        overall_pass = overall_pass and image_pass
        lines.extend(
            [
                f"## {result['image']}",
                "",
                f"- status: {'PASS' if image_pass else 'FAIL'}",
                f"- candidates_checked: {result['candidate_count']}",
                f"- final_objects: {validation['object_count']}",
                f"- bad_count: {validation['bad_count']}",
                f"- candidate_sheet: `{result['candidate_sheet']}`",
                f"- after_sheet: `{result['after_sheet']}`",
                f"- xml: `{validation['xml']}`",
            ]
        )
        if gold.get("available"):
            lines.append(
                f"- gold_match: matched {gold['matched_count']}/{gold['gold_count']} at IoU>={gold['threshold']}"
            )
            for item in gold["matches"]:
                lines.append(f"  - best_iou={item['best_iou']:.3f} passed={item['passed']} gold={item['gold_box']}")
        lines.append("")
    lines.insert(2, f"- overall: {'PASS' if overall_pass else 'FAIL'}")
    path.write_text("\n".join(lines), encoding="utf-8")


def clear_run_outputs(out_dir: Path) -> None:
    for name in ("candidate_checks.csv", "final_decisions.csv", "vlm_responses.jsonl", "validation.jsonl"):
        path = out_dir / name
        if path.exists():
            path.unlink()


def run_agent(args: argparse.Namespace) -> int:
    args.endpoint = normalize_endpoint(args.endpoint)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    clear_run_outputs(out_dir)
    xml_dir = (args.xml_dir.resolve() if args.xml_dir else out_dir / "xml")
    images = target_images(args)
    endpoint_info = None
    if not args.skip_health:
        endpoint_info = probe_endpoint(args.endpoint)

    image_results: list[dict[str, object]] = []
    for image_path in images:
        print(f"agent image: {image_path}", flush=True)
        candidates = generate_candidates(image_path, args)
        candidate_sheet = out_dir / f"{image_path.stem}_candidate_sheet.jpg"
        render_candidate_sheet(image_path, candidates, candidate_sheet)
        checks = run_vlm_checks(image_path, candidates, args)
        for check in checks:
            setattr(check, "image_name", image_path.name)
        clusters = cluster_checks(image_path, checks, args)
        objects = final_objects(clusters)
        xml_path = xml_dir / f"{image_path.stem}.xml"
        if not args.dry_run:
            write_voc_xml(image_path, xml_path, objects)
        write_candidate_csv(out_dir / "candidate_checks.csv", checks)
        write_decision_csv(out_dir / "final_decisions.csv", image_path.name, objects)
        write_jsonl(
            out_dir / "vlm_responses.jsonl",
            [
                {
                    "image": image_path.name,
                    "cid": check.candidate.cid,
                    "box": [
                        check.candidate.box.xmin,
                        check.candidate.box.ymin,
                        check.candidate.box.xmax,
                        check.candidate.box.ymax,
                    ],
                    "present": check.target_present,
                    "confidence": check.confidence,
                    "reason": check.reason,
                    "raw_response": check.raw_response,
                    "error": check.error,
                }
                for check in checks
            ],
        )
        validation = validate_xml(xml_path) if xml_path.exists() else {"xml": str(xml_path), "object_count": 0, "bad_count": 0}
        gold = gold_acceptance(xml_path, args.gold_xml.resolve() if args.gold_xml else None, args.gold_iou_threshold) if xml_path.exists() else {"available": False}
        write_jsonl(out_dir / "validation.jsonl", [{"image": image_path.name, "validation": validation, "gold": gold}])
        after_sheet = out_dir / f"{image_path.stem}_after_apply.jpg"
        if xml_path.exists():
            render_after_sheet(image_path, xml_path, after_sheet)
        image_results.append(
            {
                "image": image_path.name,
                "candidate_count": len(checks),
                "candidate_sheet": str(candidate_sheet),
                "after_sheet": str(after_sheet),
                "validation": validation,
                "gold": gold,
            }
        )
        print(
            f"agent result: {image_path.name} objects={validation['object_count']} "
            f"bad={validation['bad_count']} xml={xml_path}",
            flush=True,
        )

    report = out_dir / "acceptance_report.md"
    write_acceptance_report(report, endpoint_info, image_results, args)
    print(f"acceptance_report: {report}")
    return 0


def probe_default() -> int:
    info = probe_endpoint(DEFAULT_ENDPOINT)
    print(json.dumps(info, ensure_ascii=False, indent=2)[:4000])
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "probe":
        return probe_default()
    if args.command == "run":
        return run_agent(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
