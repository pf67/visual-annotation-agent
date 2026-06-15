#!/usr/bin/env python
"""Manual visual review helpers for tiny tank VOC annotations."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

from tank_voc_assistant import (
    DEFAULT_VERTICAL_ANGLE,
    Anchor,
    Box,
    ObjectAnn,
    add_default_anchors,
    build_anchors,
    center_distance,
    iou,
    layout_mode_from_name,
    list_images,
    load_existing_annotations,
    load_prompt_modes,
    load_templates,
    merged_candidates,
    normalize_tank_box,
    rank_anchor_candidates,
    valid_label,
    write_voc_xml,
)


@dataclass
class ReviewCandidate:
    cid: str
    label: str
    box: Box
    source: str
    score: float
    note: str


COLORS = [
    (255, 80, 80),
    (80, 220, 255),
    (255, 220, 60),
    (120, 255, 120),
    (255, 140, 255),
    (255, 160, 80),
    (150, 170, 255),
    (220, 255, 120),
    (255, 255, 255),
    (80, 255, 200),
    (255, 120, 180),
    (180, 180, 180),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and apply manual review sheets.")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--image-dir", type=Path, required=True)
    common.add_argument("--reference-xml-dir", type=Path, default=None)
    common.add_argument("--prompts", type=Path, default=None)

    pack = sub.add_parser("pack", parents=[common])
    pack.add_argument("--out-dir", type=Path, required=True)
    pack.add_argument("--start-index", type=int, default=1)
    pack.add_argument("--limit", type=int, default=10)
    pack.add_argument("--max-candidates", type=int, default=12)

    apply = sub.add_parser("apply", parents=[common])
    apply.add_argument("--decision-csv", type=Path, required=True)
    apply.add_argument("--xml-dir", type=Path, default=None)
    apply.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def candidate_key(candidate: ReviewCandidate) -> tuple[int, int, int, int, str]:
    b = candidate.box
    return (b.xmin, b.ymin, b.xmax, b.ymax, candidate.label)


def add_unique(
    items: list[ReviewCandidate],
    item: ReviewCandidate,
    min_center_distance: float = 12.0,
    max_iou: float = 0.55,
) -> None:
    for existing in items:
        if iou(item.box, existing.box) > max_iou:
            return
        if center_distance(item.box, existing.box) < min_center_distance:
            return
    items.append(item)


def collect_candidates(
    image_path: Path,
    reference: dict[str, list[ObjectAnn]],
    current: dict[str, list[ObjectAnn]],
    anchors: dict[int, list[Anchor]],
    templates,
    max_candidates: int,
) -> list[ReviewCandidate]:
    with Image.open(image_path) as image:
        width, height = image.size
    mode = layout_mode_from_name(image_path.name)
    items: list[ReviewCandidate] = []

    for index, obj in enumerate(reference.get(image_path.name, []), 1):
        add_unique(
            items,
            ReviewCandidate(
                cid=f"R{index}",
                label=obj.label,
                box=obj.box.clamp(width, height),
                source="reference_xml",
                score=999.0,
                note="backup_before_empty_repair",
            ),
            min_center_distance=2.0,
            max_iou=0.90,
        )

    for index, obj in enumerate(current.get(image_path.name, []), 1):
        add_unique(
            items,
            ReviewCandidate(
                cid=f"X{index}",
                label=obj.label,
                box=obj.box.clamp(width, height),
                source="current_xml",
                score=800.0,
                note="current_dataset_xml",
            ),
            min_center_distance=2.0,
            max_iou=0.90,
        )

    raw = merged_candidates(image_path, templates, percentiles=(99.85, 99.75, 99.60, 99.42, 99.25))
    for anchor in anchors.get(mode or -1, []):
        ranked = rank_anchor_candidates(anchor, raw, width, height, limit=8)
        for obj in ranked:
            add_unique(
                items,
                ReviewCandidate(
                    cid="",
                    label=obj.label,
                    box=obj.box,
                    source=f"anchor_{anchor.source_image}",
                    score=obj.score + 120.0,
                    note=obj.note,
                ),
            )

    for cand in sorted(raw, key=lambda c: c.score, reverse=True)[:40]:
        label = cand.label if valid_label(cand.label) else f"t_{DEFAULT_VERTICAL_ANGLE}_0"
        add_unique(
            items,
            ReviewCandidate(
                cid="",
                label=label,
                box=normalize_tank_box(cand.box, width, height),
                source=f"vision_{cand.source}",
                score=cand.score,
                note="global_candidate",
            ),
        )

    priority = {"reference_xml": 4, "current_xml": 3}
    items = sorted(items, key=lambda c: (priority.get(c.source, 0), c.score), reverse=True)
    kept = items[:max_candidates]
    for index, item in enumerate(kept, 1):
        item.cid = f"C{index:02d}"
    return kept


def draw_text_box(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill: tuple[int, int, int]) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text)
    draw.rectangle((bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1), fill=(0, 0, 0))
    draw.text((x, y), text, fill=fill)


def render_crop(image: Image.Image, cand: ReviewCandidate, color: tuple[int, int, int]) -> Image.Image:
    b = cand.box
    cx, cy = b.center
    crop_w, crop_h = 180, 130
    left = max(0, int(round(cx - crop_w / 2)))
    top = max(0, int(round(cy - crop_h / 2)))
    right = min(image.width, left + crop_w)
    bottom = min(image.height, top + crop_h)
    left = max(0, right - crop_w)
    top = max(0, bottom - crop_h)
    crop = image.crop((left, top, right, bottom)).resize((360, 260), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(crop)
    sx = crop.width / max(1, right - left)
    sy = crop.height / max(1, bottom - top)
    rb = (
        int(round((b.xmin - left) * sx)),
        int(round((b.ymin - top) * sy)),
        int(round((b.xmax - left) * sx)),
        int(round((b.ymax - top) * sy)),
    )
    draw.rectangle(rb, outline=color, width=4)
    draw.line((crop.width // 2, 0, crop.width // 2, crop.height), fill=(255, 255, 255), width=1)
    draw.line((0, crop.height // 2, crop.width, crop.height // 2), fill=(255, 255, 255), width=1)
    text = f"{cand.cid} {cand.label} {b.xmin},{b.ymin},{b.xmax},{b.ymax}"
    draw_text_box(draw, (5, 5), text, color)
    draw_text_box(draw, (5, 24), cand.source[:42], color)
    return crop


def render_image_sheet(
    image_path: Path,
    candidates: list[ReviewCandidate],
    placement: str,
    out_path: Path,
) -> None:
    with Image.open(image_path) as src:
        image = src.convert("RGB")
    full_w, full_h = 672, 384
    crop_w, crop_h = 360, 260
    crop_cols = 3
    crop_rows = math.ceil(max(1, len(candidates)) / crop_cols)
    header_h = 54
    gap = 12
    right_w = crop_cols * crop_w + (crop_cols - 1) * gap
    canvas_w = full_w + gap + right_w
    canvas_h = header_h + max(full_h, crop_rows * crop_h + (crop_rows - 1) * gap)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), image_path.name, fill=(255, 255, 255))
    draw.text((8, 26), placement[:180], fill=(210, 210, 210))

    full = image.resize((full_w, full_h), Image.Resampling.BICUBIC)
    full_draw = ImageDraw.Draw(full)
    sx = full_w / image.width
    sy = full_h / image.height
    for idx, cand in enumerate(candidates):
        color = COLORS[idx % len(COLORS)]
        b = cand.box
        scaled = (int(b.xmin * sx), int(b.ymin * sy), int(b.xmax * sx), int(b.ymax * sy))
        full_draw.rectangle(scaled, outline=color, width=3)
        draw_text_box(full_draw, (scaled[0], max(0, scaled[1] - 16)), cand.cid, color)
    canvas.paste(full, (0, header_h))

    x0 = full_w + gap
    for idx, cand in enumerate(candidates):
        color = COLORS[idx % len(COLORS)]
        crop = render_crop(image, cand, color)
        col = idx % crop_cols
        row = idx // crop_cols
        canvas.paste(crop, (x0 + col * (crop_w + gap), header_h + row * (crop_h + gap)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=94)


def pack(args: argparse.Namespace) -> int:
    image_dir = args.image_dir.resolve()
    ref_dir = (args.reference_xml_dir or image_dir).resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    images = list_images(image_dir)
    if args.start_index > 1:
        images = images[args.start_index - 1 :]
    if args.limit > 0:
        images = images[: args.limit]

    reference = load_existing_annotations(ref_dir)
    current = load_existing_annotations(image_dir)
    prompt_modes = load_prompt_modes(image_dir, args.prompts)
    anchors = build_anchors(reference)
    if images:
        with Image.open(images[0]) as first:
            add_default_anchors(anchors, first.size)
    templates = load_templates(image_dir, reference)

    rows: list[dict[str, object]] = []
    sheet_paths: list[Path] = []
    for image_path in images:
        cands = collect_candidates(image_path, reference, current, anchors, templates, args.max_candidates)
        sheet_path = out_dir / f"{image_path.stem}_manual_review.jpg"
        render_image_sheet(image_path, cands, prompt_modes.get(image_path.name, ""), sheet_path)
        sheet_paths.append(sheet_path)
        for cand in cands:
            rows.append(
                {
                    "image": image_path.name,
                    "cid": cand.cid,
                    "label": cand.label,
                    "xmin": cand.box.xmin,
                    "ymin": cand.box.ymin,
                    "xmax": cand.box.xmax,
                    "ymax": cand.box.ymax,
                    "source": cand.source,
                    "score": f"{cand.score:.2f}",
                    "note": cand.note,
                }
            )

    with (out_dir / "candidates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["image", "cid", "label", "xmin", "ymin", "xmax", "ymax", "source", "score", "note"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"out_dir: {out_dir}")
    print(f"images: {len(images)}")
    print(f"candidates_csv: {out_dir / 'candidates.csv'}")
    for sheet in sheet_paths:
        print(f"sheet: {sheet}")
    return 0


def read_decisions(path: Path) -> dict[str, list[ObjectAnn]]:
    decisions: dict[str, list[ObjectAnn]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            image_name = (row.get("image") or "").strip()
            if not image_name or (row.get("keep") or "").strip().lower() not in {"1", "true", "yes", "y"}:
                continue
            box = Box(
                int(row["xmin"]),
                int(row["ymin"]),
                int(row["xmax"]),
                int(row["ymax"]),
            )
            label = (row.get("label") or "").strip()
            decisions.setdefault(image_name, []).append(
                ObjectAnn(
                    label=label,
                    box=box,
                    source="manual_visual_review",
                    score=1.0,
                    note=(row.get("note") or "").strip(),
                )
            )
    return decisions


def apply_decisions(args: argparse.Namespace) -> int:
    image_dir = args.image_dir.resolve()
    xml_dir = (args.xml_dir or image_dir).resolve()
    decisions = read_decisions(args.decision_csv.resolve())
    images_by_name = {image.name: image for image in list_images(image_dir)}
    written = 0
    for image_name, objects in sorted(decisions.items()):
        image_path = images_by_name.get(image_name)
        if image_path is None:
            print(f"missing image for decision: {image_name}")
            continue
        if not args.dry_run:
            write_voc_xml(image_path, xml_dir / f"{image_path.stem}.xml", objects)
        written += 1
    print(f"decision_images: {len(decisions)}")
    print(f"written_xml: {0 if args.dry_run else written}")
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "pack":
        return pack(args)
    if args.command == "apply":
        return apply_decisions(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
