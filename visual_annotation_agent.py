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
    DEFAULT_VERTICAL_ANGLE,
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
DEFAULT_SAM3_MODEL_PATH = Path(r"G:\AI\llama-server\models\sam3.1-onnx-fp16")
DEFAULT_SAM3_TOKENIZER_PATH = Path(r"G:\AI\llama-server\models\sam3-nvfp4")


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
    angle_deg: int | None = None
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
        "--target-prompt",
        dest="target_description",
        default="tank",
        help="Free-form detection target prompt. Reference images are treated as visual examples for this prompt.",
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
    run.add_argument(
        "--angle-labels",
        action="store_true",
        help="Ask the VLM for object heading and write final VOC labels as t_<vertical>_<horizontal>.",
    )
    run.add_argument(
        "--angle-vertical",
        type=int,
        default=DEFAULT_VERTICAL_ANGLE,
        help="Vertical angle component used by angle labels. The A-set VOC format uses 60.",
    )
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
    run.add_argument(
        "--sam3-candidates",
        action="store_true",
        help="Use a local SAM3 model as a fine open-vocabulary candidate-box source before VLM verification.",
    )
    run.add_argument(
        "--sam3-only-candidates",
        action="store_true",
        help="Use only SAM3 candidates and skip traditional CV/dark/tile candidate sources.",
    )
    run.add_argument(
        "--sam3-model-path",
        type=Path,
        default=DEFAULT_SAM3_MODEL_PATH,
        help="Local SAM3 model directory. Supports ONNX SAM3.1, Transformers SAM3, or mlx-vlm on MLX systems.",
    )
    run.add_argument(
        "--sam3-tokenizer-path",
        type=Path,
        default=DEFAULT_SAM3_TOKENIZER_PATH,
        help="Tokenizer/processor directory for ONNX SAM3.1. Defaults to the local SAM3 tokenizer files.",
    )
    run.add_argument(
        "--sam3-backend",
        choices=("auto", "onnx", "transformers", "mlx", "remote"),
        default="auto",
        help="SAM3 runtime backend. auto prefers remote when URL is set, then ONNX, Transformers, mlx-vlm.",
    )
    run.add_argument("--sam3-remote-url", default="", help="Optional remote SAM3 candidate API endpoint.")
    run.add_argument(
        "--sam3-remote-header",
        action="append",
        default=[],
        help="Optional HTTP header for remote SAM3, e.g. 'Authorization: Bearer ...'. Can be repeated.",
    )
    run.add_argument("--sam3-prompt", default="", help="Optional SAM3 text prompt. Defaults to --target-description.")
    run.add_argument("--sam3-score-threshold", type=float, default=0.40, help="Minimum SAM3 detection score.")
    run.add_argument("--sam3-mask-threshold", type=float, default=0.50, help="Mask binarization threshold for SAM3.")
    run.add_argument("--sam3-max-candidates", type=int, default=80, help="Maximum SAM3 candidates added to the pool.")
    run.add_argument("--sam3-candidate-scale", type=float, default=1.03, help="Small padding scale for SAM3 boxes.")
    run.add_argument("--sam3-max-box-area-frac", type=float, default=0.08, help="Reject SAM3 boxes covering more than this image fraction.")
    run.add_argument("--sam3-device", default="auto", help="SAM3 torch device: auto, cuda, cpu, or a torch device string.")
    run.add_argument("--sam3-allow-download", action="store_true", help="Allow Transformers to download missing SAM3 files.")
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
    run.add_argument("--max-objects", type=int, default=5, help="Maximum final objects per image.")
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


def target_prompt(args: argparse.Namespace) -> str:
    return str(getattr(args, "target_description", "") or getattr(args, "label", "target")).strip() or "target"


def reference_image_content(args: argparse.Namespace) -> list[dict[str, object]]:
    cached = getattr(args, "_reference_image_content", None)
    if cached is not None:
        return cached
    content: list[dict[str, object]] = []
    prompt = target_prompt(args)
    for index, path in enumerate(reference_image_paths(args), 1):
        try:
            with Image.open(path) as src:
                image = src.convert("RGB")
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"Reference image {index}: visual example of the target prompt '{prompt}'. "
                        "Use it only to understand target appearance, not as an image to annotate."
                    ),
                }
            )
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_jpeg_b64(image)}})
        except Exception:
            continue
    setattr(args, "_reference_image_content", content)
    return content


def sam3_prompt(args: argparse.Namespace) -> str:
    return str(getattr(args, "sam3_prompt", "") or target_prompt(args)).strip() or "target"


def tensor_to_numpy(value: object) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


def mask_to_box(mask: object, width: int, height: int) -> Box | None:
    try:
        array = tensor_to_numpy(mask)
    except Exception:
        return None
    if array.ndim > 2:
        array = np.squeeze(array)
    if array.ndim != 2:
        return None
    binary = array > 0
    ys, xs = np.where(binary)
    if xs.size == 0 or ys.size == 0:
        return None
    return Box(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1).clamp(width, height)


def box_from_array(values: object, width: int, height: int) -> Box | None:
    try:
        array = tensor_to_numpy(values).astype(float).reshape(-1)
    except Exception:
        return None
    if array.size < 4:
        return None
    x1, y1, x2, y2 = array[:4]
    if not all(np.isfinite([x1, y1, x2, y2])):
        return None
    return Box(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))).clamp(width, height)


def sam3_device_name(args: argparse.Namespace) -> str:
    requested = str(getattr(args, "sam3_device", "auto") or "auto").strip()
    if requested and requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def sam3_model_is_mlx(model_path: Path) -> bool:
    readme = model_path / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8", errors="replace").lower()
        if "library_name: mlx" in text or "mlx-vlm" in text or "mlx-community" in text:
            return True
    try:
        config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    quantization = config.get("quantization")
    return isinstance(quantization, dict) and str(quantization.get("group_size", "")).strip() != ""


def sam3_model_is_onnx(model_path: Path) -> bool:
    required = (
        "sam31_image_encoder.onnx",
        "sam31_text_encoder.onnx",
        "sam31_grounding_decoder.onnx",
    )
    return all((model_path / name).exists() for name in required)


def resolve_sam3_tokenizer_path(args: argparse.Namespace) -> Path:
    candidates: list[Path] = []
    explicit = getattr(args, "sam3_tokenizer_path", None)
    if explicit:
        candidates.append(Path(explicit))
    candidates.append(args.sam3_model_path)
    candidates.append(DEFAULT_SAM3_TOKENIZER_PATH)
    for candidate in candidates:
        if not candidate:
            continue
        path = candidate.resolve()
        if (path / "tokenizer.json").exists() or (path / "vocab.json").exists():
            return path
    return Path(explicit or args.sam3_model_path).resolve()


def sam3_onnx_providers(args: argparse.Namespace) -> list[str]:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    requested = str(getattr(args, "sam3_device", "auto") or "auto").strip().lower()
    if requested == "cpu":
        return ["CPUExecutionProvider"]
    if requested in ("auto", "cuda", "gpu") and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def load_sam3_onnx(args: argparse.Namespace) -> tuple[object, object, object, object, str]:
    cached = getattr(args, "_sam3_onnx_cache", None)
    if cached is not None:
        return cached

    import onnxruntime as ort
    from transformers import CLIPTokenizerFast

    model_path = args.sam3_model_path.resolve()
    tokenizer_path = resolve_sam3_tokenizer_path(args)
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"SAM3 tokenizer path does not exist: {tokenizer_path}")

    providers = sam3_onnx_providers(args)
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.log_severity_level = 3

    tokenizer = CLIPTokenizerFast.from_pretrained(str(tokenizer_path), local_files_only=True)
    text_session = ort.InferenceSession(
        str(model_path / "sam31_text_encoder.onnx"),
        sess_options=session_options,
        providers=providers,
    )
    image_session = ort.InferenceSession(
        str(model_path / "sam31_image_encoder.onnx"),
        sess_options=session_options,
        providers=providers,
    )
    decoder_session = ort.InferenceSession(
        str(model_path / "sam31_grounding_decoder.onnx"),
        sess_options=session_options,
        providers=providers,
    )
    backend = "onnx:" + ",".join(image_session.get_providers())
    cached = (tokenizer, text_session, image_session, decoder_session, backend)
    setattr(args, "_sam3_onnx_cache", cached)
    return cached


def sam3_onnx_preprocess(image: Image.Image, target_size: int = 1008) -> np.ndarray:
    resample = getattr(Image.Resampling, "BICUBIC", Image.BICUBIC)
    resized = image.resize((target_size, target_size), resample=resample)
    array = np.asarray(resized).astype(np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return np.transpose(array, (2, 0, 1))[None, ...].astype(np.float16)


def sam3_onnx_scale_mode(boxes: np.ndarray, target_size: int) -> str:
    finite = boxes[np.isfinite(boxes)]
    if finite.size == 0:
        return "raw"
    min_value = float(finite.min())
    max_value = float(finite.max())
    if min_value >= -0.5 and max_value <= 1.5:
        return "normalized"
    if min_value >= -target_size * 0.5 and max_value <= target_size * 1.5:
        return "input_square"
    return "raw"


def box_from_sam3_onnx_box(values: object, width: int, height: int, scale_mode: str, target_size: int = 1008) -> Box | None:
    try:
        array = tensor_to_numpy(values).astype(float).reshape(-1)
    except Exception:
        return None
    if array.size < 4:
        return None
    x1, y1, x2, y2 = array[:4]
    if not all(np.isfinite([x1, y1, x2, y2])):
        return None
    if scale_mode == "normalized":
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    elif scale_mode == "input_square":
        x1, x2 = x1 * width / target_size, x2 * width / target_size
        y1, y2 = y1 * height / target_size, y2 * height / target_size
    return Box(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))).clamp(width, height)


def sam3_onnx_predictions(image: Image.Image, args: argparse.Namespace) -> list[dict[str, object]]:
    tokenizer, text_session, image_session, decoder_session, backend = load_sam3_onnx(args)
    prompt = sam3_prompt(args)
    target_size = 1008
    tokenized = tokenizer(
        prompt,
        padding="max_length",
        max_length=32,
        truncation=True,
        return_tensors="np",
    )
    token_ids = tokenized["input_ids"].astype(np.int64)
    pixels = sam3_onnx_preprocess(image, target_size)

    text_outputs = {
        output.name: value
        for output, value in zip(text_session.get_outputs(), text_session.run(None, {"token_ids": token_ids}))
    }
    image_outputs = {
        output.name: value
        for output, value in zip(image_session.get_outputs(), image_session.run(None, {"image": pixels}))
    }
    decoder_inputs = {
        "vision_pos_enc_2": image_outputs["vision_pos_enc_2"],
        "backbone_fpn_0": image_outputs["backbone_fpn_0"],
        "backbone_fpn_1": image_outputs["backbone_fpn_1"],
        "backbone_fpn_2": image_outputs["backbone_fpn_2"],
        "language_mask": text_outputs["language_mask"],
        "language_features": text_outputs["language_features"],
    }
    decoder_outputs = {
        output.name: value
        for output, value in zip(decoder_session.get_outputs(), decoder_session.run(None, decoder_inputs))
    }
    logits = np.asarray(decoder_outputs["pred_logits"]).astype(np.float32).reshape(-1)
    scores = 1.0 / (1.0 + np.exp(-logits))
    raw_boxes = np.asarray(decoder_outputs["pred_boxes_xyxy"]).astype(np.float32).reshape(-1, 4)
    scale_mode = sam3_onnx_scale_mode(raw_boxes, target_size)

    predictions: list[dict[str, object]] = []
    order = np.argsort(-scores)
    for index in order.tolist():
        raw_box = raw_boxes[index]
        box = box_from_sam3_onnx_box(raw_box, image.width, image.height, scale_mode, target_size)
        predictions.append(
            {
                "score": float(scores[index]),
                "logit": float(logits[index]),
                "box": box,
                "mask_box": None,
                "backend": backend,
                "raw_box": raw_box.tolist(),
                "scale_mode": scale_mode,
            }
        )
    return predictions


def load_sam3_transformers(args: argparse.Namespace) -> tuple[object, object, str]:
    cached = getattr(args, "_sam3_transformers_cache", None)
    if cached is not None:
        return cached

    import torch
    from transformers import Sam3Model, Sam3Processor

    model_path = str(args.sam3_model_path.resolve())
    local_only = not bool(getattr(args, "sam3_allow_download", False))
    processor = Sam3Processor.from_pretrained(model_path, local_files_only=local_only)
    model = Sam3Model.from_pretrained(model_path, local_files_only=local_only)
    device = sam3_device_name(args)
    model.to(device)
    model.eval()
    cached = (model, processor, device)
    setattr(args, "_sam3_transformers_cache", cached)
    return cached


def sam3_transformers_predictions(image: Image.Image, args: argparse.Namespace) -> list[dict[str, object]]:
    import torch

    model, processor, device = load_sam3_transformers(args)
    prompt = sam3_prompt(args)
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    for key, value in list(inputs.items()):
        if hasattr(value, "to"):
            inputs[key] = value.to(device)
    with torch.inference_mode():
        outputs = model(**inputs)

    target_sizes = [(image.height, image.width)]
    image_processor = getattr(processor, "image_processor", processor)
    try:
        processed = image_processor.post_process_instance_segmentation(
            outputs,
            threshold=float(args.sam3_score_threshold),
            mask_threshold=float(args.sam3_mask_threshold),
            target_sizes=target_sizes,
        )[0]
    except Exception:
        processed = image_processor.post_process_object_detection(
            outputs,
            threshold=float(args.sam3_score_threshold),
            target_sizes=target_sizes,
        )[0]

    scores = tensor_to_numpy(processed.get("scores", []))
    boxes = processed.get("boxes", [])
    masks = processed.get("masks")
    predictions: list[dict[str, object]] = []
    for index, score in enumerate(scores.tolist() if hasattr(scores, "tolist") else list(scores)):
        raw_box = box_from_array(boxes[index], image.width, image.height)
        mask_box = mask_to_box(masks[index], image.width, image.height) if masks is not None and index < len(masks) else None
        predictions.append(
            {
                "score": float(score),
                "box": raw_box,
                "mask_box": mask_box,
                "backend": "transformers",
            }
        )
    return predictions


def load_sam3_mlx(args: argparse.Namespace) -> tuple[object, str]:
    cached = getattr(args, "_sam3_mlx_cache", None)
    if cached is not None:
        return cached

    from mlx_vlm.models.sam3.generate import Sam3Predictor
    from mlx_vlm.models.sam3.processing_sam3 import Sam3Processor
    from mlx_vlm.utils import load_model

    model_path = str(args.sam3_model_path.resolve())
    model = load_model(model_path)
    processor = Sam3Processor.from_pretrained(model_path)
    predictor = Sam3Predictor(model, processor, score_threshold=float(args.sam3_score_threshold))
    cached = (predictor, "mlx")
    setattr(args, "_sam3_mlx_cache", cached)
    return cached


def sam3_mlx_predictions(image: Image.Image, args: argparse.Namespace) -> list[dict[str, object]]:
    predictor, backend = load_sam3_mlx(args)
    result = predictor.predict(image, text_prompt=sam3_prompt(args))
    boxes = getattr(result, "boxes", [])
    scores = tensor_to_numpy(getattr(result, "scores", []))
    masks = getattr(result, "masks", None)
    predictions: list[dict[str, object]] = []
    for index, score in enumerate(scores.tolist() if hasattr(scores, "tolist") else list(scores)):
        raw_box = box_from_array(boxes[index], image.width, image.height)
        mask_box = mask_to_box(masks[index], image.width, image.height) if masks is not None and index < len(masks) else None
        predictions.append({"score": float(score), "box": raw_box, "mask_box": mask_box, "backend": backend})
    return predictions


def sam3_remote_headers(args: argparse.Namespace) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    for raw in getattr(args, "sam3_remote_header", []) or []:
        if ":" not in raw:
            continue
        key, value = raw.split(":", 1)
        key = key.strip()
        if key:
            headers[key] = value.strip()
    return headers


def remote_box_from_item(item: object, width: int, height: int) -> tuple[Box | None, float]:
    score = 1.0
    raw_box: object = None
    if isinstance(item, dict):
        raw_score = item.get("score", item.get("confidence", item.get("probability", 1.0)))
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            score = 1.0
        raw_box = (
            item.get("box")
            or item.get("bbox")
            or item.get("xyxy")
            or item.get("rect")
            or item.get("bounds")
            or item.get("mask_box")
        )
        if raw_box is None and {"xmin", "ymin", "xmax", "ymax"}.issubset(item):
            raw_box = [item["xmin"], item["ymin"], item["xmax"], item["ymax"]]
    elif isinstance(item, (list, tuple)):
        raw_box = list(item[:4])
        if len(item) >= 5:
            try:
                score = float(item[4])
            except (TypeError, ValueError):
                score = 1.0
    if isinstance(raw_box, dict):
        if {"xmin", "ymin", "xmax", "ymax"}.issubset(raw_box):
            raw_box = [raw_box["xmin"], raw_box["ymin"], raw_box["xmax"], raw_box["ymax"]]
        elif {"x1", "y1", "x2", "y2"}.issubset(raw_box):
            raw_box = [raw_box["x1"], raw_box["y1"], raw_box["x2"], raw_box["y2"]]
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) < 4:
        return None, score
    try:
        values = [float(value) for value in raw_box[:4]]
    except (TypeError, ValueError):
        return None, score
    if all(0.0 <= value <= 1.0 for value in values):
        values = [values[0] * width, values[1] * height, values[2] * width, values[3] * height]
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        return None, score
    return Box(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))).clamp(width, height), score


def remote_prediction_items(payload: object) -> list[object]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    for key in ("predictions", "detections", "candidates", "boxes", "results", "data"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return []


def sam3_remote_predictions(image: Image.Image, args: argparse.Namespace) -> list[dict[str, object]]:
    import requests

    remote_url = str(getattr(args, "sam3_remote_url", "") or "").strip()
    if not remote_url:
        raise ValueError("--sam3-remote-url is required when SAM3 backend is remote")
    payload = {
        "prompt": sam3_prompt(args),
        "image": "data:image/jpeg;base64," + image_jpeg_b64(image),
        "width": image.width,
        "height": image.height,
        "score_threshold": float(args.sam3_score_threshold),
        "mask_threshold": float(args.sam3_mask_threshold),
        "max_candidates": int(args.sam3_max_candidates),
        "return_masks": False,
    }
    response = requests.post(
        remote_url,
        json=payload,
        headers=sam3_remote_headers(args),
        timeout=max(10, int(args.timeout)),
    )
    response.raise_for_status()
    data = response.json()
    predictions: list[dict[str, object]] = []
    for item in remote_prediction_items(data):
        box, score = remote_box_from_item(item, image.width, image.height)
        if box is None:
            continue
        predictions.append({"score": score, "box": box, "mask_box": None, "backend": "remote"})
    return predictions


def run_sam3_predictions(image: Image.Image, args: argparse.Namespace) -> tuple[list[dict[str, object]], str, list[dict[str, str]]]:
    requested = str(getattr(args, "sam3_backend", "auto") or "auto")
    remote_url = str(getattr(args, "sam3_remote_url", "") or "").strip()
    errors: list[dict[str, str]] = []
    if remote_url or requested == "remote":
        backends = ["remote"] if requested in {"auto", "remote"} else [requested]
    elif sam3_model_is_onnx(args.sam3_model_path):
        backends = ["onnx"] if requested == "auto" else [requested]
    elif sam3_model_is_mlx(args.sam3_model_path):
        message = (
            "skipped: this model directory is an MLX/NVFP4 conversion; "
            "Transformers/PyTorch loads it with mismatched quantized weights. Use mlx-vlm on an MLX-capable machine "
            "or point --sam3-model-path at a PyTorch SAM3 checkpoint."
        )
        if requested == "transformers":
            return [], "", [{"backend": "transformers", "error": message}]
        errors.append({"backend": "transformers", "error": message})
        backends = ["mlx"] if requested == "auto" else [requested]
    else:
        backends = ["transformers", "mlx"] if requested == "auto" else [requested]
    for backend in backends:
        try:
            if backend == "onnx":
                return sam3_onnx_predictions(image, args), "onnx", errors
            if backend == "transformers":
                return sam3_transformers_predictions(image, args), "transformers", errors
            if backend == "mlx":
                return sam3_mlx_predictions(image, args), "mlx", errors
            if backend == "remote":
                return sam3_remote_predictions(image, args), "remote", errors
        except Exception as exc:
            errors.append({"backend": backend, "error": f"{type(exc).__name__}: {exc}"})
    return [], "", errors


def sam3_candidates(image_path: Path, args: argparse.Namespace, width: int, height: int) -> list[AgentCandidate]:
    model_path = args.sam3_model_path.resolve()
    remote_url = str(getattr(args, "sam3_remote_url", "") or "").strip()
    uses_remote = bool(remote_url) or str(getattr(args, "sam3_backend", "auto") or "auto") == "remote"
    debug_path = args.out_dir.resolve() / "sam3_candidates.jsonl"
    row: dict[str, object] = {
        "image": image_path.name,
        "enabled": True,
        "model_path": str(model_path),
        "remote_url": remote_url,
        "tokenizer_path": "" if uses_remote else str(resolve_sam3_tokenizer_path(args)) if sam3_model_is_onnx(model_path) else "",
        "prompt": sam3_prompt(args),
        "requested_backend": args.sam3_backend,
        "score_threshold": args.sam3_score_threshold,
        "raw_count": 0,
        "candidate_count": 0,
        "backend": "",
        "errors": [],
        "candidates": [],
    }
    if not uses_remote and not model_path.exists():
        row["errors"] = [{"backend": args.sam3_backend, "error": f"model path does not exist: {model_path}"}]
        append_jsonl(debug_path, row)
        return []

    with Image.open(image_path) as src:
        image = src.convert("RGB")
    predictions, backend, errors = run_sam3_predictions(image, args)
    row["backend"] = backend
    row["errors"] = errors
    row["raw_count"] = len(predictions)

    candidates: list[AgentCandidate] = []
    max_area = max(1.0, width * height * float(args.sam3_max_box_area_frac))
    for pred in sorted(predictions, key=lambda item: float(item.get("score", 0.0)), reverse=True):
        score = float(pred.get("score", 0.0))
        if score < float(args.sam3_score_threshold):
            continue
        raw_box = pred.get("mask_box") or pred.get("box")
        if not isinstance(raw_box, Box):
            continue
        if raw_box.width < 3 or raw_box.height < 3:
            continue
        if raw_box.width * raw_box.height > max_area:
            continue
        box = normalize_tank_box(
            raw_box,
            width,
            height,
            min_width=max(10, args.min_box_width),
            min_height=max(8, args.min_box_height),
            scale=max(1.0, float(args.sam3_candidate_scale)),
        )
        candidate_score = 126.0 + score * 120.0
        candidates.append(AgentCandidate("", args.label, box, f"sam3_{backend}", candidate_score))
        row["candidates"].append(
            {
                "score": score,
                "logit": pred.get("logit"),
                "backend": pred.get("backend", backend),
                "scale_mode": pred.get("scale_mode", ""),
                "raw_box": pred.get("raw_box", []),
                "source_box": [raw_box.xmin, raw_box.ymin, raw_box.xmax, raw_box.ymax],
                "box": [box.xmin, box.ymin, box.xmax, box.ymax],
            }
        )
        if len(candidates) >= max(1, int(args.sam3_max_candidates)):
            break

    kept = dedupe_candidates(candidates, max(1, int(args.sam3_max_candidates)))
    row["candidate_count"] = len(kept)
    append_jsonl(debug_path, row)
    return kept


def renumber_candidates(candidates: list[AgentCandidate]) -> list[AgentCandidate]:
    for index, cand in enumerate(candidates, 1):
        cand.cid = f"C{index:02d}"
    return candidates


def is_tile_candidate(cand: AgentCandidate) -> bool:
    return cand.source.startswith("vlm_tile")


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


def balanced_candidate_cut(candidates: list[AgentCandidate], limit: int, image_height: int | None = None) -> list[AgentCandidate]:
    if limit <= 0 or len(candidates) <= limit:
        return renumber_candidates(candidates)
    tile_candidates = [cand for cand in candidates if is_tile_candidate(cand)]
    other_candidates = [cand for cand in candidates if not is_tile_candidate(cand)]
    if not tile_candidates or not other_candidates:
        return renumber_candidates(candidates[:limit])

    other_floor = min(len(other_candidates), max(6, int(round(limit * 0.25))))
    tile_cap = max(2, min(len(tile_candidates), limit - other_floor))
    lower_fallback_candidates: list[AgentCandidate] = []
    if image_height:
        lower_fallback_candidates = [
            cand
            for cand in tile_candidates
            if cand.source.startswith("vlm_tile_fallback_scan")
            and (cand.box.center[1] / max(1, image_height)) >= 0.62
        ]
    lower_fallback_cap = min(len(lower_fallback_candidates), max(2, limit // 6)) if lower_fallback_candidates else 0
    selected: list[AgentCandidate] = []
    selected_keys: set[tuple[int, int, int, int, str]] = set()

    def add(cand: AgentCandidate) -> None:
        key = (cand.box.xmin, cand.box.ymin, cand.box.xmax, cand.box.ymax, cand.source)
        if key in selected_keys:
            return
        selected_keys.add(key)
        selected.append(cand)

    for cand in other_candidates[:other_floor]:
        add(cand)
    for cand in lower_fallback_candidates[:lower_fallback_cap]:
        add(cand)
    for cand in tile_candidates[:tile_cap]:
        add(cand)
    for cand in candidates:
        if len(selected) >= limit:
            break
        add(cand)
    return renumber_candidates(selected[:limit])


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
    scene = f" Scene hint: {args.scene_hint}" if args.scene_hint else ""
    reference_hint = (
        " Reference images are attached before the tile; use them as visual examples of the target appearance."
        if reference_image_paths(args)
        else ""
    )
    prompt = target_prompt(args)
    return (
        f"This is tile {tile_id} cropped from a UAV reconnaissance image.{scene}{reference_hint} "
        f"Original tile rectangle is {rect}. The displayed tile pixel size is {displayed_size[0]}x{displayed_size[1]}. "
        f"Detection target prompt: '{prompt}'. "
        "Find only visible target bodies that match the prompt and, when provided, the reference-image appearance. "
        'Return ONLY compact JSON: {"objects":[{"box":[xmin,ymin,xmax,ymax],"confidence":0.0,"reason":"short"}]}. '
        f"Box coordinates must be inside the displayed tile size: 0<=xmin<xmax<={displayed_size[0]} and 0<=ymin<ymax<={displayed_size[1]}. "
        f"Reject {args.negative_description}. Reject terrain texture, roads, tracks, surf, water, smoke, shadows, and objects outside the tile. "
        "If uncertain or no vehicle body is visible, return {\"objects\":[]}."
    )


def call_vlm_tile(image_path: Path, image: Image.Image, rect: tuple[int, int, int, int], tile_index: int, args: argparse.Namespace) -> dict[str, object]:
    import requests

    x1, y1, x2, y2 = rect
    crop = image.crop(rect).convert("RGB")
    scale = 2
    displayed = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.BICUBIC)
    tile_id = f"T{tile_index:02d}"
    message_content: list[dict[str, object]] = [{"type": "text", "text": tile_prompt(tile_id, rect, displayed.size, args)}]
    message_content.extend(reference_image_content(args))
    if message_content[-1]["type"] != "text":
        message_content.append({"type": "text", "text": "Tile image to inspect:"})
    message_content.append(
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + image_jpeg_b64(displayed)},
        }
    )
    payload = {
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": max(args.max_tokens, 360),
        "messages": [
            {
                "role": "user",
                "content": message_content,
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

    full_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = full_gray[y1:y2, x1:x2]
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

    def evidence_score(box: Box) -> float:
        patch = full_gray[box.ymin : box.ymax, box.xmin : box.xmax]
        if patch.size == 0:
            return -24.0
        contrast = float(np.percentile(patch, 92) - np.percentile(patch, 8))
        dark_fraction = float(np.mean(patch < 82.0))
        edges = cv2.Canny(patch, 25, 85)
        edge_density = float(np.mean(edges > 0)) if edges.size else 0.0
        score = min(34.0, contrast * 0.32 + dark_fraction * 95.0 + edge_density * 34.0)
        if contrast < 10.0 and dark_fraction < 0.025:
            score -= 22.0
        return score

    rough = normalize_tank_box(
        rough_box,
        width,
        height,
        min_width=max(18, args.min_box_width),
        min_height=max(12, args.min_box_height),
        scale=max(1.0, min(args.candidate_scale, 1.15)),
    )
    candidates.append(AgentCandidate("", args.label, rough, "vlm_tile_rough", 108.0 + confidence * 36.0 + evidence_score(rough)))
    for factor, bonus in ((1.6, 14.0), (2.5, 8.0), (3.4, 2.0)):
        dy = int(round(max(rough.height, args.min_box_height) * factor))
        shifted = Box(rough.xmin, rough.ymin - dy, rough.xmax, rough.ymax - dy).clamp(width, height)
        if shifted.width >= 6 and shifted.height >= 5:
            candidates.append(
                AgentCandidate(
                    "",
                    args.label,
                    shifted,
                    "vlm_tile_shift_up",
                    90.0 + confidence * 30.0 + bonus + evidence_score(shifted),
                )
            )
    for direction, dx_factor in (("right", 1.1), ("left", -1.1), ("center", 0.0)):
        expanded_w = int(round(max(rough.width * 2.9, args.min_box_width * 2.6)))
        expanded_h = int(round(max(rough.height * 2.7, args.min_box_height * 1.8)))
        center_x = int(round((rough.xmin + rough.xmax) / 2.0 + rough.width * dx_factor))
        center_y = int(round((rough.ymin + rough.ymax) / 2.0 - max(rough.height, args.min_box_height) * 2.2))
        expanded = Box(
            center_x - expanded_w // 2,
            center_y - expanded_h // 2,
            center_x + expanded_w // 2,
            center_y + expanded_h // 2,
        ).clamp(width, height)
        if expanded.width >= 12 and expanded.height >= 10:
            candidates.append(
                AgentCandidate(
                    "",
                    args.label,
                    expanded,
                    f"vlm_tile_expand_up_{direction}",
                    84.0 + confidence * 24.0 + evidence_score(expanded),
                )
            )
    selected: list[AgentCandidate] = []

    def add_unique(cand: AgentCandidate) -> None:
        for existing in selected:
            if iou(cand.box, existing.box) > 0.55 or center_distance(cand.box, existing.box) < 8:
                return
        selected.append(cand)

    groups = (
        dedupe_candidates([cand for cand in candidates if cand.source == "vlm_tile_snap"], 2),
        dedupe_candidates([cand for cand in candidates if cand.source.startswith("vlm_tile_expand_up")], 2),
        dedupe_candidates([cand for cand in candidates if cand.source == "vlm_tile_rough"], 1),
        dedupe_candidates([cand for cand in candidates if cand.source == "vlm_tile_shift_up"], 2),
    )
    for group in groups:
        for cand in group:
            add_unique(cand)
    return renumber_candidates(selected[:7])


def tile_fallback_dark_candidates(
    image_bgr: np.ndarray,
    rect: tuple[int, int, int, int],
    args: argparse.Namespace,
    confidence: float,
) -> list[AgentCandidate]:
    height, width = image_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = rect
    crop = image_bgr[max(0, ry1) : min(height, ry2), max(0, rx1) : min(width, rx2)]
    if crop.size == 0:
        return []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 5)
    dark = cv2.subtract(blur, gray).astype(np.float32)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8)).astype(np.float32)
    edge = cv2.Canny(gray, 25, 85).astype(np.float32)
    score_img = np.clip(blackhat * 1.20 + dark * 0.85 + edge * 0.10, 0, 255).astype(np.uint8)
    vals = score_img.ravel()
    if vals.size == 0:
        return []

    candidates: list[AgentCandidate] = []
    thresholds = sorted({max(8, int(np.percentile(vals, p))) for p in (99.65, 99.25, 98.80, 98.25)}, reverse=True)
    for threshold in thresholds:
        binary = np.where(score_img >= threshold, 255, 0).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((2, 5), np.uint8), iterations=1)
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        for idx in range(1, component_count):
            lx, ly, w, h, area = [int(v) for v in stats[idx]]
            if area < 5 or area > 900:
                continue
            if w < 4 or h < 2 or w > 92 or h > 54:
                continue
            aspect = w / max(1, h)
            if aspect < 0.45 or aspect > 9.0:
                continue
            full_cy = ry1 + ly + h / 2.0
            if full_cy < height * 0.22 or full_cy > height * 0.76:
                continue
            pad_x = max(5, int(round(w * 1.15)))
            pad_y = max(4, int(round(h * 1.35)))
            raw = Box(rx1 + lx - pad_x, ry1 + ly - pad_y, rx1 + lx + w + pad_x, ry1 + ly + h + pad_y).clamp(width, height)
            box = normalize_tank_box(
                raw,
                width,
                height,
                min_width=max(18, args.min_box_width),
                min_height=max(12, args.min_box_height),
                scale=max(1.0, min(args.candidate_scale, 1.18)),
            )
            patch = gray[max(0, ly - 2) : min(gray.shape[0], ly + h + 2), max(0, lx - 2) : min(gray.shape[1], lx + w + 2)]
            local = score_img[max(0, ly - 2) : min(gray.shape[0], ly + h + 2), max(0, lx - 2) : min(gray.shape[1], lx + w + 2)]
            contrast = float(np.percentile(patch, 92) - np.percentile(patch, 8)) if patch.size else 0.0
            local_peak = float(local.max()) if local.size else 0.0
            size_prior = np.exp(-((max(w, h) - 18.0) / 24.0) ** 2)
            score = 76.0 + confidence * 34.0 + local_peak * 0.16 + contrast * 0.32 + float(size_prior) * 10.0
            candidates.append(AgentCandidate("", args.label, box, "vlm_tile_fallback_scan", float(score)))
    return dedupe_candidates(candidates, 6)


def balanced_tile_proposals(candidates: list[AgentCandidate], limit: int, image_height: int) -> list[AgentCandidate]:
    if limit <= 0 or len(candidates) <= limit:
        return renumber_candidates(candidates)
    selected: list[AgentCandidate] = []
    selected_keys: set[tuple[int, int, int, int, str]] = set()

    def add(cand: AgentCandidate) -> None:
        key = (cand.box.xmin, cand.box.ymin, cand.box.xmax, cand.box.ymax, cand.source)
        if key in selected_keys:
            return
        selected_keys.add(key)
        selected.append(cand)

    lower_fallback = [
        cand
        for cand in candidates
        if cand.source.startswith("vlm_tile_fallback_scan")
        and (cand.box.center[1] / max(1, image_height)) >= 0.62
    ]
    expand = [cand for cand in candidates if cand.source.startswith("vlm_tile_expand_up")]
    for cand in lower_fallback[: max(3, limit // 6)]:
        add(cand)
    for cand in expand[: max(2, limit // 8)]:
        add(cand)
    for cand in candidates:
        if len(selected) >= limit:
            break
        add(cand)
    return renumber_candidates(selected[:limit])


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
            if confidence < args.tile_proposal_confidence:
                continue
            if rough is None:
                proposals.extend(tile_fallback_dark_candidates(image_bgr, rect, args, confidence))
                continue
            proposals.extend(snap_to_dark_blob(image_bgr, rough, args, confidence))
    pooled = dedupe_candidates(proposals, max(args.max_tile_proposals, args.max_tile_proposals * 4))
    return balanced_tile_proposals(pooled, args.max_tile_proposals, height)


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
    if getattr(args, "sam3_only_candidates", False):
        agent_candidates = sam3_candidates(image_path, args, width, height) if args.sam3_candidates else []
        return renumber_candidates(dedupe_candidates(agent_candidates, args.max_candidates))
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
    if args.sam3_candidates:
        agent_candidates.extend(sam3_candidates(image_path, args, width, height))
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
    return balanced_candidate_cut(pooled, args.max_candidates, height)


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
    prompt = target_prompt(args)
    references = (
        " Reference images are attached before the candidate crop; use them only as visual examples of the target appearance."
        if reference_image_paths(args)
        else ""
    )
    angle_keys = ", horizontal_angle_deg" if getattr(args, "angle_labels", False) else ""
    angle_rule = (
        " Also estimate the target heading as horizontal_angle_deg, an integer 0-359 degrees in the image plane. "
        "Use the target body's long-axis/front-facing direction; choose the best approximate heading even for tiny targets."
        if getattr(args, "angle_labels", False)
        else ""
    )
    return (
        f"The green rectangle marks candidate {cid} in a UAV reconnaissance crop.{scene}{references} "
        f"Detection target prompt: '{prompt}'. "
        f"Return ONLY compact JSON with keys target_present, confidence{angle_keys}, reason. "
        "target_present must be true only when the green rectangle directly covers or intersects the visible body of an object matching the target prompt "
        "and, when reference images are present, matching their target appearance. "
        "Return false if a vehicle is merely nearby, outside the rectangle, or only suggested by roads/tracks. "
        f"Return false for {args.negative_description}. "
        f"Use confidence from 0 to 1.{angle_rule} Keep reason under 20 words."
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
    angle = parsed.get("horizontal_angle_deg")
    check.target_present = present if isinstance(present, bool) else None
    try:
        check.confidence = float(confidence) if confidence is not None else None
    except (TypeError, ValueError):
        check.confidence = None
    try:
        angle_int = int(round(float(angle))) if angle is not None else None
    except (TypeError, ValueError):
        angle_int = None
    check.angle_deg = angle_int % 360 if angle_int is not None else None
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


def padded_box(box: Box, pad: int, width: int, height: int) -> Box:
    return Box(box.xmin - pad, box.ymin - pad, box.xmax + pad, box.ymax + pad).clamp(width, height)


def axis_overlap_ratio(a_min: int, a_max: int, b_min: int, b_max: int) -> float:
    overlap = max(0, min(a_max, b_max) - max(a_min, b_min))
    smaller = max(1, min(a_max - a_min, b_max - b_min))
    return overlap / smaller


def edge_gap(a_min: int, a_max: int, b_min: int, b_max: int) -> int:
    if a_max < b_min:
        return b_min - a_max
    if b_max < a_min:
        return a_min - b_max
    return 0


def same_target_candidate(a: Box, b: Box, distance_limit: float, iou_limit: float) -> bool:
    if iou(a, b) >= iou_limit:
        return True
    object_scale = max(8.0, min(max(a.width, a.height), max(b.width, b.height)))
    dynamic_distance = min(distance_limit, object_scale * 0.65)
    if center_distance(a, b) <= dynamic_distance:
        return True
    vertical_overlap = axis_overlap_ratio(a.ymin, a.ymax, b.ymin, b.ymax)
    horizontal_gap = edge_gap(a.xmin, a.xmax, b.xmin, b.xmax)
    height_limit = max(4, min(a.height, b.height) // 3)
    if vertical_overlap >= 0.80 and horizontal_gap <= height_limit:
        return True
    horizontal_overlap = axis_overlap_ratio(a.xmin, a.xmax, b.xmin, b.xmax)
    vertical_gap = edge_gap(a.ymin, a.ymax, b.ymin, b.ymax)
    width_limit = max(4, min(a.width, b.width) // 3)
    return horizontal_overlap >= 0.80 and vertical_gap <= width_limit


def best_cluster_member(cluster: FinalCluster) -> CandidateCheck:
    return max(
        cluster.members,
        key=lambda member: (
            member.confidence if member.confidence is not None else 0.0,
            -(member.candidate.box.width * member.candidate.box.height),
            member.candidate.score,
        ),
    )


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
            if any(
                same_target_candidate(check.candidate.box, member.candidate.box, args.cluster_distance, args.cluster_iou)
                for member in cluster.members
            ):
                target = cluster
                break
        if target is None:
            target = FinalCluster(cluster_id=f"K{len(clusters) + 1:02d}", label=args.label, box=check.candidate.box)
            clusters.append(target)
        target.members.append(check)
        target.box = padded_box(best_cluster_member(target).candidate.box, args.final_pad, width, height)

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


def snapped_angle_label(angle_deg: int | None, vertical: int) -> tuple[str, int | None]:
    if angle_deg is None:
        return f"t_{vertical}_0", None
    snapped = int(round(angle_deg / 10.0) * 10) % 360
    return f"t_{vertical}_{snapped}", snapped


def final_objects(clusters: list[FinalCluster], args: argparse.Namespace) -> list[ObjectAnn]:
    objects: list[ObjectAnn] = []
    for cluster in clusters:
        best_member = best_cluster_member(cluster)
        label = cluster.label
        note_parts: list[str] = []
        if getattr(args, "angle_labels", False):
            vertical = max(0, min(89, int(getattr(args, "angle_vertical", DEFAULT_VERTICAL_ANGLE))))
            label, snapped = snapped_angle_label(best_member.angle_deg, vertical)
            note_parts.append(f"angle_raw={'' if best_member.angle_deg is None else best_member.angle_deg}")
            note_parts.append(f"angle_label={label}")
            if snapped is None:
                note_parts.append("angle_missing_fallback=0")
        member_ids = ",".join(member.candidate.cid for member in cluster.members)
        note_parts.insert(0, f"{cluster.cluster_id};members={member_ids};confidence={cluster.confidence:.2f}")
        objects.append(
            ObjectAnn(
                label=label,
                box=cluster.box,
                source="vlm_annotation_agent",
                score=cluster.score,
                note=";".join(note_parts),
                vlm_angle=best_member.angle_deg,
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
        "vlm_angle",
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
                    "vlm_angle": "" if check.angle_deg is None else str(check.angle_deg),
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
    fields = ["image", "keep", "label", "xmin", "ymin", "xmax", "ymax", "vlm_angle", "note"]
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
                    "vlm_angle": "" if obj.vlm_angle is None else obj.vlm_angle,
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
        f"- angle_labels: {args.angle_labels}",
        f"- angle_vertical: {args.angle_vertical}",
        f"- candidate_pool: {args.candidate_pool}",
        f"- coastal_land_prior: {args.coastal_land_prior}",
        f"- dark_land_candidates: {args.dark_land_candidates or args.coastal_land_prior}",
        f"- sam3_candidates: {args.sam3_candidates}",
        f"- sam3_only_candidates: {args.sam3_only_candidates}",
        f"- sam3_model_path: `{args.sam3_model_path}`",
        f"- sam3_tokenizer_path: `{args.sam3_tokenizer_path}`",
        f"- sam3_backend: {args.sam3_backend}",
        f"- sam3_remote_url: `{args.sam3_remote_url}`",
        f"- sam3_score_threshold: {args.sam3_score_threshold}",
        f"- sam3_max_candidates: {args.sam3_max_candidates}",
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
    for name in ("candidate_checks.csv", "final_decisions.csv", "vlm_responses.jsonl", "validation.jsonl", "sam3_candidates.jsonl"):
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
        objects = final_objects(clusters, args)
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
                    "angle_deg": check.angle_deg,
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
