#!/usr/bin/env python
"""Run the angle-label batch for A and B datasets sequentially."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parent
ROOT = WORKSPACE / "web_runs" / "angle_batch_20260616_standard"
DATA_ROOT = Path.home() / "Documents" / "\u753b\u9762" / "war_recon_klein_round_02_100_each"
COMMON = [
    sys.executable,
    str(WORKSPACE / "visual_annotation_agent.py"),
    "run",
    "--endpoint",
    "http://127.0.0.1:28081/v1/chat/completions",
    "--model",
    "Qwen3.6-35B-A3B-APEX-I-Compact.gguf",
    "--target-description",
    "tank",
    "--max-candidates",
    "8",
    "--candidate-pool",
    "8",
    "--min-objects",
    "0",
    "--max-objects",
    "8",
    "--min-confidence",
    "0.70",
    "--timeout",
    "45",
    "--max-tokens",
    "160",
    "--angle-labels",
    "--angle-vertical",
    "60",
    "--sam3-candidates",
    "--sam3-only-candidates",
    "--sam3-model-path",
    r"G:\AI\llama-server\models\sam3.1-onnx-fp16",
    "--sam3-tokenizer-path",
    r"G:\AI\llama-server\models\sam3-nvfp4",
    "--sam3-backend",
    "auto",
    "--sam3-score-threshold",
    "0.40",
    "--sam3-mask-threshold",
    "0.50",
    "--sam3-max-candidates",
    "8",
    "--sam3-candidate-scale",
    "1.03",
    "--sam3-max-box-area-frac",
    "0.08",
    "--sam3-device",
    "auto",
]


def run_one(prefix: str, image_dir: Path) -> int:
    review_dir = ROOT / f"{prefix}_review"
    xml_dir = ROOT / f"{prefix}_xml"
    review_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = ROOT / f"{prefix}_stdout.log"
    stderr_path = ROOT / f"{prefix}_stderr.log"
    command = [
        *COMMON,
        "--image-dir",
        str(image_dir),
        "--out-dir",
        str(review_dir),
        "--xml-dir",
        str(xml_dir),
    ]
    with stdout_path.open("w", encoding="utf-8", errors="replace") as stdout, stderr_path.open(
        "w", encoding="utf-8", errors="replace"
    ) as stderr:
        stdout.write(f"batch_start={prefix} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        stdout.flush()
        proc = subprocess.Popen(command, cwd=str(WORKSPACE), stdout=stdout, stderr=stderr)
        return_code = proc.wait()
        stdout.write(f"batch_end={prefix} code={return_code} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        stdout.flush()
        return return_code


def copy_existing_standard(prefix: str, image_dir: Path) -> None:
    xml_dir = ROOT / f"{prefix}_xml"
    xml_dir.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / f"{prefix}_stdout.log"
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write(f"copy_start={prefix} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        count = 0
        for xml_path in sorted(image_dir.glob("*.xml"), key=lambda item: item.name.lower()):
            shutil.copy2(xml_path, xml_dir / xml_path.name)
            count += 1
        log.write(f"copy_end={prefix} xml_count={count} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    copy_existing_standard("A", DATA_ROOT / "A_inland_battlefield_variants")
    runs = [("B", DATA_ROOT / "B_coastal_ground_tanks_variants")]
    for prefix, image_dir in runs:
        code = run_one(prefix, image_dir)
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
