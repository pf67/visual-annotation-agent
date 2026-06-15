#!/usr/bin/env python
"""Local web UI for the VLM annotation agent.

Run:
    python annotation_web_server.py --port 8765
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse
from xml.etree import ElementTree as ET


WORKSPACE = Path(__file__).resolve().parent
WEB_DIR = WORKSPACE / "web"
RUNS_DIR = WORKSPACE / "web_runs"
AGENT_SCRIPT = WORKSPACE / "visual_annotation_agent.py"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
JOBS: dict[str, dict[str, object]] = {}


def json_bytes(data: object, status: int = 200) -> tuple[int, bytes, str]:
    return status, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"), "application/json; charset=utf-8"


def clean_filename(name: str) -> str:
    name = Path(name).name
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(". ")
    return name or f"upload_{uuid.uuid4().hex[:8]}"


def resolve_user_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value.strip().strip('"'))
    if not path:
        return None
    if not path.is_absolute():
        path = WORKSPACE / path
    return path.resolve()


def split_path_list(value: str | None) -> list[Path]:
    if not value:
        return []
    raw = re.split(r"[\n;]+", value)
    paths: list[Path] = []
    for item in raw:
        path = resolve_user_path(item)
        if path is not None:
            paths.append(path)
    return paths


def field(fields: dict[str, list[str]], name: str, default: str = "") -> str:
    values = fields.get(name)
    return values[-1] if values else default


def flag(fields: dict[str, list[str]], name: str) -> bool:
    return field(fields, name).lower() in {"1", "true", "on", "yes"}


def parse_content_disposition(value: str) -> tuple[str, str | None]:
    name_match = re.search(r'name="([^"]+)"', value)
    filename_match = re.search(r'filename="([^"]*)"', value)
    name = name_match.group(1) if name_match else ""
    filename = filename_match.group(1) if filename_match else None
    return name, filename


def parse_multipart(
    handler: BaseHTTPRequestHandler,
    upload_dir: Path,
) -> tuple[dict[str, list[str]], dict[str, list[Path]]]:
    content_type = handler.headers.get("Content-Type", "")
    boundary_match = re.search(r"boundary=(?P<boundary>[^;]+)", content_type)
    if not boundary_match:
        raise ValueError("missing multipart boundary")
    boundary = boundary_match.group("boundary").strip('"').encode("utf-8")
    length = int(handler.headers.get("Content-Length", "0"))
    body = handler.rfile.read(length)
    marker = b"--" + boundary
    fields: dict[str, list[str]] = {}
    files: dict[str, list[Path]] = {}
    upload_dir.mkdir(parents=True, exist_ok=True)

    for part in body.split(marker):
        if not part or part in (b"--\r\n", b"--"):
            continue
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        if part.endswith(b"--"):
            part = part[:-2]
        if b"\r\n\r\n" not in part:
            continue
        header_blob, payload = part.split(b"\r\n\r\n", 1)
        headers: dict[str, str] = {}
        for raw_line in header_blob.decode("iso-8859-1", errors="replace").split("\r\n"):
            if ":" not in raw_line:
                continue
            key, val = raw_line.split(":", 1)
            headers[key.strip().lower()] = val.strip()
        disp = headers.get("content-disposition", "")
        name, filename = parse_content_disposition(disp)
        if not name:
            continue
        if filename:
            safe = clean_filename(filename)
            path = upload_dir / safe
            if path.exists():
                stem = path.stem
                suffix = path.suffix
                path = upload_dir / f"{stem}_{uuid.uuid4().hex[:6]}{suffix}"
            path.write_bytes(payload)
            files.setdefault(name, []).append(path.resolve())
        else:
            fields.setdefault(name, []).append(payload.decode("utf-8", errors="replace"))
    return fields, files


def parse_request_body(handler: BaseHTTPRequestHandler, upload_dir: Path) -> tuple[dict[str, list[str]], dict[str, list[Path]]]:
    content_type = handler.headers.get("Content-Type", "")
    if content_type.startswith("multipart/form-data"):
        return parse_multipart(handler, upload_dir)
    length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(length)
    if content_type.startswith("application/json"):
        payload = json.loads(raw.decode("utf-8"))
        return {key: [str(value)] for key, value in payload.items()}, {}
    parsed = parse_qs(raw.decode("utf-8"))
    return {key: [str(value) for value in values] for key, values in parsed.items()}, {}


def append_option(command: list[str], option: str, value: str | Path | None) -> None:
    if value is None:
        return
    text = str(value).strip()
    if not text:
        return
    command.extend([option, text])


def models_url_from_endpoint(endpoint: str) -> str:
    endpoint = (endpoint or "").strip()
    if not endpoint:
        endpoint = "http://127.0.0.1:28081/v1/chat/completions"
    endpoint = endpoint.rstrip("/")
    if endpoint.endswith("/models"):
        return endpoint
    if endpoint.endswith("/chat/completions"):
        return endpoint[: -len("/chat/completions")] + "/models"
    if endpoint.endswith("/v1"):
        return endpoint + "/models"
    return endpoint + "/v1/models"


def probe_models(endpoint: str) -> dict[str, object]:
    url = models_url_from_endpoint(endpoint)
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=6) as response:
        payload = json.loads(response.read().decode("utf-8", errors="replace"))
    raw_models = []
    if isinstance(payload, dict):
        raw_models.extend(payload.get("data") or [])
        raw_models.extend(payload.get("models") or [])
    elif isinstance(payload, list):
        raw_models.extend(payload)
    seen: set[str] = set()
    models: list[dict[str, object]] = []
    for item in raw_models:
        if isinstance(item, str):
            model_id = item
            details: dict[str, object] = {}
        elif isinstance(item, dict):
            model_id = str(item.get("id") or item.get("model") or item.get("name") or "").strip()
            details = {
                "name": item.get("name"),
                "model": item.get("model"),
                "capabilities": item.get("capabilities"),
                "ownedBy": item.get("owned_by"),
                "type": item.get("type"),
            }
        else:
            continue
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        models.append({"id": model_id, **details})
    return {"ok": True, "url": url, "models": models, "rawCount": len(raw_models)}


def image_api_url(path: Path | str | None) -> str:
    if not path:
        return ""
    return "/api/image?path=" + quote(str(path), safe="")


def find_images_in_dir(path: Path, limit: int = 36) -> list[Path]:
    if not path.exists() or not path.is_dir():
        return []
    images = [item for item in path.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTS]
    return sorted(images, key=lambda item: item.name.lower())[: max(1, limit)]


def parse_voc_xml(path: Path) -> dict[str, object]:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return {"xmlPath": str(path), "filename": path.stem, "width": 0, "height": 0, "objects": []}
    filename = root.findtext("filename") or f"{path.stem}.png"
    source_path = root.findtext("path") or ""
    width = int(root.findtext("size/width") or 0)
    height = int(root.findtext("size/height") or 0)
    objects: list[dict[str, object]] = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            continue
        try:
            xmin = int(float(box.findtext("xmin") or 0))
            ymin = int(float(box.findtext("ymin") or 0))
            xmax = int(float(box.findtext("xmax") or 0))
            ymax = int(float(box.findtext("ymax") or 0))
        except ValueError:
            continue
        objects.append(
            {
                "name": obj.findtext("name") or "object",
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
            }
        )
    return {
        "xmlPath": str(path),
        "filename": filename,
        "sourcePath": source_path,
        "width": width,
        "height": height,
        "objects": objects,
    }


def find_source_image(xml_data: dict[str, object], job: dict[str, object]) -> Path | None:
    xml_path = str(xml_data.get("sourcePath") or "")
    if xml_path:
        candidate = Path(xml_path)
        if candidate.exists() and candidate.suffix.lower() in IMAGE_EXTS:
            return candidate
    source_path = str(job.get("source_path") or "")
    if source_path:
        candidate = Path(source_path)
        if candidate.exists() and candidate.suffix.lower() in IMAGE_EXTS:
            return candidate
    filename = str(xml_data.get("filename") or "")
    source_dir = str(job.get("source_dir") or "")
    if filename and source_dir:
        candidate = Path(source_dir) / filename
        if candidate.exists() and candidate.suffix.lower() in IMAGE_EXTS:
            return candidate
        stem = Path(filename).stem
        for suffix in IMAGE_EXTS:
            candidate = Path(source_dir) / f"{stem}{suffix}"
            if candidate.exists():
                return candidate
    return None


def read_csv_tail(path: Path, fields: list[str], max_rows: int = 30) -> list[dict[str, str]]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = [
                {field: str(row.get(field, "")) for field in fields}
                for row in csv.DictReader(handle)
            ]
    except (OSError, csv.Error):
        return []
    return rows[-max_rows:]


def load_validation_rows(path: Path, max_rows: int = 40) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        validation = row.get("validation", {})
        rows.append(
            {
                "image": row.get("image") or validation.get("filename"),
                "objectCount": int(validation.get("object_count", 0)),
                "badCount": int(validation.get("bad_count", 0)),
            }
        )
    return rows[-max_rows:]


def job_progress(job: dict[str, object]) -> dict[str, object]:
    job_root = Path(str(job["job_root"]))
    review_dir = Path(str(job["review_dir"]))
    stdout_lines = read_tail(job_root / "stdout.log", 9000).splitlines()[-24:]
    return {
        "stdoutLines": stdout_lines,
        "validationRows": load_validation_rows(review_dir / "validation.jsonl"),
        "candidateRows": read_csv_tail(
            review_dir / "candidate_checks.csv",
            ["image", "cid", "score", "vlm_present", "vlm_confidence", "final_keep", "reason"],
        ),
        "finalRows": read_csv_tail(review_dir / "final_decisions.csv", ["image", "keep", "label", "xmin", "ymin", "xmax", "ymax", "note"]),
    }


def job_results(job: dict[str, object], limit: int = 120) -> list[dict[str, object]]:
    review_dir = Path(str(job["review_dir"]))
    xml_dir = Path(str(job["xml_dir"]))
    if not xml_dir.exists():
        return []
    items: list[dict[str, object]] = []
    for xml_path in sorted(xml_dir.glob("*.xml"), key=lambda item: item.name.lower())[:limit]:
        parsed = parse_voc_xml(xml_path)
        source_image = find_source_image(parsed, job)
        stem = xml_path.stem
        after_apply = review_dir / f"{stem}_after_apply.jpg"
        candidate_sheet = review_dir / f"{stem}_candidate_sheet.jpg"
        items.append(
            {
                **parsed,
                "xmlPath": str(xml_path),
                "imagePath": str(source_image) if source_image else "",
                "imageUrl": image_api_url(source_image) if source_image else "",
                "afterApplyUrl": image_api_url(after_apply) if after_apply.exists() else "",
                "candidateSheetUrl": image_api_url(candidate_sheet) if candidate_sheet.exists() else "",
                "objectCount": len(parsed.get("objects", [])),
            }
        )
    return items


def build_command(job_id: str, fields: dict[str, list[str]], files: dict[str, list[Path]]) -> dict[str, object]:
    job_root = RUNS_DIR / job_id
    default_review = job_root / "review"
    default_xml = job_root / "xml"
    review_dir = resolve_user_path(field(fields, "outputImageDir")) or default_review
    xml_dir = resolve_user_path(field(fields, "outputXmlDir")) or default_xml
    review_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)

    command = [sys.executable, str(AGENT_SCRIPT), "run"]
    mode = field(fields, "sourceMode", "single")
    source_uploads = files.get("sourceUpload", [])
    source_path: Path | None = None
    source_dir: Path | None = None
    if mode == "folder":
        image_dir = resolve_user_path(field(fields, "imageDir"))
        if image_dir is None:
            raise ValueError("batch mode requires image directory")
        source_dir = image_dir
        command.extend(["--image-dir", str(image_dir)])
    else:
        image_path = source_uploads[0] if source_uploads else resolve_user_path(field(fields, "imagePath"))
        if image_path is None:
            raise ValueError("single mode requires image path or uploaded image")
        source_path = image_path
        source_dir = image_path.parent
        command.extend(["--image", str(image_path)])

    endpoint = field(fields, "endpoint", "http://127.0.0.1:28081/v1/chat/completions")
    model = field(fields, "model", "Qwen3.6-35B-A3B-APEX-I-Compact.gguf")
    append_option(command, "--out-dir", review_dir)
    append_option(command, "--xml-dir", xml_dir)
    append_option(command, "--endpoint", endpoint)
    append_option(command, "--model", model)
    append_option(command, "--target-description", field(fields, "targetDescription", "tank or armored tracked vehicle on land"))
    append_option(
        command,
        "--negative-description",
        field(
            fields,
            "negativeDescription",
            "roads, road intersections, beach marks, waves, tree lines, shadows, smoke, terrain texture, sensor artifacts, or unidentifiable blobs",
        ),
    )
    append_option(command, "--scene-hint", field(fields, "sceneHint"))
    append_option(command, "--max-candidates", field(fields, "maxCandidates", "40"))
    append_option(command, "--candidate-pool", field(fields, "candidatePool", "180"))
    append_option(command, "--min-objects", field(fields, "minObjects", "1"))
    append_option(command, "--max-objects", field(fields, "maxObjects", "2"))
    append_option(command, "--min-confidence", field(fields, "minConfidence", "0.70"))
    append_option(command, "--candidate-scale", field(fields, "candidateScale", "1.15"))
    append_option(command, "--timeout", field(fields, "timeout", "75"))
    append_option(command, "--max-tokens", field(fields, "maxTokens", "180"))

    reference_paths = split_path_list(field(fields, "referenceImagePaths"))
    reference_paths.extend(files.get("referenceUploads", []))
    for ref in reference_paths:
        if ref.exists() and ref.suffix.lower() in IMAGE_EXTS:
            command.extend(["--reference-image", str(ref)])
    reference_dir = resolve_user_path(field(fields, "referenceImageDir"))
    if reference_dir is not None:
        command.extend(["--reference-image-dir", str(reference_dir)])
    append_option(command, "--max-reference-images", field(fields, "maxReferenceImages", "6"))

    if flag(fields, "coastalLandPrior"):
        command.append("--coastal-land-prior")
    if flag(fields, "darkLandCandidates"):
        command.append("--dark-land-candidates")
    if flag(fields, "tileProposals"):
        command.append("--vlm-tile-proposals")
        append_option(command, "--max-tile-calls", field(fields, "maxTileCalls", "12"))
        append_option(command, "--max-tile-proposals", field(fields, "maxTileProposals", "24"))

    return {
        "command": command,
        "review_dir": str(review_dir),
        "xml_dir": str(xml_dir),
        "mode": mode,
        "job_root": str(job_root),
        "endpoint": endpoint,
        "model": model,
        "source_path": str(source_path) if source_path else "",
        "source_dir": str(source_dir) if source_dir else "",
    }


def read_tail(path: Path, max_chars: int = 16000) -> str:
    if not path.exists():
        return ""
    data = path.read_bytes()
    if len(data) > max_chars:
        data = data[-max_chars:]
    return data.decode("utf-8", errors="replace")


def load_validation_count(path: Path) -> tuple[int, int, int]:
    if not path.exists():
        return 0, 0, 0
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    complete = len(rows)
    nonempty = 0
    bad = 0
    for row in rows:
        validation = row.get("validation", {})
        if int(validation.get("object_count", 0)) > 0:
            nonempty += 1
        bad += int(validation.get("bad_count", 0))
    return complete, nonempty, bad


def job_status(job_id: str) -> dict[str, object]:
    job = JOBS[job_id]
    process = job.get("process")
    return_code = None
    if isinstance(process, subprocess.Popen):
        return_code = process.poll()
        if return_code is None:
            job["status"] = "running"
        elif return_code == 0:
            job["status"] = "complete"
        else:
            job["status"] = "failed"
            job["return_code"] = return_code
    job_root = Path(str(job["job_root"]))
    review_dir = Path(str(job["review_dir"]))
    xml_dir = Path(str(job["xml_dir"]))
    validation_count, nonempty_count, bad_count = load_validation_count(review_dir / "validation.jsonl")
    xml_count = len(list(xml_dir.glob("*.xml"))) if xml_dir.exists() else 0
    return {
        "id": job_id,
        "status": job.get("status"),
        "pid": job.get("pid"),
        "returnCode": return_code if return_code is not None else job.get("return_code"),
        "startedAt": job.get("started_at"),
        "elapsedSeconds": round(time.time() - float(job.get("started_ts", time.time())), 1),
        "mode": job.get("mode"),
        "reviewDir": str(review_dir),
        "xmlDir": str(xml_dir),
        "validationCount": validation_count,
        "nonemptyCount": nonempty_count,
        "badCount": bad_count,
        "xmlCount": xml_count,
        "stdoutTail": read_tail(job_root / "stdout.log"),
        "stderrTail": read_tail(job_root / "stderr.log", 6000),
        "command": job.get("command_display"),
        "endpoint": job.get("endpoint"),
        "model": job.get("model"),
        "sourcePath": job.get("source_path"),
        "sourceDir": job.get("source_dir"),
        "progress": job_progress(job),
        "results": job_results(job),
    }


class AnnotationHandler(BaseHTTPRequestHandler):
    server_version = "AnnotationWeb/1.0"

    def send_payload(self, status: int, payload: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        try:
            if path == "/api/health":
                status, payload, ctype = json_bytes({"ok": True, "workspace": str(WORKSPACE), "python": sys.executable})
                self.send_payload(status, payload, ctype)
                return
            if path == "/api/models":
                try:
                    payload = probe_models((query.get("endpoint") or [""])[-1])
                    status, data, ctype = json_bytes(payload)
                except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                    status, data, ctype = json_bytes({"ok": False, "error": str(exc)}, 502)
                self.send_payload(status, data, ctype)
                return
            if path == "/api/image":
                image_path = resolve_user_path((query.get("path") or [""])[-1])
                if image_path is None or not image_path.exists() or image_path.suffix.lower() not in IMAGE_EXTS:
                    self.send_error(404)
                    return
                content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
                self.send_payload(200, image_path.read_bytes(), content_type)
                return
            if path == "/api/images":
                folder = resolve_user_path((query.get("dir") or [""])[-1])
                limit_text = (query.get("limit") or ["36"])[-1]
                try:
                    limit = int(limit_text)
                except ValueError:
                    limit = 36
                images = find_images_in_dir(folder, limit) if folder else []
                status, data, ctype = json_bytes(
                    {
                        "ok": bool(folder and folder.exists() and folder.is_dir()),
                        "dir": str(folder) if folder else "",
                        "images": [{"path": str(item), "name": item.name, "url": image_api_url(item)} for item in images],
                    }
                )
                self.send_payload(status, data, ctype)
                return
            if path.startswith("/api/jobs/"):
                job_id = path.rsplit("/", 1)[-1]
                if job_id not in JOBS:
                    status, payload, ctype = json_bytes({"error": "job not found"}, 404)
                else:
                    status, payload, ctype = json_bytes(job_status(job_id))
                self.send_payload(status, payload, ctype)
                return
            if path == "/api/jobs":
                payload = [job_status(job_id) for job_id in sorted(JOBS, reverse=True)]
                status, data, ctype = json_bytes(payload)
                self.send_payload(status, data, ctype)
                return
            static_path = WEB_DIR / ("index.html" if path == "/" else path.lstrip("/"))
            if not static_path.resolve().is_relative_to(WEB_DIR.resolve()) or not static_path.exists():
                self.send_error(404)
                return
            content_type = mimetypes.guess_type(static_path.name)[0] or "application/octet-stream"
            self.send_payload(200, static_path.read_bytes(), content_type)
        except Exception as exc:
            status, payload, ctype = json_bytes({"error": str(exc)}, 500)
            self.send_payload(status, payload, ctype)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/jobs":
            self.send_error(404)
            return
        job_id = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
        job_root = RUNS_DIR / job_id
        upload_dir = job_root / "uploads"
        job_root.mkdir(parents=True, exist_ok=True)
        try:
            fields, files = parse_request_body(self, upload_dir)
            built = build_command(job_id, fields, files)
            stdout = (job_root / "stdout.log").open("wb")
            stderr = (job_root / "stderr.log").open("wb")
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUNBUFFERED"] = "1"
            process = subprocess.Popen(
                built["command"],
                cwd=str(WORKSPACE),
                stdout=stdout,
                stderr=stderr,
                env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            stdout.close()
            stderr.close()
            command_display = " ".join(f'"{part}"' if " " in part else part for part in built["command"])
            (job_root / "command.txt").write_text(command_display, encoding="utf-8")
            JOBS[job_id] = {
                "process": process,
                "pid": process.pid,
                "status": "running",
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "started_ts": time.time(),
                "review_dir": built["review_dir"],
                "xml_dir": built["xml_dir"],
                "job_root": built["job_root"],
                "mode": built["mode"],
                "endpoint": built["endpoint"],
                "model": built["model"],
                "source_path": built["source_path"],
                "source_dir": built["source_dir"],
                "command_display": command_display,
            }
            status, payload, ctype = json_bytes(job_status(job_id), 201)
            self.send_payload(status, payload, ctype)
        except Exception as exc:
            status, payload, ctype = json_bytes({"error": str(exc)}, 400)
            self.send_payload(status, payload, ctype)

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local annotation web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), AnnotationHandler)
    print(f"Annotation web UI: http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping server...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
