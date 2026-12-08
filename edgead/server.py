"""Dashboard and USB sensor service for the few-shot inspection pipeline."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import os
import platform
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
import psutil
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from edgead.data import DEMO_MARKER, fewshot_split, fit_and_calibrate, load_image, make_demo_dataset, test_samples
from edgead.models import Detector
from edgead.serial_bridge import SerialBridge, TriggerState, timestamp

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("subspace", "patchcore")
COLORS = np.array([[17, 25, 57], [81, 54, 143], [228, 83, 63], [255, 173, 69], [255, 241, 169]])
MAX_UPLOAD = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
DEFECT_LABELS = {
    "good": "正常樣本", "broken_large": "大面積破損", "broken_small": "局部破損", "discoloration": "局部色差",
    "contamination": "異物污染", "scratch": "刮痕", "crack": "裂痕", "poke": "針孔",
    "faulty_imprint": "印字異常", "squeeze": "受擠壓", "bent": "彎曲", "flip": "翻面",
    "color": "色差", "manipulated_front": "正面變形", "scratch_head": "頭部刮痕",
    "scratch_neck": "頸部刮痕", "thread_side": "螺紋側面瑕疵", "thread_top": "螺紋頂端瑕疵",
}
log = logging.getLogger(__name__)


class Selection(BaseModel):
    category: str
    method: Literal["subspace", "patchcore"]
    sample_id: str
    shot: Literal[1, 2, 4] = 2


def data_url(image: Image.Image) -> str:
    output = io.BytesIO()
    image.save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def paint_heatmap(image: Image.Image, values: np.ndarray) -> tuple[Image.Image, Image.Image]:
    values = np.nan_to_num(values, nan=0, posinf=0, neginf=0)
    low, high = np.percentile(values, (5, 99.5))
    normalized = np.clip((values - low) / max(float(high - low), 1e-12), 0.0, 1.0)
    stops = np.linspace(0, 1, len(COLORS))
    rgb = np.stack([np.interp(normalized, stops, COLORS[:, channel]) for channel in range(3)], axis=2)
    heatmap = Image.fromarray(rgb.round().astype(np.uint8))
    alpha = Image.fromarray((normalized**0.55 * 205).round().astype(np.uint8))
    return heatmap, Image.composite(heatmap, image, alpha)


def decode_upload(content: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(content)) as source:
            if source.format not in {"PNG", "JPEG", "WEBP"}:
                raise HTTPException(415, "請上傳 PNG、JPEG 或 WebP 影像。")
            if source.width * source.height > MAX_PIXELS:
                raise HTTPException(413, "影像尺寸超過 1,600 萬像素。")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as error:
        raise HTTPException(400, "無法讀取影像。") from error


class InspectionService:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.demo = args.data is None
        self.mode = "demo" if self.demo else "mvtec"
        self.root = make_demo_dataset(args.demo_data) if self.demo else args.data.resolve()
        if not self.root.is_dir():
            raise ValueError(f"Dataset directory does not exist: {self.root}")
        if not self.demo and (self.root / DEMO_MARKER).exists():
            raise ValueError("Use --demo-data for generated demo images.")
        self.categories = sorted(
            (name.name for name in self.root.iterdir() if (name / "train" / "good").is_dir()
             and (name / "test").is_dir()), key=lambda name: (name != "bottle", name),
        )
        if not self.categories:
            raise ValueError(f"No MVTec AD class directories found in {self.root}")
        self._all_samples: dict[str, dict] = {}
        for category in self.categories:
            self._all_samples[category] = {
                hashlib.blake2s(str(sample.image.relative_to(self.root)).encode(), digest_size=8).hexdigest(): sample
                for sample in test_samples(self.root, category)
            }
        first_category = self.categories[0]
        first_samples = self.samples(first_category)
        if not first_samples:
            raise ValueError(f"No test samples found for {first_category}")
        first_sample = next((sample for sample in first_samples if sample["is_anomaly"]), first_samples[0])
        self.selection = Selection(category=first_category, method="subspace", sample_id=first_sample["id"])
        self.lock = threading.Lock()
        self.cache: OrderedDict[tuple, tuple] = OrderedDict()
        self.events = TriggerState()
        self.latest_physical: dict | None = None
        self.process = psutil.Process()
        self.process.cpu_percent()
        self.cuda = False
        if not self.demo:
            import torch

            self.cuda = torch.cuda.is_available()
            if args.device.startswith("cuda") and not self.cuda:
                raise ValueError("CUDA was selected but is unavailable.")
            torch.set_num_threads(args.threads)

    def hardware(self) -> dict:
        return {"platform": f"{platform.system()} {platform.machine()}",
                "device": self.args.device, "cuda": self.cuda}

    def resources(self) -> dict:
        rss = self.process.memory_info().rss
        return {"cpu_percent": round(self.process.cpu_percent() / max(os.cpu_count() or 1, 1), 1),
                "memory_mb": round(rss / 2**20, 1), "memory_percent": round(self.process.memory_percent(), 2)}

    def check_category(self, category: str) -> None:
        if category not in self._all_samples:
            raise HTTPException(404, "找不到此物件類別。")

    def samples(self, category: str) -> list[dict]:
        self.check_category(category)
        by_defect: dict[str, list] = {}
        for sid, sample in self._all_samples[category].items():
            by_defect.setdefault(sample.defect, []).append((sid, sample))
        selected = [items[0] for items in by_defect.values()]
        selected.extend(item for items in by_defect.values() for item in items[1:3])
        return [{"id": sid, "label": DEFECT_LABELS.get(sample.defect, sample.defect), "defect": sample.defect,
                 "category": category, "url": f"/api/sample/{category}/{sid}", "is_anomaly": bool(sample.label)}
                for sid, sample in selected[:12]]

    def sample_path(self, category: str, sid: str) -> Path:
        self.check_category(category)
        if sid not in self._all_samples[category]:
            raise HTTPException(404, "找不到此樣本。")
        return self._all_samples[category][sid].image

    def prepared(self, category: str, method: str, shot: int):
        key = (category, method, shot)
        if key not in self.cache:
            if len(self.cache) >= 4:
                self.cache.popitem(last=False)
            backbone = "demo" if self.demo else getattr(self.args, f"{method}_backbone")
            detector = Detector(method, backbone, self.args.resolution, rank=self.args.rank,
                                coreset=self.args.coreset, device=self.args.device, seed=self.args.seed)
            split = fewshot_split(self.root, category, shot, self.args.seed)
            self.cache[key] = (detector, fit_and_calibrate(detector, split))
        self.cache.move_to_end(key)
        return self.cache[key]

    def inspect(self, category: str, method: str, shot: int, *, sample_id: str | None = None,
                image: Image.Image | None = None, started: float | None = None, block: bool = True) -> dict:
        self.check_category(category)
        started = time.perf_counter() if started is None else started
        if image is None:
            if sample_id is None:
                raise ValueError("An inspection requires a sample or an image.")
            image = load_image(self.sample_path(category, sample_id))
        if not self.lock.acquire(blocking=block):
            raise TimeoutError("An inspection is already in progress.")
        try:
            model, threshold = self.prepared(category, method, shot)
            prediction_started = time.perf_counter()
            prediction = model.predict(image)
            inference_ms = (time.perf_counter() - prediction_started) * 1000
            resources = {**self.resources(), "model_bytes": model.model_bytes, "feature_bytes": model.feature_bytes}
            if sample_id is not None:
                self.selection = Selection(category=category, method=method, sample_id=sample_id, shot=shot)
        finally:
            self.lock.release()

        heat_started = time.perf_counter()
        if max(image.size) > 1024:
            display_size = tuple(max(1, round(dimension * 1024 / max(image.size))) for dimension in image.size)
            image = image.resize(display_size, Image.Resampling.LANCZOS)
            values = np.asarray(Image.fromarray(prediction.heatmap).resize(display_size, Image.Resampling.BILINEAR))
        else:
            values = prediction.heatmap
        heatmap, overlay = paint_heatmap(image, values)
        visuals = {label: data_url(item) for label, item in (("image", image), ("heatmap", heatmap), ("overlay", overlay))}
        display_ms = (time.perf_counter() - heat_started) * 1000
        return {**visuals, "score": float(prediction.score), "threshold": float(threshold),
                "is_anomaly": bool(prediction.score > threshold), "resources": resources,
                "timings": {"backbone_ms": prediction.backbone_ms, "scoring_ms": prediction.scoring_ms,
                            "postprocess_ms": prediction.postprocess_ms,
                            "display_ms": display_ms, "inference_ms": inference_ms,
                            "e2e_ms": (time.perf_counter() - started) * 1000},
                "category": category, "method": method, "shot": shot, "mode": self.mode,
                "sample_id": sample_id, "hardware": self.hardware(), "timestamp": timestamp()}

    def capture(self) -> Image.Image | None:
        source = self.args.camera
        if source is None:
            return None
        if Path(source).is_file() and Path(source).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            return load_image(Path(source))
        import cv2

        camera = cv2.VideoCapture(int(source) if source.isdecimal() else source)
        try:
            ready, frame = camera.read()
            if not ready:
                raise RuntimeError(f"Could not capture from {source}")
            return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            camera.release()

    def physical_inspection(self) -> dict:
        selection = self.selection
        started = time.perf_counter()
        image = self.capture()
        result = self.inspect(selection.category, selection.method, selection.shot,
                              sample_id=selection.sample_id if image is None else None,
                              image=image, started=started, block=False)
        result.update(inspection_id=uuid4().hex, source="esp32")
        self.latest_physical = result
        return result


def results_payload(paths: list[Path]) -> dict:
    rows, pareto = {}, []
    for path in paths:
        runs_file = path / "runs.json"
        pareto_file = path / "pareto.json"
        if runs_file.is_file():
            for row in json.loads(runs_file.read_text(encoding="utf-8")):
                rows.setdefault(row["run_id"], row)
        if pareto_file.is_file():
            for row in json.loads(pareto_file.read_text(encoding="utf-8")):
                pareto.append({**row, "comparison_group": f"{path.name}/{row['comparison_group']}"})
    return {"rows": list(rows.values()), "pareto": pareto}


def create_app(args: argparse.Namespace) -> FastAPI:
    service = InspectionService(args)
    bridge = None
    if args.serial_port:
        try:
            import serial  # noqa: F401
        except ImportError as error:
            raise RuntimeError("Install pyserial before enabling the ESP32 serial port.") from error
        bridge = SerialBridge(args.serial_port, args.baud, service.events, service.physical_inspection)

    @asynccontextmanager
    async def lifespan(app):
        if bridge:
            bridge.thread.start()
        try:
            yield
        finally:
            if bridge:
                bridge.stop.set()
                bridge.thread.join(timeout=2)

    app = FastAPI(title="EdgeAD · 工業異常偵測", version="1.0.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=ROOT / "dashboard"), name="static")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(ROOT / "dashboard" / "index.html")

    @app.get("/api/status")
    def status():
        return {"mode": service.mode, "classes": service.categories, "methods": METHODS, "demo": service.demo,
                "resource": service.resources(), "hardware": service.hardware(), "esp32": service.events.snapshot()}

    @app.get("/api/samples")
    def samples(category: str = "bottle"):
        return {"samples": service.samples(category)}

    @app.get("/api/sample/{category}/{sample_id}")
    def sample_image(category: str, sample_id: str):
        return FileResponse(service.sample_path(category, sample_id))

    @app.post("/api/inspect")
    def inspect(selection: Selection):
        return service.inspect(selection.category, selection.method, selection.shot, sample_id=selection.sample_id)

    @app.post("/api/inspect-upload")
    async def upload(request: Request, category: str = Query(...),
                     method: Literal["subspace", "patchcore"] = Query(...),
                     shot: Literal["1", "2", "4"] = Query("2")):
        started = time.perf_counter()
        service.check_category(category)
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > MAX_UPLOAD:
                raise HTTPException(413, "檔案上限為 10 MB。")
            content.extend(chunk)
        image = await run_in_threadpool(decode_upload, content)
        return await run_in_threadpool(service.inspect, category, method, int(shot), image=image, started=started)

    @app.post("/api/trigger")
    def simulate_trigger(selection: Selection):
        started = timestamp()
        result = inspect(selection)
        service.events.update(last_trigger=started, last_result={
            "category": result["category"], "method": result["method"], "score": result["score"],
            "is_anomaly": result["is_anomaly"], "response": "FAIL" if result["is_anomaly"] else "PASS",
            "source": "simulation",
        })
        return result

    @app.get("/api/events")
    def events():
        return service.events.snapshot()

    @app.get("/api/events/latest")
    def latest_event():
        if service.latest_physical is None:
            raise HTTPException(404, "目前沒有 ESP32 檢測結果。")
        return service.latest_physical

    @app.get("/api/benchmarks")
    def benchmarks():
        return results_payload(args.results)

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="MVTec AD root. Omit to use generated synthetic images.")
    parser.add_argument("--demo-data", type=Path, default=ROOT / ".cache" / "demo")
    parser.add_argument("--results", type=Path, nargs="+", default=[
        ROOT / "results" / name for name in ("cloud", "cloud-ablation", "cloud-backbones", "demo")
    ])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--subspace-backbone", default="dinov2-small")
    parser.add_argument("--patchcore-backbone", default="resnet18")
    parser.add_argument("--resolution", type=int, default=168)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--coreset", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--serial-port")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--camera", help="Camera index, video device, or fixed image path for ESP32 triggers.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=3000)
    args = parser.parse_args()
    if args.resolution < 28 or args.threads < 1 or args.rank < 0 or not 0 < args.coreset <= 1:
        parser.error("Require resolution ≥ 28, threads ≥ 1, rank ≥ 0, and coreset within (0,1].")
    uvicorn.run(create_app(args), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
