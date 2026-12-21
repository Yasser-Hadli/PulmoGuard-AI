from __future__ import annotations

import hashlib
import json
import logging
import os
from functools import cached_property
from pathlib import Path
from threading import Event, Thread
from uuid import UUID

import numpy as np
import pydicom
import torch
from PIL import Image
from sqlalchemy import select, text, update

from src.vision.data.dicom import read_dicom, resize
from src.vision.pipelines.vision_demo import (
    apply_classifier_gate, load_classifier, load_segmenter, load_surface_regressor, overlay,
    predict_classification, predict_mask, predict_surface,
)
from src.vision.validation.segmentation import mask_surface_pct

from .database import SessionFactory, engine as database_engine
from .models import Exam

ROOT = Path(os.getenv("PULMOGUARD_EXAM_DIR", "data/exams"))
MODEL_ROOT = Path(os.getenv("PULMOGUARD_MODEL_ROOT", "."))
RELEASE = Path(os.getenv("PULMOGUARD_VISION_RELEASE", "vision/demo_release.json"))
ASSETS = {"original", "raw-overlay", "overlay"}
STEPS = ("classification", "segmentation", "regression")
LIMIT = 15 * 1024 * 1024
LOGGER = logging.getLogger(__name__)


def exam_dir(exam_id: UUID) -> Path:
    return ROOT / str(exam_id)


def checked_pixels(path: Path):
    dcm = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=["Rows", "Columns", "NumberOfFrames"])
    rows, columns = int(dcm.Rows), int(dcm.Columns)
    if not (0 < rows <= 4096 and 0 < columns <= 4096 and int(dcm.get("NumberOfFrames", 1)) == 1):
        raise ValueError("Dimensions DICOM non prises en charge")
    return read_dicom(path)


def save_png(pixels, destination: Path) -> None:
    temp = destination.with_suffix(".tmp")
    Image.fromarray(np.uint8(np.clip(pixels, 0, 1) * 255)).save(temp, format="PNG")
    temp.replace(destination)


class VisionEngine:
    @cached_property
    def settings(self) -> dict:
        return json.loads(RELEASE.read_text(encoding="utf-8"))

    def checkpoint(self, step: str) -> Path:
        return MODEL_ROOT / self.settings[step]["checkpoint"]

    @cached_property
    def checkpoint_hashes(self) -> dict[str, str | None]:
        hashes = {}
        for step in STEPS:
            try:
                with self.checkpoint(step).open("rb") as checkpoint:
                    hashes[step] = hashlib.file_digest(checkpoint, "sha256").hexdigest()
            except FileNotFoundError:
                hashes[step] = None
        return hashes

    @cached_property
    def revision(self) -> str:
        digest = hashlib.sha256(b"dicom-pipeline-v1")
        digest.update(json.dumps({step: self.settings[step] for step in STEPS}, sort_keys=True).encode())
        digest.update(json.dumps(self.checkpoint_hashes, sort_keys=True).encode())
        return digest.hexdigest()

    @cached_property
    def classifier(self):
        return load_classifier(self.checkpoint("classification"))

    @cached_property
    def segmenter(self):
        return load_segmenter(self.checkpoint("segmentation"))

    @cached_property
    def regressor(self):
        return load_surface_regressor(self.checkpoint("regression"))

    def classify(self, image):
        config = self.settings["classification"]
        score = predict_classification(image, self.classifier)
        return {"model": config["model"], "score": score, "threshold": config["threshold"],
                "label": "positive" if score >= config["threshold"] else "negative"}

    def segment(self, image, original_shape, folder, classification):
        config = self.settings["segmentation"]
        display = resize(image, config["grid_size"])
        raw = predict_mask(display, self.segmenter, config["threshold"], config["minimum_pixels"])
        gate = config.get("gate")
        score = classification.get("score")
        threshold = gate["threshold"] if gate and score is not None else None
        mask, state = apply_classifier_gate(raw, score, threshold)
        save_png(overlay(display, raw), folder / "raw-overlay.png")
        save_png(overlay(display, mask), folder / "overlay.png")
        return {
            "model": config["model"], "mask_state": state, "gate_status": (
                "applied" if threshold is not None else "unavailable" if gate else "disabled"
            ), "gate_threshold": gate["threshold"] if gate else None,
            "pixel_threshold": config["threshold"], "minimum_pixels": config["minimum_pixels"],
            "raw_surface_pct": mask_surface_pct(raw, original_shape),
            "surface_pct": mask_surface_pct(mask, original_shape),
        }

    def regress(self, image):
        return {"model": self.settings["regression"]["model"],
                "surface_pct": predict_surface(image, self.regressor)}


engine = VisionEngine()


def store_output(exam_id: UUID, outputs: dict, status: str) -> None:
    with SessionFactory.begin() as session:
        session.execute(update(Exam).where(Exam.id == exam_id).values(outputs=dict(outputs), status=status))


def run_analysis(exam_id: UUID, outputs: dict) -> None:
    folder = exam_dir(exam_id)
    try:
        image, shape = checked_pixels(folder / "source.dcm")
    except Exception:
        store_output(exam_id, {step: {"status": "unavailable"} for step in STEPS}, "partial")
        return
    operations = {
        "classification": lambda: engine.classify(image),
        "segmentation": lambda: engine.segment(image, shape, folder, outputs.get("classification", {})),
        "regression": lambda: engine.regress(image),
    }
    for step, operation in operations.items():
        if outputs.get(step, {}).get("status") == "ok":
            continue
        outputs[step] = {"status": "running"}
        store_output(exam_id, outputs, "running")
        try:
            outputs[step] = {"status": "ok", "checkpoint_sha256": engine.checkpoint_hashes[step], **operation()}
        except Exception as exc:
            LOGGER.warning("Vision step %s unavailable (%s)", step, type(exc).__name__)
            outputs[step] = {"status": "unavailable"}
        store_output(exam_id, outputs, "running")
    complete = all(outputs.get(step, {}).get("status") == "ok" for step in STEPS)
    store_output(exam_id, outputs, "complete" if complete else "partial")


class VisionWorker:
    def __init__(self):
        self.stop_event = Event()
        self.thread = Thread(target=self.process, daemon=True, name="vision-worker")

    def process(self):
        torch.set_num_threads(int(os.getenv("PULMOGUARD_TORCH_THREADS", "2")))
        # One worker holds this advisory lock. Reclaim interrupted jobs only after obtaining it.
        with database_engine.connect() as connection:
            if not connection.scalar(text("SELECT pg_try_advisory_lock(70620420)")):
                return
            connection.commit()
            try:
                if os.getenv("PULMOGUARD_PRELOAD_MODELS", "true").lower() in {"1", "true", "yes"}:
                    for name in ("classifier", "segmenter", "regressor"):
                        try:
                            getattr(engine, name)
                        except Exception as exc:
                            LOGGER.warning("Vision warm-up %s unavailable (%s)", name, type(exc).__name__)
                with SessionFactory.begin() as session:
                    session.execute(update(Exam).where(Exam.status == "running").values(status="queued"))
                while not self.stop_event.is_set():
                    try:
                        with SessionFactory.begin() as session:
                            job = session.scalars(select(Exam).where(Exam.status == "queued")
                                                  .order_by(Exam.created_at, Exam.id).limit(1)
                                                  .with_for_update(skip_locked=True)).first()
                            if job:
                                job.status = "running"
                                exam_id, outputs = job.id, dict(job.outputs)
                        if not job:
                            self.stop_event.wait(0.25)
                            continue
                        try:
                            run_analysis(exam_id, outputs)
                        except Exception as exc:
                            LOGGER.warning("Vision run interrupted (%s)", type(exc).__name__)
                            store_output(exam_id, outputs, "partial")
                    except Exception as exc:
                        LOGGER.warning("Vision worker unavailable (%s)", type(exc).__name__)
                        self.stop_event.wait(2)
            finally:
                connection.execute(text("SELECT pg_advisory_unlock(70620420)"))
                connection.commit()

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=10)
