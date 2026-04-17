#!/usr/bin/env python
"""Generate body-model artifacts from video using a Windows-safe HMR2 pipeline."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

if "PYOPENGL_PLATFORM" not in os.environ:
    os.environ["PYOPENGL_PLATFORM"] = "wgl"


LIGHT_GREEN = (0.192, 0.741, 0.341)
MAX_TRACK_MISSES = 24
TRACK_IOU_THRESHOLD = 0.2


def now_rfc3339() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def write_status(
    path: Path,
    *,
    phase: str,
    message: str,
    progress: float,
    backend: str | None = None,
    manifest_path: Path | None = None,
    error: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "phase": phase,
        "message": message,
        "progress": max(0.0, min(1.0, progress)),
        "backend": backend,
        "updated_at": now_rfc3339(),
        "manifest_path": str(manifest_path) if manifest_path else None,
        "error": error,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def to_python(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): to_python(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_python(item) for item in value]
    return value


def relative_to(root: Path, path: Path | None) -> str | None:
    if path is None:
        return None
    return str(path.relative_to(root)).replace("\\", "/")


@contextmanager
def pushd(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


@dataclass
class DetectionBox:
    box: np.ndarray
    score: float


@dataclass
class TrackFrame:
    frame_index: int
    timestamp_seconds: float
    confidence: float
    bbox: np.ndarray
    camera_translation: np.ndarray
    joints3d: np.ndarray
    vertices: np.ndarray
    smpl: dict[str, np.ndarray]


@dataclass
class TrackState:
    track_id: int
    frames: list[TrackFrame] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    last_box: np.ndarray | None = None
    last_frame_index: int = -1
    misses: int = 0


class TorchvisionPersonDetector:
    name = "torchvision"

    def __init__(self, *, device: str = "cpu", score_threshold: float = 0.35) -> None:
        import torch
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_320_fpn,
        )

        self.torch = torch
        self.device = torch.device(device)
        self.score_threshold = score_threshold
        weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        self.model = fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=weights,
            box_score_thresh=score_threshold,
        ).to(self.device)
        self.model.eval()

    def detect(self, frame_bgr: np.ndarray) -> list[DetectionBox]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        with self.torch.no_grad():
            result = self.model([tensor.to(self.device)])[0]
        boxes = result["boxes"].detach().cpu().numpy()
        scores = result["scores"].detach().cpu().numpy()
        labels = result["labels"].detach().cpu().numpy()
        detections: list[DetectionBox] = []
        for box, score, label in zip(boxes, scores, labels):
            if int(label) != 1 or float(score) < self.score_threshold:
                continue
            detections.append(DetectionBox(box=box.astype(np.float32), score=float(score)))
        return detections


class HogPersonDetector:
    name = "opencv-hog"

    def __init__(self) -> None:
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame_bgr: np.ndarray) -> list[DetectionBox]:
        rects, weights = self.hog.detectMultiScale(
            frame_bgr,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05,
        )
        detections: list[DetectionBox] = []
        for (x, y, width, height), score in zip(rects, weights):
            detections.append(
                DetectionBox(
                    box=np.asarray([x, y, x + width, y + height], dtype=np.float32),
                    score=float(score),
                )
            )
        return detections


def build_detector() -> tuple[Any, list[str]]:
    errors: list[str] = []
    try:
        return TorchvisionPersonDetector(device="cpu"), errors
    except Exception as error:
        errors.append(f"torchvision detector unavailable: {error}")
    try:
        return HogPersonDetector(), errors
    except Exception as error:
        errors.append(f"opencv hog detector unavailable: {error}")
    return None, errors


def fallback_detection(frame_bgr: np.ndarray) -> list[DetectionBox]:
    height, width = frame_bgr.shape[:2]
    margin_x = width * 0.1
    margin_y = height * 0.05
    return [
        DetectionBox(
            box=np.asarray(
                [margin_x, margin_y, width - margin_x, height - margin_y],
                dtype=np.float32,
            ),
            score=0.05,
        )
    ]


def detect_people(frame_bgr: np.ndarray, detector: Any | None) -> list[DetectionBox]:
    detections: list[DetectionBox] = []
    if detector is not None:
        detections = detector.detect(frame_bgr)
    if not detections:
        detections = fallback_detection(frame_bgr)
    detections = sorted(detections, key=lambda item: item.score, reverse=True)
    return detections[:4]


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def assign_tracks(
    detections: list[DetectionBox],
    active_tracks: dict[int, TrackState],
    next_track_id: int,
) -> tuple[list[int], int]:
    assignments = [-1] * len(detections)
    unmatched_tracks = {
        track_id
        for track_id, track in active_tracks.items()
        if track.last_box is not None
    }

    ordered_detection_indices = sorted(
        range(len(detections)),
        key=lambda index: detections[index].score,
        reverse=True,
    )
    for detection_index in ordered_detection_indices:
        best_track_id = None
        best_iou = 0.0
        for track_id in unmatched_tracks:
            overlap = box_iou(detections[detection_index].box, active_tracks[track_id].last_box)
            if overlap > best_iou:
                best_iou = overlap
                best_track_id = track_id
        if best_track_id is not None and best_iou >= TRACK_IOU_THRESHOLD:
            assignments[detection_index] = best_track_id
            unmatched_tracks.remove(best_track_id)

    for detection_index, assigned_track_id in enumerate(assignments):
        if assigned_track_id >= 0:
            continue
        assigned_track_id = next_track_id
        next_track_id += 1
        active_tracks[assigned_track_id] = TrackState(track_id=assigned_track_id)
        assignments[detection_index] = assigned_track_id

    for track in active_tracks.values():
        track.misses += 1
    for detection_index, track_id in enumerate(assignments):
        track = active_tracks[track_id]
        track.last_box = detections[detection_index].box.copy()
        track.misses = 0

    stale_track_ids = [
        track_id
        for track_id, track in active_tracks.items()
        if track.misses > MAX_TRACK_MISSES
    ]
    for track_id in stale_track_ids:
        del active_tracks[track_id]

    return assignments, next_track_id


def smooth_track_frames(frames: list[TrackFrame], alpha: float = 0.55) -> None:
    prev_bbox: np.ndarray | None = None
    prev_camera: np.ndarray | None = None
    prev_joints: np.ndarray | None = None
    prev_vertices: np.ndarray | None = None
    for frame in frames:
        if prev_bbox is None:
            prev_bbox = frame.bbox.copy()
            prev_camera = frame.camera_translation.copy()
            prev_joints = frame.joints3d.copy()
            prev_vertices = frame.vertices.copy()
            continue
        prev_bbox = alpha * frame.bbox + (1.0 - alpha) * prev_bbox
        prev_camera = alpha * frame.camera_translation + (1.0 - alpha) * prev_camera
        prev_joints = alpha * frame.joints3d + (1.0 - alpha) * prev_joints
        prev_vertices = alpha * frame.vertices + (1.0 - alpha) * prev_vertices
        frame.bbox = prev_bbox.copy()
        frame.camera_translation = prev_camera.copy()
        frame.joints3d = prev_joints.copy()
        frame.vertices = prev_vertices.copy()


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for vertex in vertices:
            handle.write(f"v {vertex[0]} {vertex[1]} {vertex[2]}\n")
        for face in faces:
            handle.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")


def write_track_artifacts(track_root: Path, track: TrackState, faces: np.ndarray) -> dict[str, str | None]:
    track_root.mkdir(parents=True, exist_ok=True)
    frames = sorted(track.frames, key=lambda frame: frame.frame_index)
    smooth_track_frames(frames)

    joints_path = track_root / "joints3d.json"
    joints_payload = {
        "frame_count": len(frames),
        "frames": [
            {
                "frame_key": f"frame_{frame.frame_index:06d}",
                "frame_index": frame.frame_index,
                "timestamp_seconds": frame.timestamp_seconds,
                "confidence": frame.confidence,
                "bbox": to_python(frame.bbox),
                "camera": to_python(frame.camera_translation),
                "joints3d": to_python(frame.joints3d),
            }
            for frame in frames
        ],
    }
    joints_path.write_text(json.dumps(joints_payload, indent=2), encoding="utf-8")

    smpl_path = track_root / "smpl_sequence.npz"
    np.savez_compressed(
        smpl_path,
        frame_index=np.asarray([frame.frame_index for frame in frames], dtype=np.int32),
        timestamp_seconds=np.asarray([frame.timestamp_seconds for frame in frames], dtype=np.float32),
        confidence=np.asarray([frame.confidence for frame in frames], dtype=np.float32),
        bbox=np.asarray([frame.bbox for frame in frames], dtype=np.float32),
        camera_translation=np.asarray([frame.camera_translation for frame in frames], dtype=np.float32),
        joints3d=np.asarray([frame.joints3d for frame in frames], dtype=np.float32),
        vertices=np.asarray([frame.vertices for frame in frames], dtype=np.float32),
        betas=np.asarray([frame.smpl["betas"] for frame in frames], dtype=np.float32),
        body_pose=np.asarray([frame.smpl["body_pose"] for frame in frames], dtype=np.float32),
        global_orient=np.asarray([frame.smpl["global_orient"] for frame in frames], dtype=np.float32),
    )

    preview_obj_path = track_root / "preview_mesh.obj"
    if frames:
        write_obj(preview_obj_path, frames[0].vertices, faces)
    else:
        preview_obj_path = None

    return {
        "joints_json": joints_path.name,
        "smpl_npz": smpl_path.name,
        "preview_mesh_obj": preview_obj_path.name if preview_obj_path else None,
    }


def ensure_backend_smpl_model(backend_root: Path, smpl_model_path: Path | None) -> None:
    if smpl_model_path is None or not smpl_model_path.is_file():
        return
    target_dir = backend_root / "data"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / "basicModel_neutral_lbs_10_207_0_v1.0.0.pkl"
    if target_path.is_file() and target_path.stat().st_size == smpl_model_path.stat().st_size:
        return
    shutil.copy2(smpl_model_path, target_path)


def move_batch_to_device(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def load_hmr2_runtime(backend_root: Path, smpl_model_path: Path | None) -> dict[str, Any]:
    ensure_backend_smpl_model(backend_root, smpl_model_path)
    if str(backend_root) not in sys.path:
        sys.path.insert(0, str(backend_root))
    if not os.environ.get("HOME"):
        os.environ["HOME"] = os.environ.get("USERPROFILE") or str(Path.home())

    with pushd(backend_root):
        import torch
        from skimage.filters import gaussian
        from hmr2.configs import CACHE_DIR_4DHUMANS, get_config
        from hmr2.datasets.utils import (
            convert_cvimg_to_tensor,
            expand_to_aspect_ratio,
            generate_image_patch_cv2,
        )
        from hmr2.models import DEFAULT_CHECKPOINT, check_smpl_exists, download_models
        from hmr2.models.hmr2 import HMR2

        class SilentViTDetDataset(torch.utils.data.Dataset):
            def __init__(self, cfg: Any, img_cv2: np.ndarray, boxes: np.ndarray) -> None:
                self.cfg = cfg
                self.img_cv2 = img_cv2
                self.img_size = cfg.MODEL.IMAGE_SIZE
                self.mean = 255.0 * np.array(cfg.MODEL.IMAGE_MEAN)
                self.std = 255.0 * np.array(cfg.MODEL.IMAGE_STD)
                boxes = boxes.astype(np.float32)
                self.center = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0
                self.scale = (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0
                self.personid = np.arange(len(boxes), dtype=np.int32)

            def __len__(self) -> int:
                return len(self.personid)

            def __getitem__(self, idx: int) -> dict[str, Any]:
                center = self.center[idx].copy()
                scale = self.scale[idx]
                bbox_shape = self.cfg.MODEL.get("BBOX_SHAPE", None)
                bbox_size = expand_to_aspect_ratio(scale * 200.0, target_aspect_ratio=bbox_shape).max()
                patch_width = patch_height = self.img_size
                cvimg = self.img_cv2.copy()
                downsampling_factor = (bbox_size / patch_width) / 2.0
                if downsampling_factor > 1.1:
                    cvimg = gaussian(
                        cvimg,
                        sigma=(downsampling_factor - 1.0) / 2.0,
                        channel_axis=2,
                        preserve_range=True,
                    )
                img_patch_cv, _ = generate_image_patch_cv2(
                    cvimg,
                    center[0],
                    center[1],
                    bbox_size,
                    bbox_size,
                    patch_width,
                    patch_height,
                    False,
                    1.0,
                    0,
                    border_mode=cv2.BORDER_CONSTANT,
                )
                img_patch_cv = img_patch_cv[:, :, ::-1]
                img_patch = convert_cvimg_to_tensor(img_patch_cv)
                for channel in range(min(self.img_cv2.shape[2], 3)):
                    img_patch[channel, :, :] = (img_patch[channel, :, :] - self.mean[channel]) / self.std[channel]
                return {
                    "img": img_patch,
                    "personid": int(self.personid[idx]),
                    "box_center": self.center[idx].copy(),
                    "box_size": bbox_size,
                    "img_size": 1.0 * np.array([cvimg.shape[1], cvimg.shape[0]]),
                }

        original_torch_load = torch.load

        def torch_load_compat(*args: Any, **kwargs: Any) -> Any:
            kwargs["weights_only"] = False
            return original_torch_load(*args, **kwargs)

        torch.load = torch_load_compat
        download_models(CACHE_DIR_4DHUMANS)
        check_smpl_exists()
        model_cfg_path = str(Path(DEFAULT_CHECKPOINT).parent.parent / "model_config.yaml")
        model_cfg = get_config(model_cfg_path, update_cachedir=True)
        if model_cfg.MODEL.BACKBONE.TYPE == "vit" and ("BBOX_SHAPE" not in model_cfg.MODEL):
            model_cfg.defrost()
            model_cfg.MODEL.BBOX_SHAPE = [192, 256]
            model_cfg.freeze()
        model = HMR2.load_from_checkpoint(
            DEFAULT_CHECKPOINT,
            strict=False,
            cfg=model_cfg,
            init_renderer=False,
        )

    preferred_device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(preferred_device)
        model = model.to(device)
    except Exception:
        device = torch.device("cpu")
        model = model.to(device)
    model.eval()
    return {
        "backend_name": "HMR2 (Windows)",
        "device": device,
        "torch": torch,
        "model": model,
        "model_cfg": model_cfg,
        "dataset_cls": SilentViTDetDataset,
        "faces": np.asarray(model.smpl.faces, dtype=np.int32),
    }


def infer_frame(
    runtime: dict[str, Any],
    frame_bgr: np.ndarray,
    detections: list[DetectionBox],
) -> list[dict[str, Any] | None]:
    boxes = np.asarray([detection.box for detection in detections], dtype=np.float32)
    dataset = runtime["dataset_cls"](runtime["model_cfg"], frame_bgr, boxes)
    dataloader = runtime["torch"].utils.data.DataLoader(
        dataset,
        batch_size=min(8, len(dataset)),
        shuffle=False,
        num_workers=0,
    )
    predictions: list[dict[str, Any] | None] = [None] * len(detections)
    for batch in dataloader:
        batch = move_batch_to_device(batch, runtime["device"])
        with runtime["torch"].no_grad():
            output = runtime["model"](batch)
        person_ids = batch["personid"].detach().cpu().numpy().astype(int)
        pred_cam_t = output["pred_cam_t"].detach().cpu().numpy()
        pred_joints3d = output["pred_keypoints_3d"].detach().cpu().numpy()
        pred_vertices = output["pred_vertices"].detach().cpu().numpy()
        pred_smpl_params = {
            key: value.detach().cpu().numpy()
            for key, value in output["pred_smpl_params"].items()
        }
        for batch_index, person_id in enumerate(person_ids):
            predictions[person_id] = {
                "bbox": detections[person_id].box.copy(),
                "confidence": detections[person_id].score,
                "camera_translation": pred_cam_t[batch_index].astype(np.float32),
                "joints3d": pred_joints3d[batch_index].astype(np.float32),
                "vertices": pred_vertices[batch_index].astype(np.float32),
                "smpl": {
                    "betas": pred_smpl_params["betas"][batch_index].astype(np.float32),
                    "body_pose": pred_smpl_params["body_pose"][batch_index].astype(np.float32),
                    "global_orient": pred_smpl_params["global_orient"][batch_index].astype(np.float32),
                },
            }
    return predictions


def build_manifest(
    output_dir: Path,
    *,
    backend: str,
    detector_name: str,
    source: Path,
    frame_rate: float,
    source_frame_count: int,
    tracks: dict[int, TrackState],
    faces: np.ndarray,
) -> dict[str, Any]:
    tracks_dir = output_dir / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)

    selected_track_id = None
    max_frames = -1
    best_confidence = -1.0
    track_entries: list[dict[str, Any]] = []
    for track_id, track in sorted(tracks.items(), key=lambda item: item[0]):
        if not track.frames:
            continue
        track_root = tracks_dir / f"track_{track_id:04d}"
        artifacts = write_track_artifacts(track_root, track, faces)
        frame_indices = [frame.frame_index for frame in track.frames]
        frame_count = len(track.frames)
        mean_confidence = sum(track.confidences) / max(len(track.confidences), 1)
        if frame_count > max_frames or (frame_count == max_frames and mean_confidence > best_confidence):
            selected_track_id = track_id
            max_frames = frame_count
            best_confidence = mean_confidence
        track_entries.append(
            {
                "track_id": track_id,
                "frame_count": frame_count,
                "start_frame": min(frame_indices),
                "end_frame": max(frame_indices),
                "mean_confidence": mean_confidence,
                "joints_json": relative_to(output_dir, track_root / artifacts["joints_json"]),
                "smpl_npz": relative_to(output_dir, track_root / artifacts["smpl_npz"]),
                "preview_mesh_obj": relative_to(output_dir, track_root / artifacts["preview_mesh_obj"])
                if artifacts["preview_mesh_obj"]
                else None,
            }
        )

    return {
        "generated_at": now_rfc3339(),
        "backend": backend,
        "detector": detector_name,
        "source_video": str(source),
        "source_frame_count": source_frame_count,
        "frame_rate": frame_rate,
        "render_video": None,
        "raw_tracklet_pkl": None,
        "selected_track_id": selected_track_id,
        "tracks": track_entries,
    }


def run_generation(args: argparse.Namespace) -> int:
    source = Path(args.source).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    status_path = Path(args.status).expanduser().resolve()
    backend_root = Path(args.backend_root).expanduser().resolve()
    smpl_model_path = Path(args.smpl_model).expanduser().resolve() if args.smpl_model else None

    output_dir.mkdir(parents=True, exist_ok=True)
    write_status(
        status_path,
        phase="initializing",
        message="Loading HMR2 runtime",
        progress=0.02,
        backend="HMR2 (Windows)",
    )

    runtime = load_hmr2_runtime(backend_root, smpl_model_path)
    detector, detector_errors = build_detector()
    detector_name = detector.name if detector is not None else "frame-fallback"

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {source}")
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_rate = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)

    write_status(
        status_path,
        phase="running-backend",
        message=f"Processing video with {runtime['backend_name']} and {detector_name}",
        progress=0.08,
        backend=runtime["backend_name"],
    )

    tracks: dict[int, TrackState] = {}
    active_tracks: dict[int, TrackState] = {}
    next_track_id = 0
    frame_index = 0

    while True:
        success, frame_bgr = capture.read()
        if not success:
            break
        detections = detect_people(frame_bgr, detector)
        assignments, next_track_id = assign_tracks(detections, active_tracks, next_track_id)
        for track_id in assignments:
            if track_id not in tracks:
                tracks[track_id] = active_tracks[track_id]
        predictions = infer_frame(runtime, frame_bgr, detections)
        timestamp_seconds = frame_index / frame_rate if frame_rate > 0 else 0.0
        for detection_index, prediction in enumerate(predictions):
            if prediction is None:
                continue
            track_id = assignments[detection_index]
            track = tracks[track_id]
            frame_record = TrackFrame(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                confidence=float(prediction["confidence"]),
                bbox=prediction["bbox"],
                camera_translation=prediction["camera_translation"],
                joints3d=prediction["joints3d"],
                vertices=prediction["vertices"],
                smpl=prediction["smpl"],
            )
            track.frames.append(frame_record)
            track.confidences.append(frame_record.confidence)
            track.last_frame_index = frame_index
        frame_index += 1
        if frame_index % 4 == 0 or (total_frames > 0 and frame_index == total_frames):
            progress = 0.08 + 0.74 * (frame_index / max(total_frames, 1))
            status_message = f"Processed {frame_index}/{max(total_frames, frame_index)} frames"
            if detector_errors and frame_index == 4:
                status_message = f"{status_message} ({'; '.join(detector_errors)})"
            write_status(
                status_path,
                phase="running-backend",
                message=status_message,
                progress=progress,
                backend=runtime["backend_name"],
            )

    capture.release()

    write_status(
        status_path,
        phase="writing-artifacts",
        message="Writing joints, SMPL sequences, and preview meshes",
        progress=0.9,
        backend=runtime["backend_name"],
    )
    manifest = build_manifest(
        output_dir,
        backend=runtime["backend_name"],
        detector_name=detector_name,
        source=source,
        frame_rate=frame_rate,
        source_frame_count=total_frames if total_frames > 0 else frame_index,
        tracks=tracks,
        faces=runtime["faces"],
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_status(
        status_path,
        phase="complete",
        message=f"Generated body model data for {len(manifest['tracks'])} tracks",
        progress=1.0,
        backend=runtime["backend_name"],
        manifest_path=manifest_path,
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subcommands = parser.add_subparsers(dest="command", required=True)

    generate = subcommands.add_parser("generate")
    generate.add_argument("--source", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--manifest", required=True)
    generate.add_argument("--status", required=True)
    generate.add_argument("--backend-root", required=True)
    generate.add_argument("--smpl-model")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.command == "generate":
            return run_generation(args)
        raise RuntimeError(f"Unknown command {args.command}")
    except Exception as error:
        status = Path(args.status).expanduser().resolve() if hasattr(args, "status") else None
        if status:
            write_status(
                status,
                phase="failed",
                message="Body model generation failed",
                progress=1.0,
                error=str(error),
            )
        traceback.print_exc()
        print(f"body_model_worker failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
