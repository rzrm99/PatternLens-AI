from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json

import cv2
import numpy as np


@dataclass
class Detection:
    polygon: np.ndarray
    confidence: float
    matches: int
    template_name: str


@dataclass
class PatternExample:
    name: str
    image: np.ndarray
    keypoints: list = field(default_factory=list)
    descriptors: np.ndarray | None = None


class PatternModel:
    """A multi-example local-feature pattern model using ORB and homography."""

    def __init__(self, name: str = "Untitled pattern", features: int = 2500):
        self.name = name
        self.features = features
        self.examples: list[PatternExample] = []
        self._orb = cv2.ORB_create(nfeatures=features, scaleFactor=1.2, nlevels=8)

    @staticmethod
    def _gray(image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Image is empty")
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    def add_example(self, image: np.ndarray, name: str) -> PatternExample:
        gray = self._gray(image)
        keypoints, descriptors = self._orb.detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) < 8:
            raise ValueError("Not enough visual detail. Choose a larger or more textured pattern.")
        example = PatternExample(name, image.copy(), keypoints, descriptors)
        self.examples.append(example)
        return example

    def remove_example(self, index: int) -> None:
        del self.examples[index]

    @property
    def trained(self) -> bool:
        return bool(self.examples)

    def detect(
        self,
        image: np.ndarray,
        min_matches: int = 12,
        ratio: float = 0.75,
        confidence_threshold: float = 0.35,
    ) -> list[Detection]:
        if not self.examples:
            raise ValueError("Add at least one pattern example first")
        gray = self._gray(image)
        scene_kp, scene_desc = self._orb.detectAndCompute(gray, None)
        if scene_desc is None or len(scene_kp) < min_matches:
            return []

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        detections: list[Detection] = []
        for example in self.examples:
            pairs = matcher.knnMatch(example.descriptors, scene_desc, k=2)
            good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < ratio * n.distance]
            if len(good) < min_matches:
                continue
            src = np.float32([example.keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([scene_kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if homography is None or mask is None:
                continue
            inliers = int(mask.sum())
            confidence = inliers / max(len(good), 1)
            if inliers < min_matches or confidence < confidence_threshold:
                continue
            h, w = example.image.shape[:2]
            corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
            polygon = cv2.perspectiveTransform(corners, homography).reshape(4, 2)
            if not self._valid_polygon(polygon, image.shape[1], image.shape[0]):
                continue
            detections.append(Detection(polygon, confidence, inliers, example.name))
        return self._deduplicate(detections)

    @staticmethod
    def _valid_polygon(poly: np.ndarray, width: int, height: int) -> bool:
        area = abs(cv2.contourArea(poly.astype(np.float32)))
        image_area = width * height
        return 25 < area < image_area * 0.95 and np.isfinite(poly).all()

    @staticmethod
    def _deduplicate(detections: list[Detection]) -> list[Detection]:
        kept: list[Detection] = []
        for candidate in sorted(detections, key=lambda d: d.confidence, reverse=True):
            box = cv2.boundingRect(candidate.polygon.astype(np.float32))
            if all(PatternModel._iou(box, cv2.boundingRect(d.polygon.astype(np.float32))) < 0.45 for d in kept):
                kept.append(candidate)
        return kept

    @staticmethod
    def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        x1, y1, x2, y2 = max(ax, bx), max(ay, by), min(ax + aw, bx + bw), min(ay + ah, by + bh)
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        union = aw * ah + bw * bh - intersection
        return intersection / union if union else 0.0

    @staticmethod
    def annotate(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
        output = image.copy()
        for detection in detections:
            poly = np.int32(detection.polygon).reshape(-1, 1, 2)
            cv2.polylines(output, [poly], True, (55, 220, 120), 3, cv2.LINE_AA)
            x, y = poly[0, 0]
            label = f"Pattern {detection.confidence:.0%}"
            cv2.putText(output, label, (max(0, x), max(22, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (55, 220, 120), 2, cv2.LINE_AA)
        return output

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        metadata = {"name": self.name, "features": self.features, "examples": []}
        for index, example in enumerate(self.examples):
            filename = f"example_{index:03d}.png"
            if not cv2.imwrite(str(directory / filename), example.image):
                raise OSError(f"Could not write {filename}")
            metadata["examples"].append({"name": example.name, "file": filename})
        (directory / "project.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "PatternModel":
        directory = Path(directory)
        metadata = json.loads((directory / "project.json").read_text(encoding="utf-8"))
        model = cls(metadata["name"], metadata.get("features", 2500))
        for item in metadata["examples"]:
            image = cv2.imread(str(directory / item["file"]))
            if image is None:
                raise OSError(f"Could not read {item['file']}")
            model.add_example(image, item["name"])
        return model
