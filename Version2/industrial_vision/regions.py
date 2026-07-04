from __future__ import annotations

import cv2
import numpy as np

from .models import Region


def pixel_points(region: Region, width: int, height: int) -> np.ndarray:
    return np.array([[int(x * width), int(y * height)] for x, y in region.points], np.int32)


def region_mask(region: Region | None, shape: tuple[int, ...]) -> np.ndarray:
    height, width = shape[:2]
    mask = np.full((height, width), 255 if region is None else 0, np.uint8)
    if region is None:
        return mask
    points = pixel_points(region, width, height)
    if region.shape in {"rectangle", "rotated_rectangle", "polygon", "freeform"} and len(points) >= 2:
        if region.shape == "rectangle" and len(points) == 2:
            cv2.rectangle(mask, tuple(points[0]), tuple(points[1]), 255, -1)
        else:
            cv2.fillPoly(mask, [points], 255)
    elif region.shape == "circle" and len(points) >= 2:
        radius = int(np.linalg.norm(points[1] - points[0]))
        cv2.circle(mask, tuple(points[0]), radius, 255, -1)
    elif region.shape == "line" and len(points) >= 2:
        cv2.line(mask, tuple(points[0]), tuple(points[1]), 255, 5)
    return mask if region.include else cv2.bitwise_not(mask)


def crop_to_region(image: np.ndarray, region: Region | None) -> tuple[np.ndarray, tuple[int, int]]:
    if region is None:
        return image, (0, 0)
    mask = region_mask(region, image.shape)
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(mask))
    crop = cv2.bitwise_and(image, image, mask=mask)[y:y+h, x:x+w]
    return crop, (x, y)

