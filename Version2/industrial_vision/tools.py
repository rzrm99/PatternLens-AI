from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable

import cv2
import numpy as np

from .models import Calibration, Region, ToolConfig
from .regions import crop_to_region, pixel_points, region_mask


@dataclass
class ToolResult:
    tool_id: str
    name: str
    tool_type: str
    passed: bool
    value: Any
    unit: str = ""
    minimum: float | None = None
    maximum: float | None = None
    message: str = ""
    elapsed_ms: float = 0.0
    overlays: list[dict[str, Any]] = field(default_factory=list)


def _limit(config: ToolConfig, value: float) -> bool:
    return (config.min_value is None or value >= config.min_value) and (config.max_value is None or value <= config.max_value)


def presence(image, config, region, calibration):
    crop, offset = crop_to_region(image, region)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    threshold = int(config.parameters.get("threshold", 100))
    ratio = float(np.count_nonzero(gray > threshold)) / gray.size * 100
    return ratio, "%", f"Bright-pixel coverage {ratio:.2f}%", []


def blob(image, config, region, calibration):
    crop, (ox, oy) = crop_to_region(image, region)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    threshold = int(config.parameters.get("threshold", 128))
    invert = bool(config.parameters.get("invert", False))
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, binary = cv2.threshold(gray, threshold, 255, mode)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = float(config.parameters.get("min_area", 50))
    valid = [c for c in contours if cv2.contourArea(c) >= min_area]
    overlays = []
    for contour in valid:
        x, y, w, h = cv2.boundingRect(contour)
        overlays.append({"shape": "rect", "points": [[x+ox, y+oy], [x+w+ox, y+h+oy]], "label": f"Blob {cv2.contourArea(contour):.0f}"})
    return len(valid), "count", f"{len(valid)} blob(s)", overlays


def edge(image, config, region, calibration):
    crop, (ox, oy) = crop_to_region(image, region)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    low, high = int(config.parameters.get("low", 50)), int(config.parameters.get("high", 150))
    edges = cv2.Canny(gray, low, high)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, minLineLength=20, maxLineGap=8)
    overlays = [] if lines is None else [{"shape":"line","points":[[int(x1+ox),int(y1+oy)],[int(x2+ox),int(y2+oy)]]} for [[x1,y1,x2,y2]] in lines[:30]]
    count = 0 if lines is None else len(lines)
    return count, "lines", f"{count} edge segment(s)", overlays


def color(image, config, region, calibration):
    mask = region_mask(region, image.shape)
    mean = cv2.mean(image, mask=mask)[:3]
    target = np.array(config.parameters.get("target_bgr", [128,128,128]), float)
    distance = float(np.linalg.norm(np.array(mean)-target))
    return distance, "ΔBGR", f"Mean BGR {tuple(round(v,1) for v in mean)}", []


def qr_code(image, config, region, calibration):
    crop, (ox, oy) = crop_to_region(image, region)
    text, points, _ = cv2.QRCodeDetector().detectAndDecode(crop)
    overlays = []
    if points is not None:
        pts = points.reshape(-1,2) + np.array([ox,oy])
        overlays.append({"shape":"polygon","points":pts.astype(int).tolist(),"label":text or "QR"})
    return 1 if text else 0, "read", text or "No QR code", overlays


def measurement(image, config, region, calibration):
    if region is None or len(region.points) < 2:
        return 0.0, "mm", "Measurement requires a two-point line region", []
    pts = pixel_points(region, image.shape[1], image.shape[0]).astype(float)
    dx = (pts[1,0]-pts[0,0]) * calibration.mm_per_pixel_x
    dy = (pts[1,1]-pts[0,1]) * calibration.mm_per_pixel_y
    metric = config.parameters.get("metric", "distance")
    if metric == "angle":
        value, unit = float(np.degrees(np.arctan2(dy,dx))), "deg"
    else:
        value, unit = float(np.hypot(dx,dy)), "mm"
    return value, unit, f"{metric.title()} {value:.3f} {unit}", [{"shape":"line","points":pts.astype(int).tolist(),"label":f"{value:.2f} {unit}"}]


def defect(image, config, region, calibration):
    crop, _ = crop_to_region(image, region)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    lap_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return lap_variance, "score", f"Texture/defect score {lap_variance:.2f}", []


def ocr(image, config, region, calibration):
    try:
        import pytesseract
        crop, _ = crop_to_region(image, region)
        text = pytesseract.image_to_string(crop, config="--psm 6").strip()
        return len(text), "chars", text or "No text", []
    except Exception as exc:
        return 0, "chars", f"OCR engine unavailable: {exc}", []


def pattern(image, config, region, calibration):
    template_path = config.parameters.get("template_path", "")
    template = cv2.imread(template_path) if template_path else None
    if template is None:
        return 0.0, "%", "Set template_path in tool parameters", []
    crop, (ox,oy) = crop_to_region(image, region)
    if crop.shape[0] < template.shape[0] or crop.shape[1] < template.shape[1]:
        return 0.0, "%", "Search region is smaller than template", []
    response = cv2.matchTemplate(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY), cv2.cvtColor(template,cv2.COLOR_BGR2GRAY), cv2.TM_CCOEFF_NORMED)
    _, best, _, location = cv2.minMaxLoc(response)
    x,y = location; h,w = template.shape[:2]
    return best*100, "%", f"Pattern score {best:.1%}", [{"shape":"rect","points":[[x+ox,y+oy],[x+w+ox,y+h+oy]],"label":f"{best:.0%}"}]


TOOL_RUNNERS: dict[str, Callable] = {
    "presence": presence, "blob": blob, "edge": edge, "color": color,
    "barcode_qr": qr_code, "measurement": measurement, "defect": defect,
    "classification": defect, "ocr_ocv": ocr, "pattern": pattern,
}


class InspectionEngine:
    def run(self, image: np.ndarray, tools: list[ToolConfig], regions: list[Region], calibration: Calibration) -> list[ToolResult]:
        region_map = {r.id:r for r in regions}
        results = []
        for config in tools:
            if not config.enabled:
                continue
            start = perf_counter()
            try:
                runner = TOOL_RUNNERS.get(config.type)
                if runner is None:
                    raise NotImplementedError(f"No runner registered for {config.type}")
                value, unit, message, overlays = runner(image, config, region_map.get(config.region_id), calibration)
                numeric = float(value) if isinstance(value, (int,float,np.number)) else 0.0
                passed = _limit(config, numeric)
                result = ToolResult(config.id, config.name, config.type, passed, value, unit, config.min_value, config.max_value, message, overlays=overlays)
            except Exception as exc:
                result = ToolResult(config.id, config.name, config.type, False, "ERROR", message=str(exc))
            result.elapsed_ms = (perf_counter()-start)*1000
            results.append(result)
        return results


def annotate(image: np.ndarray, results: list[ToolResult]) -> np.ndarray:
    output = image.copy()
    for result in results:
        color = (40,210,80) if result.passed else (40,60,230)
        for overlay in result.overlays:
            pts = np.array(overlay.get("points",[]),np.int32)
            if overlay["shape"] == "rect" and len(pts)==2:
                cv2.rectangle(output,tuple(pts[0]),tuple(pts[1]),color,2)
            elif overlay["shape"] == "line" and len(pts)>=2:
                cv2.line(output,tuple(pts[0]),tuple(pts[1]),color,2)
            elif len(pts)>=2:
                cv2.polylines(output,[pts.reshape(-1,1,2)],True,color,2)
            if overlay.get("label") and len(pts):
                cv2.putText(output,str(overlay["label"]),tuple(pts[0]),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
    return output

