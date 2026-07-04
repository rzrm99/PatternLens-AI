from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import socket
import time

import cv2
import numpy as np

from .models import CameraSettings


@dataclass
class CameraInfo:
    driver: str
    address: str
    model: str
    serial: str
    firmware: str
    resolution: tuple[int, int]
    status: str = "offline"


@dataclass
class CameraHealth:
    online: bool = False
    ethernet: bool = False
    trigger_ready: bool = False
    acquiring: bool = False
    exposure_us: float = 0.0
    gain_db: float = 0.0
    lighting: str = "unknown"
    last_frame_utc: float = 0.0
    message: str = "Disconnected"


class CameraDriver(Protocol):
    def discover(self) -> list[CameraInfo]: ...
    def connect(self, address: str) -> CameraInfo: ...
    def disconnect(self) -> None: ...
    def acquire(self) -> np.ndarray: ...
    def configure(self, settings: CameraSettings) -> None: ...
    def health(self) -> CameraHealth: ...


class SimulationCamera:
    def __init__(self):
        self.files: list[Path] = []
        self.index = 0
        self.connected = False
        self.settings = CameraSettings()
        self._last = 0.0

    def set_source(self, source: str | Path) -> None:
        source = Path(source)
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
        self.files = [source] if source.is_file() else sorted(p for p in source.glob("*") if p.suffix.lower() in extensions)
        self.index = 0

    def discover(self) -> list[CameraInfo]:
        return [CameraInfo("simulation", "offline", "File/Folder Simulator", "SIM-0001", "2.0", (0, 0), "online")]

    def connect(self, address: str = "offline") -> CameraInfo:
        self.connected = True
        resolution = (0, 0)
        if self.files:
            sample = cv2.imread(str(self.files[0]))
            if sample is not None:
                resolution = (sample.shape[1], sample.shape[0])
        return CameraInfo("simulation", address, "File/Folder Simulator", "SIM-0001", "2.0", resolution, "online")

    def disconnect(self) -> None:
        self.connected = False

    def configure(self, settings: CameraSettings) -> None:
        self.settings = settings

    def acquire(self) -> np.ndarray:
        if not self.connected:
            raise ConnectionError("Simulation camera is disconnected")
        if not self.files:
            image = np.full((600, 900, 3), 28, np.uint8)
            cv2.putText(image, "SIMULATION - SELECT IMAGE FOLDER", (95, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (80, 220, 240), 3)
        else:
            image = cv2.imread(str(self.files[self.index % len(self.files)]))
            self.index += 1
            if image is None:
                raise OSError(f"Could not read simulation frame {self.files[self.index-1]}")
        image = cv2.convertScaleAbs(image, alpha=max(0.1, self.settings.contrast), beta=self.settings.brightness)
        self._last = time.time()
        return image

    def health(self) -> CameraHealth:
        return CameraHealth(self.connected, self.connected, self.connected, False, self.settings.exposure_us,
                            self.settings.gain_db, "simulation", self._last, "Ready" if self.connected else "Disconnected")


class CognexInSightDriver:
    """Hardware boundary for an authorized Cognex SDK/native-mode integration.

    Production deployments should implement discovery and acquisition here using the
    Cognex In-Sight SDK supported by the installed camera firmware. The rest of the
    application never depends on vendor-specific objects.
    """

    def __init__(self):
        self._health = CameraHealth(message="Cognex SDK driver not configured")

    def discover(self) -> list[CameraInfo]:
        return []

    def connect(self, address: str) -> CameraInfo:
        raise RuntimeError("Install/configure the Cognex In-Sight SDK adapter before hardware connection")

    def disconnect(self) -> None:
        self._health = CameraHealth(message="Disconnected")

    def configure(self, settings: CameraSettings) -> None:
        pass

    def acquire(self) -> np.ndarray:
        raise ConnectionError("Cognex camera is not connected")

    def health(self) -> CameraHealth:
        return self._health


class CameraRegistry:
    def __init__(self):
        self.drivers: dict[str, CameraDriver] = {"simulation": SimulationCamera(), "cognex_insight": CognexInSightDriver()}

    def driver(self, name: str) -> CameraDriver:
        if name not in self.drivers:
            raise KeyError(f"Unknown camera driver: {name}")
        return self.drivers[name]

