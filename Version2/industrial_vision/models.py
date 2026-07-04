from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import os
import shutil
import tempfile
import uuid


@dataclass
class CameraSettings:
    driver: str = "simulation"
    address: str = "offline"
    exposure_us: float = 10000.0
    gain_db: float = 0.0
    brightness: float = 0.0
    contrast: float = 1.0
    trigger_mode: str = "software"
    auto_reconnect: bool = True
    reconnect_seconds: float = 3.0
    encoder_enabled: bool = False
    encoder_pulses_per_mm: float = 1.0


@dataclass
class Calibration:
    mode: str = "pixel_scale"
    mm_per_pixel_x: float = 1.0
    mm_per_pixel_y: float = 1.0
    origin_x: float = 0.0
    origin_y: float = 0.0
    rotation_deg: float = 0.0
    matrix: list[list[float]] = field(default_factory=lambda: [[1, 0, 0], [0, 1, 0], [0, 0, 1]])


@dataclass
class Region:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = "Region"
    shape: str = "rectangle"
    points: list[list[float]] = field(default_factory=lambda: [[0.1, 0.1], [0.9, 0.9]])
    include: bool = True
    locked: bool = False
    rotation: float = 0.0


@dataclass
class ToolConfig:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = "Tool"
    type: str = "presence"
    enabled: bool = True
    region_id: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    min_value: float | None = None
    max_value: float | None = None


@dataclass
class CommunicationSettings:
    tcp_enabled: bool = False
    tcp_mode: str = "client"
    tcp_host: str = "127.0.0.1"
    tcp_port: int = 9000
    udp_enabled: bool = False
    udp_host: str = "127.0.0.1"
    udp_port: int = 9001
    modbus_enabled: bool = False
    modbus_host: str = "127.0.0.1"
    modbus_port: int = 502
    serial_enabled: bool = False
    serial_port: str = "COM1"
    serial_baud: int = 115200
    output_format: str = "{job},{status},{cycle_ms:.1f}"


@dataclass
class InspectionJob:
    schema_version: int = 2
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = "New inspection"
    revision: int = 1
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    modified_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    camera: CameraSettings = field(default_factory=CameraSettings)
    calibration: Calibration = field(default_factory=Calibration)
    regions: list[Region] = field(default_factory=list)
    tools: list[ToolConfig] = field(default_factory=list)
    communication: CommunicationSettings = field(default_factory=CommunicationSettings)
    global_pass_expression: str = "all_tools_pass"
    image_source: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InspectionJob":
        return cls(
            schema_version=data.get("schema_version", 2), id=data.get("id", str(uuid.uuid4())),
            name=data.get("name", "Imported inspection"), revision=data.get("revision", 1),
            created_utc=data.get("created_utc", datetime.now(timezone.utc).isoformat()),
            modified_utc=data.get("modified_utc", datetime.now(timezone.utc).isoformat()),
            camera=CameraSettings(**data.get("camera", {})), calibration=Calibration(**data.get("calibration", {})),
            regions=[Region(**item) for item in data.get("regions", [])],
            tools=[ToolConfig(**item) for item in data.get("tools", [])],
            communication=CommunicationSettings(**data.get("communication", {})),
            global_pass_expression=data.get("global_pass_expression", "all_tools_pass"),
            image_source=data.get("image_source", ""), notes=data.get("notes", ""),
        )


class JobStore:
    """Crash-safe JSON persistence with revision snapshots and backup recovery."""

    @staticmethod
    def save(job: InspectionJob, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        history = path.parent / ".history" / path.stem
        history.mkdir(parents=True, exist_ok=True)
        if path.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy2(path, history / f"r{job.revision:04d}_{stamp}.ivjob")
            shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        job.revision += 1
        job.modified_utc = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(job.to_dict(), indent=2, sort_keys=True)
        fd, temp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
        return path

    @staticmethod
    def load(path: str | Path) -> InspectionJob:
        path = Path(path)
        try:
            return InspectionJob.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            backup = path.with_suffix(path.suffix + ".bak")
            if backup.exists():
                return InspectionJob.from_dict(json.loads(backup.read_text(encoding="utf-8")))
            raise

