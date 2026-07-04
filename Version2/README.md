# PatternLens Industrial Vision Suite — Version 2

Version 2 is a modular industrial machine-vision workstation inspired by the capabilities—not the appearance—of professional smart-camera suites. It preserves the image-based PatternLens workflow while adding jobs, regions, calibration, pass/fail logic, camera abstractions, factory communication, diagnostics, and offline simulation.

## Start

Double-click `start_windows.bat`, or run:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Workstation layout

- **Left:** camera, job, region, and tool tree
- **Center:** image and result overlays with large Run, Stop, and Trigger controls
- **Right:** selected tool/region properties and editable parameters
- **Bottom:** results, logs, communication messages, and job history

## Implemented now

- Offline image/folder simulation, single trigger, and continuous acquisition
- Camera-driver registry, health model, acquisition settings, and auto-reconnect policy
- Crash-safe `.ivjob` JSON jobs with atomic writes, backup recovery, revision history, duplicate/import/export
- Rectangle, rotated rectangle, circle, polygon, line, and freeform region models
- Include/exclude, name, lock, normalized coordinates, and overlay support
- Pattern, edge, blob, measurement, OCR/OCV adapter, QR, color, presence, defect, and classification tools
- Per-tool limits and pass/fail, global pass/fail, cycle and per-tool timing
- Pixel-to-mm/world calibration model
- TCP client, UDP, Modbus TCP, and serial adapters
- Dark industrial UI, persistent panel layout, status indicators, results, logs, and communication diagnostics

## Hardware integration boundaries

Industrial protocols and proprietary cameras require model-specific, licensed components. The architecture exposes stable adapters for them without pretending that a generic socket is equivalent to a certified factory driver:

- **Cognex In-Sight:** `CognexInSightDriver` is the boundary for the Cognex SDK/native-mode implementation matching the target camera and firmware.
- **EtherNet/IP and PROFINET:** ready for a licensed/certified vendor adapter. Production stacks must meet the PLC vendor's conformance and safety requirements.
- **Digital I/O and encoder:** represented in the job schema and completed in the target camera/PLC adapter.
- **3D/point clouds:** the camera and tool interfaces are designed for extension; a production 3D driver requires the chosen sensor SDK and its point-cloud format.

## Add a vision tool

1. Add a runner function in `industrial_vision/tools.py`.
2. Register it in `TOOL_RUNNERS`.
3. Add its name to `MainWindow.TOOL_TYPES`.

Each runner receives the image, tool configuration, region, and calibration and returns a value, unit, message, and overlay list.

## Reliability design

- Atomic job replacement using same-volume temporary files
- `fsync` before replacement
- Last-known-good `.bak` recovery
- Timestamped job revision snapshots
- Camera errors isolated from the UI loop
- Auto-reconnect policy in every acquisition cycle
- Offline simulator for development without production hardware

## Tests

```powershell
python -m pytest -q
```

## Safety

This software is an engineering framework, not a certified machine-safety controller. Validate inspection performance, network behavior, fail-safe states, and PLC interlocks before production deployment.

