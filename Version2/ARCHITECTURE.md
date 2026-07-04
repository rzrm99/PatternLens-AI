# Architecture

```text
PyQt Workstation
 ├── JobStore (atomic JSON, backup, history)
 ├── CameraRegistry
 │    ├── SimulationCamera
 │    └── CognexInSightDriver boundary
 ├── InspectionEngine
 │    ├── tool registry
 │    ├── normalized regions
 │    ├── calibration
 │    └── results and overlays
 └── CommunicationHub
      ├── TCP / UDP
      ├── Modbus TCP / serial
      └── EtherNet/IP / PROFINET adapter boundary
```

Vendor-specific modules implement the stable camera or communication protocol and can therefore be replaced without changing jobs, tools, or the UI.

