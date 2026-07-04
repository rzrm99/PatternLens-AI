import json
from pathlib import Path

import cv2
import numpy as np

from industrial_vision.models import InspectionJob, JobStore, Region, ToolConfig
from industrial_vision.tools import InspectionEngine


def test_atomic_job_round_trip_and_backup(tmp_path):
    job = InspectionJob(name="Line A")
    job.tools.append(ToolConfig(name="Present", type="presence", min_value=1))
    path = tmp_path / "line_a.ivjob"
    JobStore.save(job, path)
    JobStore.save(job, path)
    loaded = JobStore.load(path)
    assert loaded.name == "Line A"
    assert loaded.revision == 3
    assert path.with_suffix(".ivjob.bak").exists()


def test_multi_tool_engine():
    image = np.zeros((300, 400, 3), np.uint8)
    cv2.rectangle(image, (80, 60), (320, 240), (255, 255, 255), -1)
    region = Region(id="roi", points=[[0.1, 0.1], [0.9, 0.9]])
    tools = [
        ToolConfig(name="Presence", type="presence", region_id="roi", parameters={"threshold":100}, min_value=10),
        ToolConfig(name="Edges", type="edge", region_id="roi", parameters={"low":30,"high":100}, min_value=1),
        ToolConfig(name="Blobs", type="blob", region_id="roi", parameters={"threshold":100,"min_area":100}, min_value=1),
    ]
    results = InspectionEngine().run(image, tools, [region], InspectionJob().calibration)
    assert len(results) == 3
    assert all(result.passed for result in results)

